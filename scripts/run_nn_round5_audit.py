"""Round 5 local zero-training audit for Neural Networks submission.

Strictly zero new model training, no edits to locked historical
directories, and all outputs written exclusively to results/stage5-nn-round5-audit/.

Diagnostics:
  C. Complete-solver G_full = G_obs + G_miss spectral & truncation-error decomposition
     across all 30 converged H=96 Full checkpoints:
       - Actual Pure-Blackout (Markov rho=0.5, B=16) decomposition separated into
         Valid patches vs. Dark patches and window-level aggregates, including exact
         trace share, leading-eigenvector Rayleigh quotient share, W_full vs. W_obs
         truncation discrepancy comparison, and zero-training eta0=0 vs eta0=0.5 MSE.
       - Block-16 vs. Dispersed-1 W_full mass-imbalance audit (tr(G_miss) and
         tr(G_full) inflation) alongside Valid-patches-only and Trace-normalized
         (G_bar = G / tr(G)) Proposition 1 satisfaction rates.
  D. Dependence-aware partial Spearman statistical inference (Hop-1 proximal & Hop-2
     distal Pure-Blackout) across all 30 converged H=96 Full checkpoints:
       - Moving-Block Bootstrap (MBB, block length B=H=96, 2,000 resamples, seed 197)
       - Circular Block Permutation test (block length B=H=96, 1,000 permutations,
         seed 197)
       - Holm-Bonferroni multiple-testing correction (both m=30 family and m=3 cell).
"""

import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = str(_Path(__file__).resolve().parents[1])
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)

import argparse
import ctypes
import gc
import time
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr
import torch
from torch.nn import functional as F

from rwttr.datasets import Stage4Series, make_evaluation_stage4
from rwttr.engine import EVALUATION_SEED, Settings
from rwttr.runner import _masked_window_errors
from scripts.run_diagnostics import (
    BACKBONES,
    BURST,
    DATASETS_H96,
    SEEDS_3,
    index_formal_checkpoints,
    load_formal_model,
    write_csv,
)
from scripts.run_nn_phase1_diagnostics import (
    _build_block16_disp1_masks,
    _extract_fp32_inputs,
    _safe_eigvalsh,
)
from scripts.run_nn_round3_diagnostics import (
    _compute_pb_window_spectral_and_mono,
    _partial_spearman,
)
from scripts.benchmark_unified_latency import _compute_proximal_window_metrics
from rwttr.operators import RIDGE_SCALE


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DEFAULT_OUT = ROOT / "results" / "stage5-nn-round5-audit"
BOOT_SEED = 197


def _write_csv_union(path: Path, rows):
    """Write CSV supporting union of keys across heterogeneous granularities."""
    if not rows:
        return
    cols = []
    seen = set()
    for r in rows:
        for k in r:
            if k not in seen:
                seen.add(k)
                cols.append(k)
    norm_rows = [{k: r.get(k, "") for k in cols} for r in rows]
    write_csv(path, norm_rows)


def _clear_cuda(models=()):
    for mdl in models:
        tok = getattr(mdl, "tokenizer", None)
        if tok is not None and getattr(tok, "gate", None) is not None:
            tok.gate._scan_graphs.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _safe_eigh_top(mat: torch.Tensor, chunk_size: int = 32768):
    """Return (lam_max, u_max) for symmetric PSD matrices (..., P, P) in FP32."""
    orig_shape = mat.shape[:-2]
    p = mat.shape[-1]
    flat = 0.5 * (mat + mat.transpose(-1, -2)).reshape(-1, p, p).float()
    total = flat.shape[0]
    lam_out = torch.zeros(total, device=mat.device, dtype=torch.float32)
    vec_out = torch.zeros((total, p), device=mat.device, dtype=torch.float32)
    for start in range(0, total, chunk_size):
        sub = flat[start : start + chunk_size]
        nz = sub.abs().amax(dim=(-1, -2)) > 0
        if not nz.any():
            continue
        act = sub[nz]
        try:
            vals, vecs = torch.linalg.eigh(act)
        except (torch.linalg.LinAlgError, torch.OutOfMemoryError, RuntimeError):
            vals, vecs = torch.linalg.eigh(act.double().cpu())
            vals = vals.float().to(mat.device)
            vecs = vecs.float().to(mat.device)
        lam_out[start : start + chunk_size][nz] = vals[:, -1].clamp_min(0.0)
        vec_out[start : start + chunk_size][nz] = vecs[:, :, -1]
    return lam_out.reshape(orig_shape), vec_out.reshape(*orig_shape, p)


class _StreamCorrAcc:
    """Exact streaming float64 accumulator for Pearson r and scalar L2 diff."""

    def __init__(self):
        self.n = 0
        self.sx = 0.0
        self.sy = 0.0
        self.sxx = 0.0
        self.syy = 0.0
        self.sxy = 0.0
        self.s_diff2 = 0.0
        self.s_x2 = 0.0
        self.s_ratio = 0.0

    def update(self, x: np.ndarray, y: np.ndarray):
        if x.size == 0:
            return
        x64 = x.astype(np.float64, copy=False)
        y64 = y.astype(np.float64, copy=False)
        self.n += int(x64.size)
        self.sx += float(x64.sum())
        self.sy += float(y64.sum())
        self.sxx += float(np.dot(x64, x64))
        self.syy += float(np.dot(y64, y64))
        self.sxy += float(np.dot(x64, y64))
        d = x64 - y64
        self.s_diff2 += float(np.dot(d, d))
        self.s_x2 += float(np.dot(x64, x64))
        self.s_ratio += float((x64 / np.maximum(y64, 1e-12)).sum())

    def pearson(self) -> float:
        if self.n < 2:
            return float("nan")
        num = self.n * self.sxy - self.sx * self.sy
        dx = self.n * self.sxx - self.sx * self.sx
        dy = self.n * self.syy - self.sy * self.sy
        den = np.sqrt(max(1e-24, dx * dy))
        return float(np.clip(num / den, -1.0, 1.0))

    def scalar_rel_l2(self) -> float:
        return float(np.sqrt(self.s_diff2 / max(self.s_x2, 1e-24)))

    def ratio_mean(self) -> float:
        return float(self.s_ratio / max(self.n, 1))


@torch.no_grad()
def _solve_recurrent_deltas(keys, targets, weights, diagonal, valid, anchor0, ema):
    """Exact FP32 recurrent dual ridge solve returning delta = u1 - u*, err norms, and h_dev."""
    with torch.autocast(keys.device.type, enabled=False):
        inv_root = diagonal.rsqrt()
        pos = weights > 0
        root = torch.where(pos, torch.where(pos, weights, 1.0).sqrt(), 0.0)[..., None]
        design = root * keys * inv_root
        gram_dual = design @ design.transpose(-1, -2)
        eye_p = torch.eye(keys.shape[-2], device=keys.device, dtype=torch.float32)
        a_inv = torch.linalg.solve(gram_dual + RIDGE_SCALE * eye_p, eye_p.expand_as(gram_dual))

        anchor = anchor0.expand(keys.shape[0], keys.shape[1], -1, -1).clone()
        delta_diff_list = []
        err_list = []
        ustar_norm_list = []
        hdev_list = []
        h0norm_list = []
        inv_root_col = inv_root[:, None]
        for p_idx in range(keys.shape[2]):
            r_tilde = root[:, :, p_idx] * (targets[:, :, p_idx] - keys[:, :, p_idx] @ anchor)
            sol = a_inv[:, :, p_idx] @ r_tilde
            d_p = design[:, :, p_idx]
            u_star = d_p.transpose(-1, -2) @ sol
            u_1 = (d_p.transpose(-1, -2) @ r_tilde) / RIDGE_SCALE
            d_diff = u_1 - u_star
            delta_diff_list.append(d_diff)
            err_list.append(d_diff.square().sum(dim=(-1, -2)).sqrt())
            ustar_norm_list.append(u_star.square().sum(dim=(-1, -2)).sqrt())

            coeff = anchor + inv_root_col * u_star
            hdev_list.append((coeff - anchor).square().sum(dim=(-1, -2)).sqrt())
            h0norm_list.append(anchor.square().sum(dim=(-1, -2)).sqrt())
            anchor = torch.where(
                valid[:, :, p_idx, None, None],
                anchor + ema * (coeff - anchor),
                anchor,
            )

        return (
            torch.stack(delta_diff_list, dim=2),
            torch.stack(err_list, dim=2),
            torch.stack(ustar_norm_list, dim=2),
            torch.stack(hdev_list, dim=2),
            torch.stack(h0norm_list, dim=2),
        )


@torch.no_grad()
def _forward_mse(model, vals, mask, phase, target, target_obs, device):
    with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        pred, _, _ = model(vals, mask, phase)
        w_mae, w_mse = _masked_window_errors(pred, target, target_obs)
    return w_mae.cpu().numpy().astype(np.float64), w_mse.cpu().numpy().astype(np.float64)


@torch.no_grad()
def _eval_mask_audit_block16_disp1(model, clean_vals, mask_bool, phase, clean_wc_mask):
    """Evaluate W_full mass breakdown, Valid-only, and Trace-normalized G_bar metrics."""
    tok = model.tokenizer
    keys, targets, weights_full, diagonal, valid, anchor0, obs_p = _extract_fp32_inputs(
        model, clean_vals, mask_bool, phase
    )
    with torch.autocast(clean_vals.device.type, enabled=False):
        inv_root = diagonal.rsqrt()
        k_wh = keys * inv_root
        k_norm2 = k_wh.square().sum(dim=-1)  # (B, C, N, P)

        w_obs = weights_full * obs_p.float()
        w_miss = weights_full * (1.0 - obs_p.float())
        tr_obs = (w_obs * k_norm2).sum(dim=-1)  # (B, C, N)
        tr_miss = (w_miss * k_norm2).sum(dim=-1)
        tr_full = tr_obs + tr_miss

        pos = weights_full > 0
        root = torch.where(pos, torch.where(pos, weights_full, 1.0).sqrt(), 0.0)[..., None]
        design = root * k_wh
        gram_dual = design @ design.transpose(-1, -2)
        eigs = _safe_eigvalsh(gram_dual, chunk_size=32768).clamp_min(0.0)
        lam_max = eigs[..., -1]
        tr_eigs = eigs.sum(dim=-1)
        active = tr_eigs > 1e-8
        conc = torch.where(active, lam_max / tr_eigs.clamp_min(1e-12), torch.zeros_like(lam_max))

        # Solve under raw W_full
        _, err_raw, ustar_raw, _, _ = _solve_recurrent_deltas(
            keys, targets, weights_full, diagonal, valid, anchor0, tok.ema
        )
        rel_err_raw = err_raw / ustar_raw.clamp_min(1e-12)

        # Solve under Trace-normalized G_bar = G / tr(G) (equivalent to W_norm = W_full / tr(G))
        safe_tr = tr_full.clamp_min(1e-12).unsqueeze(-1)
        w_norm = torch.where(active.unsqueeze(-1), weights_full / safe_tr, torch.zeros_like(weights_full))
        _, err_gbar, ustar_gbar, _, _ = _solve_recurrent_deltas(
            keys, targets, w_norm, diagonal, valid, anchor0, tok.ema
        )
        rel_err_gbar = err_gbar / ustar_gbar.clamp_min(1e-12)
        err_per_tr = torch.where(active, err_raw / tr_full.clamp_min(1e-12), torch.zeros_like(err_raw))

        # Window averages over: (1) all active patches (matches Table S23 raw), (2) valid patches only
        act_cnt = active.sum(dim=-1).clamp_min(1).float()
        val_act = active & valid
        val_cnt = val_act.sum(dim=-1).clamp_min(1).float()

        def _wavg(tensor, mask_w, cnt_w):
            return (torch.where(mask_w, tensor, 0.0).sum(dim=-1) / cnt_w)[clean_wc_mask].cpu().numpy()

        return {
            "raw_tr_obs": _wavg(tr_obs, active, act_cnt),
            "raw_tr_miss": _wavg(tr_miss, active, act_cnt),
            "raw_tr_full": _wavg(tr_full, active, act_cnt),
            "raw_lam_max": _wavg(lam_max, active, act_cnt),
            "raw_conc": _wavg(conc, active, act_cnt),
            "raw_u_err": err_raw.mean(dim=-1)[clean_wc_mask].cpu().numpy(),
            "raw_rel_u_err": rel_err_raw.mean(dim=-1)[clean_wc_mask].cpu().numpy(),
            "valid_tr_obs": _wavg(tr_obs, val_act, val_cnt),
            "valid_tr_miss": _wavg(tr_miss, val_act, val_cnt),
            "valid_tr_full": _wavg(tr_full, val_act, val_cnt),
            "valid_lam_max": _wavg(lam_max, val_act, val_cnt),
            "valid_conc": _wavg(conc, val_act, val_cnt),
            "valid_u_err": _wavg(err_raw, val_act, val_cnt),
            "valid_rel_u_err": _wavg(rel_err_raw, val_act, val_cnt),
            "valid_gbar_u_err": _wavg(err_gbar, val_act, val_cnt),
            "valid_gbar_rel_u_err": _wavg(rel_err_gbar, val_act, val_cnt),
            "valid_err_per_tr": _wavg(err_per_tr, val_act, val_cnt),
            "all_gbar_u_err": _wavg(err_gbar, active, act_cnt),
            "all_gbar_rel_u_err": _wavg(rel_err_gbar, active, act_cnt),
            "all_err_per_tr": _wavg(err_per_tr, active, act_cnt),
        }


@torch.no_grad()
def _eval_patch_m8_audit(model, clean_vals, base_obs, mask_a, mask_b, phase, clean_p):
    """Per-patch m=8 (A={0..7} vs B={0,2,...,14}) W_full mass & G_bar audit on shared clean anchor."""
    tok = model.tokenizer
    k_c0, t_c0, w_c0, diag, val_c0, anc0_c0, _ = _extract_fp32_inputs(model, clean_vals, base_obs, phase)
    k_a, t_a, w_a, _, _, _, obs_a = _extract_fp32_inputs(model, clean_vals, mask_a, phase)
    k_b, t_b, w_b, _, _, _, obs_b = _extract_fp32_inputs(model, clean_vals, mask_b, phase)
    with torch.autocast(clean_vals.device.type, enabled=False):
        inv_root = diag.rsqrt()
        eye_16 = torch.eye(tok.patch, device=clean_vals.device, dtype=torch.float32)

        # Shared causal anchor entering each clean patch
        pos_c = w_c0 > 0
        rt_c = torch.where(pos_c, torch.where(pos_c, w_c0, 1.0).sqrt(), 0.0)[..., None]
        des_c = rt_c * k_c0 * inv_root
        gd_c = des_c @ des_c.transpose(-1, -2)
        ainv_c = torch.linalg.solve(gd_c + RIDGE_SCALE * eye_16, eye_16.expand_as(gd_c))
        anc_run = anc0_c0.expand(clean_vals.shape[0], clean_vals.shape[2], -1, -1).clone()
        h0_list = []
        inv_root_col = inv_root[:, None]
        for p_idx in range(k_c0.shape[2]):
            h0_list.append(anc_run.clone())
            r_c = rt_c[:, :, p_idx] * (t_c0[:, :, p_idx] - k_c0[:, :, p_idx] @ anc_run)
            sol_c = ainv_c[:, :, p_idx] @ r_c
            hs = anc_run + inv_root_col * (des_c[:, :, p_idx].transpose(-1, -2) @ sol_c)
            anc_run = torch.where(val_c0[:, :, p_idx, None, None], anc_run + tok.ema * (hs - anc_run), anc_run)
        h0_clean = torch.stack(h0_list, dim=2)[clean_p]

        def _one(k_sub, t_sub, w_sub, obs_sub):
            k_c = k_sub[clean_p]
            t_c = t_sub[clean_p]
            w_c = w_sub[clean_p]
            o_c = obs_sub[clean_p].float()
            kw = k_c * inv_root
            kn2 = kw.square().sum(dim=-1)
            tr_obs = (w_c * o_c * kn2).sum(dim=-1)
            tr_miss = (w_c * (1.0 - o_c) * kn2).sum(dim=-1)
            tr_full = tr_obs + tr_miss
            pos = w_c > 0
            rt = torch.where(pos, torch.where(pos, w_c, 1.0).sqrt(), 0.0)[..., None]
            des = rt * kw
            gd = des @ des.transpose(-1, -2)
            eigs = _safe_eigvalsh(gd, chunk_size=32768).clamp_min(0.0)
            lam = eigs[..., -1]
            conc = lam / eigs.sum(dim=-1).clamp_min(1e-12)
            r_t = rt * (t_c - k_c @ h0_clean)
            sol = torch.linalg.solve(gd + RIDGE_SCALE * eye_16, r_t)
            us = des.transpose(-1, -2) @ sol
            u1 = (des.transpose(-1, -2) @ r_t) / RIDGE_SCALE
            uerr = (u1 - us).square().sum(dim=(-1, -2)).sqrt()
            relu = uerr / us.square().sum(dim=(-1, -2)).sqrt().clamp_min(1e-12)

            # Trace-normalized solve W_norm = W / tr(G_full)
            w_norm = w_c / tr_full.clamp_min(1e-12).unsqueeze(-1)
            pos_n = w_norm > 0
            rt_n = torch.where(pos_n, torch.where(pos_n, w_norm, 1.0).sqrt(), 0.0)[..., None]
            des_n = rt_n * kw
            gd_n = des_n @ des_n.transpose(-1, -2)
            r_tn = rt_n * (t_c - k_c @ h0_clean)
            sol_n = torch.linalg.solve(gd_n + RIDGE_SCALE * eye_16, r_tn)
            us_n = des_n.transpose(-1, -2) @ sol_n
            u1_n = (des_n.transpose(-1, -2) @ r_tn) / RIDGE_SCALE
            uerr_n = (u1_n - us_n).square().sum(dim=(-1, -2)).sqrt()
            relu_n = uerr_n / us_n.square().sum(dim=(-1, -2)).sqrt().clamp_min(1e-12)
            return {
                "tr_obs": tr_obs.cpu().numpy(),
                "tr_miss": tr_miss.cpu().numpy(),
                "tr_full": tr_full.cpu().numpy(),
                "lam_max": lam.cpu().numpy(),
                "conc": conc.cpu().numpy(),
                "u_err": uerr.cpu().numpy(),
                "rel_u_err": relu.cpu().numpy(),
                "gbar_u_err": uerr_n.cpu().numpy(),
                "gbar_rel_u_err": relu_n.cpu().numpy(),
                "err_per_tr": (uerr / tr_full.clamp_min(1e-12)).cpu().numpy(),
            }

        return _one(k_a, t_a, w_a, obs_a), _one(k_b, t_b, w_b, obs_b)


def _pair_summary(a: np.ndarray, b: np.ndarray, prefix: str):
    return {
        f"{prefix}_frac_ge": float(np.mean(a >= b - 1e-7)),
        f"{prefix}_a_mean": float(np.mean(a)),
        f"{prefix}_b_mean": float(np.mean(b)),
        f"{prefix}_b_over_a_mean": float(np.mean(b) / max(float(np.mean(a)), 1e-12)),
        f"{prefix}_ratio_a_over_b_med": float(np.median(a / np.maximum(b, 1e-12))),
    }


@torch.no_grad()
def run_diagnosis_c(out_dir: Path, device: torch.device):
    """Run Diagnosis C: complete-solver G_full decomposition & Block-16 vs Dispersed-1 audit."""
    t_start = time.perf_counter()
    print("[Diag C] Starting G_full = G_obs + G_miss & Block-16/Dispersed-1 audit (30 H=96 Full ckpts)...", flush=True)
    ckpts = index_formal_checkpoints()

    decomp_seed_rows = []
    b16_seed_rows = []
    idx_a = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7], device=device, dtype=torch.long)
    idx_b = torch.tensor([0, 2, 4, 6, 8, 10, 12, 14], device=device, dtype=torch.long)
    t_idx = np.arange(96)
    pat_a_1d = torch.from_numpy((t_idx % 16) < 8)
    pat_b_1d = torch.from_numpy((t_idx % 2) == 0)
    rayleigh_checked = False

    for dataset in DATASETS_H96:
        t_ds = time.perf_counter()
        bs = 16 if dataset == "Electricity" else 32
        ep = 80 if dataset == "Electricity" else 60
        st = 128 if dataset == "Electricity" else 96
        settings = Settings(ep, st, bs, 192, 0, lookback=96, horizon=96)
        series = Stage4Series(DATA_DIR, dataset, settings)
        all_ids = series.ids[2]
        n_win = len(all_ids)
        channels = series.values.shape[1]
        eval_batch = 16 if dataset == "Electricity" else (32 if dataset == "Air-Quality" else 128)
        chunk_size = 256

        b16_np, d1_np = _build_block16_disp1_masks(n_win, 96, channels, seed=EVALUATION_SEED)
        mask_b16_all = torch.from_numpy(b16_np)
        mask_d1_all = torch.from_numpy(d1_np)

        chunks = []
        for start in range(0, n_win, chunk_size):
            c_ids = all_ids[start : start + chunk_size]
            d = make_evaluation_stage4(series, BURST, 2, torch.device("cpu"), ids=c_ids, protocols=("fixed-rate",))
            chunks.append(
                {
                    "n": len(c_ids),
                    "pb_values": d["values"],
                    "rec_values": d["views"]["fixed-rate"][0],
                    "pb_mask": d["mask"],
                    "clean_full": d["clean_full"],
                    "base_obs": d["base_obs"],
                    "phase": d["phase"],
                    "target": d["target"],
                    "target_obs": d["target_obs"],
                    "start": start,
                }
            )

        for backbone in BACKBONES:
            for seed in SEEDS_3:
                t_ck = time.perf_counter()
                ckpt_dir = ckpts[(dataset, 96, f"{backbone}_full", seed)]
                mdl, _, _ = load_formal_model(ckpt_dir, channels, device)
                tok = mdl.tokenizer
                tok.fast_solve = True
                tok.gate.cudagraph_scan = device.type == "cuda"

                # Accumulators for Part 1 (PB G_full decomposition + forward MSE)
                acc_v = {k: [] for k in ("tr_obs", "tr_miss", "tr_full", "tr_obs_sh", "tr_miss_sh", "ray_obs", "ray_miss", "lam_full", "err_full", "err_obs")}
                acc_d = {k: [] for k in ("tr_miss", "lam_full", "err_full", "rel_h0")}
                acc_w = {k: [] for k in ("tr_obs_sh", "tr_miss_sh", "ray_obs", "ray_miss", "err_full", "err_obs")}
                sc_v = _StreamCorrAcc()
                sc_w = _StreamCorrAcc()
                ten_v_diff2 = 0.0
                ten_v_norm2 = 0.0
                n_val_p = 0
                n_dark_p = 0
                pb_mse_f, pb_mse_o, rec_mse_f, rec_mse_o = [], [], [], []

                # Accumulators for Part 2 (Block-16 vs Dispersed-1)
                win_keys = [
                    "raw_tr_obs", "raw_tr_miss", "raw_tr_full", "raw_lam_max", "raw_conc", "raw_u_err", "raw_rel_u_err",
                    "valid_tr_obs", "valid_tr_miss", "valid_tr_full", "valid_lam_max", "valid_conc", "valid_u_err", "valid_rel_u_err",
                    "valid_gbar_u_err", "valid_gbar_rel_u_err", "valid_err_per_tr",
                    "all_gbar_u_err", "all_gbar_rel_u_err", "all_err_per_tr",
                ]
                win_a_acc = {k: [] for k in win_keys}
                win_b_acc = {k: [] for k in win_keys}
                m8_keys = ["tr_obs", "tr_miss", "tr_full", "lam_max", "conc", "u_err", "rel_u_err", "gbar_u_err", "gbar_rel_u_err", "err_per_tr"]
                m8_a_acc = {k: [] for k in m8_keys}
                m8_b_acc = {k: [] for k in m8_keys}

                for ch_d in chunks:
                    n_c = ch_d["n"]
                    for b0 in range(0, n_c, eval_batch):
                        sl = slice(b0, b0 + eval_batch)
                        pb_v = ch_d["pb_values"][sl].to(device)
                        rec_v = ch_d["rec_values"][sl].to(device)
                        pb_m = ch_d["pb_mask"][sl].to(device)
                        ph = ch_d["phase"][sl].to(device)
                        tb = ch_d["target"][sl].to(device)
                        tob = ch_d["target_obs"][sl].to(device)

                        # Forward MSE comparison: W_full (eta0=0.5) vs W_obs (eta0=0.0)
                        tok.gate.eta0 = 0.5
                        _, w_pf = _forward_mse(mdl, pb_v, pb_m, ph, tb, tob, device)
                        _, w_rf = _forward_mse(mdl, rec_v, pb_m, ph, tb, tob, device)
                        tok.gate.eta0 = 0.0
                        _, w_po = _forward_mse(mdl, pb_v, pb_m, ph, tb, tob, device)
                        _, w_ro = _forward_mse(mdl, rec_v, pb_m, ph, tb, tob, device)
                        tok.gate.eta0 = 0.5
                        pb_mse_f.append(w_pf)
                        pb_mse_o.append(w_po)
                        rec_mse_f.append(w_rf)
                        rec_mse_o.append(w_ro)

                        # Spectral & truncation decomposition on PB stream
                        keys, targets, weights_full, diagonal, valid, anchor0, obs_p = _extract_fp32_inputs(
                            mdl, pb_v, pb_m, ph
                        )
                        with torch.autocast(device.type, enabled=False):
                            inv_root = diagonal.rsqrt()
                            kw = keys * inv_root
                            kn2 = kw.square().sum(dim=-1)
                            obs_f = obs_p.float()
                            w_obs = weights_full * obs_f
                            w_miss = weights_full * (1.0 - obs_f)
                            tr_obs = (w_obs * kn2).sum(dim=-1)
                            tr_miss = (w_miss * kn2).sum(dim=-1)
                            tr_full = tr_obs + tr_miss

                            pos_f = weights_full > 0
                            rt_f = torch.where(pos_f, torch.where(pos_f, weights_full, 1.0).sqrt(), 0.0)[..., None]
                            des_f = rt_f * kw
                            gram_full = des_f @ des_f.transpose(-1, -2)
                            lam_full, u_max = _safe_eigh_top(gram_full)

                            # Exact Rayleigh share identity: v_max^T G_obs v_max / lam_max = ||m * u_max||^2
                            ray_obs = (obs_f * u_max.square()).sum(dim=-1)
                            ray_miss = ((1.0 - obs_f) * u_max.square()).sum(dim=-1)
                            if not rayleigh_checked:
                                # Assert identity against explicit d x d v_max^T G_obs v_max on sample patches
                                sel_test = valid & (lam_full > 1e-4)
                                if sel_test.any():
                                    pos_o = w_obs > 0
                                    rt_o = torch.where(pos_o, torch.where(pos_o, w_obs, 1.0).sqrt(), 0.0)[..., None]
                                    des_o = rt_o * kw
                                    b_i, c_i, p_i = torch.nonzero(sel_test, as_tuple=True)
                                    i0 = 0
                                    bi, ci, pi = int(b_i[i0]), int(c_i[i0]), int(p_i[i0])
                                    lm0 = lam_full[bi, ci, pi].clamp_min(1e-12)
                                    um0 = u_max[bi, ci, pi]
                                    df0 = des_f[bi, ci, pi]  # (P, d)
                                    do0 = des_o[bi, ci, pi]  # (P, d)
                                    vmax = (df0.transpose(-1, -2) @ um0) / lm0.sqrt()
                                    explicit_share = (do0 @ vmax).square().sum() / lm0
                                    id_share = ray_obs[bi, ci, pi]
                                    if abs(float(explicit_share.item() - id_share.item())) > 1e-4:
                                        raise RuntimeError(
                                            f"Rayleigh identity check failed: {explicit_share.item()} vs {id_share.item()}"
                                        )
                                    rayleigh_checked = True

                            df_full, ef_full, _, hd_full, h0n_full = _solve_recurrent_deltas(
                                keys, targets, weights_full, diagonal, valid, anchor0, tok.ema
                            )
                            df_obs, ef_obs, _, _, _ = _solve_recurrent_deltas(
                                keys, targets, w_obs, diagonal, valid, anchor0, tok.ema
                            )

                            # Valid vs Dark patch stats
                            act_f = tr_full > 1e-10
                            val_act = valid & act_f
                            dark_m = (~valid) & act_f
                            n_val_p += int(valid.sum().item())
                            n_dark_p += int((~valid).sum().item())

                            if val_act.any():
                                tro_v = tr_obs[val_act]
                                trm_v = tr_miss[val_act]
                                trf_v = tr_full[val_act]
                                efv = ef_full[val_act].cpu().numpy()
                                eov = ef_obs[val_act].cpu().numpy()
                                acc_v["tr_obs"].append(tro_v.cpu().numpy())
                                acc_v["tr_miss"].append(trm_v.cpu().numpy())
                                acc_v["tr_full"].append(trf_v.cpu().numpy())
                                acc_v["tr_obs_sh"].append((tro_v / trf_v).cpu().numpy())
                                acc_v["tr_miss_sh"].append((trm_v / trf_v).cpu().numpy())
                                acc_v["ray_obs"].append(ray_obs[val_act].cpu().numpy())
                                acc_v["ray_miss"].append(ray_miss[val_act].cpu().numpy())
                                acc_v["lam_full"].append(lam_full[val_act].cpu().numpy())
                                acc_v["err_full"].append(efv)
                                acc_v["err_obs"].append(eov)
                                sc_v.update(efv, eov)
                                dfv = df_full[val_act]
                                dov = df_obs[val_act]
                                ten_v_diff2 += float((dfv - dov).square().sum().item())
                                ten_v_norm2 += float(dfv.square().sum().item())

                            if dark_m.any():
                                acc_d["tr_miss"].append(tr_miss[dark_m].cpu().numpy())
                                acc_d["lam_full"].append(lam_full[dark_m].cpu().numpy())
                                acc_d["err_full"].append(ef_full[dark_m].cpu().numpy())
                                acc_d["rel_h0"].append((hd_full[dark_m] / (h0n_full[dark_m] + 1e-6)).cpu().numpy())

                            # Window-level aggregates (mean over active/valid patches per window)
                            val_cnt = val_act.sum(dim=(1, 2)).clamp_min(1).float()
                            act_cnt = act_f.sum(dim=(1, 2)).clamp_min(1).float()
                            tr_obs_sh_all = torch.where(act_f, tr_obs / tr_full.clamp_min(1e-12), 0.0)
                            tr_miss_sh_all = torch.where(act_f, tr_miss / tr_full.clamp_min(1e-12), 0.0)
                            w_tro_sh = (torch.where(val_act, tr_obs_sh_all, 0.0).sum(dim=(1, 2)) / val_cnt).cpu().numpy()
                            w_trm_sh = (torch.where(val_act, tr_miss_sh_all, 0.0).sum(dim=(1, 2)) / val_cnt).cpu().numpy()
                            w_ray_o = (torch.where(val_act, ray_obs, 0.0).sum(dim=(1, 2)) / val_cnt).cpu().numpy()
                            w_ray_m = (torch.where(val_act, ray_miss, 0.0).sum(dim=(1, 2)) / val_cnt).cpu().numpy()
                            w_ef = (torch.where(act_f, ef_full, 0.0).sum(dim=(1, 2)) / act_cnt).cpu().numpy()
                            w_eo = (torch.where(act_f, ef_obs, 0.0).sum(dim=(1, 2)) / act_cnt).cpu().numpy()
                            acc_w["tr_obs_sh"].append(w_tro_sh)
                            acc_w["tr_miss_sh"].append(w_trm_sh)
                            acc_w["ray_obs"].append(w_ray_o)
                            acc_w["ray_miss"].append(w_ray_m)
                            acc_w["err_full"].append(w_ef)
                            acc_w["err_obs"].append(w_eo)
                            sc_w.update(w_ef, w_eo)

                        # Part 2: Block-16 vs Dispersed-1 & m=8 clean audit
                        cb = ch_d["clean_full"][sl].to(device)
                        bo = ch_d["base_obs"][sl].to(device)
                        # Full-window 48/96 clean window-channels
                        clean_wc = bo.all(dim=1)
                        if clean_wc.any():
                            sl_g = slice(ch_d["start"] + b0, ch_d["start"] + b0 + pb_v.shape[0])
                            m_b16 = mask_b16_all[sl_g].to(device) & bo
                            m_d1 = mask_d1_all[sl_g].to(device) & bo
                            ra = _eval_mask_audit_block16_disp1(mdl, cb, m_b16, ph, clean_wc)
                            rb = _eval_mask_audit_block16_disp1(mdl, cb, m_d1, ph, clean_wc)
                            for k in win_keys:
                                win_a_acc[k].append(ra[k])
                                win_b_acc[k].append(rb[k])

                        # Per-patch m=8 on clean patches
                        clean_p = bo.transpose(1, 2).reshape(cb.shape[0], channels, -1, tok.patch).all(-1)
                        if clean_p.any():
                            ma = bo & pat_a_1d[None, :, None].to(device)
                            mb = bo & pat_b_1d[None, :, None].to(device)
                            pa_r, pb_r = _eval_patch_m8_audit(mdl, cb, bo, ma, mb, ph, clean_p)
                            for k in m8_keys:
                                m8_a_acc[k].append(pa_r[k])
                                m8_b_acc[k].append(pb_r[k])

                # Finalize Part 1 row for this checkpoint
                v_ef = np.concatenate(acc_v["err_full"])
                v_eo = np.concatenate(acc_v["err_obs"])
                w_ef_arr = np.concatenate(acc_w["err_full"])
                w_eo_arr = np.concatenate(acc_w["err_obs"])
                sp_v_rho, _ = spearmanr(v_ef, v_eo)
                sp_w_rho, _ = spearmanr(w_ef_arr, w_eo_arr)

                pbf_m = float(np.concatenate(pb_mse_f).mean())
                pbo_m = float(np.concatenate(pb_mse_o).mean())
                rcf_m = float(np.concatenate(rec_mse_f).mean())
                rco_m = float(np.concatenate(rec_mse_o).mean())

                tot_p = max(n_val_p + n_dark_p, 1)
                d_ef_mean = float(np.concatenate(acc_d["err_full"]).mean()) if acc_d["err_full"] else 0.0
                d_tr_mean = float(np.concatenate(acc_d["tr_miss"]).mean()) if acc_d["tr_miss"] else 0.0
                d_lam_mean = float(np.concatenate(acc_d["lam_full"]).mean()) if acc_d["lam_full"] else 0.0
                d_rel_h0_mean = float(np.concatenate(acc_d["rel_h0"]).mean()) if acc_d["rel_h0"] else 0.0

                decomp_seed_rows.append(
                    {
                        "dataset": dataset,
                        "backbone": backbone,
                        "seed": seed,
                        "n_windows": n_win,
                        "valid_patch_share_pct": 100.0 * n_val_p / tot_p,
                        "dark_patch_share_pct": 100.0 * n_dark_p / tot_p,
                        "valid_tr_obs_share_mean": float(np.concatenate(acc_v["tr_obs_sh"]).mean()),
                        "valid_tr_miss_share_mean": float(np.concatenate(acc_v["tr_miss_sh"]).mean()),
                        "valid_rayleigh_obs_share_mean": float(np.concatenate(acc_v["ray_obs"]).mean()),
                        "valid_rayleigh_miss_share_mean": float(np.concatenate(acc_v["ray_miss"]).mean()),
                        "valid_lam_full_mean": float(np.concatenate(acc_v["lam_full"]).mean()),
                        "valid_err_full_mean": float(v_ef.mean()),
                        "valid_err_obs_mean": float(v_eo.mean()),
                        "valid_err_ratio_median": float(np.median(v_ef / np.maximum(v_eo, 1e-12))),
                        "valid_err_pearson_r": sc_v.pearson(),
                        "valid_err_spearman_rho": float(sp_v_rho),
                        "valid_scalar_rel_l2_diff": sc_v.scalar_rel_l2(),
                        "valid_tensor_rel_l2_diff": float(np.sqrt(ten_v_diff2 / max(ten_v_norm2, 1e-24))),
                        "dark_tr_miss_mean": d_tr_mean,
                        "dark_lam_full_mean": d_lam_mean,
                        "dark_err_full_mean": d_ef_mean,
                        "dark_err_obs_mean": 0.0,
                        "dark_rel_dev_h0_mean": d_rel_h0_mean,
                        "win_valid_tr_obs_share_mean": float(np.concatenate(acc_w["tr_obs_sh"]).mean()),
                        "win_valid_rayleigh_obs_share_mean": float(np.concatenate(acc_w["ray_obs"]).mean()),
                        "win_err_full_mean": float(w_ef_arr.mean()),
                        "win_err_obs_mean": float(w_eo_arr.mean()),
                        "win_err_ratio_median": float(np.median(w_ef_arr / np.maximum(w_eo_arr, 1e-12))),
                        "win_err_pearson_r": sc_w.pearson(),
                        "win_err_spearman_rho": float(sp_w_rho),
                        "win_scalar_rel_l2_diff": sc_w.scalar_rel_l2(),
                        "pb_mse_wfull": pbf_m,
                        "pb_mse_wobs_zerotrain": pbo_m,
                        "pb_wfull_vs_wobs_pct": 100.0 * (pbo_m - pbf_m) / max(pbo_m, 1e-12),
                        "rec_mse_wfull": rcf_m,
                        "rec_mse_wobs_zerotrain": rco_m,
                        "rec_wfull_vs_wobs_pct": 100.0 * (rco_m - rcf_m) / max(rco_m, 1e-12),
                    }
                )

                # Finalize Part 2 rows for this checkpoint (per_patch_m8 & full_window_48)
                for gran, a_dict, b_dict, key_list in (
                    ("per_patch_m8", m8_a_acc, m8_b_acc, m8_keys),
                    ("full_window_48", win_a_acc, win_b_acc, win_keys),
                ):
                    row = {"dataset": dataset, "backbone": backbone, "seed": seed, "granularity": gran}
                    for k in key_list:
                        arr_a = np.concatenate(a_dict[k])
                        arr_b = np.concatenate(b_dict[k])
                        row.update(_pair_summary(arr_a, arr_b, k))
                    b16_seed_rows.append(row)

                _clear_cuda((mdl,))
                del mdl
                print(f"  [Diag C] {dataset} {backbone} s{seed} in {time.perf_counter() - t_ck:.1f}s", flush=True)

        write_csv(out_dir / "gfull_decomposition_pb_per_seed.csv", decomp_seed_rows)
        _write_csv_union(out_dir / "gfull_block16_disp1_audit_per_seed.csv", b16_seed_rows)
        print(f"[Diag C] {dataset} complete in {time.perf_counter() - t_ds:.1f}s", flush=True)

    # Summarize across seeds -> (dataset, backbone), OVERALL_PATCH, OVERALL_ITRANS, OVERALL
    def _agg_rows(rows, group_keys, extra_fixed=None):
        grouped = {}
        for r in rows:
            grouped.setdefault(tuple(r[k] for k in group_keys), []).append(r)
        out = []
        skip = set(group_keys) | set(extra_fixed or ()) | {"seed"}
        num_cols = [c for c in rows[0] if c not in skip and isinstance(rows[0][c], (int, float, np.floating, np.integer))]
        for gk, grp in grouped.items():
            entry = {k: v for k, v in zip(group_keys, gk)}
            if extra_fixed:
                entry.update(extra_fixed)
            entry["n_seeds"] = len(grp)
            for c in num_cols:
                entry[c] = float(np.mean([r[c] for r in grp]))
            out.append(entry)
        return out

    decomp_sum = _agg_rows(decomp_seed_rows, ("dataset", "backbone"))
    for scope, filt in (("OVERALL_PATCH", "patch"), ("OVERALL_ITRANS", "itrans"), ("OVERALL", None)):
        sub = [r for r in decomp_seed_rows if filt is None or r["backbone"] == filt]
        decomp_sum.extend(_agg_rows(sub, (), {"dataset": scope, "backbone": filt if filt else "all"}))

    b16_sum = []
    for gran in ("per_patch_m8", "full_window_48"):
        gran_rows = [r for r in b16_seed_rows if r["granularity"] == gran]
        b16_sum.extend(_agg_rows(gran_rows, ("granularity", "dataset", "backbone")))
        for scope, filt in (("OVERALL_PATCH", "patch"), ("OVERALL_ITRANS", "itrans"), ("OVERALL", None)):
            sub = [r for r in gran_rows if filt is None or r["backbone"] == filt]
            b16_sum.extend(_agg_rows(sub, ("granularity",), {"dataset": scope, "backbone": filt if filt else "all"}))

    write_csv(out_dir / "gfull_decomposition_pb_per_seed.csv", decomp_seed_rows)
    write_csv(out_dir / "gfull_decomposition_pb.csv", decomp_sum)
    _write_csv_union(out_dir / "gfull_block16_disp1_audit_per_seed.csv", b16_seed_rows)
    _write_csv_union(out_dir / "gfull_block16_disp1_audit.csv", b16_sum)
    print(f"[Diag C] Complete in {time.perf_counter() - t_start:.1f}s", flush=True)


# ==============================================================================
# Diagnosis D: Dependence-Aware Partial Spearman Inference
# ==============================================================================

def _build_mbb_indices(n_win: int, block_len: int, resamples: int, seed: int):
    rng = np.random.default_rng(seed)
    length = min(block_len, n_win)
    blocks, tail = divmod(n_win, length)
    starts = rng.integers(0, n_win - length + 1, size=(resamples, blocks + bool(tail)))
    offsets = np.arange(length, dtype=np.int32)
    idx_full = (starts[:, :blocks, None] + offsets[None, None, :]).reshape(resamples, -1)
    if tail:
        tail_off = np.arange(tail, dtype=np.int32)
        idx_tail = (starts[:, -1:, None] + tail_off[None, None, :]).reshape(resamples, -1)
        return np.concatenate([idx_full, idx_tail], axis=1)
    return idx_full


def _standardize_rows(mat: np.ndarray):
    m = mat.astype(np.float64, copy=False)
    mc = m - m.mean(axis=1, keepdims=True)
    sd = np.sqrt(np.maximum((mc * mc).mean(axis=1, keepdims=True), 1e-24))
    return mc / sd


def _partial_from_std_rows(rx_s: np.ndarray, ry_s: np.ndarray, rz_s: np.ndarray):
    n = rx_s.shape[1]
    r_xy = (rx_s * ry_s).sum(axis=1) / n
    r_xz = (rx_s * rz_s).sum(axis=1) / n
    r_yz = (ry_s * rz_s).sum(axis=1) / n
    den = np.sqrt(np.maximum(1e-16, (1.0 - r_xz ** 2) * (1.0 - r_yz ** 2)))
    return np.clip((r_xy - r_xz * r_yz) / den, -0.999999999, 0.999999999)


def _circular_block_perm_partial_spearman(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    obs_rho: float,
    block_len: int,
    n_perm: int,
    seed: int,
) -> float:
    """Two-sided Circular Block Permutation empirical p-value preserving block autocorrelation."""
    n = len(x)
    length = min(block_len, n)
    rx = rankdata(x).astype(np.float64)
    ry = rankdata(y).astype(np.float64)
    rz = rankdata(z).astype(np.float64)
    rx_s = (rx - rx.mean()) / max(float(rx.std()), 1e-12)
    ry_s = (ry - ry.mean()) / max(float(ry.std()), 1e-12)
    rz_s = (rz - rz.mean()) / max(float(rz.std()), 1e-12)
    r_xz = float(np.dot(rx_s, rz_s) / n)

    rng = np.random.default_rng(seed)
    n_full, rem = divmod(n, length)
    ry_double = np.concatenate([ry_s, ry_s])
    # Build vectorized (n_perm, n) or loop chunks of 250 permutations cleanly
    perm_stats = np.empty(n_perm, dtype=np.float64)
    for r in range(n_perm):
        shift = int(rng.integers(0, n))
        shifted = ry_double[shift : shift + n]
        if rem == 0:
            blocks = [shifted[i * length : (i + 1) * length] for i in range(n_full)]
        else:
            blocks = [shifted[i * length : (i + 1) * length] for i in range(n_full)] + [shifted[n_full * length :]]
        order = rng.permutation(len(blocks))
        y_perm = np.concatenate([blocks[k] for k in order])
        r_xy = float(np.dot(rx_s, y_perm) / n)
        r_yz = float(np.dot(y_perm, rz_s) / n)
        den = np.sqrt(max(1e-16, (1.0 - r_xz ** 2) * (1.0 - r_yz ** 2)))
        perm_stats[r] = float(np.clip((r_xy - r_xz * r_yz) / den, -0.999999999, 0.999999999))

    exceed = int(np.sum(np.abs(perm_stats) >= abs(obs_rho) - 1e-12))
    return float((1 + exceed) / (n_perm + 1))


def _holm_adjust(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * pvals[idx]
        prev = max(prev, val)
        adj[idx] = min(1.0, prev)
    return adj


@torch.no_grad()
def run_diagnosis_d(out_dir: Path, device: torch.device, n_boot: int = 2000, n_perm: int = 1000):
    """Run Diagnosis D: MBB (B=96, 2000) & Circular Block Permutation (B=96, 1000) + Holm."""
    t_start = time.perf_counter()
    print(f"[Diag D] Starting block-aware partial Spearman audit (boot={n_boot}, perm={n_perm}, seed={BOOT_SEED})...", flush=True)
    ckpts = index_formal_checkpoints()

    per_seed_rows = []
    # Store per-(hop_pair, dataset, backbone) list of 3-seed boot arrays for exact hierarchical MBB CIs
    boot_pool = {}
    pairs_spec = (
        ("hop1_lam_max_vs_rel_u", "Hop1", "lam_max", "rel_u"),
        ("hop1_spec_conc_vs_rel_u", "Hop1", "spec_conc", "rel_u"),
        ("hop1_lam_max_vs_abs_u", "Hop1", "lam_max", "abs_u"),
        ("hop1_spec_conc_vs_abs_u", "Hop1", "spec_conc", "abs_u"),
        ("hop2_lam_max_vs_dmse", "Hop2", "h2_lam", "dmse"),
        ("hop2_spec_conc_vs_dmse", "Hop2", "h2_conc", "dmse"),
        ("hop2_u_trunc_err_vs_dmse", "Hop2", "h2_uerr", "dmse"),
    )

    for ds_idx, dataset in enumerate(DATASETS_H96):
        t_ds = time.perf_counter()
        bs = 16 if dataset == "Electricity" else 32
        ep = 80 if dataset == "Electricity" else 60
        st = 128 if dataset == "Electricity" else 96
        settings = Settings(ep, st, bs, 192, 0, lookback=96, horizon=96)
        series = Stage4Series(DATA_DIR, dataset, settings)
        all_ids = series.ids[2]
        n_win = len(all_ids)
        channels = series.values.shape[1]
        eval_batch = 16 if dataset == "Electricity" else (32 if dataset == "Air-Quality" else 128)
        chunk_size = 256

        chunks = []
        win_miss_list = []
        for start in range(0, n_win, chunk_size):
            c_ids = all_ids[start : start + chunk_size]
            pb_data = make_evaluation_stage4(series, BURST, 2, torch.device("cpu"), ids=c_ids, protocols=())
            chunks.append(
                {
                    "values": pb_data["values"],
                    "mask": pb_data["mask"],
                    "clean_full": pb_data["clean_full"],
                    "base_obs": pb_data["base_obs"],
                    "phase": pb_data["phase"],
                }
            )
            win_miss_list.append((1.0 - pb_data["mask"].float().mean(dim=(1, 2))).numpy())
        v_miss = np.concatenate(win_miss_list)

        # Shared dataset MBB indices & standardized rank matrix of control variable z (win_miss)
        mbb_idx = _build_mbb_indices(n_win, 96, n_boot, seed=BOOT_SEED + ds_idx)
        rz_boot_s = _standardize_rows(rankdata(v_miss[mbb_idx], axis=1))

        for backbone in BACKBONES:
            for seed in SEEDS_3:
                full_dir = ckpts[(dataset, 96, f"{backbone}_full", seed)]
                first_dir = ckpts[(dataset, 96, f"{backbone}_first", seed)]
                full_mdl, _, _ = load_formal_model(full_dir, channels, device)

                with np.load(full_dir / "windows.npz") as fz, np.load(first_dir / "windows.npz") as gz:
                    if not np.array_equal(fz["ids"], all_ids) or not np.array_equal(gz["ids"], all_ids):
                        raise ValueError(f"ID mismatch {full_dir}")
                    pb_idx_f = list(fz["views"]).index("fixed-rate/Pure-Blackout")
                    pb_idx_g = list(gz["views"]).index("fixed-rate/Pure-Blackout")
                    v_dmse = (gz["mse"][pb_idx_g] - fz["mse"][pb_idx_f]).astype(np.float64)

                lams1, concs1, relus1, absus1 = [], [], [], []
                lams2, concs2, uerrs2 = [], [], []
                for ch_d in chunks:
                    n_c = ch_d["values"].shape[0]
                    for b0 in range(0, n_c, eval_batch):
                        sl = slice(b0, b0 + eval_batch)
                        pv = ch_d["values"][sl].to(device)
                        pm = ch_d["mask"][sl].to(device)
                        ph = ch_d["phase"][sl].to(device)
                        cf = ch_d["clean_full"][sl].to(device)
                        bo = ch_d["base_obs"][sl].to(device)
                        wl, wc, wru, wau, _ = _compute_proximal_window_metrics(full_mdl, pv, pm, ph, device)
                        hl, hc, hu, _, _, _ = _compute_pb_window_spectral_and_mono(full_mdl, pv, pm, ph, cf, bo, device)
                        lams1.append(wl)
                        concs1.append(wc)
                        relus1.append(wru)
                        absus1.append(wau)
                        lams2.append(hl)
                        concs2.append(hc)
                        uerrs2.append(hu)

                arrays = {
                    "lam_max": np.concatenate(lams1),
                    "spec_conc": np.concatenate(concs1),
                    "rel_u": np.concatenate(relus1),
                    "abs_u": np.concatenate(absus1),
                    "h2_lam": np.concatenate(lams2),
                    "h2_conc": np.concatenate(concs2),
                    "h2_uerr": np.concatenate(uerrs2),
                    "dmse": v_dmse,
                }
                # Rank all variables across shared MBB replicates once per checkpoint
                std_boot = {k: _standardize_rows(rankdata(arr[mbb_idx], axis=1)) for k, arr in arrays.items()}

                for p_idx, (pair_id, hop, xk, yk) in enumerate(pairs_spec):
                    x_arr, y_arr = arrays[xk], arrays[yk]
                    r_raw, p_raw = spearmanr(x_arr, y_arr)
                    r_part, p_part_t = _partial_spearman(x_arr, y_arr, v_miss)
                    boot_r = _partial_from_std_rows(std_boot[xk], std_boot[yk], rz_boot_s)
                    ci_lo, ci_hi = np.percentile(boot_r, (2.5, 97.5))
                    perm_seed = BOOT_SEED + ds_idx * 100 + (0 if backbone == "patch" else 50) + seed * 7 + p_idx
                    p_perm = _circular_block_perm_partial_spearman(
                        x_arr, y_arr, v_miss, r_part, block_len=96, n_perm=n_perm, seed=perm_seed
                    )

                    boot_pool.setdefault((pair_id, dataset, backbone), []).append(boot_r)
                    per_seed_rows.append(
                        {
                            "pair_id": pair_id,
                            "hop": hop,
                            "dataset": dataset,
                            "backbone": backbone,
                            "seed": seed,
                            "n_windows": n_win,
                            "block_len": 96,
                            "n_boot": n_boot,
                            "n_perm": n_perm,
                            "spearman_rho": float(r_raw),
                            "partial_spearman_rho": float(r_part),
                            "t_test_p_iid": float(p_part_t),
                            "mbb_ci95_low": float(ci_lo),
                            "mbb_ci95_high": float(ci_hi),
                            "mbb_ci95_gt0": bool(ci_lo > 0),
                            "perm_p_two_sided": float(p_perm),
                        }
                    )

                _clear_cuda((full_mdl,))
                del full_mdl
        print(f"[Diag D] {dataset} complete in {time.perf_counter() - t_ds:.1f}s", flush=True)

    # Apply Holm-Bonferroni corrections:
    # 1) Global family of m=30 seeds per pair_id (controls FWER across all 30 checkpoints of a metric)
    # 2) Within-cell family of m=3 seeds per (pair_id, dataset, backbone)
    for pair_id, _, _, _ in pairs_spec:
        idxs30 = [i for i, r in enumerate(per_seed_rows) if r["pair_id"] == pair_id]
        adj30 = _holm_adjust([per_seed_rows[i]["perm_p_two_sided"] for i in idxs30])
        for i, ap in zip(idxs30, adj30):
            per_seed_rows[i]["perm_p_holm30"] = float(ap)
            per_seed_rows[i]["perm_sig_holm30"] = bool(ap < 0.05)

        for ds in DATASETS_H96:
            for bb in BACKBONES:
                idxs3 = [i for i in idxs30 if per_seed_rows[i]["dataset"] == ds and per_seed_rows[i]["backbone"] == bb]
                adj3 = _holm_adjust([per_seed_rows[i]["perm_p_two_sided"] for i in idxs3])
                for i, ap in zip(idxs3, adj3):
                    per_seed_rows[i]["perm_p_holm3"] = float(ap)
                    per_seed_rows[i]["perm_sig_holm3"] = bool(ap < 0.05)

    # Summarize per (pair_id, dataset, backbone) + OVERALL aggregations
    summary_rows = []
    group_boot_means = {}
    for pair_id, hop, _, _ in pairs_spec:
        for ds in DATASETS_H96:
            for bb in BACKBONES:
                grp = [r for r in per_seed_rows if r["pair_id"] == pair_id and r["dataset"] == ds and r["backbone"] == bb]
                b_mat = np.mean(np.stack(boot_pool[(pair_id, ds, bb)], axis=0), axis=0)
                group_boot_means[(pair_id, ds, bb)] = b_mat
                ci_lo, ci_hi = np.percentile(b_mat, (2.5, 97.5))
                summary_rows.append(
                    {
                        "pair_id": pair_id,
                        "hop": hop,
                        "dataset": ds,
                        "backbone": bb,
                        "n_windows": int(grp[0]["n_windows"]),
                        "n_seeds": len(grp),
                        "spearman_rho_mean": float(np.mean([r["spearman_rho"] for r in grp])),
                        "partial_spearman_rho_mean": float(np.mean([r["partial_spearman_rho"] for r in grp])),
                        "partial_spearman_rho_std": float(np.std([r["partial_spearman_rho"] for r in grp], ddof=1)),
                        "mbb_ci95_low": float(ci_lo),
                        "mbb_ci95_high": float(ci_hi),
                        "mbb_ci95_gt0": bool(ci_lo > 0),
                        "n_seeds_ci95_gt0": int(sum(r["mbb_ci95_gt0"] for r in grp)),
                        "n_seeds_pos": int(sum(r["partial_spearman_rho"] > 0 for r in grp)),
                        "perm_p_max": float(np.max([r["perm_p_two_sided"] for r in grp])),
                        "n_sig_perm_raw_p005": int(sum(r["perm_p_two_sided"] < 0.05 for r in grp)),
                        "n_sig_perm_holm30": int(sum(r["perm_sig_holm30"] for r in grp)),
                        "n_sig_perm_holm3": int(sum(r["perm_sig_holm3"] for r in grp)),
                        "n_sig_iid_p005": int(sum(r["t_test_p_iid"] < 0.05 for r in grp)),
                    }
                )

    cell_rows = list(summary_rows)
    for pair_id, hop, _, _ in pairs_spec:
        for scope, bb_filt in (("OVERALL_PATCH", "patch"), ("OVERALL_ITRANS", "itrans"), ("OVERALL_10GROUPS", None)):
            sub = [r for r in cell_rows if r["pair_id"] == pair_id and (bb_filt is None or r["backbone"] == bb_filt)]
            b_stack = np.stack(
                [group_boot_means[(pair_id, r["dataset"], r["backbone"])] for r in sub], axis=0
            ).mean(axis=0)
            ci_lo, ci_hi = np.percentile(b_stack, (2.5, 97.5))
            summary_rows.append(
                {
                    "pair_id": pair_id,
                    "hop": hop,
                    "dataset": scope,
                    "backbone": bb_filt if bb_filt else "all",
                    "n_windows": int(sum(r["n_windows"] for r in sub)),
                    "n_seeds": int(sum(r["n_seeds"] for r in sub)),
                    "spearman_rho_mean": float(np.mean([r["spearman_rho_mean"] for r in sub])),
                    "partial_spearman_rho_mean": float(np.mean([r["partial_spearman_rho_mean"] for r in sub])),
                    "partial_spearman_rho_std": float(np.std([r["partial_spearman_rho_mean"] for r in sub], ddof=1)),
                    "mbb_ci95_low": float(ci_lo),
                    "mbb_ci95_high": float(ci_hi),
                    "mbb_ci95_gt0": bool(ci_lo > 0),
                    "n_seeds_ci95_gt0": int(sum(r["n_seeds_ci95_gt0"] for r in sub)),
                    "n_seeds_pos": int(sum(r["n_seeds_pos"] for r in sub)),
                    "perm_p_max": float(np.max([r["perm_p_max"] for r in sub])),
                    "n_sig_perm_raw_p005": int(sum(r["n_sig_perm_raw_p005"] for r in sub)),
                    "n_sig_perm_holm30": int(sum(r["n_sig_perm_holm30"] for r in sub)),
                    "n_sig_perm_holm3": int(sum(r["n_sig_perm_holm3"] for r in sub)),
                    "n_sig_iid_p005": int(sum(r["n_sig_iid_p005"] for r in sub)),
                }
            )

    write_csv(out_dir / "prop1_block_inference_per_seed.csv", per_seed_rows)
    write_csv(out_dir / "prop1_block_inference_summary.csv", summary_rows)
    print(f"[Diag D] Wrote {len(per_seed_rows)} seed rows & {len(summary_rows)} summary rows in {time.perf_counter() - t_start:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", choices=("C", "D"), default=("C", "D"))
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--n-perm", type=int, default=1000)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    try:
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00000080)
    except Exception:
        pass

    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    torch.set_num_threads(4)

    if "C" in args.tasks:
        run_diagnosis_c(args.out, device)
    if "D" in args.tasks:
        run_diagnosis_d(args.out, device, n_boot=args.n_boot, n_perm=args.n_perm)


if __name__ == "__main__":
    main()
