"""Phase 1 zero-training mechanistic & statistical diagnostics for Neural Networks revision.

Executes four self-contained diagnostic suites strictly from converged checkpoints and raw
anchor error files (no retraining, no .tex edits):
  1. Dark-patch exponential contraction verification on Pure-Blackout (30 H=96 Full ckpts).
  2. Proposition 1 per-patch (m=8: A={0..7} vs B={0,2,...,14}) and full-window
     (Block-16 vs Dispersed-1) verification under both W_obs and W_full, plus Weyl
     perturbation bounds and key-kernel positive/monotone lag summaries.
  3. Six-regime causal gate boundary probe across all 30 H=96 Full checkpoints
     comparing Dual-Ref vs Single-Ref (isolated spike, clean/noisy level shift,
     2/3-step oscillation, k=2/3/5 plateau spikes, slow ramp drift, repeated rec spikes).
  4. SensorFault-Bench 10,000-anchor paired bootstrap 95% CIs (both anchor-level and
     chronological H=96 moving-block bootstrap, B=2000, seed=197) + 3-seed paired t-tests.
"""

import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = str(_Path(__file__).resolve().parents[1])
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)

import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
from scipy.stats import ttest_rel
import torch
from torch.nn import functional as F

from scripts.reporting import sensorfault_report as sf_report
from rwttr.datasets import Stage4Series, make_evaluation_stage4
from rwttr.ablations import _causal_scan_legacy
from rwttr.engine import EVALUATION_SEED, Settings
from rwttr.solver_accel import build_sequence_50pct_masks
from scripts.train_forecast import BOOTSTRAP_SEED
from scripts.eval_sensorfault import SCENARIOS
from scripts.run_diagnostics import (
    BACKBONES,
    BURST,
    DATASETS_H96,
    SEEDS_3,
    index_formal_checkpoints,
    load_formal_model,
    write_csv,
)
from rwttr.operators import RIDGE_SCALE, _causal_scan


ROOT = Path(__file__).resolve().parents[1]
DIAG_DIR = ROOT / "results" / "stage5-diagnostics"
DEFAULT_OUT = ROOT / "results" / "stage5-nn-revision"
RESULTS = ROOT / "results"

DARK_BUCKETS = (
    ("1-4", 1, 4),
    ("5-8", 5, 8),
    ("9-16", 9, 16),
    ("17-32", 17, 32),
    (">32", 33, 10**9),
    ("ALL", 1, 10**9),
)
DARK_BUCKET_NAMES = tuple(b[0] for b in DARK_BUCKETS)


def build_revision_test_chunks(series, chunk_size=256):
    """Precompute deterministic split=2 Pure-Blackout and clean windows on CPU."""
    ids = series.ids[2]
    chunks = []
    for start in range(0, len(ids), chunk_size):
        data = make_evaluation_stage4(
            series,
            BURST,
            2,
            torch.device("cpu"),
            ids=ids[start : start + chunk_size],
            protocols=(),
        )
        chunks.append(
            {
                "ids": data["ids"],
                "pb_values": data["values"],
                "clean_full": data["clean_full"],
                "base_obs": data["base_obs"],
                "mask": data["mask"],
                "phase": data["phase"],
            }
        )
    return chunks, ids


def _extract_fp32_inputs(model, values, observed, phase):
    """Run Layer 1 gate and Layer 2 linear maps strictly in FP32."""
    tok = model.tokenizer
    batch, length, channels = values.shape
    with torch.autocast(values.device.type, enabled=False):
        values_f = values.float()
        obs_b = observed.bool()
        filled, weights, _, _ = tok.gate(values_f, obs_b)
        patches = filled.transpose(1, 2).reshape(batch, channels, -1, tok.patch)
        weights_p = weights.transpose(1, 2).reshape_as(patches).float()
        keys = tok.keys(patches[..., None]).float()
        keys = F.normalize(keys + tok.key_position.float(), dim=-1)
        targets = (tok.targets(patches[..., None]) + tok.target_position).float()
        diagonal = F.softplus(tok.raw_diagonal.float()) + 1e-3
        obs_p = obs_b.transpose(1, 2).reshape_as(patches)
        valid = obs_p.any(-1)
        anchor0 = tok.initial(phase).reshape(batch, 1, tok.width, tok.heads).float()
    return keys, targets, weights_p, diagonal, valid, anchor0, obs_p


def _compute_missing_age_patches(observed, patch_len):
    """Compute missing run-length a_t identical to ReliabilityGate.forward."""
    batch, length, channels = observed.shape
    ticks = torch.arange(1, length + 1, device=observed.device, dtype=torch.long)[None, :, None]
    last_seen = torch.where(observed, ticks, 0).cummax(dim=1).values
    missing_age = ticks - last_seen
    return missing_age.transpose(1, 2).reshape(batch, channels, -1, patch_len)


def _safe_eigvalsh(mat, chunk_size=2048, prefer_cpu=False):
    """Chunked symmetric eigvalsh with zero-matrix skip and FP64 CPU fallback."""
    orig_shape = mat.shape[:-1]
    n = mat.shape[-1]
    flat = mat.reshape(-1, n, n).float()
    total = flat.shape[0]
    if total == 0:
        return torch.zeros(orig_shape, device=mat.device, dtype=torch.float32)
    flat = 0.5 * (flat + flat.transpose(-1, -2))
    out = torch.zeros((total, n), device=mat.device, dtype=torch.float32)
    for start in range(0, total, chunk_size):
        sub = flat[start : start + chunk_size]
        nz = sub.abs().amax(dim=(-1, -2)) > 0
        if not nz.any():
            continue
        active = sub[nz]
        if prefer_cpu:
            vals = torch.linalg.eigvalsh(active.double().cpu()).float().to(mat.device)
        else:
            try:
                vals = torch.linalg.eigvalsh(active)
            except (torch.linalg.LinAlgError, torch.OutOfMemoryError, RuntimeError):
                vals = torch.linalg.eigvalsh(active.double().cpu()).float().to(mat.device)
        out[start : start + chunk_size][nz] = vals
    return out.reshape(orig_shape)


def _solve_patch_step(keys_p, targets_p, weights_p, diagonal, anchor):
    """Solve one patch exactly in FP32 via torch.linalg.solve (never inv)."""
    with torch.autocast(keys_p.device.type, enabled=False):
        inv_root = diagonal.rsqrt()[:, None]
        positive = weights_p > 0
        root = torch.where(positive, torch.where(positive, weights_p, 1.0).sqrt(), 0.0)[..., None]
        design = root * keys_p * inv_root.transpose(-1, -2)
        gram_dual = design @ design.transpose(-1, -2)
        eye_p = torch.eye(keys_p.shape[-2], device=keys_p.device, dtype=torch.float32)
        residual = targets_p - keys_p @ anchor
        r_tilde = root * residual
        sol = torch.linalg.solve(gram_dual + RIDGE_SCALE * eye_p, r_tilde)
        delta = design.transpose(-1, -2) @ sol
        h_star = anchor + inv_root * delta
        return h_star, delta, residual, gram_dual, design, r_tilde


def _pava_nonincreasing_nonneg(values):
    """Pool Adjacent Violators Algorithm for nonincreasing, nonnegative kernel."""
    blocks = [[float(v), 1] for v in values]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] < blocks[i + 1][0]:
            total_w = blocks[i][1] + blocks[i + 1][1]
            avg = (blocks[i][0] * blocks[i][1] + blocks[i + 1][0] * blocks[i + 1][1]) / total_w
            blocks[i] = [avg, total_w]
            blocks.pop(i + 1)
            if i > 0:
                i -= 1
        else:
            i += 1
    out = []
    for val, cnt in blocks:
        out.extend([max(0.0, val)] * cnt)
    return np.asarray(out, dtype=np.float32)


def _load_isotonic_kernels(diag_dir=DIAG_DIR):
    """Load per-checkpoint empirical lag cosines from key_kernel_decay.csv and fit PAVA."""
    path = diag_dir / "key_kernel_decay.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}")
    by_ckpt = {}
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            key = (row["dataset"], row["backbone"], int(row["seed"]))
            by_ckpt.setdefault(key, {})[int(row["lag"])] = float(row["cos_mean"])
    kernels = {}
    for key, lags in by_ckpt.items():
        raw = [lags[lag] for lag in range(16)]
        iso = _pava_nonincreasing_nonneg(raw)
        iso[0] = 1.0
        kernels[key] = iso
    return kernels


def _summarize_existing_key_kernel(out_dir, diag_dir=DIAG_DIR):
    """Task 2 helper: summarize positive_frac_mean for local Delta=1..6 vs full 1..15."""
    path = diag_dir / "key_kernel_summary.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}")
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    grouped = {}
    for r in rows:
        grouped.setdefault((r["dataset"], r["backbone"]), []).append(r)

    out_rows = []
    for ds in DATASETS_H96:
        for bb in BACKBONES:
            grp = grouped[(ds, bb)]
            local = [r for r in grp if 1 <= int(r["lag"]) <= 6]
            full = [r for r in grp if 1 <= int(r["lag"]) <= 15]
            out_rows.append(
                {
                    "dataset": ds,
                    "backbone": bb,
                    "n_seeds": int(grp[0]["n_seeds"]),
                    "cos_lag1": float(next(r["cos_mean"] for r in grp if int(r["lag"]) == 1)),
                    "cos_lag6": float(next(r["cos_mean"] for r in grp if int(r["lag"]) == 6)),
                    "cos_lag15": float(next(r["cos_mean"] for r in grp if int(r["lag"]) == 15)),
                    "pos_frac_local_1_6_mean": float(np.mean([float(r["positive_frac_mean"]) for r in local])),
                    "pos_frac_local_1_6_min": float(np.min([float(r["positive_frac_mean"]) for r in local])),
                    "pos_frac_full_1_15_mean": float(np.mean([float(r["positive_frac_mean"]) for r in full])),
                    "pos_frac_full_1_15_min": float(np.min([float(r["positive_frac_mean"]) for r in full])),
                    "monotone_steps_mean": float(grp[0]["monotone_steps_mean"]),
                    "lag_spearman_rho_mean": float(grp[0]["lag_spearman_rho_mean"]),
                }
            )
    # Add overall aggregates
    for scope, filt in (("ALL_PATCH", "patch"), ("ALL_ITRANS", "itrans"), ("OVERALL", None)):
        sub = [r for r in out_rows if filt is None or r["backbone"] == filt]
        out_rows.append(
            {
                "dataset": scope,
                "backbone": filt if filt else "all",
                "n_seeds": 3,
                "cos_lag1": float(np.mean([r["cos_lag1"] for r in sub])),
                "cos_lag6": float(np.mean([r["cos_lag6"] for r in sub])),
                "cos_lag15": float(np.mean([r["cos_lag15"] for r in sub])),
                "pos_frac_local_1_6_mean": float(np.mean([r["pos_frac_local_1_6_mean"] for r in sub])),
                "pos_frac_local_1_6_min": float(np.min([r["pos_frac_local_1_6_min"] for r in sub])),
                "pos_frac_full_1_15_mean": float(np.mean([r["pos_frac_full_1_15_mean"] for r in sub])),
                "pos_frac_full_1_15_min": float(np.min([r["pos_frac_full_1_15_min"] for r in sub])),
                "monotone_steps_mean": float(np.mean([r["monotone_steps_mean"] for r in sub])),
                "lag_spearman_rho_mean": float(np.mean([r["lag_spearman_rho_mean"] for r in sub])),
            }
        )
    write_csv(out_dir / "key_kernel_posfrac_summary.csv", out_rows)
    return out_rows


def _patch_metrics_from_sub(keys_sub, targets_sub, weights_sub, inv_root, anchor_sub):
    """Exact FP32 patch spectral & solver metrics on active rows (M, m, d)."""
    eye_m = torch.eye(keys_sub.shape[-2], device=keys_sub.device, dtype=torch.float32)
    pos = weights_sub > 0
    root = torch.where(pos, torch.where(pos, weights_sub, 1.0).sqrt(), 0.0)[..., None]
    k_wh = keys_sub * inv_root
    design = root * k_wh
    gram_dual = design @ design.transpose(-1, -2)
    eigs = _safe_eigvalsh(gram_dual).clamp_min(0.0)
    lam_max = eigs[..., -1]
    tr_g = eigs.sum(dim=-1)
    conc = lam_max / tr_g.clamp_min(1e-12)
    op_rel = lam_max / RIDGE_SCALE
    op_abs = (lam_max ** 1.5) / (RIDGE_SCALE * (lam_max + RIDGE_SCALE))

    r_tilde = root * (targets_sub - keys_sub @ anchor_sub)
    sol = torch.linalg.solve(gram_dual + RIDGE_SCALE * eye_m, r_tilde)
    u_star = design.transpose(-1, -2) @ sol
    u_1 = (design.transpose(-1, -2) @ r_tilde) / RIDGE_SCALE
    u_err = (u_1 - u_star).square().sum(dim=(-1, -2)).sqrt()
    u_star_norm = u_star.square().sum(dim=(-1, -2)).sqrt()
    rel_u_err = u_err / u_star_norm.clamp_min(1e-12)
    return {
        "lam_max": lam_max,
        "tr": tr_g,
        "conc": conc,
        "op_rel": op_rel,
        "op_abs": op_abs,
        "u_err": u_err,
        "rel_u_err": rel_u_err,
        "gram_dual": gram_dual,
        "k_wh": k_wh,
    }


def _eval_patch_contrast(
    keys_a, targets_a, weights_a, keys_b, targets_b, weights_b, diagonal, anchor_clean, clean_p,
    idx_a=None, idx_b=None, return_sub=False,
):
    """Evaluate single-patch m=8 contrast (A={0..7} vs B={0,2,...,14}) on shared anchor."""
    with torch.autocast(keys_a.device.type, enabled=False):
        inv_root = diagonal.rsqrt()
        ka_c = keys_a[clean_p]
        ta_c = targets_a[clean_p]
        wa_c = weights_a[clean_p]
        kb_c = keys_b[clean_p]
        tb_c = targets_b[clean_p]
        wb_c = weights_b[clean_p]
        anc_c = anchor_clean[clean_p]
        if idx_a is not None:
            ka_c, ta_c, wa_c = ka_c[:, idx_a, :], ta_c[:, idx_a, :], wa_c[:, idx_a]
        if idx_b is not None:
            kb_c, tb_c, wb_c = kb_c[:, idx_b, :], tb_c[:, idx_b, :], wb_c[:, idx_b]
        ma = _patch_metrics_from_sub(ka_c, ta_c, wa_c, inv_root, anc_c)
        mb = _patch_metrics_from_sub(kb_c, tb_c, wb_c, inv_root, anc_c)

    out = {
        "lam_max_a": ma["lam_max"].cpu().numpy(),
        "lam_max_b": mb["lam_max"].cpu().numpy(),
        "tr_a": ma["tr"].cpu().numpy(),
        "tr_b": mb["tr"].cpu().numpy(),
        "conc_a": ma["conc"].cpu().numpy(),
        "conc_b": mb["conc"].cpu().numpy(),
        "op_rel_a": ma["op_rel"].cpu().numpy(),
        "op_rel_b": mb["op_rel"].cpu().numpy(),
        "op_abs_a": ma["op_abs"].cpu().numpy(),
        "op_abs_b": mb["op_abs"].cpu().numpy(),
        "u_err_a": ma["u_err"].cpu().numpy(),
        "u_err_b": mb["u_err"].cpu().numpy(),
        "rel_u_err_a": ma["rel_u_err"].cpu().numpy(),
        "rel_u_err_b": mb["rel_u_err"].cpu().numpy(),
    }
    if return_sub:
        extras = (
            ma["gram_dual"], mb["gram_dual"],
            ma["lam_max"], mb["lam_max"],
            ma["k_wh"], mb["k_wh"],
            wa_c, wb_c,
        )
        return out, extras
    return out


def _build_block16_disp1_masks(n_win, length, n_ch, seed):
    """Vectorized equal-mass 48/96 masks matching build_sequence_50pct_masks RNG draws."""
    rng = np.random.default_rng(seed)
    shifts_b16 = rng.integers(0, 32, size=(n_win, n_ch))
    _ = rng.integers(0, 16, size=(n_win, n_ch))  # preserve RNG alignment with block8
    shifts_d1 = rng.integers(0, 2, size=(n_win, n_ch))
    base = np.arange(length, dtype=np.int64)[None, :, None]
    block16 = ((base + shifts_b16[:, None, :]) % 32) < 16
    dispersed1 = ((base + shifts_d1[:, None, :]) % 2) < 1
    return block16, dispersed1


def _eval_full_window_mask_both(model, clean_vals, mask_bool, phase, clean_wc_mask):
    """Run Layer-1 scan once per mask and evaluate both W_obs and W_full in FP32."""
    tok = model.tokenizer
    keys, targets, weights_full, diagonal, valid, anchor0, obs_p = _extract_fp32_inputs(
        model, clean_vals, mask_bool, phase
    )
    out = {}
    with torch.autocast(clean_vals.device.type, enabled=False):
        inv_root = diagonal.rsqrt()
        eye_p = torch.eye(keys.shape[-2], device=keys.device, dtype=torch.float32)
        for regime in ("W_obs", "W_full"):
            weights = weights_full * obs_p.float() if regime == "W_obs" else weights_full
            pos = weights > 0
            root = torch.where(pos, torch.where(pos, weights, 1.0).sqrt(), 0.0)[..., None]
            design = root * keys * inv_root
            gram_dual = design @ design.transpose(-1, -2)
            eigs = _safe_eigvalsh(gram_dual).clamp_min(0.0)
            lam_max = eigs[..., -1]
            tr_g = eigs.sum(dim=-1)
            active = tr_g > 1e-8
            conc = torch.where(active, lam_max / tr_g.clamp_min(1e-12), torch.zeros_like(tr_g))
            op_rel = lam_max / RIDGE_SCALE
            op_abs = (lam_max ** 1.5) / (RIDGE_SCALE * (lam_max + RIDGE_SCALE))

            a_inv = torch.linalg.solve(gram_dual + RIDGE_SCALE * eye_p, eye_p.expand_as(gram_dual))
            anchor = anchor0
            u_err_list, rel_u_err_list = [], []
            for p_idx in range(keys.shape[2]):
                r_tilde = root[:, :, p_idx] * (targets[:, :, p_idx] - keys[:, :, p_idx] @ anchor)
                sol = a_inv[:, :, p_idx] @ r_tilde
                d_p = design[:, :, p_idx]
                u_star = d_p.transpose(-1, -2) @ sol
                u_1 = (d_p.transpose(-1, -2) @ r_tilde) / RIDGE_SCALE
                u_err = (u_1 - u_star).square().sum(dim=(-1, -2)).sqrt()
                u_norm = u_star.square().sum(dim=(-1, -2)).sqrt()
                u_err_list.append(u_err)
                rel_u_err_list.append(u_err / u_norm.clamp_min(1e-12))
                coeff = anchor + inv_root[:, None] * u_star
                anchor = torch.where(
                    valid[:, :, p_idx, None, None],
                    anchor + tok.ema * (coeff - anchor),
                    anchor,
                )
            u_err_all = torch.stack(u_err_list, dim=2)
            rel_u_err_all = torch.stack(rel_u_err_list, dim=2)

            act_cnt = active.sum(dim=-1).clamp_min(1).float()
            out[regime] = {
                "lam_max": (torch.where(active, lam_max, 0.0).sum(dim=-1) / act_cnt)[clean_wc_mask].cpu().numpy(),
                "conc": (conc.sum(dim=-1) / act_cnt)[clean_wc_mask].cpu().numpy(),
                "op_rel": (torch.where(active, op_rel, 0.0).sum(dim=-1) / act_cnt)[clean_wc_mask].cpu().numpy(),
                "op_abs": (torch.where(active, op_abs, 0.0).sum(dim=-1) / act_cnt)[clean_wc_mask].cpu().numpy(),
                "u_err": u_err_all.mean(dim=-1)[clean_wc_mask].cpu().numpy(),
                "rel_u_err": rel_u_err_all.mean(dim=-1)[clean_wc_mask].cpu().numpy(),
            }
    return out


def _pair_stats(a_arr, b_arr, prefix):
    diff = a_arr - b_arr
    ratio = a_arr / np.maximum(b_arr, 1e-12)
    return {
        f"{prefix}_frac_ge": float(np.mean(diff >= -1e-7)),
        f"{prefix}_frac_gt": float(np.mean(diff > 1e-7)),
        f"{prefix}_a_median": float(np.median(a_arr)),
        f"{prefix}_b_median": float(np.median(b_arr)),
        f"{prefix}_ratio_median": float(np.median(ratio)),
        f"{prefix}_a_mean": float(np.mean(a_arr)),
        f"{prefix}_b_mean": float(np.mean(b_arr)),
    }


@torch.no_grad()
def run_tasks_1_and_2(
    ckpts,
    out_dir,
    device,
    do_t1=True,
    do_t2=True,
    datasets=DATASETS_H96,
    data_dir=ROOT / "data",
    diag_dir=DIAG_DIR,
):
    """Run Task 1 (Dark-Patch Contraction) and Task 2 (Prop 1 Per-Patch & Full-Window)."""
    dark_trial_rows = []
    prop1_patch_trial_rows = []
    prop1_win_trial_rows = []
    weyl_trial_rows = []

    if do_t2:
        _summarize_existing_key_kernel(out_dir, diag_dir)
        iso_kernels = _load_isotonic_kernels(diag_dir)
        idx_a = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7], device=device, dtype=torch.long)
        idx_b = torch.tensor([0, 2, 4, 6, 8, 10, 12, 14], device=device, dtype=torch.long)
        lag_mat_a = torch.abs(idx_a[:, None] - idx_a[None, :])
        lag_mat_b = torch.abs(idx_b[:, None] - idx_b[None, :])
        off_diag_mask = ~torch.eye(8, device=device, dtype=torch.bool)

    for dataset in datasets:
        t_ds = time.perf_counter()
        eval_batch = (
            16 if dataset == "Electricity"
            else (64 if dataset == "Air-Quality" else (128 if dataset == "Weather" else 256))
        )
        ep = 80 if dataset == "Electricity" else 60
        st = 128 if dataset == "Electricity" else 96
        bs = 16 if dataset == "Electricity" else 32
        settings = Settings(ep, st, bs, 192, 0, horizon=96)
        series = Stage4Series(data_dir, dataset, settings)
        chunks, all_ids = build_revision_test_chunks(series, chunk_size=256)
        channels = series.values.shape[1]

        if do_t2:
            b16_np, d1_np = _build_block16_disp1_masks(len(all_ids), 96, channels, seed=EVALUATION_SEED)
            mask_b16_all = torch.from_numpy(b16_np)
            mask_d1_all = torch.from_numpy(d1_np)
            # Single-patch equal-budget masks (m=8): A={0..7}, B={0,2,...,14}
            t_idx = np.arange(96)
            pat_a_1d = torch.from_numpy((t_idx % 16) < 8)
            pat_b_1d = torch.from_numpy((t_idx % 2) == 0)

        for backbone in BACKBONES:
            model_name = f"{backbone}_full"
            for seed in SEEDS_3:
                t_ckpt = time.perf_counter()
                ckpt_dir = ckpts[(dataset, 96, model_name, seed)]
                model, cfg, _ = load_formal_model(ckpt_dir, channels, device)
                if float(cfg["eta0"]) != 0.5 or float(cfg["settings"]["missing_floor"]) != 0.0:
                    raise ValueError(f"Unexpected eta0/floor in {ckpt_dir}")
                tok = model.tokenizer
                tok.gate.cudagraph_scan = device.type == "cuda"
                gamma = float(F.softplus(tok.gate.raw.float())[2].item())
                eta0 = float(tok.gate.eta0)

                # Task 1 accumulators
                t1_acc = {k: [] for k in ("a_min", "w_max", "rel_dev", "w_dev", "bound_rhs", "tight", "strict_viol", "tol_viol")}
                # Task 2 accumulators
                t2_patch_acc = {
                    reg: {k: [] for k in ("lam_max_a", "lam_max_b", "tr_a", "tr_b", "conc_a", "conc_b",
                                          "op_rel_a", "op_rel_b", "op_abs_a", "op_abs_b",
                                          "u_err_a", "u_err_b", "rel_u_err_a", "rel_u_err_b")}
                    for reg in ("W_obs", "W_full")
                }
                t2_win_acc = {
                    reg: {k: [] for k in ("lam_max_a", "lam_max_b", "conc_a", "conc_b",
                                          "op_rel_a", "op_rel_b", "op_abs_a", "op_abs_b",
                                          "u_err_a", "u_err_b", "rel_u_err_a", "rel_u_err_b")}
                    for reg in ("W_obs", "W_full")
                }
                t2_weyl_acc = {k: [] for k in (
                    "mono_viol_local", "mono_viol_full", "weyl_ideal_gap", "weyl_actual_gap",
                    "weyl_eps_a", "weyl_eps_b", "weyl_eps_sum", "weyl_eps_diff",
                    "weyl_margin_signed", "weyl_cert_ok", "entry_viol_frac", "entry_viol_norm",
                )}
                if do_t2:
                    kappa0 = torch.from_numpy(iso_kernels[(dataset, backbone, seed)]).to(device)
                    k0_a = kappa0[lag_mat_a]
                    k0_b = kappa0[lag_mat_b]

                offset_w = 0
                for chunk in chunks:
                    n_c = len(chunk["ids"])
                    for b0 in range(0, n_c, eval_batch):
                        sl = slice(b0, b0 + eval_batch)
                        b_len = len(chunk["ids"][sl])
                        ph_b = chunk["phase"][sl].to(device)

                        if do_t1:
                            vb = chunk["pb_values"][sl].to(device)
                            mb = chunk["mask"][sl].to(device)
                            keys, targets, weights_p, diagonal, valid, anchor0, _ = _extract_fp32_inputs(
                                model, vb, mb, ph_b
                            )
                            age_p = _compute_missing_age_patches(mb, tok.patch)
                            inv_root = diagonal.rsqrt()
                            kd_all = keys * inv_root

                            pos_1 = weights_p > 0
                            root_1 = torch.where(pos_1, torch.where(pos_1, weights_p, 1.0).sqrt(), 0.0)[..., None]
                            design_1 = root_1 * kd_all
                            gram_1 = design_1 @ design_1.transpose(-1, -2)
                            eye_p = torch.eye(tok.patch, device=device, dtype=torch.float32)
                            a_inv_1 = torch.linalg.solve(gram_1 + RIDGE_SCALE * eye_p, eye_p.expand_as(gram_1))

                            anchor = anchor0.expand(b_len, channels, -1, -1).clone()
                            inv_root_col = inv_root[:, None]
                            for p_idx in range(keys.shape[2]):
                                residual = targets[:, :, p_idx] - keys[:, :, p_idx] @ anchor
                                sol = a_inv_1[:, :, p_idx] @ (root_1[:, :, p_idx] * residual)
                                delta = design_1[:, :, p_idx].transpose(-1, -2) @ sol
                                h_star = anchor + inv_root_col * delta
                                dark = ~valid[:, :, p_idx]
                                if dark.any():
                                    a_min = age_p[:, :, p_idx][dark].min(dim=-1).values
                                    w_actual_max = weights_p[:, :, p_idx][dark].max(dim=-1).values
                                    w_theory = eta0 * torch.exp(-gamma * a_min.float())
                                    if float((w_actual_max - w_theory).abs().max().item()) > 1e-5:
                                        raise RuntimeError(f"w_max mismatch on {dataset} {backbone} s{seed}")

                                    h_diff = (h_star - anchor)[dark]
                                    h0_dark = anchor[dark]
                                    rel_dev = h_diff.square().sum(dim=(-1, -2)).sqrt() / (
                                        h0_dark.square().sum(dim=(-1, -2)).sqrt() + 1e-6
                                    )
                                    w_dev = delta[dark].square().sum(dim=(-1, -2)).sqrt()
                                    res_norm = residual[dark].square().sum(dim=(-1, -2)).sqrt()
                                    kd_dark = kd_all[:, :, p_idx][dark]
                                    kd_norm = _safe_eigvalsh(kd_dark @ kd_dark.transpose(-1, -2))[..., -1].clamp_min(0.0).sqrt()
                                    bound_rhs = (w_theory / RIDGE_SCALE) * kd_norm * res_norm

                                    strict_v = w_dev > bound_rhs
                                    tol_v = w_dev > (bound_rhs * (1.0 + 1e-6) + 1e-12)
                                    if tol_v.any():
                                        max_ratio = float((w_dev / bound_rhs.clamp_min(1e-12)).max().item())
                                        raise RuntimeError(
                                            f"Contraction bound violation on {dataset} {backbone} s{seed}: max_ratio={max_ratio}"
                                        )
                                    tight = torch.where(
                                        bound_rhs > 1e-12,
                                        w_dev / bound_rhs.clamp_min(1e-12),
                                        torch.zeros_like(w_dev),
                                    )
                                    t1_acc["a_min"].append(a_min.cpu().numpy().astype(np.int32))
                                    t1_acc["w_max"].append(w_theory.cpu().numpy().astype(np.float32))
                                    t1_acc["rel_dev"].append(rel_dev.cpu().numpy().astype(np.float32))
                                    t1_acc["w_dev"].append(w_dev.cpu().numpy().astype(np.float32))
                                    t1_acc["bound_rhs"].append(bound_rhs.cpu().numpy().astype(np.float32))
                                    t1_acc["tight"].append(tight.cpu().numpy().astype(np.float32))
                                    t1_acc["strict_viol"].append(strict_v.cpu().numpy().astype(np.uint8))
                                    t1_acc["tol_viol"].append(tol_v.cpu().numpy().astype(np.uint8))

                                anchor = torch.where(
                                    valid[:, :, p_idx, None, None],
                                    anchor + tok.ema * (h_star - anchor),
                                    anchor,
                                )
                            del vb, mb, keys, targets, weights_p, diagonal, valid, anchor0, age_p
                            del kd_all, pos_1, root_1, design_1, gram_1, a_inv_1, anchor

                        if do_t2:
                            cb = chunk["clean_full"][sl].to(device)
                            bo = chunk["base_obs"][sl].to(device)
                            # 2A. Clean pass -> shared causal anchor h_0 entering each patch + clean key monotonicity
                            k_c, t_c, w_c, diag_c, val_c, anc0_c, obs_p_c = _extract_fp32_inputs(
                                model, cb, bo, ph_b
                            )
                            clean_p = obs_p_c.all(-1)  # (B, C, N)
                            if clean_p.any():
                                inv_root_c = diag_c.rsqrt()
                                pos_c = w_c > 0
                                root_c = torch.where(pos_c, torch.where(pos_c, w_c, 1.0).sqrt(), 0.0)[..., None]
                                design_c = root_c * k_c * inv_root_c
                                gram_c = design_c @ design_c.transpose(-1, -2)
                                eye_p = torch.eye(tok.patch, device=device, dtype=torch.float32)
                                a_inv_c = torch.linalg.solve(gram_c + RIDGE_SCALE * eye_p, eye_p.expand_as(gram_c))

                                anchor = anc0_c.expand(b_len, channels, -1, -1).clone()
                                h0_list = []
                                inv_root_col = inv_root_c[:, None]
                                for p_idx in range(k_c.shape[2]):
                                    h0_list.append(anchor.clone())
                                    r_c = root_c[:, :, p_idx] * (t_c[:, :, p_idx] - k_c[:, :, p_idx] @ anchor)
                                    sol_c = a_inv_c[:, :, p_idx] @ r_c
                                    delta_c = design_c[:, :, p_idx].transpose(-1, -2) @ sol_c
                                    h_star = anchor + inv_root_col * delta_c
                                    anchor = torch.where(
                                        val_c[:, :, p_idx, None, None],
                                        anchor + tok.ema * (h_star - anchor),
                                        anchor,
                                    )
                                h0_clean = torch.stack(h0_list, dim=2)  # (B, C, N, d, q)

                                # Per-patch neighbor monotonicity violation rates on clean patches
                                k_unit_c = F.normalize(k_c[clean_p] * inv_root_c, dim=-1)
                                cos_mat_c = k_unit_c @ k_unit_c.transpose(-1, -2)  # (M, 16, 16)
                                lag_c = torch.stack(
                                    [
                                        torch.diagonal(cos_mat_c, offset=lag, dim1=-2, dim2=-1).mean(dim=-1)
                                        for lag in range(tok.patch)
                                    ],
                                    dim=-1,
                                )  # (M, 16)
                                mono_viol = lag_c[:, 1:] > (lag_c[:, :-1] + 1e-6)
                                t2_weyl_acc["mono_viol_local"].append(
                                    mono_viol[:, :6].float().mean(dim=-1).cpu().numpy().astype(np.float32)
                                )
                                t2_weyl_acc["mono_viol_full"].append(
                                    mono_viol.float().mean(dim=-1).cpu().numpy().astype(np.float32)
                                )
                                del k_c, t_c, w_c, val_c, anc0_c, obs_p_c, pos_c, root_c, design_c, gram_c
                                del a_inv_c, anchor, h0_list, k_unit_c, cos_mat_c, lag_c, mono_viol

                                # 2B. Single-patch equal-budget A={0..7} vs B={0,2,...,14}
                                mask_a = bo & pat_a_1d[None, :, None].to(device)
                                mask_b = bo & pat_b_1d[None, :, None].to(device)
                                k_a, t_a, w_full_a, _, _, _, obs_p_a = _extract_fp32_inputs(model, cb, mask_a, ph_b)
                                k_b, t_b, w_full_b, _, _, _, obs_p_b = _extract_fp32_inputs(model, cb, mask_b, ph_b)
                                w_obs_a = w_full_a * obs_p_a.float()
                                w_obs_b = w_full_b * obs_p_b.float()

                                res_obs, weyl_ext = _eval_patch_contrast(
                                    k_a, t_a, w_obs_a, k_b, t_b, w_obs_b, diag_c, h0_clean, clean_p,
                                    idx_a=idx_a, idx_b=idx_b, return_sub=True,
                                )
                                res_full = _eval_patch_contrast(
                                    k_a, t_a, w_full_a, k_b, t_b, w_full_b, diag_c, h0_clean, clean_p,
                                )
                                for r_name, r_dict in (("W_obs", res_obs), ("W_full", res_full)):
                                    for k_m, arr in r_dict.items():
                                        if k_m in t2_patch_acc[r_name]:
                                            t2_patch_acc[r_name][k_m].append(arr.astype(np.float32))

                                # 2C. Weyl perturbation margin & entrywise comparison reusing 8x8 tensors from 2B
                                gamma_a, gamma_b, la_8, lb_8, ka_sub, kb_sub, wa_sub, wb_sub = weyl_ext
                                eff_wa = wa_sub * ka_sub.square().sum(dim=-1)
                                eff_wb = wb_sub * kb_sub.square().sum(dim=-1)
                                gamma0_a = (eff_wa[..., :, None] * eff_wa[..., None, :]).sqrt() * k0_a
                                gamma0_b = (eff_wb[..., :, None] * eff_wb[..., None, :]).sqrt() * k0_b

                                err_a = gamma_a - gamma0_a
                                err_b = gamma_b - gamma0_b
                                eps_a = _safe_eigvalsh(err_a).abs().max(dim=-1).values
                                eps_b = _safe_eigvalsh(err_b).abs().max(dim=-1).values
                                eps_diff = _safe_eigvalsh(err_a - err_b).abs().max(dim=-1).values
                                l0_a = _safe_eigvalsh(gamma0_a)[..., -1]
                                l0_b = _safe_eigvalsh(gamma0_b)[..., -1]
                                ideal_gap = l0_a - l0_b
                                actual_gap = la_8 - lb_8
                                eps_sum = eps_a + eps_b
                                margin = ideal_gap - eps_sum
                                entry_viol = (gamma_a < (gamma_b - 1e-7))[:, off_diag_mask]
                                diff_neg = (gamma_b - gamma_a).clamp_min(0.0)
                                diff_neg_norm = _safe_eigvalsh(diff_neg, prefer_cpu=True).abs().max(dim=-1).values

                                t2_weyl_acc["weyl_ideal_gap"].append(ideal_gap.cpu().numpy().astype(np.float32))
                                t2_weyl_acc["weyl_actual_gap"].append(actual_gap.cpu().numpy().astype(np.float32))
                                t2_weyl_acc["weyl_eps_a"].append(eps_a.cpu().numpy().astype(np.float32))
                                t2_weyl_acc["weyl_eps_b"].append(eps_b.cpu().numpy().astype(np.float32))
                                t2_weyl_acc["weyl_eps_sum"].append(eps_sum.cpu().numpy().astype(np.float32))
                                t2_weyl_acc["weyl_eps_diff"].append(eps_diff.cpu().numpy().astype(np.float32))
                                t2_weyl_acc["weyl_margin_signed"].append(margin.cpu().numpy().astype(np.float32))
                                t2_weyl_acc["weyl_cert_ok"].append((margin > 0).cpu().numpy().astype(np.uint8))
                                t2_weyl_acc["entry_viol_frac"].append(entry_viol.float().mean(dim=-1).cpu().numpy().astype(np.float32))
                                t2_weyl_acc["entry_viol_norm"].append(diff_neg_norm.cpu().numpy().astype(np.float32))

                                del mask_a, mask_b, k_a, t_a, w_full_a, obs_p_a, k_b, t_b, w_full_b, obs_p_b
                                del w_obs_a, w_obs_b, h0_clean, weyl_ext, gamma_a, gamma_b, la_8, lb_8
                                del ka_sub, kb_sub, wa_sub, wb_sub, eff_wa, eff_wb, gamma0_a, gamma0_b
                                del err_a, err_b, eps_a, eps_b, eps_diff, l0_a, l0_b, diff_neg
                            else:
                                del k_c, t_c, w_c, val_c, anc0_c, obs_p_c

                            # 2D. Full-window Block-16 vs Dispersed-1 (exact 48/96 clean window-channels)
                            clean_wc = bo.all(dim=1)  # (B, C)
                            if clean_wc.any():
                                sl_global = slice(offset_w + b0, offset_w + b0 + b_len)
                                m_b16 = mask_b16_all[sl_global].to(device) & bo
                                m_d1 = mask_d1_all[sl_global].to(device) & bo
                                wb16_both = _eval_full_window_mask_both(model, cb, m_b16, ph_b, clean_wc)
                                wd1_both = _eval_full_window_mask_both(model, cb, m_d1, ph_b, clean_wc)
                                for r_name in ("W_obs", "W_full"):
                                    wb16 = wb16_both[r_name]
                                    wd1 = wd1_both[r_name]
                                    for k_m in ("lam_max", "conc", "op_rel", "op_abs", "u_err", "rel_u_err"):
                                        t2_win_acc[r_name][f"{k_m}_a"].append(wb16[k_m].astype(np.float32))
                                        t2_win_acc[r_name][f"{k_m}_b"].append(wd1[k_m].astype(np.float32))
                                del m_b16, m_d1, wb16_both, wd1_both
                            del cb, bo
                        del ph_b

                    offset_w += n_c

                # Summarize Task 1 for this checkpoint
                if do_t1:
                    a_min_arr = np.concatenate(t1_acc["a_min"])
                    w_max_arr = np.concatenate(t1_acc["w_max"])
                    rel_dev_arr = np.concatenate(t1_acc["rel_dev"])
                    w_dev_arr = np.concatenate(t1_acc["w_dev"])
                    rhs_arr = np.concatenate(t1_acc["bound_rhs"])
                    tight_arr = np.concatenate(t1_acc["tight"])
                    sv_arr = np.concatenate(t1_acc["strict_viol"])
                    tv_arr = np.concatenate(t1_acc["tol_viol"])
                    for b_name, lo, hi in DARK_BUCKETS:
                        sel = (a_min_arr >= lo) & (a_min_arr <= hi)
                        cnt = int(sel.sum())
                        if cnt == 0:
                            dark_trial_rows.append(
                                {
                                    "dataset": dataset,
                                    "backbone": backbone,
                                    "seed": seed,
                                    "gamma": gamma,
                                    "bucket": b_name,
                                    "n_dark_patches": 0,
                                    "w_max_mean": np.nan,
                                    "w_max_p50": np.nan,
                                    "w_max_p90": np.nan,
                                    "w_max_p95": np.nan,
                                    "w_max_max": np.nan,
                                    "rel_dev_mean": np.nan,
                                    "rel_dev_p50": np.nan,
                                    "rel_dev_p90": np.nan,
                                    "rel_dev_p95": np.nan,
                                    "weighted_dev_mean": np.nan,
                                    "weighted_dev_p50": np.nan,
                                    "weighted_dev_p90": np.nan,
                                    "weighted_dev_p95": np.nan,
                                    "bound_rhs_mean": np.nan,
                                    "bound_rhs_p50": np.nan,
                                    "tightness_ratio_mean": np.nan,
                                    "tightness_ratio_p50": np.nan,
                                    "tightness_ratio_max": np.nan,
                                    "strict_violations": 0,
                                    "tol_violations": 0,
                                    "bound_satisfaction_pct": 100.0,
                                }
                            )
                            continue
                        dark_trial_rows.append(
                            {
                                "dataset": dataset,
                                "backbone": backbone,
                                "seed": seed,
                                "gamma": gamma,
                                "bucket": b_name,
                                "n_dark_patches": cnt,
                                "w_max_mean": float(w_max_arr[sel].mean()),
                                "w_max_p50": float(np.percentile(w_max_arr[sel], 50)),
                                "w_max_p90": float(np.percentile(w_max_arr[sel], 90)),
                                "w_max_p95": float(np.percentile(w_max_arr[sel], 95)),
                                "w_max_max": float(w_max_arr[sel].max()),
                                "rel_dev_mean": float(rel_dev_arr[sel].mean()),
                                "rel_dev_p50": float(np.percentile(rel_dev_arr[sel], 50)),
                                "rel_dev_p90": float(np.percentile(rel_dev_arr[sel], 90)),
                                "rel_dev_p95": float(np.percentile(rel_dev_arr[sel], 95)),
                                "weighted_dev_mean": float(w_dev_arr[sel].mean()),
                                "weighted_dev_p50": float(np.percentile(w_dev_arr[sel], 50)),
                                "weighted_dev_p90": float(np.percentile(w_dev_arr[sel], 90)),
                                "weighted_dev_p95": float(np.percentile(w_dev_arr[sel], 95)),
                                "bound_rhs_mean": float(rhs_arr[sel].mean()),
                                "bound_rhs_p50": float(np.percentile(rhs_arr[sel], 50)),
                                "tightness_ratio_mean": float(tight_arr[sel].mean()),
                                "tightness_ratio_p50": float(np.percentile(tight_arr[sel], 50)),
                                "tightness_ratio_max": float(tight_arr[sel].max()),
                                "strict_violations": int(sv_arr[sel].sum()),
                                "tol_violations": int(tv_arr[sel].sum()),
                                "bound_satisfaction_pct": 100.0 * float(1.0 - tv_arr[sel].mean()),
                            }
                        )
                    del a_min_arr, w_max_arr, rel_dev_arr, w_dev_arr, rhs_arr, tight_arr, sv_arr, tv_arr
                del t1_acc

                # Summarize Task 2 for this checkpoint
                if do_t2:
                    for r_name in ("W_obs", "W_full"):
                        p_cat = {k: np.concatenate(v) for k, v in t2_patch_acc[r_name].items()}
                        p_row = {
                            "dataset": dataset,
                            "backbone": backbone,
                            "seed": seed,
                            "weight_regime": r_name,
                            "n_patches": int(len(p_cat["lam_max_a"])),
                        }
                        for m_key in ("lam_max", "conc", "op_rel", "op_abs", "u_err", "rel_u_err"):
                            p_row.update(_pair_stats(p_cat[f"{m_key}_a"], p_cat[f"{m_key}_b"], m_key))
                        prop1_patch_trial_rows.append(p_row)
                        del p_cat

                        w_cat = {k: np.concatenate(v) for k, v in t2_win_acc[r_name].items()}
                        w_row = {
                            "dataset": dataset,
                            "backbone": backbone,
                            "seed": seed,
                            "weight_regime": r_name,
                            "n_win_ch": int(len(w_cat["lam_max_a"])),
                        }
                        for m_key in ("lam_max", "conc", "op_rel", "op_abs", "u_err", "rel_u_err"):
                            w_row.update(_pair_stats(w_cat[f"{m_key}_a"], w_cat[f"{m_key}_b"], m_key))
                        prop1_win_trial_rows.append(w_row)
                        del w_cat

                    wy_cat = {k: np.concatenate(v) for k, v in t2_weyl_acc.items()}
                    weyl_trial_rows.append(
                        {
                            "dataset": dataset,
                            "backbone": backbone,
                            "seed": seed,
                            "n_patches": int(len(wy_cat["weyl_ideal_gap"])),
                            "patch_mono_viol_local_0_5_mean": float(wy_cat["mono_viol_local"].mean()),
                            "patch_mono_viol_full_0_14_mean": float(wy_cat["mono_viol_full"].mean()),
                            "weyl_ideal_gap_mean": float(wy_cat["weyl_ideal_gap"].mean()),
                            "weyl_ideal_gap_median": float(np.median(wy_cat["weyl_ideal_gap"])),
                            "weyl_actual_gap_mean": float(wy_cat["weyl_actual_gap"].mean()),
                            "weyl_actual_gap_median": float(np.median(wy_cat["weyl_actual_gap"])),
                            "weyl_eps_a_mean": float(wy_cat["weyl_eps_a"].mean()),
                            "weyl_eps_b_mean": float(wy_cat["weyl_eps_b"].mean()),
                            "weyl_eps_sum_mean": float(wy_cat["weyl_eps_sum"].mean()),
                            "weyl_eps_diff_mean": float(wy_cat["weyl_eps_diff"].mean()),
                            "weyl_margin_signed_mean": float(wy_cat["weyl_margin_signed"].mean()),
                            "weyl_margin_signed_median": float(np.median(wy_cat["weyl_margin_signed"])),
                            "weyl_strict_cert_pct": 100.0 * float(wy_cat["weyl_cert_ok"].mean()),
                            "entry_viol_frac_mean": float(wy_cat["entry_viol_frac"].mean()),
                            "entry_viol_norm_mean": float(wy_cat["entry_viol_norm"].mean()),
                        }
                    )
                    del wy_cat
                tok.gate._scan_graphs.clear()
                del t2_patch_acc, t2_win_acc, t2_weyl_acc, model
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                print(f"  [Tasks 1/2] {dataset} {backbone} s{seed} in {time.perf_counter() - t_ckpt:.1f}s", flush=True)

        del chunks
        print(f"[Tasks 1/2] Finished {dataset} in {time.perf_counter() - t_ds:.1f}s", flush=True)

    if do_t1:
        write_csv(out_dir / "dark_patch_contraction_trials.csv", dark_trial_rows)
        write_csv(out_dir / "dark_patch_contraction_summary.csv", _summarize_dark(dark_trial_rows))
    if do_t2:
        write_csv(out_dir / "prop1_patch_verification_trials.csv", prop1_patch_trial_rows)
        write_csv(out_dir / "prop1_patch_verification_summary.csv", _summarize_prop1(prop1_patch_trial_rows, "n_patches"))
        write_csv(out_dir / "prop1_window_block_vs_disp_trials.csv", prop1_win_trial_rows)
        write_csv(out_dir / "prop1_window_block_vs_disp_summary.csv", _summarize_prop1(prop1_win_trial_rows, "n_win_ch"))
        write_csv(out_dir / "prop1_weyl_trials.csv", weyl_trial_rows)
        write_csv(out_dir / "prop1_weyl_and_kernel_summary.csv", _summarize_weyl(weyl_trial_rows))


def _summarize_dark(rows):
    numeric_mean_cols = [
        "gamma", "w_max_mean", "w_max_p50", "w_max_p90", "w_max_p95", "w_max_max",
        "rel_dev_mean", "rel_dev_p50", "rel_dev_p90", "rel_dev_p95",
        "weighted_dev_mean", "weighted_dev_p50", "weighted_dev_p90", "weighted_dev_p95",
        "bound_rhs_mean", "bound_rhs_p50", "tightness_ratio_mean", "tightness_ratio_p50",
        "tightness_ratio_max", "bound_satisfaction_pct",
    ]
    out = []
    for ds in DATASETS_H96:
        for bb in BACKBONES:
            for b_name in DARK_BUCKET_NAMES:
                grp = [r for r in rows if r["dataset"] == ds and r["backbone"] == bb and r["bucket"] == b_name]
                if not grp:
                    continue
                non_empty = [r for r in grp if r["n_dark_patches"] > 0]
                entry = {
                    "dataset": ds,
                    "backbone": bb,
                    "bucket": b_name,
                    "n_seeds": len(grp),
                    "total_dark_patches": int(sum(r["n_dark_patches"] for r in grp)),
                    "total_strict_violations": int(sum(r["strict_violations"] for r in grp)),
                    "total_tol_violations": int(sum(r["tol_violations"] for r in grp)),
                }
                for col in numeric_mean_cols:
                    vals = [r[col] for r in non_empty if np.isfinite(r[col])]
                    entry[col] = float(np.mean(vals)) if vals else np.nan
                out.append(entry)
    for b_name in DARK_BUCKET_NAMES:
        grp = [r for r in rows if r["bucket"] == b_name]
        if not grp:
            continue
        non_empty = [r for r in grp if r["n_dark_patches"] > 0]
        entry = {
            "dataset": "OVERALL",
            "backbone": "all",
            "bucket": b_name,
            "n_seeds": len(grp),
            "total_dark_patches": int(sum(r["n_dark_patches"] for r in grp)),
            "total_strict_violations": int(sum(r["strict_violations"] for r in grp)),
            "total_tol_violations": int(sum(r["tol_violations"] for r in grp)),
        }
        for col in numeric_mean_cols:
            vals = [r[col] for r in non_empty if np.isfinite(r[col])]
            entry[col] = float(np.mean(vals)) if vals else np.nan
        out.append(entry)
    return out


def _summarize_prop1(rows, count_col):
    skip = {"dataset", "backbone", "seed", "weight_regime", count_col}
    metric_cols = [k for k in rows[0] if k not in skip]
    out = []
    for reg in ("W_obs", "W_full"):
        for ds in DATASETS_H96:
            for bb in BACKBONES:
                grp = [r for r in rows if r["dataset"] == ds and r["backbone"] == bb and r["weight_regime"] == reg]
                if not grp:
                    continue
                entry = {
                    "dataset": ds,
                    "backbone": bb,
                    "weight_regime": reg,
                    "n_seeds": len(grp),
                    count_col: int(grp[0][count_col]),
                }
                for col in metric_cols:
                    entry[col] = float(np.mean([r[col] for r in grp]))
                out.append(entry)
        for scope, bb_filt in (("OVERALL_PATCH", "patch"), ("OVERALL_ITRANS", "itrans"), ("OVERALL", None)):
            grp = [r for r in rows if r["weight_regime"] == reg and (bb_filt is None or r["backbone"] == bb_filt)]
            if not grp:
                continue
            entry = {
                "dataset": scope,
                "backbone": bb_filt if bb_filt else "all",
                "weight_regime": reg,
                "n_seeds": len(grp),
                count_col: int(sum(r[count_col] for r in grp)),
            }
            for col in metric_cols:
                entry[col] = float(np.mean([r[col] for r in grp]))
            out.append(entry)
    return out


def _summarize_weyl(rows):
    skip = {"dataset", "backbone", "seed", "n_patches"}
    metric_cols = [k for k in rows[0] if k not in skip]
    out = []
    for ds in DATASETS_H96:
        for bb in BACKBONES:
            grp = [r for r in rows if r["dataset"] == ds and r["backbone"] == bb]
            if not grp:
                continue
            entry = {"dataset": ds, "backbone": bb, "n_seeds": len(grp), "n_patches": int(grp[0]["n_patches"])}
            for col in metric_cols:
                entry[col] = float(np.mean([r[col] for r in grp]))
            out.append(entry)
    for scope, bb_filt in (("OVERALL_PATCH", "patch"), ("OVERALL_ITRANS", "itrans"), ("OVERALL", None)):
        grp = [r for r in rows if bb_filt is None or r["backbone"] == bb_filt]
        if not grp:
            continue
        entry = {
            "dataset": scope,
            "backbone": bb_filt if bb_filt else "all",
            "n_seeds": len(grp),
            "n_patches": int(sum(r["n_patches"] for r in grp)),
        }
        for col in metric_cols:
            entry[col] = float(np.mean([r[col] for r in grp]))
        out.append(entry)
    return out


def _build_gate_regimes():
    """Construct all 6 gate-probe regimes (10 deterministic sub-cases)."""
    obs_std = torch.ones((1, 96, 1), dtype=torch.bool)
    obs_std[:, 32:48, :] = False

    regimes = []

    # (A) Isolated single-step +4sigma recovery spike
    v_a = torch.zeros((1, 96, 1), dtype=torch.float32)
    v_a[:, 48, :] = 4.0
    regimes.append(("A_single_spike", v_a, obs_std, torch.zeros((1, 96, 1)), 48, 0))

    # (B1) Clean sustained +4sigma level shift
    v_b1 = torch.zeros((1, 96, 1), dtype=torch.float32)
    v_b1[:, 48:, :] = 4.0
    regimes.append(("B1_clean_level_shift", v_b1, obs_std, v_b1.clone(), 48, 0))

    # (B2) Noisy sustained +4sigma + N(0, 0.5^2) level shift (seed 131, 64 draws)
    rng = np.random.default_rng(EVALUATION_SEED)
    noise = torch.from_numpy(rng.normal(0.0, 0.5, size=(64, 96, 1)).astype(np.float32))
    v_b2 = torch.zeros((64, 96, 1), dtype=torch.float32)
    v_b2[:, 48:, :] = 4.0 + noise[:, 48:, :]
    x_b2 = torch.zeros((64, 96, 1), dtype=torch.float32)
    x_b2[:, 48:, :] = 4.0
    obs_b2 = obs_std.expand(64, -1, -1).clone()
    regimes.append(("B2_noisy_level_shift", v_b2, obs_b2, x_b2, 48, 0))

    # (C1) 2-step oscillating reconnection [+4, -4]
    v_c1 = torch.zeros((1, 96, 1), dtype=torch.float32)
    v_c1[:, 48, :] = 4.0
    v_c1[:, 49, :] = -4.0
    regimes.append(("C1_osc_2step", v_c1, obs_std, torch.zeros((1, 96, 1)), 48, 2))

    # (C2) 3-step oscillating reconnection [+4, -3.5, +4]
    v_c2 = torch.zeros((1, 96, 1), dtype=torch.float32)
    v_c2[:, 48, :] = 4.0
    v_c2[:, 49, :] = -3.5
    v_c2[:, 50, :] = 4.0
    regimes.append(("C2_osc_3step", v_c2, obs_std, torch.zeros((1, 96, 1)), 48, 3))

    # (D) k=2, 3, 5 constant-amplitude plateau spikes (+4sigma for k steps then 0)
    for k in (2, 3, 5):
        v_d = torch.zeros((1, 96, 1), dtype=torch.float32)
        v_d[:, 48 : 48 + k, :] = 4.0
        regimes.append((f"D_plateau_k{k}", v_d, obs_std, torch.zeros((1, 96, 1)), 48, k))

    # (E) Slow post-recovery ramp drift (+0.5sigma / step)
    v_e = torch.zeros((1, 96, 1), dtype=torch.float32)
    ramp = torch.arange(1, 96 - 48 + 1, dtype=torch.float32)[None, :, None] * 0.5
    v_e[:, 48:, :] = ramp
    regimes.append(("E_slow_ramp", v_e, obs_std, v_e.clone(), 48, 0))

    # (F) Repeated short-gap recovery spikes: gaps [24:32], [36:44], [48:56], spikes at 32, 44, 56
    obs_f = torch.ones((1, 96, 1), dtype=torch.bool)
    for s, e in ((24, 32), (36, 44), (48, 56)):
        obs_f[:, s:e, :] = False
    v_f = torch.zeros((1, 96, 1), dtype=torch.float32)
    v_f[:, 32, :] = 4.0
    v_f[:, 44, :] = -4.0
    v_f[:, 56, :] = 4.0
    regimes.append(("F_repeated_rec_spikes", v_f, obs_f, torch.zeros((1, 96, 1)), 32, 1))

    return regimes


def _recovery_slope(observed, a1_t, a2_t):
    ticks = torch.arange(1, observed.shape[1] + 1, dtype=torch.long)[None, :, None]
    last_seen = torch.where(observed, ticks, 0).cummax(dim=1).values
    missing_age = ticks - last_seen
    prev_missing = F.pad(missing_age[:, :-1], (0, 0, 1, 0))
    recovery = observed & (prev_missing > 0)
    return a1_t + a2_t * recovery.float()


@torch.no_grad()
def run_task3_gate_probes(ckpts, out_dir):
    """Run Task 3: 6-regime causal gate boundary probes across all 30 H=96 Full checkpoints."""
    regimes = _build_gate_regimes()
    trial_rows = []
    ts_acc = {}  # (dataset, backbone, regime, gate_type) -> list of (w_t, err_t)

    for dataset in DATASETS_H96:
        for backbone in BACKBONES:
            model_name = f"{backbone}_full"
            for seed in SEEDS_3:
                ckpt_dir = ckpts[(dataset, 96, model_name, seed)]
                state = torch.load(ckpt_dir / "model.pt", map_location="cpu", weights_only=True)
                itc_t = state["tokenizer.gate.intercept"].float()
                a1_t, a2_t, gam_t, kap_t = F.softplus(state["tokenizer.gate.raw"].float()).unbind()

                for r_name, vals, obs, x_true, t_rec, k_dur in regimes:
                    slope = _recovery_slope(obs, a1_t, a2_t)
                    spread_ones = torch.ones_like(vals)
                    c_dual, w_dual, _ = _causal_scan(vals, obs, slope, kap_t, itc_t)
                    c_sing, w_sing, _ = _causal_scan_legacy(vals, obs, slope, spread_ones, kap_t, itc_t)

                    for gate_type, c_out, w_out in (("Dual-Ref", c_dual, w_dual), ("Single-Ref", c_sing, w_sing)):
                        w_mean_t = w_out.mean(dim=(0, 2)).numpy()
                        err_mean_t = (c_out - x_true).abs().mean(dim=(0, 2)).numpy()
                        ts_acc.setdefault((dataset, backbone, r_name, gate_type), []).append((w_mean_t, err_mean_t))

                        post_obs = obs[0, t_rec:, 0].numpy()
                        w_post = w_mean_t[t_rec:]
                        e_post = err_mean_t[t_rec:]
                        if r_name.startswith("D_plateau_k"):
                            t_drop = t_rec + k_dur
                            after_drop = np.flatnonzero(err_mean_t[t_drop:] < 0.5)
                            drop_rec_steps = int(after_drop[0]) if len(after_drop) > 0 else (96 - t_drop)
                            e_drop0 = float(err_mean_t[t_drop])
                            e_drop1 = float(err_mean_t[t_drop + 1])
                            w_drop0 = float(w_mean_t[t_drop])
                            w_drop1 = float(w_mean_t[t_drop + 1])
                        else:
                            drop_rec_steps = np.nan
                            e_drop0 = np.nan
                            e_drop1 = np.nan
                            w_drop0 = np.nan
                            w_drop1 = np.nan

                        row = {
                            "dataset": dataset,
                            "backbone": backbone,
                            "seed": seed,
                            "regime": r_name,
                            "gate_type": gate_type,
                            "w_trec": float(w_mean_t[t_rec]),
                            "w_trec1": float(w_mean_t[t_rec + 1]),
                            "w_trec2": float(w_mean_t[t_rec + 2]),
                            "w_trec3": float(w_mean_t[t_rec + 3]),
                            "w_trec5": float(w_mean_t[t_rec + 5]),
                            "err_trec": float(err_mean_t[t_rec]),
                            "err_trec1": float(err_mean_t[t_rec + 1]),
                            "err_trec2": float(err_mean_t[t_rec + 2]),
                            "err_trec3": float(err_mean_t[t_rec + 3]),
                            "err_trec5": float(err_mean_t[t_rec + 5]),
                            "max_err_post": float(e_post.max()),
                            "mean_err_post": float(e_post.mean()),
                            "min_w_post_obs": float(w_post[post_obs].min()),
                            "mean_w_post_obs": float(w_post[post_obs].mean()),
                            "false_lock_frac_post_obs": float((w_post[post_obs] < 0.5).mean()),
                            "w_drop0": w_drop0,
                            "w_drop1": w_drop1,
                            "err_drop0": e_drop0,
                            "err_drop1": e_drop1,
                            "drop_recovery_steps": drop_rec_steps,
                            "w_f44": float(w_mean_t[44]) if r_name == "F_repeated_rec_spikes" else np.nan,
                            "w_f45": float(w_mean_t[45]) if r_name == "F_repeated_rec_spikes" else np.nan,
                            "w_f56": float(w_mean_t[56]) if r_name == "F_repeated_rec_spikes" else np.nan,
                            "w_f57": float(w_mean_t[57]) if r_name == "F_repeated_rec_spikes" else np.nan,
                            "err_f44": float(err_mean_t[44]) if r_name == "F_repeated_rec_spikes" else np.nan,
                            "err_f56": float(err_mean_t[56]) if r_name == "F_repeated_rec_spikes" else np.nan,
                        }
                        trial_rows.append(row)

    # Parity check against existing gate_shift_vs_spike_summary.csv
    ref_path = DIAG_DIR / "gate_shift_vs_spike_summary.csv"
    if ref_path.is_file():
        with ref_path.open(encoding="utf-8", newline="") as f:
            ref_idx = {(r["dataset"], r["backbone"]): r for r in csv.DictReader(f)}
        for (ds, bb), ref in ref_idx.items():
            a_d = [r for r in trial_rows if r["dataset"] == ds and r["backbone"] == bb and r["regime"] == "A_single_spike" and r["gate_type"] == "Dual-Ref"]
            b_d = [r for r in trial_rows if r["dataset"] == ds and r["backbone"] == bb and r["regime"] == "B1_clean_level_shift" and r["gate_type"] == "Dual-Ref"]
            b_s = [r for r in trial_rows if r["dataset"] == ds and r["backbone"] == bb and r["regime"] == "B1_clean_level_shift" and r["gate_type"] == "Single-Ref"]
            diff_a = abs(float(np.mean([r["w_trec"] for r in a_d])) - float(ref["dual_spike_w_trec"]))
            diff_bd = abs(float(np.mean([r["w_trec1"] for r in b_d])) - float(ref["dual_shift_w_trec1"]))
            diff_bs = abs(float(np.mean([r["w_trec1"] for r in b_s])) - float(ref["single_shift_w_trec1"]))
            if max(diff_a, diff_bd, diff_bs) > 1e-6:
                raise RuntimeError(f"Task 3 parity check failed on {ds} {bb}: {diff_a}, {diff_bd}, {diff_bs}")

    # Summary CSV (by dataset/backbone/regime/gate_type + OVERALL/regime/gate_type)
    skip = {"dataset", "backbone", "seed", "regime", "gate_type"}
    metric_cols = [k for k in trial_rows[0] if k not in skip]
    summary_rows = []
    regime_names = [r[0] for r in regimes]
    for r_name in regime_names:
        for gate_type in ("Dual-Ref", "Single-Ref"):
            for ds in DATASETS_H96:
                for bb in BACKBONES:
                    grp = [
                        r for r in trial_rows
                        if r["dataset"] == ds and r["backbone"] == bb and r["regime"] == r_name and r["gate_type"] == gate_type
                    ]
                    entry = {"dataset": ds, "backbone": bb, "regime": r_name, "gate_type": gate_type, "n_seeds": len(grp)}
                    for col in metric_cols:
                        vals = [r[col] for r in grp if np.isfinite(r[col])]
                        entry[col] = float(np.mean(vals)) if vals else np.nan
                    summary_rows.append(entry)
            grp_all = [r for r in trial_rows if r["regime"] == r_name and r["gate_type"] == gate_type]
            entry = {"dataset": "OVERALL", "backbone": "all", "regime": r_name, "gate_type": gate_type, "n_seeds": len(grp_all)}
            for col in metric_cols:
                vals = [r[col] for r in grp_all if np.isfinite(r[col])]
                entry[col] = float(np.mean(vals)) if vals else np.nan
            summary_rows.append(entry)

    # Time-series summary (mean across all 30 checkpoints + per dataset-backbone) for t=20..70
    ts_rows = []
    for r_name in regime_names:
        for gate_type in ("Dual-Ref", "Single-Ref"):
            all_w = np.stack([np.mean([pair[0] for pair in ts_acc[(ds, bb, r_name, gate_type)]], axis=0)
                              for ds in DATASETS_H96 for bb in BACKBONES], axis=0).mean(axis=0)
            all_e = np.stack([np.mean([pair[1] for pair in ts_acc[(ds, bb, r_name, gate_type)]], axis=0)
                              for ds in DATASETS_H96 for bb in BACKBONES], axis=0).mean(axis=0)
            for t_step in range(20, 72):
                ts_rows.append(
                    {
                        "scope": "OVERALL_30CKPT",
                        "regime": r_name,
                        "gate_type": gate_type,
                        "step": t_step,
                        "w_obs_mean": float(all_w[t_step]),
                        "abs_b_err_mean": float(all_e[t_step]),
                    }
                )

    write_csv(out_dir / "gate_6case_trials.csv", trial_rows)
    write_csv(out_dir / "gate_6case_summary.csv", summary_rows)
    write_csv(out_dir / "gate_6case_timeseries.csv", ts_rows)
    print(f"[Task 3 Gate Probes] Wrote {len(trial_rows)} rows (parity verified <1e-6)", flush=True)


def _sf_metric_from_means(clean_m, fault_m, metric):
    """Compute SensorFault metric from replicate mean arrays (...,) and (..., 8)."""
    spike_idx = SCENARIOS.index("spike")
    miss_idx = SCENARIOS.index("missing_data")
    if metric == "clean_mse":
        return clean_m
    if metric == "spike_mse":
        return fault_m[..., spike_idx]
    if metric == "sync_gap_mse":
        return fault_m[..., miss_idx]
    ratios = fault_m / clean_m[..., None]
    if metric == "spike_mse_ratio":
        return ratios[..., spike_idx]
    if metric == "D_mean":
        return ratios.mean(axis=-1)
    if metric == "D_w":
        return ratios.max(axis=-1)
    raise ValueError(f"Unknown SF metric: {metric}")


def run_task4_sensorfault_bootstrap(out_dir):
    """Task 4: SensorFault-Bench 10,000-anchor paired bootstrap 95% CIs (B=2000, seed=197)."""
    returned = RESULTS / "stage45-batches" / "returned"
    roots = [
        RESULTS / "stage45-sensorfault-canonical",
        RESULTS / "stage45-sensorfault-local-priority",
        *returned.glob("*/results/sensorfault"),
    ]
    records = sf_report.collect(roots, require_complete=True)
    if len(records) != 54:
        raise RuntimeError(f"Expected 54 complete SensorFault trials, got {len(records)}")

    # Load raw 10,000-anchor errors across all 54 trials
    trial_dirs = {}
    for root in roots:
        if not root.is_dir():
            continue
        for d in root.iterdir():
            if (d / "result.json").is_file() and (d / "anchors.npz").is_file():
                cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
                trial_dirs[(cfg["condition"], cfg["model"], int(cfg["seed"]))] = d

    raw_clean = {}
    raw_fault = {}
    sample_ids = None
    for key, d in trial_dirs.items():
        with np.load(d / "anchors.npz") as z:
            if sample_ids is None:
                sample_ids = z["sample_ids"].astype(np.int64)
            elif not np.array_equal(sample_ids, z["sample_ids"]):
                raise ValueError(f"Anchor mismatch at {d}")
            raw_clean[key] = z["clean_mse"].astype(np.float64)
            raw_fault[key] = z["fault_mse"].astype(np.float64)

    # Precompute chronological time offsets for MBB (block length L=96)
    n_anchors = len(sample_ids)
    t_offsets = sample_ids - int(sample_ids.min())
    t_span = int(t_offsets.max()) + 1
    tick_counts = np.bincount(t_offsets, minlength=t_span).astype(np.float64)
    block_len = 96
    n_blocks, tail_len = divmod(t_span, block_len)

    resamples = 2000
    rng_anchor = np.random.default_rng(BOOTSTRAP_SEED)
    anchor_idx = rng_anchor.integers(0, n_anchors, size=(resamples, n_anchors), dtype=np.int32)

    rng_mbb = np.random.default_rng(BOOTSTRAP_SEED)
    mbb_starts = rng_mbb.integers(0, t_span - block_len + 1, size=(resamples, n_blocks + int(tail_len > 0)))

    # Precompute MBB count totals per replicate
    cum_counts = np.pad(np.cumsum(tick_counts), (1, 0))
    mbb_tot_counts = (cum_counts[mbb_starts[:, :n_blocks] + block_len] - cum_counts[mbb_starts[:, :n_blocks]]).sum(axis=1)
    if tail_len:
        mbb_tot_counts += cum_counts[mbb_starts[:, -1] + tail_len] - cum_counts[mbb_starts[:, -1]]

    def _compute_boot_means(key):
        c_vec = raw_clean[key]
        f_mat = raw_fault[key]  # (8, 10000)
        # Anchor bootstrap in chunks to bound RAM
        c_anc = np.empty(resamples, dtype=np.float64)
        f_anc = np.empty((resamples, 8), dtype=np.float64)
        for s0 in range(0, resamples, 200):
            sl = slice(s0, s0 + 200)
            idx_chunk = anchor_idx[sl]
            c_anc[sl] = c_vec[idx_chunk].mean(axis=1)
            f_anc[sl] = f_mat[:, idx_chunk].mean(axis=2).T

        # Chronological MBB
        tick_c = np.bincount(t_offsets, weights=c_vec, minlength=t_span)
        cum_c = np.pad(np.cumsum(tick_c), (1, 0))
        tot_c = (cum_c[mbb_starts[:, :n_blocks] + block_len] - cum_c[mbb_starts[:, :n_blocks]]).sum(axis=1)
        if tail_len:
            tot_c += cum_c[mbb_starts[:, -1] + tail_len] - cum_c[mbb_starts[:, -1]]
        c_mbb = tot_c / mbb_tot_counts

        f_mbb = np.empty((resamples, 8), dtype=np.float64)
        for j in range(8):
            tick_f = np.bincount(t_offsets, weights=f_mat[j], minlength=t_span)
            cum_f = np.pad(np.cumsum(tick_f), (1, 0))
            tot_f = (cum_f[mbb_starts[:, :n_blocks] + block_len] - cum_f[mbb_starts[:, :n_blocks]]).sum(axis=1)
            if tail_len:
                tot_f += cum_f[mbb_starts[:, -1] + tail_len] - cum_f[mbb_starts[:, -1]]
            f_mbb[:, j] = tot_f / mbb_tot_counts

        return (c_anc, f_anc), (c_mbb, f_mbb)

    boot_cache = {}
    for key in trial_dirs:
        boot_cache[key] = _compute_boot_means(key)

    # Parity check against paper/tables/sensorfault_paired.csv
    sf_paired_ref = {}
    ref_csv = ROOT / "paper" / "tables" / "sensorfault_paired.csv"
    if ref_csv.is_file():
        with ref_csv.open(encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                sf_paired_ref[(r["condition"], r["model"], r["control"], r["metric"])] = r

    metrics_list = ("spike_mse_ratio", "D_mean", "D_w", "sync_gap_mse", "clean_mse", "spike_mse")
    rows = []
    for cond in ("clean", "robust"):
        for full_model in ("patch_full", "itrans_full"):
            matched_lin = "patch_linear" if full_model == "patch_full" else "itrans_linear"
            controls = (matched_lin, "patch_hard", "dlinear", "crib", "crest_ralw", "timeflies")
            for ctrl in controls:
                for metric in metrics_list:
                    full_vals = np.array([records[(cond, full_model, s)][metric] for s in SEEDS_3], dtype=np.float64)
                    ctrl_vals = np.array([records[(cond, ctrl, s)][metric] for s in SEEDS_3], dtype=np.float64)
                    diffs_seed = ctrl_vals - full_vals
                    rel_pct = float(100.0 * np.mean(diffs_seed / ctrl_vals))
                    p_val = float(ttest_rel(ctrl_vals, full_vals).pvalue)

                    # Verify against existing sensorfault_paired.csv
                    ref = sf_paired_ref.get((cond, full_model, ctrl, metric))
                    if ref is not None and ref["paired_t_p"]:
                        if abs(p_val - float(ref["paired_t_p"])) > 1e-8 or abs(float(full_vals.mean()) - float(ref["model_mean"])) > 1e-9:
                            raise RuntimeError(f"SensorFault parity mismatch on {(cond, full_model, ctrl, metric)}")

                    # Anchor-level and MBB bootstrap diffs (averaged across 3 seeds per replicate)
                    anc_diffs = np.mean(
                        [
                            _sf_metric_from_means(*boot_cache[(cond, ctrl, s)][0], metric)
                            - _sf_metric_from_means(*boot_cache[(cond, full_model, s)][0], metric)
                            for s in SEEDS_3
                        ],
                        axis=0,
                    )
                    mbb_diffs = np.mean(
                        [
                            _sf_metric_from_means(*boot_cache[(cond, ctrl, s)][1], metric)
                            - _sf_metric_from_means(*boot_cache[(cond, full_model, s)][1], metric)
                            for s in SEEDS_3
                        ],
                        axis=0,
                    )
                    anc_lo, anc_hi = np.percentile(anc_diffs, (2.5, 97.5))
                    mbb_lo, mbb_hi = np.percentile(mbb_diffs, (2.5, 97.5))

                    rows.append(
                        {
                            "condition": cond,
                            "model": full_model,
                            "control": ctrl,
                            "metric": metric,
                            "n_seeds": 3,
                            "n_anchors": n_anchors,
                            "full_mean": float(full_vals.mean()),
                            "full_std": float(full_vals.std(ddof=1)),
                            "control_mean": float(ctrl_vals.mean()),
                            "control_std": float(ctrl_vals.std(ddof=1)),
                            "mean_improvement": float(diffs_seed.mean()),
                            "relative_improvement_pct": rel_pct,
                            "wins": int((diffs_seed > 0).sum()),
                            "paired_t_p": p_val,
                            "anchor_ci95_low": float(anc_lo),
                            "anchor_ci95_high": float(anc_hi),
                            "anchor_ci_gt0": bool(anc_lo > 0.0),
                            "anchor_ci_lt0": bool(anc_hi < 0.0),
                            "mbb_ci95_low": float(mbb_lo),
                            "mbb_ci95_high": float(mbb_hi),
                            "mbb_ci_gt0": bool(mbb_lo > 0.0),
                            "mbb_ci_lt0": bool(mbb_hi < 0.0),
                            "mbb_block_len": block_len,
                            "bootstrap_resamples": resamples,
                            "bootstrap_seed": BOOTSTRAP_SEED,
                        }
                    )

    write_csv(out_dir / "sensorfault_bootstrap_paired.csv", rows)
    print(f"[Task 4 SensorFault Bootstrap] Wrote {len(rows)} rows (54 trials, parity verified)", flush=True)


def _index_ckpt_dir(ckpt_dir):
    """Index {dataset}_{backbone}_s{seed} checkpoint directories for batch/flat layouts."""
    ckpts = {}
    for trial_dir in sorted(ckpt_dir.iterdir()):
        if not trial_dir.is_dir():
            continue
        ckpt = trial_dir / "model.pt"
        cfg_path = trial_dir / "config.json"
        if ckpt.is_file() and cfg_path.is_file():
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            key = (cfg["dataset"], int(cfg["horizon"]), cfg["model"], int(cfg["seed"]))
            ckpts[key] = trial_dir
    return ckpts


def _read_typed_csv(path, int_cols, str_cols):
    with path.open(encoding="utf-8", newline="") as f:
        rows = []
        for r in csv.DictReader(f):
            out = {}
            for k, v in r.items():
                if k in str_cols:
                    out[k] = v
                elif k in int_cols:
                    out[k] = int(float(v))
                else:
                    out[k] = float(v) if v not in ("", "nan", "NaN", "None") else np.nan
            rows.append(out)
        return rows


def merge_worker_outputs(worker_dirs, out_dir, diag_dir=DIAG_DIR):
    """Merge multi-GPU worker trial CSVs and recompute pooled summaries."""
    out_dir.mkdir(parents=True, exist_ok=True)
    _summarize_existing_key_kernel(out_dir, diag_dir)

    def _collect(filename, int_cols, str_cols):
        merged = []
        for w_dir in worker_dirs:
            p = w_dir / filename
            if p.is_file():
                merged.extend(_read_typed_csv(p, int_cols, str_cols))
        return merged

    dark_rows = _collect(
        "dark_patch_contraction_trials.csv",
        {"seed", "n_dark_patches", "strict_violations", "tol_violations"},
        {"dataset", "backbone", "bucket"},
    )
    dark_rows.sort(key=lambda r: (
        DATASETS_H96.index(r["dataset"]), BACKBONES.index(r["backbone"]), r["seed"], DARK_BUCKET_NAMES.index(r["bucket"])
    ))
    write_csv(out_dir / "dark_patch_contraction_trials.csv", dark_rows)
    write_csv(out_dir / "dark_patch_contraction_summary.csv", _summarize_dark(dark_rows))

    p_patch = _collect(
        "prop1_patch_verification_trials.csv",
        {"seed", "n_patches"},
        {"dataset", "backbone", "weight_regime"},
    )
    p_patch.sort(key=lambda r: (
        DATASETS_H96.index(r["dataset"]), BACKBONES.index(r["backbone"]), r["seed"], ("W_obs", "W_full").index(r["weight_regime"])
    ))
    write_csv(out_dir / "prop1_patch_verification_trials.csv", p_patch)
    write_csv(out_dir / "prop1_patch_verification_summary.csv", _summarize_prop1(p_patch, "n_patches"))

    p_win = _collect(
        "prop1_window_block_vs_disp_trials.csv",
        {"seed", "n_win_ch"},
        {"dataset", "backbone", "weight_regime"},
    )
    p_win.sort(key=lambda r: (
        DATASETS_H96.index(r["dataset"]), BACKBONES.index(r["backbone"]), r["seed"], ("W_obs", "W_full").index(r["weight_regime"])
    ))
    write_csv(out_dir / "prop1_window_block_vs_disp_trials.csv", p_win)
    write_csv(out_dir / "prop1_window_block_vs_disp_summary.csv", _summarize_prop1(p_win, "n_win_ch"))

    wy_rows = _collect("prop1_weyl_trials.csv", {"seed", "n_patches"}, {"dataset", "backbone"})
    wy_rows.sort(key=lambda r: (DATASETS_H96.index(r["dataset"]), BACKBONES.index(r["backbone"]), r["seed"]))
    write_csv(out_dir / "prop1_weyl_trials.csv", wy_rows)
    write_csv(out_dir / "prop1_weyl_and_kernel_summary.csv", _summarize_weyl(wy_rows))
    print(
        f"[Merge] dark={len(dark_rows)}, patch={len(p_patch)}, win={len(p_win)}, weyl={len(wy_rows)} -> {out_dir}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--tasks", nargs="+", type=int, choices=(1, 2, 3, 4), default=(1, 2, 3, 4))
    parser.add_argument("--datasets", nargs="+", choices=DATASETS_H96, default=DATASETS_H96)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--diag-dir", type=Path, default=DIAG_DIR)
    parser.add_argument("--ckpt-dir", type=Path, default=None)
    parser.add_argument("--merge-workers", nargs="+", type=Path, default=None)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    if args.merge_workers:
        merge_worker_outputs(args.merge_workers, args.output, diag_dir=args.diag_dir)
        return

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    ckpts = _index_ckpt_dir(args.ckpt_dir) if args.ckpt_dir is not None else index_formal_checkpoints()
    print(f"Indexed {len(ckpts)} formal checkpoints; running tasks {args.tasks} on {device}", flush=True)

    t0 = time.perf_counter()
    if 3 in args.tasks:
        run_task3_gate_probes(ckpts, args.output)
    if 4 in args.tasks:
        run_task4_sensorfault_bootstrap(args.output)
    do_t1 = 1 in args.tasks
    do_t2 = 2 in args.tasks
    if do_t1 or do_t2:
        run_tasks_1_and_2(
            ckpts,
            args.output,
            device,
            do_t1=do_t1,
            do_t2=do_t2,
            datasets=tuple(args.datasets),
            data_dir=args.data_dir,
            diag_dir=args.diag_dir,
        )
    print(f"All requested tasks finished in {time.perf_counter() - t0:.1f}s -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
