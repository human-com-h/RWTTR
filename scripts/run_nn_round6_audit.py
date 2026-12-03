"""Round 6 (Final Closure) local zero-training audit for Neural Networks submission.

Strictly zero new model training, zero edits to locked historical directories,
and all outputs written exclusively to results/stage5-nn-round6-final/.

Tasks:
  A. Remark 1 Principal-Angle Rayleigh Bound & Trace-Normalized G_bar Dominance:
       - A1: Clean m=8 (Block-16 vs Dispersed-1) W_obs eigenvector principal angle
         theta = arccos(|v_A^T v_B_tilde|), exact directional Rayleigh margin Delta_dir,
         and strict principal-angle margin Delta_angle across all 30 converged H=96 Full
         checkpoints.
       - A2: Canonical [obs(8), miss(8)] reordered 16x16 trace-normalized G_bar_A vs G_bar_B
         elementwise and blockwise dominance on obs-obs, miss-miss, cross, and full blocks,
         plus exact PSD perturbation sandwiching lam(G_obs) <= lam(G_full) <= lam(G_obs) + tr(G_miss).
  B. MBB Block-Length Sensitivity Verification (B in {96, 192, 288}, resamples=2000, seed=197):
       - Main H=96 (5 datasets, 5 seeds): B=96 vs B=192
       - MeaTS 5-seed (ETTh1, Weather): B=96 vs B=192 (and SEER 5-seed if present)
       - ETTh1 L=192 H=96 (3 seeds): B in {96, 192, 288}
       - Prop 1 Hop-1 (W_full) & Hop-2 (Delta MSE) Partial Spearman (30 seeds): B=96 vs B=192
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
from scipy.stats import rankdata
import torch

from scripts.reporting.round3_analysis import _extract_metric, _load_trial_arrays
from scripts.reporting.paired_stats import paired_ci, seed_statistics
from rwttr.datasets import Stage4Series, make_evaluation_stage4
from rwttr.engine import EVALUATION_SEED, Settings
from scripts.run_diagnostics import (
    BACKBONES,
    BURST,
    DATASETS_H96,
    SEEDS_3,
    SEEDS_5,
    index_formal_checkpoints,
    load_formal_model,
    write_csv,
)
from scripts.run_nn_phase1_diagnostics import (
    _extract_fp32_inputs,
    _load_isotonic_kernels,
    _safe_eigvalsh,
)
from scripts.run_nn_round3_diagnostics import _compute_pb_window_spectral_and_mono, _partial_spearman
from scripts.benchmark_unified_latency import _compute_proximal_window_metrics
from scripts.run_nn_round5_audit import (
    BOOT_SEED,
    _build_mbb_indices,
    _partial_from_std_rows,
    _safe_eigh_top,
    _standardize_rows,
)


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DIAG_DIR = ROOT / "results" / "stage5-diagnostics"
R3S2_DIR = ROOT / "results" / "stage5-nn-round3-step2"
DEFAULT_OUT = ROOT / "results" / "stage5-nn-round6-final"


def _clear_cuda(models=()):
    for mdl in models:
        tok = getattr(mdl, "tokenizer", None)
        if tok is not None and getattr(tok, "gate", None) is not None:
            tok.gate._scan_graphs.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ==============================================================================
# Task A: Principal-Angle Rayleigh Bound & G_bar Dominance
# ==============================================================================


@torch.no_grad()
def _eval_task_a_batch(
    model,
    clean_vals: torch.Tensor,
    base_obs: torch.Tensor,
    mask_a: torch.Tensor,
    mask_b: torch.Tensor,
    phase: torch.Tensor,
    clean_p: torch.Tensor,
    idx_a: torch.Tensor,
    idx_b: torch.Tensor,
    perm_b: torch.Tensor,
    k0_a: torch.Tensor,
    k0_b: torch.Tensor,
):
    """Evaluate exact principal-angle Rayleigh bounds (8x8 W_obs) & G_bar dominance (16x16 W_full)."""
    k_a, _, w_full_a, diag_c, _, _, obs_a = _extract_fp32_inputs(model, clean_vals, mask_a, phase)
    k_b, _, w_full_b, _, _, _, obs_b = _extract_fp32_inputs(model, clean_vals, mask_b, phase)

    with torch.autocast(clean_vals.device.type, enabled=False):
        inv_root = diag_c.rsqrt()
        ka_all = k_a[clean_p] * inv_root  # (M, 16, d)
        kb_all = k_b[clean_p] * inv_root  # (M, 16, d)
        wfa_c = w_full_a[clean_p]         # (M, 16)
        wfb_c = w_full_b[clean_p]         # (M, 16)
        woa_c = wfa_c * obs_a[clean_p].float()
        wob_c = wfb_c * obs_b[clean_p].float()

        # ---- Part A1: W_obs 8x8 active submatrices matching Table S23 Panel B ----
        ka_sub = ka_all[:, idx_a, :]
        kb_sub = kb_all[:, idx_b, :]
        wa_sub = woa_c[:, idx_a]
        wb_sub = wob_c[:, idx_b]

        pos_oa = wa_sub > 0
        pos_ob = wb_sub > 0
        des_oa = torch.where(pos_oa, torch.where(pos_oa, wa_sub, 1.0).sqrt(), 0.0)[..., None] * ka_sub
        des_ob = torch.where(pos_ob, torch.where(pos_ob, wb_sub, 1.0).sqrt(), 0.0)[..., None] * kb_sub
        gamma_a = des_oa @ des_oa.transpose(-1, -2)  # (M, 8, 8)
        gamma_b = des_ob @ des_ob.transpose(-1, -2)  # (M, 8, 8)

        eff_wa = wa_sub * ka_sub.square().sum(dim=-1)
        eff_wb = wb_sub * kb_sub.square().sum(dim=-1)
        gamma0_a = (eff_wa[..., :, None] * eff_wa[..., None, :]).sqrt() * k0_a
        gamma0_b = (eff_wb[..., :, None] * eff_wb[..., None, :]).sqrt() * k0_b

        err_a = gamma_a - gamma0_a
        err_b = gamma_b - gamma0_b

        la_8 = _safe_eigvalsh(gamma_a)[..., -1].clamp_min(0.0)
        l0_b = _safe_eigvalsh(gamma0_b)[..., -1].clamp_min(0.0)
        l0_a, v_a = _safe_eigh_top(gamma0_a)
        lb_8, v_b_tilde = _safe_eigh_top(gamma_b)

        cos_th = (v_a * v_b_tilde).sum(dim=-1).abs().clamp(0.0, 1.0)
        theta = torch.acos(cos_th)
        sin_th = torch.sqrt((1.0 - cos_th * cos_th).clamp_min(0.0))

        ray_a = (v_a.unsqueeze(-2) @ err_a @ v_a.unsqueeze(-1)).squeeze(-1).squeeze(-1)
        ray_b = (v_b_tilde.unsqueeze(-2) @ err_b @ v_b_tilde.unsqueeze(-1)).squeeze(-1).squeeze(-1)

        ideal_gap = l0_a - l0_b
        actual_gap = la_8 - lb_8
        delta_dir = ideal_gap + ray_a - ray_b

        eps_a = _safe_eigvalsh(err_a).abs().max(dim=-1).values
        eps_b = _safe_eigvalsh(err_b).abs().max(dim=-1).values
        eps_diff = _safe_eigvalsh(err_a - err_b).abs().max(dim=-1).values
        eps_sum_mat = _safe_eigvalsh(err_a + err_b).abs().max(dim=-1).values

        delta_weyl = ideal_gap - (eps_a + eps_b)
        delta_angle = ideal_gap - eps_diff - sin_th * eps_sum_mat

        # Sanity invariants
        if bool((actual_gap < delta_dir - 5e-4).any()):
            max_v = float((delta_dir - actual_gap).max().item())
            raise RuntimeError(f"Rayleigh directional bound violated: {max_v}")
        ray_lhs = (ray_a - ray_b).abs()
        ray_rhs = eps_diff + sin_th * eps_sum_mat
        if bool((ray_lhs > ray_rhs + 5e-4).any()):
            max_v = float((ray_lhs - ray_rhs).max().item())
            raise RuntimeError(f"Principal-angle Rayleigh inequality violated: {max_v}")

        # ---- Part A2: Canonical [obs(8), miss(8)] 16x16 G_bar dominance under W_full ----
        pos_fa = wfa_c > 0
        pos_fb = wfb_c > 0
        des_fa = torch.where(pos_fa, torch.where(pos_fa, wfa_c, 1.0).sqrt(), 0.0)[..., None] * ka_all
        des_fb = torch.where(pos_fb, torch.where(pos_fb, wfb_c, 1.0).sqrt(), 0.0)[..., None] * kb_all
        gram_fa = des_fa @ des_fa.transpose(-1, -2)  # (M, 16, 16), already [obs(0..7), miss(8..15)]
        gram_fb = des_fb @ des_fb.transpose(-1, -2)  # (M, 16, 16)
        gram_fb_perm = gram_fb[:, perm_b][:, :, perm_b]

        tr_fa = gram_fa.diagonal(dim1=-2, dim2=-1).sum(dim=-1).clamp_min(1e-12)
        tr_fb = gram_fb_perm.diagonal(dim1=-2, dim2=-1).sum(dim=-1).clamp_min(1e-12)
        gbar_a = gram_fa / tr_fa[:, None, None]
        gbar_b = gram_fb_perm / tr_fb[:, None, None]

        tol = 1e-7
        raw_obs_ge = (gram_fa[:, :8, :8] >= gram_fb_perm[:, :8, :8] - tol)
        gbar_obs_ge = (gbar_a[:, :8, :8] >= gbar_b[:, :8, :8] - tol)
        gbar_miss_ge = (gbar_a[:, 8:, 8:] >= gbar_b[:, 8:, 8:] - tol)
        gbar_cross_ge = (gbar_a[:, :8, 8:] >= gbar_b[:, :8, 8:] - tol)
        gbar_full_ge = (gbar_a >= gbar_b - tol)

        # PSD perturbation sandwiching: lam_max(G_obs) <= lam_max(G_full) <= lam_max(G_obs) + tr(G_miss)
        lam_full_a = _safe_eigvalsh(gram_fa)[..., -1].clamp_min(0.0)
        lam_full_b = _safe_eigvalsh(gram_fb_perm)[..., -1].clamp_min(0.0)
        tr_miss_a = gram_fa[:, 8:, 8:].diagonal(dim1=-2, dim2=-1).sum(dim=-1)
        tr_miss_b = gram_fb_perm[:, 8:, 8:].diagonal(dim1=-2, dim2=-1).sum(dim=-1)
        sand_a = (la_8 <= lam_full_a + 1e-5) & (lam_full_a <= la_8 + tr_miss_a + 1e-5)
        sand_b = (lb_8 <= lam_full_b + 1e-5) & (lam_full_b <= lb_8 + tr_miss_b + 1e-5)
        sand_ok = sand_a & sand_b

        gbar_lam_a = lam_full_a / tr_fa
        gbar_lam_b = lam_full_b / tr_fb

        return {
            "theta_rad": theta.cpu().numpy().astype(np.float32),
            "sin_theta": sin_th.cpu().numpy().astype(np.float32),
            "weyl_cert": (delta_weyl > 0).cpu().numpy().astype(np.uint8),
            "angle_cert": (delta_angle > 0).cpu().numpy().astype(np.uint8),
            "dir_cert": (delta_dir > 0).cpu().numpy().astype(np.uint8),
            "actual_wobs_ge": (actual_gap >= -tol).cpu().numpy().astype(np.uint8),
            "delta_weyl": delta_weyl.cpu().numpy().astype(np.float32),
            "delta_angle": delta_angle.cpu().numpy().astype(np.float32),
            "delta_dir": delta_dir.cpu().numpy().astype(np.float32),
            "eps_diff": eps_diff.cpu().numpy().astype(np.float32),
            "eps_sum": (eps_a + eps_b).cpu().numpy().astype(np.float32),
            "sin_eps_sum": (sin_th * eps_sum_mat).cpu().numpy().astype(np.float32),
            "raw_obs_elem_ge": raw_obs_ge.float().mean(dim=(-1, -2)).cpu().numpy().astype(np.float32),
            "raw_obs_all_ge": raw_obs_ge.all(dim=-1).all(dim=-1).cpu().numpy().astype(np.uint8),
            "gbar_obs_elem_ge": gbar_obs_ge.float().mean(dim=(-1, -2)).cpu().numpy().astype(np.float32),
            "gbar_obs_all_ge": gbar_obs_ge.all(dim=-1).all(dim=-1).cpu().numpy().astype(np.uint8),
            "gbar_miss_elem_ge": gbar_miss_ge.float().mean(dim=(-1, -2)).cpu().numpy().astype(np.float32),
            "gbar_cross_elem_ge": gbar_cross_ge.float().mean(dim=(-1, -2)).cpu().numpy().astype(np.float32),
            "gbar_full_elem_ge": gbar_full_ge.float().mean(dim=(-1, -2)).cpu().numpy().astype(np.float32),
            "gbar_full_all_ge": gbar_full_ge.all(dim=-1).all(dim=-1).cpu().numpy().astype(np.uint8),
            "psd_sandwich_ok": sand_ok.cpu().numpy().astype(np.uint8),
            "raw_wfull_lam_ge": (lam_full_a >= lam_full_b - tol).cpu().numpy().astype(np.uint8),
            "gbar_wfull_lam_ge": (gbar_lam_a >= gbar_lam_b - tol).cpu().numpy().astype(np.uint8),
        }


@torch.no_grad()
def run_task_a(out_dir: Path, device: torch.device):
    t_start = time.perf_counter()
    print("[Task A] Running Remark 1 Principal-Angle Rayleigh & G_bar Dominance (30 H=96 Full ckpts)...", flush=True)
    ckpts = index_formal_checkpoints()
    iso_kernels = _load_isotonic_kernels(DIAG_DIR)

    idx_a = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7], device=device, dtype=torch.long)
    idx_b = torch.tensor([0, 2, 4, 6, 8, 10, 12, 14], device=device, dtype=torch.long)
    perm_b = torch.tensor([0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15], device=device, dtype=torch.long)
    lag_mat_a = torch.abs(idx_a[:, None] - idx_a[None, :])
    lag_mat_b = torch.abs(idx_b[:, None] - idx_b[None, :])

    t_idx = np.arange(96)
    pat_a_1d = torch.from_numpy((t_idx % 16) < 8)
    pat_b_1d = torch.from_numpy((t_idx % 2) == 0)

    keys_list = (
        "theta_rad", "sin_theta", "weyl_cert", "angle_cert", "dir_cert", "actual_wobs_ge",
        "delta_weyl", "delta_angle", "delta_dir", "eps_diff", "eps_sum", "sin_eps_sum",
        "raw_obs_elem_ge", "raw_obs_all_ge", "gbar_obs_elem_ge", "gbar_obs_all_ge",
        "gbar_miss_elem_ge", "gbar_cross_elem_ge", "gbar_full_elem_ge", "gbar_full_all_ge",
        "psd_sandwich_ok", "raw_wfull_lam_ge", "gbar_wfull_lam_ge",
    )
    seed_rows = []

    for dataset in DATASETS_H96:
        t_ds = time.perf_counter()
        bs = 16 if dataset == "Electricity" else 32
        ep = 80 if dataset == "Electricity" else 60
        st = 128 if dataset == "Electricity" else 96
        settings = Settings(ep, st, bs, 192, 0, lookback=96, horizon=96)
        series = Stage4Series(DATA_DIR, dataset, settings)
        all_ids = series.ids[2]
        channels = series.values.shape[1]
        eval_batch = 16 if dataset == "Electricity" else (32 if dataset == "Air-Quality" else 128)
        chunk_size = 256

        chunks = []
        for start in range(0, len(all_ids), chunk_size):
            c_ids = all_ids[start : start + chunk_size]
            d = make_evaluation_stage4(series, BURST, 2, torch.device("cpu"), ids=c_ids, protocols=())
            chunks.append({
                "n": len(c_ids),
                "clean_full": d["clean_full"],
                "base_obs": d["base_obs"],
                "phase": d["phase"],
            })

        for backbone in BACKBONES:
            for seed in SEEDS_3:
                ckpt_dir = ckpts[(dataset, 96, f"{backbone}_full", seed)]
                mdl, _, _ = load_formal_model(ckpt_dir, channels, device)
                mdl.tokenizer.gate.cudagraph_scan = device.type == "cuda"
                kappa0 = torch.from_numpy(iso_kernels[(dataset, backbone, seed)]).to(device)
                k0_a = kappa0[lag_mat_a]
                k0_b = kappa0[lag_mat_b]

                acc = {k: [] for k in keys_list}
                for ch_d in chunks:
                    for b0 in range(0, ch_d["n"], eval_batch):
                        sl = slice(b0, b0 + eval_batch)
                        cb = ch_d["clean_full"][sl].to(device)
                        bo = ch_d["base_obs"][sl].to(device)
                        ph = ch_d["phase"][sl].to(device)
                        clean_p = bo.transpose(1, 2).reshape(cb.shape[0], channels, -1, 16).all(-1)
                        if not clean_p.any():
                            continue
                        ma = bo & pat_a_1d[None, :, None].to(device)
                        mb = bo & pat_b_1d[None, :, None].to(device)
                        res = _eval_task_a_batch(
                            mdl, cb, bo, ma, mb, ph, clean_p, idx_a, idx_b, perm_b, k0_a, k0_b
                        )
                        for k in keys_list:
                            acc[k].append(res[k])

                cat = {k: np.concatenate(acc[k]) for k in keys_list}
                n_patches = int(cat["theta_rad"].size)
                row = {
                    "dataset": dataset,
                    "backbone": backbone,
                    "seed": seed,
                    "n_patches": n_patches,
                    "theta_rad_mean": float(cat["theta_rad"].mean()),
                    "theta_rad_p50": float(np.percentile(cat["theta_rad"], 50)),
                    "theta_rad_p90": float(np.percentile(cat["theta_rad"], 90)),
                    "sin_theta_mean": float(cat["sin_theta"].mean()),
                    "sin_theta_p50": float(np.percentile(cat["sin_theta"], 50)),
                    "sin_theta_p90": float(np.percentile(cat["sin_theta"], 90)),
                    "weyl_cert_pct": float(cat["weyl_cert"].mean() * 100.0),
                    "angle_cert_pct": float(cat["angle_cert"].mean() * 100.0),
                    "dir_cert_pct": float(cat["dir_cert"].mean() * 100.0),
                    "actual_wobs_ge_pct": float(cat["actual_wobs_ge"].mean() * 100.0),
                    "delta_weyl_mean": float(cat["delta_weyl"].mean()),
                    "delta_angle_mean": float(cat["delta_angle"].mean()),
                    "delta_dir_mean": float(cat["delta_dir"].mean()),
                    "eps_diff_mean": float(cat["eps_diff"].mean()),
                    "eps_sum_mean": float(cat["eps_sum"].mean()),
                    "sin_eps_sum_mean": float(cat["sin_eps_sum"].mean()),
                    "raw_obs_elem_ge_pct": float(cat["raw_obs_elem_ge"].mean() * 100.0),
                    "raw_obs_all_ge_pct": float(cat["raw_obs_all_ge"].mean() * 100.0),
                    "gbar_obs_elem_ge_pct": float(cat["gbar_obs_elem_ge"].mean() * 100.0),
                    "gbar_obs_all_ge_pct": float(cat["gbar_obs_all_ge"].mean() * 100.0),
                    "gbar_miss_elem_ge_pct": float(cat["gbar_miss_elem_ge"].mean() * 100.0),
                    "gbar_cross_elem_ge_pct": float(cat["gbar_cross_elem_ge"].mean() * 100.0),
                    "gbar_full_elem_ge_pct": float(cat["gbar_full_elem_ge"].mean() * 100.0),
                    "gbar_full_all_ge_pct": float(cat["gbar_full_all_ge"].mean() * 100.0),
                    "psd_sandwich_ok_pct": float(cat["psd_sandwich_ok"].mean() * 100.0),
                    "raw_wfull_lam_ge_pct": float(cat["raw_wfull_lam_ge"].mean() * 100.0),
                    "gbar_wfull_lam_ge_pct": float(cat["gbar_wfull_lam_ge"].mean() * 100.0),
                }
                seed_rows.append(row)
                _clear_cuda((mdl,))
                del mdl
        print(f"  [Task A] {dataset} complete in {time.perf_counter() - t_ds:.1f}s", flush=True)

    # Aggregate across seeds -> (dataset, backbone), OVERALL_PATCH, OVERALL_ITRANS, OVERALL
    num_cols = [c for c in seed_rows[0] if c not in {"dataset", "backbone", "seed", "n_patches"}]
    summary_rows = []
    for ds in DATASETS_H96:
        for bb in BACKBONES:
            grp = [r for r in seed_rows if r["dataset"] == ds and r["backbone"] == bb]
            entry = {"dataset": ds, "backbone": bb, "n_seeds": len(grp), "n_patches": int(sum(r["n_patches"] for r in grp))}
            for c in num_cols:
                entry[c] = float(np.mean([r[c] for r in grp]))
            summary_rows.append(entry)

    for scope, filt in (("OVERALL_PATCH", "patch"), ("OVERALL_ITRANS", "itrans"), ("OVERALL", None)):
        sub = [r for r in seed_rows if filt is None or r["backbone"] == filt]
        entry = {"dataset": scope, "backbone": filt if filt else "all", "n_seeds": len(sub), "n_patches": int(sum(r["n_patches"] for r in sub))}
        for c in num_cols:
            entry[c] = float(np.mean([r[c] for r in sub]))
        summary_rows.append(entry)

    write_csv(out_dir / "rayleigh_angle_and_gbar_dominance_per_seed.csv", seed_rows)
    write_csv(out_dir / "rayleigh_angle_and_gbar_dominance.csv", summary_rows)
    print(f"[Task A] Wrote {len(seed_rows)} seed rows & {len(summary_rows)} summary rows in {time.perf_counter() - t_start:.1f}s", flush=True)


# ==============================================================================
# Task B: MBB Block-Length Sensitivity B in {96, 192, 288}
# ==============================================================================


def _run_mbb_group(group_name, items, block_lengths, formal_idx, step2_idx, r6_dir: Path):
    """Evaluate exact paired MBB CIs from saved windows.npz across block lengths."""
    rows = []
    for ds, lookback, horizon, ctrl_src, foc_m, ctrl_m, seeds, metrics in items:
        foc_trials = {}
        ctrl_trials = {}
        for s in seeds:
            if lookback == 96:
                f_dir = formal_idx[(ds, 96, foc_m, s)]
            else:
                f_dir = step2_idx[f"{ds}_L{lookback}_h{horizon}_s{s}_{foc_m}"]

            if ctrl_src == "formal":
                c_dir = formal_idx[(ds, 96, ctrl_m, s)]
            elif ctrl_src == "step2":
                c_dir = step2_idx[f"{ds}_h96_s{s}_{ctrl_m}"] if lookback == 96 else step2_idx[f"{ds}_L{lookback}_h{horizon}_s{s}_{ctrl_m}"]
            elif ctrl_src == "r6":
                c_dir = r6_dir / f"{ds}_h96_s{s}_{ctrl_m}"
            else:
                raise ValueError(f"Unknown ctrl_src {ctrl_src}")

            foc_trials[s] = _load_trial_arrays(f_dir)
            ctrl_trials[s] = _load_trial_arrays(c_dir)

        for mkey in metrics:
            diffs, m_vals, c_vals = [], [], []
            for s in seeds:
                tm, tc = foc_trials[s], ctrl_trials[s]
                if not np.array_equal(tm["ids"], tc["ids"]) or not np.array_equal(tm["views"], tc["views"]):
                    raise ValueError(f"Window mismatch {ds} {foc_m} vs {ctrl_m} s{s}")
                mv, mm = _extract_metric(tm, mkey)
                cv, cm = _extract_metric(tc, mkey)
                diffs.append(cv - mv)
                m_vals.append(mm)
                c_vals.append(cm)
            diff_mat = np.stack(diffs, axis=0)
            stats = seed_statistics(np.asarray(m_vals, dtype=np.float64), np.asarray(c_vals, dtype=np.float64))
            for bl in block_lengths:
                ci_lo, ci_hi = paired_ci(diff_mat, bl, resamples=2000, seed=BOOT_SEED)
                rows.append({
                    "group": group_name,
                    "dataset": ds,
                    "lookback": lookback,
                    "horizon": horizon,
                    "model": foc_m,
                    "control": ctrl_m,
                    "metric": mkey,
                    "n_seeds": len(seeds),
                    "n_windows": int(diff_mat.shape[1]),
                    "block_len": int(min(bl, diff_mat.shape[1])),
                    "estimate_pct": float(stats["relative_improvement_pct"]),
                    "mean_diff": float(np.mean(c_vals) - np.mean(m_vals)),
                    "ci95_low": float(ci_lo),
                    "ci95_high": float(ci_hi),
                    "ci95_gt0": bool(ci_lo > 0),
                    "ci95_lt0": bool(ci_hi < 0),
                    "wins": int(stats["wins"]),
                    "paired_t_p": "" if stats["paired_t_p"] is None else float(stats["paired_t_p"]),
                })
    return rows


@torch.no_grad()
def _run_prop1_mbb_sensitivity(device: torch.device, block_lengths=(96, 192)):
    """Compare B=96 vs B=192 MBB 95% CIs on Hop-1 (W_full) & Hop-2 partial Spearman across 30 ckpts."""
    print("[Task B] Evaluating Prop 1 Hop-1 & Hop-2 MBB sensitivity for B in {96, 192}...", flush=True)
    ckpts = index_formal_checkpoints()
    pairs_spec = (
        ("hop1_lam_max_vs_rel_u", "Hop1", "lam_max", "rel_u"),
        ("hop1_spec_conc_vs_rel_u", "Hop1", "spec_conc", "rel_u"),
        ("hop2_lam_max_vs_dmse", "Hop2", "h2_lam", "dmse"),
        ("hop2_spec_conc_vs_dmse", "Hop2", "h2_conc", "dmse"),
        ("hop2_u_trunc_err_vs_dmse", "Hop2", "h2_uerr", "dmse"),
    )
    boot_pool = {}  # (bl, pair_id, ds, bb) -> list of 3 boot arrays
    seed_obs = {}   # (bl, pair_id, ds, bb) -> list of (obs_r, ci_gt0)

    for ds_idx, dataset in enumerate(DATASETS_H96):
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
            chunks.append({
                "values": pb_data["values"],
                "mask": pb_data["mask"],
                "clean_full": pb_data["clean_full"],
                "base_obs": pb_data["base_obs"],
                "phase": pb_data["phase"],
            })
            win_miss_list.append((1.0 - pb_data["mask"].float().mean(dim=(1, 2))).numpy())
        v_miss = np.concatenate(win_miss_list)

        mbb_by_bl = {}
        rz_by_bl = {}
        for bl in block_lengths:
            idx_m = _build_mbb_indices(n_win, bl, 2000, seed=BOOT_SEED + ds_idx)
            mbb_by_bl[bl] = idx_m
            rz_by_bl[bl] = _standardize_rows(rankdata(v_miss[idx_m], axis=1))

        for backbone in BACKBONES:
            for seed in SEEDS_3:
                full_dir = ckpts[(dataset, 96, f"{backbone}_full", seed)]
                first_dir = ckpts[(dataset, 96, f"{backbone}_first", seed)]
                full_mdl, _, _ = load_formal_model(full_dir, channels, device)
                with np.load(full_dir / "windows.npz") as fz, np.load(first_dir / "windows.npz") as gz:
                    pb_idx_f = list(fz["views"]).index("fixed-rate/Pure-Blackout")
                    pb_idx_g = list(gz["views"]).index("fixed-rate/Pure-Blackout")
                    v_dmse = (gz["mse"][pb_idx_g] - fz["mse"][pb_idx_f]).astype(np.float64)

                lams1, concs1, relus1, lams2, concs2, uerrs2 = [], [], [], [], [], []
                for ch_d in chunks:
                    n_c = ch_d["values"].shape[0]
                    for b0 in range(0, n_c, eval_batch):
                        sl = slice(b0, b0 + eval_batch)
                        pv = ch_d["values"][sl].to(device)
                        pm = ch_d["mask"][sl].to(device)
                        ph = ch_d["phase"][sl].to(device)
                        cf = ch_d["clean_full"][sl].to(device)
                        bo = ch_d["base_obs"][sl].to(device)
                        wl, wc, wru, _, _ = _compute_proximal_window_metrics(full_mdl, pv, pm, ph, device)
                        hl, hc, hu, _, _, _ = _compute_pb_window_spectral_and_mono(full_mdl, pv, pm, ph, cf, bo, device)
                        lams1.append(wl)
                        concs1.append(wc)
                        relus1.append(wru)
                        lams2.append(hl)
                        concs2.append(hc)
                        uerrs2.append(hu)

                arrays = {
                    "lam_max": np.concatenate(lams1),
                    "spec_conc": np.concatenate(concs1),
                    "rel_u": np.concatenate(relus1),
                    "h2_lam": np.concatenate(lams2),
                    "h2_conc": np.concatenate(concs2),
                    "h2_uerr": np.concatenate(uerrs2),
                    "dmse": v_dmse,
                }
                for bl in block_lengths:
                    idx_m = mbb_by_bl[bl]
                    rz_s = rz_by_bl[bl]
                    std_b = {k: _standardize_rows(rankdata(arr[idx_m], axis=1)) for k, arr in arrays.items()}
                    for pair_id, _, xk, yk in pairs_spec:
                        r_part, _ = _partial_spearman(arrays[xk], arrays[yk], v_miss)
                        boot_r = _partial_from_std_rows(std_b[xk], std_b[yk], rz_s)
                        ci_lo = float(np.percentile(boot_r, 2.5))
                        boot_pool.setdefault((bl, pair_id, dataset, backbone), []).append(boot_r)
                        seed_obs.setdefault((bl, pair_id, dataset, backbone), []).append((float(r_part), ci_lo > 0))
                _clear_cuda((full_mdl,))
                del full_mdl

    out_rows = []
    for bl in block_lengths:
        for pair_id, hop, _, _ in pairs_spec:
            for scope, bb_filt in (("OVERALL_PATCH", "patch"), ("OVERALL_ITRANS", "itrans"), ("OVERALL_10GROUPS", None)):
                bbs = [bb_filt] if bb_filt else BACKBONES
                cell_boots = []
                obs_rs = []
                gt0_cnt = 0
                n_seeds = 0
                n_wins = 0
                for ds in DATASETS_H96:
                    for bb in bbs:
                        b_cell = np.mean(np.stack(boot_pool[(bl, pair_id, ds, bb)], axis=0), axis=0)
                        cell_boots.append(b_cell)
                        s_list = seed_obs[(bl, pair_id, ds, bb)]
                        obs_rs.extend([x[0] for x in s_list])
                        gt0_cnt += sum(int(x[1]) for x in s_list)
                        n_seeds += len(s_list)
                b_all = np.mean(np.stack(cell_boots, axis=0), axis=0)
                ci_lo, ci_hi = np.percentile(b_all, (2.5, 97.5))
                out_rows.append({
                    "group": f"prop1_{hop.lower()}",
                    "dataset": scope,
                    "lookback": 96,
                    "horizon": 96,
                    "model": pair_id,
                    "control": "win_miss_ctrl",
                    "metric": "partial_spearman",
                    "n_seeds": n_seeds,
                    "n_windows": n_wins,
                    "block_len": bl,
                    "estimate_pct": float(np.mean(obs_rs)),
                    "mean_diff": float(np.mean(obs_rs)),
                    "ci95_low": float(ci_lo),
                    "ci95_high": float(ci_hi),
                    "ci95_gt0": bool(ci_lo > 0),
                    "ci95_lt0": bool(ci_hi < 0),
                    "wins": gt0_cnt,
                    "paired_t_p": "",
                })
    return out_rows


def run_task_b(out_dir: Path, device: torch.device, include_prop1: bool = True):
    t_start = time.perf_counter()
    print("[Task B] Running MBB Block-Length Sensitivity Audit (B in {96, 192, 288})...", flush=True)
    formal_idx = index_formal_checkpoints()
    step2_idx = {
        p.name: p
        for p in R3S2_DIR.iterdir()
        if p.is_dir() and (p / "windows.npz").is_file()
    }

    rows = []

    # 1. Main H=96 (L=96, H=96 -> L+H=192): B in {96, 192}
    main_items = []
    pb_rec_sf = ("Pure-Blackout/mse", "Recovery-Spike/mse", "SF-RecSpike/mse")
    pb_sf = ("Pure-Blackout/mse", "SF-RecSpike/mse")
    pb_rec = ("Pure-Blackout/mse", "Recovery-Spike/mse")
    for ds in DATASETS_H96:
        main_items.append((ds, 96, 96, "formal", "itrans_full", "itrans_linear", SEEDS_5, pb_rec_sf))
        main_items.append((ds, 96, 96, "formal", "patch_full", "patch_linear", SEEDS_5, pb_rec_sf))
        main_items.append((ds, 96, 96, "formal", "patch_full", "patch_hard", SEEDS_5, pb_sf))
        main_items.append((ds, 96, 96, "formal", "itrans_full", "itrans_hard", SEEDS_5, pb_sf))
        main_items.append((ds, 96, 96, "formal", "itrans_full", "itrans_first", SEEDS_5, pb_rec))
    rows.extend(_run_mbb_group("main_h96", main_items, (96, 192), formal_idx, step2_idx, out_dir))

    # 2. MeaTS 5-seed (ETTh1, Weather, L=96, H=96): B in {96, 192}
    meats_metrics = (
        "Pure-Blackout/mse", "Pure-Blackout/mae", "Recovery-Spike/mse",
        "Worst-Burst MAE (PB)", "SF-Clean/mse", "SF-RecSpike/mse",
    )
    meats_items = [
        (ds, 96, 96, "step2", full_m, "meats", SEEDS_5, meats_metrics)
        for ds in ("ETTh1", "Weather")
        for full_m in ("patch_full", "itrans_full")
    ]
    rows.extend(_run_mbb_group("meats_5seed", meats_items, (96, 192), formal_idx, step2_idx, out_dir))

    # Optional SEER 5-seed if already present in out_dir
    seer_ready = all((out_dir / f"{ds}_h96_s{s}_seer" / "windows.npz").is_file() for ds in ("ETTh1", "Weather") for s in SEEDS_5)
    if seer_ready:
        seer_items = [
            (ds, 96, 96, "r6", full_m, "seer", SEEDS_5, meats_metrics)
            for ds in ("ETTh1", "Weather")
            for full_m in ("patch_full", "itrans_full")
        ]
        rows.extend(_run_mbb_group("seer_5seed", seer_items, (96, 192), formal_idx, step2_idx, out_dir))
        print("  [Task B] Included completed SEER 5-seed contrasts.", flush=True)

    # 3. ETTh1 L=192 H=96 (L+H=288): B in {96, 192, 288}
    l192_items = [
        ("ETTh1", 192, 96, "step2", "patch_full", "patch_linear", SEEDS_3, pb_rec_sf),
        ("ETTh1", 192, 96, "step2", "patch_full", "patch_hard", SEEDS_3, pb_rec_sf),
        ("ETTh1", 192, 96, "step2", "itrans_full", "itrans_linear", SEEDS_3, pb_rec_sf),
    ]
    rows.extend(_run_mbb_group("l192_etth1", l192_items, (96, 192, 288), formal_idx, step2_idx, out_dir))

    # 4. Prop 1 Partial Spearman (30 ckpts): B in {96, 192}
    if include_prop1:
        rows.extend(_run_prop1_mbb_sensitivity(device, block_lengths=(96, 192)))

    write_csv(out_dir / "mbb_block_sensitivity.csv", rows)
    print(f"[Task B] Wrote {len(rows)} MBB block-sensitivity rows in {time.perf_counter() - t_start:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", choices=("A", "B"), default=("A", "B"))
    parser.add_argument("--no-prop1-mbb", action="store_true")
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

    if "A" in args.tasks:
        run_task_a(args.out, device)
    if "B" in args.tasks:
        run_task_b(args.out, device, include_prop1=not args.no_prop1_mbb)


if __name__ == "__main__":
    main()
