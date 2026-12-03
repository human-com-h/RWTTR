"""Step 1 zero-training deep diagnostics & numerical/latency benchmarks for Neural Networks Round 3.

Strictly no model training, no .tex edits, no edits to 论文任务清单.md or historical results.
All outputs are written to results/stage5-nn-round3-step1/.

Tasks:
  1. Air-Quality native missingness heavy-tail stats + native subset evaluation +
     5-axis full-grid OOD stress tests (ETTh1, Weather, Air-Quality; 11 models x 3 seeds).
  2. Proposition 1 Weyl-stratified forecast gain (5 datasets x 2 backbones x 3 seeds = 30 pairs)
     + Pure-Blackout spectral-error Spearman & partial Spearman correlations.
  3. Layer 1 window initialization boundary diagnostics (Zero-Init vs First-Valid-Init vs
     Warm-Start-Init): 4-view accuracy, overlap boundary weight drift, t=0 +4sigma spike probe.
  4. Batched Cholesky vs solve(A, I) vs sequential solve(A, rhs) numerical residual & latency
     + lookback scaling L in {96, 192, 336} latency benchmark on RTX 4060 GPU.
"""

import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = str(_Path(__file__).resolve().parents[1])
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)

import argparse
from dataclasses import replace
import gc
import json
from pathlib import Path
import time

import numpy as np
from scipy.stats import rankdata, spearmanr, t as student_t
import torch
from torch.nn import functional as F

from scripts.reporting.paired_stats import paired_ci, seed_statistics
from rwttr.faults import BurstConfig, evaluation_draw, locf, make_mask, paired_spikes, recovery_mask
from rwttr.datasets import Stage4Series, _batch_recovery_mask, _run_length_summary, make_evaluation_stage4
from rwttr.engine import EVALUATION_SEED, Settings, synchronize
from rwttr.runner import _masked_window_errors, build_stage4_model
from scripts.train_forecast import BOOTSTRAP_SEED, BURST
from scripts.run_diagnostics import (
    BACKBONES,
    DATASETS_H96,
    SEEDS_3,
    index_formal_checkpoints,
    load_formal_model,
    write_csv,
)
from scripts.run_nn_phase1_diagnostics import (
    _build_block16_disp1_masks,
    _extract_fp32_inputs,
    _load_isotonic_kernels,
    _safe_eigvalsh,
)
from rwttr.operators import RIDGE_SCALE, locf_values


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DIAG_DIR = ROOT / "results" / "stage5-diagnostics"
DEFAULT_OUT = ROOT / "results" / "stage5-nn-round3-step1"

OOD_DATASETS = ("ETTh1", "Weather", "Air-Quality")
MODELS_11 = (
    "patch_full",
    "patch_first",
    "patch_hard",
    "patch_linear",
    "itrans_full",
    "itrans_first",
    "itrans_hard",
    "itrans_linear",
    "crib",
    "timeflies",
    "crest_ralw",
)
FOCAL_CONTROLS = {
    "patch_full": ("patch_first", "patch_hard", "patch_linear", "crib", "timeflies", "crest_ralw"),
    "itrans_full": ("itrans_first", "itrans_hard", "itrans_linear", "crib", "timeflies", "crest_ralw"),
}

# Unique new-evaluation burst specs for Task 1B (excluding rho=0.5, B=16, sigma=2.0, r=0.015 anchor)
AXIS12_NEW_SPECS = (
    ("r20_B16", BurstConfig(0.2, 16, spike_std=2.0, fixed_spike_rate=0.015)),
    ("r80_B16", BurstConfig(0.8, 16, spike_std=2.0, fixed_spike_rate=0.015)),
    ("r50_B4", BurstConfig(0.5, 4, spike_std=2.0, fixed_spike_rate=0.015)),
    ("r50_B8", BurstConfig(0.5, 8, spike_std=2.0, fixed_spike_rate=0.015)),
    ("r50_B32", BurstConfig(0.5, 32, spike_std=2.0, fixed_spike_rate=0.015)),
)
AXIS34_NEW_SPECS = (
    ("r50_B16_s35", BurstConfig(0.5, 16, spike_std=3.5, fixed_spike_rate=0.015)),
    ("r50_B16_s50", BurstConfig(0.5, 16, spike_std=5.0, fixed_spike_rate=0.015)),
    ("r50_B16_f005", BurstConfig(0.5, 16, spike_std=2.0, fixed_spike_rate=0.005)),
    ("r50_B16_f030", BurstConfig(0.5, 16, spike_std=2.0, fixed_spike_rate=0.030)),
)


def _clear_cuda(models=()):
    for mdl in models:
        tok = getattr(mdl, "tokenizer", None)
        if tok is not None and getattr(tok, "gate", None) is not None:
            tok.gate._scan_graphs.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _load_formal_fast(ckpt_dir, channels, device):
    """Load formal model with fast_solve/cudagraph enabled for RidgeTokenizer variants."""
    model, cfg, settings = load_formal_model(ckpt_dir, channels, device)
    tok = getattr(model, "tokenizer", None)
    if tok is not None and hasattr(tok, "fast_solve"):
        tok.fast_solve = True
        if getattr(tok, "gate", None) is not None:
            tok.gate.cudagraph_scan = device.type == "cuda"
    return model, cfg, settings


def _eval_batch_size(dataset, model_name):
    if dataset == "Air-Quality":
        return 64 if model_name == "crib" else 128
    return 128


def _dataset_settings(dataset, horizon=96, lookback=96):
    ep = 80 if dataset == "Electricity" else 60
    st = 128 if dataset == "Electricity" else 96
    bs = 16 if dataset == "Electricity" else 32
    return Settings(ep, st, bs, 192, 0, lookback=lookback, horizon=horizon)


@torch.no_grad()
def _forward_errors(model, values, mask, phase, target, target_obs, device, batch_size, per_channel=False):
    """Evaluate per-window (and optionally per-window-channel) MAE/MSE in FP16 AMP."""
    model.eval()
    w_mae_list, w_mse_list = [], []
    wc_mae_list, wc_mse_list, wc_valid_list = [], [], []
    on_dev = values.device == device and mask.device == device and target.device == device
    with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        for start in range(0, len(values), batch_size):
            sl = slice(start, start + batch_size)
            if on_dev:
                v, m, p, t, to = values[sl], mask[sl], phase[sl], target[sl], target_obs[sl]
            else:
                v = values[sl].to(device, non_blocking=True)
                m = mask[sl].to(device, non_blocking=True)
                p = phase[sl].to(device, non_blocking=True)
                t = target[sl].to(device, non_blocking=True)
                to = target_obs[sl].to(device, non_blocking=True)
            pred, _, _ = model(v, m, p)
            w_mae, w_mse = _masked_window_errors(pred, t, to)
            w_mae_list.append(w_mae.cpu().numpy().astype(np.float64))
            w_mse_list.append(w_mse.cpu().numpy().astype(np.float64))
            if per_channel:
                diff = pred.float() - t.float()
                to_f = to.float()
                denom = to_f.sum(dim=1).clamp_min(1.0)
                wc_mae = (diff.abs() * to_f).sum(dim=1) / denom
                wc_mse = (diff.square() * to_f).sum(dim=1) / denom
                wc_mae_list.append(wc_mae.cpu().numpy().astype(np.float64))
                wc_mse_list.append(wc_mse.cpu().numpy().astype(np.float64))
                wc_valid_list.append(to.any(dim=1).cpu().numpy())
    w_mae_arr = np.concatenate(w_mae_list)
    w_mse_arr = np.concatenate(w_mse_list)
    if not (np.isfinite(w_mae_arr).all() and np.isfinite(w_mse_arr).all()):
        raise FloatingPointError("Nonfinite forecast error encountered.")
    if per_channel:
        return (
            w_mae_arr,
            w_mse_arr,
            np.concatenate(wc_mae_list, axis=0),
            np.concatenate(wc_mse_list, axis=0),
            np.concatenate(wc_valid_list, axis=0),
        )
    return w_mae_arr, w_mse_arr


def _partial_spearman(x, y, z):
    """Exact rank-based partial Spearman correlation r_{xy.z} and two-sided p-value."""
    rx = rankdata(x)
    ry = rankdata(y)
    rz = rankdata(z)
    r_xy = float(np.corrcoef(rx, ry)[0, 1])
    r_xz = float(np.corrcoef(rx, rz)[0, 1])
    r_yz = float(np.corrcoef(ry, rz)[0, 1])
    denom = np.sqrt(max(1e-16, (1.0 - r_xz ** 2) * (1.0 - r_yz ** 2)))
    r_part = float(np.clip((r_xy - r_xz * r_yz) / denom, -0.999999999, 0.999999999))
    df = len(x) - 3
    if df <= 0:
        return r_part, 1.0
    t_stat = r_part * np.sqrt(df / max(1e-16, 1.0 - r_part ** 2))
    p_val = float(2.0 * student_t.sf(abs(t_stat), df=df))
    return r_part, p_val


# =============================================================================
# Task 1: Air-Quality Native Gap Stats + Full-Grid 5-Axis OOD Stress Tests
# =============================================================================

def _compute_air_quality_native_stats(series, out_dir):
    """Task 1A: native missingness run-lengths and recovery vs ordinary one-step jumps."""
    vals = series.values.astype(np.float64)
    obs = series.observed
    rows_t, cols_c = vals.shape
    train_end, val_end, test_end = series.meta["target_split_end_exclusive"]
    split_bounds = {
        "train": (0, train_end),
        "val": (train_end, val_end),
        "test": (val_end, test_end),
        "all": (0, test_end),
    }

    # Causal scan across the entire timeline to retain true prior values across split boundaries.
    rec_jumps = np.zeros_like(vals, dtype=np.float64)
    ord_jumps = np.zeros_like(vals, dtype=np.float64)
    is_rec = np.zeros_like(obs, dtype=bool)
    is_ord = np.zeros_like(obs, dtype=bool)
    last_valid = np.zeros(cols_c, dtype=np.float64)
    has_prior = obs[0].copy()
    last_valid = np.where(obs[0], vals[0], 0.0)
    for t in range(1, rows_t):
        cur_obs = obs[t]
        prev_obs = obs[t - 1]
        rec_t = cur_obs & (~prev_obs) & has_prior
        ord_t = cur_obs & prev_obs
        if rec_t.any():
            is_rec[t] = rec_t
            rec_jumps[t, rec_t] = np.abs(vals[t, rec_t] - last_valid[rec_t])
        if ord_t.any():
            is_ord[t] = ord_t
            ord_jumps[t, ord_t] = np.abs(vals[t, ord_t] - vals[t - 1, ord_t])
        last_valid = np.where(cur_obs, vals[t], last_valid)
        has_prior |= cur_obs

    stats_rows = []
    for sp_name, (a, b) in split_bounds.items():
        sub_obs = obs[a:b]
        rl = _run_length_summary(~sub_obs)
        rec_vals = rec_jumps[a:b][is_rec[a:b]]
        ord_vals = ord_jumps[a:b][is_ord[a:b]]
        rec_gt3 = 100.0 * float(np.mean(rec_vals > 3.0))
        rec_gt4 = 100.0 * float(np.mean(rec_vals > 4.0))
        ord_gt3 = 100.0 * float(np.mean(ord_vals > 3.0))
        ord_gt4 = 100.0 * float(np.mean(ord_vals > 4.0))
        stats_rows.append(
            {
                "split": sp_name,
                "timesteps": b - a,
                "channels": cols_c,
                "missing_rate": float(1.0 - sub_obs.mean()),
                "gap_runs": rl["runs"],
                "gap_len_mean": rl["mean"],
                "gap_len_p50": rl["p50"],
                "gap_len_p95": rl["p95"],
                "gap_len_max": rl["max"],
                "rec_count": int(rec_vals.size),
                "rec_jump_mean": float(rec_vals.mean()),
                "rec_jump_std": float(rec_vals.std()),
                "rec_jump_p50": float(np.percentile(rec_vals, 50)),
                "rec_jump_p95": float(np.percentile(rec_vals, 95)),
                "rec_jump_p99": float(np.percentile(rec_vals, 99)),
                "rec_gt_3sigma_pct": rec_gt3,
                "rec_gt_4sigma_pct": rec_gt4,
                "ord_count": int(ord_vals.size),
                "ord_jump_mean": float(ord_vals.mean()),
                "ord_jump_std": float(ord_vals.std()),
                "ord_jump_p50": float(np.percentile(ord_vals, 50)),
                "ord_jump_p95": float(np.percentile(ord_vals, 95)),
                "ord_jump_p99": float(np.percentile(ord_vals, 99)),
                "ord_gt_3sigma_pct": ord_gt3,
                "ord_gt_4sigma_pct": ord_gt4,
                "ratio_rec_vs_ord_mean": float(rec_vals.mean() / ord_vals.mean()),
                "ratio_rec_vs_ord_p95": float(np.percentile(rec_vals, 95) / np.percentile(ord_vals, 95)),
                "ratio_rec_vs_ord_p99": float(np.percentile(rec_vals, 99) / np.percentile(ord_vals, 99)),
                "ratio_rec_vs_ord_gt3": float(rec_gt3 / max(ord_gt3, 1e-12)),
                "ratio_rec_vs_ord_gt4": float(rec_gt4 / max(ord_gt4, 1e-12)),
            }
        )
    write_csv(out_dir / "airquality_native_gap_stats.csv", stats_rows)
    return stats_rows


def _build_ood_chunk_views(series, chunk_ids, base_obs, clean, masks_50, sample_id_offset=0):
    """Generate all 25 unique OOD perturbation views once for one chunk on CPU."""
    del sample_id_offset
    n_win, length, channels = clean.shape
    out = {}

    # Axis 1 & 2 new burst specs: each has PB, RS, Rec
    for tag, cfg in AXIS12_NEW_SPECS:
        masks = np.empty_like(base_obs)
        rec_vals = np.empty_like(clean)
        rnd_vals = np.empty_like(clean)
        miss_sum, rec_spk_sum, rnd_spk_sum = 0, 0, 0
        for i, sid in enumerate(chunk_ids):
            synth_obs, seed_sp = evaluation_draw(
                cfg, (length, channels), EVALUATION_SEED, series.dataset_id, 2, int(sid)
            )
            obs = (base_obs[i] & synth_obs) if series.has_real_missing else synth_obs
            masks[i] = obs
            rec_n, rnd_n, _, _ = paired_spikes(cfg, obs, np.random.default_rng(seed_sp), "fixed-rate")
            rv = clean[i] + rec_n
            dv = clean[i] + rnd_n
            if series.has_real_missing:
                rv = np.where(obs, rv, 0.0)
                dv = np.where(obs, dv, 0.0)
            rec_vals[i] = rv
            rnd_vals[i] = dv
            miss_sum += int((~obs).sum())
            rec_spk_sum += int(np.count_nonzero(rec_n))
            rnd_spk_sum += int(np.count_nonzero(rnd_n))
        pb_vals = np.where(masks, clean, 0.0) if series.has_real_missing else clean
        m_t = torch.from_numpy(masks)
        total_pts = masks.size
        out[f"{tag}__Pure-Blackout"] = (torch.from_numpy(pb_vals), m_t, 1.0 - miss_sum / total_pts, 0.0)
        out[f"{tag}__Recovery-Spike"] = (torch.from_numpy(rec_vals), m_t, 1.0 - miss_sum / total_pts, rec_spk_sum / total_pts)
        out[f"{tag}__Random-Spike"] = (torch.from_numpy(rnd_vals), m_t, 1.0 - miss_sum / total_pts, rnd_spk_sum / total_pts)

    # Axis 3 & 4 new spike specs: reuse deterministic rho=0.5, B=16 masks
    miss_50 = 1.0 - float(masks_50.mean())
    m50_t = torch.from_numpy(masks_50)
    for tag, cfg in AXIS34_NEW_SPECS:
        rec_vals = np.empty_like(clean)
        rnd_vals = np.empty_like(clean)
        rec_spk_sum, rnd_spk_sum = 0, 0
        for i, sid in enumerate(chunk_ids):
            obs = masks_50[i]
            _, seed_sp = evaluation_draw(
                cfg, (length, channels), EVALUATION_SEED, series.dataset_id, 2, int(sid)
            )
            rec_n, rnd_n, _, _ = paired_spikes(cfg, obs, np.random.default_rng(seed_sp), "fixed-rate")
            rv = clean[i] + rec_n
            dv = clean[i] + rnd_n
            if series.has_real_missing:
                rv = np.where(obs, rv, 0.0)
                dv = np.where(obs, dv, 0.0)
            rec_vals[i] = rv
            rnd_vals[i] = dv
            rec_spk_sum += int(np.count_nonzero(rec_n))
            rnd_spk_sum += int(np.count_nonzero(rnd_n))
        total_pts = masks_50.size
        out[f"{tag}__Recovery-Spike"] = (torch.from_numpy(rec_vals), m50_t, miss_50, rec_spk_sum / total_pts)
        out[f"{tag}__Random-Spike"] = (torch.from_numpy(rnd_vals), m50_t, miss_50, rnd_spk_sum / total_pts)

    # Axis 5 Spike-Only controls: no synthetic missingness (mask = base_obs), 1.5% spikes
    clean_base = np.where(base_obs, clean, 0.0) if series.has_real_missing else clean
    g2_vals = clean_base.copy()
    pm_vals = clean_base.copy()
    g2_cnt, pm_cnt = 0, 0
    signs = np.array([-1.0, 1.0], dtype=np.float32)
    for i, sid in enumerate(chunk_ids):
        rng_g = np.random.default_rng(np.random.SeedSequence([EVALUATION_SEED, series.dataset_id, 2, int(sid), 501]))
        sel_g = base_obs[i] & (rng_g.random((length, channels)) < 0.015)
        n_g = int(sel_g.sum())
        if n_g:
            g2_vals[i][sel_g] += rng_g.normal(0.0, 2.0, size=n_g).astype(np.float32)
            g2_cnt += n_g

        rng_p = np.random.default_rng(np.random.SeedSequence([EVALUATION_SEED, series.dataset_id, 2, int(sid), 502]))
        sel_p = base_obs[i] & (rng_p.random((length, channels)) < 0.015)
        n_p = int(sel_p.sum())
        if n_p:
            pm_vals[i][sel_p] += 3.5 * rng_p.choice(signs, size=n_p)
            pm_cnt += n_p

    base_t = torch.from_numpy(base_obs)
    miss_base = 1.0 - float(base_obs.mean())
    out["spike_only__Gauss2"] = (torch.from_numpy(g2_vals), base_t, miss_base, g2_cnt / base_obs.size)
    out["spike_only__Pm3p5"] = (torch.from_numpy(pm_vals), base_t, miss_base, pm_cnt / base_obs.size)
    return out


# Mapping from (axis, regime, view) -> (unique_key, nominal_missing, nominal_burst, nominal_spike_std, nominal_spike_rate)
OOD_AXIS_MAP = [
    # Axis 1: Missing Rate (fixed B=16, sigma=2.0, r_fix=1.5%)
    ("Axis1_MissingRate", "rho=0.2,B=16", "Pure-Blackout", "r20_B16__Pure-Blackout", 0.2, 16, 2.0, 0.015),
    ("Axis1_MissingRate", "rho=0.2,B=16", "Recovery-Spike", "r20_B16__Recovery-Spike", 0.2, 16, 2.0, 0.015),
    ("Axis1_MissingRate", "rho=0.2,B=16", "Random-Spike", "r20_B16__Random-Spike", 0.2, 16, 2.0, 0.015),
    ("Axis1_MissingRate", "rho=0.5,B=16", "Pure-Blackout", "anchor__Pure-Blackout", 0.5, 16, 2.0, 0.015),
    ("Axis1_MissingRate", "rho=0.5,B=16", "Recovery-Spike", "anchor__Recovery-Spike", 0.5, 16, 2.0, 0.015),
    ("Axis1_MissingRate", "rho=0.5,B=16", "Random-Spike", "anchor__Random-Spike", 0.5, 16, 2.0, 0.015),
    ("Axis1_MissingRate", "rho=0.8,B=16", "Pure-Blackout", "r80_B16__Pure-Blackout", 0.8, 16, 2.0, 0.015),
    ("Axis1_MissingRate", "rho=0.8,B=16", "Recovery-Spike", "r80_B16__Recovery-Spike", 0.8, 16, 2.0, 0.015),
    ("Axis1_MissingRate", "rho=0.8,B=16", "Random-Spike", "r80_B16__Random-Spike", 0.8, 16, 2.0, 0.015),
    # Axis 2: Burst Length (fixed rho=0.5, sigma=2.0, r_fix=1.5%)
    ("Axis2_BurstLength", "rho=0.5,B=4", "Pure-Blackout", "r50_B4__Pure-Blackout", 0.5, 4, 2.0, 0.015),
    ("Axis2_BurstLength", "rho=0.5,B=4", "Recovery-Spike", "r50_B4__Recovery-Spike", 0.5, 4, 2.0, 0.015),
    ("Axis2_BurstLength", "rho=0.5,B=4", "Random-Spike", "r50_B4__Random-Spike", 0.5, 4, 2.0, 0.015),
    ("Axis2_BurstLength", "rho=0.5,B=8", "Pure-Blackout", "r50_B8__Pure-Blackout", 0.5, 8, 2.0, 0.015),
    ("Axis2_BurstLength", "rho=0.5,B=8", "Recovery-Spike", "r50_B8__Recovery-Spike", 0.5, 8, 2.0, 0.015),
    ("Axis2_BurstLength", "rho=0.5,B=8", "Random-Spike", "r50_B8__Random-Spike", 0.5, 8, 2.0, 0.015),
    ("Axis2_BurstLength", "rho=0.5,B=16", "Pure-Blackout", "anchor__Pure-Blackout", 0.5, 16, 2.0, 0.015),
    ("Axis2_BurstLength", "rho=0.5,B=16", "Recovery-Spike", "anchor__Recovery-Spike", 0.5, 16, 2.0, 0.015),
    ("Axis2_BurstLength", "rho=0.5,B=16", "Random-Spike", "anchor__Random-Spike", 0.5, 16, 2.0, 0.015),
    ("Axis2_BurstLength", "rho=0.5,B=32", "Pure-Blackout", "r50_B32__Pure-Blackout", 0.5, 32, 2.0, 0.015),
    ("Axis2_BurstLength", "rho=0.5,B=32", "Recovery-Spike", "r50_B32__Recovery-Spike", 0.5, 32, 2.0, 0.015),
    ("Axis2_BurstLength", "rho=0.5,B=32", "Random-Spike", "r50_B32__Random-Spike", 0.5, 32, 2.0, 0.015),
    # Axis 3: Spike Magnitude (fixed rho=0.5, B=16, r_fix=1.5%)
    ("Axis3_SpikeMagnitude", "sigma=2.0", "Recovery-Spike", "anchor__Recovery-Spike", 0.5, 16, 2.0, 0.015),
    ("Axis3_SpikeMagnitude", "sigma=2.0", "Random-Spike", "anchor__Random-Spike", 0.5, 16, 2.0, 0.015),
    ("Axis3_SpikeMagnitude", "sigma=3.5", "Recovery-Spike", "r50_B16_s35__Recovery-Spike", 0.5, 16, 3.5, 0.015),
    ("Axis3_SpikeMagnitude", "sigma=3.5", "Random-Spike", "r50_B16_s35__Random-Spike", 0.5, 16, 3.5, 0.015),
    ("Axis3_SpikeMagnitude", "sigma=5.0", "Recovery-Spike", "r50_B16_s50__Recovery-Spike", 0.5, 16, 5.0, 0.015),
    ("Axis3_SpikeMagnitude", "sigma=5.0", "Random-Spike", "r50_B16_s50__Random-Spike", 0.5, 16, 5.0, 0.015),
    # Axis 4: Spike Exposure (fixed rho=0.5, B=16, sigma=2.0)
    ("Axis4_SpikeExposure", "r_fix=0.5%", "Recovery-Spike", "r50_B16_f005__Recovery-Spike", 0.5, 16, 2.0, 0.005),
    ("Axis4_SpikeExposure", "r_fix=0.5%", "Random-Spike", "r50_B16_f005__Random-Spike", 0.5, 16, 2.0, 0.005),
    ("Axis4_SpikeExposure", "r_fix=1.5%", "Recovery-Spike", "anchor__Recovery-Spike", 0.5, 16, 2.0, 0.015),
    ("Axis4_SpikeExposure", "r_fix=1.5%", "Random-Spike", "anchor__Random-Spike", 0.5, 16, 2.0, 0.015),
    ("Axis4_SpikeExposure", "r_fix=3.0%", "Recovery-Spike", "r50_B16_f030__Recovery-Spike", 0.5, 16, 2.0, 0.030),
    ("Axis4_SpikeExposure", "r_fix=3.0%", "Random-Spike", "r50_B16_f030__Random-Spike", 0.5, 16, 2.0, 0.030),
    # Axis 5: Fault Combination 2x2
    ("Axis5_FaultCombo2x2", "Clean", "Clean", "anchor__Clean", 0.0, 0, 0.0, 0.0),
    ("Axis5_FaultCombo2x2", "Missing-Only", "Pure-Blackout", "anchor__Pure-Blackout", 0.5, 16, 0.0, 0.0),
    ("Axis5_FaultCombo2x2", "Spike-Only-Gauss2", "Random-Spike-Gauss2", "spike_only__Gauss2", 0.0, 0, 2.0, 0.015),
    ("Axis5_FaultCombo2x2", "Spike-Only-Pm3.5", "Random-Spike-Pm3.5", "spike_only__Pm3p5", 0.0, 0, 3.5, 0.015),
    ("Axis5_FaultCombo2x2", "Missing+Spike", "Recovery-Spike", "anchor__Recovery-Spike", 0.5, 16, 2.0, 0.015),
]


@torch.no_grad()
def run_task1(ckpts, out_dir, device, ood_datasets=OOD_DATASETS):
    t_start = time.perf_counter()
    print("[Task 1] Starting Air-Quality native gap stats + 5-axis OOD grid...", flush=True)

    # 1A: Air-Quality native gap stats
    aq_series = Stage4Series(DATA_DIR, "Air-Quality", _dataset_settings("Air-Quality"))
    if not (out_dir / "airquality_native_gap_stats.csv").is_file():
        _compute_air_quality_native_stats(aq_series, out_dir)
        print(f"[Task 1A] Wrote airquality_native_gap_stats.csv ({time.perf_counter() - t_start:.1f}s)", flush=True)
    else:
        print("[Task 1A] Reusing existing airquality_native_gap_stats.csv", flush=True)

    cache_dir = out_dir / "_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    for dataset in ood_datasets:
        cache_path = cache_dir / f"task1_{dataset}.json"
        if cache_path.is_file():
            print(f"[Task 1B] Reusing cached {cache_path.name}", flush=True)
            continue

        ds_trial_rows = []
        ds_model_rows = []
        ds_summary_rows = []
        ds_aq_subset_rows = []

        t_ds = time.perf_counter()
        settings = _dataset_settings(dataset)
        series = aq_series if dataset == "Air-Quality" else Stage4Series(DATA_DIR, dataset, settings)
        all_ids = series.ids[2]
        n_win = len(all_ids)
        channels = series.values.shape[1]

        # Load anchor windows.npz errors and check parity
        anchor_map = {
            "anchor__Clean": "SF-Clean",
            "anchor__Pure-Blackout": "fixed-rate/Pure-Blackout",
            "anchor__Random-Spike": "fixed-rate/Random-Spike",
            "anchor__Recovery-Spike": "fixed-rate/Recovery-Spike",
        }
        err_store = {}  # (model, seed, ukey) -> (mse_arr, mae_arr)
        models_loaded = {}
        for mname in MODELS_11:
            for seed in SEEDS_3:
                ckpt_dir = ckpts[(dataset, 96, mname, seed)]
                with np.load(ckpt_dir / "windows.npz") as z:
                    if not np.array_equal(z["ids"], all_ids):
                        raise ValueError(f"Window ID mismatch in {ckpt_dir}")
                    views_list = list(z["views"])
                    for ukey, vname in anchor_map.items():
                        v_idx = views_list.index(vname)
                        err_store[(mname, seed, ukey)] = (
                            z["mse"][v_idx].astype(np.float64),
                            z["mae"][v_idx].astype(np.float64),
                        )
                mdl, _, _ = _load_formal_fast(ckpt_dir, channels, device)
                models_loaded[(mname, seed)] = mdl

        # Build chunked OOD views once on CPU, push each view once to GPU, evaluate all 33 models
        chunk_size = 256
        new_ukeys = None
        acc_mse = {}  # (mname, seed, ukey) -> list of chunk arrays
        acc_mae = {}
        meta_stats = {}  # ukey -> [miss_weighted_sum, spk_weighted_sum, total_pts]

        aq_wc_mse = {(m, s): [] for m in MODELS_11 for s in SEEDS_3} if dataset == "Air-Quality" else None
        aq_wc_mae = {(m, s): [] for m in MODELS_11 for s in SEEDS_3} if dataset == "Air-Quality" else None
        aq_wc_valid = []
        aq_wc_has_miss = []
        aq_wc_has_rec = []
        aq_w_has_miss = []
        aq_w_has_rec = []

        for start in range(0, n_win, chunk_size):
            c_ids = all_ids[start : start + chunk_size]
            clean, base_obs, target, target_obs, phase = series.windows(c_ids)
            masks_50 = np.empty_like(base_obs)
            for i, sid in enumerate(c_ids):
                s_obs, _ = evaluation_draw(
                    BURST, (settings.lookback, channels), EVALUATION_SEED, series.dataset_id, 2, int(sid)
                )
                masks_50[i] = (base_obs[i] & s_obs) if series.has_real_missing else s_obs

            chunk_views = _build_ood_chunk_views(series, c_ids, base_obs, clean, masks_50)
            if new_ukeys is None:
                new_ukeys = tuple(chunk_views.keys())
                for ukey in new_ukeys:
                    meta_stats[ukey] = [0.0, 0.0, 0]
                    for mname in MODELS_11:
                        for seed in SEEDS_3:
                            acc_mse[(mname, seed, ukey)] = []
                            acc_mae[(mname, seed, ukey)] = []

            for ukey in new_ukeys:
                _, _, m_rate, s_rate = chunk_views[ukey]
                n_pts = clean.size
                meta_stats[ukey][0] += m_rate * n_pts
                meta_stats[ukey][1] += s_rate * n_pts
                meta_stats[ukey][2] += n_pts

            target_g = torch.from_numpy(target).to(device, non_blocking=True)
            target_obs_g = torch.from_numpy(target_obs).to(device, non_blocking=True)
            phase_g = torch.from_numpy(phase).to(device, non_blocking=True)

            if dataset == "ETTh1" and start == 0:
                pb_50_vals_g = torch.from_numpy(clean).to(device)
                pb_50_mask_g = torch.from_numpy(masks_50).to(device)
                _, check_mse = _forward_errors(
                    models_loaded[("patch_full", 17)],
                    pb_50_vals_g, pb_50_mask_g, phase_g, target_g, target_obs_g,
                    device, _eval_batch_size(dataset, "patch_full"),
                )
                del pb_50_vals_g, pb_50_mask_g
                ref_mse = err_store[("patch_full", 17, "anchor__Pure-Blackout")][0][: len(c_ids)]
                max_diff = float(np.max(np.abs(check_mse - ref_mse)))
                mean_abs_diff = float(np.mean(np.abs(check_mse - ref_mse)))
                mean_diff = float(abs(check_mse.mean() - ref_mse.mean()))
                print(
                    f"[Task 1B] ETTh1 fast_solve parity check: |mean_diff|={mean_diff:.3e}, "
                    f"mean|delta|={mean_abs_diff:.3e}, max|delta|={max_diff:.3e}",
                    flush=True,
                )
                if mean_diff > 1e-4 or mean_abs_diff > 1e-4 or max_diff > 5e-4:
                    raise RuntimeError(
                        f"Parity check failed: mean_diff={mean_diff}, mean_abs={mean_abs_diff}, max={max_diff}"
                    )

            # GPU-resident outer loop over view -> inner loop over 33 models (33x fewer CPU->GPU transfers)
            for ukey in new_ukeys:
                v_cpu, m_cpu, _, _ = chunk_views[ukey]
                v_g = v_cpu.to(device, non_blocking=True)
                m_g = m_cpu.to(device, non_blocking=True)
                for mname in MODELS_11:
                    bs_eval = _eval_batch_size(dataset, mname)
                    for seed in SEEDS_3:
                        c_mae, c_mse = _forward_errors(
                            models_loaded[(mname, seed)], v_g, m_g, phase_g, target_g, target_obs_g, device, bs_eval
                        )
                        acc_mse[(mname, seed, ukey)].append(c_mse)
                        acc_mae[(mname, seed, ukey)].append(c_mae)
                del v_g, m_g

            if dataset == "Air-Quality":
                aq_clean_vals_g = torch.from_numpy(np.where(base_obs, clean, 0.0)).to(device, non_blocking=True)
                aq_clean_mask_g = torch.from_numpy(base_obs).to(device, non_blocking=True)
                rec_m = _batch_recovery_mask(base_obs)
                aq_wc_has_miss.append((~base_obs).any(axis=1))
                aq_wc_has_rec.append(rec_m.any(axis=1))
                aq_w_has_miss.append((~base_obs).any(axis=(1, 2)))
                aq_w_has_rec.append(rec_m.any(axis=(1, 2)))
                for mname in MODELS_11:
                    bs_eval = _eval_batch_size(dataset, mname)
                    for seed in SEEDS_3:
                        _, _, wc_mae, wc_mse, wc_val = _forward_errors(
                            models_loaded[(mname, seed)],
                            aq_clean_vals_g, aq_clean_mask_g, phase_g, target_g, target_obs_g,
                            device, bs_eval, per_channel=True,
                        )
                        aq_wc_mse[(mname, seed)].append(wc_mse)
                        aq_wc_mae[(mname, seed)].append(wc_mae)
                        if mname == MODELS_11[0] and seed == SEEDS_3[0]:
                            aq_wc_valid.append(wc_val)
                del aq_clean_vals_g, aq_clean_mask_g

            del chunk_views, target_g, target_obs_g, phase_g

        for ukey in new_ukeys:
            for mname in MODELS_11:
                for seed in SEEDS_3:
                    err_store[(mname, seed, ukey)] = (
                        np.concatenate(acc_mse[(mname, seed, ukey)]),
                        np.concatenate(acc_mae[(mname, seed, ukey)]),
                    )

        base_miss = 1.0 - float(series.observed[series.meta["target_split_end_exclusive"][1]:].mean()) if series.has_real_missing else 0.0
        anchor_meta = {
            "anchor__Clean": (base_miss, 0.0),
            "anchor__Pure-Blackout": (0.5 if not series.has_real_missing else meta_stats["r50_B16_s35__Recovery-Spike"][0] / meta_stats["r50_B16_s35__Recovery-Spike"][2], 0.0),
            "anchor__Random-Spike": (0.5 if not series.has_real_missing else meta_stats["r50_B16_s35__Recovery-Spike"][0] / meta_stats["r50_B16_s35__Recovery-Spike"][2], 0.015 * (1.0 - base_miss)),
            "anchor__Recovery-Spike": (0.5 if not series.has_real_missing else meta_stats["r50_B16_s35__Recovery-Spike"][0] / meta_stats["r50_B16_s35__Recovery-Spike"][2], 0.015 * (1.0 - base_miss)),
        }
        for ukey, s in meta_stats.items():
            anchor_meta[ukey] = (s[0] / s[2], s[1] / s[2])

        if dataset == "Air-Quality":
            w_has_miss = np.concatenate(aq_w_has_miss)
            w_has_rec = np.concatenate(aq_w_has_rec)
            wc_has_miss = np.concatenate(aq_wc_has_miss, axis=0)
            wc_has_rec = np.concatenate(aq_wc_has_rec, axis=0)
            wc_valid = np.concatenate(aq_wc_valid, axis=0)

            w_subsets = (
                ("has_native_rec", w_has_rec),
                ("has_native_miss", w_has_miss),
                ("no_native_miss", ~w_has_miss),
                ("all_test", np.ones(n_win, dtype=bool)),
            )
            wc_subsets = (
                ("wc_has_native_rec", wc_valid & wc_has_rec),
                ("wc_has_native_miss", wc_valid & wc_has_miss),
                ("wc_no_native_miss", wc_valid & (~wc_has_miss)),
                ("wc_all_valid", wc_valid),
            )
            for gran, subs in (("window", w_subsets), ("window_channel", wc_subsets)):
                for sub_name, sub_mask in subs:
                    cnt = int(sub_mask.sum())
                    for mname in MODELS_11:
                        mses, maes = [], []
                        for seed in SEEDS_3:
                            if gran == "window":
                                mse_arr, mae_arr = err_store[(mname, seed, "anchor__Clean")]
                            else:
                                mse_arr = np.concatenate(aq_wc_mse[(mname, seed)], axis=0)
                                mae_arr = np.concatenate(aq_wc_mae[(mname, seed)], axis=0)
                            mses.append(float(mse_arr[sub_mask].mean()))
                            maes.append(float(mae_arr[sub_mask].mean()))
                        ds_aq_subset_rows.append(
                            {
                                "granularity": gran,
                                "subset": sub_name,
                                "n_items": cnt,
                                "share_pct": 100.0 * cnt / float(sub_mask.size),
                                "model": mname,
                                "mse_mean": float(np.mean(mses)),
                                "mse_std": float(np.std(mses, ddof=1)),
                                "mae_mean": float(np.mean(maes)),
                                "mae_std": float(np.std(maes, ddof=1)),
                            }
                        )
            write_csv(out_dir / "airquality_native_subset_eval.csv", ds_aq_subset_rows)

        for axis, regime, view, ukey, nom_miss, nom_b, nom_sig, nom_rf in OOD_AXIS_MAP:
            act_miss, act_spk = anchor_meta[ukey]
            for mname in MODELS_11:
                mses_3, maes_3 = [], []
                for seed in SEEDS_3:
                    m_arr, a_arr = err_store[(mname, seed, ukey)]
                    m_mean = float(m_arr.mean())
                    a_mean = float(a_arr.mean())
                    mses_3.append(m_mean)
                    maes_3.append(a_mean)
                    ds_trial_rows.append(
                        {
                            "dataset": dataset,
                            "axis": axis,
                            "regime": regime,
                            "view": view,
                            "model": mname,
                            "seed": seed,
                            "n_windows": n_win,
                            "nominal_missing_rate": nom_miss,
                            "nominal_burst_len": nom_b,
                            "nominal_spike_std": nom_sig,
                            "nominal_spike_rate": nom_rf,
                            "actual_missing_rate": act_miss,
                            "actual_spike_rate": act_spk,
                            "mse": m_mean,
                            "mae": a_mean,
                        }
                    )
                ds_model_rows.append(
                    {
                        "dataset": dataset,
                        "axis": axis,
                        "regime": regime,
                        "view": view,
                        "model": mname,
                        "n_windows": n_win,
                        "actual_missing_rate": act_miss,
                        "actual_spike_rate": act_spk,
                        "mse_mean": float(np.mean(mses_3)),
                        "mse_std": float(np.std(mses_3, ddof=1)),
                        "mae_mean": float(np.mean(maes_3)),
                        "mae_std": float(np.std(maes_3, ddof=1)),
                    }
                )

            for focal, controls in FOCAL_CONTROLS.items():
                f_mse = np.stack([err_store[(focal, s, ukey)][0] for s in SEEDS_3], axis=0)
                f_mae = np.stack([err_store[(focal, s, ukey)][1] for s in SEEDS_3], axis=0)
                f_mse_s = f_mse.mean(axis=1)
                f_mae_s = f_mae.mean(axis=1)
                for ctrl in controls:
                    c_mse = np.stack([err_store[(ctrl, s, ukey)][0] for s in SEEDS_3], axis=0)
                    c_mae = np.stack([err_store[(ctrl, s, ukey)][1] for s in SEEDS_3], axis=0)
                    c_mse_s = c_mse.mean(axis=1)
                    c_mae_s = c_mae.mean(axis=1)
                    for metric, f_arr, c_arr, f_s, c_s in (
                        ("mse", f_mse, c_mse, f_mse_s, c_mse_s),
                        ("mae", f_mae, c_mae, f_mae_s, c_mae_s),
                    ):
                        ci_lo, ci_hi = paired_ci(c_arr - f_arr, 96, resamples=2000, seed=BOOTSTRAP_SEED)
                        st = seed_statistics(f_s, c_s)
                        ds_summary_rows.append(
                            {
                                "dataset": dataset,
                                "axis": axis,
                                "regime": regime,
                                "view": view,
                                "metric": metric,
                                "focal": focal,
                                "control": ctrl,
                                "n_windows": n_win,
                                "focal_mean": st["model_mean"],
                                "focal_std": st["model_std"],
                                "control_mean": st["control_mean"],
                                "control_std": st["control_std"],
                                "mean_improvement": float(np.mean(c_s - f_s)),
                                "rel_improv_pct": st["relative_improvement_pct"],
                                "wins_3seed": st["wins"],
                                "paired_t_p": st["paired_t_p"] if st["paired_t_p"] is not None else 1.0,
                                "mbb_ci95_low": float(ci_lo),
                                "mbb_ci95_high": float(ci_hi),
                            }
                        )

        cache_payload = {
            "trial_rows": ds_trial_rows,
            "model_rows": ds_model_rows,
            "summary_rows": ds_summary_rows,
            "aq_subset_rows": ds_aq_subset_rows,
        }
        tmp_cache = cache_path.with_suffix(".tmp")
        tmp_cache.write_text(json.dumps(cache_payload), encoding="utf-8")
        tmp_cache.replace(cache_path)

        _clear_cuda(models_loaded.values())
        del models_loaded, err_store
        print(f"[Task 1B] {dataset} complete & cached in {time.perf_counter() - t_ds:.1f}s", flush=True)

    # Merge cached OOD datasets if all 3 exist
    if all((cache_dir / f"task1_{ds}.json").is_file() for ds in OOD_DATASETS):
        trial_rows, model_rows, summary_rows, aq_subset_rows = [], [], [], []
        for ds in OOD_DATASETS:
            payload = json.loads((cache_dir / f"task1_{ds}.json").read_text(encoding="utf-8"))
            trial_rows.extend(payload["trial_rows"])
            model_rows.extend(payload["model_rows"])
            summary_rows.extend(payload["summary_rows"])
            aq_subset_rows.extend(payload["aq_subset_rows"])
        write_csv(out_dir / "ood_regime_grid_trials.csv", trial_rows)
        write_csv(out_dir / "ood_regime_grid_models.csv", model_rows)
        write_csv(out_dir / "ood_regime_grid_summary.csv", summary_rows)
        if aq_subset_rows:
            write_csv(out_dir / "airquality_native_subset_eval.csv", aq_subset_rows)
        print(f"[Task 1] Merged all 3 OOD datasets -> CSVs written ({time.perf_counter() - t_start:.1f}s)", flush=True)
    else:
        ready = [ds for ds in OOD_DATASETS if (cache_dir / f"task1_{ds}.json").is_file()]
        print(f"[Task 1] Partial cache saved for {ready}; waiting for remaining OOD datasets before merge.", flush=True)


# =============================================================================
# Task 2: Prop 1 / Weyl Stratified Gain + Spectral-Error Correlation
# =============================================================================

@torch.no_grad()
def _compute_b16_d1_weyl_per_wc(model, clean_vals, mask_bool, phase, kappa0_mat, device):
    """Return per-(window, channel) mean lam_max(G), lam_max(G0), eps_norm under W_obs."""
    tok = model.tokenizer
    keys, _, weights_full, diagonal, _, _, obs_p = _extract_fp32_inputs(model, clean_vals, mask_bool, phase)
    with torch.autocast(device.type, enabled=False):
        inv_root = diagonal.rsqrt()
        weights = weights_full * obs_p.float()
        pos = weights > 0
        root = torch.where(pos, torch.where(pos, weights, 1.0).sqrt(), 0.0)[..., None]
        k_wh = keys * inv_root
        design = root * k_wh
        gram_dual = design @ design.transpose(-1, -2)  # (B, C, N, P, P)

        eff_w = weights * k_wh.square().sum(dim=-1)  # (B, C, N, P)
        gram0 = (eff_w[..., :, None] * eff_w[..., None, :]).sqrt() * kappa0_mat  # (B, C, N, P, P)

        active = gram_dual.diagonal(dim1=-2, dim2=-1).sum(dim=-1) > 1e-8  # (B, C, N)
        b_len, ch, n_p, p_len, _ = gram_dual.shape
        lam_actual = torch.zeros((b_len, ch, n_p), device=device, dtype=torch.float32)
        lam_ideal = torch.zeros((b_len, ch, n_p), device=device, dtype=torch.float32)
        eps_norm = torch.zeros((b_len, ch, n_p), device=device, dtype=torch.float32)

        if active.any():
            g_act = gram_dual[active]
            g0_act = gram0[active]
            err_act = g_act - g0_act
            # Concatenate along batch dim for single chunked eigvalsh pass
            cat = torch.cat((g_act, g0_act, err_act), dim=0)
            eigs = _safe_eigvalsh(cat, chunk_size=8192)
            m = g_act.shape[0]
            lam_actual[active] = eigs[:m, -1].clamp_min(0.0)
            lam_ideal[active] = eigs[m : 2 * m, -1].clamp_min(0.0)
            eps_norm[active] = eigs[2 * m :].abs().max(dim=-1).values

        cnt = active.sum(dim=-1).clamp_min(1).float()
        return (
            (lam_actual.sum(dim=-1) / cnt).cpu().numpy(),
            (lam_ideal.sum(dim=-1) / cnt).cpu().numpy(),
            (eps_norm.sum(dim=-1) / cnt).cpu().numpy(),
        )


@torch.no_grad()
def _compute_pb_window_spectral_and_mono(model, pb_vals, mask_bool, phase, clean_vals, base_obs, device):
    """Compute window-level Pure-Blackout spectral metrics (W_full) and clean-patch monotonicity."""
    tok = model.tokenizer
    # 1. Pure-Blackout W_full spectral & truncation error
    keys, targets, weights, diagonal, valid, anchor0, _ = _extract_fp32_inputs(model, pb_vals, mask_bool, phase)
    with torch.autocast(device.type, enabled=False):
        inv_root = diagonal.rsqrt()
        pos = weights > 0
        root = torch.where(pos, torch.where(pos, weights, 1.0).sqrt(), 0.0)[..., None]
        design = root * keys * inv_root
        gram_dual = design @ design.transpose(-1, -2)
        eigs = _safe_eigvalsh(gram_dual, chunk_size=8192).clamp_min(0.0)
        lam_max = eigs[..., -1]
        tr_g = eigs.sum(dim=-1)
        active = tr_g > 1e-8
        conc = torch.where(active, lam_max / tr_g.clamp_min(1e-12), torch.zeros_like(tr_g))

        eye_p = torch.eye(tok.patch, device=device, dtype=torch.float32)
        a_inv = torch.linalg.solve(gram_dual + RIDGE_SCALE * eye_p, eye_p.expand_as(gram_dual))
        anchor = anchor0
        u_err_list = []
        for p_idx in range(keys.shape[2]):
            r_tilde = root[:, :, p_idx] * (targets[:, :, p_idx] - keys[:, :, p_idx] @ anchor)
            sol = a_inv[:, :, p_idx] @ r_tilde
            d_p = design[:, :, p_idx]
            u_star = d_p.transpose(-1, -2) @ sol
            u_1 = (d_p.transpose(-1, -2) @ r_tilde) / RIDGE_SCALE
            u_err = (u_1 - u_star).square().sum(dim=(-1, -2)).sqrt()
            u_err_list.append(u_err)
            coeff = anchor + inv_root[:, None] * u_star
            anchor = torch.where(
                valid[:, :, p_idx, None, None],
                anchor + tok.ema * (coeff - anchor),
                anchor,
            )
        u_err_all = torch.stack(u_err_list, dim=2)
        act_cnt = active.sum(dim=(1, 2)).clamp_min(1).float()
        win_lam = (torch.where(active, lam_max, 0.0).sum(dim=(1, 2)) / act_cnt).cpu().numpy()
        win_conc = (conc.sum(dim=(1, 2)) / act_cnt).cpu().numpy()
        win_uerr = u_err_all.mean(dim=(1, 2)).cpu().numpy()

    # 2. Clean-patch neighbor monotonicity violation indicators per window (on clean patches if any)
    patches_c = clean_vals.float().transpose(1, 2).reshape(clean_vals.shape[0], clean_vals.shape[2], -1, tok.patch)
    obs_p_c = base_obs.bool().transpose(1, 2).reshape_as(patches_c)
    clean_p = obs_p_c.all(-1)  # (B, C, N)
    keys_c = F.normalize(tok.keys(patches_c[..., None]).float() + tok.key_position.float(), dim=-1)
    k_unit = F.normalize(keys_c * diagonal.rsqrt(), dim=-1)
    cos_mat = k_unit @ k_unit.transpose(-1, -2)
    lag_c = torch.stack(
        [torch.diagonal(cos_mat, offset=lag, dim1=-2, dim2=-1).mean(dim=-1) for lag in range(tok.patch)],
        dim=-1,
    )  # (B, C, N, 16)
    mono_viol = lag_c[:, :, :, 1:] > (lag_c[:, :, :, :-1] + 1e-6)  # (B, C, N, 15)
    mono_viol = mono_viol & clean_p.unsqueeze(-1)
    win_mono_full_cnt = mono_viol.sum(dim=(1, 2, 3)).cpu().numpy()
    win_mono_local_cnt = mono_viol[:, :, :, :6].sum(dim=(1, 2, 3)).cpu().numpy()
    win_has_clean_p = clean_p.any(dim=(1, 2)).cpu().numpy()
    return win_lam, win_conc, win_uerr, win_mono_full_cnt, win_mono_local_cnt, win_has_clean_p


def _summarize_tier_rows(rows_meta, tier_defs, sample_data):
    """Aggregate 3-seed metrics across stratified tiers without NaNs (empty tiers skipped)."""
    out = []
    n_seeds = len(SEEDS_3)
    for tier_name, tier_fn in tier_defs:
        per_seed = []
        for s_idx in range(n_seeds):
            sel = tier_fn(sample_data[s_idx])
            cnt = int(sel.sum())
            if cnt == 0:
                continue
            d = sample_data[s_idx]
            f_b16 = float(d["full_b16"][sel].mean())
            g_b16 = float(d["first_b16"][sel].mean())
            f_d1 = float(d["full_d1"][sel].mean())
            g_d1 = float(d["first_d1"][sel].mean())
            pen_full = f_b16 - f_d1
            pen_first = g_b16 - g_d1
            per_seed.append(
                {
                    "share_pct": 100.0 * cnt / float(sel.size),
                    "n_samples": float(cnt),
                    "full_b16": f_b16,
                    "first_b16": g_b16,
                    "gain": g_b16 - f_b16,
                    "rel_gain_pct": 100.0 * (g_b16 - f_b16) / max(g_b16, 1e-12),
                    "pen_first": pen_first,
                    "pen_full": pen_full,
                    "pen_red": pen_first - pen_full,
                    "win": 1 if g_b16 > f_b16 else 0,
                }
            )
        if not per_seed:
            continue
        ddof = 1 if len(per_seed) > 1 else 0
        out.append(
            {
                **rows_meta,
                "tier": tier_name,
                "seeds_present": len(per_seed),
                "share_pct_mean": float(np.mean([r["share_pct"] for r in per_seed])),
                "share_pct_std": float(np.std([r["share_pct"] for r in per_seed], ddof=ddof)),
                "n_samples_mean": float(np.mean([r["n_samples"] for r in per_seed])),
                "full_b16_mse_mean": float(np.mean([r["full_b16"] for r in per_seed])),
                "first_b16_mse_mean": float(np.mean([r["first_b16"] for r in per_seed])),
                "b16_mse_gain_mean": float(np.mean([r["gain"] for r in per_seed])),
                "b16_mse_gain_std": float(np.std([r["gain"] for r in per_seed], ddof=ddof)),
                "b16_rel_gain_pct_mean": float(np.mean([r["rel_gain_pct"] for r in per_seed])),
                "b16_rel_gain_pct_std": float(np.std([r["rel_gain_pct"] for r in per_seed], ddof=ddof)),
                "penalty_first_mean": float(np.mean([r["pen_first"] for r in per_seed])),
                "penalty_full_mean": float(np.mean([r["pen_full"] for r in per_seed])),
                "penalty_reduction_mean": float(np.mean([r["pen_red"] for r in per_seed])),
                "full_win_seeds": int(sum(r["win"] for r in per_seed)),
            }
        )
    return out


@torch.no_grad()
def run_task2(ckpts, out_dir, device):
    t_start = time.perf_counter()
    print("[Task 2] Starting Prop 1 / Weyl stratification & spectral-error correlation...", flush=True)
    iso_kernels = _load_isotonic_kernels(DIAG_DIR)
    idx_16 = torch.arange(16, device=device, dtype=torch.long)
    lag_mat_16 = torch.abs(idx_16[:, None] - idx_16[None, :])

    strat_rows = []
    corr_rows = []

    for dataset in DATASETS_H96:
        t_ds = time.perf_counter()
        settings = _dataset_settings(dataset)
        series = Stage4Series(DATA_DIR, dataset, settings)
        all_ids = series.ids[2]
        n_win = len(all_ids)
        channels = series.values.shape[1]
        eval_batch = 16 if dataset == "Electricity" else (32 if dataset == "Air-Quality" else 128)
        chunk_size = 256

        b16_np, d1_np = _build_block16_disp1_masks(n_win, 96, channels, seed=EVALUATION_SEED)
        chunks = []
        for start in range(0, n_win, chunk_size):
            end = start + chunk_size
            c_ids = all_ids[start:end]
            pb_data = make_evaluation_stage4(series, BURST, 2, torch.device("cpu"), ids=c_ids, protocols=())
            chunks.append(
                {
                    "start": start,
                    "end": end,
                    "ids": c_ids,
                    "pb_values": pb_data["values"],
                    "pb_mask": pb_data["mask"],
                    "clean_full": pb_data["clean_full"],
                    "base_obs": pb_data["base_obs"],
                    "target": pb_data["target"],
                    "target_obs": pb_data["target_obs"],
                    "phase": pb_data["phase"],
                    "b16_mask": torch.from_numpy(b16_np[start:end]),
                    "d1_mask": torch.from_numpy(d1_np[start:end]),
                }
            )

        for backbone in BACKBONES:
            wc_seed_data = []
            win_seed_data = []
            pb_seed_data = []
            seed_corrs = {m: [] for m in ("lam_max", "spec_conc", "u_trunc_err")}

            for seed in SEEDS_3:
                full_dir = ckpts[(dataset, 96, f"{backbone}_full", seed)]
                first_dir = ckpts[(dataset, 96, f"{backbone}_first", seed)]
                full_mdl, _, _ = _load_formal_fast(full_dir, channels, device)
                first_mdl, _, _ = _load_formal_fast(first_dir, channels, device)

                with np.load(full_dir / "windows.npz") as fz, np.load(first_dir / "windows.npz") as gz:
                    if not np.array_equal(fz["ids"], all_ids) or not np.array_equal(gz["ids"], all_ids):
                        raise ValueError(f"Window ID mismatch in {full_dir}")
                    pb_idx_f = list(fz["views"]).index("fixed-rate/Pure-Blackout")
                    pb_idx_g = list(gz["views"]).index("fixed-rate/Pure-Blackout")
                    pb_mse_full = fz["mse"][pb_idx_f].astype(np.float64)
                    pb_mse_first = gz["mse"][pb_idx_g].astype(np.float64)

                kappa0 = torch.from_numpy(iso_kernels[(dataset, backbone, seed)]).to(device)
                kappa0_mat = kappa0[lag_mat_16]

                # Accumulators across chunks
                acc = {
                    k: [] for k in (
                        "wc_valid_clean", "wc_full_b16", "wc_first_b16", "wc_full_d1", "wc_first_d1",
                        "wc_la_b16", "wc_la_d1", "wc_li_b16", "wc_li_d1", "wc_ea", "wc_eb",
                        "w_full_b16", "w_first_b16", "w_full_d1", "w_first_d1",
                        "pb_lam", "pb_conc", "pb_uerr", "pb_miss", "pb_mono_full", "pb_mono_local", "pb_has_cp",
                    )
                }

                for ch_d in chunks:
                    n_c = len(ch_d["ids"])
                    for b0 in range(0, n_c, eval_batch):
                        sl = slice(b0, b0 + eval_batch)
                        cb = ch_d["clean_full"][sl].to(device)
                        bo = ch_d["base_obs"][sl].to(device)
                        tb = ch_d["target"][sl].to(device)
                        tob = ch_d["target_obs"][sl].to(device)
                        ph = ch_d["phase"][sl].to(device)
                        m_b16 = ch_d["b16_mask"][sl].to(device) & bo
                        m_d1 = ch_d["d1_mask"][sl].to(device) & bo
                        v_b16 = torch.where(m_b16, cb, 0.0)
                        v_d1 = torch.where(m_d1, cb, 0.0)
                        pb_v = ch_d["pb_values"][sl].to(device)
                        pb_m = ch_d["pb_mask"][sl].to(device)

                        # Forward MSE for B16 & D1 (Full and First)
                        _, w_fb16, _, wc_fb16, wc_v1 = _forward_errors(full_mdl, v_b16, m_b16, ph, tb, tob, device, eval_batch, per_channel=True)
                        _, w_gb16, _, wc_gb16, _ = _forward_errors(first_mdl, v_b16, m_b16, ph, tb, tob, device, eval_batch, per_channel=True)
                        _, w_fd1, _, wc_fd1, _ = _forward_errors(full_mdl, v_d1, m_d1, ph, tb, tob, device, eval_batch, per_channel=True)
                        _, w_gd1, _, wc_gd1, _ = _forward_errors(first_mdl, v_d1, m_d1, ph, tb, tob, device, eval_batch, per_channel=True)

                        # Weyl & actual lam_max on B16 and D1 under Full's learned (K, D, gate)
                        la_b16, li_b16, ea_b16 = _compute_b16_d1_weyl_per_wc(full_mdl, cb, m_b16, ph, kappa0_mat, device)
                        la_d1, li_d1, eb_d1 = _compute_b16_d1_weyl_per_wc(full_mdl, cb, m_d1, ph, kappa0_mat, device)

                        # Pure-Blackout spectral quantities + clean patch monotonicity
                        p_lam, p_conc, p_uerr, p_mf, p_ml, p_hcp = _compute_pb_window_spectral_and_mono(
                            full_mdl, pb_v, pb_m, ph, cb, bo, device
                        )

                        clean_wc = bo.all(dim=1).cpu().numpy() & wc_v1
                        acc["wc_valid_clean"].append(clean_wc)
                        acc["wc_full_b16"].append(wc_fb16)
                        acc["wc_first_b16"].append(wc_gb16)
                        acc["wc_full_d1"].append(wc_fd1)
                        acc["wc_first_d1"].append(wc_gd1)
                        acc["wc_la_b16"].append(la_b16)
                        acc["wc_la_d1"].append(la_d1)
                        acc["wc_li_b16"].append(li_b16)
                        acc["wc_li_d1"].append(li_d1)
                        acc["wc_ea"].append(ea_b16)
                        acc["wc_eb"].append(eb_d1)

                        acc["w_full_b16"].append(w_fb16)
                        acc["w_first_b16"].append(w_gb16)
                        acc["w_full_d1"].append(w_fd1)
                        acc["w_first_d1"].append(w_gd1)

                        acc["pb_lam"].append(p_lam)
                        acc["pb_conc"].append(p_conc)
                        acc["pb_uerr"].append(p_uerr)
                        acc["pb_miss"].append((1.0 - pb_m.float().mean(dim=(1, 2))).cpu().numpy())
                        acc["pb_mono_full"].append(p_mf)
                        acc["pb_mono_local"].append(p_ml)
                        acc["pb_has_cp"].append(p_hcp)

                # Flatten / concatenate
                wc_mask = np.concatenate(acc["wc_valid_clean"], axis=0)
                la_a_wc = np.concatenate(acc["wc_la_b16"], axis=0)
                la_b_wc = np.concatenate(acc["wc_la_d1"], axis=0)
                li_a_wc = np.concatenate(acc["wc_li_b16"], axis=0)
                li_b_wc = np.concatenate(acc["wc_li_d1"], axis=0)
                ea_wc = np.concatenate(acc["wc_ea"], axis=0)
                eb_wc = np.concatenate(acc["wc_eb"], axis=0)

                wc_seed_data.append(
                    {
                        "full_b16": np.concatenate(acc["wc_full_b16"], axis=0)[wc_mask],
                        "first_b16": np.concatenate(acc["wc_first_b16"], axis=0)[wc_mask],
                        "full_d1": np.concatenate(acc["wc_full_d1"], axis=0)[wc_mask],
                        "first_d1": np.concatenate(acc["wc_first_d1"], axis=0)[wc_mask],
                        "ideal_gap": (li_a_wc - li_b_wc)[wc_mask],
                        "actual_gap": (la_a_wc - la_b_wc)[wc_mask],
                        "eps_sum": (ea_wc + eb_wc)[wc_mask],
                    }
                )

                # Window-level averages over clean_wc channels per window
                cnt_c = wc_mask.sum(axis=1)
                has_c = cnt_c > 0
                safe_c = np.maximum(cnt_c, 1)
                w_ig = (np.where(wc_mask, li_a_wc - li_b_wc, 0.0).sum(axis=1) / safe_c)[has_c]
                w_ag = (np.where(wc_mask, la_a_wc - la_b_wc, 0.0).sum(axis=1) / safe_c)[has_c]
                w_es = (np.where(wc_mask, ea_wc + eb_wc, 0.0).sum(axis=1) / safe_c)[has_c]
                win_seed_data.append(
                    {
                        "full_b16": np.concatenate(acc["w_full_b16"])[has_c],
                        "first_b16": np.concatenate(acc["w_first_b16"])[has_c],
                        "full_d1": np.concatenate(acc["w_full_d1"])[has_c],
                        "first_d1": np.concatenate(acc["w_first_d1"])[has_c],
                        "ideal_gap": w_ig,
                        "actual_gap": w_ag,
                        "eps_sum": w_es,
                    }
                )

                # Pure-Blackout monotonicity stratification + spectral-error correlation
                p_lam = np.concatenate(acc["pb_lam"])
                p_conc = np.concatenate(acc["pb_conc"])
                p_uerr = np.concatenate(acc["pb_uerr"])
                p_miss = np.concatenate(acc["pb_miss"])
                p_mf = np.concatenate(acc["pb_mono_full"])
                p_ml = np.concatenate(acc["pb_mono_local"])
                p_hcp = np.concatenate(acc["pb_has_cp"])
                delta_mse = pb_mse_first - pb_mse_full

                pb_seed_data.append(
                    {
                        "full_b16": pb_mse_full[p_hcp],
                        "first_b16": pb_mse_first[p_hcp],
                        "full_d1": pb_mse_full[p_hcp],
                        "first_d1": pb_mse_first[p_hcp],
                        "mono_full": p_mf[p_hcp],
                        "mono_local": p_ml[p_hcp],
                    }
                )

                for m_key, m_arr in (("lam_max", p_lam), ("spec_conc", p_conc), ("u_trunc_err", p_uerr)):
                    rho_sp, p_sp = spearmanr(m_arr, delta_mse)
                    rho_ps, p_ps = _partial_spearman(m_arr, delta_mse, p_miss)
                    seed_corrs[m_key].append((float(rho_sp), float(p_sp), float(rho_ps), float(p_ps)))

                _clear_cuda((full_mdl, first_mdl))
                del full_mdl, first_mdl

            # Stratification summaries
            weyl_tiers = (
                ("Tier-1_Strict_Weyl", lambda d: d["ideal_gap"] > d["eps_sum"]),
                ("Tier-2_Uncertified_Actual_OK", lambda d: (d["ideal_gap"] <= d["eps_sum"]) & (d["actual_gap"] >= -1e-7)),
                ("Tier-3_Actual_Prop1_Violation", lambda d: d["actual_gap"] < -1e-7),
                ("Tier-2+3_All_Uncertified", lambda d: d["ideal_gap"] <= d["eps_sum"]),
                ("ALL", lambda d: np.ones(len(d["ideal_gap"]), dtype=bool)),
            )
            strat_rows.extend(
                _summarize_tier_rows(
                    {"dataset": dataset, "backbone": backbone, "protocol": "Block16_vs_Disp1_Weyl", "granularity": "window"},
                    weyl_tiers,
                    win_seed_data,
                )
            )
            strat_rows.extend(
                _summarize_tier_rows(
                    {"dataset": dataset, "backbone": backbone, "protocol": "Block16_vs_Disp1_Weyl", "granularity": "window_channel"},
                    weyl_tiers,
                    wc_seed_data,
                )
            )
            pb_tiers = (
                ("PB_LocalMono_Zero", lambda d: d["mono_local"] == 0),
                ("PB_LocalMono_Violated", lambda d: d["mono_local"] > 0),
                ("PB_FullMono_Zero", lambda d: d["mono_full"] == 0),
                ("PB_FullMono_Violated", lambda d: d["mono_full"] > 0),
            )
            strat_rows.extend(
                _summarize_tier_rows(
                    {"dataset": dataset, "backbone": backbone, "protocol": "PureBlackout_Mono", "granularity": "window"},
                    pb_tiers,
                    pb_seed_data,
                )
            )

            for m_key, vals_list in seed_corrs.items():
                sp_r = [v[0] for v in vals_list]
                sp_p = [v[1] for v in vals_list]
                ps_r = [v[2] for v in vals_list]
                ps_p = [v[3] for v in vals_list]
                corr_rows.append(
                    {
                        "dataset": dataset,
                        "backbone": backbone,
                        "spectral_metric": m_key,
                        "n_windows": n_win,
                        "n_seeds": len(SEEDS_3),
                        "spearman_rho_mean": float(np.mean(sp_r)),
                        "spearman_rho_std": float(np.std(sp_r, ddof=1)),
                        "spearman_p_max": float(np.max(sp_p)),
                        "partial_spearman_rho_mean": float(np.mean(ps_r)),
                        "partial_spearman_rho_std": float(np.std(ps_r, ddof=1)),
                        "partial_spearman_p_max": float(np.max(ps_p)),
                        "n_pos_partial_seeds": int(sum(r > 0 for r in ps_r)),
                        "n_sig_partial_p005": int(sum(p < 0.05 for p in ps_p)),
                    }
                )
        print(f"[Task 2] {dataset} complete in {time.perf_counter() - t_ds:.1f}s", flush=True)

    # Aggregate 10-group correlation summary rows
    group_corrs = list(corr_rows)
    for scope, bb_filt in (("OVERALL_PATCH", "patch"), ("OVERALL_ITRANS", "itrans"), ("OVERALL_10GROUPS", None)):
        for m_key in ("lam_max", "spec_conc", "u_trunc_err"):
            sub = [r for r in group_corrs if r["spectral_metric"] == m_key and (bb_filt is None or r["backbone"] == bb_filt)]
            corr_rows.append(
                {
                    "dataset": scope,
                    "backbone": bb_filt if bb_filt else "all",
                    "spectral_metric": m_key,
                    "n_windows": int(np.sum([r["n_windows"] for r in sub])),
                    "n_seeds": len(SEEDS_3),
                    "spearman_rho_mean": float(np.mean([r["spearman_rho_mean"] for r in sub])),
                    "spearman_rho_std": float(np.std([r["spearman_rho_mean"] for r in sub], ddof=1)),
                    "spearman_p_max": float(np.max([r["spearman_p_max"] for r in sub])),
                    "partial_spearman_rho_mean": float(np.mean([r["partial_spearman_rho_mean"] for r in sub])),
                    "partial_spearman_rho_std": float(np.std([r["partial_spearman_rho_mean"] for r in sub], ddof=1)),
                    "partial_spearman_p_max": float(np.max([r["partial_spearman_p_max"] for r in sub])),
                    "n_pos_partial_seeds": int(sum(r["n_pos_partial_seeds"] for r in sub)),
                    "n_sig_partial_p005": int(sum(r["n_sig_partial_p005"] for r in sub)),
                }
            )

    write_csv(out_dir / "prop1_stratified_forecast_summary.csv", strat_rows)
    write_csv(out_dir / "prop1_spectral_error_corr.csv", corr_rows)
    print(f"[Task 2] All done in {time.perf_counter() - t_start:.1f}s", flush=True)


# =============================================================================
# Task 3: Layer 1 Initialization Boundary Diagnostics
# =============================================================================

@torch.no_grad()
def _gate_first_valid(gate, values, observed):
    """Exact First-Valid-Init inference wrapper for ReliabilityGate without modifying rw_ttr.py."""
    with torch.autocast(values.device.type, enabled=False):
        values = values.float()
        obs = observed.bool()
        alpha1, alpha2, decay, threshold = F.softplus(gate.raw.float()).unbind()
        intercept = gate.intercept.float()
        ticks = torch.arange(1, values.shape[1] + 1, device=values.device)[None, :, None]
        last_seen = torch.where(obs, ticks, 0).cummax(dim=1).values
        missing_age = ticks - last_seen
        missing_weight = gate.missing_floor + (gate.eta0 - gate.missing_floor) * (-decay * missing_age).exp()
        prev_missing = F.pad(missing_age[:, :-1], (0, 0, 1, 0))
        recovery = obs & (prev_missing > 0)
        slope = alpha1 + alpha2 * recovery.float()

        carrier = torch.zeros_like(values[:, 0])
        variance = torch.ones_like(carrier)
        last_obs = torch.zeros_like(carrier)
        prev_present = torch.zeros_like(obs[:, 0])
        seen_any = torch.zeros_like(obs[:, 0])
        carried, obs_weights = [], []

        for step in range(values.shape[1]):
            present = obs[:, step]
            first_valid = present & (~seen_any)
            reading = torch.where(present, values[:, step], carrier)
            delta_carrier = reading - carrier
            delta_prev = reading - last_obs
            use_prev = present & prev_present
            delta_abs = torch.where(
                use_prev,
                torch.minimum(delta_carrier.abs(), delta_prev.abs()),
                delta_carrier.abs(),
            )
            scale = variance.sqrt()
            innovation = delta_abs / (scale + 1e-5)
            weight_std = torch.sigmoid(intercept - slope[:, step] * (innovation - threshold).relu())
            weight = torch.where(first_valid, torch.ones_like(weight_std), weight_std)
            gain = torch.where(present, weight, torch.zeros_like(weight))
            carrier_next = carrier + gain * delta_carrier
            carrier = torch.where(first_valid, reading, carrier_next)

            # Only update running scale after scoring non-first_valid steps
            upd_var = gain.detach() * (~first_valid).float()
            residual = delta_abs.detach()
            capped = torch.minimum(residual, 3.0 * scale)
            variance = (variance + 0.05 * upd_var * (capped.square() - variance)).clamp_min(0.01)

            last_obs = torch.where(present, reading, last_obs)
            prev_present = present
            seen_any = seen_any | present
            carried.append(carrier)
            obs_weights.append(weight)

        carrier_seq = torch.stack(carried, dim=1)
        obs_w_seq = torch.stack(obs_weights, dim=1)
        filled = torch.where(obs, values, carrier_seq)
        weights = torch.where(obs, obs_w_seq, missing_weight)
        return filled, weights, carrier_seq


@torch.no_grad()
def _gate_warm_start(gate, warm_vals, warm_obs, curr_vals, curr_obs):
    """Exact Warm-Start-Init by running gate causally over [warm(96), curr(96)] and slicing tail."""
    w_len = warm_vals.shape[1]
    full_v = torch.cat((warm_vals, curr_vals), dim=1)
    full_o = torch.cat((warm_obs, curr_obs), dim=1)
    filled, weights, carrier, _ = gate(full_v, full_o)
    return filled[:, w_len:], weights[:, w_len:], carrier[:, w_len:]


@torch.no_grad()
def _forward_with_custom_gate(model, filled, weights, observed, phase):
    """Run frozen Layer 2 ridge solve + downstream encoder/forecast from custom Layer 1 outputs."""
    tok = model.tokenizer
    batch, length, channels = filled.shape
    with torch.autocast(filled.device.type, enabled=False):
        patches = filled.float().transpose(1, 2).reshape(batch, channels, -1, tok.patch)
        weights_p = weights.float().transpose(1, 2).reshape_as(patches)
        keys = F.normalize(tok.keys(patches[..., None]).float() + tok.key_position.float(), dim=-1)
        targets = (tok.targets(patches[..., None]) + tok.target_position).float()
        diagonal = F.softplus(tok.raw_diagonal.float()) + 1e-3
        anchor = tok.initial(phase).reshape(batch, 1, tok.width, tok.heads).float()
        valid = observed.bool().transpose(1, 2).reshape_as(patches).any(-1)

        inv_root = diagonal.rsqrt()[:, None]
        pos = weights_p > 0
        root = torch.where(pos, torch.where(pos, weights_p, 1.0).sqrt(), 0.0)[..., None]
        design = root * keys * inv_root.transpose(-1, -2)
        gram = design @ design.transpose(-1, -2)
        eye_p = torch.eye(tok.patch, device=filled.device, dtype=torch.float32)
        a_inv = torch.linalg.solve(gram + RIDGE_SCALE * eye_p, eye_p.expand_as(gram))
        coeffs = []
        for idx in range(keys.shape[2]):
            res = targets[:, :, idx] - keys[:, :, idx] @ anchor
            sol = a_inv[:, :, idx] @ (root[:, :, idx] * res)
            delta = design[:, :, idx].transpose(-1, -2) @ sol
            coeff = anchor + inv_root * delta
            coeffs.append(coeff)
            anchor = torch.where(valid[:, :, idx, None, None], anchor + tok.ema * (coeff - anchor), anchor)
        coefficients = torch.stack(coeffs, dim=2)

    with torch.autocast(filled.device.type, dtype=torch.float16, enabled=filled.device.type == "cuda"):
        tokens = tok.output(coefficients.flatten(-2).to(tok.output.weight.dtype))
        if hasattr(model, "position"):
            encoded = model.encoder((tokens + model.position).reshape(batch * channels, -1, tok.width))
            return model.forecast(encoded.flatten(1)).reshape(batch, channels, -1).transpose(1, 2)
        variates = model.patch_to_variate(tokens.flatten(-2))
        encoded = model.encoder(variates)
        return model.forecast(encoded).transpose(1, 2)


def _make_warm_prefix(series, c_ids, view_name):
    """Build deterministic 96-step warm-start prefix preceding each window start id."""
    warm_len = series.settings.lookback
    channels = series.values.shape[1]
    warm_starts = c_ids - warm_len
    if (warm_starts < 0).any():
        raise ValueError("Warm-start prefix out of bounds.")
    idx = warm_starts[:, None] + np.arange(warm_len)
    w_clean = series.values[idx]
    w_base = series.observed[idx]
    if view_name == "SF-Clean":
        return np.where(w_base, w_clean, 0.0).astype(np.float32), w_base

    n_w = len(c_ids)
    w_vals = np.empty_like(w_clean)
    w_obs = np.empty_like(w_base)
    signs = np.array([-1.0, 1.0], dtype=np.float32)
    for i, sid in enumerate(c_ids):
        rng = np.random.default_rng(np.random.SeedSequence([EVALUATION_SEED, series.dataset_id, 2, int(sid), 701]))
        if view_name in ("PB", "Rec"):
            synth = make_mask(BURST, (warm_len, channels), rng)
            obs = (w_base[i] & synth) if series.has_real_missing else synth
            vals = np.where(obs, w_clean[i], 0.0)
            if view_name == "Rec":
                rec_n, _, _, _ = paired_spikes(BURST, obs, rng, "fixed-rate")
                vals = np.where(obs, vals + rec_n, 0.0)
        elif view_name == "SF-RecSpike":
            sync_1ch = make_mask(BURST, (warm_len, 1), rng)
            obs = np.broadcast_to(sync_1ch, (warm_len, channels)).copy() & w_base[i]
            base_c = np.where(w_base[i], w_clean[i], 0.0)
            ff = locf(base_c, obs)
            rec_pos = recovery_mask(obs)
            rec_signs = rng.choice(signs, size=(warm_len, channels))
            vals = np.where(obs, base_c, ff)
            vals[rec_pos] += 3.5 * rec_signs[rec_pos]
        else:
            raise ValueError(f"Unknown view {view_name}")
        w_vals[i] = vals
        w_obs[i] = obs
    return w_vals.astype(np.float32), w_obs


@torch.no_grad()
def run_task3(ckpts, out_dir, device):
    t_start = time.perf_counter()
    print("[Task 3] Starting Layer 1 initialization boundary diagnostics...", flush=True)
    summary_rows = []
    drift_rows = []

    views_4 = ("SF-Clean", "PB", "Rec", "SF-RecSpike")
    init_modes = ("Zero-Init", "First-Valid-Init", "Warm-Start-Init")

    for dataset in OOD_DATASETS:
        t_ds = time.perf_counter()
        settings = _dataset_settings(dataset)
        series = Stage4Series(DATA_DIR, dataset, settings)
        all_ids = series.ids[2]
        n_win = len(all_ids)
        channels = series.values.shape[1]
        eval_batch = 64 if dataset == "Air-Quality" else 128

        # Prebuild chunks with 4 views + warm prefixes on CPU
        chunk_size = 256
        chunks = []
        for start in range(0, n_win, chunk_size):
            c_ids = all_ids[start : start + chunk_size]
            ev = make_evaluation_stage4(series, BURST, 2, torch.device("cpu"), ids=c_ids, protocols=("fixed-rate",))
            # SF-Clean and SF-RecSpike (use make_sensor_fault_bench directly for 100% RNG parity)
            sf_vals_clean = torch.where(ev["base_obs"], ev["clean_full"], 0.0)
            sf_obs_clean = ev["base_obs"]
            from rwttr.datasets import make_sensor_fault_bench
            sf_dict = make_sensor_fault_bench(series, ev, torch.device("cpu"), stable_window_seeds=True)

            view_tensors = {
                "SF-Clean": (sf_vals_clean, sf_obs_clean),
                "PB": (ev["values"], ev["mask"]),
                "Rec": (ev["views"]["fixed-rate"][0], ev["mask"]),
                "SF-RecSpike": sf_dict["SF-RecSpike"],
            }
            warm_tensors = {v: tuple(torch.from_numpy(a) for a in _make_warm_prefix(series, c_ids, v)) for v in views_4}
            chunks.append(
                {
                    "ids": c_ids,
                    "views": view_tensors,
                    "warm": warm_tensors,
                    "target": ev["target"],
                    "target_obs": ev["target_obs"],
                    "phase": ev["phase"],
                }
            )

        # Build continuous physical stream for overlap drift test (500 timestamps inside test split)
        val_end = series.meta["target_split_end_exclusive"][1]
        test_end = series.meta["target_split_end_exclusive"][2]
        # Need t_phys >= val_end + 96 + 48 and t_phys + 96 <= test_end
        t_min = val_end + 144
        t_max = test_end - 96
        phys_ts = np.linspace(t_min, t_max, 500, dtype=np.int64)

        stream_len = test_end - val_end + 96
        stream_base = val_end - 96
        s_clean = np.where(series.observed[stream_base : test_end], series.values[stream_base : test_end], 0.0).astype(np.float32)
        s_obs_clean = series.observed[stream_base : test_end].copy()

        rng_stream = np.random.default_rng(np.random.SeedSequence([EVALUATION_SEED + 301, series.dataset_id]))
        synth_stream = make_mask(BURST, (stream_len, channels), rng_stream)
        s_obs_rec = (s_obs_clean & synth_stream) if series.has_real_missing else synth_stream
        rec_n_stream, _, _, _ = paired_spikes(BURST, s_obs_rec, rng_stream, "fixed-rate")
        s_vals_rec = np.where(s_obs_rec, s_clean + rec_n_stream, 0.0).astype(np.float32)

        def slice_overlap(arr_vals, arr_obs, offset):
            rel = phys_ts - offset - stream_base
            idx_cur = rel[:, None] + np.arange(96)
            idx_warm = (rel - 96)[:, None] + np.arange(96)
            return (
                torch.from_numpy(arr_vals[idx_cur]),
                torch.from_numpy(arr_obs[idx_cur]),
                torch.from_numpy(arr_vals[idx_warm]),
                torch.from_numpy(arr_obs[idx_warm]),
            )

        ov_streams = {
            "SF-Clean": {off: slice_overlap(s_clean, s_obs_clean, off) for off in (0, 16, 48)},
            "Rec": {off: slice_overlap(s_vals_rec, s_obs_rec, off) for off in (0, 16, 48)},
        }

        for backbone in BACKBONES:
            mname = f"{backbone}_full"
            # Collect per-seed results
            acc_4view = {(im, vw): {"mse": [], "mae": []} for im in init_modes for vw in views_4}
            acc_drift = {(im, vw): {k: [] for k in ("d0_16_m", "d0_16_p95", "d0_16_gt", "d0_48_m", "d0_48_p95", "d0_48_gt", "d16_48_m")}
                         for im in init_modes for vw in ("SF-Clean", "Rec")}
            acc_spk4 = {im: {k: [] for k in ("w0_m", "w0_p50", "c_err0", "clean_mse", "spk4_mse")} for im in init_modes}

            for seed in SEEDS_3:
                ckpt_dir = ckpts[(dataset, 96, mname, seed)]
                mdl, _, _ = _load_formal_fast(ckpt_dir, channels, device)
                tok = mdl.tokenizer

                with np.load(ckpt_dir / "windows.npz") as z:
                    vlist = list(z["views"])
                    npz_ref = {
                        "SF-Clean": z["mse"][vlist.index("SF-Clean")].mean(),
                        "PB": z["mse"][vlist.index("fixed-rate/Pure-Blackout")].mean(),
                        "Rec": z["mse"][vlist.index("fixed-rate/Recovery-Spike")].mean(),
                        "SF-RecSpike": z["mse"][vlist.index("SF-RecSpike")].mean(),
                    }

                # 3A: 4-view evaluation + t=0 +4sigma spike probe
                for im in init_modes:
                    for vw in views_4:
                        mses, maes = [], []
                        spk_w0, spk_cerr, spk_mse_l = [], [], []
                        for ch_d in chunks:
                            v_cpu, o_cpu = ch_d["views"][vw]
                            wv_cpu, wo_cpu = ch_d["warm"][vw]
                            t_cpu, to_cpu, p_cpu = ch_d["target"], ch_d["target_obs"], ch_d["phase"]
                            for b0 in range(0, len(v_cpu), eval_batch):
                                sl = slice(b0, b0 + eval_batch)
                                v, o = v_cpu[sl].to(device), o_cpu[sl].to(device)
                                t, to, p = t_cpu[sl].to(device), to_cpu[sl].to(device), p_cpu[sl].to(device)
                                if im == "Zero-Init":
                                    filled, weights, carrier, _ = tok.gate(v, o)
                                elif im == "First-Valid-Init":
                                    filled, weights, carrier = _gate_first_valid(tok.gate, v, o)
                                else:
                                    wv, wo = wv_cpu[sl].to(device), wo_cpu[sl].to(device)
                                    filled, weights, carrier = _gate_warm_start(tok.gate, wv, wo, v, o)

                                pred = _forward_with_custom_gate(mdl, filled, weights, o, p)
                                w_mae, w_mse = _masked_window_errors(pred, t, to)
                                mses.append(w_mse.cpu().numpy())
                                maes.append(w_mae.cpu().numpy())

                                # t=0 +4sigma spike probe on SF-Clean
                                if vw == "SF-Clean":
                                    v_sp = v.clone()
                                    v_sp[:, 0] = torch.where(o[:, 0], v_sp[:, 0] + 4.0, v_sp[:, 0])
                                    if im == "Zero-Init":
                                        f_s, w_s, c_s, _ = tok.gate(v_sp, o)
                                    elif im == "First-Valid-Init":
                                        f_s, w_s, c_s = _gate_first_valid(tok.gate, v_sp, o)
                                    else:
                                        f_s, w_s, c_s = _gate_warm_start(tok.gate, wv, wo, v_sp, o)
                                    pred_s = _forward_with_custom_gate(mdl, f_s, w_s, o, p)
                                    _, s_mse = _masked_window_errors(pred_s, t, to)
                                    obs0 = o[:, 0]
                                    if obs0.any():
                                        spk_w0.append(w_s[:, 0][obs0].cpu().numpy())
                                        spk_cerr.append((c_s[:, 0] - v[:, 0]).abs()[obs0].cpu().numpy())
                                    spk_mse_l.append(s_mse.cpu().numpy())

                        mse_mean = float(np.concatenate(mses).mean())
                        mae_mean = float(np.concatenate(maes).mean())
                        acc_4view[(im, vw)]["mse"].append(mse_mean)
                        acc_4view[(im, vw)]["mae"].append(mae_mean)

                        if im == "Zero-Init" and dataset == "ETTh1" and backbone == "patch" and seed == 17:
                            diff_z = abs(mse_mean - float(npz_ref[vw]))
                            print(f"[Task 3] Zero-Init parity {vw}: |delta|={diff_z:.3e}", flush=True)
                            if diff_z > 1e-4:
                                raise RuntimeError(f"Zero-Init parity failed on {vw}: {diff_z}")

                        if vw == "SF-Clean":
                            w0_arr = np.concatenate(spk_w0)
                            cerr_arr = np.concatenate(spk_cerr)
                            acc_spk4[im]["w0_m"].append(float(w0_arr.mean()))
                            acc_spk4[im]["w0_p50"].append(float(np.median(w0_arr)))
                            acc_spk4[im]["c_err0"].append(float(cerr_arr.mean()))
                            acc_spk4[im]["clean_mse"].append(mse_mean)
                            acc_spk4[im]["spk4_mse"].append(float(np.concatenate(spk_mse_l).mean()))

                # 3B: Overlap boundary weight drift at t_phys (500 timestamps)
                for vw in ("SF-Clean", "Rec"):
                    for im in init_modes:
                        w_pos = {}
                        obs_pos = {}
                        for off in (0, 16, 48):
                            cv, co, wv, wo = [t.to(device) for t in ov_streams[vw][off]]
                            if im == "Zero-Init":
                                _, weights, _, _ = tok.gate(cv, co)
                            elif im == "First-Valid-Init":
                                _, weights, _ = _gate_first_valid(tok.gate, cv, co)
                            else:
                                _, weights, _ = _gate_warm_start(tok.gate, wv, wo, cv, co)
                            w_pos[off] = weights[:, off].cpu().numpy()
                            obs_pos[off] = co[:, off].cpu().numpy()
                        # Check on observed positions
                        if not (np.array_equal(obs_pos[0], obs_pos[16]) and np.array_equal(obs_pos[0], obs_pos[48])):
                            raise RuntimeError("Overlap timestamp alignment mismatch")
                        valid_o = obs_pos[0]
                        d0_16 = np.abs(w_pos[0] - w_pos[16])[valid_o]
                        d0_48 = np.abs(w_pos[0] - w_pos[48])[valid_o]
                        d16_48 = np.abs(w_pos[16] - w_pos[48])[valid_o]
                        ad = acc_drift[(im, vw)]
                        ad["d0_16_m"].append(float(d0_16.mean()))
                        ad["d0_16_p95"].append(float(np.percentile(d0_16, 95)))
                        ad["d0_16_gt"].append(100.0 * float(np.mean(d0_16 > 0.1)))
                        ad["d0_48_m"].append(float(d0_48.mean()))
                        ad["d0_48_p95"].append(float(np.percentile(d0_48, 95)))
                        ad["d0_48_gt"].append(100.0 * float(np.mean(d0_48 > 0.1)))
                        ad["d16_48_m"].append(float(d16_48.mean()))

                _clear_cuda((mdl,))
                del mdl

            # Summarize 3 seeds
            for vw in views_4:
                z_mse = np.array(acc_4view[("Zero-Init", vw)]["mse"])
                z_mae = np.array(acc_4view[("Zero-Init", vw)]["mae"])
                for im in init_modes:
                    m_arr = np.array(acc_4view[(im, vw)]["mse"])
                    a_arr = np.array(acc_4view[(im, vw)]["mae"])
                    summary_rows.append(
                        {
                            "dataset": dataset,
                            "backbone": backbone,
                            "init_mode": im,
                            "view": vw,
                            "n_windows": n_win,
                            "mse_mean": float(m_arr.mean()),
                            "mse_std": float(m_arr.std(ddof=1)),
                            "mae_mean": float(a_arr.mean()),
                            "mae_std": float(a_arr.std(ddof=1)),
                            "delta_mse_vs_zero_pct": float(100.0 * np.mean((m_arr - z_mse) / z_mse)),
                            "delta_mae_vs_zero_pct": float(100.0 * np.mean((a_arr - z_mae) / z_mae)),
                        }
                    )

            for vw in ("SF-Clean", "Rec"):
                for im in init_modes:
                    ad = acc_drift[(im, vw)]
                    sp4 = acc_spk4[im]
                    c_m = np.array(sp4["clean_mse"])
                    s_m = np.array(sp4["spk4_mse"])
                    drift_rows.append(
                        {
                            "dataset": dataset,
                            "backbone": backbone,
                            "view": vw,
                            "init_mode": im,
                            "n_timestamps": len(phys_ts),
                            "drift_0_16_mean": float(np.mean(ad["d0_16_m"])),
                            "drift_0_16_p95": float(np.mean(ad["d0_16_p95"])),
                            "drift_0_16_gt01_pct": float(np.mean(ad["d0_16_gt"])),
                            "drift_0_48_mean": float(np.mean(ad["d0_48_m"])),
                            "drift_0_48_p95": float(np.mean(ad["d0_48_p95"])),
                            "drift_0_48_gt01_pct": float(np.mean(ad["d0_48_gt"])),
                            "drift_16_48_mean": float(np.mean(ad["d16_48_m"])),
                            "spike4_w0_mean": float(np.mean(sp4["w0_m"])),
                            "spike4_w0_p50": float(np.mean(sp4["w0_p50"])),
                            "spike4_carrier_err0_mean": float(np.mean(sp4["c_err0"])),
                            "spike4_clean_mse_mean": float(c_m.mean()),
                            "spike4_mse_mean": float(s_m.mean()),
                            "spike4_mse_delta": float(np.mean(s_m - c_m)),
                            "spike4_mse_ratio": float(np.mean(s_m / c_m)),
                        }
                    )
        print(f"[Task 3] {dataset} complete in {time.perf_counter() - t_ds:.1f}s", flush=True)

    write_csv(out_dir / "layer1_init_boundary_summary.csv", summary_rows)
    write_csv(out_dir / "layer1_init_overlap_drift.csv", drift_rows)
    print(f"[Task 3] All done in {time.perf_counter() - t_start:.1f}s", flush=True)


# =============================================================================
# Task 4: Batched Cholesky vs Solve(A, I) + Lookback L Scaling Latency
# =============================================================================

@torch.no_grad()
def _solve_batched_inv(keys, targets, weights, diagonal, anchor, valid, ema):
    with torch.autocast(keys.device.type, enabled=False):
        inv_root = diagonal.rsqrt()[:, None]
        pos = weights > 0
        root = torch.where(pos, torch.where(pos, weights, 1.0).sqrt(), 0.0)[..., None]
        design = root * keys * inv_root.transpose(-1, -2)
        gram = design @ design.transpose(-1, -2)
        eye = torch.eye(keys.shape[-2], device=keys.device, dtype=torch.float32).expand_as(gram)
        a_inv = torch.linalg.solve(gram + RIDGE_SCALE * eye, eye)
        coeffs = []
        for idx in range(keys.shape[2]):
            res = targets[:, :, idx] - keys[:, :, idx] @ anchor
            sol = a_inv[:, :, idx] @ (root[:, :, idx] * res)
            delta = design[:, :, idx].transpose(-1, -2) @ sol
            coeff = anchor + inv_root * delta
            coeffs.append(coeff)
            anchor = torch.where(valid[:, :, idx, None, None], anchor + ema * (coeff - anchor), anchor)
        return torch.stack(coeffs, dim=2)


@torch.no_grad()
def _solve_batched_cholesky(keys, targets, weights, diagonal, anchor, valid, ema):
    with torch.autocast(keys.device.type, enabled=False):
        inv_root = diagonal.rsqrt()[:, None]
        pos = weights > 0
        root = torch.where(pos, torch.where(pos, weights, 1.0).sqrt(), 0.0)[..., None]
        design = root * keys * inv_root.transpose(-1, -2)
        gram = design @ design.transpose(-1, -2)
        eye = torch.eye(keys.shape[-2], device=keys.device, dtype=torch.float32)
        chol = torch.linalg.cholesky(gram + RIDGE_SCALE * eye)
        coeffs = []
        for idx in range(keys.shape[2]):
            res = targets[:, :, idx] - keys[:, :, idx] @ anchor
            sol = torch.cholesky_solve(root[:, :, idx] * res, chol[:, :, idx])
            delta = design[:, :, idx].transpose(-1, -2) @ sol
            coeff = anchor + inv_root * delta
            coeffs.append(coeff)
            anchor = torch.where(valid[:, :, idx, None, None], anchor + ema * (coeff - anchor), anchor)
        return torch.stack(coeffs, dim=2)


@torch.no_grad()
def _solve_sequential(keys, targets, weights, diagonal, anchor, valid, ema):
    with torch.autocast(keys.device.type, enabled=False):
        inv_root = diagonal.rsqrt()[:, None]
        pos = weights > 0
        root = torch.where(pos, torch.where(pos, weights, 1.0).sqrt(), 0.0)[..., None]
        design = root * keys * inv_root.transpose(-1, -2)
        gram = design @ design.transpose(-1, -2)
        eye = torch.eye(keys.shape[-2], device=keys.device, dtype=torch.float32)
        a_mat = gram + RIDGE_SCALE * eye
        coeffs = []
        for idx in range(keys.shape[2]):
            res = targets[:, :, idx] - keys[:, :, idx] @ anchor
            sol = torch.linalg.solve(a_mat[:, :, idx], root[:, :, idx] * res)
            delta = design[:, :, idx].transpose(-1, -2) @ sol
            coeff = anchor + inv_root * delta
            coeffs.append(coeff)
            anchor = torch.where(valid[:, :, idx, None, None], anchor + ema * (coeff - anchor), anchor)
        return torch.stack(coeffs, dim=2)


@torch.no_grad()
def _linear_system_residuals(solver_name, keys, targets, weights, diagonal, anchor0, valid, ema):
    """Compute exact FP64 linear system residuals ||A S - r_tilde||_F / (||r_tilde||_F + 1e-12) and cond(A)."""
    with torch.autocast(keys.device.type, enabled=False):
        inv_root = diagonal.rsqrt()[:, None]
        pos = weights > 0
        root = torch.where(pos, torch.where(pos, weights, 1.0).sqrt(), 0.0)[..., None]
        design = root * keys * inv_root.transpose(-1, -2)
        gram = design @ design.transpose(-1, -2)
        eye = torch.eye(keys.shape[-2], device=keys.device, dtype=torch.float32)
        a_mat = gram + RIDGE_SCALE * eye
        eigs = torch.linalg.eigvalsh(a_mat.double()).clamp_min(1e-12)
        cond_a = (eigs[..., -1] / eigs[..., 0]).cpu().numpy()

        if solver_name == "batched_solve_inv":
            a_inv = torch.linalg.solve(a_mat, eye.expand_as(a_mat))
        elif solver_name == "batched_cholesky":
            chol = torch.linalg.cholesky(a_mat)
        anchor = anchor0.clone()
        rel_res_list = []
        coeffs = []
        for idx in range(keys.shape[2]):
            res = targets[:, :, idx] - keys[:, :, idx] @ anchor
            rhs = root[:, :, idx] * res
            if solver_name == "batched_solve_inv":
                sol = a_inv[:, :, idx] @ rhs
            elif solver_name == "batched_cholesky":
                sol = torch.cholesky_solve(rhs, chol[:, :, idx])
            else:
                sol = torch.linalg.solve(a_mat[:, :, idx], rhs)
            err = a_mat[:, :, idx].double() @ sol.double() - rhs.double()
            rel = err.square().sum(dim=(-1, -2)).sqrt() / (rhs.double().square().sum(dim=(-1, -2)).sqrt() + 1e-12)
            rel_res_list.append(rel.cpu().numpy())
            delta = design[:, :, idx].transpose(-1, -2) @ sol
            coeff = anchor + inv_root * delta
            coeffs.append(coeff)
            anchor = torch.where(valid[:, :, idx, None, None], anchor + ema * (coeff - anchor), anchor)
        return torch.stack(coeffs, dim=2), np.stack(rel_res_list, axis=2), cond_a


@torch.no_grad()
def run_task4(ckpts, out_dir, device):
    t_start = time.perf_counter()
    print("[Task 4] Starting Cholesky vs solve(A, I) & lookback scaling benchmarks...", flush=True)
    if device.type != "cuda":
        raise RuntimeError("Task 4 GPU benchmarks require CUDA.")

    # 4.1 Solver accuracy and latency
    bench_rows = []
    ds_configs = (("ETTh1", 32), ("Weather", 32), ("Air-Quality", 32), ("Electricity", 16))
    solvers = (
        ("batched_solve_inv", _solve_batched_inv),
        ("batched_cholesky", _solve_batched_cholesky),
        ("sequential_solve", _solve_sequential),
    )

    for dataset, max_bs in ds_configs:
        settings = _dataset_settings(dataset)
        series = Stage4Series(DATA_DIR, dataset, settings)
        channels = series.values.shape[1]
        ids = series.ids[2][:max_bs]
        ev = make_evaluation_stage4(series, BURST, 2, device, ids=ids, protocols=())

        for backbone in BACKBONES:
            ckpt_dir = ckpts[(dataset, 96, f"{backbone}_full", 17)]
            mdl, _, _ = load_formal_model(ckpt_dir, channels, device)
            tok = mdl.tokenizer
            keys, targets, weights, diagonal, valid, anchor0, _ = _extract_fp32_inputs(
                mdl, ev["values"], ev["mask"], ev["phase"]
            )

            # Accuracy & residuals on max_bs
            h_ref, res_seq, cond_a = _linear_system_residuals(
                "sequential_solve", keys, targets, weights, diagonal, anchor0, valid, tok.ema
            )
            acc_metrics = {"sequential_solve": (0.0, 0.0, float(res_seq.max()), float(res_seq.mean()))}
            for s_name in ("batched_solve_inv", "batched_cholesky"):
                h_cur, res_cur, _ = _linear_system_residuals(
                    s_name, keys, targets, weights, diagonal, anchor0, valid, tok.ema
                )
                diff = (h_cur - h_ref).abs()
                acc_metrics[s_name] = (
                    float(diff.max().item()),
                    float(diff.mean().item()),
                    float(res_cur.max()),
                    float(res_cur.mean()),
                )

            # Timing at both max_bs and bs=1
            for bs in (max_bs, 1):
                k_b = keys[:bs].contiguous()
                t_b = targets[:bs].contiguous()
                w_b = weights[:bs].contiguous()
                v_b = valid[:bs].contiguous()
                a_b = anchor0[:bs].contiguous()

                seq_p95 = None
                timings = {}
                for s_name, fn in reversed(solvers):  # run sequential_solve first to get denominator
                    for _ in range(20):
                        fn(k_b, t_b, w_b, diagonal, a_b, v_b, tok.ema)
                    synchronize(device)
                    ms = []
                    for _ in range(100):
                        synchronize(device)
                        t0 = time.perf_counter()
                        fn(k_b, t_b, w_b, diagonal, a_b, v_b, tok.ema)
                        synchronize(device)
                        ms.append((time.perf_counter() - t0) * 1000.0)
                    p50 = float(np.median(ms))
                    p95 = float(np.percentile(ms, 95))
                    mean_t = float(np.mean(ms))
                    timings[s_name] = (p50, p95, mean_t)
                    if s_name == "sequential_solve":
                        seq_p95 = p95

                for s_name, _ in solvers:
                    p50, p95, mean_t = timings[s_name]
                    max_d, mean_d, max_r, mean_r = acc_metrics[s_name]
                    bench_rows.append(
                        {
                            "dataset": dataset,
                            "channels": channels,
                            "backbone": backbone,
                            "batch": bs,
                            "solver": s_name,
                            "max_abs_coeff_diff_vs_seq": max_d,
                            "mean_abs_coeff_diff_vs_seq": mean_d,
                            "max_rel_residual": max_r,
                            "mean_rel_residual": mean_r,
                            "cond_A_p50": float(np.median(cond_a)),
                            "cond_A_p95": float(np.percentile(cond_a, 95)),
                            "cond_A_max": float(np.max(cond_a)),
                            "solver_p50_ms": p50,
                            "solver_p95_ms": p95,
                            "solver_mean_ms": mean_t,
                            "speedup_vs_seq_p95": float(seq_p95 / max(p95, 1e-9)),
                        }
                    )
            _clear_cuda((mdl,))
            del mdl
        del ev

    write_csv(out_dir / "cholesky_vs_solve_benchmark.csv", bench_rows)
    print(f"[Task 4.1] Wrote cholesky_vs_solve_benchmark.csv ({time.perf_counter() - t_start:.1f}s)", flush=True)

    # 4.2 Lookback L in {96, 192, 336} scaling latency
    scale_rows = []
    for dataset in ("ETTh1", "Weather"):
        base_set = _dataset_settings(dataset, horizon=96, lookback=96)
        series = Stage4Series(DATA_DIR, dataset, base_set)
        channels = series.values.shape[1]
        val_end = series.meta["target_split_end_exclusive"][1]
        rng = np.random.default_rng(EVALUATION_SEED)

        temp_rows = []
        for lookback in (96, 192, 336):
            n_patches = lookback // 16
            set_l = replace(base_set, lookback=lookback)
            # Slice 32 real windows from test split
            starts = val_end + np.arange(32) * 16
            past = starts[:, None] + np.arange(lookback)
            clean_32 = series.values[past]
            obs_32 = series.observed[past] & (rng.random(clean_32.shape) > 0.5)
            vals_32 = np.where(obs_32, clean_32, 0.0).astype(np.float32)
            phase_32 = series.phase[starts]

            for mname in ("patch_linear", "patch_full", "itrans_linear", "itrans_full"):
                torch.manual_seed(17)
                mdl = build_stage4_model(
                    mname, channels, set_l, fast_solve=True, cudagraph_scan=True, eta0=0.5
                ).to(device).eval()
                n_params = sum(p.numel() for p in mdl.parameters())

                for bs in (32, 1):
                    v_t = torch.as_tensor(vals_32[:bs], device=device)
                    m_t = torch.as_tensor(obs_32[:bs], device=device)
                    p_t = torch.as_tensor(phase_32[:bs], device=device)
                    with torch.autocast(device.type, dtype=torch.float16, enabled=True):
                        for _ in range(20):
                            mdl(v_t, m_t, p_t)
                        synchronize(device)
                        ms = []
                        for _ in range(100):
                            synchronize(device)
                            t0 = time.perf_counter()
                            mdl(v_t, m_t, p_t)
                            synchronize(device)
                            ms.append((time.perf_counter() - t0) * 1000.0)
                    temp_rows.append(
                        {
                            "dataset": dataset,
                            "channels": channels,
                            "lookback": lookback,
                            "n_patches": n_patches,
                            "batch": bs,
                            "model": mname,
                            "parameters": n_params,
                            "p50_ms": float(np.median(ms)),
                            "p95_ms": float(np.percentile(ms, 95)),
                            "mean_ms": float(np.mean(ms)),
                        }
                    )
                _clear_cuda((mdl,))
                del mdl

        # Add ratio vs L=96 and vs matching Linear
        lookup = {(r["lookback"], r["batch"], r["model"]): r["p95_ms"] for r in temp_rows}
        for r in temp_rows:
            bb = r["model"].split("_")[0]
            r["p95_ratio_vs_L96"] = float(r["p95_ms"] / lookup[(96, r["batch"], r["model"])])
            r["p95_ratio_vs_linear"] = float(r["p95_ms"] / lookup[(r["lookback"], r["batch"], f"{bb}_linear")])
            scale_rows.append(r)

    write_csv(out_dir / "lookback_scaling_latency.csv", scale_rows)
    print(f"[Task 4] All done in {time.perf_counter() - t_start:.1f}s", flush=True)


def verify_outputs(out_dir):
    """Check all expected CSVs exist, are non-empty, and contain zero NaN/Inf."""
    import csv as pycsv
    expected = (
        "airquality_native_gap_stats.csv",
        "airquality_native_subset_eval.csv",
        "ood_regime_grid_trials.csv",
        "ood_regime_grid_models.csv",
        "ood_regime_grid_summary.csv",
        "prop1_stratified_forecast_summary.csv",
        "prop1_spectral_error_corr.csv",
        "layer1_init_boundary_summary.csv",
        "layer1_init_overlap_drift.csv",
        "cholesky_vs_solve_benchmark.csv",
        "lookback_scaling_latency.csv",
    )
    for fname in expected:
        p = out_dir / fname
        if not p.is_file():
            raise FileNotFoundError(f"Missing output CSV: {p}")
        with p.open(encoding="utf-8", newline="") as f:
            rows = list(pycsv.DictReader(f))
        if not rows:
            raise ValueError(f"Empty CSV: {p}")
        for idx, row in enumerate(rows):
            for k, v in row.items():
                if v is None or v == "" or str(v).lower() in {"nan", "inf", "-inf"}:
                    raise ValueError(f"Invalid value ({v!r}) in {fname} row {idx} col {k}")
        print(f"  [OK] {fname}: {len(rows)} rows, 0 NaN/Inf")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", type=int, choices=(1, 2, 3, 4), default=(1, 2, 3, 4))
    parser.add_argument("--ood-datasets", nargs="+", choices=OOD_DATASETS, default=OOD_DATASETS)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    if args.verify_only:
        verify_outputs(args.out)
        return

    device = torch.device(args.device)
    torch.set_num_threads(4)
    ckpts = index_formal_checkpoints()
    t0 = time.perf_counter()

    if 4 in args.tasks:
        run_task4(ckpts, args.out, device)
    if 3 in args.tasks:
        run_task3(ckpts, args.out, device)
    if 2 in args.tasks:
        run_task2(ckpts, args.out, device)
    if 1 in args.tasks:
        run_task1(ckpts, args.out, device, ood_datasets=tuple(args.ood_datasets))

    all_ready = all(
        (args.out / fn).is_file()
        for fn in (
            "airquality_native_gap_stats.csv",
            "airquality_native_subset_eval.csv",
            "ood_regime_grid_trials.csv",
            "ood_regime_grid_models.csv",
            "ood_regime_grid_summary.csv",
            "prop1_stratified_forecast_summary.csv",
            "prop1_spectral_error_corr.csv",
            "layer1_init_boundary_summary.csv",
            "layer1_init_overlap_drift.csv",
            "cholesky_vs_solve_benchmark.csv",
            "lookback_scaling_latency.csv",
        )
    )
    if all_ready:
        verify_outputs(args.out)
    print(f"[ALL COMPLETE] Total wall time: {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
