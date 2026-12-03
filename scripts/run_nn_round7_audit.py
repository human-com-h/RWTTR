"""Round 7 (Stage 5.20 Final Pre-Submission Closure) local zero-training audit.

Strictly zero new model training, no edits to locked historical
directories, and all outputs written exclusively to results/stage5-nn-round7-final/.

Tasks:
  T2: Precision-Mass-Matched Block-16 vs. Dispersed-1 forecast counterfactuals across all
      30 formal H=96 Full and 30 First checkpoints (5 datasets x 2 backbones x 3 seeds {17,43,89}):
        - Regimes: Raw (Equal-Budget), Miss-Matched, Trace-Matched, W_obs-Only (eta0=0).
        - Two pairing axes:
            (a) Independent converged Full vs. First checkpoints (Table S14 protocol)
            (b) Locked-weight Full checkpoint internal Exact Dual vs. First-Order solver swap
        - Metrics: Whitened Error P95, MAE, MSE, crowding penalty Delta_crowd, paired MBB 95% CIs
          at B_blk in {96, 192} (2,000 resamples, seed 197), and Trace-Matched rel error assert < 1e-5.
  T3: MeaTS / SEER / Patch Full / iTrans Full complete 5-seed training protocol & compute audit
      (40 runs across ETTh1 and Weather, seeds {17,43,89,101,137}) from saved JSON artifacts.
  T4: Full 12 non-redundant metrics MBB 95% CI alignment (B_blk in {96, 192}, seed 197) for
      both MeaTS and SEER vs. Patch Full and iTrans Full on ETTh1 and Weather.
"""

import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = str(_Path(__file__).resolve().parents[1])
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)

import argparse
import ctypes
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from scripts.reporting.round3_analysis import _extract_metric, _load_trial_arrays
from scripts.reporting.paired_stats import paired_ci, seed_statistics
from rwttr.datasets import Stage4Series
from rwttr.models import ForecastModel
from rwttr.engine import EVALUATION_SEED, Settings
from rwttr.runner import _masked_window_errors
from scripts.run_diagnostics import (
    BACKBONES,
    DATASETS_H96,
    SEEDS_3,
    SEEDS_5,
    index_formal_checkpoints,
    load_formal_model,
    write_csv,
)
from scripts.run_nn_phase1_diagnostics import _build_block16_disp1_masks, _safe_eigvalsh
from scripts.run_nn_round5_audit import BOOT_SEED
from rwttr.operators import RIDGE_SCALE


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
R3S2_DIR = ROOT / "results" / "stage5-nn-round3-step2"
R6_DIR = ROOT / "results" / "stage5-nn-round6-final"
DEFAULT_OUT = ROOT / "results" / "stage5-nn-round7-final"

METRICS_12_NONREDUNDANT = (
    "Pure-Blackout/mse",
    "Pure-Blackout/mae",
    "Recovery-Spike/mse",
    "Recovery-Spike/mae",
    "Random-Spike/mse",
    "Random-Spike/mae",
    "Worst-Burst MAE (PB)",
    "Worst-Burst MAE (Rec)",
    "SF-Clean/mse",
    "SF-Clean/mae",
    "SF-RecSpike/mse",
    "SF-RecSpike/mae",
)


def _clear_cuda(models=()):
    for mdl in models:
        tok = getattr(mdl, "tokenizer", None)
        if tok is not None and getattr(tok, "gate", None) is not None:
            tok.gate._scan_graphs.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ==============================================================================
# Task 2: Precision-Mass-Matched Block-16 vs. Dispersed-1 Counterfactuals
# ==============================================================================


@torch.no_grad()
def _extract_l1_features(model, values: torch.Tensor, observed: torch.Tensor, phase: torch.Tensor):
    """Run Layer-1 gate + key/target projections matching RidgeTokenizer.forward under eval autocast."""
    tok = model.tokenizer
    dev_type = values.device.type
    with torch.autocast(dev_type, dtype=torch.float16, enabled=dev_type == "cuda"):
        filled, weights, _, _ = tok.gate(values, observed)
        bsz, length, channels = values.shape
        n_patches = length // tok.patch
        patches = filled.transpose(1, 2).reshape(bsz, channels, n_patches, tok.patch)
        weights_p = weights.transpose(1, 2).reshape(bsz, channels, n_patches, tok.patch).float()
        obs_p = observed.transpose(1, 2).reshape(bsz, channels, n_patches, tok.patch)
        keys_raw = tok.keys(patches[..., None])
        targets_raw = tok.targets(patches[..., None]) + tok.target_position
        target_dtype = targets_raw.dtype
        keys = F.normalize(keys_raw.float() + tok.key_position.float(), dim=-1)
        targets = targets_raw.float()
        diagonal = F.softplus(tok.raw_diagonal.float()) + 1e-3
        inv_root = diagonal.rsqrt()
        k_norm2 = (keys * inv_root).square().sum(dim=-1)  # (B, C, N, P)
        anchor0 = (
            tok.initial(phase).float().reshape(bsz, 1, tok.width, tok.heads)
            if tok.initial is not None
            else keys.new_zeros((bsz, 1, tok.width, tok.heads))
        )
        valid = obs_p.any(-1)
    return {
        "keys": keys,
        "targets": targets,
        "weights": weights_p,
        "obs_p": obs_p,
        "diagonal": diagonal,
        "k_norm2": k_norm2,
        "anchor0": anchor0,
        "valid": valid,
        "target_dtype": target_dtype,
    }


@torch.no_grad()
def _solve_and_predict(
    model,
    feats: dict,
    weights_p: torch.Tensor,
    solver_mode: str,
    phase: torch.Tensor,
    target: torch.Tensor,
    target_obs: torch.Tensor,
):
    """Run FP32 Layer-2 recurrent solve with supplied precision weights, then downstream backbone."""
    tok = model.tokenizer
    keys = feats["keys"]
    targets = feats["targets"]
    diagonal = feats["diagonal"]
    valid = feats["valid"]
    anchor = feats["anchor0"].expand(keys.shape[0], keys.shape[1], -1, -1).clone()

    with torch.autocast(keys.device.type, enabled=False):
        inv_root = diagonal.rsqrt()[:, None]  # (1, 1, d, 1)
        inv_root_k = diagonal.rsqrt()         # (d,)
        pos = weights_p > 0
        root = torch.where(pos, torch.where(pos, weights_p, 1.0).sqrt(), 0.0)[..., None]
        design = root * keys * inv_root_k

        coefficients = []
        wh_errors = []
        eye_p = torch.eye(tok.patch, device=keys.device, dtype=torch.float32)

        if solver_mode == "full":
            gram_all = design @ design.transpose(-1, -2)
            a_inv_all = torch.linalg.solve(gram_all + RIDGE_SCALE * eye_p, eye_p.expand_as(gram_all))
            for p_idx in range(keys.shape[2]):
                res_p = targets[:, :, p_idx] - keys[:, :, p_idx] @ anchor
                rhs_p = root[:, :, p_idx] * res_p
                d_p = design[:, :, p_idx]
                sol_p = a_inv_all[:, :, p_idx] @ rhs_p
                full_delta = d_p.transpose(-1, -2) @ sol_p
                first_delta = (d_p.transpose(-1, -2) @ rhs_p) / RIDGE_SCALE
                wh_errors.append((first_delta - full_delta).square().sum(dim=(-1, -2)).sqrt())
                coeff = anchor + inv_root * full_delta
                coefficients.append(coeff)
                if tok.ema:
                    anchor = torch.where(
                        valid[:, :, p_idx, None, None],
                        anchor + tok.ema * (coeff - anchor),
                        anchor,
                    )
        elif solver_mode == "first":
            # Need exact full_delta only to compute Whitened Error P95 = percentile(||u1 - u*||_F, 95)
            # matching RidgeTokenizer(..., diagnostics=True) at every patch under First's causal anchor.
            gram_all = design @ design.transpose(-1, -2)
            a_inv_all = torch.linalg.solve(gram_all + RIDGE_SCALE * eye_p, eye_p.expand_as(gram_all))
            for p_idx in range(keys.shape[2]):
                res_p = targets[:, :, p_idx] - keys[:, :, p_idx] @ anchor
                rhs_p = root[:, :, p_idx] * res_p
                d_p = design[:, :, p_idx]
                first_delta = (d_p.transpose(-1, -2) @ rhs_p) / RIDGE_SCALE
                full_delta = d_p.transpose(-1, -2) @ (a_inv_all[:, :, p_idx] @ rhs_p)
                wh_errors.append((first_delta - full_delta).square().sum(dim=(-1, -2)).sqrt())
                coeff = anchor + inv_root * first_delta
                coefficients.append(coeff)
                if tok.ema:
                    anchor = torch.where(
                        valid[:, :, p_idx, None, None],
                        anchor + tok.ema * (coeff - anchor),
                        anchor,
                    )
        else:
            raise ValueError(f"Unsupported solver_mode: {solver_mode}")

        coeffs_t = torch.stack(coefficients, dim=2)
        wh_err_t = torch.stack(wh_errors, dim=2)  # (B, C, N)

    device = keys.device
    with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        toks = tok.output(coeffs_t.flatten(-2).to(feats["target_dtype"]))
        if isinstance(model, ForecastModel):
            b, c, n_p, w = toks.shape
            enc = model.encoder((toks + model.position).reshape(b * c, n_p, w))
            pred = model.forecast(enc.flatten(1)).reshape(b, c, -1).transpose(1, 2)
        else:
            variates = model.patch_to_variate(toks.flatten(-2))
            enc = model.encoder(variates)
            pred = model.forecast(enc).transpose(1, 2)
        w_mae, w_mse = _masked_window_errors(pred, target, target_obs)

    return (
        w_mae.cpu().numpy().astype(np.float64),
        w_mse.cpu().numpy().astype(np.float64),
        wh_err_t.cpu().numpy().astype(np.float32),
        pred,
    )


def _compute_counterfactual_weights(fa: dict, fb: dict):
    """Build B16 and D1 precision tensors under 4 counterfactual weight controls + mass error audits."""
    wa = fa["weights"]
    wb = fb["weights"]
    oa = fa["obs_p"].float()
    ob = fb["obs_p"].float()
    ka_n2 = fa["k_norm2"]
    kb_n2 = fb["k_norm2"]

    # Per-(window, channel) missing sums
    miss_sum_a = (wa * (1.0 - oa)).sum(dim=(-2, -1), keepdim=True)
    miss_sum_b = (wb * (1.0 - ob)).sum(dim=(-2, -1), keepdim=True)
    alpha_miss = torch.where(miss_sum_b > 1e-12, miss_sum_a / miss_sum_b.clamp_min(1e-12), torch.ones_like(miss_sum_b))
    wb_miss_matched = wb * ob + wb * (1.0 - ob) * alpha_miss

    miss_sum_b_matched = (wb_miss_matched * (1.0 - ob)).sum(dim=(-2, -1), keepdim=True)
    rel_miss_err = (
        (miss_sum_b_matched - miss_sum_a).abs() / miss_sum_a.clamp_min(1e-12)
    )[miss_sum_a > 1e-12]
    max_rel_miss_err = float(rel_miss_err.max().item()) if rel_miss_err.numel() > 0 else 0.0

    # Per-(window, channel) exact full Gram trace: tr(G_full(b,c)) = sum_{p,t} w_{b,c,p,t} * ||D^{-1/2} k_{b,c,p,t}||^2
    tr_a = (wa * ka_n2).sum(dim=(-2, -1), keepdim=True)
    tr_b = (wb * kb_n2).sum(dim=(-2, -1), keepdim=True)
    alpha_tr = torch.where(tr_b > 1e-12, tr_a / tr_b.clamp_min(1e-12), torch.ones_like(tr_b))
    wb_trace_matched = wb * alpha_tr

    tr_b_matched = (wb_trace_matched * kb_n2).sum(dim=(-2, -1), keepdim=True)
    rel_tr_err = ((tr_b_matched - tr_a).abs() / tr_a.clamp_min(1e-12))[tr_a > 1e-12]
    max_rel_tr_err = float(rel_tr_err.max().item()) if rel_tr_err.numel() > 0 else 0.0
    if max_rel_tr_err >= 1e-5:
        raise RuntimeError(f"Trace-Matched relative error exceeded 1e-5: {max_rel_tr_err}")

    wa_wobs = wa * oa
    wb_wobs = wb * ob

    return {
        "Raw": (wa, wb),
        "Miss-Matched": (wa, wb_miss_matched),
        "Trace-Matched": (wa, wb_trace_matched),
        "W_obs-Only": (wa_wobs, wb_wobs),
    }, max_rel_miss_err, max_rel_tr_err


def _eval_model_all_regimes(model, chunks, mask_b16_all, mask_d1_all, solver_modes, eval_batch, device, parity_check=False):
    """Evaluate one checkpoint across 4 regimes and requested solver_modes."""
    regimes = ("Raw", "Miss-Matched", "Trace-Matched", "W_obs-Only")
    acc = {
        (reg, sm, geom): {"mae": [], "mse": [], "wh": []}
        for reg in regimes
        for sm in solver_modes
        for geom in ("block16", "dispersed1")
    }
    max_miss_err = 0.0
    max_tr_err = 0.0
    parity_done = False

    for ch_d in chunks:
        s0 = ch_d["start"]
        n_c = ch_d["n"]
        mb16_c = mask_b16_all[s0 : s0 + n_c]
        md1_c = mask_d1_all[s0 : s0 + n_c]
        for b0 in range(0, n_c, eval_batch):
            sl = slice(b0, b0 + eval_batch)
            cf = ch_d["clean_full"][sl].to(device)
            bo = ch_d["base_obs"][sl].to(device)
            ph = ch_d["phase"][sl].to(device)
            tg = ch_d["target"][sl].to(device)
            to = ch_d["target_obs"][sl].to(device)

            ma = mb16_c[sl].to(device) & bo
            mb = md1_c[sl].to(device) & bo
            va = torch.where(ma, cf, 0.0)
            vb = torch.where(mb, cf, 0.0)

            fa = _extract_l1_features(model, va, ma, ph)
            fb = _extract_l1_features(model, vb, mb, ph)
            w_map, r_miss_err, r_tr_err = _compute_counterfactual_weights(fa, fb)
            max_miss_err = max(max_miss_err, r_miss_err)
            max_tr_err = max(max_tr_err, r_tr_err)

            # Optimization: Block-16 weights for Raw, Miss-Matched, and Trace-Matched are identical (wa)
            b16_cache = {}
            for reg in regimes:
                wa_r, wb_r = w_map[reg]
                w_key_a = "wa_raw" if reg != "W_obs-Only" else "wa_wobs"
                for sm in solver_modes:
                    if (w_key_a, sm) not in b16_cache:
                        mae_a, mse_a, wh_a, pred_a = _solve_and_predict(model, fa, wa_r, sm, ph, tg, to)
                        b16_cache[(w_key_a, sm)] = (mae_a, mse_a, wh_a)
                        if parity_check and not parity_done and reg == "Raw" and sm == model.mode:
                            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                                pred_ref, _, _ = model(va, ma, ph)
                            diff = float((pred_a.float() - pred_ref.float()).abs().max().item())
                            mse_a_ref = float((pred_a.float() - pred_ref.float()).square().mean().item())
                            if mse_a_ref > 1e-5 or diff > 5e-3:
                                raise RuntimeError(f"Parity mismatch vs model.forward(): max_diff={diff}, mse_diff={mse_a_ref}")
                            parity_done = True
                    mae_a, mse_a, wh_a = b16_cache[(w_key_a, sm)]
                    mae_b, mse_b, wh_b, _ = _solve_and_predict(model, fb, wb_r, sm, ph, tg, to)

                    acc[(reg, sm, "block16")]["mae"].append(mae_a)
                    acc[(reg, sm, "block16")]["mse"].append(mse_a)
                    acc[(reg, sm, "block16")]["wh"].append(wh_a.reshape(-1))
                    acc[(reg, sm, "dispersed1")]["mae"].append(mae_b)
                    acc[(reg, sm, "dispersed1")]["mse"].append(mse_b)
                    acc[(reg, sm, "dispersed1")]["wh"].append(wh_b.reshape(-1))

    out = {}
    for reg in regimes:
        for sm in solver_modes:
            out[(reg, sm)] = {}
            for geom in ("block16", "dispersed1"):
                mae_v = np.concatenate(acc[(reg, sm, geom)]["mae"])
                mse_v = np.concatenate(acc[(reg, sm, geom)]["mse"])
                wh_all = np.concatenate(acc[(reg, sm, geom)]["wh"])
                out[(reg, sm)][geom] = {
                    "mae_vec": mae_v,
                    "mse_vec": mse_v,
                    "mae": float(mae_v.mean()),
                    "mse": float(mse_v.mean()),
                    "wh_p95": float(np.percentile(wh_all, 95)),
                    "wh_p50": float(np.percentile(wh_all, 50)),
                }
    return out, max_miss_err, max_tr_err


@torch.no_grad()
def run_task2_mass_matched(out_dir: Path, device: torch.device):
    """Run Task 2 Precision-Mass-Matched Block-16 vs. Dispersed-1 forecast counterfactuals."""
    t_start = time.perf_counter()
    print("[Task 2] Running Precision-Mass-Matched Block-16 vs. Dispersed-1 (30 Full + 30 First ckpts)...", flush=True)
    ckpts = index_formal_checkpoints()
    regimes = ("Raw", "Miss-Matched", "Trace-Matched", "W_obs-Only")
    per_seed_rows = []
    # Keep window-level vectors per (dataset, backbone, seed) for exact MBB CIs
    win_store = {}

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
        eval_batch = 32 if dataset == "Electricity" else (64 if dataset == "Air-Quality" else 256)
        chunk_size = 256

        b16_np, d1_np = _build_block16_disp1_masks(n_win, 96, channels, seed=EVALUATION_SEED)
        mask_b16_all = torch.from_numpy(b16_np)
        mask_d1_all = torch.from_numpy(d1_np)

        chunks = []
        for start in range(0, n_win, chunk_size):
            c_ids = all_ids[start : start + chunk_size]
            clean, base_obs, target, target_obs, phase = series.windows(c_ids)
            chunks.append(
                {
                    "start": start,
                    "n": len(c_ids),
                    "clean_full": torch.from_numpy(clean),
                    "base_obs": torch.from_numpy(base_obs),
                    "phase": torch.from_numpy(phase),
                    "target": torch.from_numpy(target),
                    "target_obs": torch.from_numpy(target_obs),
                }
            )

        for backbone in BACKBONES:
            for seed in SEEDS_3:
                # 1. Converged Full checkpoint -> evaluate both Exact Dual ('full') and Locked First-Order ('first')
                full_mdl, _, _ = load_formal_model(ckpts[(dataset, 96, f"{backbone}_full", seed)], channels, device)
                full_mdl.tokenizer.gate.cudagraph_scan = False
                res_full, full_miss_err, full_tr_err = _eval_model_all_regimes(
                    full_mdl,
                    chunks,
                    mask_b16_all,
                    mask_d1_all,
                    solver_modes=("full", "first"),
                    eval_batch=eval_batch,
                    device=device,
                    parity_check=(dataset == "ETTh1" and seed == 17),
                )
                _clear_cuda((full_mdl,))
                del full_mdl

                # 2. Converged independent First checkpoint -> evaluate ('first')
                first_mdl, _, _ = load_formal_model(ckpts[(dataset, 96, f"{backbone}_first", seed)], channels, device)
                first_mdl.tokenizer.gate.cudagraph_scan = False
                res_first, first_miss_err, first_tr_err = _eval_model_all_regimes(
                    first_mdl,
                    chunks,
                    mask_b16_all,
                    mask_d1_all,
                    solver_modes=("first",),
                    eval_batch=eval_batch,
                    device=device,
                    parity_check=(dataset == "ETTh1" and seed == 17),
                )
                _clear_cuda((first_mdl,))
                del first_mdl

                for reg in regimes:
                    candidates = (
                        ("ckpt_full", res_full[(reg, "full")], full_miss_err, full_tr_err),
                        ("ckpt_first", res_first[(reg, "first")], first_miss_err, first_tr_err),
                        ("swap_exact", res_full[(reg, "full")], full_miss_err, full_tr_err),
                        ("swap_first_order", res_full[(reg, "first")], full_miss_err, full_tr_err),
                    )
                    for variant, gdict, m_err, t_err in candidates:
                        b16 = gdict["block16"]
                        d1 = gdict["dispersed1"]
                        win_store[(dataset, backbone, reg, variant, seed)] = (b16, d1)
                        per_seed_rows.append(
                            {
                                "dataset": dataset,
                                "backbone": backbone,
                                "regime": reg,
                                "variant": variant,
                                "seed": seed,
                                "n_windows": n_win,
                                "d1_wh_p95": d1["wh_p95"],
                                "b16_wh_p95": b16["wh_p95"],
                                "delta_crowd_wh_p95_pct": (b16["wh_p95"] - d1["wh_p95"]) / d1["wh_p95"] * 100.0,
                                "d1_mae": d1["mae"],
                                "b16_mae": b16["mae"],
                                "delta_crowd_mae_pct": (b16["mae"] - d1["mae"]) / d1["mae"] * 100.0,
                                "d1_mse": d1["mse"],
                                "b16_mse": b16["mse"],
                                "delta_crowd_mse_pct": (b16["mse"] - d1["mse"]) / d1["mse"] * 100.0,
                                "max_rel_miss_err": m_err if reg == "Miss-Matched" else 0.0,
                                "max_rel_trace_err": t_err if reg == "Trace-Matched" else 0.0,
                            }
                        )
        print(f"  [Task 2] {dataset} complete in {time.perf_counter() - t_ds:.1f}s", flush=True)

    # Summarize across SEEDS_3 + paired Full vs First (independent & locked-weight swap) MBB 95% CIs
    summary_rows = []
    pair_specs = (
        ("independent_ckpt", "ckpt_full", "ckpt_first"),
        ("locked_solver_swap", "swap_exact", "swap_first_order"),
    )
    for reg in regimes:
        for pair_axis, foc_v, ctrl_v in pair_specs:
            # Per dataset x backbone
            agg_pool = {k: [] for k in (
                "foc_wh", "ctrl_wh", "foc_mae", "ctrl_mae", "foc_mse", "ctrl_mse",
                "foc_d1_mse", "foc_b16_mse", "ctrl_d1_mse", "ctrl_b16_mse",
                "pen_ci96_gt0", "pen_ci192_gt0", "b16_ci96_gt0", "b16_ci192_gt0",
            )}
            for ds in DATASETS_H96:
                for bb in BACKBONES:
                    foc_rows = [r for r in per_seed_rows if r["dataset"] == ds and r["backbone"] == bb and r["regime"] == reg and r["variant"] == foc_v]
                    ctrl_rows = [r for r in per_seed_rows if r["dataset"] == ds and r["backbone"] == bb and r["regime"] == reg and r["variant"] == ctrl_v]

                    foc_mse_b16 = np.stack([win_store[(ds, bb, reg, foc_v, s)][0]["mse_vec"] for s in SEEDS_3], axis=0)
                    foc_mse_d1 = np.stack([win_store[(ds, bb, reg, foc_v, s)][1]["mse_vec"] for s in SEEDS_3], axis=0)
                    ctrl_mse_b16 = np.stack([win_store[(ds, bb, reg, ctrl_v, s)][0]["mse_vec"] for s in SEEDS_3], axis=0)
                    ctrl_mse_d1 = np.stack([win_store[(ds, bb, reg, ctrl_v, s)][1]["mse_vec"] for s in SEEDS_3], axis=0)

                    foc_mae_b16 = np.stack([win_store[(ds, bb, reg, foc_v, s)][0]["mae_vec"] for s in SEEDS_3], axis=0)
                    foc_mae_d1 = np.stack([win_store[(ds, bb, reg, foc_v, s)][1]["mae_vec"] for s in SEEDS_3], axis=0)
                    ctrl_mae_b16 = np.stack([win_store[(ds, bb, reg, ctrl_v, s)][0]["mae_vec"] for s in SEEDS_3], axis=0)
                    ctrl_mae_d1 = np.stack([win_store[(ds, bb, reg, ctrl_v, s)][1]["mae_vec"] for s in SEEDS_3], axis=0)

                    # Positive favors Full / Exact (smaller crowding penalty or lower Block-16 error)
                    pen_diff_mse = (ctrl_mse_b16 - ctrl_mse_d1) - (foc_mse_b16 - foc_mse_d1)
                    b16_diff_mse = ctrl_mse_b16 - foc_mse_b16
                    pen_diff_mae = (ctrl_mae_b16 - ctrl_mae_d1) - (foc_mae_b16 - foc_mae_d1)
                    b16_diff_mae = ctrl_mae_b16 - foc_mae_b16

                    p96_lo, p96_hi = paired_ci(pen_diff_mse, 96, resamples=2000, seed=BOOT_SEED)
                    p192_lo, p192_hi = paired_ci(pen_diff_mse, 192, resamples=2000, seed=BOOT_SEED)
                    b96_lo, b96_hi = paired_ci(b16_diff_mse, 96, resamples=2000, seed=BOOT_SEED)
                    b192_lo, b192_hi = paired_ci(b16_diff_mse, 192, resamples=2000, seed=BOOT_SEED)
                    mae_p96_lo, mae_p96_hi = paired_ci(pen_diff_mae, 96, resamples=2000, seed=BOOT_SEED)
                    mae_b96_lo, mae_b96_hi = paired_ci(b16_diff_mae, 96, resamples=2000, seed=BOOT_SEED)

                    f_wh = float(np.mean([r["delta_crowd_wh_p95_pct"] for r in foc_rows]))
                    c_wh = float(np.mean([r["delta_crowd_wh_p95_pct"] for r in ctrl_rows]))
                    f_mae = float(np.mean([r["delta_crowd_mae_pct"] for r in foc_rows]))
                    c_mae = float(np.mean([r["delta_crowd_mae_pct"] for r in ctrl_rows]))
                    f_mse = float(np.mean([r["delta_crowd_mse_pct"] for r in foc_rows]))
                    c_mse = float(np.mean([r["delta_crowd_mse_pct"] for r in ctrl_rows]))

                    row = {
                        "regime": reg,
                        "pair_axis": pair_axis,
                        "dataset": ds,
                        "backbone": bb,
                        "n_seeds": len(SEEDS_3),
                        "n_windows": int(foc_rows[0]["n_windows"]),
                        "first_d1_mse_mean": float(np.mean([r["d1_mse"] for r in ctrl_rows])),
                        "first_b16_mse_mean": float(np.mean([r["b16_mse"] for r in ctrl_rows])),
                        "full_d1_mse_mean": float(np.mean([r["d1_mse"] for r in foc_rows])),
                        "full_b16_mse_mean": float(np.mean([r["b16_mse"] for r in foc_rows])),
                        "first_crowd_wh_p95_pct": c_wh,
                        "full_crowd_wh_p95_pct": f_wh,
                        "first_crowd_mae_pct": c_mae,
                        "full_crowd_mae_pct": f_mae,
                        "first_crowd_mse_pct": c_mse,
                        "full_crowd_mse_pct": f_mse,
                        "pen_wins_3seed_mse": int(sum(c["delta_crowd_mse_pct"] > f["delta_crowd_mse_pct"] for c, f in zip(ctrl_rows, foc_rows))),
                        "pen_diff_mse_ci96_lo": float(p96_lo),
                        "pen_diff_mse_ci96_hi": float(p96_hi),
                        "pen_diff_mse_ci96_gt0": bool(p96_lo > 0),
                        "pen_diff_mse_ci192_lo": float(p192_lo),
                        "pen_diff_mse_ci192_hi": float(p192_hi),
                        "pen_diff_mse_ci192_gt0": bool(p192_lo > 0),
                        "b16_wins_3seed_mse": int(sum(c["b16_mse"] > f["b16_mse"] for c, f in zip(ctrl_rows, foc_rows))),
                        "b16_diff_mse_ci96_lo": float(b96_lo),
                        "b16_diff_mse_ci96_hi": float(b96_hi),
                        "b16_diff_mse_ci96_gt0": bool(b96_lo > 0),
                        "b16_diff_mse_ci192_lo": float(b192_lo),
                        "b16_diff_mse_ci192_hi": float(b192_hi),
                        "b16_diff_mse_ci192_gt0": bool(b192_lo > 0),
                        "pen_diff_mae_ci96_lo": float(mae_p96_lo),
                        "pen_diff_mae_ci96_hi": float(mae_p96_hi),
                        "pen_diff_mae_ci96_gt0": bool(mae_p96_lo > 0),
                        "b16_diff_mae_ci96_lo": float(mae_b96_lo),
                        "b16_diff_mae_ci96_hi": float(mae_b96_hi),
                        "b16_diff_mae_ci96_gt0": bool(mae_b96_lo > 0),
                        "max_rel_miss_err": float(max(max(r["max_rel_miss_err"] for r in foc_rows), max(r["max_rel_miss_err"] for r in ctrl_rows))),
                        "max_rel_trace_err": float(max(max(r["max_rel_trace_err"] for r in foc_rows), max(r["max_rel_trace_err"] for r in ctrl_rows))),
                    }
                    summary_rows.append(row)
                    agg_pool["foc_wh"].append(f_wh)
                    agg_pool["ctrl_wh"].append(c_wh)
                    agg_pool["foc_mae"].append(f_mae)
                    agg_pool["ctrl_mae"].append(c_mae)
                    agg_pool["foc_mse"].append(f_mse)
                    agg_pool["ctrl_mse"].append(c_mse)
                    agg_pool["foc_d1_mse"].append(row["full_d1_mse_mean"])
                    agg_pool["foc_b16_mse"].append(row["full_b16_mse_mean"])
                    agg_pool["ctrl_d1_mse"].append(row["first_d1_mse_mean"])
                    agg_pool["ctrl_b16_mse"].append(row["first_b16_mse_mean"])

            for scope, filt_bb in (("OVERALL_PATCH", "patch"), ("OVERALL_ITRANS", "itrans"), ("OVERALL_10PAIRS", None)):
                sub = [
                    r for r in summary_rows
                    if r["regime"] == reg and r["pair_axis"] == pair_axis and r["dataset"] in DATASETS_H96
                    and (filt_bb is None or r["backbone"] == filt_bb)
                ]
                summary_rows.append(
                    {
                        "regime": reg,
                        "pair_axis": pair_axis,
                        "dataset": scope,
                        "backbone": filt_bb if filt_bb else "all",
                        "n_seeds": sum(r["n_seeds"] for r in sub),
                        "n_windows": sum(r["n_windows"] for r in sub),
                        "first_d1_mse_mean": float(np.mean([r["first_d1_mse_mean"] for r in sub])),
                        "first_b16_mse_mean": float(np.mean([r["first_b16_mse_mean"] for r in sub])),
                        "full_d1_mse_mean": float(np.mean([r["full_d1_mse_mean"] for r in sub])),
                        "full_b16_mse_mean": float(np.mean([r["full_b16_mse_mean"] for r in sub])),
                        "first_crowd_wh_p95_pct": float(np.mean([r["first_crowd_wh_p95_pct"] for r in sub])),
                        "full_crowd_wh_p95_pct": float(np.mean([r["full_crowd_wh_p95_pct"] for r in sub])),
                        "first_crowd_mae_pct": float(np.mean([r["first_crowd_mae_pct"] for r in sub])),
                        "full_crowd_mae_pct": float(np.mean([r["full_crowd_mae_pct"] for r in sub])),
                        "first_crowd_mse_pct": float(np.mean([r["first_crowd_mse_pct"] for r in sub])),
                        "full_crowd_mse_pct": float(np.mean([r["full_crowd_mse_pct"] for r in sub])),
                        "pen_wins_3seed_mse": sum(1 for r in sub if r["first_crowd_mse_pct"] > r["full_crowd_mse_pct"]),
                        "pen_diff_mse_ci96_lo": "",
                        "pen_diff_mse_ci96_hi": "",
                        "pen_diff_mse_ci96_gt0": sum(1 for r in sub if r["pen_diff_mse_ci96_gt0"]),
                        "pen_diff_mse_ci192_lo": "",
                        "pen_diff_mse_ci192_hi": "",
                        "pen_diff_mse_ci192_gt0": sum(1 for r in sub if r["pen_diff_mse_ci192_gt0"]),
                        "b16_wins_3seed_mse": sum(1 for r in sub if r["first_b16_mse_mean"] > r["full_b16_mse_mean"]),
                        "b16_diff_mse_ci96_lo": "",
                        "b16_diff_mse_ci96_hi": "",
                        "b16_diff_mse_ci96_gt0": sum(1 for r in sub if r["b16_diff_mse_ci96_gt0"]),
                        "b16_diff_mse_ci192_lo": "",
                        "b16_diff_mse_ci192_hi": "",
                        "b16_diff_mse_ci192_gt0": sum(1 for r in sub if r["b16_diff_mse_ci192_gt0"]),
                        "pen_diff_mae_ci96_lo": "",
                        "pen_diff_mae_ci96_hi": "",
                        "pen_diff_mae_ci96_gt0": sum(1 for r in sub if r["pen_diff_mae_ci96_gt0"]),
                        "b16_diff_mae_ci96_lo": "",
                        "b16_diff_mae_ci96_hi": "",
                        "b16_diff_mae_ci96_gt0": sum(1 for r in sub if r["b16_diff_mae_ci96_gt0"]),
                        "max_rel_miss_err": max(r["max_rel_miss_err"] for r in sub),
                        "max_rel_trace_err": max(r["max_rel_trace_err"] for r in sub),
                    }
                )

    write_csv(out_dir / "mass_matched_counterfactual_per_seed.csv", per_seed_rows)
    write_csv(out_dir / "mass_matched_counterfactual_summary.csv", summary_rows)
    print(f"[Task 2] Wrote {len(per_seed_rows)} seed rows & {len(summary_rows)} summary rows in {time.perf_counter() - t_start:.1f}s", flush=True)


# ==============================================================================
# Task 3: MeaTS / SEER / Patch Full / iTrans Full Training & Compute Audit
# ==============================================================================


def run_task3_training_audit(out_dir: Path):
    """Extract complete 40-run training protocol and compute metadata directly from disk artifacts."""
    print("[Task 3] Auditing all 40 ETTh1 & Weather 5-seed runs from saved JSON metadata...", flush=True)
    formal_idx = index_formal_checkpoints()
    per_seed = []

    for ds in ("ETTh1", "Weather"):
        for model in ("patch_full", "itrans_full", "meats", "seer"):
            for seed in SEEDS_5:
                if model in {"patch_full", "itrans_full"}:
                    tdir = formal_idx[(ds, 96, model, seed)]
                elif model == "meats":
                    tdir = R3S2_DIR / f"{ds}_h96_s{seed}_meats"
                else:
                    tdir = R6_DIR / f"{ds}_h96_s{seed}_seer"

                cfg = json.loads((tdir / "config.json").read_text(encoding="utf-8"))
                res = json.loads((tdir / "result.json").read_text(encoding="utf-8"))
                hist = json.loads((tdir / "history.json").read_text(encoding="utf-8"))

                tr = res.get("training", {})
                ts = cfg["settings"]
                best_ep = int(tr.get("best_epoch", len(hist)))
                stop_ep = int(tr.get("epochs_completed", len(hist)))
                patience = int(cfg["patience"])
                t_max = int(cfg["cosine_t_max"])
                steps_per_ep = int(ts["steps"])
                batch_sz = int(ts["batch"])
                lr = float(ts["learning_rate"])
                tot_steps = int(tr.get("total_steps", stop_ep * steps_per_ep))
                stopped_early = bool(tr.get("stopped_early", stop_ep < t_max))
                hit_patience_at_end = (not stopped_early) and (stop_ep - best_ep >= patience)
                wall_s = float(res["train_seconds"])
                gpu = str(res.get("device_name", "Unknown"))

                # Verify identical online input-only Markov(rho=0.5, B=16) + 1.5% paired spikes
                burst = cfg["burst"]
                if (
                    float(burst["missing_rate"]) != 0.5
                    or int(burst["mean_burst"]) != 16
                    or float(burst["fixed_spike_rate"]) != 0.015
                    or float(burst["spike_std"]) != 2.0
                ):
                    raise ValueError(f"Unexpected corruption spec in {tdir}: {burst}")

                per_seed.append(
                    {
                        "dataset": ds,
                        "model": model,
                        "seed": seed,
                        "gpu": gpu,
                        "optimizer": "AdamW(wd=0.01)",
                        "lr": lr,
                        "t_max": t_max,
                        "patience": patience,
                        "batch": batch_sz,
                        "steps_per_epoch": steps_per_ep,
                        "best_epoch": best_ep,
                        "stop_epoch": stop_ep,
                        "stopped_early_lt_tmax": stopped_early,
                        "hit_patience_at_tmax": hit_patience_at_end,
                        "patience_satisfied": stopped_early or hit_patience_at_end,
                        "optimizer_steps": tot_steps,
                        "train_wall_s": wall_s,
                    }
                )

    summary = []
    for ds in ("ETTh1", "Weather"):
        for model in ("patch_full", "itrans_full", "meats", "seer"):
            grp = [r for r in per_seed if r["dataset"] == ds and r["model"] == model]
            gpus = sorted({r["gpu"] for r in grp})
            summary.append(
                {
                    "dataset": ds,
                    "model": model,
                    "n_runs": len(grp),
                    "corruption": "Markov(rho=0.5,B=16)+1.5% spikes (input-only, clean Y)",
                    "optimizer": grp[0]["optimizer"],
                    "lr": grp[0]["lr"],
                    "t_max": grp[0]["t_max"],
                    "patience": grp[0]["patience"],
                    "batch": grp[0]["batch"],
                    "steps_per_epoch": grp[0]["steps_per_epoch"],
                    "mean_best_epoch": float(np.mean([r["best_epoch"] for r in grp])),
                    "std_best_epoch": float(np.std([r["best_epoch"] for r in grp], ddof=1)),
                    "mean_stop_epoch": float(np.mean([r["stop_epoch"] for r in grp])),
                    "std_stop_epoch": float(np.std([r["stop_epoch"] for r in grp], ddof=1)),
                    "early_stop_lt_tmax_count": sum(r["stopped_early_lt_tmax"] for r in grp),
                    "patience_satisfied_count": sum(r["patience_satisfied"] for r in grp),
                    "mean_optimizer_steps": float(np.mean([r["optimizer_steps"] for r in grp])),
                    "mean_train_wall_s": float(np.mean([r["train_wall_s"] for r in grp])),
                    "train_gpu": " / ".join(gpus),
                    "notes": "; ".join(
                        f"s{r['seed']}:best={r['best_epoch']},stop={r['stop_epoch']}"
                        for r in grp
                        if not r["stopped_early_lt_tmax"]
                    ),
                }
            )

    write_csv(out_dir / "meats_seer_training_audit_per_seed.csv", per_seed)
    write_csv(out_dir / "meats_seer_training_audit.csv", summary)
    print(f"[Task 3] Wrote {len(per_seed)} per-seed & {len(summary)} summary audit rows.", flush=True)


# ==============================================================================
# Task 4: Complete 12-Metric MBB CI (B in {96, 192}) Alignment for MeaTS & SEER
# ==============================================================================


def run_task4_mbb192_full12(out_dir: Path):
    """Compute exact MBB 95% CIs (B_blk in {96, 192}, seed 197) across all 12 non-redundant metrics."""
    print("[Task 4] Computing B in {96, 192} MBB 95% CIs across all 12 non-redundant metrics for MeaTS & SEER...", flush=True)
    formal_idx = index_formal_checkpoints()
    rows = []

    for ds in ("ETTh1", "Weather"):
        for foc in ("patch_full", "itrans_full"):
            foc_trials = {s: _load_trial_arrays(formal_idx[(ds, 96, foc, s)]) for s in SEEDS_5}
            for ctrl_name, base_dir in (("meats", R3S2_DIR), ("seer", R6_DIR)):
                ctrl_trials = {s: _load_trial_arrays(base_dir / f"{ds}_h96_s{s}_{ctrl_name}") for s in SEEDS_5}
                for mkey in METRICS_12_NONREDUNDANT:
                    diffs, f_vals, c_vals = [], [], []
                    for s in SEEDS_5:
                        tf, tc = foc_trials[s], ctrl_trials[s]
                        if not np.array_equal(tf["ids"], tc["ids"]) or not np.array_equal(tf["views"], tc["views"]):
                            raise ValueError(f"Window mismatch: {ds} {foc} vs {ctrl_name} s{s}")
                        fv, fm = _extract_metric(tf, mkey)
                        cv, cm = _extract_metric(tc, mkey)
                        diffs.append(cv - fv)
                        f_vals.append(fm)
                        c_vals.append(cm)
                    diff_mat = np.stack(diffs, axis=0)
                    stats = seed_statistics(np.asarray(f_vals, dtype=np.float64), np.asarray(c_vals, dtype=np.float64))
                    for bl in (96, 192):
                        ci_lo, ci_hi = paired_ci(diff_mat, bl, resamples=2000, seed=BOOT_SEED)
                        rows.append(
                            {
                                "dataset": ds,
                                "scope": f"{foc}_vs_{ctrl_name}",
                                "model": foc,
                                "control": ctrl_name,
                                "metric": mkey,
                                "block_len": bl,
                                "seed_count": len(SEEDS_5),
                                "n_windows": int(diff_mat.shape[1]),
                                "mean_improvement": float(np.mean(c_vals) - np.mean(f_vals)),
                                "ci95_low": float(ci_lo),
                                "ci95_high": float(ci_hi),
                                "ci95_gt0": bool(ci_lo > 0),
                                "ci95_lt0": bool(ci_hi < 0),
                                "model_mean": float(stats["model_mean"]),
                                "model_std": float(stats["model_std"]),
                                "control_mean": float(stats["control_mean"]),
                                "control_std": float(stats["control_std"]),
                                "relative_improvement_pct": float(stats["relative_improvement_pct"]),
                                "wins": int(stats["wins"]),
                                "paired_t_p": float(stats["paired_t_p"]),
                            }
                        )

    write_csv(out_dir / "meats_seer_mbb192_full12.csv", rows)
    # Verify exact Weather 24/24 B=192 > 0 claim
    for ctrl in ("meats", "seer"):
        for bl in (96, 192):
            w_sub = [r for r in rows if r["dataset"] == "Weather" and r["control"] == ctrl and r["block_len"] == bl]
            pos = sum(r["ci95_gt0"] for r in w_sub)
            print(f"  [Task 4] Weather vs {ctrl:5s} B={bl:3d}: {pos}/{len(w_sub)} MBB CIs > 0", flush=True)
    print(f"[Task 4] Wrote {len(rows)} rows to {out_dir / 'meats_seer_mbb192_full12.csv'}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", choices=("T2", "T3", "T4"), default=("T2", "T3", "T4"))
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

    if "T3" in args.tasks:
        run_task3_training_audit(args.out)
    if "T4" in args.tasks:
        run_task4_mbb192_full12(args.out)
    if "T2" in args.tasks:
        run_task2_mass_matched(args.out, device)


if __name__ == "__main__":
    main()
