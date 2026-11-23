"""Zero-training forward mechanistic diagnostics on converged formal RW-TTR checkpoints.

Implements three diagnostic suites using strictly saved checkpoints under
results/stage45-formal/:
  1. Proposition 1 reality bridge: empirical whitened key correlation decay
     kappa_hat(Delta) across lags 0..15, and spectral-concentration tertile
     bucketing bridging algebraic discrepancy to forecast MSE/MAE improvement.
  2. Fixed-weight in-place solver replacement: locks all learned weights of Full
     checkpoints and compares Exact Dual Solve against Unscaled First, Oracle
     Tuned Scalar (selected on split=1 validation MSE), Diag Dual, Diag Primal,
     and truncated Conjugate Gradient (k=1,2,3) overall and across tertiles.
  3. Multi-horizon residual 1D FFT band decomposition: exact Parseval decomposition
     of forecast residuals across Low, Mid, and High frequency bands for ETTh1
     and Weather at H in {96, 192, 336, 720}.
"""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = str(_Path(__file__).resolve().parents[1])
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)

import argparse
import csv
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.stats import spearmanr
import torch
from torch.nn import functional as F

from scripts.reporting import build_tables as b5
from rwttr.datasets import BurstConfig, Stage4Series, make_evaluation_stage4
from rwttr.ablations import _causal_scan_legacy
from rwttr.engine import EVALUATION_SEED, Settings
from rwttr.runner import _masked_window_errors, build_stage4_model
from rwttr.operators import RIDGE_SCALE, _causal_scan, ridge_update


ROOT = Path(__file__).resolve().parents[1]
FORMAL_DIR = ROOT / "results" / "stage45-formal"
DEFAULT_OUT = ROOT / "results" / "stage5-diagnostics"
DATASETS_H96 = ("ETTh1", "ETTm1", "Weather", "Air-Quality", "Electricity")
BACKBONES = ("patch", "itrans")
SEEDS_3 = (17, 43, 89)
SEEDS_5 = (17, 43, 89, 101, 137)
BURST = BurstConfig(0.5, 16)
SOLVER_ORDER = (
    "exact",
    "unscaled_first",
    "oracle_scalar",
    "diag_dual",
    "diag_primal",
    "cg_k1",
    "cg_k2",
    "cg_k3",
)


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def index_formal_checkpoints():
    """Map (dataset, horizon, model, seed) -> trial directory across verified roots."""
    ckpts = {}
    for root in b5.formal_forecast_roots(FORMAL_DIR):
        if not root.is_dir():
            continue
        for trial_dir in root.iterdir():
            if not trial_dir.is_dir():
                continue
            ckpt = trial_dir / "model.pt"
            cfg_path = trial_dir / "config.json"
            if ckpt.is_file() and cfg_path.is_file():
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                key = (cfg["dataset"], int(cfg["horizon"]), cfg["model"], int(cfg["seed"]))
                ckpts[key] = trial_dir
    return ckpts


def load_formal_model(trial_dir, channels, device):
    """Instantiate formal model architecture and load saved state_dict."""
    cfg = json.loads((trial_dir / "config.json").read_text(encoding="utf-8"))
    ts = cfg["settings"]
    settings = Settings(
        epochs=int(ts["epochs"]),
        steps=int(ts["steps"]),
        batch=int(ts["batch"]),
        val_windows=int(ts["val_windows"]),
        test_windows=int(ts["test_windows"]),
        lookback=int(ts["lookback"]),
        horizon=int(ts["horizon"]),
        patch=int(ts["patch"]),
        width=int(ts["width"]),
        target_heads=int(ts["target_heads"]),
        encoder_layers=int(ts["encoder_layers"]),
        learning_rate=float(ts["learning_rate"]),
        dropout=float(ts["dropout"]),
        weight_decay=float(ts["weight_decay"]),
        missing_floor=float(ts["missing_floor"]),
    )
    model = build_stage4_model(
        cfg["model"],
        channels,
        settings,
        fast_solve=False,
        cudagraph_scan=False,
        eta0=float(cfg["eta0"]),
    ).to(device)
    state = torch.load(trial_dir / "model.pt", map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model, cfg, settings


def build_test_chunks(series, chunk_size=256):
    """Precompute deterministic split=2 test chunks once per (dataset, horizon) on CPU."""
    ids = series.ids[2]
    chunks = []
    for start in range(0, len(ids), chunk_size):
        data = make_evaluation_stage4(
            series, BURST, 2, torch.device("cpu"),
            ids=ids[start : start + chunk_size], protocols=("fixed-rate",),
        )
        chunks.append({
            "ids": data["ids"],
            "pb_values": data["values"],
            "rec_values": data["views"]["fixed-rate"][0],
            "mask": data["mask"],
            "phase": data["phase"],
            "target": data["target"],
            "target_obs": data["target_obs"],
        })
    return chunks, ids


def _extract_tokenizer_inputs(model, values, observed, phase):
    """Run Layer 1 gate and Layer 2 linear maps once under production precision."""
    tok = model.tokenizer
    batch, length, channels = values.shape
    filled, weights, _, _ = tok.gate(values, observed)
    patches = filled.transpose(1, 2).reshape(batch, channels, -1, tok.patch)
    weights = weights.transpose(1, 2).reshape_as(patches)
    keys = tok.keys(patches[..., None])
    keys = F.normalize(keys.float() + tok.key_position.float(), dim=-1)
    targets = tok.targets(patches[..., None]) + tok.target_position
    diagonal = F.softplus(tok.raw_diagonal.float()) + 1e-3
    valid = observed.transpose(1, 2).reshape_as(patches).any(-1)
    anchor0 = tok.initial(phase).reshape(batch, 1, tok.width, tok.heads).float()
    return keys.float(), targets.float(), weights.float(), diagonal.float(), valid, anchor0, targets.dtype


def _decode_tokens(model, coefficients, target_dtype):
    """Run token output projection and downstream PatchTST / iTransformer head."""
    tok = model.tokenizer
    tokens = tok.output(coefficients.flatten(-2).to(target_dtype))
    if hasattr(model, "position"):
        batch, channels, count, width = tokens.shape
        encoded = model.encoder((tokens + model.position).reshape(batch * channels, count, width))
        return model.forecast(encoded.flatten(1)).reshape(batch, channels, -1).transpose(1, 2)
    variates = model.patch_to_variate(tokens.flatten(-2))
    encoded = model.encoder(variates)
    return model.forecast(encoded).transpose(1, 2)


def _cg_dual_solve(gram_dual, rhs, steps):
    """Run k steps of unpreconditioned CG on SPD A S = rhs along patch dim (-2)."""
    sol = torch.zeros_like(rhs)
    res = rhs.clone()
    p_dir = res.clone()
    eye_p = torch.eye(gram_dual.shape[-1], device=gram_dual.device, dtype=gram_dual.dtype)
    a_mat = gram_dual + RIDGE_SCALE * eye_p
    rs_old = res.square().sum(dim=-2, keepdim=True)
    for _ in range(steps):
        ap = a_mat @ p_dir
        denom = (p_dir * ap).sum(dim=-2, keepdim=True)
        active = (rs_old > 1e-20) & (denom > 1e-20)
        alpha = torch.where(active, rs_old / denom.clamp_min(1e-20), torch.zeros_like(rs_old))
        sol = sol + alpha * p_dir
        res = res - alpha * ap
        rs_new = res.square().sum(dim=-2, keepdim=True)
        beta = torch.where(active, rs_new / rs_old.clamp_min(1e-20), torch.zeros_like(rs_old))
        p_dir = res + beta * p_dir
        rs_old = rs_new
    return sol


def _solve_coefficients_from_inputs(tok, keys, targets, weights, diagonal, valid, anchor0, solver, alpha=None):
    """Execute the 6-patch causal anchor recurrence in FP32 with the specified solver."""
    with torch.autocast(keys.device.type, enabled=False):
        inv_root = diagonal.rsqrt()[:, None]
        positive = weights > 0
        root = torch.where(positive, torch.where(positive, weights, 1).sqrt(), 0)[..., None]
        design = root * keys * inv_root.transpose(-1, -2)
        n_patches = keys.shape[2]
        eye_p = torch.eye(keys.shape[-2], device=keys.device, dtype=keys.dtype)

        if solver == "exact":
            gram_dual = design @ design.transpose(-1, -2)
        elif solver == "diag_dual":
            diag_a = design.square().sum(dim=-1, keepdim=True) + RIDGE_SCALE
        elif solver == "diag_primal":
            diag_g = design.square().sum(dim=-2, keepdim=True).transpose(-1, -2) + RIDGE_SCALE
        elif solver.startswith("cg_k"):
            cg_steps = int(solver.replace("cg_k", ""))
            gram_dual = design @ design.transpose(-1, -2)
        elif solver in {"unscaled_first", "oracle_scalar"}:
            pass
        else:
            raise ValueError(f"Unknown solver: {solver}")

        anchor = anchor0
        coeffs = []
        for idx in range(n_patches):
            k_p = keys[:, :, idx]
            d_p = design[:, :, idx]
            r_tilde = root[:, :, idx] * (targets[:, :, idx] - k_p @ anchor)
            if solver == "exact":
                s_p = torch.linalg.solve(gram_dual[:, :, idx] + RIDGE_SCALE * eye_p, r_tilde)
                delta = d_p.transpose(-1, -2) @ s_p
            elif solver == "unscaled_first":
                delta = (d_p.transpose(-1, -2) @ r_tilde) / RIDGE_SCALE
            elif solver == "oracle_scalar":
                delta = float(alpha) * (d_p.transpose(-1, -2) @ r_tilde)
            elif solver == "diag_dual":
                s_p = r_tilde / diag_a[:, :, idx]
                delta = d_p.transpose(-1, -2) @ s_p
            elif solver == "diag_primal":
                delta = (d_p.transpose(-1, -2) @ r_tilde) / diag_g[:, :, idx]
            else:
                s_p = _cg_dual_solve(gram_dual[:, :, idx], r_tilde, cg_steps)
                delta = d_p.transpose(-1, -2) @ s_p
            coeff = anchor + inv_root * delta
            coeffs.append(coeff)
            anchor = torch.where(
                valid[:, :, idx, None, None],
                anchor + tok.ema * (coeff - anchor),
                anchor,
            )
        return torch.stack(coeffs, dim=2)


@torch.no_grad()
def tune_oracle_scalar(model, val_data, device, eval_batch):
    """Select optimal global scalar shrinkage alpha* on split=1 validation Pure-Blackout MSE."""
    val_vals = val_data["values"]
    val_mask = val_data["mask"]
    val_phase = val_data["phase"]
    val_target = val_data["target"]
    val_tobs = val_data["target_obs"]
    n_val = len(val_vals)

    cached_batches = []
    with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        for b0 in range(0, n_val, eval_batch):
            sl = slice(b0, b0 + eval_batch)
            inp = _extract_tokenizer_inputs(model, val_vals[sl], val_mask[sl], val_phase[sl])
            cached_batches.append((*inp, val_target[sl], val_tobs[sl]))

    def eval_alpha_grid(alphas):
        losses = np.zeros(len(alphas), dtype=np.float64)
        total_w = 0.0
        for keys, targets, weights, diagonal, valid, anchor0, t_dtype, tgt, tobs in cached_batches:
            b_n = len(tgt)
            total_w += b_n
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                for j, alpha in enumerate(alphas):
                    coeffs = _solve_coefficients_from_inputs(
                        model.tokenizer, keys, targets, weights, diagonal, valid, anchor0,
                        "oracle_scalar", alpha=float(alpha),
                    )
                    pred = _decode_tokens(model, coeffs, t_dtype)
                    _, w_mse = _masked_window_errors(pred, tgt, tobs)
                    if not torch.isfinite(w_mse).all():
                        losses[j] = np.nan
                    else:
                        losses[j] += float(w_mse.sum().item())
        return losses / max(total_w, 1.0)

    coarse_grid = np.geomspace(0.002, 1.5, 65)
    coarse_losses = eval_alpha_grid(coarse_grid)
    coarse_safe = np.where(np.isfinite(coarse_losses), coarse_losses, np.inf)
    best_idx = int(np.argmin(coarse_safe))
    if not np.isfinite(coarse_losses[best_idx]):
        raise RuntimeError("No finite alpha found in oracle_scalar grid.")
    lo = coarse_grid[max(0, best_idx - 2)]
    hi = coarse_grid[min(len(coarse_grid) - 1, best_idx + 2)]
    fine_grid = np.linspace(lo, hi, 15)
    fine_losses = eval_alpha_grid(fine_grid)
    fine_safe = np.where(np.isfinite(fine_losses), fine_losses, np.inf)
    best_fine = int(np.argmin(fine_safe))
    if fine_safe[best_fine] <= coarse_safe[best_idx]:
        return float(fine_grid[best_fine]), float(fine_losses[best_fine])
    return float(coarse_grid[best_idx]), float(coarse_losses[best_idx])


@torch.no_grad()
def run_diag1_and_diag2(ckpts, out_dir, device, run_d1=True, run_d2=True):
    """Execute Diagnostic 1 (key kernel + spectral tertile bridge) & Diagnostic 2 (solver swap)."""
    kernel_rows = []
    bucket_rows = []
    swap_trial_rows = []
    swap_bucket_rows = []
    window_spec_cache = {}

    for dataset in DATASETS_H96:
        t_ds = time.perf_counter()
        eval_batch = 32 if dataset == "Electricity" else 64
        ep = 80 if dataset == "Electricity" else 60
        st = 128 if dataset == "Electricity" else 96
        bs = 16 if dataset == "Electricity" else 32
        settings = Settings(ep, st, bs, 192, 0, horizon=96)
        series = Stage4Series(ROOT / "data", dataset, settings)
        chunks, all_ids = build_test_chunks(series, chunk_size=256)
        val_data = make_evaluation_stage4(series, BURST, 1, device, protocols=("fixed-rate",)) if run_d2 else None
        channels = series.values.shape[1]

        for backbone in BACKBONES:
            full_name = f"{backbone}_full"
            first_name = f"{backbone}_first"
            for seed in SEEDS_5:
                do_kernel = run_d1 and (seed in SEEDS_3)
                do_bucket = run_d1
                do_swap = run_d2 and (seed in SEEDS_3)
                if not (do_kernel or do_bucket or do_swap):
                    continue

                full_dir = ckpts[(dataset, 96, full_name, seed)]
                first_dir = ckpts[(dataset, 96, first_name, seed)]
                model, _, _ = load_formal_model(full_dir, channels, device)
                tok = model.tokenizer

                with np.load(full_dir / "windows.npz") as f_npz, np.load(first_dir / "windows.npz") as g_npz:
                    if not np.array_equal(f_npz["ids"], all_ids) or not np.array_equal(g_npz["ids"], all_ids):
                        raise ValueError(f"Window ID mismatch on {dataset} {backbone} s{seed}")
                    pb_idx_f = list(f_npz["views"]).index("fixed-rate/Pure-Blackout")
                    pb_idx_g = list(g_npz["views"]).index("fixed-rate/Pure-Blackout")
                    npz_mse_full = f_npz["mse"][pb_idx_f].astype(np.float64)
                    npz_mae_full = f_npz["mae"][pb_idx_f].astype(np.float64)
                    npz_mse_first = g_npz["mse"][pb_idx_g].astype(np.float64)
                    npz_mae_first = g_npz["mae"][pb_idx_g].astype(np.float64)

                alpha_star, val_mse_alpha = (None, None)
                if do_swap:
                    alpha_star, val_mse_alpha = tune_oracle_scalar(model, val_data, device, eval_batch)

                # Accumulators for Diagnostic 1A (kernel decay)
                lag_cos_sum = np.zeros(tok.patch, dtype=np.float64)
                lag_cos_sq = np.zeros(tok.patch, dtype=np.float64)
                lag_pos_cnt = np.zeros(tok.patch, dtype=np.float64)
                lag_pair_cnt = np.zeros(tok.patch, dtype=np.float64)
                lag_obs_sum = np.zeros(tok.patch, dtype=np.float64)
                lag_obs_cnt = np.zeros(tok.patch, dtype=np.float64)

                # Accumulators for Diagnostic 1B (per-window spectral concentration)
                win_spec_conc, win_spec_ratio, win_werr = [], [], []

                # Accumulators for Diagnostic 2 (per-window solver MSE/MAE)
                solver_mse = {s: [] for s in SOLVER_ORDER}
                solver_mae = {s: [] for s in SOLVER_ORDER}
                checked_exact_parity = False

                for chunk in chunks:
                    pb_vals = chunk["pb_values"].to(device)
                    mask = chunk["mask"].to(device)
                    phase = chunk["phase"].to(device)
                    target = chunk["target"].to(device)
                    target_obs = chunk["target_obs"].to(device)
                    n_c = len(pb_vals)

                    for b0 in range(0, n_c, eval_batch):
                        sl = slice(b0, b0 + eval_batch)
                        vb, mb, pb, tb, tob = pb_vals[sl], mask[sl], phase[sl], target[sl], target_obs[sl]
                        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                            keys, targets, weights, diagonal, valid, anchor0, t_dtype = _extract_tokenizer_inputs(
                                model, vb, mb, pb
                            )

                        # 1A: empirical whitened key cosine similarity across lags 0..15
                        if do_kernel:
                            with torch.no_grad():
                                inv_root = diagonal.rsqrt()
                                k_hat = keys * inv_root
                                k_unit = F.normalize(k_hat, dim=-1)
                                cos_mat = k_unit @ k_unit.transpose(-1, -2)  # (B, C, N, P, P)
                                obs_p = mb.transpose(1, 2).reshape(vb.shape[0], vb.shape[2], -1, tok.patch)
                                obs_pairs = obs_p[..., :, None] & obs_p[..., None, :]
                                for lag in range(tok.patch):
                                    diag_vals = torch.diagonal(cos_mat, offset=lag, dim1=-2, dim2=-1)
                                    lag_cos_sum[lag] += float(diag_vals.sum().item())
                                    lag_cos_sq[lag] += float(diag_vals.square().sum().item())
                                    lag_pos_cnt[lag] += float((diag_vals > 0).sum().item())
                                    lag_pair_cnt[lag] += float(diag_vals.numel())
                                    obs_diag = torch.diagonal(obs_pairs, offset=lag, dim1=-2, dim2=-1)
                                    lag_obs_sum[lag] += float(torch.where(obs_diag, diag_vals, 0.0).sum().item())
                                    lag_obs_cnt[lag] += float(obs_diag.sum().item())

                        # 1B: per-window spectral concentration lambda_max(G)/tr(G) & whitened error
                        if do_bucket:
                            pos = weights > 0
                            root = torch.where(pos, torch.where(pos, weights, 1).sqrt(), 0)[..., None]
                            design = root * keys * diagonal.rsqrt()[None, :]
                            gram_dual = design @ design.transpose(-1, -2)
                            eigs = torch.linalg.eigvalsh(gram_dual).clamp_min(0.0)
                            lam_max = eigs[..., -1]
                            tr_g = eigs.sum(dim=-1)
                            active_p = tr_g > 1e-8
                            conc = torch.where(active_p, lam_max / tr_g.clamp_min(1e-8), torch.zeros_like(tr_g))
                            denom_p = active_p.sum(dim=(1, 2)).clamp_min(1).float()
                            win_spec_conc.append((conc.sum(dim=(1, 2)) / denom_p).cpu().numpy())
                            win_spec_ratio.append((lam_max / RIDGE_SCALE).mean(dim=(1, 2)).cpu().numpy())

                            # Exact causal whitened error ||u1 - u*||_F using ridge_update per patch
                            anchor = anchor0
                            werr_patches = []
                            for p_idx in range(keys.shape[2]):
                                coeff_p, met_p = ridge_update(
                                    keys[:, :, p_idx], targets[:, :, p_idx], weights[:, :, p_idx],
                                    diagonal, anchor, "full", diagnostics=True,
                                )
                                werr_patches.append(met_p[..., 1])
                                anchor = torch.where(
                                    valid[:, :, p_idx, None, None],
                                    anchor + tok.ema * (coeff_p - anchor),
                                    anchor,
                                )
                            werr = torch.stack(werr_patches, dim=2).mean(dim=(1, 2))
                            win_werr.append(werr.cpu().numpy())

                        # 2: Fixed-weight in-place solver swap
                        if do_swap:
                            if not checked_exact_parity:
                                k32, t32, w32, d32, v32, a32, dt32 = _extract_tokenizer_inputs(model, vb, mb, pb)
                                c32 = _solve_coefficients_from_inputs(tok, k32, t32, w32, d32, v32, a32, "exact")
                                p32 = _decode_tokens(model, c32, dt32)
                                ref32, _, _ = model(vb, mb, pb)
                                max_diff = float((p32.float() - ref32.float()).abs().max().item())
                                if max_diff >= 1e-5:
                                    raise RuntimeError(
                                        f"FP32 exact solver parity failed on {dataset} {backbone} s{seed}: {max_diff}"
                                    )
                                checked_exact_parity = True
                            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                                for s_name in SOLVER_ORDER:
                                    coeffs = _solve_coefficients_from_inputs(
                                        tok, keys, targets, weights, diagonal, valid, anchor0,
                                        s_name, alpha=alpha_star,
                                    )
                                    pred = _decode_tokens(model, coeffs, t_dtype)
                                    w_mae, w_mse = _masked_window_errors(pred, tb, tob)
                                    solver_mae[s_name].append(w_mae.cpu().numpy())
                                    solver_mse[s_name].append(w_mse.cpu().numpy())

                if do_kernel:
                    means = lag_cos_sum / np.maximum(lag_pair_cnt, 1.0)
                    vars_ = np.maximum(lag_cos_sq / np.maximum(lag_pair_cnt, 1.0) - means ** 2, 0.0)
                    stds = np.sqrt(vars_)
                    pos_frac = lag_pos_cnt / np.maximum(lag_pair_cnt, 1.0)
                    obs_means = lag_obs_sum / np.maximum(lag_obs_cnt, 1.0)
                    mono_steps = int(np.sum(means[:-1] >= means[1:] - 1e-6))
                    sp_rho, sp_p = spearmanr(np.arange(tok.patch), means)
                    for lag in range(tok.patch):
                        kernel_rows.append({
                            "dataset": dataset,
                            "backbone": backbone,
                            "seed": seed,
                            "lag": lag,
                            "cos_mean": float(means[lag]),
                            "cos_std": float(stds[lag]),
                            "positive_frac": float(pos_frac[lag]),
                            "obs_cos_mean": float(obs_means[lag]),
                            "monotone_steps_0_14": mono_steps,
                            "lag_spearman_rho": float(sp_rho),
                            "lag_spearman_p": float(sp_p),
                        })

                if do_bucket:
                    spec_conc_arr = np.concatenate(win_spec_conc).astype(np.float64)
                    spec_ratio_arr = np.concatenate(win_spec_ratio).astype(np.float64)
                    werr_arr = np.concatenate(win_werr).astype(np.float64)
                    window_spec_cache[(dataset, backbone, seed)] = spec_conc_arr

                    mse_gain = npz_mse_first - npz_mse_full
                    mae_gain = npz_mae_first - npz_mae_full
                    rho_conc_mse, p_conc_mse = spearmanr(spec_conc_arr, mse_gain)
                    rho_conc_mae, p_conc_mae = spearmanr(spec_conc_arr, mae_gain)
                    rho_werr_mse, p_werr_mse = spearmanr(werr_arr, mse_gain)

                    q1, q2 = np.quantile(spec_conc_arr, [1.0 / 3.0, 2.0 / 3.0])
                    buckets = (
                        ("Low", spec_conc_arr <= q1),
                        ("Mid", (spec_conc_arr > q1) & (spec_conc_arr <= q2)),
                        ("High", spec_conc_arr > q2),
                    )
                    for b_name, b_mask in buckets:
                        m_first = float(npz_mse_first[b_mask].mean())
                        m_full = float(npz_mse_full[b_mask].mean())
                        a_first = float(npz_mae_first[b_mask].mean())
                        a_full = float(npz_mae_full[b_mask].mean())
                        bucket_rows.append({
                            "dataset": dataset,
                            "backbone": backbone,
                            "seed": seed,
                            "bucket": b_name,
                            "n_windows": int(b_mask.sum()),
                            "spec_conc_mean": float(spec_conc_arr[b_mask].mean()),
                            "spec_ratio_mean": float(spec_ratio_arr[b_mask].mean()),
                            "whitened_err_mean": float(werr_arr[b_mask].mean()),
                            "mse_first": m_first,
                            "mse_full": m_full,
                            "mse_gain": m_first - m_full,
                            "mse_rel_gain_pct": 100.0 * (m_first - m_full) / max(m_first, 1e-12),
                            "mae_first": a_first,
                            "mae_full": a_full,
                            "mae_gain": a_first - a_full,
                            "mae_rel_gain_pct": 100.0 * (a_first - a_full) / max(a_first, 1e-12),
                            "spearman_conc_mse_gain": float(rho_conc_mse),
                            "spearman_conc_mse_p": float(p_conc_mse),
                            "spearman_conc_mae_gain": float(rho_conc_mae),
                            "spearman_conc_mae_p": float(p_conc_mae),
                            "spearman_werr_mse_gain": float(rho_werr_mse),
                            "spearman_werr_mse_p": float(p_werr_mse),
                        })

                if do_swap:
                    spec_conc_arr = window_spec_cache.get((dataset, backbone, seed))
                    if spec_conc_arr is None:
                        # Compute spec_conc if --diag 2 was run alone without --diag 1
                        sc_list = []
                        for chunk in chunks:
                            pb_vals = chunk["pb_values"].to(device)
                            mask = chunk["mask"].to(device)
                            phase = chunk["phase"].to(device)
                            for b0 in range(0, len(pb_vals), eval_batch):
                                sl = slice(b0, b0 + eval_batch)
                                with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                                    keys, _, weights, diagonal, _, _, _ = _extract_tokenizer_inputs(
                                        model, pb_vals[sl], mask[sl], phase[sl]
                                    )
                                pos = weights > 0
                                root = torch.where(pos, torch.where(pos, weights, 1).sqrt(), 0)[..., None]
                                design = root * keys * diagonal.rsqrt()[None, :]
                                eigs = torch.linalg.eigvalsh(design @ design.transpose(-1, -2)).clamp_min(0.0)
                                tr_g = eigs.sum(dim=-1)
                                act = tr_g > 1e-8
                                conc = torch.where(act, eigs[..., -1] / tr_g.clamp_min(1e-8), torch.zeros_like(tr_g))
                                sc_list.append((conc.sum(dim=(1, 2)) / act.sum(dim=(1, 2)).clamp_min(1).float()).cpu().numpy())
                        spec_conc_arr = np.concatenate(sc_list).astype(np.float64)

                    q1, q2 = np.quantile(spec_conc_arr, [1.0 / 3.0, 2.0 / 3.0])
                    buckets = (
                        ("Low", spec_conc_arr <= q1),
                        ("Mid", (spec_conc_arr > q1) & (spec_conc_arr <= q2)),
                        ("High", spec_conc_arr > q2),
                    )
                    exact_mse_arr = np.concatenate(solver_mse["exact"]).astype(np.float64)
                    exact_mae_arr = np.concatenate(solver_mae["exact"]).astype(np.float64)
                    exact_mse_mean = float(exact_mse_arr.mean())
                    exact_mae_mean = float(exact_mae_arr.mean())

                    for s_name in SOLVER_ORDER:
                        mse_arr = np.concatenate(solver_mse[s_name]).astype(np.float64)
                        mae_arr = np.concatenate(solver_mae[s_name]).astype(np.float64)
                        mse_m = float(mse_arr.mean())
                        mae_m = float(mae_arr.mean())
                        swap_trial_rows.append({
                            "dataset": dataset,
                            "backbone": backbone,
                            "seed": seed,
                            "solver": s_name,
                            "alpha_star": float(alpha_star) if s_name == "oracle_scalar" else (1.0 / RIDGE_SCALE if s_name == "unscaled_first" else np.nan),
                            "val_mse_oracle": float(val_mse_alpha) if s_name == "oracle_scalar" else np.nan,
                            "mse": mse_m,
                            "mae": mae_m,
                            "mse_delta_vs_exact_pct": 100.0 * (mse_m / exact_mse_mean - 1.0),
                            "mae_delta_vs_exact_pct": 100.0 * (mae_m / exact_mae_mean - 1.0),
                        })
                        for b_name, b_mask in buckets:
                            bm_exact = float(exact_mse_arr[b_mask].mean())
                            ba_exact = float(exact_mae_arr[b_mask].mean())
                            bm = float(mse_arr[b_mask].mean())
                            ba = float(mae_arr[b_mask].mean())
                            swap_bucket_rows.append({
                                "dataset": dataset,
                                "backbone": backbone,
                                "seed": seed,
                                "solver": s_name,
                                "bucket": b_name,
                                "mse": bm,
                                "mae": ba,
                                "mse_delta_vs_exact_pct": 100.0 * (bm / bm_exact - 1.0),
                                "mae_delta_vs_exact_pct": 100.0 * (ba / ba_exact - 1.0),
                            })

                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()

        del chunks, val_data
        print(f"[Diag 1/2] Finished {dataset} in {time.perf_counter() - t_ds:.1f}s", flush=True)

    if run_d1:
        write_csv(out_dir / "key_kernel_decay.csv", kernel_rows)
        write_csv(out_dir / "key_kernel_summary.csv", _summarize_kernel(kernel_rows))
        write_csv(out_dir / "spectral_bucket_bridge.csv", bucket_rows)
        write_csv(out_dir / "spectral_bucket_summary.csv", _summarize_buckets(bucket_rows))
    if run_d2:
        write_csv(out_dir / "solver_swap_trials.csv", swap_trial_rows)
        write_csv(out_dir / "solver_swap_summary.csv", _summarize_solver_swap(swap_trial_rows))
        write_csv(out_dir / "solver_swap_buckets.csv", _summarize_solver_buckets(swap_bucket_rows))


def _summarize_kernel(rows):
    groups = {}
    for r in rows:
        groups.setdefault((r["dataset"], r["backbone"], int(r["lag"])), []).append(r)
    out = []
    for (ds, bb, lag), grp in sorted(groups.items(), key=lambda kv: (DATASETS_H96.index(kv[0][0]), BACKBONES.index(kv[0][1]), kv[0][2])):
        out.append({
            "dataset": ds,
            "backbone": bb,
            "lag": lag,
            "n_seeds": len(grp),
            "cos_mean": float(np.mean([x["cos_mean"] for x in grp])),
            "cos_std_across_seeds": float(np.std([x["cos_mean"] for x in grp], ddof=1)),
            "positive_frac_mean": float(np.mean([x["positive_frac"] for x in grp])),
            "obs_cos_mean": float(np.mean([x["obs_cos_mean"] for x in grp])),
            "monotone_steps_mean": float(np.mean([x["monotone_steps_0_14"] for x in grp])),
            "lag_spearman_rho_mean": float(np.mean([x["lag_spearman_rho"] for x in grp])),
        })
    return out


def _summarize_buckets(rows):
    groups = {}
    for r in rows:
        groups.setdefault((r["dataset"], r["backbone"], r["bucket"]), []).append(r)
    order_b = ("Low", "Mid", "High")
    out = []
    for ds in DATASETS_H96:
        for bb in BACKBONES:
            for b_name in order_b:
                grp = groups.get((ds, bb, b_name), [])
                if not grp:
                    continue
                out.append({
                    "dataset": ds,
                    "backbone": bb,
                    "bucket": b_name,
                    "n_seeds": len(grp),
                    "spec_conc_mean": float(np.mean([x["spec_conc_mean"] for x in grp])),
                    "whitened_err_mean": float(np.mean([x["whitened_err_mean"] for x in grp])),
                    "mse_first_mean": float(np.mean([x["mse_first"] for x in grp])),
                    "mse_full_mean": float(np.mean([x["mse_full"] for x in grp])),
                    "mse_gain_mean": float(np.mean([x["mse_gain"] for x in grp])),
                    "mse_rel_gain_pct_mean": float(np.mean([x["mse_rel_gain_pct"] for x in grp])),
                    "mae_first_mean": float(np.mean([x["mae_first"] for x in grp])),
                    "mae_full_mean": float(np.mean([x["mae_full"] for x in grp])),
                    "mae_gain_mean": float(np.mean([x["mae_gain"] for x in grp])),
                    "mae_rel_gain_pct_mean": float(np.mean([x["mae_rel_gain_pct"] for x in grp])),
                    "spearman_conc_mse_gain_mean": float(np.mean([x["spearman_conc_mse_gain"] for x in grp])),
                    "spearman_conc_mae_gain_mean": float(np.mean([x["spearman_conc_mae_gain"] for x in grp])),
                    "spearman_werr_mse_gain_mean": float(np.mean([x["spearman_werr_mse_gain"] for x in grp])),
                })
    return out


def _summarize_solver_swap(rows):
    groups = {}
    for r in rows:
        groups.setdefault((r["dataset"], r["backbone"], r["solver"]), []).append(r)
    out = []
    for ds in DATASETS_H96:
        for bb in BACKBONES:
            for solver in SOLVER_ORDER:
                grp = groups.get((ds, bb, solver), [])
                if not grp:
                    continue
                alphas = [x["alpha_star"] for x in grp if np.isfinite(x["alpha_star"])]
                out.append({
                    "dataset": ds,
                    "backbone": bb,
                    "solver": solver,
                    "n_seeds": len(grp),
                    "alpha_star_mean": float(np.mean(alphas)) if alphas else np.nan,
                    "mse_mean": float(np.mean([x["mse"] for x in grp])),
                    "mse_std": float(np.std([x["mse"] for x in grp], ddof=1)),
                    "mae_mean": float(np.mean([x["mae"] for x in grp])),
                    "mae_std": float(np.std([x["mae"] for x in grp], ddof=1)),
                    "mse_delta_vs_exact_pct": float(np.mean([x["mse_delta_vs_exact_pct"] for x in grp])),
                    "mae_delta_vs_exact_pct": float(np.mean([x["mae_delta_vs_exact_pct"] for x in grp])),
                    "exact_wins": sum(x["mse_delta_vs_exact_pct"] > 0 for x in grp),
                })
    return out


def _summarize_solver_buckets(rows):
    groups = {}
    for r in rows:
        groups.setdefault((r["dataset"], r["backbone"], r["solver"], r["bucket"]), []).append(r)
    out = []
    for ds in DATASETS_H96:
        for bb in BACKBONES:
            for solver in SOLVER_ORDER:
                for b_name in ("Low", "Mid", "High"):
                    grp = groups.get((ds, bb, solver, b_name), [])
                    if not grp:
                        continue
                    out.append({
                        "dataset": ds,
                        "backbone": bb,
                        "solver": solver,
                        "bucket": b_name,
                        "n_seeds": len(grp),
                        "mse_mean": float(np.mean([x["mse"] for x in grp])),
                        "mae_mean": float(np.mean([x["mae"] for x in grp])),
                        "mse_delta_vs_exact_pct": float(np.mean([x["mse_delta_vs_exact_pct"] for x in grp])),
                        "mae_delta_vs_exact_pct": float(np.mean([x["mae_delta_vs_exact_pct"] for x in grp])),
                    })
    return out


@torch.no_grad()
def run_diag3_fft(ckpts, out_dir, device):
    """Execute Diagnostic 3: exact Parseval 1D FFT residual decomposition across horizons."""
    trial_rows = []
    for dataset in ("ETTh1", "Weather"):
        for horizon in (96, 192, 336, 720):
            t0 = time.perf_counter()
            settings = Settings(60, 96, 32, 192, 0, horizon=horizon)
            series = Stage4Series(ROOT / "data", dataset, settings)
            chunks, _ = build_test_chunks(series, chunk_size=256)
            channels = series.values.shape[1]

            freqs = np.fft.rfftfreq(horizon, d=1.0)
            weights_1d = np.full(freqs.shape, 2.0, dtype=np.float64)
            weights_1d[0] = 1.0
            if horizon % 2 == 0:
                weights_1d[-1] = 1.0
            weights_t = torch.as_tensor(weights_1d / (horizon ** 2), device=device, dtype=torch.float64)[None, :, None]

            band_masks = {
                "dc": freqs == 0.0,
                "harmonic_low": (freqs > 0.0) & (freqs <= 1.0 / 12.0 + 1e-12),
                "low": freqs <= 1.0 / 12.0 + 1e-12,
                "mid": (freqs > 1.0 / 12.0 + 1e-12) & (freqs <= 0.25 + 1e-12),
                "high": freqs > 0.25 + 1e-12,
            }

            for model_name in ("patch_full", "patch_first"):
                for seed in SEEDS_3:
                    model_dir = ckpts[(dataset, horizon, model_name, seed)]
                    model, _, _ = load_formal_model(model_dir, channels, device)

                    for view_name, val_key in (("Pure-Blackout", "pb_values"), ("Recovery-Spike", "rec_values")):
                        spec_accum = torch.zeros(len(freqs), device=device, dtype=torch.float64)
                        sq_err_sum = 0.0
                        total_count = 0

                        for chunk in chunks:
                            vals = chunk[val_key].to(device)
                            mask = chunk["mask"].to(device)
                            phase = chunk["phase"].to(device)
                            target = chunk["target"].to(device)
                            for b0 in range(0, len(vals), 64):
                                sl = slice(b0, b0 + 64)
                                with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                                    pred, _, _ = model(vals[sl], mask[sl], phase[sl])
                                err = pred.double() - target[sl].double()
                                sq_err_sum += float(err.square().sum().item())
                                total_count += err.shape[0] * err.shape[2]
                                fft_err = torch.fft.rfft(err, dim=1)
                                psd = (fft_err.real.square() + fft_err.imag.square()) * weights_t
                                spec_accum += psd.sum(dim=(0, 2))

                        # Average across windows and channels -> exact per-horizon-step MSE sum = H * total_mse
                        # Note: err.square().mean() = (1/H) * sum_k P_k because Parseval gives sum_t e_t^2 = sum_k P_k * H?
                        # Wait: |F_k|^2 sum_k w_k / H^2 == (1/H) * sum_t e_t^2! Let's verify directly!
                        band_mse_vec = (spec_accum / float(total_count)).cpu().numpy()
                        total_mse_time = sq_err_sum / float(total_count * horizon)
                        total_mse_fft = float(band_mse_vec.sum())
                        if abs(total_mse_time - total_mse_fft) > 1e-6:
                            raise RuntimeError(
                                f"Parseval mismatch on {dataset} H={horizon} {model_name} s{seed}: "
                                f"time={total_mse_time:.8f} vs fft={total_mse_fft:.8f}"
                            )
                        row = {
                            "dataset": dataset,
                            "horizon": horizon,
                            "model": model_name,
                            "seed": seed,
                            "view": view_name,
                            "total_mse": total_mse_time,
                            "parseval_diff": abs(total_mse_time - total_mse_fft),
                        }
                        for b_key, b_mask in band_masks.items():
                            b_val = float(band_mse_vec[b_mask].sum())
                            row[f"mse_{b_key}"] = b_val
                            row[f"share_{b_key}_pct"] = 100.0 * b_val / max(total_mse_time, 1e-12)
                        trial_rows.append(row)

                    del model
                    if device.type == "cuda":
                        torch.cuda.empty_cache()

            del chunks
            print(f"[Diag 3 FFT] Finished {dataset} H={horizon} in {time.perf_counter() - t0:.1f}s", flush=True)

    write_csv(out_dir / "fft_residual_trials.csv", trial_rows)
    write_csv(out_dir / "fft_residual_summary.csv", _summarize_fft(trial_rows))


def _summarize_fft(rows):
    idx = {(r["dataset"], int(r["horizon"]), r["model"], r["view"], int(r["seed"])): r for r in rows}
    out = []
    for ds in ("ETTh1", "Weather"):
        for h in (96, 192, 336, 720):
            for view in ("Pure-Blackout", "Recovery-Spike"):
                full_rows = [idx[(ds, h, "patch_full", view, s)] for s in SEEDS_3]
                first_rows = [idx[(ds, h, "patch_first", view, s)] for s in SEEDS_3]
                entry = {
                    "dataset": ds,
                    "horizon": h,
                    "view": view,
                    "n_seeds": len(SEEDS_3),
                    "total_mse_full": float(np.mean([r["total_mse"] for r in full_rows])),
                    "total_mse_first": float(np.mean([r["total_mse"] for r in first_rows])),
                }
                entry["total_diff_first_minus_full"] = entry["total_mse_first"] - entry["total_mse_full"]
                for band in ("dc", "harmonic_low", "low", "mid", "high"):
                    v_full = float(np.mean([r[f"mse_{band}"] for r in full_rows]))
                    v_first = float(np.mean([r[f"mse_{band}"] for r in first_rows]))
                    entry[f"mse_{band}_full"] = v_full
                    entry[f"mse_{band}_first"] = v_first
                    entry[f"diff_{band}_first_minus_full"] = v_first - v_full
                    entry[f"rel_{band}_full_vs_first_pct"] = 100.0 * (v_first - v_full) / max(v_first, 1e-12)
                out.append(entry)
    return out


@torch.no_grad()
def repair_oracle_scalar(ckpts, out_dir, device, datasets):
    """Recompute oracle_scalar cleanly for specific datasets and merge into CSVs."""
    with (out_dir / "solver_swap_trials.csv").open(encoding="utf-8", newline="") as f:
        existing_trials = list(csv.DictReader(f))
    with (out_dir / "solver_swap_buckets.csv").open(encoding="utf-8", newline="") as f:
        existing_buckets = list(csv.DictReader(f))

    # Normalize existing_trials types
    parsed_trials = []
    for r in existing_trials:
        if r["dataset"] in datasets and r["solver"] == "oracle_scalar":
            continue
        parsed_trials.append({
            "dataset": r["dataset"],
            "backbone": r["backbone"],
            "seed": int(r["seed"]),
            "solver": r["solver"],
            "alpha_star": float(r["alpha_star"]) if r["alpha_star"] not in ("", "nan", "NaN") else np.nan,
            "val_mse_oracle": float(r["val_mse_oracle"]) if r["val_mse_oracle"] not in ("", "nan", "NaN") else np.nan,
            "mse": float(r["mse"]),
            "mae": float(r["mae"]),
            "mse_delta_vs_exact_pct": float(r["mse_delta_vs_exact_pct"]),
            "mae_delta_vs_exact_pct": float(r["mae_delta_vs_exact_pct"]),
        })

    kept_buckets = [
        r for r in existing_buckets
        if not (r["dataset"] in datasets and r["solver"] == "oracle_scalar")
    ]

    new_bucket_rows = []
    for dataset in datasets:
        t_ds = time.perf_counter()
        eval_batch = 32 if dataset == "Electricity" else 64
        ep = 80 if dataset == "Electricity" else 60
        st = 128 if dataset == "Electricity" else 96
        bs = 16 if dataset == "Electricity" else 32
        settings = Settings(ep, st, bs, 192, 0, horizon=96)
        series = Stage4Series(ROOT / "data", dataset, settings)
        chunks, _ = build_test_chunks(series, chunk_size=256)
        val_data = make_evaluation_stage4(series, BURST, 1, device, protocols=("fixed-rate",))
        channels = series.values.shape[1]

        for backbone in BACKBONES:
            for seed in SEEDS_3:
                full_dir = ckpts[(dataset, 96, f"{backbone}_full", seed)]
                model, _, _ = load_formal_model(full_dir, channels, device)
                tok = model.tokenizer
                alpha_star, val_mse_alpha = tune_oracle_scalar(model, val_data, device, eval_batch)

                sc_list, exact_mse_l, exact_mae_l, ora_mse_l, ora_mae_l = [], [], [], [], []
                for chunk in chunks:
                    pb_vals = chunk["pb_values"].to(device)
                    mask = chunk["mask"].to(device)
                    phase = chunk["phase"].to(device)
                    target = chunk["target"].to(device)
                    target_obs = chunk["target_obs"].to(device)
                    for b0 in range(0, len(pb_vals), eval_batch):
                        sl = slice(b0, b0 + eval_batch)
                        vb, mb, pb, tb, tob = pb_vals[sl], mask[sl], phase[sl], target[sl], target_obs[sl]
                        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                            keys, targets, weights, diagonal, valid, anchor0, t_dtype = _extract_tokenizer_inputs(
                                model, vb, mb, pb
                            )
                        pos = weights > 0
                        root = torch.where(pos, torch.where(pos, weights, 1).sqrt(), 0)[..., None]
                        design = root * keys * diagonal.rsqrt()[None, :]
                        eigs = torch.linalg.eigvalsh(design @ design.transpose(-1, -2)).clamp_min(0.0)
                        tr_g = eigs.sum(dim=-1)
                        act = tr_g > 1e-8
                        conc = torch.where(act, eigs[..., -1] / tr_g.clamp_min(1e-8), torch.zeros_like(tr_g))
                        sc_list.append((conc.sum(dim=(1, 2)) / act.sum(dim=(1, 2)).clamp_min(1).float()).cpu().numpy())

                        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                            for s_name, m_out, a_out in (
                                ("exact", exact_mse_l, exact_mae_l),
                                ("oracle_scalar", ora_mse_l, ora_mae_l),
                            ):
                                coeffs = _solve_coefficients_from_inputs(
                                    tok, keys, targets, weights, diagonal, valid, anchor0,
                                    s_name, alpha=alpha_star,
                                )
                                pred = _decode_tokens(model, coeffs, t_dtype)
                                w_mae, w_mse = _masked_window_errors(pred, tb, tob)
                                a_out.append(w_mae.cpu().numpy())
                                m_out.append(w_mse.cpu().numpy())

                spec_conc_arr = np.concatenate(sc_list).astype(np.float64)
                q1, q2 = np.quantile(spec_conc_arr, [1.0 / 3.0, 2.0 / 3.0])
                buckets = (
                    ("Low", spec_conc_arr <= q1),
                    ("Mid", (spec_conc_arr > q1) & (spec_conc_arr <= q2)),
                    ("High", spec_conc_arr > q2),
                )
                exact_mse_arr = np.concatenate(exact_mse_l).astype(np.float64)
                exact_mae_arr = np.concatenate(exact_mae_l).astype(np.float64)
                ora_mse_arr = np.concatenate(ora_mse_l).astype(np.float64)
                ora_mae_arr = np.concatenate(ora_mae_l).astype(np.float64)
                ex_m, ex_a = float(exact_mse_arr.mean()), float(exact_mae_arr.mean())
                or_m, or_a = float(ora_mse_arr.mean()), float(ora_mae_arr.mean())
                parsed_trials.append({
                    "dataset": dataset,
                    "backbone": backbone,
                    "seed": seed,
                    "solver": "oracle_scalar",
                    "alpha_star": float(alpha_star),
                    "val_mse_oracle": float(val_mse_alpha),
                    "mse": or_m,
                    "mae": or_a,
                    "mse_delta_vs_exact_pct": 100.0 * (or_m / ex_m - 1.0),
                    "mae_delta_vs_exact_pct": 100.0 * (or_a / ex_a - 1.0),
                })
                for b_name, b_mask in buckets:
                    bm_ex, ba_ex = float(exact_mse_arr[b_mask].mean()), float(exact_mae_arr[b_mask].mean())
                    bm, ba = float(ora_mse_arr[b_mask].mean()), float(ora_mae_arr[b_mask].mean())
                    new_bucket_rows.append({
                        "dataset": dataset,
                        "backbone": backbone,
                        "seed": seed,
                        "solver": "oracle_scalar",
                        "bucket": b_name,
                        "mse": bm,
                        "mae": ba,
                        "mse_delta_vs_exact_pct": 100.0 * (bm / bm_ex - 1.0),
                        "mae_delta_vs_exact_pct": 100.0 * (ba / ba_ex - 1.0),
                    })
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()
        print(f"[Repair Oracle] Finished {dataset} in {time.perf_counter() - t_ds:.1f}s", flush=True)

    # Sort parsed_trials cleanly
    parsed_trials.sort(key=lambda r: (DATASETS_H96.index(r["dataset"]), BACKBONES.index(r["backbone"]), r["seed"], SOLVER_ORDER.index(r["solver"])))
    write_csv(out_dir / "solver_swap_trials.csv", parsed_trials)
    write_csv(out_dir / "solver_swap_summary.csv", _summarize_solver_swap(parsed_trials))

    new_bucket_summary = _summarize_solver_buckets(new_bucket_rows)
    merged_buckets = kept_buckets + new_bucket_summary
    bucket_order = ("Low", "Mid", "High")
    merged_buckets.sort(key=lambda r: (
        DATASETS_H96.index(r["dataset"]),
        BACKBONES.index(r["backbone"]),
        SOLVER_ORDER.index(r["solver"]),
        bucket_order.index(r["bucket"]),
    ))
    write_csv(out_dir / "solver_swap_buckets.csv", merged_buckets)


@torch.no_grad()
def run_diag4_gate_probe(ckpts, out_dir):
    """Execute Diagnostic 4: deterministic causal gate probe on converged H=96 Full checkpoints."""
    observed = torch.ones((1, 96, 1), dtype=torch.bool)
    observed[:, 32:48, :] = False
    t_rec = 48

    ticks = torch.arange(1, 97, dtype=torch.long)[None, :, None]
    last_seen = torch.where(observed, ticks, 0).cummax(dim=1).values
    missing_age = ticks - last_seen
    prev_missing = F.pad(missing_age[:, :-1], (0, 0, 1, 0))
    recovery = observed & (prev_missing > 0)
    spread_ones = torch.ones((1, 96, 1), dtype=torch.float32)

    v_spike = torch.zeros((1, 96, 1), dtype=torch.float32)
    v_spike[:, t_rec, :] = 4.0

    v_shift = torch.zeros((1, 96, 1), dtype=torch.float32)
    v_shift[:, t_rec:, :] = 4.0

    rows = []
    for dataset in DATASETS_H96:
        for backbone in BACKBONES:
            model_name = f"{backbone}_full"
            for seed in SEEDS_3:
                trial_dir = ckpts[(dataset, 96, model_name, seed)]
                state = torch.load(trial_dir / "model.pt", map_location="cpu", weights_only=True)
                itc_t = state["tokenizer.gate.intercept"].float()
                a1_t, a2_t, gam_t, kap_t = F.softplus(state["tokenizer.gate.raw"].float()).unbind()
                slope = a1_t + a2_t * recovery.float()

                # Probe A: Recovery Spike (+4 at t_rec only)
                c_d_sp, w_d_sp, _ = _causal_scan(v_spike, observed, slope, kap_t, itc_t)
                c_s_sp, w_s_sp, _ = _causal_scan_legacy(v_spike, observed, slope, spread_ones, kap_t, itc_t)

                # Probe B: True Level Shift (+4 sustained from t_rec..95)
                c_d_sh, w_d_sh, _ = _causal_scan(v_shift, observed, slope, kap_t, itc_t)
                c_s_sh, w_s_sh, _ = _causal_scan_legacy(v_shift, observed, slope, spread_ones, kap_t, itc_t)

                rows.append({
                    "dataset": dataset,
                    "backbone": backbone,
                    "seed": seed,
                    "alpha0": float(itc_t.item()),
                    "alpha1": float(a1_t.item()),
                    "alpha2": float(a2_t.item()),
                    "gamma": float(gam_t.item()),
                    "kappa": float(kap_t.item()),
                    "dual_spike_w_trec": float(w_d_sp[0, t_rec, 0].item()),
                    "dual_spike_w_trec1": float(w_d_sp[0, t_rec + 1, 0].item()),
                    "dual_spike_abs_b_trec": abs(float(c_d_sp[0, t_rec, 0].item())),
                    "single_spike_w_trec": float(w_s_sp[0, t_rec, 0].item()),
                    "single_spike_w_trec1": float(w_s_sp[0, t_rec + 1, 0].item()),
                    "single_spike_abs_b_trec": abs(float(c_s_sp[0, t_rec, 0].item())),
                    "dual_shift_w_trec": float(w_d_sh[0, t_rec, 0].item()),
                    "dual_shift_w_trec1": float(w_d_sh[0, t_rec + 1, 0].item()),
                    "dual_shift_w_trec2": float(w_d_sh[0, t_rec + 2, 0].item()),
                    "dual_shift_b_err_trec1": abs(float(c_d_sh[0, t_rec + 1, 0].item()) - 4.0),
                    "single_shift_w_trec": float(w_s_sh[0, t_rec, 0].item()),
                    "single_shift_w_trec1": float(w_s_sh[0, t_rec + 1, 0].item()),
                    "single_shift_w_trec2": float(w_s_sh[0, t_rec + 2, 0].item()),
                    "single_shift_b_err_trec1": abs(float(c_s_sh[0, t_rec + 1, 0].item()) - 4.0),
                })

    write_csv(out_dir / "gate_shift_vs_spike.csv", rows)
    write_csv(out_dir / "gate_shift_vs_spike_summary.csv", _summarize_gate_probe(rows))
    print(f"[Diag 4 Gate Probe] Wrote {len(rows)} checkpoint rows -> {out_dir / 'gate_shift_vs_spike.csv'}", flush=True)


def _summarize_gate_probe(rows):
    groups = {}
    for r in rows:
        groups.setdefault((r["dataset"], r["backbone"]), []).append(r)
    metric_keys = [k for k in rows[0] if k not in ("dataset", "backbone", "seed")]
    out = []
    for ds in DATASETS_H96:
        for bb in BACKBONES:
            grp = groups[(ds, bb)]
            entry = {"dataset": ds, "backbone": bb, "n_seeds": len(grp)}
            for k in metric_keys:
                entry[k] = float(np.mean([x[k] for x in grp]))
            out.append(entry)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--diag", nargs="+", type=int, choices=(1, 2, 3, 4), default=(1, 2, 3, 4))
    parser.add_argument("--repair-oracle-datasets", nargs="+", choices=DATASETS_H96, default=None)
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    args.output.mkdir(parents=True, exist_ok=True)
    ckpts = index_formal_checkpoints()
    if args.repair_oracle_datasets:
        print(f"Repairing oracle_scalar on {args.repair_oracle_datasets} using {device}", flush=True)
        repair_oracle_scalar(ckpts, args.output, device, args.repair_oracle_datasets)
        return
    print(f"Indexed {len(ckpts)} formal model checkpoints; running diagnostics {args.diag} on {device}", flush=True)

    run_d1 = 1 in args.diag
    run_d2 = 2 in args.diag
    if run_d1 or run_d2:
        run_diag1_and_diag2(ckpts, args.output, device, run_d1=run_d1, run_d2=run_d2)
    if 3 in args.diag:
        run_diag3_fft(ckpts, args.output, device)
    if 4 in args.diag:
        run_diag4_gate_probe(ckpts, args.output)
    print(f"All requested diagnostics complete -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
