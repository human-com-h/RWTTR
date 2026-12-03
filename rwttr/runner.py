"""Unified Stage 4 runner: 5 datasets, 2 backbones, ablations, external baselines, real missingness, SensorFault-Bench, and mechanism controls."""

import argparse
from dataclasses import asdict
import itertools
import json
import math
from pathlib import Path
import time
import traceback

import numpy as np
import pandas as pd
import torch

from rwttr.baselines import (
    CRIBModel,
    CRESTModel,
    DLinearModel,
    ITransformerForecastModel,
    MeaTSModel,
    SEERForecastModel,
    TimefliesModel,
)
from rwttr.datasets import (
    BurstConfig,
    LEGACY_VIEW_NAMES,
    PROTOCOLS,
    STAGE4_DATASETS,
    Stage4Series,
    VIEWS,
    make_evaluation_stage4,
    make_sensor_fault_bench,
    train_batch_stage4,
)
from rwttr.models import ForecastModel
from rwttr.engine import (
    DeadlineExceeded,
    EVALUATION_SEED,
    Settings,
    TRAIN_SEEDS,
    check_deadline,
    synchronize,
    write_json,
)
from rwttr.solver_accel import build_patch_masks, build_sequence_50pct_masks
from rwttr.operators import RIDGE_SCALE, ridge_update


GATE_ABLATIONS = {
    "confirmed_locf": {"gate_mode": "confirmed_locf", "eta0": 0.5},
    "eta0_zero": {"gate_mode": "confirmed", "eta0": 0.0},
}
STAGE4_MODELS = (
    # Backbone 1: PatchTST
    "patch_linear",
    "patch_vanilla",
    "patch_ttr_orig",
    "patch_hard",
    "patch_first",
    "patch_full",
    "patch_ablate_no_anchor",
    "patch_ablate_phase_only",
    "patch_ablate_ema_only",
    "patch_ablate_decay_only",
    "patch_ablate_no_consistency",
    # Backbone 2: iTransformer
    "itrans_linear",
    "itrans_vanilla",
    "itrans_ttr_orig",
    "itrans_hard",
    "itrans_first",
    "itrans_full",
    "itrans_ablate_no_anchor",
    "itrans_ablate_phase_only",
    "itrans_ablate_ema_only",
    "itrans_ablate_decay_only",
    "itrans_ablate_no_consistency",
    # External baselines
    "dlinear",
    "crest",
    "crib",
    "timeflies",
) + ("crest_ralw", "itrans_learnable_scalar", "itrans_diag_dual") + (
    "patch_kalman_static",
    "patch_kalman_dyn",
    "patch_learnable_beta",
    "itrans_kalman_static",
    "itrans_kalman_dyn",
    "itrans_learnable_beta",
    "patch_full_first_valid",
    "itrans_full_first_valid",
    "meats",
    "seer",
) + tuple(
    f"{backbone}_{ablation}"
    for backbone in ("patch", "itrans")
    for ablation in GATE_ABLATIONS
)

MODEL_GROUPS = {
    "main": [
        "patch_linear",
        "patch_vanilla",
        "patch_hard",
        "patch_first",
        "patch_full",
        "itrans_linear",
        "itrans_vanilla",
        "itrans_hard",
        "itrans_first",
        "itrans_full",
        "dlinear",
        "crest",
        "crib",
        "timeflies",
    ],
    "ablations": [
        "patch_full",
        "patch_ablate_no_anchor",
        "patch_ablate_decay_only",
        "patch_ablate_no_consistency",
        "itrans_full",
        "itrans_ablate_no_anchor",
        "itrans_ablate_decay_only",
        "itrans_ablate_no_consistency",
    ],
    "external": ["patch_linear", "itrans_linear", "dlinear", "crest", "crib", "timeflies"],
    "core": ["patch_linear", "patch_full", "itrans_linear", "itrans_full", "crest", "crib", "timeflies"],
}


def build_stage4_model(name, channels, settings, fast_solve=True, cudagraph_scan=True, eta0=0.5):
    """Instantiate any Stage 4 model cleanly under unified hyperparameters."""
    kw = dict(
        lookback=settings.lookback,
        horizon=settings.horizon,
        patch=settings.patch,
        width=settings.width,
        heads=settings.target_heads,
        layers=settings.encoder_layers,
        dropout=settings.dropout,
        missing_floor=settings.missing_floor,
        fast_solve=fast_solve,
        cudagraph_scan=cudagraph_scan,
    )
    backbone, _, variant = name.partition("_")
    if variant in GATE_ABLATIONS and backbone in {"patch", "itrans"}:
        model = ForecastModel if backbone == "patch" else ITransformerForecastModel
        return model("full", **kw, **GATE_ABLATIONS[variant])
    if name == "patch_linear":
        return ForecastModel("linear", **{k: kw[k] for k in ("lookback", "horizon", "patch", "width", "heads", "layers", "dropout", "missing_floor")})
    if name in {"patch_vanilla", "patch_hard", "patch_first", "patch_full", "patch_ablate_no_consistency",
                "patch_learnable_scalar", "patch_diag_dual"}:
        mode = "full" if "ablate" in name else variant
        return ForecastModel(mode, eta0=eta0, **kw)
    if name == "patch_ttr_orig":
        return ForecastModel("vanilla", anchored=False, **{**kw, "heads": 1})
    if name == "patch_ablate_no_anchor":
        return ForecastModel("full", anchored=False, eta0=eta0, **kw)
    if name == "patch_ablate_phase_only":
        return ForecastModel("full", anchored=True, ema=0.0, use_phase_init=True, eta0=eta0, **kw)
    if name == "patch_ablate_ema_only":
        return ForecastModel("full", anchored=True, ema=0.25, use_phase_init=False, eta0=eta0, **kw)
    if name in {"patch_kalman_static", "patch_kalman_dyn", "patch_learnable_beta"}:
        return ForecastModel("full", eta0=eta0, prior_mode=variant, **kw)
    if name == "patch_full_first_valid":
        return ForecastModel("full", eta0=eta0, init_mode="first_valid", **kw)
    if name == "patch_ablate_decay_only":
        return ForecastModel("full", gate_mode="decay_only", eta0=eta0, **kw)

    if name == "itrans_linear":
        return ITransformerForecastModel("linear", **kw)
    if name in {"itrans_vanilla", "itrans_hard", "itrans_first", "itrans_full", "itrans_ablate_no_consistency",
                "itrans_learnable_scalar", "itrans_diag_dual"}:
        mode = "full" if "ablate" in name else variant
        return ITransformerForecastModel(mode, eta0=eta0, **kw)
    if name == "itrans_ttr_orig":
        return ITransformerForecastModel("vanilla", anchored=False, **{**kw, "heads": 1})
    if name == "itrans_ablate_no_anchor":
        return ITransformerForecastModel("full", anchored=False, eta0=eta0, **kw)
    if name == "itrans_ablate_phase_only":
        return ITransformerForecastModel("full", anchored=True, ema=0.0, use_phase_init=True, eta0=eta0, **kw)
    if name == "itrans_ablate_ema_only":
        return ITransformerForecastModel("full", anchored=True, ema=0.25, use_phase_init=False, eta0=eta0, **kw)
    if name in {"itrans_kalman_static", "itrans_kalman_dyn", "itrans_learnable_beta"}:
        return ITransformerForecastModel("full", eta0=eta0, prior_mode=variant, **kw)
    if name == "itrans_full_first_valid":
        return ITransformerForecastModel("full", eta0=eta0, init_mode="first_valid", **kw)
    if name == "itrans_ablate_decay_only":
        return ITransformerForecastModel("full", gate_mode="decay_only", eta0=eta0, **kw)

    if name == "meats":
        return MeaTSModel(
            lookback=settings.lookback,
            horizon=settings.horizon,
            num_layers=3 if channels == 21 else 1,
            dropout=settings.dropout,
        )

    if name == "seer":
        if channels == 21:
            return SEERForecastModel(
                channels=channels,
                lookback=settings.lookback,
                horizon=settings.horizon,
                patch_len=16,
                stride=16,
                d_model=512,
                d_ff=1024,
                d_score=256,
                e_layers=2,
                n_heads=16,
                dropout=0.2,
                head_dropout=0.2,
                num_experts=2,
                k=2,
                scaling=0.75,
                score_threshold=0.2,
            )
        return SEERForecastModel(
            channels=channels,
            lookback=settings.lookback,
            horizon=settings.horizon,
            patch_len=16,
            stride=8,
            d_model=256,
            d_ff=512,
            d_score=32,
            e_layers=1,
            n_heads=16,
            dropout=0.0,
            head_dropout=0.1,
            num_experts=8,
            k=2,
            scaling=0.5,
            score_threshold=0.5,
        )

    if name == "dlinear":
        return DLinearModel(lookback=settings.lookback, horizon=settings.horizon)
    if name in {"crest", "crest_ralw"}:
        return CRESTModel(
            legacy_ralw=name == "crest",
            channels=channels,
            lookback=settings.lookback,
            horizon=settings.horizon,
            width=settings.width,
            layers=settings.encoder_layers,
            dropout=settings.dropout,
        )
    if name == "crib":
        return CRIBModel(
            lookback=settings.lookback,
            horizon=settings.horizon,
            patch=settings.patch,
            width=settings.width,
            layers=settings.encoder_layers,
            dropout=settings.dropout,
        )
    if name == "timeflies":
        return TimefliesModel(
            lookback=settings.lookback,
            horizon=settings.horizon,
            patch=settings.patch,
            width=settings.width,
            layers=settings.encoder_layers,
            dropout=settings.dropout,
        )
    raise ValueError(f"Unknown Stage 4 model {name}")


def _masked_window_errors(pred, target, target_obs=None):
    """Per-window MAE and MSE strictly over valid future targets."""
    diff = pred.float() - target.float()
    if target_obs is None or bool(target_obs.all()):
        return diff.abs().mean(dim=(1, 2)), diff.square().mean(dim=(1, 2))
    mask = target_obs.to(diff.dtype)
    denom = mask.sum(dim=(1, 2)).clamp_min(1.0)
    mae = (diff.abs() * mask).sum(dim=(1, 2)) / denom
    mse = (diff.square() * mask).sum(dim=(1, 2)) / denom
    return mae, mse


@torch.no_grad()
def _eval_view_tensors(model, values, mask, phase, target, target_obs, device, batch_size,
                       timing=False, return_diag=False, deadline=None):
    batch_mae, batch_mse, times, patch_stats = [], [], [], []
    with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        if timing:
            first = slice(0, min(batch_size, len(values)))
            for _ in range(3):
                model(values[first], mask[first], phase[first])
            synchronize(device)
        for start in range(0, len(values), batch_size):
            if deadline is not None:
                check_deadline(deadline)
            sl = slice(start, start + batch_size)
            inputs = (values[sl], mask[sl], phase[sl])
            if timing:
                synchronize(device)
                started = time.perf_counter()
            pred, _, _ = model(*inputs)
            if timing:
                synchronize(device)
                if len(pred) == batch_size or len(values) < batch_size:
                    times.append((time.perf_counter() - started) * 1000.0)
            w_mae, w_mse = _masked_window_errors(pred, target[sl], target_obs[sl])
            batch_mae.append(w_mae)
            batch_mse.append(w_mse)
            if return_diag and getattr(model, "tokenizer", None) is not None and getattr(model, "mode", "") in {"first", "full"}:
                _, diag = model.tokens(*inputs, diagnostics=True)
                if diag is not None:
                    patch_stats.append(diag.cpu().numpy())
    mae = torch.cat(batch_mae).cpu().numpy()
    mse = torch.cat(batch_mse).cpu().numpy()
    if not np.isfinite(mae).all() or not np.isfinite(mse).all():
        raise FloatingPointError("Nonfinite forecast error during evaluation.")
    diag_arr = np.concatenate(patch_stats) if patch_stats else None
    return mae, mse, times, diag_arr


@torch.no_grad()
def evaluate_stage4(model, data, device, batch_size, deadline, timing=False):
    """Evaluate burst matrix + real-missingness native views (if Air-Quality)."""
    model.eval()
    target = data["target"]
    target_obs = data["target_obs"]
    phase = data["phase"]
    has_tok = getattr(model, "tokenizer", None) is not None and getattr(model, "mode", "") in {"first", "full"}

    stats = {}
    for protocol in PROTOCOLS:
        results = {}
        for view_index, view in enumerate(VIEWS):
            if protocol != PROTOCOLS[0] and view_index == 0:
                results[view] = stats[PROTOCOLS[0]][view]
                continue
            values = data["values"] if view_index == 0 else data["views"][protocol][view_index - 1]
            mae, mse, times, diag_arr = _eval_view_tensors(
                model,
                values,
                data["mask"],
                phase,
                target,
                target_obs,
                device,
                batch_size,
                timing=timing,
                return_diag=timing and has_tok,
                deadline=deadline,
            )
            row = {
                "mae": float(mae.mean()),
                "mse": float(mse.mean()),
                "worst_burst_mae": float(mae[data["worst"]].mean()),
                "worst_burst_count": len(data["worst"]),
                "recovery_mae": float(mae[data["recovery"]].mean()) if data["recovery"].any() else None,
                "recovery_count": int(data["recovery"].sum()),
                "blackout_mae": float(mae[data["blackout"]].mean()) if data["blackout"].any() else None,
                "blackout_count": int(data["blackout"].sum()),
            }
            if timing and times:
                row["p95_ms"] = float(np.percentile(times, 95))
                row["p50_ms"] = float(np.percentile(times, 50))
                row["timed_batches"] = len(times)
            if diag_arr is not None:
                row["spectral_ratio_p95"] = float(np.percentile(diag_arr[..., 0], 95))
                row["whitened_error_p95"] = float(np.percentile(diag_arr[..., 1], 95))
            results[view] = row
        stats[protocol] = results
    return stats


@torch.no_grad()
def evaluate_native_and_faults(model, data, sf_views, device, batch_size, deadline):
    """Evaluate Air-Quality native missingness views and SensorFault-Bench stress views."""
    model.eval()
    target = data["target"]
    target_obs = data["target_obs"]
    phase = data["phase"]

    native_stats = None
    if "native" in data:
        native_stats = {}
        has_miss = data["native"]["has_native_miss"]
        has_rec = data["native"]["has_native_rec"]
        for name in ("AQ-Native", "AQ-Native+RecSpike", "AQ-Native+RndSpike"):
            vals, mask = data["native"][name]
            mae, mse, _, _ = _eval_view_tensors(
                model, vals, mask, phase, target, target_obs, device, batch_size, deadline=deadline
            )
            native_stats[name] = {
                "mae": float(mae.mean()),
                "mse": float(mse.mean()),
                "miss_subset_mae": float(mae[has_miss].mean()) if has_miss.any() else None,
                "miss_subset_count": int(has_miss.sum()),
                "rec_subset_mae": float(mae[has_rec].mean()) if has_rec.any() else None,
                "rec_subset_count": int(has_rec.sum()),
            }

    sf_stats = {}
    for name, (vals, mask) in sf_views.items():
        mae, mse, _, _ = _eval_view_tensors(
            model, vals, mask, phase, target, target_obs, device, batch_size, deadline=deadline
        )
        sf_stats[name] = {"mae": float(mae.mean()), "mse": float(mse.mean())}
    clean_mae = sf_stats["SF-Clean"]["mae"]
    worst_fault_mae = max(v["mae"] for k, v in sf_stats.items() if k != "SF-Clean")
    sf_stats["summary"] = {
        "clean_mae": clean_mae,
        "worst_fault_mae": worst_fault_mae,
        "worst_rel_degradation": float((worst_fault_mae - clean_mae) / max(clean_mae, 1e-8)),
    }
    return native_stats, sf_stats


def _build_diag_masks(test, patch_len):
    x_clean = test["values"]
    n_sl = min(64, len(x_clean))
    n_ch = x_clean.shape[2]
    n_patch = x_clean.shape[1] // patch_len
    return {
        "patch_k8": build_patch_masks(n_sl, n_ch, n_patch, patch_len, active_k=8, seed=EVALUATION_SEED + 8),
        "seq_50pct": build_sequence_50pct_masks(len(x_clean), x_clean.shape[1], n_ch, EVALUATION_SEED),
    }


@torch.no_grad()
def collect_stage4_diagnostics(model, data, device, batch_size=32, eval_seq_ctrl=True, diag_masks=None):
    """Collect key spectral geometry, gate weights, and sequence equal-mass controls."""
    model.eval()
    x_clean = data["values"]
    m = data["mask"]
    target = data["target"]
    target_obs = data["target_obs"]
    phase = data["phase"]
    tok = getattr(model, "tokenizer", None)

    out = {}
    sl0 = slice(0, min(64, len(x_clean)))
    if tok is not None and hasattr(tok, "keys"):
        patches = x_clean[sl0].transpose(1, 2).reshape(len(x_clean[sl0]), x_clean.shape[2], -1, tok.patch)
        keys = torch.nn.functional.normalize(
            tok.keys(patches[..., None]).float() + tok.key_position.float(), dim=-1
        )
        diag = torch.nn.functional.softplus(tok.raw_diagonal.float()) + 1e-3
        kd = keys * diag.rsqrt()
        gram_clean = kd @ kd.transpose(-1, -2)
        lam_clean = torch.linalg.eigvalsh(gram_clean)[..., -1] / RIDGE_SCALE
        cos_mean = (keys @ keys.transpose(-1, -2)).mean(dim=(0, 1, 2))
        out["key_geometry"] = {
            "clean_lambda_max_over_c_p50": float(lam_clean.median()),
            "clean_lambda_max_over_c_p95": float(lam_clean.quantile(0.95)),
            "cos_lag1": float(cos_mean.diagonal(1).mean()),
            "cos_lag4": float(cos_mean.diagonal(4).mean()),
            "cos_lag8": float(cos_mean.diagonal(8).mean()),
            "cos_lag15": float(cos_mean.diagonal(15).mean()),
        }

        targets_p = tok.targets(patches[..., None]).float() + tok.target_position.float()
        anchor = keys.new_zeros((tok.width, tok.heads))
        masks = (
            diag_masks["patch_k8"]
            if diag_masks is not None
            else build_patch_masks(*patches.shape, active_k=8, seed=EVALUATION_SEED + 8)
        )
        patch_ctrl = {}
        for gname, w_np in masks.items():
            w_t = torch.as_tensor(w_np, device=device)
            _, met = ridge_update(keys, targets_p, w_t, diag, anchor, "full", diagnostics=True)
            patch_ctrl[gname] = {
                "lambda_max_over_c_p50": float(met[..., 0].median()),
                "lambda_max_over_c_p95": float(met[..., 0].quantile(0.95)),
                "whitened_error_p50": float(met[..., 1].median()),
                "whitened_error_p95": float(met[..., 1].quantile(0.95)),
            }
        out["equal_mass_patch_k8"] = patch_ctrl

    if eval_seq_ctrl:
        # Sequence 50% missingness equal-count consecutive vs dispersed prediction control across all models.
        seq_masks = (
            diag_masks["seq_50pct"]
            if diag_masks is not None
            else build_sequence_50pct_masks(len(x_clean), x_clean.shape[1], x_clean.shape[2], EVALUATION_SEED)
        )
        base_obs = data["base_obs"]
        seq_ctrl = {}
        has_diag = tok is not None and hasattr(tok, "keys") and getattr(model, "mode", "") in {"first", "full"}
        for gname in ("block16", "block8", "dispersed1", "dispersed_rand"):
            m_t = torch.as_tensor(seq_masks[gname], device=device) & base_obs
            vals_g = torch.where(m_t, data["clean_full"], 0.0)
            mae, mse, _, diag_arr = _eval_view_tensors(
                model, vals_g, m_t, phase, target, target_obs, device, batch_size,
                timing=False, return_diag=has_diag,
            )
            row = {"mae": float(mae.mean()), "mse": float(mse.mean())}
            if diag_arr is not None:
                row["spectral_ratio_p95"] = float(np.percentile(diag_arr[..., 0], 95))
                row["whitened_error_p95"] = float(np.percentile(diag_arr[..., 1], 95))
            seq_ctrl[gname] = row
        out["equal_mass_seq_50pct"] = seq_ctrl

    if tok is not None and getattr(tok, "gate", None) is not None and tok.gate.gate_mode in {"confirmed", "confirmed_locf"}:
        gate = tok.gate
        _, w_clean, _, _ = gate(x_clean[sl0], m[sl0])
        x_rec = data["views"][PROTOCOLS[0]][0][sl0]
        x_rnd = data["views"][PROTOCOLS[0]][1][sl0]
        _, w_rec, _, _ = gate(x_rec, m[sl0])
        _, w_rnd, _, _ = gate(x_rnd, m[sl0])
        diff_rec = (x_rec - x_clean[sl0]).abs() > 1e-4
        diff_rnd = (x_rnd - x_clean[sl0]).abs() > 1e-4
        after_rec = torch.zeros_like(diff_rec)
        after_rec[:, 1:] = diff_rec[:, :-1] & m[sl0][:, 1:] & ~diff_rec[:, 1:]
        param_vals = [float(v) for v in torch.nn.functional.softplus(gate.raw).unbind()]
        out["gate_diagnostics"] = {
            "learned_params": {
                "intercept": float(gate.intercept),
                **dict(zip(("alpha1", "alpha2", "decay", "threshold"), param_vals)),
            },
            "w_clean_obs_mean": float(w_clean[m[sl0]].mean()),
            "w_rec_spike_mean": float(w_rec[diff_rec].mean()) if diff_rec.any() else None,
            "w_after_rec_spike_mean": float(w_rec[after_rec].mean()) if after_rec.any() else None,
            "w_after_rec_spike_lt05_frac": float((w_rec[after_rec] < 0.5).float().mean()) if after_rec.any() else None,
            "w_rnd_spike_mean": float(w_rnd[diff_rnd].mean()) if diff_rnd.any() else None,
        }
    return out


def run_stage4_trial(settings, series, val, test, sf_views, burst, seed, model_name, device,
                     deadline, output, save_weights=True, fast_solve=True, cudagraph_scan=True):
    channels = series.values.shape[1]
    torch.manual_seed(seed)
    model = build_stage4_model(
        model_name, channels, settings, fast_solve=fast_solve, cudagraph_scan=cudagraph_scan
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings.learning_rate, weight_decay=settings.weight_decay
    )
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    rng = np.random.default_rng(
        np.random.SeedSequence([seed, series.dataset_id, int(round(burst.missing_rate * 100)), int(burst.mean_burst)])
    )
    no_consistency = "no_consistency" in model_name
    history, best, state = [], float("inf"), None

    for epoch in range(settings.epochs):
        model.train()
        losses = []
        weight = 0.0 if no_consistency else 0.1 * min(epoch / 4, 1.0)
        for _ in range(settings.steps):
            check_deadline(deadline)
            values, masks, clean, clean_obs, phase, target, target_obs = train_batch_stage4(
                series, burst, rng, device
            )
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                loss = model.objective(
                    values,
                    masks,
                    clean,
                    phase,
                    target,
                    weight,
                    clean_obs=clean_obs if series.has_real_missing else None,
                    target_mask=target_obs if series.has_real_missing else None,
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            losses.append(loss.detach())
        average = float(torch.stack(losses).mean())
        if not math.isfinite(average):
            raise FloatingPointError("Nonfinite training loss.")
        scores = evaluate_stage4(model, val, device, settings.batch, deadline, timing=False)
        validation = float(np.mean([v["mae"] for rows in scores.values() for v in rows.values()]))
        history.append({"epoch": epoch + 1, "train_loss": average, "val_mae": validation})
        write_json(output / "history.json", history)
        if validation < best:
            best = validation
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(state)
    if save_weights:
        torch.save(state, output / "model.pt")
    metrics = evaluate_stage4(model, test, device, settings.batch, deadline, timing=True)
    native_metrics, sf_metrics = evaluate_native_and_faults(
        model, test, sf_views, device, settings.batch, deadline
    )
    diag = collect_stage4_diagnostics(
        model, test, device, batch_size=settings.batch, diag_masks=test.get("diag_masks")
    )
    return {
        "best_epoch": min(history, key=lambda r: r["val_mae"])["epoch"],
        "parameters": sum(p.numel() for p in model.parameters()),
        "metrics": metrics,
        "native_metrics": native_metrics,
        "sensor_fault_metrics": sf_metrics,
        **diag,
    }


def summarize_stage4(root):
    rows, sf_rows, nat_rows, seq_rows, patch_rows, gate_rows = [], [], [], [], [], []
    for path in sorted(root.glob("*/result.json")):
        rec = json.loads(path.read_text(encoding="utf-8"))
        if rec.get("status") != "complete":
            continue
        base = {
            "dataset": rec["dataset"],
            "missing_rate": rec["missing_rate"],
            "burst": rec["burst"],
            "seed": rec["seed"],
            "model": rec["model"],
            "best_epoch": rec.get("best_epoch"),
            "parameters": rec.get("parameters"),
            "seconds": rec.get("seconds"),
        }
        for proto, views in rec["metrics"].items():
            for view, met in views.items():
                vname = LEGACY_VIEW_NAMES.get(view, view)
                rows.append({**base, "protocol": proto, "view": vname, **met})
        if rec.get("sensor_fault_metrics"):
            sf = rec["sensor_fault_metrics"]
            rel_deg = sf["summary"]["worst_rel_degradation"]
            for vname, met in sf.items():
                if vname == "summary":
                    continue
                sf_rows.append({**base, "sf_view": vname, "worst_rel_degradation": rel_deg, **met})
        if rec.get("native_metrics"):
            for vname, met in rec["native_metrics"].items():
                nat_rows.append({**base, "native_view": vname, **met})
        if rec.get("equal_mass_seq_50pct"):
            for gname, met in rec["equal_mass_seq_50pct"].items():
                seq_rows.append({**base, "geometry": gname, **met})
        if rec.get("equal_mass_patch_k8"):
            for gname, met in rec["equal_mass_patch_k8"].items():
                patch_rows.append({**base, "geometry": gname, **met})
        if rec.get("gate_diagnostics"):
            gd = rec["gate_diagnostics"]
            gate_rows.append(
                {
                    **base,
                    **{f"param_{k}": v for k, v in gd.get("learned_params", {}).items()},
                    **{k: v for k, v in gd.items() if k != "learned_params"},
                }
            )

    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(root / "trials.csv", index=False)
        cols = ["mae", "mse", "worst_burst_mae", "p95_ms", "spectral_ratio_p95", "whitened_error_p95", "seconds"]
        avail = [c for c in cols if c in df.columns]
        df.groupby(["dataset", "missing_rate", "burst", "protocol", "view", "model"])[avail].agg(
            ["count", "mean", "std"]
        ).to_csv(root / "summary.csv")
    if sf_rows:
        df_sf = pd.DataFrame(sf_rows)
        df_sf.to_csv(root / "sensor_fault_trials.csv", index=False)
        df_sf.groupby(["dataset", "missing_rate", "burst", "sf_view", "model"])[
            ["mae", "mse", "worst_rel_degradation"]
        ].agg(["count", "mean", "std"]).to_csv(root / "sensor_fault_summary.csv")
    if nat_rows:
        df_nat = pd.DataFrame(nat_rows)
        df_nat.to_csv(root / "native_missing_trials.csv", index=False)
        df_nat.groupby(["dataset", "missing_rate", "burst", "native_view", "model"])[
            ["mae", "mse", "miss_subset_mae", "rec_subset_mae"]
        ].agg(["count", "mean", "std"]).to_csv(root / "native_missing_summary.csv")
    if seq_rows:
        df_seq = pd.DataFrame(seq_rows)
        df_seq.to_csv(root / "equal_mass_seq_trials.csv", index=False)
        sequence_metrics = ["mae", "mse", "spectral_ratio_p95", "whitened_error_p95"]
        df_seq.groupby(["dataset", "missing_rate", "burst", "geometry", "model"])[
            [metric for metric in sequence_metrics if metric in df_seq]
        ].agg(["count", "mean", "std"]).to_csv(root / "equal_mass_seq_summary.csv")
    if patch_rows:
        df_p = pd.DataFrame(patch_rows)
        df_p.to_csv(root / "patch_spectral_trials.csv", index=False)
        df_p.groupby(["dataset", "missing_rate", "burst", "geometry", "model"])[
            ["lambda_max_over_c_p50", "lambda_max_over_c_p95", "whitened_error_p50", "whitened_error_p95"]
        ].agg(["count", "mean", "std"]).to_csv(root / "patch_spectral_summary.csv")
    if gate_rows:
        pd.DataFrame(gate_rows).to_csv(root / "gate_summary.csv", index=False)


@torch.no_grad()
def run_latency_benchmark(args, device):
    """Benchmark inference latency (warmup=10, iters=50, synced P50/P95) across channel scales."""
    out_dir = args.output
    out_dir.mkdir(parents=True, exist_ok=True)
    settings = Settings(1, 1, args.batch, 32, 64)
    specs = [
        ("patch_linear", True, True, "patch_linear"),
        ("patch_vanilla", True, True, "patch_vanilla"),
        ("patch_hard", True, True, "patch_hard"),
        ("patch_first_fast_cg", True, True, "patch_first"),
        ("patch_full_eager", False, False, "patch_full"),
        ("patch_full_fast", True, False, "patch_full"),
        ("patch_full_fast_cg", True, True, "patch_full"),
        ("itrans_linear", True, True, "itrans_linear"),
        ("itrans_full_eager", False, False, "itrans_full"),
        ("itrans_full_fast_cg", True, True, "itrans_full"),
        ("dlinear", True, True, "dlinear"),
        ("crest", True, True, "crest"),
        ("crib", True, True, "crib"),
        ("timeflies", True, True, "timeflies"),
    ]
    rows = []
    for ds in args.datasets:
        bs = min(args.batch, 16) if ds == "Electricity" else args.batch
        series = Stage4Series(args.data, ds, settings)
        ch = series.values.shape[1]
        ids = series.selected_ids(2)[:bs]
        clean, obs, _, _, phase = series.windows(ids)
        rng = np.random.default_rng(EVALUATION_SEED)
        mask = torch.as_tensor(obs & (rng.random(clean.shape) > 0.5), device=device)
        vals = torch.as_tensor(np.where(mask.cpu().numpy(), clean, 0.0), device=device)
        ph = torch.as_tensor(phase, device=device)
        for label, fast_solve, cg_scan, mname in specs:
            torch.manual_seed(17)
            model = build_stage4_model(
                mname, ch, settings, fast_solve=fast_solve, cudagraph_scan=cg_scan
            ).to(device).eval()
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                for _ in range(10):
                    model(vals, mask, ph)
                synchronize(device)
                times = []
                for _ in range(50):
                    synchronize(device)
                    t0 = time.perf_counter()
                    model(vals, mask, ph)
                    synchronize(device)
                    times.append((time.perf_counter() - t0) * 1000.0)
            rows.append(
                {
                    "dataset": ds,
                    "channels": ch,
                    "batch": bs,
                    "impl": label,
                    "parameters": sum(p.numel() for p in model.parameters()),
                    "p50_ms": float(np.median(times)),
                    "p95_ms": float(np.percentile(times, 95)),
                    "mean_ms": float(np.mean(times)),
                }
            )
            if device.type == "cuda":
                torch.cuda.empty_cache()
    pd.DataFrame(rows).to_csv(out_dir / "latency_benchmark.csv", index=False)
    print(f"Latency benchmark complete -> {out_dir / 'latency_benchmark.csv'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--group", choices=tuple(MODEL_GROUPS.keys()))
    parser.add_argument("--models", nargs="+", choices=STAGE4_MODELS)
    parser.add_argument("--datasets", nargs="+", choices=STAGE4_DATASETS, default=("ETTh1", "Weather"))
    parser.add_argument("--rates", nargs="+", type=float, default=(0.5,))
    parser.add_argument("--bursts", nargs="+", type=int, default=(16,))
    parser.add_argument("--seeds", nargs="+", type=int, default=TRAIN_SEEDS)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--val-windows", type=int, default=192)
    parser.add_argument("--test-windows", type=int, default=384)
    parser.add_argument("--missing-floor", type=float, default=0.0)
    parser.add_argument("--max-seconds", type=float, default=14400)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--no-fast-solve", action="store_true")
    parser.add_argument("--no-cudagraph", action="store_true")
    parser.add_argument("--no-save-weights", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--benchmark-latency", action="store_true")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    if args.summarize:
        summarize_stage4(args.output)
        return
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable.")
    device = torch.device(args.device)
    torch.set_num_threads(2)
    if args.benchmark_latency:
        run_latency_benchmark(args, device)
        return
    models = args.models or (MODEL_GROUPS[args.group] if args.group else None)
    if not models:
        parser.error("Provide --group or --models.")
    settings = Settings(
        args.epochs, args.steps, args.batch, args.val_windows, args.test_windows,
        missing_floor=args.missing_floor,
    )
    deadline = time.monotonic() + args.max_seconds
    series_cache, eval_cache = {}, {}
    failures = 0

    for seed, rate, mean_burst, dataset, model_name in itertools.product(
        args.seeds, args.rates, args.bursts, args.datasets, models
    ):
        tag = f"{dataset}_r{int(round(rate * 100))}_B{mean_burst}_s{seed}_{model_name}"
        output = args.output / tag
        output.mkdir(exist_ok=True)
        started = time.monotonic()
        burst = BurstConfig(rate, mean_burst)
        config = {
            "dataset": dataset,
            "missing_rate": rate,
            "burst": mean_burst,
            "seed": seed,
            "model": model_name,
            "fast_solve": not args.no_fast_solve,
            "cudagraph_scan": not args.no_cudagraph,
            "training_settings": asdict(settings),
            "burst_config": asdict(burst),
            "model_seed": seed,
            "evaluation_seed": EVALUATION_SEED,
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
        }
        gate_ablation = GATE_ABLATIONS.get(model_name.partition("_")[2])
        if gate_ablation is not None:
            config["gate_ablation"] = gate_ablation
        result_path = output / "result.json"
        if result_path.exists():
            previous = json.loads(result_path.read_text(encoding="utf-8"))
            if previous.get("status") == "complete":
                if any(previous.get(k) != v for k, v in config.items()):
                    raise ValueError(f"{tag}: existing result uses a different configuration.")
                print(f"{tag} resumed complete", flush=True)
                continue
        write_json(output / "config.json", config)
        if time.monotonic() >= deadline:
            write_json(result_path, {**config, "status": "budget-expired", "seconds": 0})
            continue
        print(f"{tag} started", flush=True)
        try:
            if dataset not in series_cache:
                series_cache[dataset] = Stage4Series(args.data, dataset, settings)
            series = series_cache[dataset]
            key = (dataset, rate, mean_burst)
            if key not in eval_cache:
                val = make_evaluation_stage4(series, burst, 1, device)
                test = make_evaluation_stage4(series, burst, 2, device)
                test["diag_masks"] = _build_diag_masks(test, settings.patch)
                sf_views = make_sensor_fault_bench(series, test, device)
                eval_cache[key] = (val, test, sf_views)
            val, test, sf_views = eval_cache[key]
            config.update(data=series.meta, validation=val["meta"], test=test["meta"])
            write_json(output / "config.json", config)
            result = run_stage4_trial(
                settings, series, val, test, sf_views, burst, seed, model_name, device,
                deadline, output,
                save_weights=not args.no_save_weights,
                fast_solve=not args.no_fast_solve,
                cudagraph_scan=not args.no_cudagraph,
            )
            result["status"] = "complete"
        except DeadlineExceeded:
            result = {"status": "budget-expired"}
        except Exception:
            failures += 1
            result = {"status": "failed"}
            (output / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
        result["seconds"] = time.monotonic() - started
        write_json(result_path, {**config, **result})
        print(f"{tag} {result['status']} ({result['seconds']:.1f}s)", flush=True)
        if device.type == "cuda":
            torch.cuda.empty_cache()

    summarize_stage4(args.output)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
