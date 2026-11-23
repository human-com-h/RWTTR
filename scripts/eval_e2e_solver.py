"""Analyze recovered Phase C.2 E2E solver controls (learnable_scalar, diag_dual)."""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = str(_Path(__file__).resolve().parents[1])
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
import torch
from torch.nn import functional as F

from scripts.reporting.paired_stats import paired_ci, seed_statistics
from rwttr.datasets import BurstConfig, Stage4Series, make_evaluation_stage4
from rwttr.engine import EVALUATION_SEED, Settings
from rwttr.solver_accel import build_sequence_50pct_masks
from rwttr.runner import _eval_view_tensors, build_stage4_model
from scripts.run_diagnostics import _extract_tokenizer_inputs, index_formal_checkpoints


ROOT = Path(__file__).resolve().parents[1]
CLOUD_MAIN = ROOT / "results" / "stage5-e2e-solver" / "cloud" / "results" / "main"
DEFAULT_OUT = ROOT / "results" / "stage5-e2e-solver"
DATASETS = ("ETTh1", "Weather")
SEEDS = (17, 43, 89)
CONTROLS = ("itrans_learnable_scalar", "itrans_diag_dual", "itrans_first")
VIEWS_OUT = (
    "fixed-rate/Pure-Blackout",
    "fixed-rate/Random-Spike",
    "fixed-rate/Recovery-Spike",
    "SF-RecSpike",
    "SF-Clean",
    "SF-Worst",
)
BURST = BurstConfig(0.5, 16)


def write_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_trial_model(trial_dir: Path, channels: int, device: torch.device):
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


def index_e2e_and_formal(formal_ckpts):
    """Map (dataset, model, seed) -> trial_dir for full, first, and recovered E2E controls."""
    trials = {}
    for dataset in DATASETS:
        for seed in SEEDS:
            for model in ("itrans_full", "itrans_first"):
                trials[(dataset, model, seed)] = formal_ckpts[(dataset, 96, model, seed)]
            for model in ("itrans_learnable_scalar", "itrans_diag_dual"):
                d = CLOUD_MAIN / f"{dataset}_h96_s{seed}_{model}"
                if not (d / "result.json").is_file() or not (d / "windows.npz").is_file():
                    raise FileNotFoundError(f"Missing recovered trial directory: {d}")
                trials[(dataset, model, seed)] = d
    return trials


def verify_and_collect_paired(trials):
    """Compute Output 1: paired overall views + MBB 95% CI against formal itrans_full."""
    rows = []
    for dataset in DATASETS:
        full_npz = {s: dict(np.load(trials[(dataset, "itrans_full", s)] / "windows.npz")) for s in SEEDS}
        full_res = {s: json.loads((trials[(dataset, "itrans_full", s)] / "result.json").read_text(encoding="utf-8")) for s in SEEDS}
        base_ids = full_npz[SEEDS[0]]["ids"]
        base_views = list(full_npz[SEEDS[0]]["views"])
        for s in SEEDS:
            if not np.array_equal(full_npz[s]["ids"], base_ids) or list(full_npz[s]["views"]) != base_views:
                raise ValueError(f"Seed alignment mismatch on {dataset} itrans_full s{s}")

        for control in CONTROLS:
            ctrl_npz = {s: dict(np.load(trials[(dataset, control, s)] / "windows.npz")) for s in SEEDS}
            ctrl_res = {s: json.loads((trials[(dataset, control, s)] / "result.json").read_text(encoding="utf-8")) for s in SEEDS}
            for s in SEEDS:
                if not np.array_equal(ctrl_npz[s]["ids"], base_ids):
                    raise ValueError(f"Window ID mismatch: {dataset} {control} s{s} vs itrans_full")
                if list(ctrl_npz[s]["views"]) != base_views:
                    raise ValueError(f"View list mismatch: {dataset} {control} s{s} vs itrans_full")

            for view in VIEWS_OUT:
                for metric in ("mse", "mae"):
                    if view == "SF-Worst":
                        f_means = np.array([full_res[s]["metrics"]["SF-Worst"][metric] for s in SEEDS], dtype=np.float64)
                        c_means = np.array([ctrl_res[s]["metrics"]["SF-Worst"][metric] for s in SEEDS], dtype=np.float64)
                        ci_low, ci_high = (float("nan"), float("nan"))
                    else:
                        v_idx = base_views.index(view)
                        f_arr = np.stack([full_npz[s][metric][v_idx].astype(np.float64) for s in SEEDS], axis=0)
                        c_arr = np.stack([ctrl_npz[s][metric][v_idx].astype(np.float64) for s in SEEDS], axis=0)
                        if not (np.isfinite(f_arr).all() and np.isfinite(c_arr).all()):
                            raise FloatingPointError(f"Nonfinite errors in {dataset} {control} {view} {metric}")
                        f_means = f_arr.mean(axis=1, dtype=np.float64)
                        c_means = c_arr.mean(axis=1, dtype=np.float64)
                        ci_low, ci_high = paired_ci(c_arr - f_arr, 96, resamples=2000, seed=197)

                    stats = seed_statistics(f_means, c_means)
                    delta_ctrl_vs_full = 100.0 * float(np.mean((c_means - f_means) / f_means))
                    rows.append(
                        dict(
                            dataset=dataset,
                            horizon=96,
                            model="itrans_full",
                            control=control,
                            view=view,
                            metric=metric,
                            windows=len(base_ids),
                            full_mean=stats["model_mean"],
                            full_std=stats["model_std"],
                            ctrl_mean=stats["control_mean"],
                            ctrl_std=stats["control_std"],
                            delta_ctrl_vs_full_pct=delta_ctrl_vs_full,
                            rel_improv_full_vs_ctrl_pct=stats["relative_improvement_pct"],
                            mean_improvement=float(np.mean(c_means - f_means)),
                            ci95_low=float(ci_low),
                            ci95_high=float(ci_high),
                            full_wins=stats["wins"],
                            seed_count=len(SEEDS),
                            paired_t_p=stats["paired_t_p"],
                        )
                    )
    return rows


@torch.no_grad()
def compute_spectral_and_equal_mass(trials, device):
    """Compute Output 2 (spectral concentration tertiles) & Output 3 (50% Block-16 vs Dispersed-1)."""
    bucket_rows = []
    eq_rows = []
    param_rows = []

    for dataset in DATASETS:
        settings = Settings(60, 96, 32, 192, 0, horizon=96)
        series = Stage4Series(ROOT / "data", dataset, settings)
        all_ids = series.ids[2]
        channels = series.values.shape[1]
        eval_batch = 64
        chunk_size = 256

        # Prebuild Pure-Blackout chunks for spectral concentration on itrans_full
        pb_chunks = []
        seq_masks = build_sequence_50pct_masks(len(all_ids), 96, channels, EVALUATION_SEED)
        eq_chunks = []
        for start in range(0, len(all_ids), chunk_size):
            end = start + chunk_size
            chunk_ids = all_ids[start:end]
            pb_data = make_evaluation_stage4(series, BURST, 2, torch.device("cpu"), ids=chunk_ids, protocols=("fixed-rate",))
            pb_chunks.append((pb_data["values"], pb_data["mask"], pb_data["phase"]))
            clean, base_obs, target, target_obs, phase = series.windows(chunk_ids)
            eq_chunks.append((start, end, clean, base_obs, target, target_obs, phase))

        # Extract per-window spec_conc for each seed using formal itrans_full
        full_spec_conc = {}
        pb_full_err = {}
        pb_ctrl_err = {}

        # Also collect equal-mass per-window errors across all 4 models x 3 seeds
        eq_models = ("itrans_full", *CONTROLS)
        eq_err = {m: {g: {"mse": [], "mae": []} for g in ("dispersed1", "block16")} for m in eq_models}

        for seed in SEEDS:
            # 1) Load PB errors from windows.npz
            with np.load(trials[(dataset, "itrans_full", seed)] / "windows.npz") as fz:
                pb_idx = list(fz["views"]).index("fixed-rate/Pure-Blackout")
                pb_full_err[seed] = (fz["mse"][pb_idx].astype(np.float64), fz["mae"][pb_idx].astype(np.float64))
            for ctrl in CONTROLS:
                with np.load(trials[(dataset, ctrl, seed)] / "windows.npz") as cz:
                    pb_idx_c = list(cz["views"]).index("fixed-rate/Pure-Blackout")
                    pb_ctrl_err[(ctrl, seed)] = (cz["mse"][pb_idx_c].astype(np.float64), cz["mae"][pb_idx_c].astype(np.float64))

            # 2) Compute itrans_full spectral concentration under PB
            full_model, _, _ = load_trial_model(trials[(dataset, "itrans_full", seed)], channels, device)
            conc_list = []
            for vals_cpu, mask_cpu, phase_cpu in pb_chunks:
                for b0 in range(0, len(vals_cpu), eval_batch):
                    sl = slice(b0, b0 + eval_batch)
                    vb, mb, pb = vals_cpu[sl].to(device), mask_cpu[sl].to(device), phase_cpu[sl].to(device)
                    with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                        keys, _, weights, diagonal, _, _, _ = _extract_tokenizer_inputs(full_model, vb, mb, pb)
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
                    conc_list.append((conc.sum(dim=(1, 2)) / denom_p).cpu().numpy())
            full_spec_conc[seed] = np.concatenate(conc_list).astype(np.float64)
            del full_model

            # 3) Equal-mass 50% (block16 vs dispersed1) + parameter/training audit across all 4 models
            for m_name in eq_models:
                tdir = trials[(dataset, m_name, seed)]
                mdl, _, _ = load_trial_model(tdir, channels, device)
                res_j = json.loads((tdir / "result.json").read_text(encoding="utf-8"))
                tr_j = res_j["training"]
                tok = mdl.tokenizer
                diag_vals = F.softplus(tok.raw_diagonal.float()).detach().cpu().numpy() + 1e-3
                a1, a2, dec, thr = [float(v) for v in F.softplus(tok.gate.raw.float()).detach().cpu().unbind()]
                itc = float(tok.gate.intercept.detach().cpu().item())
                alpha_vals = (
                    F.softplus(tok.raw_scalar.float()).detach().cpu().numpy().tolist()
                    if getattr(tok, "raw_scalar", None) is not None
                    else [float("nan")] * 4
                )
                param_rows.append(
                    dict(
                        dataset=dataset,
                        model=m_name,
                        seed=seed,
                        epochs_completed=tr_j["epochs_completed"],
                        best_epoch=tr_j["best_epoch"],
                        best_validation_mse=tr_j["best_validation_mse"],
                        convergence_verified=tr_j["convergence_verified"],
                        train_seconds=res_j["train_seconds"],
                        eval_seconds=res_j["eval_seconds"],
                        alpha_h0=alpha_vals[0],
                        alpha_h1=alpha_vals[1],
                        alpha_h2=alpha_vals[2],
                        alpha_h3=alpha_vals[3],
                        alpha_mean=float(np.mean(alpha_vals)) if np.isfinite(alpha_vals).all() else float("nan"),
                        diag_p50=float(np.median(diag_vals)),
                        diag_p95=float(np.percentile(diag_vals, 95)),
                        gate_alpha1=a1,
                        gate_alpha2=a2,
                        gate_decay=dec,
                        gate_threshold=thr,
                        gate_intercept=itc,
                    )
                )

                for gname in ("dispersed1", "block16"):
                    g_mse_chunks, g_mae_chunks = [], []
                    for start, end, clean_c, base_obs_c, target_c, target_obs_c, phase_c in eq_chunks:
                        base_obs_t = torch.as_tensor(base_obs_c, device=device)
                        mask_g = torch.as_tensor(seq_masks[gname][start:end], device=device) & base_obs_t
                        clean_t = torch.as_tensor(clean_c, device=device)
                        vals_g = torch.where(mask_g, clean_t, 0.0)
                        w_mae, w_mse, _, _ = _eval_view_tensors(
                            mdl,
                            vals_g,
                            mask_g,
                            torch.as_tensor(phase_c, device=device),
                            torch.as_tensor(target_c, device=device),
                            torch.as_tensor(target_obs_c, device=device),
                            device,
                            eval_batch,
                        )
                        g_mae_chunks.append(w_mae.astype(np.float64))
                        g_mse_chunks.append(w_mse.astype(np.float64))
                    eq_err[m_name][gname]["mse"].append(np.concatenate(g_mse_chunks))
                    eq_err[m_name][gname]["mae"].append(np.concatenate(g_mae_chunks))
                del mdl

        # Aggregate Output 2: Spectral tertiles
        for ctrl in CONTROLS:
            for b_name in ("Low", "Mid", "High"):
                conc_s, f_mse_s, c_mse_s, f_mae_s, c_mae_s, rho_s = [], [], [], [], [], []
                for seed in SEEDS:
                    sc = full_spec_conc[seed]
                    q1, q2 = np.quantile(sc, [1.0 / 3.0, 2.0 / 3.0])
                    if b_name == "Low":
                        b_mask = sc <= q1
                    elif b_name == "Mid":
                        b_mask = (sc > q1) & (sc <= q2)
                    else:
                        b_mask = sc > q2
                    fm, fa = pb_full_err[seed]
                    cm, ca = pb_ctrl_err[(ctrl, seed)]
                    conc_s.append(float(sc[b_mask].mean()))
                    f_mse_s.append(float(fm[b_mask].mean()))
                    c_mse_s.append(float(cm[b_mask].mean()))
                    f_mae_s.append(float(fa[b_mask].mean()))
                    c_mae_s.append(float(ca[b_mask].mean()))
                    rho_val, _ = spearmanr(sc, cm - fm)
                    rho_s.append(float(rho_val))
                f_mse_arr = np.array(f_mse_s)
                c_mse_arr = np.array(c_mse_s)
                f_mae_arr = np.array(f_mae_s)
                c_mae_arr = np.array(c_mae_s)
                bucket_rows.append(
                    dict(
                        dataset=dataset,
                        control=ctrl,
                        bucket=b_name,
                        spec_conc_mean=float(np.mean(conc_s)),
                        full_mse=float(f_mse_arr.mean()),
                        ctrl_mse=float(c_mse_arr.mean()),
                        delta_ctrl_vs_full_mse_pct=float(100.0 * np.mean((c_mse_arr - f_mse_arr) / f_mse_arr)),
                        full_mae=float(f_mae_arr.mean()),
                        ctrl_mae=float(c_mae_arr.mean()),
                        delta_ctrl_vs_full_mae_pct=float(100.0 * np.mean((c_mae_arr - f_mae_arr) / f_mae_arr)),
                        full_wins_mse=int(np.sum(c_mse_arr > f_mse_arr)),
                        full_wins_mae=int(np.sum(c_mae_arr > f_mae_arr)),
                        spearman_conc_mse_diff_mean=float(np.mean(rho_s)),
                    )
                )

        # Aggregate Output 3: Equal-mass 50% (block16 vs dispersed1)
        full_d_mse = np.stack(eq_err["itrans_full"]["dispersed1"]["mse"], axis=0)
        full_b_mse = np.stack(eq_err["itrans_full"]["block16"]["mse"], axis=0)
        full_d_mae = np.stack(eq_err["itrans_full"]["dispersed1"]["mae"], axis=0)
        full_b_mae = np.stack(eq_err["itrans_full"]["block16"]["mae"], axis=0)
        full_d_mse_s = full_d_mse.mean(axis=1)
        full_b_mse_s = full_b_mse.mean(axis=1)
        full_b_mae_s = full_b_mae.mean(axis=1)
        full_pen_mse_s = 100.0 * (full_b_mse_s - full_d_mse_s) / full_d_mse_s

        for m_name in eq_models:
            d_mse = np.stack(eq_err[m_name]["dispersed1"]["mse"], axis=0)
            b_mse = np.stack(eq_err[m_name]["block16"]["mse"], axis=0)
            d_mae = np.stack(eq_err[m_name]["dispersed1"]["mae"], axis=0)
            b_mae = np.stack(eq_err[m_name]["block16"]["mae"], axis=0)
            d_mse_s, b_mse_s = d_mse.mean(axis=1), b_mse.mean(axis=1)
            d_mae_s, b_mae_s = d_mae.mean(axis=1), b_mae.mean(axis=1)
            pen_mse_s = 100.0 * (b_mse_s - d_mse_s) / d_mse_s
            pen_mae_s = 100.0 * (b_mae_s - d_mae_s) / d_mae_s
            if m_name == "itrans_full":
                ci_lo = ci_hi = pen_lo = pen_hi = float("nan")
            else:
                ci_lo, ci_hi = paired_ci(b_mse - full_b_mse, 96, resamples=2000, seed=197)
                pen_lo, pen_hi = paired_ci((b_mse - d_mse) - (full_b_mse - full_d_mse), 96, resamples=2000, seed=197)
            eq_rows.append(
                dict(
                    dataset=dataset,
                    model=m_name,
                    windows=len(all_ids),
                    dispersed1_mse=float(d_mse_s.mean()),
                    block16_mse=float(b_mse_s.mean()),
                    block_vs_disp_mse_pct=float(pen_mse_s.mean()),
                    dispersed1_mae=float(d_mae_s.mean()),
                    block16_mae=float(b_mae_s.mean()),
                    block_vs_disp_mae_pct=float(pen_mae_s.mean()),
                    block16_delta_vs_full_mse_pct=float(100.0 * np.mean((b_mse_s - full_b_mse_s) / full_b_mse_s)),
                    block16_delta_vs_full_mae_pct=float(100.0 * np.mean((b_mae_s - full_b_mae_s) / full_b_mae_s)),
                    block16_mbb_ci95_low=float(ci_lo),
                    block16_mbb_ci95_high=float(ci_hi),
                    penalty_diff_mbb_ci95_low=float(pen_lo),
                    penalty_diff_mbb_ci95_high=float(pen_hi),
                    full_wins_block16_mse=int(np.sum(b_mse_s > full_b_mse_s)) if m_name != "itrans_full" else 0,
                    full_wins_penalty_mse=int(np.sum(pen_mse_s > full_pen_mse_s)) if m_name != "itrans_full" else 0,
                )
            )
    return bucket_rows, eq_rows, param_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    device = torch.device(args.device)
    formal_ckpts = index_formal_checkpoints()
    trials = index_e2e_and_formal(formal_ckpts)

    paired_rows = verify_and_collect_paired(trials)
    bucket_rows, eq_rows, param_rows = compute_spectral_and_equal_mass(trials, device)

    write_csv(args.out / "e2e_paired_summary.csv", paired_rows)
    write_csv(args.out / "e2e_spectral_buckets.csv", bucket_rows)
    write_csv(args.out / "e2e_equal_mass_50pct.csv", eq_rows)
    write_csv(args.out / "e2e_training_and_params.csv", param_rows)

    print("=== OUTPUT 1: E2E PAIRED SUMMARY (MSE) ===", flush=True)
    for r in paired_rows:
        if r["metric"] == "mse":
            print(
                f"{r['dataset']:7s} | {r['control']:23s} | {r['view']:25s} | "
                f"Full={r['full_mean']:.4f} Ctrl={r['ctrl_mean']:.4f} "
                f"d={r['delta_ctrl_vs_full_pct']:+.2f}% CI=[{r['ci95_low']:+.5f},{r['ci95_high']:+.5f}] "
                f"wins={r['full_wins']}/3",
                flush=True,
            )

    print("\n=== OUTPUT 1B: E2E PAIRED SUMMARY (MAE, key views) ===", flush=True)
    for r in paired_rows:
        if r["metric"] == "mae" and r["view"] in (
            "fixed-rate/Pure-Blackout",
            "fixed-rate/Random-Spike",
            "fixed-rate/Recovery-Spike",
            "SF-RecSpike",
        ):
            print(
                f"{r['dataset']:7s} | {r['control']:23s} | {r['view']:25s} | "
                f"Full={r['full_mean']:.4f} Ctrl={r['ctrl_mean']:.4f} "
                f"d={r['delta_ctrl_vs_full_pct']:+.2f}% CI=[{r['ci95_low']:+.5f},{r['ci95_high']:+.5f}] "
                f"wins={r['full_wins']}/3",
                flush=True,
            )

    print("\n=== OUTPUT 2: SPECTRAL TERTILES (PURE-BLACKOUT) ===", flush=True)
    for r in bucket_rows:
        print(
            f"{r['dataset']:7s} | {r['control']:23s} | {r['bucket']:4s} (conc={r['spec_conc_mean']:.3f}) | "
            f"dMSE={r['delta_ctrl_vs_full_mse_pct']:+.2f}% dMAE={r['delta_ctrl_vs_full_mae_pct']:+.2f}% "
            f"wins={r['full_wins_mse']}/3 rho={r['spearman_conc_mse_diff_mean']:+.3f}",
            flush=True,
        )

    print("\n=== OUTPUT 3: EQUAL-MASS 50% (DISPERSED-1 vs BLOCK-16) ===", flush=True)
    for r in eq_rows:
        print(
            f"{r['dataset']:7s} | {r['model']:23s} | D1_MSE={r['dispersed1_mse']:.4f} "
            f"B16_MSE={r['block16_mse']:.4f} Pen={r['block_vs_disp_mse_pct']:+.2f}% "
            f"dB16vsFull={r['block16_delta_vs_full_mse_pct']:+.2f}% "
            f"CI=[{r['block16_mbb_ci95_low']:+.5f},{r['block16_mbb_ci95_high']:+.5f}] "
            f"wins(B16/Pen)={r['full_wins_block16_mse']}/{r['full_wins_penalty_mse']}",
            flush=True,
        )

    print("\n=== OUTPUT 4: LEARNED SCALARS & TRAINING PARAMS ===", flush=True)
    for r in param_rows:
        print(
            f"{r['dataset']:7s} | {r['model']:23s} s{r['seed']} | ep={r['epochs_completed']:2d} "
            f"best={r['best_epoch']:2d} conv={str(r['convergence_verified']):5s} "
            f"valMSE={r['best_validation_mse']:.4f} alpha=({r['alpha_h0']:.4f},{r['alpha_h1']:.4f},{r['alpha_h2']:.4f},{r['alpha_h3']:.4f}) "
            f"mean={r['alpha_mean']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
