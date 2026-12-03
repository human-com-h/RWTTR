"""Step 3 Phase 2 verification, Anchor 2x2 decomposition, Table 5 completion + FFT, and TTR-orig check."""

import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = str(_Path(__file__).resolve().parents[2])
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)

import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
import torch

from scripts.reporting.paired_stats import paired_ci, seed_statistics
from scripts.reporting.build_base_tables import formal_forecast_roots
from rwttr.datasets import Stage4Series
from rwttr.engine import Settings
from scripts.train_forecast import BOOTSTRAP_SEED, SEEDS as FORMAL_SEEDS
from scripts.run_diagnostics import build_test_chunks, index_formal_checkpoints, load_formal_model, write_csv
from scripts.train_nn_phase2 import build_phase2_matrix
from scripts.reporting.validate_runs import validate_fixed_budget


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PHASE2_DIR = ROOT / "results" / "stage5-nn-revision-phase2"
DEFAULT_FORMAL_DIR = ROOT / "results" / "stage45-formal"
DEFAULT_OUT_DIR = ROOT / "results" / "stage5-nn-revision-phase2"
SEEDS_3 = (17, 43, 89)


def verify_and_index_all_runs(phase2_dir: Path, formal_dir: Path):
    """Verify 102 Phase 2 runs and index formal checkpoints + windows.npz with strict parity checks."""
    expected_p2 = build_phase2_matrix()
    p2_index = {}
    p2_win_cache = {}

    for ds, h, m, s in expected_p2:
        tag = f"{ds}_h{h}_s{s}_{m}"
        tdir = phase2_dir / tag
        for fname in ("config.json", "result.json", "windows.npz", "model.pt", "history.json"):
            if not (tdir / fname).is_file():
                raise FileNotFoundError(f"Missing {fname} in {tdir}")
        res = json.loads((tdir / "result.json").read_text(encoding="utf-8"))
        cfg = json.loads((tdir / "config.json").read_text(encoding="utf-8"))
        if res.get("status") != "complete":
            raise RuntimeError(f"Trial incomplete: {tdir} status={res.get('status')}")
        if (cfg["dataset"], int(cfg["horizon"]), cfg["model"], int(cfg["seed"])) != (ds, h, m, s):
            raise ValueError(f"Metadata mismatch in {tdir}")
        if (int(cfg["evaluation_seed"]), int(cfg["bootstrap_seed"]), float(cfg["eta0"])) != (131, BOOTSTRAP_SEED, 0.5):
            raise ValueError(f"Seed/eta0 mismatch in {tdir}")
        validate_fixed_budget(tdir, res, cfg)

        state = torch.load(tdir / "model.pt", map_location="cpu", weights_only=True)
        for pname, tensor in state.items():
            if not torch.isfinite(tensor).all():
                raise FloatingPointError(f"Non-finite parameter {pname} in {tdir / 'model.pt'}")

        with np.load(tdir / "windows.npz") as arr:
            ids = arr["ids"]
            views = arr["views"]
            if len(ids) != int(res["windows"]) or len(ids) != int(cfg["series"]["available_windows"][2]):
                raise ValueError(f"Window count mismatch in {tdir}")
            if not len(ids) or not np.all(ids[1:] > ids[:-1]) or len(set(views)) != len(views):
                raise ValueError(f"Invalid ids/views in {tdir}")
            for met in ("mae", "mse"):
                vals = arr[met]
                if vals.shape != (len(views), len(ids)) or not np.isfinite(vals).all():
                    raise ValueError(f"Invalid {met} array in {tdir}")
                saved = [res["metrics"][str(v)][met] for v in views]
                if not np.allclose(vals.mean(axis=1, dtype=np.float64), saved, rtol=0.0, atol=1e-12):
                    raise ValueError(f"Raw windows.npz {met} disagrees with result.json at {tdir}")

        p2_index[(ds, h, m, s)] = tdir

    # Index formal runs (both model.pt and windows.npz)
    formal_index = index_formal_checkpoints()
    needed_formal = []
    # Group A formal full (ETTh1/Weather H=96 patch_full, itrans_full)
    for ds in ("ETTh1", "Weather"):
        for bb in ("patch", "itrans"):
            for s in SEEDS_3:
                needed_formal.append((ds, 96, f"{bb}_full", s))
    # Group B formal long-horizon + H=96 itrans_first/itrans_full for FFT
    for ds in ("ETTh1", "Weather"):
        for s in SEEDS_3:
            needed_formal.append((ds, 96, "itrans_first", s))
        for h in (192, 336, 720):
            for m in ("patch_linear", "patch_first", "patch_hard", "patch_full", "itrans_full", "crib", "timeflies"):
                for s in SEEDS_3:
                    needed_formal.append((ds, h, m, s))
    # Group C formal hard (full already listed above)
    for ds in ("ETTh1", "Weather"):
        for bb in ("patch", "itrans"):
            for s in SEEDS_3:
                needed_formal.append((ds, 96, f"{bb}_hard", s))

    needed_formal = sorted(set(needed_formal))
    combined = dict(formal_index)
    for k in needed_formal:
        if k not in formal_index:
            raise FileNotFoundError(f"Missing reused formal checkpoint {k}")
        tdir = formal_index[k]
        if not (tdir / "windows.npz").is_file() or not (tdir / "result.json").is_file():
            raise FileNotFoundError(f"Missing windows.npz/result.json in formal dir {tdir}")
    combined.update(p2_index)

    print(f"Verified 102/102 Phase 2 runs + {len(needed_formal)} reused formal runs (no NaN/Inf, exact parity).", flush=True)
    return p2_index, formal_index, combined


def _load_trial_arrays(trial_dir: Path):
    res = json.loads((trial_dir / "result.json").read_text(encoding="utf-8"))
    with np.load(trial_dir / "windows.npz") as arr:
        out = {
            "ids": arr["ids"].copy(),
            "views": [str(v) for v in arr["views"]],
            "mae": arr["mae"].astype(np.float64),
            "mse": arr["mse"].astype(np.float64),
            "worst": arr["worst"].copy(),
            "metrics": res["metrics"],
        }
    return out


def _extract_view_series(trial_data, metric_key):
    """Extract per-window vector or scalar summary matching requested evaluation metrics."""
    views = trial_data["views"]
    v_idx = {v: i for i, v in enumerate(views)}
    if metric_key == "Pure-Blackout/mse":
        return trial_data["mse"][v_idx["fixed-rate/Pure-Blackout"]], float(trial_data["metrics"]["fixed-rate/Pure-Blackout"]["mse"])
    if metric_key == "Pure-Blackout/mae":
        return trial_data["mae"][v_idx["fixed-rate/Pure-Blackout"]], float(trial_data["metrics"]["fixed-rate/Pure-Blackout"]["mae"])
    if metric_key == "Recovery-Spike/mse":
        return trial_data["mse"][v_idx["fixed-rate/Recovery-Spike"]], float(trial_data["metrics"]["fixed-rate/Recovery-Spike"]["mse"])
    if metric_key == "Recovery-Spike/mae":
        return trial_data["mae"][v_idx["fixed-rate/Recovery-Spike"]], float(trial_data["metrics"]["fixed-rate/Recovery-Spike"]["mae"])
    if metric_key == "Random-Spike/mse":
        return trial_data["mse"][v_idx["fixed-rate/Random-Spike"]], float(trial_data["metrics"]["fixed-rate/Random-Spike"]["mse"])
    if metric_key == "Random-Spike/mae":
        return trial_data["mae"][v_idx["fixed-rate/Random-Spike"]], float(trial_data["metrics"]["fixed-rate/Random-Spike"]["mae"])
    if metric_key == "Worst-Burst MAE (PB)":
        w = trial_data["worst"]
        return trial_data["mae"][v_idx["fixed-rate/Pure-Blackout"], w], float(trial_data["metrics"]["fixed-rate/Pure-Blackout"]["worst_burst_mae"])
    if metric_key == "Worst-Burst MAE (Rec)":
        w = trial_data["worst"]
        return trial_data["mae"][v_idx["fixed-rate/Recovery-Spike"], w], float(trial_data["metrics"]["fixed-rate/Recovery-Spike"]["worst_burst_mae"])
    if metric_key == "SF-Clean/mse":
        return trial_data["mse"][v_idx["SF-Clean"]], float(trial_data["metrics"]["SF-Clean"]["mse"])
    if metric_key == "SF-Clean/mae":
        return trial_data["mae"][v_idx["SF-Clean"]], float(trial_data["metrics"]["SF-Clean"]["mae"])
    if metric_key == "SF-RecSpike/mse":
        return trial_data["mse"][v_idx["SF-RecSpike"]], float(trial_data["metrics"]["SF-RecSpike"]["mse"])
    if metric_key == "SF-RecSpike/mae":
        return trial_data["mae"][v_idx["SF-RecSpike"]], float(trial_data["metrics"]["SF-RecSpike"]["mae"])
    if metric_key == "SF-Worst/mse":
        stress = [v for v in views if v.startswith("SF-") and v != "SF-Clean"]
        worst_v = max(stress, key=lambda v: trial_data["metrics"][v]["mse"])
        return trial_data["mse"][v_idx[worst_v]], float(trial_data["metrics"]["SF-Worst"]["mse"])
    if metric_key == "SF-Worst/mae":
        stress = [v for v in views if v.startswith("SF-") and v != "SF-Clean"]
        worst_v = max(stress, key=lambda v: trial_data["metrics"][v]["mae"])
        return trial_data["mae"][v_idx[worst_v]], float(trial_data["metrics"]["SF-Worst"]["mae"])
    raise ValueError(f"Unknown metric_key {metric_key}")


def _paired_contrast_row(dataset, horizon, backbone_or_scope, model_label, ctrl_label,
                         model_trials, ctrl_trials, metric_key, mbb_block_len=96):
    """Compute 3-seed paired stats + shared full-window Moving Block Bootstrap 95% CI."""
    diffs = []
    m_means = []
    c_means = []
    ref_ids = None
    ref_worst = None
    for s in SEEDS_3:
        tm = model_trials[s]
        tc = ctrl_trials[s]
        if not np.array_equal(tm["ids"], tc["ids"]) or not np.array_equal(tm["views"], tc["views"]):
            raise ValueError(f"Window mismatch for {dataset} H={horizon} {model_label} vs {ctrl_label} s{s}")
        if ref_ids is None:
            ref_ids = tm["ids"]
            ref_worst = tm["worst"]
        elif not np.array_equal(ref_ids, tm["ids"]) or not np.array_equal(ref_worst, tm["worst"]):
            raise ValueError(f"Seed window mismatch in {dataset} H={horizon}")

        m_vec, m_val = _extract_view_series(tm, metric_key)
        c_vec, c_val = _extract_view_series(tc, metric_key)
        if not np.isclose(m_vec.mean(dtype=np.float64), m_val, rtol=0, atol=1e-11):
            raise ValueError(f"Metric mismatch for {model_label} {metric_key}: {m_vec.mean()} vs {m_val}")
        if not np.isclose(c_vec.mean(dtype=np.float64), c_val, rtol=0, atol=1e-11):
            raise ValueError(f"Metric mismatch for {ctrl_label} {metric_key}: {c_vec.mean()} vs {c_val}")
        diffs.append(c_vec - m_vec)
        m_means.append(m_val)
        c_means.append(c_val)

    diff_mat = np.stack(diffs, axis=0)  # (3, n_win_or_subset)
    m_arr = np.array(m_means, dtype=np.float64)
    c_arr = np.array(c_means, dtype=np.float64)
    # Use contiguous full-window MBB when full windows, and block len min(mbb_block_len, n)
    # Note: for SF-Worst, control & model could pick different stress scenarios per seed, so diff_vec is
    # aligned over windows comparing model's worst stress vs control's worst stress.
    ci_low, ci_high = paired_ci(diff_mat, mbb_block_len, resamples=2000, seed=BOOTSTRAP_SEED)
    stats = seed_statistics(m_arr, c_arr)
    return {
        "dataset": dataset,
        "horizon": horizon,
        "scope": backbone_or_scope,
        "model": model_label,
        "control": ctrl_label,
        "metric": metric_key,
        "seed_count": len(SEEDS_3),
        "n_windows": int(diff_mat.shape[1]),
        "block_len": int(min(mbb_block_len, diff_mat.shape[1])),
        "mean_improvement": float((c_arr - m_arr).mean()),
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "ci95_gt0": bool(ci_low > 0),
        "ci95_lt0": bool(ci_high < 0),
        **stats,
        "bootstrap_resamples": 2000,
        "bootstrap_seed": BOOTSTRAP_SEED,
    }


def build_anchor_2x2_outputs(combined, out_dir: Path):
    """Group A: 2x2 Anchor factorial summary & paired MBB CIs."""
    cells = (
        ("Zero-Anchor", "ablate_no_anchor", False, False),
        ("Phase-Only", "ablate_phase_only", True, False),
        ("EMA-Only", "ablate_ema_only", False, True),
        ("Full", "full", True, True),
    )
    metrics_h96 = (
        "Pure-Blackout/mae", "Pure-Blackout/mse",
        "Recovery-Spike/mae", "Recovery-Spike/mse",
        "Random-Spike/mae", "Random-Spike/mse",
        "Worst-Burst MAE (PB)", "Worst-Burst MAE (Rec)",
        "SF-Clean/mae", "SF-Clean/mse",
        "SF-RecSpike/mae", "SF-RecSpike/mse",
        "SF-Worst/mae", "SF-Worst/mse",
    )

    loaded = {}
    summary_rows = []
    for ds in ("ETTh1", "Weather"):
        for bb in ("patch", "itrans"):
            for label, suffix, has_phase, has_ema in cells:
                mname = f"{bb}_{suffix}"
                loaded[(ds, bb, label)] = {s: _load_trial_arrays(combined[(ds, 96, mname, s)]) for s in SEEDS_3}
                for mkey in metrics_h96:
                    vals = [_extract_view_series(loaded[(ds, bb, label)][s], mkey)[1] for s in SEEDS_3]
                    summary_rows.append({
                        "dataset": ds,
                        "backbone": bb,
                        "cell": label,
                        "model": mname,
                        "has_phase_init": has_phase,
                        "has_ema": has_ema,
                        "metric": mkey,
                        "n_seeds": len(SEEDS_3),
                        "mean": float(np.mean(vals)),
                        "std": float(np.std(vals, ddof=1)),
                        "seed_17": vals[0],
                        "seed_43": vals[1],
                        "seed_89": vals[2],
                    })

    contrasts = (
        ("Full", "Phase-Only", "net_ema_given_phase"),
        ("EMA-Only", "Zero-Anchor", "pure_ema_without_phase"),
        ("Phase-Only", "Zero-Anchor", "pure_phase_without_ema"),
        ("Full", "EMA-Only", "marginal_phase_given_ema"),
        ("Full", "Zero-Anchor", "total_anchor_plus_ema"),
    )
    paired_rows = []
    for ds in ("ETTh1", "Weather"):
        for bb in ("patch", "itrans"):
            for m_lbl, c_lbl, tag in contrasts:
                for mkey in metrics_h96:
                    row = _paired_contrast_row(
                        ds, 96, f"{bb}:{tag}", m_lbl, c_lbl,
                        loaded[(ds, bb, m_lbl)], loaded[(ds, bb, c_lbl)],
                        mkey, mbb_block_len=96,
                    )
                    paired_rows.append(row)

    write_csv(out_dir / "anchor_2x2_summary.csv", summary_rows)
    write_csv(out_dir / "anchor_2x2_paired.csv", paired_rows)
    return summary_rows, paired_rows


def build_table5_complete_outputs(combined, out_dir: Path):
    """Group B: Complete Table 5 long-horizon matrix (PatchTST + iTransformer + baselines) & paired CIs."""
    models = (
        "patch_linear", "patch_first", "patch_hard", "patch_full",
        "itrans_linear", "itrans_first", "itrans_hard", "itrans_full",
        "crib", "timeflies",
    )
    views_long = (
        "Pure-Blackout/mse", "Pure-Blackout/mae",
        "Random-Spike/mse", "Random-Spike/mae",
        "Recovery-Spike/mse", "Recovery-Spike/mae",
        "Worst-Burst MAE (PB)",
    )
    loaded = {}
    summary_rows = []
    for ds in ("ETTh1", "Weather"):
        for h in (192, 336, 720):
            for m in models:
                loaded[(ds, h, m)] = {s: _load_trial_arrays(combined[(ds, h, m, s)]) for s in SEEDS_3}
                for mkey in views_long:
                    vals = [_extract_view_series(loaded[(ds, h, m)][s], mkey)[1] for s in SEEDS_3]
                    summary_rows.append({
                        "dataset": ds,
                        "horizon": h,
                        "model": m,
                        "metric": mkey,
                        "n_seeds": len(SEEDS_3),
                        "mean": float(np.mean(vals)),
                        "std": float(np.std(vals, ddof=1)),
                        "seed_17": vals[0],
                        "seed_43": vals[1],
                        "seed_89": vals[2],
                    })

    paired_specs = (
        ("itrans_full", "itrans_first"),
        ("itrans_full", "itrans_hard"),
        ("itrans_full", "itrans_linear"),
        ("patch_full", "patch_first"),
        ("patch_full", "patch_hard"),
        ("patch_full", "patch_linear"),
        ("itrans_full", "crib"),
        ("itrans_full", "timeflies"),
    )
    paired_rows = []
    for ds in ("ETTh1", "Weather"):
        for h in (192, 336, 720):
            for m_lbl, c_lbl in paired_specs:
                bb = m_lbl.split("_")[0]
                for mkey in views_long:
                    # Note: build_stage45_paired uses block_length=min(horizon, n_windows)
                    paired_rows.append(
                        _paired_contrast_row(
                            ds, h, bb, m_lbl, c_lbl,
                            loaded[(ds, h, m_lbl)], loaded[(ds, h, c_lbl)],
                            mkey, mbb_block_len=h,
                        )
                    )

    write_csv(out_dir / "table5_long_horizon_complete.csv", summary_rows)
    write_csv(out_dir / "table5_long_horizon_paired.csv", paired_rows)
    return summary_rows, paired_rows


def build_ttr_orig_outputs(combined, out_dir: Path):
    """Group C: Vanilla single-head TTR-orig vs Hard-Mask (q=4) vs RW-TTR Full (q=4)."""
    metrics_h96 = (
        "Pure-Blackout/mse", "Pure-Blackout/mae",
        "Random-Spike/mse", "Random-Spike/mae",
        "Recovery-Spike/mse", "Recovery-Spike/mae",
        "Worst-Burst MAE (PB)",
        "SF-Clean/mse", "SF-Clean/mae",
        "SF-RecSpike/mse", "SF-RecSpike/mae",
        "SF-Worst/mse", "SF-Worst/mae",
    )
    loaded = {}
    summary_rows = []
    for ds in ("ETTh1", "Weather"):
        for bb in ("patch", "itrans"):
            for tag, mname in (("TTR-orig (q=1)", f"{bb}_ttr_orig"), ("Hard-Mask (q=4)", f"{bb}_hard"), ("RW-TTR Full (q=4)", f"{bb}_full")):
                loaded[(ds, bb, tag)] = {s: _load_trial_arrays(combined[(ds, 96, mname, s)]) for s in SEEDS_3}
                for mkey in metrics_h96:
                    vals = [_extract_view_series(loaded[(ds, bb, tag)][s], mkey)[1] for s in SEEDS_3]
                    summary_rows.append({
                        "dataset": ds,
                        "backbone": bb,
                        "variant": tag,
                        "model": mname,
                        "metric": mkey,
                        "n_seeds": len(SEEDS_3),
                        "mean": float(np.mean(vals)),
                        "std": float(np.std(vals, ddof=1)),
                        "seed_17": vals[0],
                        "seed_43": vals[1],
                        "seed_89": vals[2],
                    })

    paired_rows = []
    for ds in ("ETTh1", "Weather"):
        for bb in ("patch", "itrans"):
            for m_lbl, c_lbl, desc in (
                ("Hard-Mask (q=4)", "TTR-orig (q=1)", f"{bb}:hard_vs_ttr_orig"),
                ("RW-TTR Full (q=4)", "TTR-orig (q=1)", f"{bb}:full_vs_ttr_orig"),
                ("RW-TTR Full (q=4)", "Hard-Mask (q=4)", f"{bb}:full_vs_hard"),
            ):
                for mkey in metrics_h96:
                    paired_rows.append(
                        _paired_contrast_row(
                            ds, 96, desc, m_lbl, c_lbl,
                            loaded[(ds, bb, m_lbl)], loaded[(ds, bb, c_lbl)],
                            mkey, mbb_block_len=96,
                        )
                    )

    write_csv(out_dir / "ttr_orig_vs_hard_full.csv", summary_rows)
    write_csv(out_dir / "ttr_orig_paired.csv", paired_rows)
    return summary_rows, paired_rows


@torch.no_grad()
def run_itrans_long_horizon_fft(combined, out_dir: Path, device):
    """Exact Parseval 1D FFT residual decomposition for iTrans First vs iTrans Full across H in {96,192,336,720}."""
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

            for model_name in ("itrans_full", "itrans_first"):
                for seed in SEEDS_3:
                    model_dir = combined[(dataset, horizon, model_name, seed)]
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

                        band_mse_vec = (spec_accum / float(total_count)).cpu().numpy()
                        total_mse_time = sq_err_sum / float(total_count * horizon)
                        total_mse_fft = float(band_mse_vec.sum())
                        parseval_diff = abs(total_mse_time - total_mse_fft)
                        if parseval_diff >= 1e-6:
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
                            "parseval_diff": parseval_diff,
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
            print(f"[iTrans FFT] Finished {dataset} H={horizon} in {time.perf_counter() - t0:.1f}s", flush=True)

    idx = {(r["dataset"], int(r["horizon"]), r["model"], r["view"], int(r["seed"])): r for r in trial_rows}
    summary_rows = []
    for ds in ("ETTh1", "Weather"):
        for h in (96, 192, 336, 720):
            for view in ("Pure-Blackout", "Recovery-Spike"):
                full_rows = [idx[(ds, h, "itrans_full", view, s)] for s in SEEDS_3]
                first_rows = [idx[(ds, h, "itrans_first", view, s)] for s in SEEDS_3]
                entry = {
                    "dataset": ds,
                    "horizon": h,
                    "view": view,
                    "n_seeds": len(SEEDS_3),
                    "max_parseval_diff": float(max(r["parseval_diff"] for r in full_rows + first_rows)),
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
                summary_rows.append(entry)

    write_csv(out_dir / "itrans_long_horizon_fft_trials.csv", trial_rows)
    write_csv(out_dir / "itrans_long_horizon_fft.csv", summary_rows)
    return trial_rows, summary_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase2-dir", type=Path, default=DEFAULT_PHASE2_DIR)
    parser.add_argument("--formal-dir", type=Path, default=DEFAULT_FORMAL_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--skip-fft", action="store_true")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    _, _, combined = verify_and_index_all_runs(args.phase2_dir, args.formal_dir)
    build_anchor_2x2_outputs(combined, args.output)
    print("Wrote Anchor 2x2 summary & paired CSVs.", flush=True)
    build_table5_complete_outputs(combined, args.output)
    print("Wrote Table 5 complete & paired CSVs.", flush=True)
    build_ttr_orig_outputs(combined, args.output)
    print("Wrote TTR-orig vs Hard/Full CSVs.", flush=True)
    if not args.skip_fft:
        run_itrans_long_horizon_fft(combined, args.output, device)
        print("Wrote iTrans long-horizon Parseval FFT CSVs.", flush=True)


if __name__ == "__main__":
    main()
