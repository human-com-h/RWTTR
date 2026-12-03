"""Latency benchmark and post-recovery verification/analysis for Round 3 Step 2 (113 runs)."""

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
from rwttr.datasets import BurstConfig, Stage4Series, make_evaluation_stage4
from rwttr.engine import EVALUATION_SEED, Settings, synchronize
from rwttr.runner import _masked_window_errors, build_stage4_model
from scripts.train_forecast import BOOTSTRAP_SEED
from scripts.run_diagnostics import index_formal_checkpoints, load_formal_model, write_csv
from scripts.train_nn_round3_controls import build_step2_matrix
from scripts.reporting.validate_runs import validate_fixed_budget


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STEP2_DIR = ROOT / "results" / "stage5-nn-round3-step2"
DEFAULT_FORMAL_DIR = ROOT / "results" / "stage45-formal"
DEFAULT_PHASE2_DIR = ROOT / "results" / "stage5-nn-revision-phase2"
SEEDS_3 = (17, 43, 89)
SEEDS_5 = (17, 43, 89, 101, 137)

LATENCY_MODELS = (
    "patch_full",
    "patch_kalman_static",
    "patch_kalman_dyn",
    "patch_learnable_beta",
    "patch_full_first_valid",
    "itrans_full",
    "itrans_kalman_static",
    "itrans_kalman_dyn",
    "itrans_learnable_beta",
    "itrans_full_first_valid",
    "meats",
)

METRICS_H96_ALL = (
    "Pure-Blackout/mae", "Pure-Blackout/mse",
    "Recovery-Spike/mae", "Recovery-Spike/mse",
    "Random-Spike/mae", "Random-Spike/mse",
    "Worst-Burst MAE (PB)", "Worst-Burst MAE (Rec)",
    "SF-Clean/mae", "SF-Clean/mse",
    "SF-RecSpike/mae", "SF-RecSpike/mse",
    "SF-Worst/mae", "SF-Worst/mse",
)


@torch.no_grad()
def run_latency_benchmark(out_dir: Path, device: torch.device, warmup=10, iters=50, update_models=None):
    """Measure P50/P95 GPU latency and peak memory for Kalman priors, First-Valid, and MeaTS."""
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "round3_step2_latency.csv"
    settings = Settings(60, 96, 32, 192, 0)
    update_set = set(update_models) if update_models else None

    existing_rows = []
    existing_refs = {}
    if update_set is not None:
        if not out_path.is_file():
            raise FileNotFoundError(f"Cannot update models incrementally; missing {out_path}")
        with out_path.open("r", encoding="utf-8", newline="") as handle:
            existing_rows = list(csv.DictReader(handle))
        for r in existing_rows:
            if r["model"] in {"patch_full", "itrans_full"}:
                existing_refs[(r["dataset"], int(r["batch"]), r["model"])] = float(r["p50_ms"])

    target_models = [m for m in LATENCY_MODELS if update_set is None or m in update_set]
    measured = {}

    for ds in ("ETTh1", "Weather"):
        series = Stage4Series(ROOT / "data", ds, settings)
        channels = series.values.shape[1]
        ids_all = series.ids[2][:32]
        clean_all, obs_all, _, _, phase_all = series.windows(ids_all)
        rng = np.random.default_rng(EVALUATION_SEED)
        synth_all = rng.random(clean_all.shape) > 0.5

        for batch in (32, 1):
            mask = torch.as_tensor(obs_all[:batch] & synth_all[:batch], device=device)
            vals = torch.as_tensor(np.where(mask.cpu().numpy(), clean_all[:batch], 0.0), device=device)
            ph = torch.as_tensor(phase_all[:batch], device=device)

            refs = {}
            for mname in target_models:
                torch.manual_seed(17)
                model = build_stage4_model(
                    mname, channels, settings, fast_solve=True, cudagraph_scan=(mname != "meats")
                ).to(device).eval()
                params = sum(p.numel() for p in model.parameters())
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                    for _ in range(warmup):
                        model(vals, mask, ph)
                    synchronize(device)
                    times = []
                    for _ in range(iters):
                        synchronize(device)
                        t0 = time.perf_counter()
                        model(vals, mask, ph)
                        synchronize(device)
                        times.append((time.perf_counter() - t0) * 1000.0)
                peak_mb = (
                    float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))
                    if device.type == "cuda"
                    else 0.0
                )
                p50 = float(np.median(times))
                p95 = float(np.percentile(times, 95))
                if mname in {"patch_full", "itrans_full"}:
                    refs[mname] = p50
                ref_key = "itrans_full" if mname.startswith("itrans") or mname == "meats" else "patch_full"
                ref_p50 = refs.get(ref_key) if ref_key in refs else existing_refs.get((ds, batch, ref_key), p50)
                measured[(ds, batch, mname)] = {
                    "dataset": ds,
                    "channels": channels,
                    "batch": batch,
                    "model": mname,
                    "parameters": params,
                    "peak_alloc_mb": peak_mb,
                    "p50_ms": p50,
                    "p95_ms": p95,
                    "mean_ms": float(np.mean(times)),
                    "ratio_vs_ref_p50": p50 / max(ref_p50, 1e-9),
                    "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
                }
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    if update_set is not None:
        rows = []
        seen = set()
        for r in existing_rows:
            key = (r["dataset"], int(r["batch"]), r["model"])
            rows.append(measured[key] if key in measured else r)
            seen.add(key)
        for key, row in measured.items():
            if key not in seen:
                rows.append(row)
    else:
        rows = list(measured.values())

    write_csv(out_path, rows)
    print(f"Wrote Step 2 latency benchmark ({len(rows)} rows) -> {out_path}", flush=True)
    return rows


def verify_step2_runs(step2_dir: Path):
    """Strictly verify all 113 Step 2 runs (artifacts, budget, finite weights, windows.npz parity)."""
    jobs = build_step2_matrix()
    step2_index = {}
    for job in jobs:
        tdir = step2_dir / job.tag
        for fname in ("config.json", "result.json", "windows.npz", "model.pt", "history.json", "summary.json"):
            if not (tdir / fname).is_file():
                raise FileNotFoundError(f"Missing {fname} in {tdir}")
        res = json.loads((tdir / "result.json").read_text(encoding="utf-8"))
        cfg = json.loads((tdir / "config.json").read_text(encoding="utf-8"))
        if res.get("status") != "complete":
            raise RuntimeError(f"Incomplete Step 2 trial {job.tag}: status={res.get('status')}")
        if (cfg["dataset"], int(cfg["lookback"]), int(cfg["horizon"]), cfg["model"], int(cfg["seed"])) != (
            job.dataset, job.lookback, job.horizon, job.model, job.seed
        ):
            raise ValueError(f"Metadata mismatch in {tdir}")
        if (int(cfg["evaluation_seed"]), int(cfg["bootstrap_seed"]), float(cfg["eta0"])) != (131, BOOTSTRAP_SEED, 0.5):
            raise ValueError(f"Seed/eta0 mismatch in {tdir}")
        validate_fixed_budget(tdir, res, cfg)

        state = torch.load(tdir / "model.pt", map_location="cpu", weights_only=True)
        for pname, tensor in state.items():
            if not torch.isfinite(tensor).all():
                raise FloatingPointError(f"Nonfinite param {pname} in {tdir / 'model.pt'}")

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
                    raise ValueError(f"Invalid {met} in {tdir}")
                saved = [res["metrics"][str(v)][met] for v in views]
                if not np.allclose(vals.mean(axis=1, dtype=np.float64), saved, rtol=0.0, atol=1e-12):
                    raise ValueError(f"Raw windows.npz {met} disagrees with result.json in {tdir}")
        step2_index[job.tag] = (job, tdir)

    print(f"Verified 113/113 Step 2 runs (fixed budget, finite weights, exact windows.npz parity).", flush=True)
    return step2_index


def _load_trial_arrays(trial_dir: Path):
    res = json.loads((trial_dir / "result.json").read_text(encoding="utf-8"))
    with np.load(trial_dir / "windows.npz") as arr:
        return {
            "ids": arr["ids"].copy(),
            "views": [str(v) for v in arr["views"]],
            "mae": arr["mae"].astype(np.float64),
            "mse": arr["mse"].astype(np.float64),
            "worst": arr["worst"].copy(),
            "metrics": res["metrics"],
            "result": res,
        }


def _extract_metric(trial_data, metric_key):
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


def _paired_contrast(dataset, scope, model_label, ctrl_label, model_trials, ctrl_trials, seeds, metric_key, mbb_block_len=96):
    diffs, m_means, c_means = [], [], []
    ref_ids = ref_worst = None
    for s in seeds:
        tm, tc = model_trials[s], ctrl_trials[s]
        if not np.array_equal(tm["ids"], tc["ids"]) or not np.array_equal(tm["views"], tc["views"]):
            raise ValueError(f"Window mismatch for {dataset} {model_label} vs {ctrl_label} s{s}")
        if ref_ids is None:
            ref_ids, ref_worst = tm["ids"], tm["worst"]
        elif not np.array_equal(ref_ids, tm["ids"]) or not np.array_equal(ref_worst, tm["worst"]):
            raise ValueError(f"Seed mismatch in {dataset}")
        m_vec, m_val = _extract_metric(tm, metric_key)
        c_vec, c_val = _extract_metric(tc, metric_key)
        diffs.append(c_vec - m_vec)
        m_means.append(m_val)
        c_means.append(c_val)
    diff_mat = np.stack(diffs, axis=0)
    m_arr, c_arr = np.asarray(m_means, dtype=np.float64), np.asarray(c_means, dtype=np.float64)
    ci_low, ci_high = paired_ci(diff_mat, mbb_block_len, resamples=2000, seed=BOOTSTRAP_SEED)
    stats = seed_statistics(m_arr, c_arr)
    return {
        "dataset": dataset,
        "scope": scope,
        "model": model_label,
        "control": ctrl_label,
        "metric": metric_key,
        "seed_count": len(seeds),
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


def _summarize_model_seeds(loaded_map, seeds, extra_fn=None):
    rows = []
    for key, seed_dict in loaded_map.items():
        base = dict(zip(("dataset", "scope", "model"), key)) if len(key) == 3 else key
        extra = extra_fn(seed_dict) if extra_fn else {}
        for mkey in METRICS_H96_ALL:
            vals = [_extract_metric(seed_dict[s], mkey)[1] for s in seeds]
            row = {
                **base,
                "metric": mkey,
                "n_seeds": len(seeds),
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1)),
                **extra,
            }
            for s, v in zip(seeds, vals):
                row[f"seed_{s}"] = float(v)
            rows.append(row)
    return rows


def build_group_b1_electricity(formal_idx, step2_idx, out_dir: Path):
    """Group B1: Complete 5-seed Electricity comparison including updated dlinear & crest_ralw."""
    models_5 = (
        "patch_linear", "patch_first", "patch_hard", "patch_full",
        "itrans_linear", "itrans_first", "itrans_hard", "itrans_full",
        "dlinear", "crib", "timeflies", "crest_ralw",
    )
    loaded = {}
    for m in models_5:
        seeds_dict = {}
        for s in SEEDS_5:
            tag = f"Electricity_h96_s{s}_{m}"
            tdir = step2_idx[tag][1] if tag in step2_idx else formal_idx[("Electricity", 96, m, s)]
            seeds_dict[s] = _load_trial_arrays(tdir)
        loaded[("Electricity", "H96_5seed", m)] = seeds_dict

    summary_rows = _summarize_model_seeds(loaded, SEEDS_5)
    paired_rows = []
    for full_m in ("patch_full", "itrans_full"):
        for ctrl in ("dlinear", "crest_ralw", "crib", "timeflies"):
            for mkey in METRICS_H96_ALL:
                paired_rows.append(
                    _paired_contrast(
                        "Electricity", f"{full_m}_vs_{ctrl}", full_m, ctrl,
                        loaded[("Electricity", "H96_5seed", full_m)],
                        loaded[("Electricity", "H96_5seed", ctrl)],
                        SEEDS_5, mkey,
                    )
                )
    write_csv(out_dir / "electricity_5seed_updated.csv", summary_rows)
    write_csv(out_dir / "electricity_5seed_paired.csv", paired_rows)


def build_group_b2_kalman(formal_idx, phase2_dir: Path, step2_idx, out_dir: Path):
    """Group B2: 5-way prior update comparison + learned beta* & Q stats."""
    specs = (
        ("Phase-Only", "ablate_phase_only", "phase2"),
        ("Full(EMA=0.25)", "full", "formal"),
        ("Learnable-Beta", "learnable_beta", "step2"),
        ("Kalman-Static", "kalman_static", "step2"),
        ("Kalman-Dyn", "kalman_dyn", "step2"),
    )
    loaded = {}
    prior_meta = {}
    for ds in ("ETTh1", "Weather"):
        for bb in ("patch", "itrans"):
            for lbl, suf, src in specs:
                mname = f"{bb}_{suf}"
                sdict = {}
                betas, q_means = [], []
                for s in SEEDS_3:
                    tag = f"{ds}_h96_s{s}_{mname}"
                    if src == "formal":
                        tdir = formal_idx[(ds, 96, mname, s)]
                    elif src == "phase2":
                        tdir = phase2_dir / tag
                    else:
                        tdir = step2_idx[tag][1]
                    arr = _load_trial_arrays(tdir)
                    sdict[s] = arr
                    lp = arr["result"].get("learned_prior_params") or {}
                    if "beta_star" in lp:
                        betas.append(float(lp["beta_star"]))
                    if "q_mean" in lp:
                        q_means.append(float(lp["q_mean"]))
                loaded[(ds, bb, lbl)] = sdict
                prior_meta[(ds, bb, lbl)] = {
                    "beta_star_mean": float(np.mean(betas)) if betas else (0.0 if lbl == "Phase-Only" else (0.25 if lbl == "Full(EMA=0.25)" else np.nan)),
                    "beta_star_std": float(np.std(betas, ddof=1)) if len(betas) > 1 else np.nan,
                    "q_mean_across_seeds": float(np.mean(q_means)) if q_means else np.nan,
                }

    summary_rows = []
    for key, sdict in loaded.items():
        ds, bb, lbl = key
        meta = prior_meta[key]
        for mkey in METRICS_H96_ALL:
            vals = [_extract_metric(sdict[s], mkey)[1] for s in SEEDS_3]
            summary_rows.append({
                "dataset": ds,
                "backbone": bb,
                "prior_variant": lbl,
                "metric": mkey,
                "n_seeds": 3,
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1)),
                "seed_17": vals[0],
                "seed_43": vals[1],
                "seed_89": vals[2],
                "beta_star_mean": "" if not np.isfinite(meta["beta_star_mean"]) else meta["beta_star_mean"],
                "beta_star_std": "" if not np.isfinite(meta["beta_star_std"]) else meta["beta_star_std"],
                "q_mean": "" if not np.isfinite(meta["q_mean_across_seeds"]) else meta["q_mean_across_seeds"],
            })

    paired_rows = []
    pairs = (
        ("Full(EMA=0.25)", "Phase-Only"),
        ("Learnable-Beta", "Full(EMA=0.25)"),
        ("Kalman-Static", "Full(EMA=0.25)"),
        ("Kalman-Dyn", "Full(EMA=0.25)"),
        ("Kalman-Dyn", "Kalman-Static"),
    )
    for ds in ("ETTh1", "Weather"):
        for bb in ("patch", "itrans"):
            for m_lbl, c_lbl in pairs:
                for mkey in METRICS_H96_ALL:
                    paired_rows.append(
                        _paired_contrast(
                            ds, f"{bb}:{m_lbl}_vs_{c_lbl}", m_lbl, c_lbl,
                            loaded[(ds, bb, m_lbl)], loaded[(ds, bb, c_lbl)],
                            SEEDS_3, mkey,
                        )
                    )
    write_csv(out_dir / "kalman_prior_comparison.csv", summary_rows)
    write_csv(out_dir / "kalman_prior_paired.csv", paired_rows)


def build_group_b3_indist(step2_idx, out_dir: Path):
    """Group B3: Extreme in-distribution 60-epoch retrain summary & paired CIs."""
    models = ("patch_full", "patch_linear", "patch_hard", "itrans_full", "itrans_linear", "timeflies")
    loaded = {}
    for rho, blen in ((0.2, 4), (0.8, 32)):
        rtag = f"r{int(round(rho * 100))}_B{blen}"
        for m in models:
            loaded[("ETTh1", rtag, m)] = {
                s: _load_trial_arrays(step2_idx[f"ETTh1_{rtag}_h96_s{s}_{m}"][1]) for s in SEEDS_3
            }

    summary_rows = _summarize_model_seeds(loaded, SEEDS_3)
    paired_rows = []
    contrasts = (
        ("patch_full", "patch_linear"),
        ("patch_full", "patch_hard"),
        ("patch_full", "timeflies"),
        ("itrans_full", "itrans_linear"),
        ("itrans_full", "timeflies"),
    )
    for rtag in ("r20_B4", "r80_B32"):
        for m_lbl, c_lbl in contrasts:
            for mkey in METRICS_H96_ALL:
                paired_rows.append(
                    _paired_contrast(
                        "ETTh1", f"{rtag}:{m_lbl}_vs_{c_lbl}", m_lbl, c_lbl,
                        loaded[("ETTh1", rtag, m_lbl)], loaded[("ETTh1", rtag, c_lbl)],
                        SEEDS_3, mkey,
                    )
                )
    write_csv(out_dir / "indist_extreme_regimes.csv", summary_rows)
    write_csv(out_dir / "indist_extreme_regimes_paired.csv", paired_rows)


def build_group_b4_meats(formal_idx, step2_idx, out_dir: Path):
    """Group B4: MeaTS (IEEE TII 2026) 5-seed benchmark on ETTh1 & Weather."""
    models = ("patch_full", "itrans_full", "crib", "timeflies", "crest_ralw", "meats")
    loaded = {}
    for ds in ("ETTh1", "Weather"):
        for m in models:
            loaded[(ds, "H96_5seed", m)] = {
                s: _load_trial_arrays(
                    step2_idx[f"{ds}_h96_s{s}_{m}"][1] if m == "meats" else formal_idx[(ds, 96, m, s)]
                )
                for s in SEEDS_5
            }
    summary_rows = _summarize_model_seeds(loaded, SEEDS_5)
    paired_rows = []
    for ds in ("ETTh1", "Weather"):
        for full_m in ("patch_full", "itrans_full"):
            for mkey in METRICS_H96_ALL:
                paired_rows.append(
                    _paired_contrast(
                        ds, f"{full_m}_vs_meats", full_m, "meats",
                        loaded[(ds, "H96_5seed", full_m)],
                        loaded[(ds, "H96_5seed", "meats")],
                        SEEDS_5, mkey,
                    )
                )
    write_csv(out_dir / "meats_comparison.csv", summary_rows)
    write_csv(out_dir / "meats_paired.csv", paired_rows)


@torch.no_grad()
def _probe_t0_spike_trained(model_dir: Path, dataset: str, device: torch.device):
    """Evaluate t=0 +4sigma spike probe on converged trained Zero-Init vs First-Valid checkpoints."""
    settings = Settings(60, 96, 32, 192, 0)
    series = Stage4Series(ROOT / "data", dataset, settings)
    channels = series.values.shape[1]
    ev = make_evaluation_stage4(series, BurstConfig(0.5, 16), 2, device, ids=series.ids[2][:256], protocols=("fixed-rate",))
    clean_vals = ev["clean_full"]
    obs_clean = ev["base_obs"]
    target = ev["target"]
    target_obs = ev["target_obs"]
    phase = ev["phase"]

    spiked_vals = clean_vals.clone()
    spiked_vals[:, 0, :] = spiked_vals[:, 0, :] + 4.0

    model, _, _ = load_formal_model(model_dir, channels, device)
    model.eval()
    _, w_sp, _, _ = model.tokenizer.gate(spiked_vals, obs_clean)
    with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        pred_c, _, _ = model(clean_vals, obs_clean, phase)
        pred_s, _, _ = model(spiked_vals, obs_clean, phase)
    _, mse_c = _masked_window_errors(pred_c, target, target_obs)
    _, mse_s = _masked_window_errors(pred_s, target, target_obs)
    mc = float(mse_c.mean().item())
    ms = float(mse_s.mean().item())
    return {
        "probe_t0_w_mean": float(w_sp[:, 0, :].mean().item()),
        "probe_clean_mse_256": mc,
        "probe_t0_4sigma_mse_256": ms,
        "probe_t0_4sigma_ratio": ms / max(mc, 1e-12),
    }


def build_group_b5a_first_valid(formal_idx, step2_idx, device: torch.device, out_dir: Path):
    """Group B5a: Retrained First-Valid vs Zero-Init formal across all views + t=0 +4sigma spike probe."""
    loaded = {}
    probe_meta = {}
    for ds in ("ETTh1", "Weather"):
        for bb in ("patch", "itrans"):
            for lbl, mname, src in (
                ("Zero-Init", f"{bb}_full", "formal"),
                ("First-Valid-Retrain", f"{bb}_full_first_valid", "step2"),
            ):
                sdict = {}
                probes = []
                for s in SEEDS_3:
                    tdir = formal_idx[(ds, 96, mname, s)] if src == "formal" else step2_idx[f"{ds}_h96_s{s}_{mname}"][1]
                    sdict[s] = _load_trial_arrays(tdir)
                    probes.append(_probe_t0_spike_trained(tdir, ds, device))
                loaded[(ds, bb, lbl)] = sdict
                probe_meta[(ds, bb, lbl)] = {
                    k: float(np.mean([p[k] for p in probes])) for k in probes[0]
                }

    summary_rows = []
    for (ds, bb, lbl), sdict in loaded.items():
        pmeta = probe_meta[(ds, bb, lbl)]
        for mkey in METRICS_H96_ALL:
            vals = [_extract_metric(sdict[s], mkey)[1] for s in SEEDS_3]
            summary_rows.append({
                "dataset": ds,
                "backbone": bb,
                "init_variant": lbl,
                "metric": mkey,
                "n_seeds": 3,
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1)),
                "seed_17": vals[0],
                "seed_43": vals[1],
                "seed_89": vals[2],
                **pmeta,
            })

    paired_rows = []
    for ds in ("ETTh1", "Weather"):
        for bb in ("patch", "itrans"):
            for mkey in METRICS_H96_ALL:
                paired_rows.append(
                    _paired_contrast(
                        ds, f"{bb}:FirstValidRetrain_vs_ZeroInit", "First-Valid-Retrain", "Zero-Init",
                        loaded[(ds, bb, "First-Valid-Retrain")],
                        loaded[(ds, bb, "Zero-Init")],
                        SEEDS_3, mkey,
                    )
                )
    write_csv(out_dir / "first_valid_retrain_comparison.csv", summary_rows)
    write_csv(out_dir / "first_valid_retrain_paired.csv", paired_rows)


def build_group_b5b_lookback192(step2_idx, out_dir: Path):
    """Group B5b: ETTh1 L=192, H=96 scaling benchmark across 5 core variants."""
    models = ("patch_full", "patch_linear", "patch_hard", "itrans_full", "itrans_linear")
    loaded = {}
    for m in models:
        loaded[("ETTh1", "L192_H96", m)] = {
            s: _load_trial_arrays(step2_idx[f"ETTh1_L192_h96_s{s}_{m}"][1]) for s in SEEDS_3
        }
    summary_rows = _summarize_model_seeds(loaded, SEEDS_3)
    paired_rows = []
    for m_lbl, c_lbl in (
        ("patch_full", "patch_linear"),
        ("patch_full", "patch_hard"),
        ("itrans_full", "itrans_linear"),
        ("itrans_full", "patch_full"),
    ):
        for mkey in METRICS_H96_ALL:
            paired_rows.append(
                _paired_contrast(
                    "ETTh1", f"L192:{m_lbl}_vs_{c_lbl}", m_lbl, c_lbl,
                    loaded[("ETTh1", "L192_H96", m_lbl)],
                    loaded[("ETTh1", "L192_H96", c_lbl)],
                    SEEDS_3, mkey,
                )
            )
    write_csv(out_dir / "lookback_l192_comparison.csv", summary_rows)
    write_csv(out_dir / "lookback_l192_paired.csv", paired_rows)


def verify_all_csvs(out_dir: Path):
    """Verify every generated CSV has non-zero rows and zero NaN/Inf values."""
    csv_files = sorted(out_dir.glob("*.csv"))
    for p in csv_files:
        with p.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            raise RuntimeError(f"Empty CSV {p}")
        for r_idx, row in enumerate(rows):
            for k, val in row.items():
                if isinstance(val, str) and val.lower() in {"nan", "inf", "-inf"}:
                    raise ValueError(f"NaN/Inf string found in {p.name} row {r_idx} col {k}")
        print(f"  [OK] {p.name}: {len(rows)} rows", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step2-dir", type=Path, default=DEFAULT_STEP2_DIR)
    parser.add_argument("--phase2-dir", type=Path, default=DEFAULT_PHASE2_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_STEP2_DIR)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--latency-only", action="store_true")
    parser.add_argument("--skip-latency", action="store_true")
    parser.add_argument("--update-latency-models", nargs="+", default=None)
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    args.output.mkdir(parents=True, exist_ok=True)

    if not args.skip_latency:
        run_latency_benchmark(args.output, device, update_models=args.update_latency_models)
    if args.latency_only:
        verify_all_csvs(args.output)
        return

    step2_idx = verify_step2_runs(args.step2_dir)
    formal_idx = index_formal_checkpoints()
    build_group_b1_electricity(formal_idx, step2_idx, args.output)
    build_group_b2_kalman(formal_idx, args.phase2_dir, step2_idx, args.output)
    build_group_b3_indist(step2_idx, args.output)
    build_group_b4_meats(formal_idx, step2_idx, args.output)
    build_group_b5a_first_valid(formal_idx, step2_idx, device, args.output)
    build_group_b5b_lookback192(step2_idx, args.output)
    verify_all_csvs(args.output)
    print("All Round 3 Step 2 analyses verified and written.", flush=True)


if __name__ == "__main__":
    main()
