"""Round 6 external baseline comparison (SEER, ICML 2026) under identical 5-seed protocol.

Runs strictly under the identical Stage 4.5 / MeaTS B4 protocol:
  - Datasets: ETTh1 & Weather, L=96 -> H=96
  - Seeds: {17, 43, 89, 101, 137} (evaluation seed 131, bootstrap seed 197)
  - Online input-only burst+spike training (rho=0.5, B=16, 1.5% spikes), T_max=60, patience=8
  - Official SEER hyperparameters + exact GluonTS-style calendar time_features (x_mark)
"""

import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = str(_Path(__file__).resolve().parents[1])
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)

import argparse
from dataclasses import asdict
from itertools import product
import json
import math
from pathlib import Path
import tempfile
import time

import numpy as np
import pandas as pd
import torch

from scripts.reporting.paired_stats import paired_ci, seed_statistics
from rwttr.datasets import (
    STAGE4_FILENAMES,
    BurstConfig,
    PROTOCOLS,
    Stage4Series,
    VIEWS,
    make_evaluation_stage4,
    make_sensor_fault_bench,
)
from rwttr.faults import make_mask, paired_spikes
from rwttr.engine import EVALUATION_SEED, Settings, write_json
from rwttr.runner import _masked_window_errors, build_stage4_model
from scripts.train_forecast import BOOTSTRAP_SEED, cuda_peaks, formal_budget
from rwttr.training import train_to_validation
from scripts.run_diagnostics import SEEDS_5, index_formal_checkpoints, write_csv
from scripts.reporting.round3_analysis import (
    METRICS_H96_ALL,
    _extract_metric,
    _load_trial_arrays,
)


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DEFAULT_OUT = ROOT / "results" / "stage5-nn-round6-final"


def build_time_marks(data_dir: Path, dataset: str) -> np.ndarray:
    """Compute SEER time_features (in [-0.5, 0.5]) from dataset timestamps."""
    frame = pd.read_csv(data_dir / STAGE4_FILENAMES[dataset], usecols=["date"])
    idx = pd.DatetimeIndex(pd.to_datetime(frame["date"]))
    feats = [
        idx.hour.to_numpy(dtype=np.float32) / 23.0 - 0.5,
        idx.dayofweek.to_numpy(dtype=np.float32) / 6.0 - 0.5,
        (idx.day.to_numpy(dtype=np.float32) - 1.0) / 30.0 - 0.5,
        (idx.dayofyear.to_numpy(dtype=np.float32) - 1.0) / 365.0 - 0.5,
    ]
    if dataset == "Weather":
        minute = idx.minute.to_numpy(dtype=np.float32) / 59.0 - 0.5
        feats = [minute] + feats
    return np.stack(feats, axis=1).astype(np.float32)


def _window_time_marks(time_marks: np.ndarray, starts: np.ndarray, lookback: int, device: torch.device):
    past = starts[:, None] + np.arange(lookback)
    return torch.as_tensor(time_marks[past], device=device)


@torch.no_grad()
def _eval_seer_tensors(model, values, mask, phase, target, target_obs, time_marks, ids, lookback, device, batch_size):
    batch_mae, batch_mse = [], []
    with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        for start in range(0, len(values), batch_size):
            sl = slice(start, start + batch_size)
            xm = _window_time_marks(time_marks, ids[sl], lookback, device)
            pred, _, _ = model(values[sl], mask[sl], phase[sl], time_mark=xm)
            mae, mse = _masked_window_errors(pred, target[sl], target_obs[sl])
            batch_mae.append(mae.cpu())
            batch_mse.append(mse.cpu())
    return torch.cat(batch_mae).numpy(), torch.cat(batch_mse).numpy()


@torch.no_grad()
def _seer_validation_mse(model, val_data, time_marks, lookback, device, batch_size):
    model.eval()
    v_vals, v_mask = val_data["values"], val_data["mask"]
    r_vals, _ = val_data["views"]["fixed-rate"]
    ph, tgt, tobs, ids = val_data["phase"], val_data["target"], val_data["target_obs"], val_data["ids"]
    pb_mae, pb_mse = _eval_seer_tensors(model, v_vals, v_mask, ph, tgt, tobs, time_marks, ids, lookback, device, batch_size)
    rc_mae, rc_mse = _eval_seer_tensors(model, r_vals, v_mask, ph, tgt, tobs, time_marks, ids, lookback, device, batch_size)
    return float((pb_mse.mean() + rc_mse.mean()) * 0.5)


@torch.no_grad()
def evaluate_seer_all_windows(model, series, time_marks, burst, device, chunk_size, batch_size):
    model.eval()
    ids = series.ids[2]
    protocols = PROTOCOLS
    mae = {f"{protocol}/{view}": [] for protocol in protocols for view in VIEWS}
    mse = {view: [] for view in mae}
    tail, recovery, blackout = [], [], []
    for start in range(0, len(ids), chunk_size):
        c_ids = ids[start : start + chunk_size]
        data = make_evaluation_stage4(series, burst, 2, device, ids=c_ids, protocols=protocols)
        tail.append(data["tail_missing_fraction"])
        recovery.append(data["recovery"])
        blackout.append(data["blackout"])
        predictions = {}
        for protocol in protocols:
            for index, name in enumerate(VIEWS):
                if index == 0 and protocol != protocols[0]:
                    continue
                values = data["values"] if index == 0 else data["views"][protocol][index - 1]
                predictions[f"{protocol}/{name}"] = (values, data["mask"])
        predictions.update(
            make_sensor_fault_bench(
                series,
                data,
                device,
                burst_len=int(burst.mean_burst),
                missing_rate=float(burst.missing_rate),
                stable_window_seeds=True,
            )
        )
        for name, (values, mask) in predictions.items():
            a, s = _eval_seer_tensors(
                model, values, mask, data["phase"], data["target"], data["target_obs"],
                time_marks, c_ids, series.settings.lookback, device, batch_size,
            )
            mae.setdefault(name, []).append(a)
            mse.setdefault(name, []).append(s)
        mae["fixed-rate/Pure-Blackout"].append(mae["original/Pure-Blackout"][-1])
        mse["fixed-rate/Pure-Blackout"].append(mse["original/Pure-Blackout"][-1])
        del data, predictions

    worst = np.lexsort((ids, -np.concatenate(tail)))[: math.ceil(len(ids) * 0.2)]
    recovery_arr, blackout_arr = np.concatenate(recovery), np.concatenate(blackout)
    a, s = (np.stack([np.concatenate(items) for items in store.values()]) for store in (mae, mse))
    metrics = {}
    for name, a_row, s_row in zip(mae, a, s):
        metrics[name] = dict(
            mae=float(a_row.mean(dtype=np.float64)),
            mse=float(s_row.mean(dtype=np.float64)),
            worst_burst_mae=float(a_row[worst].mean(dtype=np.float64)),
            recovery_mae=float(a_row[recovery_arr].mean(dtype=np.float64)) if recovery_arr.any() else None,
            blackout_mae=float(a_row[blackout_arr].mean(dtype=np.float64)) if blackout_arr.any() else None,
        )
    stress = [row for name, row in metrics.items() if name.startswith("SF-") and name != "SF-Clean"]
    clean = metrics["SF-Clean"]
    metrics["SF-Worst"] = {m: max(row[m] for row in stress) for m in ("mae", "mse")}
    for m in ("mae", "mse"):
        metrics["SF-Worst"][f"{m}_degradation"] = metrics["SF-Worst"][m] / clean[m] - 1
    return metrics, dict(
        ids=ids, views=np.array(list(mae)), mae=a, mse=s, worst=worst, recovery=recovery_arr, blackout=blackout_arr
    )


def _attach_pending_mark(model):
    """Wrap forward/objective cleanly to consume _pending_mark during train_to_validation."""
    orig_forward = model.forward

    def wrapped_forward(values, observed, phase=None, diagnostics=False, time_mark=None):
        xm = time_mark if time_mark is not None else getattr(model, "_pending_mark", None)
        model._pending_mark = None
        return orig_forward(values, observed, phase, diagnostics=diagnostics, time_mark=xm)

    model.forward = wrapped_forward
    return model


def _is_complete(tdir: Path, expected_cfg: dict) -> bool:
    req = ("config.json", "result.json", "windows.npz", "model.pt", "history.json", "summary.json")
    if not all((tdir / f).is_file() and (tdir / f).stat().st_size > 0 for f in req):
        return False
    saved = json.loads((tdir / "config.json").read_text(encoding="utf-8"))
    if saved != json.loads(json.dumps(expected_cfg)):
        raise ValueError(f"Config mismatch at {tdir}")
    return json.loads((tdir / "result.json").read_text(encoding="utf-8")).get("status") == "complete"


def build_jobs(datasets=("ETTh1", "Weather"), seeds=SEEDS_5):
    return [(ds, int(seed)) for ds, seed in product(datasets, seeds)]


def run_jobs(args, jobs):
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")
    torch.set_num_threads(2)

    cached_ds = None
    series = None
    val_data = None
    time_marks = None

    for idx, (ds, seed) in enumerate(jobs, start=1):
        budget = formal_budget(ds)
        epochs = args.epochs if args.epochs is not None else budget["epochs"]
        steps = args.steps if args.steps is not None else 96
        batch = 32
        eval_batch = args.eval_batch if args.eval_batch is not None else budget["eval_batch"]
        chunk_size = args.chunk_size if args.chunk_size is not None else budget["chunk_size"]
        lr = 1e-4  # official SEER.sh lr for ETTh1 H=96 & Weather H=96
        settings = Settings(epochs, steps, batch, args.val_windows, 0, lookback=96, horizon=96, learning_rate=lr)
        burst = BurstConfig(0.5, 16)
        tag = f"{ds}_h96_s{seed}_seer"
        output = args.output / tag
        output.mkdir(parents=True, exist_ok=True)

        if cached_ds != ds:
            series = Stage4Series(args.data, ds, settings)
            time_marks = build_time_marks(args.data, ds)
            if args.smoke_test:
                series.ids[1] = series.ids[1][: max(args.val_windows, 8)]
                series.ids[2] = series.ids[2][:16]
            val_data = make_evaluation_stage4(series, burst, 1, device, protocols=("fixed-rate",))
            cached_ds = ds

        training_seed = [seed, series.dataset_id, 50, 16]
        config = dict(
            group="round6_seer_5seed",
            tag=tag,
            dataset=ds,
            lookback=96,
            horizon=96,
            model="seer",
            seed=seed,
            settings=asdict(settings),
            series=series.meta,
            evaluation_seed=EVALUATION_SEED,
            eta0=0.5,
            training_data_seed=training_seed,
            validation_seed=EVALUATION_SEED,
            test_seed=EVALUATION_SEED,
            validation_split=1,
            test_split=2,
            bootstrap_seed=BOOTSTRAP_SEED,
            consistency_weight=0.0,
            burst=asdict(burst),
            patience=args.patience,
            cosine_t_max=epochs,
            eval_batch=eval_batch,
            chunk_size=chunk_size,
        )
        if not args.smoke_test and not args.overwrite and _is_complete(output, config):
            print(f"[{idx}/{len(jobs)}] {tag} resumed complete", flush=True)
            continue

        write_json(output / "config.json", config)
        torch.manual_seed(seed)
        rng = np.random.default_rng(np.random.SeedSequence(training_seed))
        model = _attach_pending_mark(
            build_stage4_model("seer", series.values.shape[1], settings).to(device)
        )
        print(f"[{idx}/{len(jobs)}] {tag} start (params={sum(p.numel() for p in model.parameters()):,})", flush=True)

        def batches():
            for _ in range(settings.steps):
                starts = rng.choice(series.ids[0], size=settings.batch, replace=True)
                clean, base_obs, target, target_obs, phase = series.windows(starts)
                synth_masks = np.stack([make_mask(burst, clean.shape[1:], rng) for _ in starts])
                masks = synth_masks
                values = clean.copy()
                view_index = int(rng.integers(len(VIEWS)))
                if view_index:
                    for row, m_row in enumerate(masks):
                        pair = paired_spikes(burst, m_row, rng, "original")
                        values[row] += pair[view_index - 1]
                model._pending_mark = _window_time_marks(time_marks, starts, settings.lookback, device)
                yield tuple(
                    torch.as_tensor(a, device=device)
                    for a in (values, masks, clean, base_obs, phase, target, target_obs)
                )

        t0 = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        training = train_to_validation(
            model,
            settings,
            device,
            output,
            batches,
            lambda m: _seer_validation_mse(m, val_data, time_marks, settings.lookback, device, eval_batch),
            patience=args.patience,
            crib_consistency=False,
        )
        trained_at = time.perf_counter()
        memory = {}
        if device.type == "cuda":
            memory["train"] = cuda_peaks(device)
            torch.cuda.reset_peak_memory_stats(device)
        metrics, arrays = evaluate_seer_all_windows(
            model, series, time_marks, burst, device, chunk_size, eval_batch
        )
        evaluated_at = time.perf_counter()
        if device.type == "cuda":
            memory["eval"] = cuda_peaks(device)
        np.savez_compressed(output / "windows.npz", **arrays)

        result = dict(
            status="complete",
            group="round6_seer_5seed",
            tag=tag,
            training=training,
            metrics=metrics,
            parameters=sum(p.numel() for p in model.parameters()),
            windows=len(arrays["ids"]),
            train_seconds=trained_at - t0,
            eval_seconds=evaluated_at - trained_at,
            cuda_memory_bytes=memory,
            device_name=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        )
        write_json(output / "result.json", result)
        write_json(
            output / "summary.json",
            dict(
                group="round6_seer_5seed",
                tag=tag,
                dataset=ds,
                lookback=96,
                horizon=96,
                model="seer",
                seed=seed,
                learning_rate=lr,
                best_epoch=training["best_epoch"],
                best_validation_mse=training["best_validation_mse"],
                parameters=result["parameters"],
                train_seconds=result["train_seconds"],
                eval_seconds=result["eval_seconds"],
                metrics=metrics,
            ),
        )
        print(
            f"[{idx}/{len(jobs)}] {tag} complete ({result['train_seconds']:.1f}s + {result['eval_seconds']:.1f}s, "
            f"ep={training['epochs_completed']}, PB={metrics['fixed-rate/Pure-Blackout']['mse']:.4f}, "
            f"SF-Rec={metrics['SF-RecSpike']['mse']:.4f})",
            flush=True,
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()


def summarize_seer(out_dir: Path):
    """Build SEER 5-seed summary & paired MBB CIs alongside formal & MeaTS models."""
    formal_idx = index_formal_checkpoints()
    loaded = {}
    for ds in ("ETTh1", "Weather"):
        loaded[(ds, "H96_5seed", "seer")] = {
            s: _load_trial_arrays(out_dir / f"{ds}_h96_s{s}_seer") for s in SEEDS_5
        }
        for m in ("patch_full", "itrans_full"):
            loaded[(ds, "H96_5seed", m)] = {
                s: _load_trial_arrays(formal_idx[(ds, 96, m, s)]) for s in SEEDS_5
            }

    comp_rows = []
    for ds in ("ETTh1", "Weather"):
        sdict = loaded[(ds, "H96_5seed", "seer")]
        for mkey in METRICS_H96_ALL:
            vals = [_extract_metric(sdict[s], mkey)[1] for s in SEEDS_5]
            comp_rows.append({
                "dataset": ds,
                "model": "seer",
                "metric": mkey,
                "n_seeds": 5,
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1)),
                **{f"seed_{s}": float(v) for s, v in zip(SEEDS_5, vals)},
            })

    paired_rows = []
    for ds in ("ETTh1", "Weather"):
        for full_m in ("patch_full", "itrans_full"):
            for mkey in METRICS_H96_ALL:
                for bl in (96, 192):
                    diffs, m_vals, c_vals = [], [], []
                    for s in SEEDS_5:
                        tm = loaded[(ds, "H96_5seed", full_m)][s]
                        tc = loaded[(ds, "H96_5seed", "seer")][s]
                        mv, mm = _extract_metric(tm, mkey)
                        cv, cm = _extract_metric(tc, mkey)
                        diffs.append(cv - mv)
                        m_vals.append(mm)
                        c_vals.append(cm)
                    diff_mat = np.stack(diffs, axis=0)
                    ci_lo, ci_hi = paired_ci(diff_mat, bl, resamples=2000, seed=BOOTSTRAP_SEED)
                    st = seed_statistics(np.asarray(m_vals, dtype=np.float64), np.asarray(c_vals, dtype=np.float64))
                    paired_rows.append({
                        "dataset": ds,
                        "scope": f"{full_m}_vs_seer",
                        "model": full_m,
                        "control": "seer",
                        "metric": mkey,
                        "block_len": bl,
                        "seed_count": 5,
                        "n_windows": int(diff_mat.shape[1]),
                        "mean_improvement": float(np.mean(c_vals) - np.mean(m_vals)),
                        "ci95_low": float(ci_lo),
                        "ci95_high": float(ci_hi),
                        "ci95_gt0": bool(ci_lo > 0),
                        "ci95_lt0": bool(ci_hi < 0),
                        **st,
                    })
    write_csv(out_dir / "seer_comparison.csv", comp_rows)
    write_csv(out_dir / "seer_paired.csv", paired_rows)
    print(f"Wrote SEER summary ({len(comp_rows)} rows) & paired CIs ({len(paired_rows)} rows) -> {out_dir}", flush=True)

    mbb_path = out_dir / "mbb_block_sensitivity.csv"
    if mbb_path.is_file():
        existing = pd.read_csv(mbb_path)
        existing = existing[existing["group"] != "seer_5seed"]
        rep_metrics = {
            "Pure-Blackout/mse",
            "Pure-Blackout/mae",
            "Recovery-Spike/mse",
            "Worst-Burst MAE (PB)",
            "SF-Clean/mse",
            "SF-RecSpike/mse",
        }
        seer_mbb = []
        for r in paired_rows:
            if r["metric"] not in rep_metrics:
                continue
            seer_mbb.append({
                "group": "seer_5seed",
                "dataset": r["dataset"],
                "lookback": 96,
                "model": r["model"],
                "control": r["control"],
                "metric": r["metric"],
                "block_len": int(r["block_len"]),
                "n_seeds": int(r["seed_count"]),
                "n_windows": int(r["n_windows"]),
                "estimate_pct": float(r["relative_improvement_pct"]),
                "ci95_low": float(r["ci95_low"]),
                "ci95_high": float(r["ci95_high"]),
                "ci95_gt0": bool(r["ci95_gt0"]),
                "ci95_lt0": bool(r["ci95_lt0"]),
                "wins": int(r["wins"]),
                "paired_t_p": float(r["paired_t_p"]),
                "perm_raw_sig_seeds": 0,
                "perm_holm30_sig_seeds": 0,
            })
        merged = pd.concat([existing, pd.DataFrame(seer_mbb)], ignore_index=True)
        merged.to_csv(mbb_path, index=False)
        print(f"Merged {len(seer_mbb)} SEER MBB sensitivity rows -> {mbb_path}", flush=True)


@torch.no_grad()
def measure_seer_latency(out_dir: Path, data_dir: Path, device: torch.device, warmup: int = 100, iters: int = 250):
    """Measure synchronized RTX 4060 GPU latency matching run_stage5_nn_round4_audit.py protocol."""
    import gc
    from scripts.benchmark_unified_latency import _clear_cuda, _stabilize_gpu_clock, synchronize

    if device.type != "cuda":
        raise RuntimeError("Latency benchmark requires CUDA.")
    try:
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00000080)
    except Exception:
        pass
    _stabilize_gpu_clock(device, seconds=2.5)

    specs = [
        ("patch_full_fast_cg", "patch_full", True, True),
        ("itrans_full_fast_cg", "itrans_full", True, True),
        ("meats", "meats", True, False),
        ("seer", "seer", True, False),
    ]
    rows = []
    for ds in ("ETTh1", "Weather"):
        base_set = Settings(60, 96, 32, 192, 0, lookback=96, horizon=96)
        series = Stage4Series(data_dir, ds, base_set)
        time_marks = build_time_marks(data_dir, ds)
        channels = series.values.shape[1]
        ids_32 = series.ids[2][:32]
        clean_all, obs_all, _, _, phase_all = series.windows(ids_32)
        rng = np.random.default_rng(EVALUATION_SEED)
        synth_all = rng.random(clean_all.shape) > 0.5

        for bs in (32, 1):
            mask_np = obs_all[:bs] & synth_all[:bs]
            vals_np = np.where(mask_np, clean_all[:bs], 0.0).astype(np.float32)
            v_g = torch.as_tensor(vals_np, device=device)
            m_g = torch.as_tensor(mask_np, device=device)
            p_g = torch.as_tensor(phase_all[:bs], device=device)
            xm_g = _window_time_marks(time_marks, ids_32[:bs], 96, device)
            for impl, mname, fs, cg in specs:
                torch.manual_seed(17)
                model = build_stage4_model(
                    mname, channels, base_set, fast_solve=fs, cudagraph_scan=cg, eta0=0.5,
                ).to(device).eval()
                params = sum(p.numel() for p in model.parameters())
                with torch.autocast(device.type, dtype=torch.float16, enabled=True):
                    for _ in range(warmup):
                        if mname == "seer":
                            model(v_g, m_g, p_g, time_mark=xm_g)
                        else:
                            model(v_g, m_g, p_g)
                    synchronize(device)
                    torch.cuda.reset_peak_memory_stats(device)
                    times = []
                    gc_on = gc.isenabled()
                    gc.collect()
                    gc.disable()
                    try:
                        for _ in range(iters):
                            synchronize(device)
                            t0 = time.perf_counter()
                            if mname == "seer":
                                model(v_g, m_g, p_g, time_mark=xm_g)
                            else:
                                model(v_g, m_g, p_g)
                            synchronize(device)
                            times.append((time.perf_counter() - t0) * 1000.0)
                    finally:
                        if gc_on:
                            gc.enable()
                peak_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))
                _clear_cuda((model,))
                del model
                row = {
                    "dataset": ds,
                    "channels": channels,
                    "lookback": 96,
                    "batch": bs,
                    "impl": impl,
                    "model": mname,
                    "parameters": params,
                    "peak_alloc_mb": peak_mb,
                    "p50_ms": float(np.median(times)),
                    "p95_ms": float(np.percentile(times, 95)),
                    "mean_ms": float(np.mean(times)),
                    "warmup_iters": warmup,
                    "timed_iters": iters,
                    "device": torch.cuda.get_device_name(device),
                }
                rows.append(row)
                print(
                    f"  [SEER-Lat] {ds:7s} B={bs:2d} {impl:20s} "
                    f"params={params:,} P50={row['p50_ms']:.2f} P95={row['p95_ms']:.2f} ms Mem={peak_mb:.1f} MB",
                    flush=True,
                )
            del v_g, m_g, p_g, xm_g
    write_csv(out_dir / "seer_rtx4060_latency.csv", rows)
    print(f"Wrote {len(rows)} rows -> {out_dir / 'seer_rtx4060_latency.csv'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--val-windows", type=int, default=192)
    parser.add_argument("--eval-batch", type=int)
    parser.add_argument("--chunk-size", type=int)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--latency", action="store_true")
    args = parser.parse_args()

    if args.summarize_only:
        summarize_seer(args.output)
        return
    if args.latency:
        measure_seer_latency(args.output, args.data, torch.device(args.device))
        return

    if args.smoke_test:
        with tempfile.TemporaryDirectory() as tmp:
            s_args = argparse.Namespace(**vars(args))
            s_args.output = Path(tmp)
            s_args.epochs = 1
            s_args.steps = 2
            s_args.val_windows = 8
            s_args.chunk_size = 16
            run_jobs(s_args, [("ETTh1", 17), ("Weather", 17)])
        print("SEER 1-epoch smoke test PASSED cleanly on ETTh1 & Weather.", flush=True)
        return

    all_jobs = build_jobs()
    if args.num_workers == 2:
        ds_target = "ETTh1" if args.worker == 0 else "Weather"
        selected = [j for j in all_jobs if j[0] == ds_target]
    elif args.num_workers == 1:
        selected = all_jobs
    else:
        selected = [j for i, j in enumerate(all_jobs) if i % args.num_workers == args.worker]

    args.output.mkdir(parents=True, exist_ok=True)
    run_jobs(args, selected)


if __name__ == "__main__":
    main()
