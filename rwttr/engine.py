"""Run paired ETTh1/Weather Pilot trials and aggregate the completed runs."""

import argparse
from dataclasses import asdict, dataclass
import hashlib
import itertools
import json
import math
from pathlib import Path
import time
import traceback

import numpy as np
import pandas as pd
import torch

from rwttr.faults import (
    BurstConfig, LEGACY_VIEW_NAMES, PROTOCOLS, VIEWS, evaluation_draw, make_mask, paired_spikes,
    recovery_mask,
)
from rwttr.models import ForecastModel, VARIANTS


DATASETS = ("ETTh1", "Weather")
TRAIN_SEEDS = (17, 43, 89)
EVALUATION_SEED = 131
FILENAMES = {"ETTh1": "ETTh1.csv", "Weather": "weather.csv"}
SOURCE_URLS = {
    "ETTh1": "https://github.com/zhouhaoyi/ETDataset/blob/main/ETT-small/ETTh1.csv",
    "Weather": "https://github.com/wayne155/multivariate_timeseries_datasets/blob/main/weather.zip",
}


@dataclass(frozen=True)
class Settings:
    epochs: int
    steps: int
    batch: int
    val_windows: int
    test_windows: int
    lookback: int = 96
    horizon: int = 96
    patch: int = 16
    width: int = 128
    target_heads: int = 4
    encoder_layers: int = 2
    learning_rate: float = 0.0005
    dropout: float = 0.1
    weight_decay: float = 0.01
    missing_floor: float = 0.0


class DeadlineExceeded(Exception):
    pass


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def check_deadline(deadline):
    if time.monotonic() >= deadline:
        raise DeadlineExceeded("Pilot wall-clock budget expired.")


class Series:
    def __init__(self, root, dataset, settings):
        self.dataset_id = DATASETS.index(dataset) + 1
        self.settings = settings
        path = root / FILENAMES[dataset]
        frame = pd.read_csv(path)
        dates = pd.to_datetime(frame.pop("date"))
        if not dates.is_monotonic_increasing or dates.isna().any():
            raise ValueError(f"{dataset}: timestamps must be present and ordered.")
        values = frame.to_numpy(dtype=np.float64)
        rows, channels = values.shape
        expected = (17420, 7) if dataset == "ETTh1" else (52696, 21)
        if (rows, channels) != expected:
            raise ValueError(f"{dataset}: expected shape {expected}, got {(rows, channels)}.")
        train_end, val_end, test_end = (
            (8640, 11520, 14400) if dataset == "ETTh1"
            else (int(rows * 0.7), rows - int(rows * 0.2), rows)
        )
        valid = np.isfinite(values) & (values != -9999.0)
        train = np.where(valid[:train_end], values[:train_end], np.nan)
        mean, std = np.nanmean(train, axis=0), np.nanstd(train, axis=0)
        if not np.isfinite(mean).all() or not np.isfinite(std).all():
            raise ValueError(f"{dataset}: a channel has no valid training values.")
        self.values = ((values - mean) / np.where(std > 0, std, 1)).astype(np.float32)
        self.phase = dates.dt.hour.to_numpy(dtype=np.int64)
        invalid = np.r_[0, np.cumsum(~valid.all(axis=1))]
        cadence = pd.Timedelta(hours=1) if dataset == "ETTh1" else pd.Timedelta(minutes=10)
        broken = dates.diff().ne(cadence).to_numpy()
        broken[0] = False
        discontinuity = np.r_[0, np.cumsum(broken)]
        self.ids = []
        excluded, excluded_cadence = [], []
        for lower, upper in ((0, train_end), (train_end, val_end), (val_end, test_end)):
            starts = np.arange(max(0, lower - settings.lookback),
                               upper - settings.lookback - settings.horizon + 1)
            ends = starts + settings.lookback + settings.horizon
            clean = invalid[ends] == invalid[starts]
            regular = discontinuity[ends] == discontinuity[starts + 1]
            self.ids.append(starts[clean & regular])
            excluded.append(int((~clean).sum()))
            excluded_cadence.append(int((clean & ~regular).sum()))
        self.meta = {
            "source": SOURCE_URLS[dataset], "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "channels": channels, "target_split_end_exclusive": [train_end, val_end, test_end],
            "excluded_native_invalid_windows": excluded, "source_cadence_breaks": int(broken.sum()),
            "excluded_additional_cadence_windows": excluded_cadence,
            "available_windows": list(map(len, self.ids)),
            "train_mean": mean.tolist(), "train_std": std.tolist(),
        }

    def windows(self, starts):
        cfg = self.settings
        past = starts[:, None] + np.arange(cfg.lookback)
        future = starts[:, None] + cfg.lookback + np.arange(cfg.horizon)
        return self.values[past], self.values[future], self.phase[starts]

    def selected_ids(self, split):
        requested = self.settings.val_windows if split == 1 else self.settings.test_windows
        available = self.ids[split]
        if len(available) <= requested:
            return available
        return available[np.linspace(0, len(available) - 1, requested, dtype=np.int64)]


def make_evaluation(series, burst, split, device):
    ids = series.selected_ids(split)
    clean, target, phase = series.windows(ids)
    masks = np.empty(clean.shape, dtype=bool)
    views = {protocol: np.empty((2, *clean.shape), dtype=np.float32) for protocol in PROTOCOLS}
    exposure = {protocol: [0, 0, 0] for protocol in PROTOCOLS}
    for index, sample_id in enumerate(ids):
        observed, seed = evaluation_draw(
            burst, clean.shape[1:], EVALUATION_SEED, series.dataset_id, split, int(sample_id)
        )
        masks[index] = observed
        recovered = recovery_mask(observed)
        for protocol in PROTOCOLS:
            recovery, random, count, extra = paired_spikes(
                burst, observed, np.random.default_rng(seed), protocol
            )
            views[protocol][0, index] = clean[index] + recovery
            views[protocol][1, index] = clean[index] + random
            exposure[protocol][0] += count
            exposure[protocol][1] += extra
            exposure[protocol][2] += int(np.count_nonzero(random[recovered]))
    recovered = masks[:, 1:] & ~masks[:, :-1]
    sample_has_recovery = recovered.any(axis=(1, 2))
    cfg = series.settings
    has_blackout = (~masks.reshape(len(ids), -1, cfg.patch, masks.shape[-1]).any(2)).any(axis=(1, 2))
    tail = 1 - masks[:, -2 * cfg.patch:].mean(axis=(1, 2))
    worst = np.lexsort((ids, -tail))[:math.ceil(0.2 * len(ids))]
    absent = ~masks
    observed_runs = int(absent[:, 0].sum() + (absent[:, 1:] & masks[:, :-1]).sum())
    # Count uncensored runs and their lengths via the last observed index.
    steps = np.arange(masks.shape[1])[None, :, None]
    last = np.maximum.accumulate(np.where(masks, steps, -1), axis=1)
    completed = recovered & (last[:, :-1] >= 0)
    lengths = np.broadcast_to(steps[:, 1:] - 1, last[:, :-1].shape) - last[:, :-1]
    complete_lengths = lengths[completed]
    by_protocol = {}
    for protocol in PROTOCOLS:
        at_recovery, supplement, random_at_recovery = exposure[protocol]
        p, q = burst.spike_probabilities(cfg.lookback, protocol)
        by_protocol[protocol] = {
            "recovery_trigger_probability": p, "supplement_probability": q,
            "recovery_spikes": at_recovery, "supplement_spikes": supplement,
            "random_view_recovery_overlap": random_at_recovery,
            "spikes_per_view": at_recovery + supplement,
            "actual_per_step_spike_rate": (at_recovery + supplement) / masks.size,
        }
    return {
        "ids": ids, "values": torch.as_tensor(clean, device=device),
        "target": torch.as_tensor(target, device=device), "phase": torch.as_tensor(phase, device=device),
        "mask": torch.as_tensor(masks, device=device), "worst": worst,
        "recovery": sample_has_recovery, "blackout": has_blackout,
        "views": {p: torch.as_tensor(views[p], device=device) for p in PROTOCOLS},
        "meta": {
            "windows": len(ids), "missing_rate": float(absent.mean()), "recovery_events": int(recovered.sum()),
            "intersecting_missing_runs": observed_runs,
            "completed_uncensored_runs": len(complete_lengths),
            "mean_uncensored_run_length": float(complete_lengths.mean()) if len(complete_lengths) else None,
            "protocols": by_protocol,
        },
    }


def train_batch(series, burst, rng, device):
    starts = rng.choice(series.ids[0], size=series.settings.batch, replace=True)
    clean, target, phase = series.windows(starts)
    masks = np.stack([make_mask(burst, clean.shape[1:], rng) for _ in starts])
    values = clean.copy()
    # All model variants replay the same training view choice, windows, masks and noise.
    view_index = int(rng.integers(len(VIEWS)))
    if view_index:
        for row, mask in enumerate(masks):
            pair = paired_spikes(burst, mask, rng, "original")
            values[row] += pair[view_index - 1]
    return tuple(torch.as_tensor(a, device=device) for a in (values, masks, clean, phase, target))


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def evaluate(model, data, device, batch_size, deadline, output=None):
    model.eval()
    stats = {}
    arrays = {"sample_id": data["ids"]}
    for protocol in PROTOCOLS:
        results = {}
        for view_index, view in enumerate(VIEWS):
            if protocol != PROTOCOLS[0] and view_index == 0:
                results[view] = stats[PROTOCOLS[0]][view]
                continue
            values = data["values"] if view_index == 0 else data["views"][protocol][view_index - 1]
            batch_mae, batch_mse, times, patch_stats = [], [], [], []
            timing = output is not None
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                if timing:
                    first = slice(0, batch_size)
                    for _ in range(3):
                        model(values[first], data["mask"][first], data["phase"][first])
                    synchronize(device)
                for start in range(0, len(values), batch_size):
                    check_deadline(deadline)
                    current = slice(start, start + batch_size)
                    inputs = values[current], data["mask"][current], data["phase"][current]
                    if timing:
                        synchronize(device)
                        started = time.perf_counter()
                    prediction, _, _ = model(*inputs)
                    if timing:
                        synchronize(device)
                        if len(prediction) == batch_size or len(values) < batch_size:
                            times.append((time.perf_counter() - started) * 1000)
                    error = prediction.float() - data["target"][current]
                    batch_mae.append(error.abs().mean(dim=(1, 2)))
                    batch_mse.append(error.square().mean(dim=(1, 2)))
                    if timing and model.mode in {"first", "full"}:
                        _, diagnostic = model.tokens(*inputs, diagnostics=True)
                        patch_stats.append(diagnostic.cpu().numpy())
            mae, mse = (torch.cat(batch).cpu().numpy() for batch in (batch_mae, batch_mse))
            if not np.isfinite(mae).all() or not np.isfinite(mse).all():
                raise FloatingPointError(f"Nonfinite forecast error in {protocol}/{view}.")
            row = {
                "mae": float(mae.mean()), "mse": float(mse.mean()),
                "worst_burst_mae": float(mae[data["worst"]].mean()),
                "worst_burst_count": len(data["worst"]),
                "recovery_mae": float(mae[data["recovery"]].mean()) if data["recovery"].any() else None,
                "recovery_count": int(data["recovery"].sum()),
                "blackout_mae": float(mae[data["blackout"]].mean()) if data["blackout"].any() else None,
                "blackout_count": int(data["blackout"].sum()),
            }
            if timing:
                row["p95_ms"] = float(np.percentile(times, 95))
                row["timed_batches"] = len(times)
                if patch_stats:
                    patches = np.concatenate(patch_stats)
                    if not np.isfinite(patches).all():
                        raise FloatingPointError(f"Nonfinite spectral diagnostic in {protocol}/{view}.")
                    arrays[f"{protocol}/{view}"] = patches
                    row["spectral_ratio_p95"] = float(np.percentile(patches[..., 0], 95))
                    row["whitened_error_p95"] = float(np.percentile(patches[..., 1], 95))
            results[view] = row
        stats[protocol] = results
    if output is not None and len(arrays) > 1:
        np.savez_compressed(output / "patch_diagnostics.npz", **arrays)
    return stats


def run_trial(settings, series, val, test, burst, seed, mode, device, deadline, output):
    torch.manual_seed(seed)
    model = ForecastModel(
        mode, settings.lookback, settings.horizon, settings.patch, settings.width,
        settings.target_heads, settings.encoder_layers, settings.dropout, settings.missing_floor
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings.learning_rate,
                                  weight_decay=settings.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    rng = np.random.default_rng(np.random.SeedSequence([seed, series.dataset_id, int(burst.mean_burst)]))
    history, best, state = [], float("inf"), None
    for epoch in range(settings.epochs):
        model.train()
        losses = []
        weight = 0.1 * min(epoch / 4, 1.0)
        for _ in range(settings.steps):
            check_deadline(deadline)
            batch = train_batch(series, burst, rng, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                loss = model.objective(*batch, weight)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            losses.append(loss.detach())
        average = float(torch.stack(losses).mean())
        if not math.isfinite(average):
            raise FloatingPointError("Nonfinite training loss.")
        scores = evaluate(model, val, device, settings.batch, deadline)
        validation = float(np.mean([v["mae"] for rows in scores.values() for v in rows.values()]))
        history.append({"epoch": epoch + 1, "train_loss": average, "val_mae": validation, "views": scores})
        write_json(output / "history.json", history)
        if validation < best:
            best = validation
            state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    model.load_state_dict(state)
    return {"best_epoch": min(history, key=lambda row: row["val_mae"])["epoch"],
            "parameters": sum(p.numel() for p in model.parameters()),
            "metrics": evaluate(model, test, device, settings.batch, deadline, output)}


def summarize(root):
    rows = []
    for path in sorted(root.glob("*/result.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record["status"] != "complete":
            continue
        keys = {key: record[key] for key in ("dataset", "burst", "seed", "mode", "seconds")}
        for protocol, views in record["metrics"].items():
            for view, metrics in views.items():
                view_name = LEGACY_VIEW_NAMES.get(view, view)
                rows.append({**keys, "protocol": protocol, "view": view_name, **metrics})
    if not rows:
        return
    frame = pd.DataFrame(rows)
    frame.to_csv(root / "trials.csv", index=False)
    groups = ["dataset", "burst", "protocol", "view", "mode"]
    metrics = ["mae", "mse", "worst_burst_mae", "recovery_mae", "blackout_mae", "p95_ms", "seconds"]
    frame.groupby(groups)[metrics].agg(["count", "mean", "std"]).to_csv(root / "summary.csv")
    # Paired deltas use only seeds with both trial results available.
    pair_keys = ["dataset", "burst", "protocol", "view", "seed"]
    selected = ["mae", "worst_burst_mae", "recovery_mae", "blackout_mae", "p95_ms"]
    full = frame.loc[frame["mode"] == "full", pair_keys + selected]
    pairs = []
    for mode in ("linear", "first", "vanilla", "hard"):
        baseline = frame.loc[frame["mode"] == mode, pair_keys + selected]
        matched = full.merge(baseline, on=pair_keys, suffixes=("_full", "_baseline"))
        matched["baseline"] = mode
        for metric in selected:
            denominator = matched[f"{metric}_baseline"]
            matched[f"{metric}_improvement"] = (
                denominator - matched[f"{metric}_full"]
            ) / denominator.where(denominator != 0)
        pairs.append(matched)
    pd.concat(pairs, ignore_index=True).to_csv(root / "paired.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results/pilot"))
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--bursts", nargs="+", type=int, default=(8, 16))
    parser.add_argument("--seeds", nargs="+", type=int, default=TRAIN_SEEDS)
    parser.add_argument("--modes", nargs="+", choices=VARIANTS, default=VARIANTS)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--val-windows", type=int, default=192)
    parser.add_argument("--test-windows", type=int, default=384)
    parser.add_argument("--missing-floor", type=float, default=0.0)
    parser.add_argument("--max-seconds", type=float, default=7200)
    parser.add_argument("--worker-index", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.summarize:
        summarize(args.output)
        return
    if not 0 <= args.worker_index < args.workers or min(
        args.epochs, args.steps, args.batch, args.val_windows, args.test_windows
    ) < 1:
        parser.error("Worker index and training/evaluation sizes must be valid.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Select --device cpu for a CPU smoke test.")
    device = torch.device(args.device)
    torch.set_num_threads(2)
    settings = Settings(args.epochs, args.steps, args.batch, args.val_windows, args.test_windows,
                        missing_floor=args.missing_floor)
    deadline = time.monotonic() + args.max_seconds
    dataset_cache, eval_cache = {}, {}
    failures = 0
    trials = itertools.product(args.seeds, args.bursts, args.datasets, args.modes)
    for index, (seed, mean_burst, dataset, mode) in enumerate(trials):
        if index % args.workers != args.worker_index:
            continue
        tag = f"{dataset}_B{mean_burst}_s{seed}_{mode}"
        output = args.output / tag
        output.mkdir(exist_ok=True)
        started = time.monotonic()
        burst = BurstConfig(0.5, mean_burst)
        config = {
            "dataset": dataset, "burst": mean_burst, "seed": seed, "mode": mode,
            "training_settings": asdict(settings), "burst_config": asdict(burst),
            "training_rng_entropy": [seed, DATASETS.index(dataset) + 1, mean_burst],
            "model_seed": seed, "validation_seed": EVALUATION_SEED, "test_seed": EVALUATION_SEED,
            "evaluation_split_ids": {"validation": 1, "test": 2},
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
            "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
            "amp": device.type == "cuda", "timing_batch": settings.batch, "timing_warmup": 3,
            "diagnostic_axes": ["window", "channel", "patch", ["lambda_max_over_c", "whitened_error_fro"]],
        }
        result_path = output / "result.json"
        if result_path.exists():
            previous = json.loads(result_path.read_text(encoding="utf-8"))
            if previous["status"] == "complete":
                if any(previous[key] != value for key, value in config.items()):
                    raise ValueError(f"{tag}: existing result uses a different configuration.")
                print(f"{tag} resumed complete", flush=True)
                continue
        write_json(output / "config.json", config)
        if time.monotonic() >= deadline:
            write_json(result_path, {**config, "status": "not-started", "seconds": 0})
            continue
        print(f"{tag} started", flush=True)
        try:
            if dataset not in dataset_cache:
                dataset_cache[dataset] = Series(args.data, dataset, settings)
            series = dataset_cache[dataset]
            key = dataset, mean_burst
            if key not in eval_cache:
                eval_cache[key] = tuple(make_evaluation(series, burst, split, device) for split in (1, 2))
            val, test = eval_cache[key]
            config.update(data=series.meta, validation=val["meta"], test=test["meta"])
            write_json(output / "config.json", config)
            result = run_trial(settings, series, val, test, burst, seed, mode, device, deadline, output)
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
    if args.workers == 1:
        summarize(args.output)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
