"""Stage 4.5 full-window and multi-horizon study, with independent single-card shards."""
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
import time

import numpy as np
import torch

from rwttr.datasets import (BurstConfig, PROTOCOLS, STAGE4_DATASETS, Stage4Series, VIEWS,
                         make_evaluation_stage4, make_sensor_fault_bench, train_batch_stage4)
from rwttr.engine import EVALUATION_SEED, Settings, write_json
from rwttr.runner import _eval_view_tensors, build_stage4_model
from rwttr.training import train_to_validation

CORE_MODELS = ("patch_linear", "patch_first", "patch_hard", "patch_full", "itrans_linear",
               "itrans_first", "itrans_hard", "itrans_full", "dlinear", "crib", "timeflies", "crest_ralw")
EXTRA_SOLVER_MODELS = ("itrans_learnable_scalar", "itrans_diag_dual")
ALL_MODELS = CORE_MODELS + EXTRA_SOLVER_MODELS
LONG_MODELS = ("patch_linear", "patch_first", "patch_hard", "patch_full",
               "itrans_full", "crib", "timeflies")
SEEDS = (17, 43, 89, 101, 137)
ELECTRICITY_THREE = {"dlinear", "crest_ralw"}
BURST = BurstConfig(.5, 16)
BOOTSTRAP_SEED = 197


def trial_seeds(dataset, horizon, model):
    return SEEDS[:3] if horizon != 96 or (dataset == "Electricity" and model in ELECTRICITY_THREE) else SEEDS


def formal_budget(dataset):
    return dict(epochs=80 if dataset == "Electricity" else 60, patience=8,
                eval_batch=32 if dataset == "Electricity" else 64, chunk_size=256)


def matrix():
    short = [(dataset, 96, model, seed) for dataset, model in product(STAGE4_DATASETS, CORE_MODELS)
             for seed in trial_seeds(dataset, 96, model)]
    long = list(product(("ETTh1", "Weather"), (192, 336, 720), LONG_MODELS, SEEDS[:3]))
    return short + long


def validation_mse(model, data, device, batch):
    sqerrs = []
    for vals in (data["values"], *data["views"]["fixed-rate"]):
        _, mse, _, _ = _eval_view_tensors(model, vals, data["mask"], data["phase"],
                                         data["target"], data["target_obs"], device, batch)
        sqerrs.append(mse.mean(dtype=np.float64))
    return np.mean(sqerrs)


@torch.no_grad()
def evaluate_all_windows(model, series, device, chunk_size, batch_size=None):
    model.eval()
    batch_size = batch_size or series.settings.batch
    ids = series.ids[2]
    short = series.settings.horizon == 96
    protocols = PROTOCOLS if short else ("fixed-rate",)
    mae = {f"{protocol}/{view}": [] for protocol in protocols for view in VIEWS}
    mse = {view: [] for view in mae}
    tail, recovery, blackout = [], [], []
    for start in range(0, len(ids), chunk_size):
        data = make_evaluation_stage4(series, BURST, 2, device, ids=ids[start:start + chunk_size],
                                      protocols=protocols)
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
        if short:
            predictions.update(make_sensor_fault_bench(series, data, device, stable_window_seeds=True))
        for name in ("AQ-Native", "AQ-Native+RecSpike", "AQ-Native+RndSpike"):
            if name in data.get("native", {}):
                predictions[name] = data["native"][name]
        for name, (values, mask) in predictions.items():
            a, s, _, _ = _eval_view_tensors(model, values, mask, data["phase"], data["target"],
                                           data["target_obs"], device, batch_size)
            mae.setdefault(name, []).append(a)
            mse.setdefault(name, []).append(s)
        if short:
            mae["fixed-rate/Pure-Blackout"].append(mae["original/Pure-Blackout"][-1])
            mse["fixed-rate/Pure-Blackout"].append(mse["original/Pure-Blackout"][-1])
        del data, predictions, values, mask
    worst = np.lexsort((ids, -np.concatenate(tail)))[:math.ceil(len(ids) * .2)]
    recovery, blackout = np.concatenate(recovery), np.concatenate(blackout)
    a, s = (np.stack([np.concatenate(items) for items in store.values()]) for store in (mae, mse))
    metrics = {}
    for name, a_row, s_row in zip(mae, a, s):
        metrics[name] = dict(mae=float(a_row.mean(dtype=np.float64)), mse=float(s_row.mean(dtype=np.float64)),
                             worst_burst_mae=float(a_row[worst].mean(dtype=np.float64)),
                             recovery_mae=float(a_row[recovery].mean(dtype=np.float64)) if recovery.any() else None,
                             blackout_mae=float(a_row[blackout].mean(dtype=np.float64)) if blackout.any() else None)
    if short:
        stress = [row for name, row in metrics.items() if name.startswith("SF-") and name != "SF-Clean"]
        clean = metrics["SF-Clean"]
        metrics["SF-Worst"] = {m: max(row[m] for row in stress) for m in ("mae", "mse")}
        for m in ("mae", "mse"):
            metrics["SF-Worst"][f"{m}_degradation"] = metrics["SF-Worst"][m] / clean[m] - 1
    return metrics, dict(ids=ids, views=np.array(list(mae)), mae=a, mse=s, worst=worst,
                         recovery=recovery, blackout=blackout)


def run(args, workloads):
    device = torch.device(args.device)
    cached_key = None
    for dataset, horizon, name, seed in workloads:
        batch = 16 if dataset == "Electricity" else 32
        eval_batch = args.eval_batch or (32 if dataset == "Electricity" else 64)
        epochs = args.epochs if args.epochs is not None else formal_budget(dataset)["epochs"]
        steps = args.steps if args.steps is not None else (128 if dataset == "Electricity" else 96)
        settings = Settings(epochs, steps, batch, args.val_windows, 0, horizon=horizon)
        output = args.output / f"{dataset}_h{horizon}_s{seed}_{name}"
        output.mkdir(parents=True, exist_ok=True)
        if cached_key != (dataset, horizon):
            series = Stage4Series(args.data, dataset, settings)
            val_data = make_evaluation_stage4(series, BURST, 1, device, protocols=("fixed-rate",))
            cached_key = (dataset, horizon)
        training_seed = [seed, series.dataset_id, 50, 16]
        config = dict(dataset=dataset, horizon=horizon, model=name, seed=seed, settings=asdict(settings),
                      series=series.meta, evaluation_seed=EVALUATION_SEED, eta0=args.eta0,
                      training_data_seed=training_seed, validation_seed=EVALUATION_SEED,
                      test_seed=EVALUATION_SEED, validation_split=1, test_split=2,
                      bootstrap_seed=BOOTSTRAP_SEED, consistency_weight=0.1 if name == "crib" else 0.0,
                      burst=asdict(BURST),
                      patience=args.patience, cosine_t_max=epochs,
                      eval_batch=eval_batch, chunk_size=args.chunk_size)
        config_path = output / "config.json"
        if (output / "result.json").is_file():
            if json.loads(config_path.read_text()) != json.loads(json.dumps(config)):
                raise ValueError(f"Run configuration differs from saved result at {output}")
            continue
        write_json(config_path, config)
        torch.manual_seed(seed)
        rng = np.random.default_rng(np.random.SeedSequence(training_seed))
        model = build_stage4_model(name, series.values.shape[1], settings, eta0=args.eta0).to(device)
        print(f"{output.name} start", flush=True)

        def batches():
            for _ in range(settings.steps):
                yield train_batch_stage4(series, BURST, rng, device)

        started = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        training = train_to_validation(model, settings, device, output, batches,
                                       lambda m: validation_mse(m, val_data, device, eval_batch),
                                       patience=args.patience, crib_consistency=name == "crib")
        trained_at = time.perf_counter()
        memory = {}
        if device.type == "cuda":
            memory["train"] = cuda_peaks(device)
            torch.cuda.reset_peak_memory_stats(device)
        metrics, arrays = evaluate_all_windows(model, series, device, args.chunk_size, eval_batch)
        evaluated_at = time.perf_counter()
        if device.type == "cuda":
            memory["eval"] = cuda_peaks(device)
        np.savez_compressed(output / "windows.npz", **arrays)
        result = dict(status="complete", training=training, metrics=metrics, windows=len(arrays["ids"]),
                      train_seconds=trained_at-started, eval_seconds=evaluated_at-trained_at,
                      cuda_memory_bytes=memory,
                      device_name=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU")
        write_json(output / "result.json", result)
        print(f"{output.name} complete, windows={result['windows']}, convergence={training['convergence_verified']}", flush=True)


def cuda_peaks(device):
    return dict(allocated=torch.cuda.max_memory_allocated(device), reserved=torch.cuda.max_memory_reserved(device))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results/stage45-main"))
    parser.add_argument("--eta0", type=float, choices=(0.0, 0.5))
    parser.add_argument("--datasets", nargs="+", choices=STAGE4_DATASETS, default=STAGE4_DATASETS)
    parser.add_argument("--horizons", nargs="+", type=int, choices=(96, 192, 336, 720), default=(96, 192, 336, 720))
    parser.add_argument("--models", nargs="+", choices=ALL_MODELS, default=CORE_MODELS)
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--val-windows", type=int, default=192)
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--eval-batch", type=int)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    if min(args.chunk_size, args.eval_batch if args.eval_batch is not None else 1) < 1:
        parser.error("evaluation batch and chunk sizes must be positive")
    if not 0 <= args.shard < args.shards:
        parser.error("require 0 <= shard < shards")
    selected = [row for row in matrix() if row[0] in args.datasets and row[1] in args.horizons
                and row[2] in args.models and row[3] in args.seeds]
    extra_models = [model for model in args.models if model in EXTRA_SOLVER_MODELS]
    if extra_models:
        selected.extend(product(
            [dataset for dataset in STAGE4_DATASETS if dataset in args.datasets],
            [horizon for horizon in (96, 192, 336, 720) if horizon in args.horizons],
            extra_models,
            [seed for seed in SEEDS if seed in args.seeds],
        ))
    selected = selected[args.shard::args.shards]
    if args.list:
        for job in selected:
            print(*job, sep=",")
    else:
        if args.eta0 is None:
            parser.error("choose --eta0 from the Task 1 decision")
        run(args, selected)
