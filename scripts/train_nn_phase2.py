"""Phase 2 directed formal training matrix (102 runs on ETTh1 & Weather) for Neural Networks revision.

Groups:
  A (36 runs): Anchor 2x2 factorial on H=96 (ablate_no_anchor, ablate_phase_only, ablate_ema_only x 2 backbones x 2 datasets x 3 seeds).
  B (54 runs): Table 5 long-horizon matched iTransformer controls on H in {192, 336, 720} (itrans_linear, itrans_first, itrans_hard).
  C (12 runs): Vanilla single-head TTR-orig light check on H=96 (patch_ttr_orig, itrans_ttr_orig).
All existing formal checkpoints in results/stage45-formal are reused without retraining.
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
from pathlib import Path
import time

import numpy as np
import torch

from rwttr.datasets import BurstConfig, Stage4Series, make_evaluation_stage4, train_batch_stage4
from rwttr.engine import EVALUATION_SEED, Settings, write_json
from rwttr.runner import build_stage4_model
from scripts.train_forecast import (
    BOOTSTRAP_SEED,
    BURST,
    cuda_peaks,
    evaluate_all_windows,
    validation_mse,
)
from rwttr.training import train_to_validation


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "results" / "stage5-nn-revision-phase2"
PHASE2_DATASETS = ("ETTh1", "Weather")
PHASE2_SEEDS = (17, 43, 89)

GROUP_A_MODELS = (
    "patch_ablate_no_anchor",
    "patch_ablate_phase_only",
    "patch_ablate_ema_only",
    "itrans_ablate_no_anchor",
    "itrans_ablate_phase_only",
    "itrans_ablate_ema_only",
)
GROUP_B_HORIZONS = (192, 336, 720)
GROUP_B_MODELS = ("itrans_linear", "itrans_first", "itrans_hard")
GROUP_C_MODELS = ("patch_ttr_orig", "itrans_ttr_orig")

ALL_PHASE2_MODELS = GROUP_A_MODELS + GROUP_B_MODELS + GROUP_C_MODELS


def build_phase2_matrix():
    """Return the exact 102-run Phase 2 workload list without duplicating existing formal runs."""
    group_a = list(product(PHASE2_DATASETS, (96,), GROUP_A_MODELS, PHASE2_SEEDS))
    group_b = list(product(PHASE2_DATASETS, GROUP_B_HORIZONS, GROUP_B_MODELS, PHASE2_SEEDS))
    group_c = list(product(PHASE2_DATASETS, (96,), GROUP_C_MODELS, PHASE2_SEEDS))
    workloads = group_a + group_b + group_c
    if len(workloads) != 102 or len(set(workloads)) != 102:
        raise AssertionError(f"Expected 102 unique Phase 2 runs, got {len(workloads)}")
    return workloads


def _estimated_t4_seconds(dataset, horizon, model):
    ds_mult = 1.9 if dataset == "Weather" else 1.0
    if "ablate_" in model:
        base = 240.0 if "no_anchor" in model else 280.0
    elif model == "itrans_first":
        base = 260.0
    elif model in {"itrans_linear", "itrans_hard", "patch_ttr_orig", "itrans_ttr_orig"}:
        base = 95.0
    else:
        base = 200.0
    h_mult = {96: 1.0, 192: 1.02, 336: 1.05, 720: 1.10}[horizon]
    return base * ds_mult * h_mult


def partition_phase2_workloads(workloads, worker_idx, num_workers=2):
    """Assign workloads across workers via LPT cost balancing, then sort for data cache locality."""
    if num_workers == 1:
        return sorted(workloads)
    if not 0 <= worker_idx < num_workers:
        raise ValueError(f"Invalid worker_idx={worker_idx} for num_workers={num_workers}")

    buckets = [[] for _ in range(num_workers)]
    loads = [0.0 for _ in range(num_workers)]
    counts = [0 for _ in range(num_workers)]
    ranked = sorted(
        workloads,
        key=lambda w: (-_estimated_t4_seconds(*w[:3]), w[0], w[1], w[2], w[3]),
    )
    target_cap = (len(workloads) + num_workers - 1) // num_workers
    for w in ranked:
        eligible = [i for i in range(num_workers) if counts[i] < target_cap]
        pick = min(eligible, key=lambda i: (loads[i], counts[i], i))
        buckets[pick].append(w)
        loads[pick] += _estimated_t4_seconds(*w[:3])
        counts[pick] += 1
    return sorted(buckets[worker_idx], key=lambda w: (w[0], w[1], w[2], w[3]))


def is_trial_complete(output_dir, expected_config):
    """Verify full artifact presence and config match before skipping a completed trial."""
    cfg_path = output_dir / "config.json"
    res_path = output_dir / "result.json"
    win_path = output_dir / "windows.npz"
    ckpt_path = output_dir / "model.pt"
    if not (cfg_path.is_file() and res_path.is_file() and win_path.is_file() and ckpt_path.is_file()):
        return False
    saved_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if saved_cfg != json.loads(json.dumps(expected_config)):
        raise ValueError(f"Run configuration differs from saved result at {output_dir}")
    res = json.loads(res_path.read_text(encoding="utf-8"))
    return res.get("status") == "complete"


def run_workloads(args, workloads):
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")
    torch.set_num_threads(2)

    cached_key = None
    series = None
    val_data = None
    for idx, (dataset, horizon, name, seed) in enumerate(workloads, start=1):
        epochs = args.epochs  # 60 for ETTh1 / Weather matching formal_budget
        steps = args.steps    # 96 for ETTh1 / Weather
        batch = args.batch    # 32
        eval_batch = args.eval_batch  # 64
        settings = Settings(epochs, steps, batch, args.val_windows, 0, horizon=horizon)
        output = args.output / f"{dataset}_h{horizon}_s{seed}_{name}"
        output.mkdir(parents=True, exist_ok=True)

        if cached_key != (dataset, horizon):
            series = Stage4Series(args.data, dataset, settings)
            val_data = make_evaluation_stage4(series, BURST, 1, device, protocols=("fixed-rate",))
            cached_key = (dataset, horizon)

        training_seed = [seed, series.dataset_id, 50, 16]
        config = dict(
            dataset=dataset,
            horizon=horizon,
            model=name,
            seed=seed,
            settings=asdict(settings),
            series=series.meta,
            evaluation_seed=EVALUATION_SEED,
            eta0=args.eta0,
            training_data_seed=training_seed,
            validation_seed=EVALUATION_SEED,
            test_seed=EVALUATION_SEED,
            validation_split=1,
            test_split=2,
            bootstrap_seed=BOOTSTRAP_SEED,
            consistency_weight=0.0,
            burst=asdict(BURST),
            patience=args.patience,
            cosine_t_max=epochs,
            eval_batch=eval_batch,
            chunk_size=args.chunk_size,
        )
        if is_trial_complete(output, config):
            print(f"[{idx}/{len(workloads)}] {output.name} resumed complete", flush=True)
            continue

        config_path = output / "config.json"
        write_json(config_path, config)
        torch.manual_seed(seed)
        rng = np.random.default_rng(np.random.SeedSequence(training_seed))
        model = build_stage4_model(
            name, series.values.shape[1], settings, eta0=args.eta0
        ).to(device)
        print(f"[{idx}/{len(workloads)}] {output.name} start", flush=True)

        def batches():
            for _ in range(settings.steps):
                yield train_batch_stage4(series, BURST, rng, device)

        started = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        training = train_to_validation(
            model,
            settings,
            device,
            output,
            batches,
            lambda m: validation_mse(m, val_data, device, eval_batch),
            patience=args.patience,
            crib_consistency=False,
        )
        trained_at = time.perf_counter()
        memory = {}
        if device.type == "cuda":
            memory["train"] = cuda_peaks(device)
            torch.cuda.reset_peak_memory_stats(device)
        metrics, arrays = evaluate_all_windows(
            model, series, device, args.chunk_size, eval_batch
        )
        evaluated_at = time.perf_counter()
        if device.type == "cuda":
            memory["eval"] = cuda_peaks(device)
        np.savez_compressed(output / "windows.npz", **arrays)
        result = dict(
            status="complete",
            training=training,
            metrics=metrics,
            windows=len(arrays["ids"]),
            train_seconds=trained_at - started,
            eval_seconds=evaluated_at - trained_at,
            cuda_memory_bytes=memory,
            device_name=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        )
        write_json(output / "result.json", result)
        print(
            f"[{idx}/{len(workloads)}] {output.name} complete "
            f"({result['train_seconds']:.1f}s train + {result['eval_seconds']:.1f}s eval, "
            f"ep={training['epochs_completed']}, conv={training['convergence_verified']})",
            flush=True,
        )
        if device.type == "cuda":
            torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--steps", type=int, default=96)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--val-windows", type=int, default=192)
    parser.add_argument("--eta0", type=float, default=0.5)
    parser.add_argument("--eval-batch", type=int, default=64)
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--verify-no-formal-overlap", action="store_true")
    args = parser.parse_args()

    workloads = build_phase2_matrix()
    if args.verify_no_formal_overlap:
        from scripts.run_diagnostics import index_formal_checkpoints
        formal = index_formal_checkpoints()
        overlap = [w for w in workloads if w in formal]
        if overlap:
            raise AssertionError(f"Found unexpected formal checkpoint overlap: {overlap}")
        print(f"Verified 102 Phase 2 runs have ZERO overlap with {len(formal)} formal checkpoints.")

    selected = partition_phase2_workloads(workloads, args.worker, args.num_workers)
    if args.list:
        est = sum(_estimated_t4_seconds(*w[:3]) for w in selected)
        print(f"Worker {args.worker}/{args.num_workers}: {len(selected)} runs (est {est / 60:.1f} min)")
        for w in selected:
            print(*w, sep=",")
        return

    args.output.mkdir(parents=True, exist_ok=True)
    run_workloads(args, selected)


if __name__ == "__main__":
    main()
