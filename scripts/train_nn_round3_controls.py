"""Directed 113-run formal training matrix for Neural Networks Round 3 Step 2."""

import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = str(_Path(__file__).resolve().parents[1])
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)

import argparse
from dataclasses import asdict, dataclass
from itertools import product
import json
import math
from pathlib import Path
import tempfile
import time

import numpy as np
import torch
from torch.nn import functional as F

from rwttr.datasets import (
    BurstConfig,
    PROTOCOLS,
    Stage4Series,
    VIEWS,
    make_evaluation_stage4,
    make_sensor_fault_bench,
    train_batch_stage4,
)
from rwttr.engine import EVALUATION_SEED, Settings, write_json
from rwttr.runner import _eval_view_tensors, build_stage4_model
from scripts.train_forecast import BOOTSTRAP_SEED, cuda_peaks, formal_budget, validation_mse
from rwttr.training import train_to_validation


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "results" / "stage5-nn-round3-step2"
SEEDS_3 = (17, 43, 89)
SEEDS_5 = (17, 43, 89, 101, 137)


@dataclass(frozen=True)
class Step2Job:
    group: str
    tag: str
    dataset: str
    lookback: int
    horizon: int
    missing_rate: float
    mean_burst: int
    model: str
    seed: int

    def cache_key(self):
        return (self.dataset, self.lookback, self.horizon, self.missing_rate, self.mean_burst)

    def formal_key(self):
        return (self.dataset, self.horizon, self.model, self.seed)


def build_step2_matrix():
    """Return the exact 113-run Round 3 Step 2 workload list (B1..B5b)."""
    jobs = []

    # B1 (4 runs): Electricity 5-seed completion for dlinear & crest_ralw
    for model, seed in product(("dlinear", "crest_ralw"), (101, 137)):
        jobs.append(Step2Job(
            group="B1_electricity_5seed",
            tag=f"Electricity_h96_s{seed}_{model}",
            dataset="Electricity",
            lookback=96,
            horizon=96,
            missing_rate=0.5,
            mean_burst=16,
            model=model,
            seed=seed,
        ))

    # B2 (36 runs): Kalman prior updates + learnable beta on ETTh1 & Weather
    b2_models = (
        "patch_kalman_static",
        "patch_kalman_dyn",
        "patch_learnable_beta",
        "itrans_kalman_static",
        "itrans_kalman_dyn",
        "itrans_learnable_beta",
    )
    for ds, model, seed in product(("ETTh1", "Weather"), b2_models, SEEDS_3):
        jobs.append(Step2Job(
            group="B2_kalman_prior",
            tag=f"{ds}_h96_s{seed}_{model}",
            dataset=ds,
            lookback=96,
            horizon=96,
            missing_rate=0.5,
            mean_burst=16,
            model=model,
            seed=seed,
        ))

    # B3 (36 runs): Extreme two-end in-distribution 60-epoch retrain on ETTh1
    b3_models = (
        "patch_full",
        "patch_linear",
        "patch_hard",
        "itrans_full",
        "itrans_linear",
        "timeflies",
    )
    for (rho, blen), model, seed in product(((0.2, 4), (0.8, 32)), b3_models, SEEDS_3):
        r_int = int(round(rho * 100))
        jobs.append(Step2Job(
            group="B3_indist_extreme",
            tag=f"ETTh1_r{r_int}_B{blen}_h96_s{seed}_{model}",
            dataset="ETTh1",
            lookback=96,
            horizon=96,
            missing_rate=rho,
            mean_burst=blen,
            model=model,
            seed=seed,
        ))

    # B4 (10 runs): MeaTS (IEEE TII 2026) 5-seed benchmark on ETTh1 & Weather
    for ds, seed in product(("ETTh1", "Weather"), SEEDS_5):
        jobs.append(Step2Job(
            group="B4_meats",
            tag=f"{ds}_h96_s{seed}_meats",
            dataset=ds,
            lookback=96,
            horizon=96,
            missing_rate=0.5,
            mean_burst=16,
            model="meats",
            seed=seed,
        ))

    # B5a (12 runs): Layer 1 first_valid initialization retrain on ETTh1 & Weather
    for ds, model, seed in product(
        ("ETTh1", "Weather"),
        ("patch_full_first_valid", "itrans_full_first_valid"),
        SEEDS_3,
    ):
        jobs.append(Step2Job(
            group="B5a_first_valid",
            tag=f"{ds}_h96_s{seed}_{model}",
            dataset=ds,
            lookback=96,
            horizon=96,
            missing_rate=0.5,
            mean_burst=16,
            model=model,
            seed=seed,
        ))

    # B5b (15 runs): Long lookback L=192 scaling on ETTh1
    b5b_models = ("patch_full", "patch_linear", "patch_hard", "itrans_full", "itrans_linear")
    for model, seed in product(b5b_models, SEEDS_3):
        jobs.append(Step2Job(
            group="B5b_lookback_192",
            tag=f"ETTh1_L192_h96_s{seed}_{model}",
            dataset="ETTh1",
            lookback=192,
            horizon=96,
            missing_rate=0.5,
            mean_burst=16,
            model=model,
            seed=seed,
        ))

    tags = [j.tag for j in jobs]
    if len(jobs) != 113 or len(set(tags)) != 113:
        raise AssertionError(f"Expected 113 unique Step 2 runs, got {len(jobs)} / {len(set(tags))}")
    return jobs


def _estimated_t4_seconds(job: Step2Job):
    ds_mult = 1.9 if job.dataset == "Weather" else (2.4 if job.dataset == "Electricity" else 1.0)
    l_mult = 1.5 if job.lookback == 192 else 1.0
    m = job.model
    if "kalman_" in m:
        base = 340.0
    elif "learnable_beta" in m or "first_valid" in m or m.endswith("_full"):
        base = 260.0
    elif m == "meats":
        base = 380.0 if job.dataset == "Weather" else 220.0
        ds_mult = 1.0
    elif m == "crest_ralw":
        base = 220.0
    elif m in {"patch_linear", "itrans_linear", "patch_hard", "dlinear", "timeflies"}:
        base = 100.0
    else:
        base = 200.0
    return base * ds_mult * l_mult


def partition_step2_workloads(workloads, worker_idx, num_workers=2):
    """Assign workloads across workers via LPT cost balancing, then sort for cache locality."""
    if num_workers == 1:
        return sorted(workloads, key=lambda j: (j.cache_key(), j.group, j.model, j.seed))
    if not 0 <= worker_idx < num_workers:
        raise ValueError(f"Invalid worker_idx={worker_idx} for num_workers={num_workers}")

    buckets = [[] for _ in range(num_workers)]
    loads = [0.0 for _ in range(num_workers)]
    counts = [0 for _ in range(num_workers)]
    ranked = sorted(workloads, key=lambda j: (-_estimated_t4_seconds(j), j.tag))
    target_cap = (len(workloads) + num_workers - 1) // num_workers
    for job in ranked:
        eligible = [i for i in range(num_workers) if counts[i] < target_cap]
        pick = min(eligible, key=lambda i: (loads[i], counts[i], i))
        buckets[pick].append(job)
        loads[pick] += _estimated_t4_seconds(job)
        counts[pick] += 1
    return sorted(buckets[worker_idx], key=lambda j: (j.cache_key(), j.group, j.model, j.seed))


def extract_learned_prior_params(model):
    """Extract learned beta* or diagonal process noise Q statistics when present."""
    tok = getattr(model, "tokenizer", None)
    if tok is None:
        return None
    out = {}
    if getattr(tok, "raw_ema", None) is not None:
        out["beta_star"] = float(torch.sigmoid(tok.raw_ema.detach().float()).item())
    if getattr(tok, "raw_proc_noise", None) is not None:
        q = (F.softplus(tok.raw_proc_noise.detach().float()) + 1e-4).cpu().numpy()
        out.update({
            "q_mean": float(q.mean()),
            "q_std": float(q.std(ddof=1)) if q.size > 1 else 0.0,
            "q_median": float(np.median(q)),
            "q_p05": float(np.percentile(q, 5)),
            "q_p95": float(np.percentile(q, 95)),
            "q_min": float(q.min()),
            "q_max": float(q.max()),
        })
    return out or None


@torch.no_grad()
def evaluate_all_windows_custom(model, series, burst, device, chunk_size, batch_size=None):
    """Exact Stage 4.5 full-window rolling evaluation parameterized by custom BurstConfig."""
    model.eval()
    batch_size = batch_size or series.settings.batch
    ids = series.ids[2]
    short = series.settings.horizon == 96
    protocols = PROTOCOLS if short else ("fixed-rate",)
    mae = {f"{protocol}/{view}": [] for protocol in protocols for view in VIEWS}
    mse = {view: [] for view in mae}
    tail, recovery, blackout = [], [], []
    for start in range(0, len(ids), chunk_size):
        data = make_evaluation_stage4(
            series, burst, 2, device, ids=ids[start : start + chunk_size], protocols=protocols
        )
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
        for name in ("AQ-Native", "AQ-Native+RecSpike", "AQ-Native+RndSpike"):
            if name in data.get("native", {}):
                predictions[name] = data["native"][name]
        for name, (values, mask) in predictions.items():
            a, s, _, _ = _eval_view_tensors(
                model, values, mask, data["phase"], data["target"], data["target_obs"], device, batch_size
            )
            mae.setdefault(name, []).append(a)
            mse.setdefault(name, []).append(s)
        if short:
            mae["fixed-rate/Pure-Blackout"].append(mae["original/Pure-Blackout"][-1])
            mse["fixed-rate/Pure-Blackout"].append(mse["original/Pure-Blackout"][-1])
        del data, predictions, values, mask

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
    if short:
        stress = [row for name, row in metrics.items() if name.startswith("SF-") and name != "SF-Clean"]
        clean = metrics["SF-Clean"]
        metrics["SF-Worst"] = {m: max(row[m] for row in stress) for m in ("mae", "mse")}
        for m in ("mae", "mse"):
            metrics["SF-Worst"][f"{m}_degradation"] = metrics["SF-Worst"][m] / clean[m] - 1
    return metrics, dict(
        ids=ids, views=np.array(list(mae)), mae=a, mse=s, worst=worst, recovery=recovery_arr, blackout=blackout_arr
    )


def is_trial_complete(output_dir: Path, expected_config: dict):
    req = ("config.json", "result.json", "windows.npz", "model.pt", "history.json")
    if not all((output_dir / f).is_file() and (output_dir / f).stat().st_size > 0 for f in req):
        return False
    saved_cfg = json.loads((output_dir / "config.json").read_text(encoding="utf-8"))
    if saved_cfg != json.loads(json.dumps(expected_config)):
        raise ValueError(f"Run configuration differs from saved result at {output_dir}")
    res = json.loads((output_dir / "result.json").read_text(encoding="utf-8"))
    return res.get("status") == "complete"


def _budget_for_job(job: Step2Job, args):
    budget = formal_budget(job.dataset)
    epochs = args.epochs if args.epochs is not None else budget["epochs"]
    steps = args.steps if args.steps is not None else (128 if job.dataset == "Electricity" else 96)
    batch = 16 if job.dataset == "Electricity" else 32
    eval_batch = args.eval_batch if args.eval_batch is not None else budget["eval_batch"]
    chunk_size = args.chunk_size if args.chunk_size is not None else budget["chunk_size"]
    return epochs, steps, batch, eval_batch, chunk_size


def run_workloads(args, workloads):
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")
    torch.set_num_threads(2)

    cached_key = None
    series = None
    val_data = None
    for idx, job in enumerate(workloads, start=1):
        epochs, steps, batch, eval_batch, chunk_size = _budget_for_job(job, args)
        lr = args.lr if args.lr is not None else (1e-4 if job.model == "meats" else 5e-4)
        settings = Settings(
            epochs, steps, batch, args.val_windows, 0, lookback=job.lookback, horizon=job.horizon, learning_rate=lr
        )
        burst = BurstConfig(job.missing_rate, job.mean_burst)
        output = args.output / job.tag
        output.mkdir(parents=True, exist_ok=True)

        if cached_key != job.cache_key():
            series = Stage4Series(args.data, job.dataset, settings)
            if args.smoke_test:
                series.ids[1] = series.ids[1][: max(args.val_windows, 8)]
                series.ids[2] = series.ids[2][:16]
            val_data = make_evaluation_stage4(series, burst, 1, device, protocols=("fixed-rate",))
            cached_key = job.cache_key()

        training_seed = [
            job.seed,
            series.dataset_id,
            int(round(job.missing_rate * 100)),
            int(job.mean_burst),
        ]
        config = dict(
            group=job.group,
            tag=job.tag,
            dataset=job.dataset,
            lookback=job.lookback,
            horizon=job.horizon,
            model=job.model,
            seed=job.seed,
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
            burst=asdict(burst),
            patience=args.patience,
            cosine_t_max=epochs,
            eval_batch=eval_batch,
            chunk_size=chunk_size,
        )
        if not args.smoke_test and not args.overwrite and is_trial_complete(output, config):
            print(f"[{idx}/{len(workloads)}] {job.tag} resumed complete", flush=True)
            continue
        if args.overwrite:
            for stale_name in ("config.json", "result.json", "windows.npz", "model.pt", "history.json", "summary.json"):
                stale_path = output / stale_name
                if stale_path.exists():
                    stale_path.unlink()

        write_json(output / "config.json", config)
        torch.manual_seed(job.seed)
        rng = np.random.default_rng(np.random.SeedSequence(training_seed))
        model = build_stage4_model(
            job.model, series.values.shape[1], settings, eta0=args.eta0
        ).to(device)
        print(f"[{idx}/{len(workloads)}] {job.tag} start ({job.group})", flush=True)

        def batches():
            for _ in range(settings.steps):
                yield train_batch_stage4(series, burst, rng, device)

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
        metrics, arrays = evaluate_all_windows_custom(
            model, series, burst, device, chunk_size, eval_batch
        )
        evaluated_at = time.perf_counter()
        if device.type == "cuda":
            memory["eval"] = cuda_peaks(device)
        np.savez_compressed(output / "windows.npz", **arrays)

        prior_params = extract_learned_prior_params(model)
        result = dict(
            status="complete",
            group=job.group,
            tag=job.tag,
            training=training,
            metrics=metrics,
            learned_prior_params=prior_params,
            parameters=sum(p.numel() for p in model.parameters()),
            windows=len(arrays["ids"]),
            train_seconds=trained_at - started,
            eval_seconds=evaluated_at - trained_at,
            cuda_memory_bytes=memory,
            device_name=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        )
        write_json(output / "result.json", result)
        summary_payload = dict(
            group=job.group,
            tag=job.tag,
            dataset=job.dataset,
            lookback=job.lookback,
            horizon=job.horizon,
            model=job.model,
            seed=job.seed,
            missing_rate=job.missing_rate,
            mean_burst=job.mean_burst,
            learning_rate=settings.learning_rate,
            best_epoch=training["best_epoch"],
            best_validation_mse=training["best_validation_mse"],
            learned_prior_params=prior_params,
            parameters=result["parameters"],
            train_seconds=result["train_seconds"],
            eval_seconds=result["eval_seconds"],
            metrics=metrics,
        )
        write_json(output / "summary.json", summary_payload)
        print(
            f"[{idx}/{len(workloads)}] {job.tag} complete "
            f"({result['train_seconds']:.1f}s + {result['eval_seconds']:.1f}s, "
            f"ep={training['epochs_completed']}, conv={training['convergence_verified']})",
            flush=True,
        )
        if device.type == "cuda":
            torch.cuda.empty_cache()


def run_smoke_test(args):
    jobs = build_step2_matrix()
    seen_groups = set()
    sample = []
    # Pick 1 representative from each group/sub-backbone
    target_tags = {
        "Electricity_h96_s101_crest_ralw",
        "ETTh1_h96_s17_patch_kalman_static",
        "ETTh1_h96_s17_patch_kalman_dyn",
        "ETTh1_h96_s17_patch_learnable_beta",
        "ETTh1_r20_B4_h96_s17_patch_full",
        "ETTh1_r80_B32_h96_s17_itrans_full",
        "Weather_h96_s17_meats",
        "ETTh1_h96_s17_patch_full_first_valid",
        "ETTh1_L192_h96_s17_itrans_full",
    }
    for j in jobs:
        if j.tag in target_tags:
            sample.append(j)
            seen_groups.add(j.group)
    if len(sample) != len(target_tags):
        raise RuntimeError(f"Smoke selection mismatch: {len(sample)} vs {len(target_tags)}")

    with tempfile.TemporaryDirectory() as tmp:
        smoke_args = argparse.Namespace(**vars(args))
        smoke_args.output = Path(tmp)
        smoke_args.epochs = 1
        smoke_args.steps = 2
        smoke_args.val_windows = 8
        smoke_args.chunk_size = 16
        run_workloads(smoke_args, sample)
        for j in sample:
            s_file = Path(tmp) / j.tag / "summary.json"
            if not s_file.is_file():
                raise FileNotFoundError(f"Missing smoke summary {s_file}")
            s_data = json.loads(s_file.read_text(encoding="utf-8"))
            if j.model in {"patch_learnable_beta", "patch_kalman_dyn"} and not s_data.get("learned_prior_params"):
                raise ValueError(f"Missing learned_prior_params for {j.tag}")
    print(f"Smoke test passed for all {len(sample)} representative Step 2 jobs -> cleaned temp dir.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--val-windows", type=int, default=192)
    parser.add_argument("--eta0", type=float, default=0.5)
    parser.add_argument("--eval-batch", type=int)
    parser.add_argument("--chunk-size", type=int)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--groups", nargs="+")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--verify-no-formal-overlap", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    workloads = build_step2_matrix()
    if args.groups:
        allowed = set(args.groups)
        workloads = [w for w in workloads if w.group in allowed]
    if args.seeds:
        allowed_seeds = set(args.seeds)
        workloads = [w for w in workloads if w.seed in allowed_seeds]

    if args.verify_no_formal_overlap:
        from scripts.run_diagnostics import index_formal_checkpoints
        formal = index_formal_checkpoints()
        overlap = [
            w for w in workloads
            if w.lookback == 96 and abs(w.missing_rate - 0.5) < 1e-9 and w.mean_burst == 16
            and w.formal_key() in formal
        ]
        if overlap:
            raise AssertionError(f"Found unexpected formal checkpoint overlap: {overlap}")
        print(f"Verified {len(workloads)} Step 2 runs have ZERO overlap with {len(formal)} formal checkpoints.", flush=True)

    if args.smoke_test:
        run_smoke_test(args)
        return

    selected = partition_step2_workloads(workloads, args.worker, args.num_workers)
    if args.list:
        est = sum(_estimated_t4_seconds(w) for w in selected)
        print(f"Worker {args.worker}/{args.num_workers}: {len(selected)} runs (est {est / 60:.1f} min)")
        for w in selected:
            print(w.tag, w.group, f"est={_estimated_t4_seconds(w):.0f}s")
        return

    args.output.mkdir(parents=True, exist_ok=True)
    run_workloads(args, selected)


if __name__ == "__main__":
    main()
