"""ETTh1 experiment using the pinned upstream SensorFault-Bench evaluation."""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = str(_Path(__file__).resolve().parents[1])
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch

from rwttr.datasets import BurstConfig, train_batch_stage4
from rwttr.engine import Settings, write_json
from rwttr.runner import build_stage4_model
from rwttr.training import train_to_validation

UPSTREAM = "f8f99f57d98e0f4780003a3c5512370e185b2aa6"
SCENARIOS = ("drift", "attenuation", "noise", "spike", "time_stretch", "time_compress",
             "stuck_sensor", "missing_data")
MODELS = ("patch_linear", "patch_hard", "patch_full", "itrans_linear", "itrans_full",
          "dlinear", "timeflies", "crib", "crest_ralw")
CHANNELS = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]


class OfficialETTh1:
    def __init__(self, path, settings):
        frame = pd.read_csv(path, float_precision="round_trip")
        frame = frame.astype({col: "float32" for col in CHANNELS})
        self.bounds = (int(len(frame) * .6), int(len(frame) * .8), len(frame))
        train = frame.iloc[:self.bounds[0]][CHANNELS]
        self.mean, self.std = train.mean(), train.std().replace(0, 1)
        self.values = ((frame[CHANNELS] - self.mean) / self.std).to_numpy(np.float32)
        self.observed = np.ones(self.values.shape, dtype=bool)
        self.phase = pd.to_datetime(frame["date"]).dt.hour.to_numpy(dtype=np.int64)
        self.ids = [np.arange(start, end - settings.lookback - settings.horizon + 1)
                    for start, end in zip((0, *self.bounds), self.bounds)]
        self.settings = settings
        self.has_real_missing = False
        self.dataset_id = 1

    def windows(self, starts):
        past = starts[:, None] + np.arange(self.settings.lookback)
        future = starts[:, None] + self.settings.lookback + np.arange(self.settings.horizon)
        return (self.values[past], self.observed[past], self.values[future],
                self.observed[future], self.phase[starts])


def upstream_operators(path):
    revision = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    if revision != UPSTREAM:
        raise ValueError(f"Unexpected upstream SensorFault-Bench revision {revision}")
    sys.path.insert(0, str(path))
    try:
        from data.perturbations import PERTURBATION_REGISTRY
        from data.samplers import sample_validated_severity, uniform_severity
        from utils.rng import derive_seed
    finally:
        sys.path.pop(0)
    operators = []
    for name in SCENARIOS:
        cls = PERTURBATION_REGISTRY[name]
        operators.append(cls() if cls.channel_scope == "all" else cls(channel_frac=0.5))
    return operators, sample_validated_severity, uniform_severity, derive_seed


def fault_inputs(source, operators, test_seed, upstream):
    perturbers, sample_severity, uniform, derive_seed = upstream
    inputs = torch.from_numpy(source[0])
    target = torch.from_numpy(source[2])
    scenarios = np.empty((len(operators), *inputs.shape), dtype=np.float32)
    severities = np.empty((len(operators), len(inputs)), dtype=np.float64)
    for scenario_index, operator in enumerate(perturbers):
        for sample_id, (x, y) in enumerate(zip(inputs, target)):
            key = f"degradation:scenario:{scenario_index}:sample:{sample_id}"
            rng = torch.Generator().manual_seed(derive_seed(test_seed, key))
            severity = sample_severity(uniform, rng, context=operators[scenario_index])
            perturbed, target_after, _ = operator(x.clone(), y.clone(), severity, rng,
                                                  list(range(len(CHANNELS))), [],
                                                  channel_count_mode="severity",
                                                  channel_count_value=severity)
            if not torch.equal(y, target_after):
                raise ValueError("Sensor fault altered the target")
            scenarios[scenario_index, sample_id] = perturbed.numpy()
            severities[scenario_index, sample_id] = severity
    return scenarios, severities


@torch.no_grad()
def predict_mse(model, values, target, phase, batch_size, device):
    sample_errors = []
    for start in range(0, len(values), batch_size):
        sl = slice(start, start + batch_size)
        x, y, p = (torch.as_tensor(array[sl], device=device) for array in (values, target, phase))
        pred, _, _ = model(x, torch.ones_like(x, dtype=torch.bool), p)
        sample_errors.append((pred - y).square().mean(dim=(1, 2)).cpu().numpy())
    return np.concatenate(sample_errors)


def clean_batches(series, anchors, generator, device):
    order = torch.randperm(len(anchors), generator=generator).numpy()
    batch = series.settings.batch
    for start in range(0, len(anchors) - batch + 1, batch):
        windows = series.windows(anchors[order[start:start + batch]])
        x, valid, y, _, phase = (torch.as_tensor(array, device=device) for array in windows)
        yield x, valid, x, None, phase, y, None


def run(args):
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    settings = Settings(args.epochs, args.train_samples // 16, 16, args.val_samples,
                        args.test_samples, learning_rate=args.learning_rate)
    series = OfficialETTh1(args.data, settings)
    upstream = upstream_operators(args.upstream)
    val_ids = np.random.default_rng(args.train_data_seed + 1).choice(series.ids[1], args.val_samples)
    test_ids = np.random.default_rng(args.eval_data_seed).choice(series.ids[2], args.test_samples)
    val_x, _, val_y, _, val_phase = series.windows(val_ids)
    test = series.windows(test_ids)
    fault_x, severity = fault_inputs(test, SCENARIOS, args.eval_data_seed, upstream)
    print(f"Prepared {len(test_ids)} paired anchors and {len(SCENARIOS)} fault scenarios", flush=True)
    device = torch.device(args.device)
    for condition in args.conditions:
        for seed in args.seeds:
            for name in args.models:
                output = root / f"{condition}_{name}_s{seed}"
                output.mkdir(exist_ok=True)
                config = dict(upstream_revision=UPSTREAM, settings=asdict(settings),
                              dataset_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(),
                              split_end_exclusive=series.bounds, train_data_seed=args.train_data_seed,
                              validation_seed=args.train_data_seed + 1, test_seed=args.eval_data_seed,
                              fault_seed=args.eval_data_seed,
                              condition=condition, seed=seed, model=name, patience=args.patience,
                              sample_counts=[args.train_samples, args.val_samples, args.test_samples],
                              consistency_weight=0.1 if name == "crib" and condition == "robust" else 0.0,
                              eta0=args.eta0 if name.endswith("_full") else None, scenarios=SCENARIOS)
                if (output / "result.json").exists():
                    if json.loads((output / "config.json").read_text()) != json.loads(json.dumps(config)):
                        raise ValueError(f"Run configuration differs from saved result at {output}")
                    continue
                write_json(output / "config.json", config)
                torch.manual_seed(seed)
                model = build_stage4_model(name, len(CHANNELS), settings, eta0=args.eta0,
                                           fast_solve=False, cudagraph_scan=False).to(device)
                generator = torch.Generator().manual_seed(seed)
                rng = np.random.default_rng(np.random.SeedSequence([seed, series.dataset_id, 50, 16]))
                anchors = np.random.default_rng(args.train_data_seed).choice(series.ids[0], args.train_samples)
                burst = BurstConfig(.5, 16)

                def batches():
                    if condition == "clean":
                        yield from clean_batches(series, anchors, generator, device)
                    else:
                        for _ in range(settings.steps):
                            yield train_batch_stage4(series, burst, rng, device)

                def validate(current):
                    return predict_mse(current, val_x, val_y, val_phase, settings.batch, device).mean()

                started = time.perf_counter()
                if args.reuse_training:
                    previous = args.reuse_training / output.name
                    before = json.loads((previous / "config.json").read_text(encoding="utf-8"))
                    comparable = set(config) - {"test_seed", "fault_seed"}
                    if any(before.get(key) != json.loads(json.dumps(config[key])) for key in comparable):
                        raise ValueError(f"Training provenance differs at {previous}")
                    training = json.loads((previous / "result.json").read_text(encoding="utf-8"))["training"]
                    weight_file = previous / "model.pt"
                    model.load_state_dict(torch.load(weight_file, map_location=device, weights_only=True))
                    model.eval()
                    for filename in ("model.pt", "history.json"):
                        shutil.copyfile(previous / filename, output / filename)
                else:
                    training = train_to_validation(model, settings, device, output, batches, validate,
                                                   patience=args.patience, official_clean=True,
                                                   cosine=False, amp=False,
                                                   crib_consistency=name == "crib" and condition == "robust")
                clean_errors = predict_mse(model, test[0], test[2], test[4], settings.batch, device)
                errors = np.stack([predict_mse(model, x, test[2], test[4], settings.batch, device)
                                   for x in fault_x])
                metrics = score_ratios(clean_errors, errors)
                np.savez_compressed(output / "anchors.npz", sample_ids=test_ids, severity=severity,
                                    clean_mse=clean_errors, fault_mse=errors)
                write_json(output / "result.json", dict(status="complete", training=training,
                                                         wall_seconds=time.perf_counter() - started, **metrics))
                print(f"{output.name} complete, D_w={metrics['D_w']:.6f}", flush=True)


def score_ratios(clean, faults):
    clean_mean = float(clean.mean(dtype=np.float64))
    if not math.isfinite(clean_mean) or clean_mean <= 0.0 or not np.isfinite(faults).all():
        raise FloatingPointError("Invalid benchmark MSE")
    fault_mean = faults.mean(axis=1, dtype=np.float64)
    ratios = fault_mean / clean_mean
    return dict(mse_clean=clean_mean, fault_metrics={name: dict(mse=float(mse), ratio=float(ratio))
                                                    for name, mse, ratio in zip(SCENARIOS, fault_mean, ratios)},
                D_w=float(ratios.max()), D_mean=float(ratios.mean()),
                worst_scenario=SCENARIOS[int(ratios.argmax())])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/ETTh1.csv"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--conditions", nargs="+", choices=("clean", "robust"), default=("clean", "robust"))
    parser.add_argument("--seeds", nargs="+", type=int, default=(17, 43, 89))
    parser.add_argument("--train-data-seed", type=int, default=42)
    parser.add_argument("--eval-data-seed", type=int, default=42)
    parser.add_argument("--reuse-training", type=Path)
    parser.add_argument("--train-samples", type=int, default=10000)
    parser.add_argument("--val-samples", type=int, default=3000)
    parser.add_argument("--test-samples", type=int, default=10000)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=0.0005)
    parser.add_argument("--eta0", type=float, choices=(0.0, 0.5), required=True)
    parser.add_argument("--device", default="cuda")
    run(parser.parse_args())
