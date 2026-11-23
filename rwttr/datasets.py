"""Dataset loaders, real-missingness masks, and SensorFault-Bench views for Stage 4."""

import hashlib
import io
import math
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
import torch

from rwttr.faults import (
    BurstConfig,
    LEGACY_VIEW_NAMES,
    PROTOCOLS,
    VIEWS,
    evaluation_draw,
    locf,
    make_mask,
    paired_spikes,
    recovery_mask,
)
from rwttr.engine import EVALUATION_SEED, FILENAMES, SOURCE_URLS, Settings


STAGE4_DATASETS = ("ETTh1", "Weather", "ETTm1", "Electricity", "Air-Quality")
STAGE4_FILENAMES = {
    **FILENAMES,
    "ETTm1": "ETTm1.csv",
    "Electricity": "electricity.csv",
    "Air-Quality": "beijing_air_quality.zip",
}
POLLUTANTS = ("PM2.5", "PM10", "SO2", "NO2", "CO", "O3")
SENSOR_FAULT_VIEWS = (
    "SF-Clean",
    "SF-RndSpike",
    "SF-SyncBlackout-FF",
    "SF-SubsetFrozen-Known",
    "SF-SubsetFrozen-Silent",
    "SF-RecSpike",
)


def _batch_recovery_mask(observed):
    """Return boolean mask of recovery transitions along the temporal axis (-2)."""
    rec = np.zeros_like(observed, dtype=bool)
    rec[..., 1:, :] = observed[..., 1:, :] & ~observed[..., :-1, :]
    return rec


def _load_beijing_pollutants(zip_path):
    """Load sorted 12-station x 6-pollutant hourly tensor and timestamps from Beijing Air Quality zip."""
    with zipfile.ZipFile(zip_path) as outer_zf:
        inner_name = next(n for n in outer_zf.namelist() if n.endswith(".zip"))
        with zipfile.ZipFile(io.BytesIO(outer_zf.read(inner_name))) as inner_zf:
            station_frames = []
            station_names = []
            dates = None
            for name in sorted(inner_zf.namelist()):
                if not name.endswith(".csv"):
                    continue
                df = pd.read_csv(io.BytesIO(inner_zf.read(name)))
                dt = pd.to_datetime(df[["year", "month", "day", "hour"]])
                if dates is None:
                    dates = dt
                elif not (dt == dates).all():
                    raise ValueError(f"Air-Quality timestamp mismatch in {name}.")
                station_names.append(str(df["station"].iloc[0]))
                station_frames.append(df[list(POLLUTANTS)].to_numpy(dtype=np.float64))
    values = np.concatenate(station_frames, axis=1)
    channels = [f"{st}_{pol}" for st in station_names for pol in POLLUTANTS]
    return dates, values, channels


def _run_length_summary(missing_bool):
    """Compute exact run-length distribution over a boolean (T, C) missingness array."""
    lengths = []
    rows, cols = missing_bool.shape
    for c in range(cols):
        col = missing_bool[:, c]
        if not col.any():
            continue
        padded = np.r_[False, col, False]
        starts = np.flatnonzero(~padded[:-1] & padded[1:])
        ends = np.flatnonzero(padded[:-1] & ~padded[1:])
        lengths.extend((ends - starts).tolist())
    if not lengths:
        return {"runs": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "max": 0}
    arr = np.asarray(lengths, dtype=np.int64)
    return {
        "runs": int(len(arr)),
        "mean": float(arr.mean()),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "max": int(arr.max()),
    }


class Stage4Series:
    """Unified time-series loader supporting clean benchmarks and real-missingness Air-Quality."""

    def __init__(self, root, dataset, settings):
        if dataset not in STAGE4_DATASETS:
            raise ValueError(f"Unknown Stage 4 dataset: {dataset}")
        self.dataset = dataset
        self.dataset_id = STAGE4_DATASETS.index(dataset) + 1
        self.settings = settings
        root = Path(root)
        path = root / STAGE4_FILENAMES[dataset]

        if dataset == "Air-Quality":
            dates, values, col_names = _load_beijing_pollutants(path)
            cadence = pd.Timedelta(hours=1)
            source_url = "https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data"
            has_real_missing = True
        else:
            frame = pd.read_csv(path)
            dates = pd.to_datetime(frame.pop("date"))
            col_names = list(frame.columns)
            values = frame.to_numpy(dtype=np.float64)
            cadence = (
                pd.Timedelta(hours=1)
                if dataset in {"ETTh1", "Electricity"}
                else pd.Timedelta(minutes=15)
                if dataset == "ETTm1"
                else pd.Timedelta(minutes=10)
            )
            source_url = SOURCE_URLS.get(dataset, f"local:{STAGE4_FILENAMES[dataset]}")
            has_real_missing = False

        if not dates.is_monotonic_increasing or dates.isna().any():
            raise ValueError(f"{dataset}: timestamps must be present and ordered.")
        rows, channels = values.shape
        expected_shapes = {
            "ETTh1": (17420, 7),
            "ETTm1": (69680, 7),
            "Weather": (52696, 21),
            "Electricity": (26304, 321),
            "Air-Quality": (35064, 72),
        }
        if (rows, channels) != expected_shapes[dataset]:
            raise ValueError(f"{dataset}: expected {expected_shapes[dataset]}, got {(rows, channels)}.")

        if dataset == "ETTh1":
            train_end, val_end, test_end = (8640, 11520, 14400)
        elif dataset == "ETTm1":
            train_end, val_end, test_end = (34560, 46080, 57600)
        else:
            train_end, val_end, test_end = (int(rows * 0.7), rows - int(rows * 0.2), rows)

        valid = np.isfinite(values) & (values != -9999.0)
        train = np.where(valid[:train_end], values[:train_end], np.nan)
        mean, std = np.nanmean(train, axis=0), np.nanstd(train, axis=0)
        if not np.isfinite(mean).all() or not np.isfinite(std).all():
            raise ValueError(f"{dataset}: a channel has no valid training values.")
        safe_std = np.where(std > 0, std, 1.0)
        standardized = np.where(valid, (values - mean) / safe_std, 0.0).astype(np.float32)

        self.has_real_missing = has_real_missing
        self.values = standardized
        self.observed = valid.astype(bool)
        self.phase = dates.dt.hour.to_numpy(dtype=np.int64)
        self.col_names = col_names

        broken = dates.diff().ne(cadence).to_numpy()
        broken[0] = False
        discontinuity = np.r_[0, np.cumsum(broken)]
        invalid = np.r_[0, np.cumsum(~valid.all(axis=1))]

        target_coverage = np.r_[0, np.cumsum(valid.any(axis=1))] if has_real_missing else None
        self.ids = []
        excluded, excluded_cadence = [], []
        split_bounds = ((0, train_end), (train_end, val_end), (val_end, test_end))
        for lower, upper in split_bounds:
            starts = np.arange(
                max(0, lower - settings.lookback),
                upper - settings.lookback - settings.horizon + 1,
            )
            ends = starts + settings.lookback + settings.horizon
            regular = discontinuity[ends] == discontinuity[starts + 1]
            if has_real_missing:
                # Keep windows with real lookback missingness as long as horizon has >= 1 observed value.
                has_tgt = target_coverage[ends] > target_coverage[starts + settings.lookback]
                keep = regular & has_tgt
                excluded.append(int((~has_tgt).sum()))
            else:
                clean = invalid[ends] == invalid[starts]
                keep = clean & regular
                excluded.append(int((~clean).sum()))
            self.ids.append(starts[keep])
            excluded_cadence.append(int((~regular).sum()))

        meta = {
            "dataset": dataset,
            "source": source_url,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "channels": channels,
            "target_split_end_exclusive": [train_end, val_end, test_end],
            "excluded_native_invalid_windows": excluded,
            "source_cadence_breaks": int(broken.sum()),
            "excluded_additional_cadence_windows": excluded_cadence,
            "available_windows": list(map(len, self.ids)),
            "has_real_missing": has_real_missing,
            "train_mean": mean.tolist(),
            "train_std": std.tolist(),
        }
        if has_real_missing:
            meta["native_missing_rate_by_split"] = {
                name: float(1.0 - self.observed[a:b].mean())
                for name, (a, b) in zip(("train", "val", "test"), split_bounds)
            }
            meta["native_missing_runs_test"] = _run_length_summary(~self.observed[val_end:test_end])
        self.meta = meta

    def selected_ids(self, split):
        requested = self.settings.val_windows if split == 1 else self.settings.test_windows
        available = self.ids[split]
        if len(available) <= requested:
            return available
        return available[np.linspace(0, len(available) - 1, requested, dtype=np.int64)]

    def windows(self, starts):
        cfg = self.settings
        past = starts[:, None] + np.arange(cfg.lookback)
        future = starts[:, None] + cfg.lookback + np.arange(cfg.horizon)
        return (
            self.values[past],
            self.observed[past],
            self.values[future],
            self.observed[future],
            self.phase[starts],
        )


def train_batch_stage4(series, burst, rng, device):
    """Sample one training batch supporting both complete and native-missing series."""
    starts = rng.choice(series.ids[0], size=series.settings.batch, replace=True)
    clean, base_obs, target, target_obs, phase = series.windows(starts)
    synth_masks = np.stack([make_mask(burst, clean.shape[1:], rng) for _ in starts])
    masks = base_obs & synth_masks if series.has_real_missing else synth_masks
    values = clean.copy()
    view_index = int(rng.integers(len(VIEWS)))
    if view_index:
        for row, mask in enumerate(masks):
            pair = paired_spikes(burst, mask, rng, "original")
            values[row] += pair[view_index - 1]
    if series.has_real_missing:
        values = np.where(masks, values, 0.0)
    tensors = tuple(
        torch.as_tensor(a, device=device)
        for a in (values, masks, clean, base_obs, phase, target, target_obs)
    )
    return tensors


def make_evaluation_stage4(series, burst, split, device, *, ids=None, protocols=PROTOCOLS):
    """Build deterministic Stage 4 evaluation set (synthetic burst/spikes + native missingness if present)."""
    streaming = ids is not None
    if ids is None:
        ids = series.selected_ids(split)
    clean, base_obs, target, target_obs, phase = series.windows(ids)
    masks = np.empty(clean.shape, dtype=bool)
    views = {protocol: np.empty((2, *clean.shape), dtype=np.float32) for protocol in protocols}
    exposure = {protocol: [0, 0, 0] for protocol in protocols}

    for index, sample_id in enumerate(ids):
        synth_obs, seed = evaluation_draw(
            burst, clean.shape[1:], EVALUATION_SEED, series.dataset_id, split, int(sample_id)
        )
        observed = (base_obs[index] & synth_obs) if series.has_real_missing else synth_obs
        masks[index] = observed
        recovered = recovery_mask(observed)
        for protocol in protocols:
            recovery, random, count, extra = paired_spikes(
                burst, observed, np.random.default_rng(seed), protocol
            )
            rec_vals = clean[index] + recovery
            rnd_vals = clean[index] + random
            if series.has_real_missing:
                rec_vals = np.where(observed, rec_vals, 0.0)
                rnd_vals = np.where(observed, rnd_vals, 0.0)
            views[protocol][0, index] = rec_vals
            views[protocol][1, index] = rnd_vals
            exposure[protocol][0] += count
            exposure[protocol][1] += extra
            exposure[protocol][2] += int(np.count_nonzero(random[recovered]))

    clean_pb = np.where(masks, clean, 0.0) if series.has_real_missing else clean
    recovered = masks[:, 1:] & ~masks[:, :-1]
    sample_has_recovery = recovered.any(axis=(1, 2))
    cfg = series.settings
    has_blackout = (~masks.reshape(len(ids), -1, cfg.patch, masks.shape[-1]).any(2)).any(axis=(1, 2))
    tail = 1 - masks[:, -2 * cfg.patch :].mean(axis=(1, 2))
    worst = np.lexsort((ids, -tail))[: math.ceil(0.2 * len(ids))]
    absent = ~masks

    out = {
        "ids": ids,
        "values": torch.as_tensor(clean_pb, device=device),
        "clean_full": torch.as_tensor(clean, device=device),
        "base_obs": torch.as_tensor(base_obs, device=device),
        "target": torch.as_tensor(target, device=device),
        "target_obs": torch.as_tensor(target_obs, device=device),
        "phase": torch.as_tensor(phase, device=device),
        "mask": torch.as_tensor(masks, device=device),
        "worst": worst,
        "tail_missing_fraction": tail,
        "recovery": sample_has_recovery,
        "blackout": has_blackout,
        "views": {p: torch.as_tensor(views[p], device=device) for p in protocols},
        "meta": {
            "windows": len(ids),
            "missing_rate": float(absent.mean()),
            "evaluable_target_fraction": float(target_obs.mean()),
            "recovery_events": int(recovered.sum()),
        },
    }

    if series.has_real_missing:
        native_rec_mask = _batch_recovery_mask(base_obs)
        if streaming:
            nat_rec, nat_rnd = np.zeros_like(clean), np.zeros_like(clean)
            for i, sample_id in enumerate(ids):
                rng_nat = np.random.default_rng(np.random.SeedSequence(
                    [EVALUATION_SEED, series.dataset_id, split, 901, int(sample_id)]
                ))
                n_sp = int(native_rec_mask[i].sum())
                amplitude = rng_nat.normal(0.0, burst.spike_std, size=n_sp).astype(np.float32)
                nat_rec[i][native_rec_mask[i]] = amplitude
                candidates = np.flatnonzero(base_obs[i])
                points = rng_nat.choice(candidates, size=n_sp, replace=False)
                nat_rnd[i].reshape(-1)[points] = amplitude
        else:
            rng_nat = np.random.default_rng(
                np.random.SeedSequence([EVALUATION_SEED, series.dataset_id, split, 901])
            )
            nat_rec = np.zeros_like(clean)
            nat_rnd = np.zeros_like(clean)
            n_total = int(native_rec_mask.sum())
            if n_total > 0:
                amp_all = rng_nat.normal(0.0, burst.spike_std, size=n_total).astype(np.float32)
                nat_rec[native_rec_mask] = amp_all
                offset = 0
                for i in range(len(ids)):
                    n_sp = int(native_rec_mask[i].sum())
                    if n_sp == 0:
                        continue
                    cand = np.flatnonzero(base_obs[i])
                    chosen = rng_nat.choice(cand, size=n_sp, replace=False)
                    nat_rnd[i].reshape(-1)[chosen] = amp_all[offset : offset + n_sp]
                    offset += n_sp
        clean_nat = np.where(base_obs, clean, 0.0)
        out["native"] = {
            "AQ-Native": (
                torch.as_tensor(clean_nat, device=device),
                torch.as_tensor(base_obs, device=device),
            ),
            "AQ-Native+RecSpike": (
                torch.as_tensor(clean_nat + nat_rec, device=device),
                torch.as_tensor(base_obs, device=device),
            ),
            "AQ-Native+RndSpike": (
                torch.as_tensor(clean_nat + nat_rnd, device=device),
                torch.as_tensor(base_obs, device=device),
            ),
            "has_native_miss": (~base_obs).any(axis=(1, 2)),
            "has_native_rec": native_rec_mask.any(axis=(1, 2)),
        }
        out["meta"]["native_windows_with_missing"] = int((~base_obs).any(axis=(1, 2)).sum())
        out["meta"]["native_windows_with_recovery"] = int(native_rec_mask.any(axis=(1, 2)).sum())
    return out


def make_sensor_fault_bench(series, eval_data, device, burst_len=16, missing_rate=0.5, spike_rate=0.03,
                            *, stable_window_seeds=False):
    """Build SensorFault-Bench stress views from clean test windows (or native obs if Air-Quality)."""
    base_obs_np = eval_data["base_obs"].cpu().numpy()
    clean_np = np.where(base_obs_np, eval_data["clean_full"].cpu().numpy(), 0.0)
    n_win, length, channels = clean_np.shape
    seed = EVALUATION_SEED + series.dataset_id * 100
    rng = np.random.default_rng(seed)
    window_rngs = (
        [np.random.default_rng(np.random.SeedSequence([seed, int(sample_id)]))
         for sample_id in eval_data["ids"]] if stable_window_seeds else None
    )
    burst = BurstConfig(missing_rate, burst_len)
    spike_amp = 3.5

    # 1. Clean view
    clean_mask = base_obs_np.copy()
    views = {"SF-Clean": (torch.as_tensor(clean_np, device=device), torch.as_tensor(clean_mask, device=device))}

    # 2. Independent random impulsive spikes on observed steps (unflagged: mask stays observed)
    signs = np.array([-1.0, 1.0], dtype=np.float32)
    if window_rngs is None:
        rnd_mask = rng.random(clean_np.shape) < spike_rate
        rnd_signs = rng.choice(signs, size=clean_np.shape)
    else:
        rnd_mask = np.stack([r.random((length, channels)) < spike_rate for r in window_rngs])
        rnd_signs = np.stack([r.choice(signs, size=(length, channels)) for r in window_rngs])
    rnd_mask &= clean_mask
    rnd_vals = clean_np + np.where(rnd_mask, spike_amp * rnd_signs, 0.0)
    views["SF-RndSpike"] = (torch.as_tensor(rnd_vals, device=device), torch.as_tensor(clean_mask, device=device))

    # 3. Synchronous all-channel continuous blackout, forward-filled values, known outage mask
    draw_rngs = window_rngs if window_rngs is not None else [rng] * n_win
    sync_1ch = np.stack([make_mask(burst, (length, 1), r) for r in draw_rngs], axis=0)
    sync_mask = np.broadcast_to(sync_1ch, clean_np.shape).copy() & clean_mask
    sync_ff = locf(clean_np, sync_mask)
    views["SF-SyncBlackout-FF"] = (
        torch.as_tensor(sync_ff, device=device),
        torch.as_tensor(sync_mask, device=device),
    )

    # 4. Subset frozen faults (~30% of channels per window, min 1), tested both known-mask & silent
    n_fault_ch = max(1, math.ceil(0.3 * channels))
    sub_obs = clean_mask.copy()
    for i, window_rng in enumerate(draw_rngs):
        fault_chs = window_rng.choice(channels, size=n_fault_ch, replace=False)
        ch_mask = make_mask(burst, (length, n_fault_ch), window_rng)
        sub_obs[i, :, fault_chs] &= ch_mask.T
    sub_frozen = locf(clean_np, sub_obs)
    views["SF-SubsetFrozen-Known"] = (
        torch.as_tensor(sub_frozen, device=device),
        torch.as_tensor(sub_obs, device=device),
    )
    views["SF-SubsetFrozen-Silent"] = (
        torch.as_tensor(sub_frozen, device=device),
        torch.as_tensor(clean_mask, device=device),
    )

    # 5. Paired recovery-spike on synchronous blackout transitions
    rec_pos = _batch_recovery_mask(sync_mask)
    rec_signs = (rng.choice(signs, size=clean_np.shape) if window_rngs is None else
                 np.stack([r.choice(signs, size=(length, channels)) for r in window_rngs]))
    rec_vals = np.where(sync_mask, clean_np, sync_ff)
    rec_vals[rec_pos] += spike_amp * rec_signs[rec_pos]
    views["SF-RecSpike"] = (torch.as_tensor(rec_vals, device=device), torch.as_tensor(sync_mask, device=device))
    return views
