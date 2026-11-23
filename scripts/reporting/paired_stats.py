"""Confidence intervals for paired full-window results with overlapping horizons."""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = str(_Path(__file__).resolve().parents[2])
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import ttest_rel

from scripts.train_forecast import BOOTSTRAP_SEED, formal_budget, matrix, trial_seeds
from scripts.reporting.validate_runs import validate_fixed_budget


def paired_ci(differences, block_length, *, resamples=2000, seed=BOOTSTRAP_SEED):
    """Resample paired time blocks conditional on the selected seed pairs."""
    window_differences = differences.mean(axis=0, dtype=np.float64)
    n_windows = window_differences.size
    length = min(block_length, n_windows)
    blocks, tail = divmod(n_windows, length)
    cumulative = np.pad(np.cumsum(window_differences), (1, 0))
    rng = np.random.default_rng(seed)
    starts = rng.integers(n_windows - length + 1, size=(resamples, blocks + bool(tail)))
    complete = starts[:, :blocks]
    totals = (cumulative[complete + length] - cumulative[complete]).sum(axis=1)
    if tail:
        last = starts[:, -1]
        totals += cumulative[last + tail] - cumulative[last]
    return np.percentile(totals / n_windows, (2.5, 97.5))


def seed_statistics(full, control):
    differences = control - full
    relative = np.divide(differences, control, out=np.full_like(full, np.nan), where=control != 0)
    if np.all(differences == differences[0]):
        pvalue = 1.0 if differences[0] == 0 else None
    else:
        pvalue = float(ttest_rel(control, full).pvalue)
    return dict(model_mean=float(full.mean()), model_std=float(full.std(ddof=1)),
                control_mean=float(control.mean()), control_std=float(control.std(ddof=1)),
                relative_improvement_pct=float(100 * relative.mean()) if np.isfinite(relative).all() else None,
                wins=int((differences > 0).sum()), win_rate=float((differences > 0).mean()),
                paired_t_p=pvalue)


def collect(roots):
    groups = {}
    expected = set(matrix())
    for path in sorted({p.resolve() for root in roots for p in root.glob('*/result.json')}):
        result = json.loads(path.read_text(encoding='utf-8'))
        config = json.loads(path.with_name('config.json').read_text(encoding='utf-8'))
        if result['status'] != 'complete':
            continue
        key = (config['dataset'], config['horizon'], config['model'])
        budget = formal_budget(config['dataset'])
        if (key[0], key[1], key[2], config['seed']) not in expected:
            raise ValueError(f'Trial does not belong to the upgraded matrix: {path}')
        if (config['eta0'], config['evaluation_seed'], config['bootstrap_seed']) != (0.5, 131, BOOTSTRAP_SEED):
            raise ValueError(f'Unexpected formal settings at {path}')
        actual = {field: config[field] for field in ('patience', 'eval_batch', 'chunk_size')}
        actual['epochs'] = config['settings']['epochs']
        if actual != budget or config['cosine_t_max'] != budget['epochs']:
            raise ValueError(f'Forecast does not match the locked formal budget at {path}')
        validate_fixed_budget(path.parent, result, config)
        entries = groups.setdefault(key, {})
        if config['seed'] in entries:
            raise ValueError(f'Duplicate Task 3 result for {key}, s{config["seed"]}')
        entries[config['seed']] = path.with_name('windows.npz')
        with np.load(entries[config['seed']]) as arrays:
            ids, views = arrays['ids'], arrays['views']
            if len(ids) != result['windows'] or len(ids) != config['series']['available_windows'][2]:
                raise ValueError(f'Incomplete test windows at {path}')
            if not len(ids) or not np.all(ids[1:] > ids[:-1]) or len(set(views)) != len(views):
                raise ValueError(f'Invalid window or view identifiers at {path}')
            for metric in ('mae', 'mse'):
                errors = arrays[metric]
                if errors.shape != (len(views), len(ids)) or not np.isfinite(errors).all():
                    raise ValueError(f'Invalid {metric} at {path}')
                saved = [result['metrics'][view][metric] for view in views]
                if not np.allclose(errors.mean(axis=1, dtype=np.float64), saved, rtol=0, atol=1e-12):
                    raise ValueError(f'{metric} disagrees with the raw window errors at {path}')
    return groups


def summarize(groups):
    for (dataset, horizon, model), entries in sorted(groups.items()):
        if not model.endswith('_full'):
            continue
        for reference in ('first', 'hard', 'linear', 'crib', 'timeflies', 'crest_ralw', 'dlinear'):
            control = f'{model.split("_")[0]}_{reference}' if reference in ('first', 'hard', 'linear') else reference
            peers = groups.get((dataset, horizon, control), {})
            expected_seeds = set(trial_seeds(dataset, horizon, model)) & set(trial_seeds(dataset, horizon, control))
            if not expected_seeds <= entries.keys() & peers.keys():
                continue
            all_differences = {'mae': [], 'mse': []}
            all_means = {metric: [] for metric in all_differences}
            base_ids = base_views = None
            for seed in sorted(expected_seeds):
                with np.load(entries[seed]) as full, np.load(peers[seed]) as other:
                    for field in ('ids', 'views'):
                        if not np.array_equal(full[field], other[field]):
                            raise ValueError(f'Unmatched {field} in {dataset} H={horizon}, {model}/{control}, {seed}')
                    if base_ids is not None and (not np.array_equal(base_ids, full['ids']) or
                                                 not np.array_equal(base_views, full['views'])):
                        raise ValueError(f'Incompatible windows across seeds for {dataset} H={horizon}')
                    base_ids, base_views = full['ids'], full['views']
                    if not len(base_ids) or not np.all(base_ids[1:] > base_ids[:-1]):
                        raise ValueError(f'Unsorted or repeated windows for {dataset} H={horizon}')
                    for metric, rows in all_differences.items():
                        model_errors, control_errors = full[metric], other[metric]
                        if any(x.shape != (len(base_views), len(base_ids)) or not np.isfinite(x).all()
                               for x in (model_errors, control_errors)):
                            raise ValueError(f'Invalid window errors for {dataset} H={horizon}, seed {seed}')
                        rows.append(control_errors.astype(np.float64) - model_errors)
                        all_means[metric].append([model_errors.mean(axis=1, dtype=np.float64),
                                                  control_errors.mean(axis=1, dtype=np.float64)])
            for metric, rows in all_differences.items():
                diffs = np.stack(rows, axis=1)
                means = np.stack(all_means[metric], axis=-1)
                for view, view_differences, (model_means, control_means) in zip(
                        base_views, diffs, means.transpose(1, 0, 2)):
                    low, high = paired_ci(view_differences, horizon)
                    yield dict(dataset=dataset, horizon=horizon, model=model, control=control, view=view,
                               metric=metric, seed_count=len(expected_seeds), windows=len(base_ids),
                               mean_improvement=view_differences.mean(), ci95_low=low, ci95_high=high,
                               **seed_statistics(model_means, control_means),
                               seeds='/'.join(map(str, sorted(expected_seeds))),
                               block_windows=min(horizon, len(base_ids)), bootstrap_resamples=2000,
                               bootstrap_seed=BOOTSTRAP_SEED)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    rows = list(summarize(collect([args.root])))
    if not rows:
        raise SystemExit('No converged groups with the complete matched seed set.')
    with args.output.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
