"""Aggregate converged official SensorFault-Bench results across paired seeds."""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = str(_Path(__file__).resolve().parents[2])
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)
import argparse
import csv
from itertools import product
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from scripts.eval_sensorfault import MODELS, SCENARIOS, UPSTREAM, score_ratios

SEEDS = (17, 43, 89)
CONDITIONS = ('clean', 'robust')


def collect(roots, *, require_complete=False):
    expected = {(condition, model, seed): f'{condition}_{model}_s{seed}'
                for condition, model, seed in product(CONDITIONS, MODELS, SEEDS)}
    records = {}
    reference_ids = reference_severity = None
    for key, trial in expected.items():
        paths = {root.resolve() / trial for root in roots if (root / trial / 'result.json').is_file()}
        if not paths and not require_complete:
            continue
        if len(paths) != 1:
            raise ValueError(f'{trial}: expected exactly one result, found {len(paths)}')
        path, = paths
        config = json.loads((path / 'config.json').read_text(encoding='utf-8'))
        if (config['condition'], config['model'], config['seed']) != key or config['upstream_revision'] != UPSTREAM:
            raise ValueError(f'{trial}: configuration differs from the plan')
        if (config['test_seed'], config['fault_seed'], config['validation_seed']) != (42, 42, 43):
            raise ValueError(f'{trial}: expected canonical seed 42 and validation seed 43')
        result = json.loads((path / 'result.json').read_text(encoding='utf-8'))
        if result['status'] != 'complete' or not result['training']['convergence_verified']:
            if require_complete:
                raise ValueError(f'{trial}: convergence unverified')
            continue
        with np.load(path / 'anchors.npz') as arrays:
            ids, severity = arrays['sample_ids'], arrays['severity']
            if ids.shape != (10000,) or severity.shape != (len(SCENARIOS), 10000):
                raise ValueError(f'{trial}: unexpected sample or severity count')
            if reference_ids is None:
                reference_ids, reference_severity = ids, severity
            if not np.array_equal(reference_ids, ids) or not np.array_equal(reference_severity, severity):
                raise ValueError(f'{trial}: anchors or fault severities differ')
            clean, fault = arrays['clean_mse'], arrays['fault_mse']
            if clean.shape != ids.shape or fault.shape != severity.shape:
                raise ValueError(f'{trial}: invalid MSE values')
            computed = score_ratios(clean, fault)
            for field, value in computed.items():
                if result[field] != value:
                    raise ValueError(f'{trial}: {field} disagrees with the raw anchor errors')
            faults = computed['fault_metrics']
            records[key] = {'clean_mse': computed['mse_clean'],
                            'worst_fault_mse': faults[computed['worst_scenario']]['mse'],
                            'sync_gap_mse': faults['missing_data']['mse'],
                            'D_w': computed['D_w'], 'D_mean': computed['D_mean'],
                            **{f'{s}_mse': faults[s]['mse'] for s in SCENARIOS},
                            **{f'{s}_mse_ratio': faults[s]['ratio'] for s in SCENARIOS}}
    return records


def summarize(records):
    for condition, model in product(CONDITIONS, MODELS):
        if not all((condition, model, seed) in records for seed in SEEDS):
            continue
        trials = [records[condition, model, seed] for seed in SEEDS]
        for metric in trials[0]:
            values = [trial[metric] for trial in trials]
            yield dict(condition=condition, model=model, metric=metric, n=len(SEEDS),
                       mean=mean(values), std=stdev(values),
                       **{f'seed_{seed}': value for seed, value in zip(SEEDS, values)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('roots', nargs='+', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--partial', action='store_true')
    args = parser.parse_args()
    rows = list(summarize(collect(args.roots, require_complete=not args.partial)))
    if not rows:
        raise SystemExit('No complete three-seed groups.')
    with args.output.open('w', encoding='utf-8', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
