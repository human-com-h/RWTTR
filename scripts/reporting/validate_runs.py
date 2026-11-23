"""Check one returned trial batch against its assigned trial plan."""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = str(_Path(__file__).resolve().parents[2])
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)
import argparse
import json
import math
from pathlib import Path
import zipfile

import numpy as np


def choices(job):
    args = job['args']
    return {args[index]: args[index + 1] for index in range(0, len(args), 2)}


def validate_fixed_budget(path, result, config):
    """Verify either patience-based stopping or a completed cosine budget."""
    training = result['training']
    history = json.loads((path / 'history.json').read_text(encoding='utf-8'))
    settings = config['settings']
    budget, steps = settings['epochs'], settings['steps']
    patience = config['patience']
    completed = training['epochs_completed']
    if config['cosine_t_max'] != budget or not 1 <= completed <= budget or len(history) != completed:
        raise ValueError('invalid cosine budget or training history length')
    best = 0
    for epoch, row in enumerate(history, 1):
        lr = settings['learning_rate'] * (1 + math.cos(math.pi * (epoch - 1) / budget)) / 2
        if (row['epoch'] != epoch or row['steps'] != epoch * steps
                or not math.isclose(row['lr'], lr, rel_tol=1e-9, abs_tol=1e-12)
                or not math.isfinite(row['validation_mse'])):
            raise ValueError('invalid epoch, step, learning-rate schedule or validation loss')
        if row['validation_mse'] < history[best]['validation_mse']:
            best = epoch - 1
        if epoch < completed and epoch - best - 1 >= patience:
            raise ValueError('training continued after reaching early-stopping patience')
    if (training['best_epoch'] != best + 1
            or training['best_validation_mse'] != history[best]['validation_mse']
            or training['total_steps'] != completed * steps):
        raise ValueError('checkpoint selection or step total disagrees with training history')
    if completed < budget and completed - best - 1 < patience:
        raise ValueError('training ended before reaching patience or the cosine budget')
    return 'budget' if completed == budget else 'early_stop'


def validate(root, plan, *, fixed_budget=False):
    failures = []
    for worker_index, jobs in enumerate(plan['workers']):
        state = root / f'worker{worker_index}.json'
        if not state.is_file():
            failures.append(f'Missing worker state {state.name}')
            continue
        records = json.loads(state.read_text(encoding='utf-8'))
        if [item['job'] for item in records] != jobs:
            failures.append(f'Worker {worker_index} returned a different assignment')
            continue
        for item in records:
            job = item['job']
            args = choices(job)
            profile = job['profile']
            model = args['--models']
            seed = int(args['--seeds'])
            if profile == 'main':
                trial = f"{args['--datasets']}_h{args['--horizons']}_s{seed}_{model}"
            else:
                trial = f"{args['--conditions']}_{model}_s{seed}"
            path = root / profile / trial
            try:
                if item['returncode']:
                    raise ValueError(f"worker exit code {item['returncode']}")
                result = json.loads((path / 'result.json').read_text(encoding='utf-8'))
                config = json.loads((path / 'config.json').read_text(encoding='utf-8'))
                if result['status'] != 'complete':
                    raise ValueError('training incomplete')
                if fixed_budget and profile == 'main' and not job.get('measurement_only'):
                    validate_fixed_budget(path, result, config)
                elif not job.get('measurement_only') and not result['training']['convergence_verified']:
                    raise ValueError('training convergence unverified')
                eta0 = float(args['--eta0']) if profile == 'main' or model.endswith('_full') else None
                if (config['model'], config['seed'], config['eta0']) != (model, seed, eta0):
                    raise ValueError('model, seed or eta0 differs from the plan')
                if not (path / 'history.json').is_file():
                    raise ValueError('missing training curve')
                if profile == 'main':
                    if (config['dataset'], config['horizon']) != (args['--datasets'], int(args['--horizons'])):
                        raise ValueError('dataset or horizon differs from the plan')
                    with np.load(path / 'windows.npz') as arrays:
                        if (len(arrays['ids']) != result['windows'] or
                                not np.all(arrays['ids'][1:] > arrays['ids'][:-1])):
                            raise ValueError('invalid rolling window identifiers')
                        if result['windows'] != config['series']['available_windows'][2]:
                            raise ValueError('did not evaluate every available test window')
                        if any(not np.isfinite(arrays[metric]).all() for metric in ('mae', 'mse')):
                            raise ValueError('nonfinite rolling errors')
                        if config['horizon'] > 96 and set(arrays['views']) != {
                            'fixed-rate/Pure-Blackout', 'fixed-rate/Random-Spike', 'fixed-rate/Recovery-Spike'
                        }:
                            raise ValueError('unexpected long-horizon views')
                    if '--eval-batch' in args:
                        if (config['eval_batch'], config['chunk_size'], config['cosine_t_max'], config['patience']) != (
                            int(args['--eval-batch']), int(args['--chunk-size']), int(args['--epochs']), int(args['--patience'])
                        ):
                            raise ValueError('calibration settings differ from the plan')
                        if any(result['cuda_memory_bytes'][stage]['allocated'] <= 0 for stage in ('train', 'eval')):
                            raise ValueError('missing CUDA peak memory data')
                else:
                    if config['condition'] != args['--conditions']:
                        raise ValueError('training condition differs from the plan')
                    with np.load(path / 'anchors.npz') as arrays:
                        if arrays['sample_ids'].shape != (10000,) or arrays['fault_mse'].shape != (8, 10000):
                            raise ValueError('expected 10,000 paired anchors and eight faults')
                        if any(not np.isfinite(arrays[metric]).all() for metric in ('clean_mse', 'fault_mse')):
                            raise ValueError('nonfinite anchor errors')
            except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
                failures.append(f'{trial}: {exc}')
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    parser.add_argument('plan', type=Path)
    parser.add_argument('--fixed-budget', action='store_true')
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text(encoding='utf-8'))
    failures = validate(args.results, plan, fixed_budget=args.fixed_budget)
    if failures:
        raise SystemExit('\n'.join(failures))
    print('All trials in the assigned batch passed validation.')


if __name__ == '__main__':
    main()
