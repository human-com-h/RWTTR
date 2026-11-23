from pathlib import Path
import json
import math
import tempfile
import unittest

import numpy as np
import torch

from rwttr.datasets import Stage4Series, make_evaluation_stage4, make_sensor_fault_bench
from rwttr.engine import Settings
from scripts.train_forecast import BURST, evaluate_all_windows, matrix
from rwttr.runner import build_stage4_model
from scripts.eval_sensorfault import SCENARIOS, score_ratios
from scripts.reporting.validate_runs import validate_fixed_budget


class Stage45Tests(unittest.TestCase):
    def test_fixed_budget_accepts_capped_best_checkpoint(self):
        config = dict(settings=dict(epochs=4, steps=2, learning_rate=.01), cosine_t_max=4, patience=2)
        history = [dict(epoch=i, steps=2*i, lr=.01*(1+math.cos(math.pi*(i-1)/4))/2,
                        validation_mse=1/i) for i in range(1, 5)]
        training = dict(epochs_completed=4, best_epoch=4, best_validation_mse=.25, total_steps=8,
                        convergence_verified=False)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            (path / 'history.json').write_text(json.dumps(history), encoding='utf-8')
            self.assertEqual(validate_fixed_budget(path, {'training': training}, config), 'budget')
            with self.assertRaisesRegex(ValueError, 'checkpoint selection'):
                validate_fixed_budget(path, {'training': dict(training, best_epoch=3)}, config)
            (path / 'history.json').write_text(json.dumps(history[:3]), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'ended before'):
                validate_fixed_budget(path, {'training': dict(training, epochs_completed=3, best_epoch=3,
                                                              best_validation_mse=1/3, total_steps=6)}, config)

    def test_main_matrix(self):
        jobs = matrix()
        self.assertEqual(len(set(jobs)), 422)
        self.assertEqual(sum(horizon == 96 for _, horizon, _, _ in jobs), 296)
        self.assertEqual(sum(dataset == 'Electricity' for dataset, *_ in jobs), 56)

    def test_chunking_keeps_windows_and_fault_draws(self):
        settings = Settings(1, 1, 8, 3, 0)
        device = torch.device('cpu')
        for dataset in ('ETTh1', 'Air-Quality'):
            series = Stage4Series(Path('data'), dataset, settings)
            ids = series.ids[2][[4, 23, 88, 104, 142]]
            series.ids[2] = ids
            joint = make_evaluation_stage4(series, BURST, 2, device, ids=ids)
            joint = make_sensor_fault_bench(series, joint, device, stable_window_seeds=True)
            parts = [make_evaluation_stage4(series, BURST, 2, device, ids=part)
                     for part in (ids[:2], ids[2:])]
            parts = [make_sensor_fault_bench(series, part, device, stable_window_seeds=True) for part in parts]
            for name, joined in joint.items():
                for component, expected in enumerate(joined):
                    torch.testing.assert_close(torch.cat([p[name][component] for p in parts]), expected,
                                               rtol=0, atol=0)
            model = build_stage4_model('dlinear', series.values.shape[1], settings)
            with torch.no_grad():
                metrics, arrays = evaluate_all_windows(model, series, device, 2)
                _, larger = evaluate_all_windows(model, series, device, 5, batch_size=4)
            for field in ('ids', 'views', 'worst', 'recovery', 'blackout'):
                np.testing.assert_array_equal(arrays[field], larger[field])
            for field in ('mae', 'mse'):
                np.testing.assert_allclose(arrays[field], larger[field], atol=1e-6, rtol=1e-6)
            np.testing.assert_array_equal(arrays['ids'], ids)
            self.assertEqual(arrays['mse'].shape[1], len(ids))
            self.assertEqual(len(arrays['worst']), 1)
            self.assertAlmostEqual(metrics['SF-Worst']['mse'],
                                   max(m['mse'] for k, m in metrics.items()
                                       if k.startswith('SF-') and k not in ('SF-Clean', 'SF-Worst')))

    def test_long_horizon_keeps_only_primary_views(self):
        settings = Settings(1, 1, 4, 3, 0, horizon=192)
        series = Stage4Series(Path('data'), 'ETTh1', settings)
        series.ids[2] = series.ids[2][:5]
        model = build_stage4_model('dlinear', series.values.shape[1], settings)
        metrics, arrays = evaluate_all_windows(model, series, torch.device('cpu'), 3, batch_size=4)
        self.assertEqual(set(metrics), {'fixed-rate/Pure-Blackout', 'fixed-rate/Random-Spike',
                                        'fixed-rate/Recovery-Spike'})
        self.assertEqual(arrays['mae'].shape, (3, 5))

    def test_official_ratio_uses_aggregate_mse(self):
        clean = np.array([1., 9.])
        faults = np.tile([3., 7.], (len(SCENARIOS), 1))
        faults[SCENARIOS.index('spike')] = [12., 8.]
        result = score_ratios(clean, faults)
        self.assertEqual(result['D_w'], 2.)
        self.assertEqual(result['D_mean'], 1.125)
        self.assertEqual(result['worst_scenario'], 'spike')


if __name__ == '__main__':
    unittest.main()

