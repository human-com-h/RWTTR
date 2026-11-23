"""Stage 1 checks runnable with python -m unittest -v test_rw_ttr."""

import unittest
from unittest.mock import patch

import numpy as np
import torch

from rwttr.faults import BurstConfig, evaluation_draw, locf, make_mask, paired_spikes, recovery_mask
from rwttr.models import ForecastModel
from rwttr.operators import RIDGE_SCALE, ReliabilityGate, locf_values, ridge_update


class BurstTests(unittest.TestCase):
    def test_masks_replay_and_pairing(self):
        config = BurstConfig(0.5, 16)
        shape = (96, 21)
        observed, seed = evaluation_draw(config, shape, 131, 2, 17, 89)
        again, same_seed = evaluation_draw(config, shape, 131, 2, 17, 89)
        np.testing.assert_array_equal(observed, again)
        recovered = recovery_mask(observed)
        self.assertFalse(recovered[0].any())
        for protocol in ("original", "fixed-rate"):
            recovery, random, count, extra = paired_spikes(
                config, observed, np.random.default_rng(seed), protocol
            )
            replay = paired_spikes(config, again, np.random.default_rng(same_seed), protocol)
            np.testing.assert_array_equal(recovery, replay[0])
            np.testing.assert_array_equal(random, replay[1])
            self.assertEqual(extra, 0)
            self.assertEqual(np.count_nonzero(recovery), count)
            self.assertFalse(np.any(recovery[~recovered]))
            self.assertFalse(np.any(random[~observed]))
            self.assertFalse(np.any(random[recovered]))
            np.testing.assert_array_equal(np.sort(recovery.ravel()), np.sort(random.ravel()))

    def test_stationary_rates_and_fallback(self):
        rng = np.random.default_rng(43)
        for burst in (8, 16, 32):
            config = BurstConfig(0.5, burst)
            mask = make_mask(config, (96, 8192), rng)
            transitions = recovery_mask(mask)
            p, supplement = config.spike_probabilities(len(mask), "fixed-rate")
            empirical = p * transitions.mean() + supplement * (mask & ~transitions).mean()
            self.assertAlmostEqual(float(mask.mean()), 0.5, delta=0.016)
            self.assertAlmostEqual(empirical, 0.015, delta=0.0009)
            self.assertAlmostEqual(transitions.sum() / (~mask[:-1]).sum(), 1 / burst, delta=0.003)
        config = BurstConfig(0.95, 32, fixed_spike_rate=0.04)
        p, supplement = config.spike_probabilities(96, "fixed-rate")
        self.assertEqual(p, 1)
        self.assertGreater(supplement, 0)
        values = np.array([[1.0], [2.0], [3.0], [4.0]])
        mask = np.array([[False], [True], [False], [True]])
        np.testing.assert_array_equal(locf(values, mask).ravel(), [0, 2, 2, 4])


class OperatorTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)

    def test_dual_first_order_and_spectrum(self):
        keys = torch.randn(3, 7, 11)
        targets = torch.randn(3, 7, 4)
        weights = torch.rand(3, 7)
        weights[0] = 0
        diagonal = torch.rand(11) + 0.5
        anchor = torch.randn(3, 11, 4)
        full, stats = ridge_update(keys, targets, weights, diagonal, anchor, "full", True)
        first, other_stats = ridge_update(keys, targets, weights, diagonal, anchor, "first", True)
        ktw = keys.transpose(-1, -2) * weights[:, None]
        rhs = ktw @ (targets - keys @ anchor)
        direct = anchor + torch.linalg.solve(ktw @ keys + RIDGE_SCALE * diagonal.diag(), rhs)
        torch.testing.assert_close(full, direct, rtol=2e-5, atol=4e-6)
        torch.testing.assert_close(first, anchor + rhs / (RIDGE_SCALE * diagonal[:, None]))
        torch.testing.assert_close(full[0], anchor[0], rtol=0, atol=0)
        torch.testing.assert_close(stats, other_stats)
        whitened = diagonal.sqrt()[:, None]
        actual = ((first - full) * whitened).norm(dim=(-2, -1))
        bound = stats[:, 0] * ((full - anchor) * whitened).norm(dim=(-2, -1))
        torch.testing.assert_close(stats[:, 1], actual)
        self.assertTrue((actual <= bound + 1e-5).all())
        print(f"direct_max_abs_error={(full-direct).abs().max().item():.3g}")

    def test_gate_locf_changes_only_missing_fill_and_is_causal(self):
        values = torch.tensor([0.0, 40.0, 99.0, 99.0, 1.0, 88.0]).view(1, -1, 1)
        observed = torch.tensor([True, True, False, False, True, False]).view_as(values)
        confirmed = ReliabilityGate()
        locf = ReliabilityGate(gate_mode="confirmed_locf")
        locf.load_state_dict(confirmed.state_dict())
        filled, *diagnostics = locf(values, observed)
        original, *reference = confirmed(values, observed)
        for actual, expected in zip(diagnostics, reference):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(filled, locf_values(values, observed))
        torch.testing.assert_close(filled[observed], original[observed])
        self.assertFalse(torch.equal(filled[~observed], original[~observed]))
        prefix = locf(values[:, :4], observed[:, :4])
        for actual, expected in zip(prefix, (filled, *diagnostics)):
            torch.testing.assert_close(actual, expected[:, :4], rtol=0, atol=0)

    def test_zero_eta_changes_only_missing_weights(self):
        values = torch.tensor([0.0, 40.0, 99.0, 1.0]).view(1, -1, 1)
        observed = torch.tensor([True, True, False, True]).view_as(values)
        confirmed = ReliabilityGate()
        zero = ReliabilityGate(eta0=0.0)
        zero.load_state_dict(confirmed.state_dict())
        fill, weights, carrier, innovation = zero(values, observed)
        expected_fill, expected_weights, expected_carrier, expected_innovation = confirmed(values, observed)
        for actual, expected in ((fill, expected_fill), (weights[observed], expected_weights[observed]),
                                 (carrier, expected_carrier), (innovation, expected_innovation)):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertTrue(torch.all(weights[~observed] == 0))
        self.assertTrue(torch.all(expected_weights[~observed] > 0))

    def test_gate_causality_clean_recovery_and_damping(self):
        gate = ReliabilityGate()
        values = torch.tensor([0., 0., float("nan"), 0., float("nan"), 30., 0.,
                               float("nan"), float("nan"), 30.]).view(1, -1, 1)
        mask = values.isfinite()
        filled, weights, carrier, innovation = gate(values, mask)
        self.assertEqual(carrier[0, 5, 0].item(), 0)
        self.assertEqual(innovation[0, 6, 0].item(), 0)
        self.assertLess(weights[0, 9, 0].item(), 1e-5)
        self.assertEqual(filled[0, 7, 0].item(), 0)
        torch.testing.assert_close(weights[0, 3], gate.intercept.sigmoid().view(1))
        prefix = gate(values[:, :6], mask[:, :6])
        for full, short in zip((filled, weights, carrier, innovation), prefix):
            torch.testing.assert_close(full[:, :6], short)

    def test_long_blackout_shrinks_to_anchor(self):
        gate = ReliabilityGate()
        mask = torch.zeros((1, 192, 1), dtype=torch.bool)
        _, weights, _, _ = gate(torch.zeros_like(mask, dtype=torch.float32), mask)
        keys, targets, anchor = torch.randn(1, 16, 32), torch.randn(1, 16, 4), torch.randn(1, 32, 4)
        distances = []
        for start in (0, 32, 176):
            coefficient, _ = ridge_update(
                keys, targets, weights[:, start:start+16, 0], torch.ones(32), anchor, "full"
            )
            distances.append((coefficient - anchor).norm().item())
        self.assertGreater(distances[0], distances[1])
        self.assertGreater(distances[1], distances[2])
        self.assertLess(distances[-1], 1e-6)
        print(f"blackout_anchor_distance={distances}")

    def test_equal_mass_collinear_keys_need_directional_correction(self):
        keys = torch.stack((torch.eye(4), torch.eye(4)[0].expand(4, 4)))
        targets = torch.ones(2, 4, 1)
        weights = torch.ones(2, 4)
        diagonal, anchor = torch.ones(4), torch.zeros(4, 1)
        full, stats = ridge_update(keys, targets, weights, diagonal, anchor, "full", True)
        first, _ = ridge_update(keys, targets, weights, diagonal, anchor, "first")
        torch.testing.assert_close(stats[:, 0], torch.tensor([1., 4.]) / RIDGE_SCALE)
        relative_error = (first - full).norm(dim=(-2, -1)) / full.norm(dim=(-2, -1))
        torch.testing.assert_close(relative_error, stats[:, 0])

    def test_positive_missing_floor_leaves_nonzero_tail_influence(self):
        values = torch.zeros(1, 192, 1)
        observed = torch.zeros_like(values, dtype=torch.bool)
        _, zero_floor, _, _ = ReliabilityGate()(values, observed)
        _, positive_floor, _, _ = ReliabilityGate(missing_floor=0.02)(values, observed)
        self.assertLess(zero_floor[0, -1, 0].item(), 1e-15)
        torch.testing.assert_close(positive_floor[0, -1, 0], torch.tensor(0.02))

    def test_clean_branch_fixed_weights_and_stop_gradient(self):
        model = ForecastModel("full", lookback=32)
        values = torch.randn(2, 32, 2, requires_grad=True)
        with patch("rwttr.operators.ridge_update", wraps=ridge_update) as solve:
            tokens = model.clean_tokens(values, torch.zeros(2, dtype=torch.long))
        self.assertFalse(tokens.requires_grad)
        self.assertEqual(tokens.shape, (2, 2, 2, 128))
        for call in solve.call_args_list:
            self.assertTrue((call.args[2] == 1).all())

    def check_gradients(self, device, amp):
        clean = torch.randn(3, 64, 3, device=device)
        values = clean.clone()
        values[:, 20] += 4.5
        observed = torch.ones_like(values, dtype=torch.bool)
        observed[:, 12:20, 0] = False
        observed[:, 16:48, 1] = False
        observed[:, :, 2] = False
        phase = torch.zeros(3, dtype=torch.long, device=device)
        for mode in ("full", "first"):
            model = ForecastModel(mode, lookback=64, horizon=16).to(device)
            with torch.autocast(device, dtype=torch.float16, enabled=amp):
                prediction, tokens, _ = model(values, observed, phase)
                loss = model.objective(values, observed, clean, phase, clean[:, :16], 0.1)
            self.assertTrue(prediction.isfinite().all() and tokens.isfinite().all() and loss.isfinite())
            loss.backward()
            self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters()))
            self.assertGreater(model.tokenizer.raw_diagonal.grad.norm().item(), 0)
            self.assertTrue((model.tokenizer.gate.raw.grad.abs() > 0).all())
            print(f"{device} amp={amp} {mode}: loss={loss.item():.4f}, "
                  f"gate_grad_norm={model.tokenizer.gate.raw.grad.norm().item():.5f}, "
                  f"ridge_grad_norm={model.tokenizer.raw_diagonal.grad.norm().item():.5f}")

    def test_cpu_gradients(self):
        self.check_gradients("cpu", False)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for FP16 test")
    def test_cuda_fp16_gradients(self):
        print(f"CUDA device={torch.cuda.get_device_name()}")
        self.check_gradients("cuda", True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
