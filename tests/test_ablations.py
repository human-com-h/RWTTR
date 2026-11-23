"""Unit tests for Stage 3 recheck operators, causality, NaN safety, and fast-solve equivalence."""

import unittest

import torch

from rwttr.models import ForecastModel
from rwttr.ablations import (
    GATE_MODES,
    KEY_INITS,
    RecheckGate,
    build_recheck_model,
)
from rwttr.operators import RIDGE_SCALE


class RecheckOpsTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)

    def test_causal_gates_preserve_prefix_and_suppress_recovery_spike(self):
        values = torch.tensor(
            [0.0, 0.0, float("nan"), 0.0, float("nan"), 30.0, 0.0, float("nan"), float("nan"), 0.0]
        ).view(1, -1, 1)
        mask = values.isfinite()
        for gate_mode in ("current", "no_spread_iso_boost", "confirmed_causal"):
            gate = RecheckGate(gate_mode=gate_mode)
            filled, weights, carrier, innovation = gate(values, mask)
            self.assertTrue(torch.isfinite(filled).all() and torch.isfinite(weights).all())
            prefix = gate(values[:, :6], mask[:, :6])
            for full, short in zip((filled, weights, carrier, innovation), prefix):
                torch.testing.assert_close(full[:, :6], short)
            if gate_mode != "current":
                # Clean continuation at step 6 after a spike at step 5 must NOT be suppressed.
                self.assertGreater(weights[0, 6, 0].item(), 0.9)
                self.assertLess(weights[0, 5, 0].item(), 1e-5)

    def test_confirmed_causal_unlocks_persistent_level_shift(self):
        # 40 clean steps near 0 let scale settle toward local step noise before gap + +2.5 shift.
        prefix = [0.0] * 40
        gap = [float("nan")] * 6
        shift = [2.5, 2.52, 2.51, 2.49]
        values = torch.tensor(prefix + gap + shift).view(1, -1, 1)
        mask = values.isfinite()
        gate_iso = RecheckGate(gate_mode="no_spread_iso_boost")
        gate_conf = RecheckGate(gate_mode="confirmed_causal")
        _, w_iso, _, _ = gate_iso(values, mask)
        _, w_conf, c_conf, _ = gate_conf(values, mask)
        self.assertLess(w_iso[0, 47, 0].item(), 0.2)
        self.assertGreater(w_conf[0, 47, 0].item(), 0.9)
        self.assertGreater(c_conf[0, 47, 0].item(), 2.2)

    def test_symmetric_median_and_decay_only_finite_and_differentiable(self):
        clean = torch.randn(2, 32, 3)
        values = clean.clone()
        values[:, 10:18, :] = float("nan")
        values[:, 18, :] += 6.0  # recovery spike
        observed = values.isfinite()
        for gate_mode in GATE_MODES:
            use_anchor = gate_mode not in {"vanilla", "hard"}
            model = build_recheck_model(
                method="full", gate_mode=gate_mode, use_anchor=use_anchor, lookback=32, horizon=16
            )
            phase = torch.zeros(2, dtype=torch.long)
            loss = model.objective(values, observed, clean, phase, clean[:, :16], 0.1)
            self.assertTrue(torch.isfinite(loss).item())
            loss.backward()
            for p in model.parameters():
                if p.grad is not None:
                    self.assertTrue(torch.isfinite(p.grad).all())

    def test_key_inits_geometry_and_fast_solve_equivalence(self):
        values = torch.randn(3, 64, 4)
        observed = torch.rand(3, 64, 4) > 0.4
        phase = torch.randint(0, 24, (3,))
        for key_init in KEY_INITS:
            m_ref = build_recheck_model(key_init=key_init, lookback=64, horizon=16, fast_solve=False)
            m_fast = build_recheck_model(key_init=key_init, lookback=64, horizon=16, fast_solve=True)
            m_fast.load_state_dict(m_ref.state_dict())
            t_ref, d_ref = m_ref.tokens(values, observed, phase, diagnostics=True)
            t_fast, d_fast = m_fast.tokens(values, observed, phase, diagnostics=True)
            torch.testing.assert_close(t_ref, t_fast, rtol=1e-4, atol=2e-5)
            torch.testing.assert_close(d_ref, d_fast, rtol=1e-4, atol=2e-5)
            t_ref.sum().backward()
            t_fast.sum().backward()
            for p1, p2 in zip(m_ref.parameters(), m_fast.parameters()):
                if p1.grad is not None:
                    torch.testing.assert_close(p1.grad, p2.grad, rtol=1e-4, atol=2e-5)

        # Verify smooth_pos produces decreasing cosine similarity with lag and ortho_pos is orthogonal.
        m_smooth = build_recheck_model(key_init="smooth_pos")
        kp = m_smooth.tokenizer.key_position
        cos_pos = torch.nn.functional.normalize(kp, dim=-1) @ torch.nn.functional.normalize(kp, dim=-1).T
        self.assertGreater(cos_pos.diagonal(1).mean().item(), cos_pos.diagonal(8).mean().item())
        self.assertGreater(cos_pos.diagonal(8).mean().item(), cos_pos.diagonal(15).mean().item())

        m_ortho = build_recheck_model(key_init="ortho_pos")
        kp_o = m_ortho.tokenizer.key_position
        cos_o = torch.nn.functional.normalize(kp_o, dim=-1) @ torch.nn.functional.normalize(kp_o, dim=-1).T
        torch.testing.assert_close(cos_o, torch.eye(16), rtol=1e-4, atol=1e-5)

    def test_confirmed_smooth_w10_recheck_matches_promoted_forecast_model(self):
        values = torch.randn(2, 64, 3)
        observed = torch.rand(2, 64, 3) > 0.3
        phase = torch.randint(0, 24, (2,))
        torch.manual_seed(43)
        promoted = ForecastModel("full", lookback=64, horizon=16).eval()
        recheck = build_recheck_model(
            method="full",
            gate_mode="confirmed_causal",
            use_anchor=True,
            key_init="smooth_pos_w10",
            lookback=64,
            horizon=16,
        ).eval()
        # Copy identical weights to verify mathematical equivalence between Stage 3 winning combo and mainline.
        promoted_state = {k: v for k, v in promoted.state_dict().items() if "gate.raw" not in k}
        recheck.load_state_dict(promoted_state, strict=False)
        p1, t1, d1 = promoted(values, observed, phase, diagnostics=True)
        p2, t2, d2 = recheck(values, observed, phase, diagnostics=True)
        torch.testing.assert_close(p1, p2)
        torch.testing.assert_close(t1, t2)
        torch.testing.assert_close(d1, d2)


if __name__ == "__main__":
    unittest.main()
