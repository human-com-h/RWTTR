"""Unit tests for Stage 4 multi-backbone models, external baselines, real missingness, and fast inference."""

import unittest

import torch

from rwttr.baselines import (
    CRIBModel,
    CRESTModel,
    DLinearModel,
    ITransformerForecastModel,
    TimefliesModel,
)
from rwttr.datasets import Stage4Series, Settings, BurstConfig, make_evaluation_stage4, make_sensor_fault_bench
from rwttr.models import ForecastModel
from pathlib import Path


class Stage4Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)

    def test_promoted_gate_prevents_t_plus_1_lockin_and_unlocks_level_shift(self):
        # Recovery spike at step 5 must be suppressed while clean continuation at step 6 recovers (>0.9).
        model = ForecastModel("full", lookback=64, horizon=16)
        gate = model.tokenizer.gate
        v1 = torch.tensor(
            [0.0, 0.0, float("nan"), 0.0, float("nan"), 30.0, 0.0, float("nan"), float("nan"), 0.0]
        ).view(1, -1, 1)
        m1 = v1.isfinite()
        _, w1, _, _ = gate(v1, m1)
        self.assertLess(w1[0, 5, 0].item(), 1e-5)
        self.assertGreater(w1[0, 6, 0].item(), 0.9)

        # Persistent +2.5 shift after gap must unlock by step 47 via consecutive prev-observation check.
        v2 = torch.tensor([0.0] * 40 + [float("nan")] * 6 + [2.5, 2.52, 2.51, 2.49]).view(1, -1, 1)
        m2 = v2.isfinite()
        _, w2, c2, _ = gate(v2, m2)
        self.assertGreater(w2[0, 47, 0].item(), 0.9)
        self.assertGreater(c2[0, 47, 0].item(), 2.2)

    def test_fast_solve_and_cudagraph_match_exact_gradients_and_outputs(self):
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev_name in devices:
            device = torch.device(dev_name)
            values = torch.randn(3, 64, 4, device=device)
            observed = torch.rand(3, 64, 4, device=device) > 0.35
            phase = torch.randint(0, 24, (3,), device=device)
            target = torch.randn(3, 16, 4, device=device)
            clean = values.clone()

            for mode_test in ("full", "first"):
                torch.manual_seed(43)
                m_ref = ForecastModel(mode_test, lookback=64, horizon=16, fast_solve=False).to(device)
                m_fast = ForecastModel(mode_test, lookback=64, horizon=16, fast_solve=True).to(device)
                m_fast.load_state_dict(m_ref.state_dict())

                torch.manual_seed(7)
                loss_ref = m_ref.objective(values, observed, clean, phase, target, 0.1)
                torch.manual_seed(7)
                loss_fast = m_fast.objective(values, observed, clean, phase, target, 0.1)
                torch.testing.assert_close(loss_ref, loss_fast, rtol=1e-4, atol=2e-5)
                loss_ref.backward()
                loss_fast.backward()
                for p1, p2 in zip(m_ref.parameters(), m_fast.parameters()):
                    if p1.grad is not None:
                        torch.testing.assert_close(p1.grad, p2.grad, rtol=1e-4, atol=5e-5)

            if dev_name == "cuda":
                torch.manual_seed(43)
                m_ref = ForecastModel("full", lookback=64, horizon=16, fast_solve=False).to(device).eval()
                torch.manual_seed(43)
                m_cg = ForecastModel(
                    "full", lookback=64, horizon=16, fast_solve=True, cudagraph_scan=True
                ).to(device).eval()
                m_cg.load_state_dict(m_ref.state_dict())
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                    p_ref, _, _ = m_ref(values, observed, phase)
                    p_cg1, _, _ = m_cg(values, observed, phase)
                    p_cg2, _, _ = m_cg(values, observed, phase)
                torch.testing.assert_close(p_ref, p_cg1, rtol=1e-3, atol=1e-3)
                torch.testing.assert_close(p_cg1, p_cg2)

    def test_crest_ralw_uses_target_count_and_mace_mdcs_follow_paper(self):
        model = CRESTModel(channels=2, lookback=4, horizon=2, width=8, dropout=0.0).eval()
        values = torch.tensor([[[1., 2.], [3., 4.], [5., 6.], [7., 8.]]])
        observed = torch.tensor([[[True, True], [False, True], [False, True], [False, True]]])
        torch.testing.assert_close(model.fill_embed, torch.zeros_like(model.fill_embed))
        pred, tokens, _ = model(values, observed)
        masked = torch.where(observed, values, 0.0)
        expected_tokens = model.variate_embed(masked.transpose(1, 2))
        reliability = torch.tensor([[0.25, 1.0]])
        torch.testing.assert_close(tokens, expected_tokens * reliability.unsqueeze(-1))
        target = pred.detach() + 1.0
        loss = model.objective(values, observed, values, None, target)
        torch.testing.assert_close(loss, torch.tensor(0.625))
        valid = torch.tensor([[[True, False], [False, True]]])
        torch.testing.assert_close(
            model.objective(values, observed, values, None, target, target_mask=valid), loss
        )
        loss.backward()
        self.assertGreater(model.fill_embed.grad[0, 1:].abs().sum().item(), 0.0)
        self.assertEqual(model.fill_embed.grad[1].abs().sum().item(), 0.0)

    def test_ablations_and_stage4_baselines_finite_and_differentiable(self):
        values = torch.randn(2, 96, 5)
        observed = torch.rand(2, 96, 5) > 0.4
        clean = torch.randn(2, 96, 5)
        clean_obs = torch.rand(2, 96, 5) > 0.1
        phase = torch.randint(0, 24, (2,))
        target = torch.randn(2, 96, 5)
        target_mask = torch.rand(2, 96, 5) > 0.1

        candidates = [
            ForecastModel("full", anchored=False),
            ForecastModel("full", gate_mode="decay_only"),
            ITransformerForecastModel("linear"),
            ITransformerForecastModel("vanilla"),
            ITransformerForecastModel("hard"),
            ITransformerForecastModel("first"),
            ITransformerForecastModel("full"),
            ITransformerForecastModel("full", anchored=False),
            ITransformerForecastModel("full", gate_mode="decay_only"),
            DLinearModel(),
            CRESTModel(channels=5),
            CRIBModel(),
            TimefliesModel(),
        ]
        for model in candidates:
            loss = model.objective(
                values, observed, clean, phase, target, 0.05,
                clean_obs=clean_obs, target_mask=target_mask,
            )
            self.assertTrue(torch.isfinite(loss).item(), msg=f"Nonfinite loss for {model.mode}")
            loss.backward()
            has_grad = any(
                p.grad is not None and p.grad.abs().sum().item() > 0 for p in model.parameters()
            )
            self.assertTrue(has_grad, msg=f"Zero grads for {model.mode}")

    def test_stage4_air_quality_and_sensor_fault_bench(self):
        cfg = Settings(2, 4, 4, 8, 8)
        series = Stage4Series(Path("data"), "Air-Quality", cfg)
        ev = make_evaluation_stage4(series, BurstConfig(0.5, 16), 2, torch.device("cpu"))
        self.assertIn("native", ev)
        self.assertGreater(ev["meta"]["native_windows_with_missing"], 0)
        sf = make_sensor_fault_bench(series, ev, torch.device("cpu"))
        self.assertEqual(
            set(sf.keys()),
            {
                "SF-Clean",
                "SF-RndSpike",
                "SF-SyncBlackout-FF",
                "SF-SubsetFrozen-Known",
                "SF-SubsetFrozen-Silent",
                "SF-RecSpike",
            },
        )
        # Subset frozen silent leaves mask equal to base_obs while corrupting values with LOCF.
        val_silent, mask_silent = sf["SF-SubsetFrozen-Silent"]
        _, mask_clean = sf["SF-Clean"]
        self.assertTrue(torch.equal(mask_silent, mask_clean))
        self.assertTrue(torch.isfinite(val_silent).all())


if __name__ == "__main__":
    unittest.main()
