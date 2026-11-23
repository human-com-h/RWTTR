"""Unit tests for Phase C.2 end-to-end solver controls (learnable_scalar, diag_dual)."""

import subprocess
import sys
import unittest

import torch
from torch.nn import functional as F

from rwttr.engine import Settings
from rwttr.runner import build_stage4_model
from scripts.train_forecast import matrix
from rwttr.operators import RIDGE_SCALE, RidgeTokenizer, ridge_update


class EndToEndSolverControlTests(unittest.TestCase):
    def test_learnable_scalar_init_and_shared_weight_parity(self):
        settings = Settings(60, 96, 32, 192, 0)
        torch.manual_seed(17)
        full = build_stage4_model("itrans_full", 7, settings, eta0=0.5)
        torch.manual_seed(17)
        scalar = build_stage4_model("itrans_learnable_scalar", 7, settings, eta0=0.5)
        torch.manual_seed(17)
        diag_dual = build_stage4_model("itrans_diag_dual", 7, settings, eta0=0.5)

        self.assertIsNone(full.tokenizer.raw_scalar)
        self.assertIsNone(diag_dual.tokenizer.raw_scalar)
        alpha = F.softplus(scalar.tokenizer.raw_scalar.float())
        self.assertEqual(tuple(alpha.shape), (4,))
        torch.testing.assert_close(alpha, torch.full((4,), 0.15), atol=1e-6, rtol=1e-6)

        full_sd = full.state_dict()
        diag_sd = diag_dual.state_dict()
        scalar_sd = scalar.state_dict()
        self.assertEqual(set(full_sd.keys()), set(diag_sd.keys()))
        self.assertEqual(set(scalar_sd.keys()) - set(full_sd.keys()), {"tokenizer.raw_scalar"})
        for key in full_sd:
            torch.testing.assert_close(full_sd[key], diag_sd[key], rtol=0, atol=0)
            torch.testing.assert_close(full_sd[key], scalar_sd[key], rtol=0, atol=0)

    def test_learnable_scalar_matches_first_when_alpha_equals_inv_ridge_scale(self):
        torch.manual_seed(43)
        batch, length, channels = 2, 96, 5
        values = torch.randn(batch, length, channels)
        observed = torch.rand(batch, length, channels) > 0.35
        phase = torch.randint(0, 24, (batch,))
        for fast_solve in (False, True):
            torch.manual_seed(43)
            tok_first = RidgeTokenizer(mode="first", fast_solve=fast_solve, eta0=0.5).eval()
            torch.manual_seed(43)
            tok_scalar = RidgeTokenizer(mode="learnable_scalar", fast_solve=fast_solve, eta0=0.5).eval()
            with torch.no_grad():
                inv_c = 1.0 / RIDGE_SCALE
                tok_scalar.raw_scalar.fill_(torch.tensor(inv_c).expm1().log().item())
            out_first, _ = tok_first(values, observed, phase)
            out_scalar, _ = tok_scalar(values, observed, phase)
            torch.testing.assert_close(out_scalar, out_first, rtol=1e-5, atol=1e-5)

    def test_diag_dual_matches_explicit_reference_and_zero_weight_patch(self):
        torch.manual_seed(89)
        keys = torch.randn(3, 16, 11)
        targets = torch.randn(3, 16, 4)
        weights = torch.rand(3, 16)
        weights[0] = 0.0
        diagonal = torch.rand(11) + 0.5
        anchor = torch.randn(3, 11, 4)

        coeff, _ = ridge_update(keys, targets, weights, diagonal, anchor, "diag_dual")

        inv_sqrt = diagonal.rsqrt()[:, None]
        k_tilde = weights.sqrt()[..., None] * keys * inv_sqrt.transpose(-1, -2)
        r_tilde = weights.sqrt()[..., None] * (targets - keys @ anchor)
        diag_a = k_tilde.square().sum(dim=-1, keepdim=True) + RIDGE_SCALE
        dual_s = r_tilde / diag_a
        expected = anchor + diagonal.rsqrt()[:, None] * (k_tilde.transpose(-1, -2) @ dual_s)

        torch.testing.assert_close(coeff, expected, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(coeff[0], anchor[0], rtol=0, atol=0)

    def test_fast_solve_parity_and_gradients_cpu_and_cuda_fp16(self):
        settings = Settings(60, 96, 32, 192, 0)
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev_name in devices:
            device = torch.device(dev_name)
            torch.manual_seed(17)
            clean = torch.randn(3, 96, 5, device=device)
            values = clean.clone()
            values[:, 25] += 4.0
            observed = torch.rand(3, 96, 5, device=device) > 0.35
            observed[:, :, 4] = False
            phase = torch.randint(0, 24, (3,), device=device)
            target = torch.randn(3, 96, 5, device=device)

            for name in ("itrans_learnable_scalar", "itrans_diag_dual"):
                torch.manual_seed(43)
                m_ref = build_stage4_model(
                    name, 5, settings, fast_solve=False, cudagraph_scan=False, eta0=0.5
                ).to(device)
                torch.manual_seed(43)
                m_fast = build_stage4_model(
                    name, 5, settings, fast_solve=True, cudagraph_scan=False, eta0=0.5
                ).to(device)
                m_fast.load_state_dict(m_ref.state_dict())

                torch.manual_seed(7)
                loss_ref = m_ref.objective(values, observed, clean, phase, target, 0.0)
                torch.manual_seed(7)
                loss_fast = m_fast.objective(values, observed, clean, phase, target, 0.0)
                torch.testing.assert_close(loss_ref, loss_fast, rtol=1e-4, atol=2e-5)
                loss_ref.backward()
                loss_fast.backward()
                for param_ref, param_fast in zip(m_ref.parameters(), m_fast.parameters()):
                    if param_ref.grad is not None:
                        torch.testing.assert_close(
                            param_ref.grad, param_fast.grad, rtol=1e-4, atol=5e-5
                        )

                if dev_name == "cuda":
                    m_fast.zero_grad(set_to_none=True)
                    with torch.autocast("cuda", dtype=torch.float16):
                        pred, toks, _ = m_fast(values, observed, phase)
                        loss_amp = m_fast.objective(values, observed, clean, phase, target, 0.0)
                    self.assertTrue(pred.isfinite().all())
                    self.assertTrue(toks.isfinite().all())
                    self.assertTrue(loss_amp.isfinite())
                    loss_amp.backward()
                    self.assertTrue(
                        all(
                            p.grad is not None and p.grad.isfinite().all()
                            for p in m_fast.parameters()
                        )
                    )
                    self.assertGreater(m_fast.tokenizer.raw_diagonal.grad.norm().item(), 0.0)
                    self.assertTrue((m_fast.tokenizer.gate.raw.grad.abs() > 0).all())
                    if name == "itrans_learnable_scalar":
                        self.assertGreater(m_fast.tokenizer.raw_scalar.grad.norm().item(), 0.0)

    def test_main_matrix_unchanged_and_cli_lists_12_trials(self):
        self.assertEqual(len(set(matrix())), 422)
        output = subprocess.check_output(
            [
                sys.executable,
                "scripts/train_forecast.py",
                "--list",
                "--datasets",
                "ETTh1",
                "Weather",
                "--horizons",
                "96",
                "--models",
                "itrans_learnable_scalar",
                "itrans_diag_dual",
                "--seeds",
                "17",
                "43",
                "89",
            ],
            text=True,
        )
        lines = [line.strip() for line in output.splitlines() if line.strip()]
        self.assertEqual(len(lines), 12)


if __name__ == "__main__":
    unittest.main()
