"""Unit tests for Neural Networks RW-TTR prior, init, Cholesky, MeaTS, and lookback extensions."""

import math
import unittest

import torch
from torch.nn import functional as F

from rwttr.engine import Settings
from rwttr.operators import RIDGE_SCALE, ReliabilityGate, RidgeTokenizer, _kalman_anchored_solve
from rwttr.runner import build_stage4_model
from scripts.run_nn_round3_diagnostics import (
    _gate_warm_start,
    _solve_batched_cholesky,
    _solve_batched_inv,
    _solve_sequential,
)


class NNExtensionsTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)

    def test_kalman_static_matches_ema_at_patch1_and_accumulates_after(self):
        torch.manual_seed(43)
        batch, length, channels = 2, 48, 3
        values = torch.randn(batch, length, channels)
        observed = torch.rand(batch, length, channels) > 0.25
        phase = torch.randint(0, 24, (batch,))

        tok_ema = RidgeTokenizer(patch=16, width=32, heads=4, mode="full", ema=0.25, fast_solve=True).eval()
        tok_k = RidgeTokenizer(
            patch=16, width=32, heads=4, mode="full", prior_mode="kalman_static"
        ).eval()
        tok_k.load_state_dict(tok_ema.state_dict(), strict=True)

        with torch.no_grad():
            out_ema, _ = tok_ema(values, observed, phase)
            out_k, _ = tok_k(values, observed, phase)
        torch.testing.assert_close(out_k[:, :, 0], out_ema[:, :, 0], rtol=1e-6, atol=1e-6)
        self.assertGreater((out_k[:, :, 1:] - out_ema[:, :, 1:]).abs().max().item(), 1e-4)

    def test_kalman_dark_patch_freeze_and_gradients(self):
        torch.manual_seed(17)
        k3 = torch.randn(2, 3, 3, 16, 16)
        t3 = torch.randn(2, 3, 3, 16, 4)
        w3 = torch.rand(2, 3, 3, 16) + 0.1
        diag = torch.rand(16) + 0.5
        anc = torch.randn(2, 1, 16, 4)
        valid3 = torch.tensor([[[True, False, True]] * 3] * 2)
        q_vec = torch.rand(16) * 0.2 + 0.01

        for pmode in ("kalman_static", "kalman_dyn"):
            c3, _ = _kalman_anchored_solve(k3, t3, w3, diag, anc, valid3, pmode, proc_noise=q_vec)
            k2 = k3[:, :, [0, 2]]
            t2 = t3[:, :, [0, 2]]
            w2 = w3[:, :, [0, 2]]
            valid2 = valid3[:, :, [0, 2]]
            c2, _ = _kalman_anchored_solve(k2, t2, w2, diag, anc, valid2, pmode, proc_noise=q_vec)
            torch.testing.assert_close(c3[:, :, 2], c2[:, :, 1], rtol=1e-6, atol=1e-6)
            w3_zero = w3.clone()
            w3_zero[:, :, 1] = 0.0
            c3_z, _ = _kalman_anchored_solve(k3, t3, w3_zero, diag, anc, valid3, pmode, proc_noise=q_vec)
            torch.testing.assert_close(c3_z[:, :, 1], c3_z[:, :, 0], rtol=1e-6, atol=1e-6)

        settings = Settings(60, 96, 32, 192, 0)
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev_name in devices:
            device = torch.device(dev_name)
            torch.manual_seed(17)
            clean = torch.randn(2, 96, 3, device=device)
            values = clean.clone()
            observed = torch.rand(2, 96, 3, device=device) > 0.2
            observed[:, 16:32, 1] = False
            observed[:, 48:64, 1] = False
            observed[:, :16, 1] = True
            phase = torch.randint(0, 24, (2,), device=device)
            target = torch.randn(2, 96, 3, device=device)

            for name in ("patch_kalman_static", "patch_kalman_dyn", "itrans_kalman_static", "itrans_kalman_dyn"):
                torch.manual_seed(89)
                model = build_stage4_model(name, 3, settings, fast_solve=True, cudagraph_scan=False).to(device)
                model.eval()
                with torch.no_grad():
                    toks, diag_m = model.tokens(values, observed, phase, diagnostics=True)
                    self.assertTrue(torch.isfinite(toks).all())
                    self.assertTrue(torch.isfinite(diag_m).all())
                    if "dyn" in name:
                        d_init = math.log(2.0) + 1e-3
                        q_expected = 0.25 / (RIDGE_SCALE * d_init)
                        q_actual = F.softplus(model.tokenizer.raw_proc_noise.float()) + 1e-4
                        torch.testing.assert_close(
                            q_actual, torch.full_like(q_actual, q_expected), rtol=1e-5, atol=1e-5
                        )

                model.train()
                model.zero_grad(set_to_none=True)
                with torch.autocast(dev_name, dtype=torch.float16, enabled=dev_name == "cuda"):
                    loss = model.objective(values, observed, clean, phase, target, 0.0)
                self.assertTrue(torch.isfinite(loss).item())
                loss.backward()
                for pname, param in model.named_parameters():
                    if param.grad is not None:
                        self.assertTrue(torch.isfinite(param.grad).all(), msg=f"Nonfinite grad {pname}")
                if "dyn" in name:
                    self.assertGreater(model.tokenizer.raw_proc_noise.grad.norm().item(), 0.0)

    def test_learnable_beta_init_parity_and_gradient(self):
        settings = Settings(60, 96, 32, 192, 0)
        for name, ref_name in (("patch_learnable_beta", "patch_full"), ("itrans_learnable_beta", "itrans_full")):
            torch.manual_seed(17)
            m_lb = build_stage4_model(name, 4, settings, fast_solve=True, cudagraph_scan=False).eval()
            torch.manual_seed(17)
            m_ref = build_stage4_model(ref_name, 4, settings, fast_solve=True, cudagraph_scan=False).eval()
            m_ref.load_state_dict(
                {k: v for k, v in m_lb.state_dict().items() if k != "tokenizer.raw_ema"}, strict=True
            )
            beta_init = float(torch.sigmoid(m_lb.tokenizer.raw_ema).item())
            self.assertAlmostEqual(beta_init, 0.25, places=6)

            values = torch.randn(2, 96, 4)
            observed = torch.rand(2, 96, 4) > 0.3
            phase = torch.randint(0, 24, (2,))
            target = torch.randn(2, 96, 4)

            p_lb, _, _ = m_lb(values, observed, phase)
            p_ref, _, _ = m_ref(values, observed, phase)
            torch.testing.assert_close(p_lb, p_ref, rtol=1e-5, atol=1e-5)

            m_lb_seq = build_stage4_model(name, 4, settings, fast_solve=False, cudagraph_scan=False).eval()
            m_lb_seq.load_state_dict(m_lb.state_dict(), strict=True)
            loss_fast = m_lb.objective(values, observed, values, phase, target, 0.0)
            loss_seq = m_lb_seq.objective(values, observed, values, phase, target, 0.0)
            torch.testing.assert_close(loss_fast, loss_seq, rtol=1e-5, atol=1e-5)
            loss_fast.backward()
            self.assertIsNotNone(m_lb.tokenizer.raw_ema.grad)
            self.assertGreater(m_lb.tokenizer.raw_ema.grad.abs().item(), 0.0)

    def test_ttr_orig_single_head_no_anchor_and_grad(self):
        settings = Settings(60, 96, 32, 192, 0)
        values = torch.randn(2, 96, 5)
        observed = torch.rand(2, 96, 5) > 0.35
        phase = torch.randint(0, 24, (2,))
        target = torch.randn(2, 96, 5)
        for name in ("patch_ttr_orig", "itrans_ttr_orig"):
            model = build_stage4_model(name, 5, settings, fast_solve=True, cudagraph_scan=False)
            self.assertEqual(model.tokenizer.heads, 1)
            self.assertFalse(model.tokenizer.use_anchor)
            self.assertIsNone(model.tokenizer.gate)
            loss = model.objective(values, observed, values, phase, target, 0.0)
            self.assertTrue(torch.isfinite(loss).item())
            loss.backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_first_valid_and_warm_start_init_modes(self):
        gate = ReliabilityGate(init_mode="first_valid").eval()
        values = torch.tensor(
            [[[50.0, 999.0], [50.0, 999.0], [50.0, 999.0], [50.0, 12.0], [50.0, 12.1]]]
        )
        observed = torch.tensor(
            [[[True, False], [True, False], [True, False], [True, True], [True, True]]]
        )
        _, weights, carrier, _ = gate(values, observed)
        self.assertAlmostEqual(float(weights[0, 0, 0].item()), 1.0, places=6)
        self.assertAlmostEqual(float(weights[0, 3, 1].item()), 1.0, places=6)
        self.assertAlmostEqual(float(carrier[0, 0, 0].item()), 50.0, places=5)
        self.assertAlmostEqual(float(carrier[0, 3, 1].item()), 12.0, places=5)

        # Warm-start slices the tail causally without altering prefix state semantics
        warm_v = torch.randn(2, 48, 3) + 3.0
        warm_o = torch.ones(2, 48, 3, dtype=torch.bool)
        curr_v = torch.randn(2, 48, 3) + 3.0
        curr_o = torch.rand(2, 48, 3) > 0.3
        base_gate = ReliabilityGate(init_mode="zero").eval()
        f_w, w_w, c_w = _gate_warm_start(base_gate, warm_v, warm_o, curr_v, curr_o)
        self.assertEqual(tuple(f_w.shape), (2, 48, 3))
        self.assertEqual(tuple(w_w.shape), (2, 48, 3))
        self.assertEqual(tuple(c_w.shape), (2, 48, 3))
        f_full, w_full, c_full, _ = base_gate(torch.cat((warm_v, curr_v), dim=1), torch.cat((warm_o, curr_o), dim=1))
        torch.testing.assert_close(f_w, f_full[:, 48:])
        torch.testing.assert_close(w_w, w_full[:, 48:])
        torch.testing.assert_close(c_w, c_full[:, 48:])

        settings = Settings(60, 96, 32, 192, 0)
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev_name in devices:
            device = torch.device(dev_name)
            torch.manual_seed(43)
            m = build_stage4_model(
                "patch_full_first_valid", 3, settings, fast_solve=True, cudagraph_scan=(dev_name == "cuda")
            ).to(device)
            v = torch.randn(2, 96, 3, device=device)
            o = torch.rand(2, 96, 3, device=device) > 0.4
            ph = torch.randint(0, 24, (2,), device=device)
            tgt = torch.randn(2, 96, 3, device=device)
            with torch.autocast(dev_name, dtype=torch.float16, enabled=dev_name == "cuda"):
                loss = m.objective(v, o, v, ph, tgt, 0.0)
            self.assertTrue(torch.isfinite(loss).item())
            loss.backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))
            if dev_name == "cuda":
                m.eval()
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                    p1, _, _ = m(v, o, ph)
                    p2, _, _ = m(v, o, ph)
                torch.testing.assert_close(p1, p2)

    def test_batched_cholesky_matches_solve_inv_and_sequential(self):
        torch.manual_seed(89)
        keys = torch.randn(2, 4, 6, 16, 12)
        targets = torch.randn(2, 4, 6, 16, 4)
        weights = torch.rand(2, 4, 6, 16)
        weights[:, :, 2, :] = 0.0  # include all-missing dark patch
        diagonal = torch.rand(12) + 0.5
        anchor = torch.randn(2, 1, 12, 4)
        valid = weights.sum(dim=-1) > 0
        c_inv = _solve_batched_inv(keys, targets, weights, diagonal, anchor, valid, 0.25)
        c_chol = _solve_batched_cholesky(keys, targets, weights, diagonal, anchor, valid, 0.25)
        c_seq = _solve_sequential(keys, targets, weights, diagonal, anchor, valid, 0.25)
        torch.testing.assert_close(c_chol, c_inv, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(c_chol, c_seq, rtol=1e-5, atol=1e-5)

    def test_meats_no_leak_forward_backward_etth1_and_weather(self):
        settings = Settings(60, 96, 32, 192, 0)
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for channels, expected_layers in ((7, 1), (21, 3)):
            m_cpu = build_stage4_model("meats", channels, settings).eval()
            self.assertEqual(m_cpu.num_layers, expected_layers)
            values_a = torch.randn(2, 96, channels)
            observed = torch.rand(2, 96, channels) > 0.5
            observed[:, :2, :] = True
            values_b = values_a.clone()
            values_b[~observed] = 9999.0
            with torch.no_grad():
                pred_a, _, _ = m_cpu(values_a, observed)
                pred_b, _, _ = m_cpu(values_b, observed)
                pred_shift, _, _ = m_cpu(values_a + 5.0, observed)
            torch.testing.assert_close(pred_a, pred_b, rtol=0, atol=0)
            torch.testing.assert_close(pred_shift, pred_a + 5.0, rtol=1e-4, atol=1e-4)
            self.assertTrue(torch.isfinite(pred_shift).all())

            obs_empty = observed.clone()
            obs_empty[0, :, 0] = False
            vals_empty = values_a.clone()
            vals_empty[0, :, 0] = 9999.0
            m_cpu.train()
            m_cpu.zero_grad(set_to_none=True)
            loss_empty = m_cpu.objective(vals_empty, obs_empty, values_a, None, torch.randn(2, 96, channels), 0.0)
            self.assertTrue(torch.isfinite(loss_empty).item())
            loss_empty.backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m_cpu.parameters()))
            m_cpu.eval()

            for dev_name in devices:
                device = torch.device(dev_name)
                model = build_stage4_model("meats", channels, settings).to(device)
                v = torch.randn(2, 96, channels, device=device)
                o = torch.rand(2, 96, channels, device=device) > 0.45
                c = torch.randn(2, 96, channels, device=device)
                tgt = torch.randn(2, 96, channels, device=device)
                with torch.autocast(dev_name, dtype=torch.float16, enabled=dev_name == "cuda"):
                    pred, x_lv, _ = model(v, o)
                    loss = model.objective(v, o, c, None, tgt, 0.0)
                self.assertEqual(tuple(pred.shape), (2, 96, channels))
                self.assertEqual(tuple(x_lv.shape), (2, channels, 96))
                self.assertTrue(torch.isfinite(pred).all())
                self.assertTrue(torch.isfinite(loss).item())
                loss.backward()
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_lookback_192_and_336_models_build_and_forward(self):
        for lookback in (192, 336):
            settings = Settings(60, 96, 32, 192, 0, lookback=lookback, horizon=96)
            v = torch.randn(2, lookback, 7)
            o = torch.rand(2, lookback, 7) > 0.5
            ph = torch.randint(0, 24, (2,))
            tgt = torch.randn(2, 96, 7)
            for mname in ("patch_full", "patch_linear", "itrans_full", "itrans_linear"):
                model = build_stage4_model(mname, 7, settings, fast_solve=True, cudagraph_scan=False)
                pred, _, _ = model(v, o, ph)
                self.assertEqual(tuple(pred.shape), (2, 96, 7))
                loss = model.objective(v, o, v, ph, tgt, 0.0)
                self.assertTrue(torch.isfinite(loss).item())
                loss.backward()

    def test_state_dict_backward_compatibility_offline(self):
        settings = Settings(60, 96, 32, 192, 0)
        for mname in ("patch_full", "itrans_full"):
            m_src = build_stage4_model(mname, 7, settings, fast_solve=False, cudagraph_scan=False).eval()
            m_dst = build_stage4_model(mname, 7, settings, fast_solve=True, cudagraph_scan=False).eval()
            m_dst.load_state_dict(m_src.state_dict(), strict=True)
            v = torch.randn(2, 96, 7)
            o = torch.rand(2, 96, 7) > 0.4
            ph = torch.randint(0, 24, (2,))
            with torch.no_grad():
                p1, _, _ = m_src(v, o, ph)
                p2, _, _ = m_dst(v, o, ph)
            torch.testing.assert_close(p1, p2, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
