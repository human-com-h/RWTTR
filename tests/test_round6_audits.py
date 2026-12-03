"""Offline unit tests for Round 5/6 audits: SEER baseline, G_full/Remark 1 identities, and MBB interfaces."""

from pathlib import Path
import unittest

import numpy as np
import torch

from rwttr.datasets import Stage4Series, make_evaluation_stage4
from rwttr.engine import EVALUATION_SEED, Settings
from rwttr.runner import build_stage4_model
from scripts.reporting.paired_stats import paired_ci
from scripts.run_nn_phase1_diagnostics import _extract_fp32_inputs, _pava_nonincreasing_nonneg
from scripts.run_nn_round5_audit import (
    _build_mbb_indices,
    _circular_block_perm_partial_spearman,
    _holm_adjust,
    _safe_eigh_top,
)
from scripts.run_nn_round6_audit import _eval_task_a_batch
from scripts.run_seer_baseline import build_time_marks, _window_time_marks


class Round5And6AuditTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)

    def test_seer_bundled_etth1_timemarks_and_weather_backward(self):
        data_dir = Path("data")
        marks = build_time_marks(data_dir, "ETTh1")
        self.assertEqual(marks.shape[1], 4)
        self.assertTrue(np.all(marks >= -0.501) and np.all(marks <= 0.501))

        settings = Settings(60, 96, 32, 192, 0)
        series = Stage4Series(data_dir, "ETTh1", settings)
        ids = series.ids[2][:4]
        xm = _window_time_marks(marks, ids, settings.lookback, torch.device("cpu"))
        self.assertEqual(tuple(xm.shape), (4, 96, 4))

        m_etth = build_stage4_model("seer", 7, settings).train()
        v = torch.randn(4, 96, 7)
        o = torch.rand(4, 96, 7) > 0.4
        o[:, 0, :] = True
        ph = torch.randint(0, 24, (4,))
        tgt = torch.randn(4, 96, 7)
        loss = m_etth.objective(v, o, v, ph, tgt, time_mark=xm)
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m_etth.parameters()))

        # Weather 21-channel SEER configuration + missing-entry masking guarantee
        m_weather = build_stage4_model("seer", 21, settings).eval()
        vw = torch.randn(2, 96, 21)
        ow = torch.rand(2, 96, 21) > 0.5
        ow[:, 0, :] = True
        vw_alt = vw.clone()
        vw_alt[~ow] = 9999.0
        with torch.no_grad():
            pw1, _, _ = m_weather(vw, ow, ph[:2])
            pw2, _, _ = m_weather(vw_alt, ow, ph[:2])
        torch.testing.assert_close(pw1, pw2, rtol=1e-5, atol=1e-5)

    def test_gfull_rayleigh_decomposition_and_remark1_principal_angle(self):
        settings = Settings(60, 96, 32, 192, 0)
        series = Stage4Series(Path("data"), "ETTh1", settings)
        model = build_stage4_model("patch_full", 7, settings, fast_solve=False, cudagraph_scan=False).eval()

        # Check G_full = G_obs + G_miss trace & leading-eigenvector Rayleigh identity on ETTh1 fixture
        sub_ids = series.ids[2][:8]
        ev = make_evaluation_stage4(series, model.tokenizer.patch and __import__("rwttr.faults", fromlist=["BurstConfig"]).BurstConfig(0.5, 16), EVALUATION_SEED, torch.device("cpu"), ids=sub_ids)
        vals = ev["values"]
        obs = ev["mask"]
        ph = ev["phase"]
        keys, _, w_full, diag_c, _, _, obs_p = _extract_fp32_inputs(model, vals, obs, ph)
        inv_root = diag_c.rsqrt()
        k_sub = keys[:, :, 0] * inv_root
        wf_sub = w_full[:, :, 0]
        wo_sub = wf_sub * obs_p[:, :, 0].float()
        wm_sub = wf_sub * (~obs_p[:, :, 0]).float()

        df = wf_sub.clamp_min(0.0).sqrt()[..., None] * k_sub
        do = wo_sub.clamp_min(0.0).sqrt()[..., None] * k_sub
        dm = wm_sub.clamp_min(0.0).sqrt()[..., None] * k_sub
        gf_primal = df.transpose(-1, -2) @ df
        go_primal = do.transpose(-1, -2) @ do
        gm_primal = dm.transpose(-1, -2) @ dm
        torch.testing.assert_close(gf_primal, go_primal + gm_primal, rtol=1e-5, atol=1e-5)

        lam_f, vmax = _safe_eigh_top(gf_primal)
        valid_mask = lam_f > 1e-6
        self.assertTrue(bool(valid_mask.any()))
        ray_obs = ((vmax.unsqueeze(-2) @ go_primal @ vmax.unsqueeze(-1)).squeeze(-1).squeeze(-1))[valid_mask] / lam_f[valid_mask]
        ray_miss = ((vmax.unsqueeze(-2) @ gm_primal @ vmax.unsqueeze(-1)).squeeze(-1).squeeze(-1))[valid_mask] / lam_f[valid_mask]
        torch.testing.assert_close(ray_obs + ray_miss, torch.ones_like(ray_obs), rtol=1e-4, atol=1e-4)

        # Remark 1 Principal-Angle Rayleigh bound & canonical G_bar PSD sandwiching
        clean = ev["clean_full"]
        base_obs = ev["base_obs"]
        t_idx = torch.arange(96)
        mask_a = base_obs & ((t_idx % 16) < 8)[None, :, None]
        mask_b = base_obs & ((t_idx % 2) == 0)[None, :, None]
        clean_p = base_obs.reshape(len(sub_ids), 6, 16, 7).all(dim=2).transpose(1, 2)
        idx_a = torch.arange(8, dtype=torch.long)
        idx_b = torch.arange(0, 16, 2, dtype=torch.long)
        perm_b = torch.tensor([0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15], dtype=torch.long)
        lags = torch.tensor(_pava_nonincreasing_nonneg([0.82 ** k for k in range(16)]), dtype=torch.float32)
        lags[0] = 1.0
        pos = torch.arange(16, dtype=torch.long)
        k_iso = lags[(pos[:, None] - pos[None, :]).abs()]
        k0_a = k_iso[idx_a.unsqueeze(-1), idx_a.unsqueeze(0)]
        k0_b = k_iso[idx_b.unsqueeze(-1), idx_b.unsqueeze(0)]
        out = _eval_task_a_batch(model, clean, base_obs, mask_a, mask_b, ph, clean_p, idx_a, idx_b, perm_b, k0_a, k0_b)
        self.assertTrue(np.all(out["psd_sandwich_ok"] == 1))
        self.assertEqual(len(out["theta_rad"]), int(clean_p.sum().item()))

    def test_mbb_block_lengths_circular_perm_and_holm(self):
        rng = np.random.default_rng(197)
        n_win = 320
        x = rng.normal(size=n_win)
        z = rng.normal(size=n_win)
        y = 0.65 * x + 0.20 * z + 0.15 * rng.normal(size=n_win)

        for block_len in (96, 192, 288):
            idx = _build_mbb_indices(n_win, block_len, resamples=200, seed=197)
            self.assertEqual(idx.shape, (200, n_win))
            self.assertTrue(np.all((idx >= 0) & (idx < n_win)))

        # Paired MBB CI interface with varying block lengths on Air-Quality / synthetic losses
        diff = np.abs(rng.normal(loc=0.08, scale=0.04, size=(1, n_win)))
        for block_len in (96, 192, 288):
            ci_low, ci_high = paired_ci(diff, block_len, resamples=200, seed=197)
            self.assertGreater(ci_low, 0.0)
            self.assertLess(ci_low, float(diff.mean()))
            self.assertGreater(ci_high, float(diff.mean()))

        pval = _circular_block_perm_partial_spearman(x, y, z, obs_rho=0.90, block_len=96, n_perm=99, seed=197)
        self.assertLessEqual(pval, 0.02)

        adj = _holm_adjust(np.array([0.001, 0.02, 0.04]))
        np.testing.assert_allclose(adj, np.array([0.003, 0.04, 0.04]))


if __name__ == "__main__":
    unittest.main()
