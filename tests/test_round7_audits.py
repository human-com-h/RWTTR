"""Round 7 unit tests: Remark 1 (Eqs. 16-17) mathematical invariants & counterfactual weight helpers."""

import unittest
from pathlib import Path

import numpy as np
import torch

from scripts.run_nn_round7_audit import _compute_counterfactual_weights


def _eig_top(mat: np.ndarray):
    sym = 0.5 * (mat + mat.T)
    vals, vecs = np.linalg.eigh(sym)
    return float(vals[-1]), vecs[:, -1]


def _check_remark1_pair(g0_a: np.ndarray, g0_b: np.ndarray, err_a: np.ndarray, err_b: np.ndarray):
    gamma_a = g0_a + err_a
    gamma_b = g0_b + err_b

    lam0_a, v_a = _eig_top(g0_a)
    lam0_b, _ = _eig_top(g0_b)
    lam_a, _ = _eig_top(gamma_a)
    lam_b, v_b_tilde = _eig_top(gamma_b)

    ideal_gap = lam0_a - lam0_b
    actual_gap = lam_a - lam_b

    # Variational Rayleigh inequalities before subtracting
    lhs_a = lam_a
    rhs_a = lam0_a + float(v_a @ err_a @ v_a)
    lhs_b = lam_b
    rhs_b = lam0_b + float(v_b_tilde @ err_b @ v_b_tilde)

    # Eq. (16) directional lower bound
    ray_a = float(v_a @ err_a @ v_a)
    ray_b = float(v_b_tilde @ err_b @ v_b_tilde)
    delta_dir = ideal_gap + ray_a - ray_b

    # Rank-2 symmetric identity + singular values (+- sin theta)
    cos_th = float(np.clip(abs(v_a @ v_b_tilde), 0.0, 1.0))
    sin_th = float(np.sqrt(max(0.0, 1.0 - cos_th * cos_th)))
    rank2 = np.outer(v_a, v_a) - np.outer(v_b_tilde, v_b_tilde)
    r2_sv = np.linalg.svd(rank2, compute_uv=False)

    exact_diff = ray_a - ray_b
    decomposed_diff = (
        0.5 * (float(v_a @ (err_a - err_b) @ v_a) + float(v_b_tilde @ (err_a - err_b) @ v_b_tilde))
        + 0.5 * float(np.trace(rank2 @ (err_a + err_b)))
    )

    # Eq. (17) principal-angle upper bound
    norm_diff = float(np.linalg.norm(err_a - err_b, ord=2))
    norm_sum = float(np.linalg.norm(err_a + err_b, ord=2))
    rhs_eq17 = norm_diff + sin_th * norm_sum

    return {
        "lhs_a": lhs_a,
        "rhs_a": rhs_a,
        "lhs_b": lhs_b,
        "rhs_b": rhs_b,
        "actual_gap": actual_gap,
        "delta_dir": delta_dir,
        "exact_diff": exact_diff,
        "decomposed_diff": decomposed_diff,
        "sin_th": sin_th,
        "r2_nuc": float(r2_sv.sum()),
        "rhs_eq17": rhs_eq17,
    }


class TestRound7Audits(unittest.TestCase):
    def test_remark1_reviewer_2x2_flip_counterexample(self):
        """Verify Eq. (16)-(17) remain strictly valid under the reviewer's 2x2 eigenvector-flip example."""
        g0_a = np.array([[1.0, 0.2], [0.2, 1.0]], dtype=np.float64)
        g0_b = np.array([[1.0, 0.1], [0.1, 1.0]], dtype=np.float64)
        err_a = np.array([[0.0, -0.17], [-0.17, 0.0]], dtype=np.float64)
        err_b = err_a.copy()

        res = _check_remark1_pair(g0_a, g0_b, err_a, err_b)
        self.assertAlmostEqual(res["sin_th"], 1.0, places=12)
        self.assertAlmostEqual(res["actual_gap"], -0.04, places=12)
        self.assertAlmostEqual(res["delta_dir"], -0.24, places=12)
        self.assertGreaterEqual(res["lhs_a"], res["rhs_a"] - 1e-12)
        self.assertLessEqual(res["lhs_b"], res["rhs_b"] + 1e-12)
        self.assertGreaterEqual(res["actual_gap"], res["delta_dir"] - 1e-12)
        self.assertAlmostEqual(res["exact_diff"], res["decomposed_diff"], places=12)
        self.assertAlmostEqual(res["r2_nuc"], 2.0 * res["sin_th"], places=12)
        self.assertAlmostEqual(abs(res["exact_diff"]), 0.34, places=12)
        self.assertAlmostEqual(res["rhs_eq17"], 0.34, places=12)

    def test_remark1_1000_random_symmetric_matrices(self):
        """Assert zero violations across 1,000 random symmetric pairs including large rotations."""
        rng = np.random.default_rng(131)
        for idx in range(1000):
            dim = int(rng.choice([2, 4, 8, 16]))
            # Include both small and near-degenerate eigengaps to induce large rotations
            a_raw = rng.normal(size=(dim, dim))
            b_raw = rng.normal(size=(dim, dim))
            g0_a = 0.5 * (a_raw + a_raw.T)
            g0_b = 0.5 * (b_raw + b_raw.T)
            scale = 2.0 if (idx % 3 == 0) else 0.35
            ea_raw = rng.normal(scale=scale, size=(dim, dim))
            eb_raw = ea_raw + rng.normal(scale=0.3, size=(dim, dim))
            err_a = 0.5 * (ea_raw + ea_raw.T)
            err_b = 0.5 * (eb_raw + eb_raw.T)

            res = _check_remark1_pair(g0_a, g0_b, err_a, err_b)
            self.assertGreaterEqual(res["lhs_a"], res["rhs_a"] - 1e-10)
            self.assertLessEqual(res["lhs_b"], res["rhs_b"] + 1e-10)
            self.assertGreaterEqual(res["actual_gap"], res["delta_dir"] - 1e-10)
            self.assertAlmostEqual(res["exact_diff"], res["decomposed_diff"], places=9)
            self.assertAlmostEqual(res["r2_nuc"], 2.0 * res["sin_th"], places=9)
            self.assertLessEqual(abs(res["exact_diff"]), res["rhs_eq17"] + 1e-10)

    def test_precision_mass_matched_weight_builders(self):
        """Verify Trace-Matched exact trace equality (<1e-5) and Miss-Matched invariants."""
        torch.manual_seed(17)
        bsz, ch, n_p, p_len, d = 3, 4, 6, 16, 8
        wa = torch.rand(bsz, ch, n_p, p_len, dtype=torch.float32) * 0.9 + 0.05
        wb = torch.rand(bsz, ch, n_p, p_len, dtype=torch.float32) * 0.9 + 0.05
        oa = torch.zeros(bsz, ch, n_p, p_len, dtype=torch.bool)
        oa[..., :8] = True
        ob = torch.zeros(bsz, ch, n_p, p_len, dtype=torch.bool)
        ob[..., ::2] = True
        ka = torch.randn(bsz, ch, n_p, p_len, d)
        kb = torch.randn(bsz, ch, n_p, p_len, d)
        diag = torch.rand(d).abs() + 0.5
        ka_n2 = (ka * diag.rsqrt()).square().sum(dim=-1)
        kb_n2 = (kb * diag.rsqrt()).square().sum(dim=-1)

        w_map, rel_m, rel_t = _compute_counterfactual_weights(
            {"weights": wa, "obs_p": oa, "k_norm2": ka_n2},
            {"weights": wb, "obs_p": ob, "k_norm2": kb_n2},
        )
        self.assertLess(rel_m, 1e-5)
        self.assertLess(rel_t, 1e-5)

        # Observed weights strictly preserved under Miss-Matched
        _, wb_miss = w_map["Miss-Matched"]
        self.assertTrue(torch.allclose(wb_miss[ob], wb[ob]))
        # Exact trace equality per (window, channel) under Trace-Matched
        wa_tr, wb_tr = w_map["Trace-Matched"]
        tr_a = (wa_tr * ka_n2).sum(dim=(-2, -1))
        tr_b = (wb_tr * kb_n2).sum(dim=(-2, -1))
        self.assertLess(float(((tr_b - tr_a).abs() / tr_a).max()), 1e-5)
        # Zero missing weight under W_obs-Only
        wa_wo, wb_wo = w_map["W_obs-Only"]
        self.assertEqual(float(wa_wo[~oa].abs().max()), 0.0)
        self.assertEqual(float(wb_wo[~ob].abs().max()), 0.0)

    def test_round7_csv_outputs_if_present(self):
        """If Round 7 CSVs exist on disk, validate structural & precision-match assertions."""
        out_dir = Path("results/stage5-nn-round7-final")
        tr_path = out_dir / "meats_seer_training_audit.csv"
        if tr_path.is_file():
            import csv

            rows = list(csv.DictReader(tr_path.open(encoding="utf-8")))
            self.assertEqual(len(rows), 8)
            for r in rows:
                self.assertEqual(int(r["n_runs"]), 5)
        mm_path = out_dir / "mass_matched_counterfactual_summary.csv"
        if mm_path.is_file():
            import csv

            rows = list(csv.DictReader(mm_path.open(encoding="utf-8")))
            tr_rows = [r for r in rows if r["regime"] == "Trace-Matched"]
            self.assertGreater(len(tr_rows), 0)
            for r in tr_rows:
                self.assertLess(float(r["max_rel_trace_err"]), 1e-5)
        holm_path = out_dir / "meats_seer_holm12.csv"
        if holm_path.is_file():
            import csv

            hrows = list(csv.DictReader(holm_path.open(encoding="utf-8")))
            self.assertEqual(len(hrows), 96)
            for r in hrows:
                self.assertEqual(int(r["holm_family_size"]), 12)
                self.assertGreaterEqual(float(r["holm_p_adj"]) + 1e-12, float(r["paired_t_p"]))
            w_meats = [r for r in hrows if r["dataset"] == "Weather" and r["control"] == "meats"]
            self.assertEqual(len(w_meats), 24)
            self.assertTrue(all(r["holm_sig_005"] == "True" for r in w_meats))


if __name__ == "__main__":
    unittest.main()
