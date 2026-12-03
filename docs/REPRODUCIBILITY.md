# Reproducibility Guide — Prior-Anchored RW-TTR (*Neural Networks* Submission)

This guide documents the software stack, chronological dataset splits, fixed non-date random seeds, accounting across all **764 end-to-end training runs**, zero-training mechanistic/spectral/statistical audits, and exact commands to regenerate all manuscript tables (`Tables 1–14`, `Tables S1–S38`), LaTeX macros, and vector figures (`Figure_1.pdf`–`Figure_6.pdf`).

---

## 1. Environment and Verification

Run all commands from the repository root (`RWTTR/`).

- **Python & Core Libraries**: Python 3.10+, PyTorch 2.2.2+ (CUDA 12.1 tested), NumPy >= 1.26.0, SciPy >= 1.11.0, pandas >= 2.1.0, matplotlib >= 3.8.0. See `requirements.txt`.
- **LaTeX Toolchain**: `pdflatex` + `bibtex` (MiKTeX or TeX Live) with Elsevier `cas-dc.cls`.
- **FP32 Ridge Solvers**: All dual Gram linear systems (`G + c I`, `torch.linalg.solve` / batched `torch.linalg.cholesky` + `torch.cholesky_solve`) execute strictly inside `torch.autocast(..., enabled=False)` in `float32` (never `torch.linalg.inv`).
- **Offline Unit Verification (48 Tests)**:

```bash
python -m unittest discover -s tests -v
```

---

## 2. Datasets, Splits, and Leakage Prevention

| Dataset | Filename under `data/` | Channels `C` | Cadence | Chronological Split | Test Windows (`H=96`) | Source |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| ETTh1 | `ETTh1.csv` | 7 | 1 hour | 12 / 4 / 4 months | 2,785 | Zhou et al. (AAAI 2021) |
| ETTm1 | `ETTm1.csv` | 7 | 15 min | 12 / 4 / 4 months | 11,425 | Zhou et al. (AAAI 2021) |
| Weather | `weather.csv` | 21 | 10 min | 70 / 10 / 20% | 10,444 | Wu et al. (NeurIPS 2021) |
| Beijing Air-Quality | `beijing_air_quality.zip` | 72 | 1 hour | 70 / 10 / 20% | 6,917 | UCI #501 (Zhang et al. 2017) |
| Electricity | `electricity.csv` | 321 | 1 hour | 70 / 10 / 20% | 5,165 | UCI ElectricityLoadDiagrams |

- **Long-horizon rolling windows**: ETTh1 provides `2,689` (`H=192`), `2,545` (`H=336`), and `2,161` (`H=720`); Weather provides `10,348`, `10,204`, and `9,820`. Lookback `L=192` uses matched rolling bounds.
- **Leakage controls**: Channel-wise standardization is fit strictly on valid training observations; missingness and recovery perturbations apply only to lookback inputs (`L in {96, 192}`). On Beijing Air-Quality, native missing targets are excluded from both training loss and evaluation metrics (`MeaTS` also enforces masked RevIN over observed timestamps only).

---

## 3. Fixed Non-Date Random Seeds

No calendar dates or wall-clock timestamps are used as seeds or trial identifiers:

| Component | Fixed Seed(s) | Usage |
| :--- | :--- | :--- |
| Uniform 5-seed training | `17, 43, 89, 101, 137` | All 60 `H=96` dataset–model cells (`300` runs), `MeaTS` (10 runs), `SEER` (10 runs) |
| 3-seed subsets | `17, 43, 89` | Long-horizon `H in {192,336,720}`, `SensorFault-Bench`, Phase 2, solver controls, Kalman/`First-Valid`/`L=192` |
| Validation & test fault base seed | `131` | Fixed Markov burst + spike evaluation draws (split `1` val, split `2` test) |
| Dependence-aware resampling | `197` | Moving-Block Bootstrap (`B_blk in {96, 192, 288}`, `2,000` replicates) & Circular Block Permutation (`1,000` perms) |
| Upstream SensorFault-Bench | `eval_data_seed=42`, val `43` | Pinned commit `f8f99f57d98e0f4780003a3c5512370e185b2aa6` |

---

## 4. Complete 764-Run Training Ledger & Audit Modules

1. **Main `H=96` & Long-Horizon Formal Suite (`480` runs)** — `scripts/train_forecast.py`:
   - `300` uniform 5-seed `H=96` trials (`5` datasets × `12` models × `5` seeds; `epochs=60` / `80` on Electricity, `patience=8`).
   - `180` symmetric 10-model long-horizon controls (`ETTh1` & `Weather` × `H in {192,336,720}` × `3` seeds).
2. **External SensorFault-Bench (`54` runs)** — `scripts/eval_sensorfault.py`:
   - `9` models × `{clean, robust}` × `3` seeds on mask-free ETTh1.
3. **Phase 2 Structural & Anchor Controls (`99` runs)** — `scripts/train_nn_phase2.py`, `scripts/reporting/phase2_analysis.py`:
   - Anchor $2{\times}2$ factorial (`No-Anchor`, `Phase-Only`, `EMA-Only`, `Full`; `36` new runs), matched iTransformer long-horizon completion (`51` non-redundant new runs completing Table 5 alongside `4` formal controls), and single-head unanchored `TTR-orig (q=1)` (`12` runs).
4. **End-to-End Solver Co-Adaptation Controls (`12` runs)** — `scripts/train_forecast.py`, `scripts/eval_e2e_solver.py`:
   - `itrans_learnable_scalar` and `itrans_diag_dual` on `ETTh1` & `Weather` (`H=96`, 3 seeds).
5. **Round 3 Prior, Boundary Init, Lookback Scaling & MeaTS (`109` additional runs + `4` Electricity `H=96` runs counted in the 300 total)** — `scripts/train_nn_round3_controls.py`, `scripts/reporting/round3_analysis.py`:
   - 5-way prior variants (`Learnable-beta`, `Kalman-Static`, `Kalman-Dyn`), `First-Valid-Init` retrain controls (`12` runs), `L=192` long-lookback scaling (`30` runs), and 5-seed `MeaTS` (`10` runs, `lr=1e-4` with masked RevIN).
   - Supporting Stage 4.5 mechanistic ablations (`51` runs: carrier `24` + `eta0=0` `12` + `CREST-RALW` `15`) verify component design choices.
6. **Round 6 SEER Benchmark (`10` runs)** — `scripts/run_seer_baseline.py`:
   - `SEER` (ICML 2026) under identical ETTh1 & Weather 5-seed (`{17,43,89,101,137}`, `lr=1e-4`) online burst+spike training with calendar `x_mark` time features.
   - `ChannelTokenFormer` was evaluated via source-level inspection and blocked from forced adaptation due to three documented structural/protocol incompatibilities (per-period projection heads for heterogeneous sampling periods, batch-index-0 scalar `missing_flag[0, ...].item()` indexing, and inference-only unmasked RevIN).

### Zero-Training Diagnostic & Statistical Audits

- **Base Mechanism Suite**: `python scripts/run_diagnostics.py --diag 1 2 3 4`
- **Phase 1 Audit** (Dark-patch contraction across 17.0M dark patches, Proposition 1 per-patch/window spectral gap & key-kernel monotonic lag decay, 6-regime gate boundary probe, SensorFault 10,000-anchor MBB CIs):
  `python scripts/run_nn_phase1_diagnostics.py`
- **Round 3 Audit** (Air-Quality native missingness heavy-tail statistics & native subset evaluation, 5-axis 114-cell OOD grid, Weyl-stratified `Tier-1/2/3` evaluation, `Zero/First-Valid/Warm-Start` Layer-1 initialization diagnostics, Batched Cholesky vs. `solve(A, I)` vs. sequential `solve` numerical precision & `L in {96,192,336}` scaling):
  `python scripts/run_nn_round3_diagnostics.py --tasks 1,2,3,4`
- **Round 4 Single-Session Latency & Proximal Prop 1 Audit** (unified RTX 4060 CUDA Graph warmup $\ge 100$ / timed $\ge 250$ synced iterations across all models/variants/lookbacks + Layer-2 representation-level `Spearman(lam_max(G), ||u_1 - u*||_F / ||u*||_F)` across all 30 converged `H=96` `Full` checkpoints):
  `python scripts/benchmark_unified_latency.py --tasks A,B`
- **Round 5 `G_full = G_obs + G_miss` & Block-Permutation Audit** (exact trace and leading-eigenvector Rayleigh quotient shares across valid/dark/window levels, `Block-16 vs. Dispersed-1` trace-normalized $\widehat{\Gamma}$ diagnostics, dependence-aware block-$H$ MBB & Circular Block Permutation + Holm-Bonferroni):
  `python scripts/run_nn_round5_audit.py --tasks C,D`
- **Round 6 Remark 1 & MBB Sensitivity Audit** (Eq. (16)/(17) eigenvector principal-angle Rayleigh bounds, canonical `[obs(8), miss(8)]` trace-normalized $\widehat{\Gamma}$ dominance & PSD sandwiching, and MBB block-length invariance across $B_{\mathrm{blk}} \in \{96, 192, 288\}$):
  `python scripts/run_nn_round6_audit.py --tasks A,B`
- **Round 7 Final Pre-Submission Closure Audit** (Precision-Mass-Matched `Block-16` vs. `Dispersed-1` forecast counterfactuals across `Raw`/`Miss-Matched`/`Trace-Matched`/`W_obs-Only` for both independent `Full vs. First` and locked-weight `Full` Exact-Dual vs. First-Order swap across 30+30 formal checkpoints; complete 40-run MeaTS/SEER/Patch/iTrans training & early-stopping audit; and full 12-metric MBB sensitivity at $B_{\mathrm{blk}} \in \{96, 192\}$):
  `python scripts/run_nn_round7_audit.py --tasks T2 T3 T4`

---

## 5. Regenerating Paper Tables, Macros, and Figures

```bash
python scripts/reporting/build_base_tables.py
python scripts/reporting/build_tables.py
python scripts/reporting/build_figures.py
```

These commands regenerate all CSV summaries, `paper/tables/*.tex`, automated numerical macros (`mechanism_numbers.tex` & `nn_revision_numbers.tex`), and `Figure_1.pdf` through `Figure_6.pdf`.

---

## 6. Hygiene & Integrity Guarantees

No API credentials, local workstation paths, or hidden configuration artifacts are included anywhere in this repository. Remote compute credentials remain strictly external to the codebase.
