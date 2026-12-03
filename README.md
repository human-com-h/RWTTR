# Prior-Anchored Reliability-Weighted Test-Time Regression for Multivariate Time Series Forecasting under Burst Missingness and Recovery Spikes

Official PyTorch implementation and full reproducibility suite accompanying our *Neural Networks* (*Learning Systems*) submission:

- **Authors**: Zida Hao (School of Software, Xinjiang University; ORCID: `0009-0006-7718-2000`) and Yubo Li (School of Software, Xinjiang University)
- **Repository**: <https://github.com/human-com-h/RWTTR>

This codebase implements **Prior-Anchored Reliability-Weighted Test-Time Regression (RW-TTR)**—a causal dual-reference reliability gate coupled with an exact FP32 Woodbury dual MAP ridge inverse tokenizer and fixed-precision (`cD`) steady-state EMA anchor—alongside all baselines (`PatchTST`, `iTransformer`, `DLinear`, `CREST-RALW`, `CRIB`, `Timeflies`, `MeaTS`, `SEER`), prior/initialization/solver counterfactuals, and mechanistic/statistical audit suites evaluated across **764 end-to-end training runs**.

---

## 1. Quick Start (3-Step Verification)

Run all commands from the repository root (`RWTTR/`).

### Step 1: Install Dependencies

Requires Python 3.10+ and PyTorch 2.2.2+:

```bash
pip install -r requirements.txt
```

### Step 2: Run the 48-Test Offline Verification Suite

All 48 unit tests run completely offline using synthetic tensors and the bundled fixtures (`data/ETTh1.csv` and `data/beijing_air_quality.zip`):

```bash
python -m unittest discover -s tests -v
```

### Step 3: Minimal Runnable Smoke Test (`ETTh1`)

Execute a minimal end-to-end training and evaluation pass on the bundled `ETTh1.csv` fixture (switch `--device cpu` to `--device cuda` when a CUDA GPU is available):

```bash
python scripts/train_forecast.py \
  --datasets ETTh1 --horizons 96 --models patch_full \
  --seeds 17 --eta0 0.5 --epochs 1 --steps 2 \
  --val-windows 32 --eval-batch 32 --chunk-size 64 \
  --device cpu --output results/smoke_etth1
```

---

## 2. Repository Structure

```text
RWTTR/
├── README.md
├── LICENSE
├── requirements.txt
├── data/
│   ├── ETTh1.csv                         # Bundled ETT hourly fixture (7 channels)
│   └── beijing_air_quality.zip           # Bundled UCI #501 air-quality fixture (72 channels)
├── docs/
│   └── REPRODUCIBILITY.md                # Full splits, fixed seeds, 764-run ledger & audits
├── rwttr/
│   ├── __init__.py
│   ├── operators.py                      # Causal dual-ref scan, First-Valid init, EMA & Kalman priors, FP32 dual solve, CUDA Graph
│   ├── models.py                         # PatchTST & iTransformer RW-TTR wrappers and solver variants
│   ├── baselines.py                      # DLinear, CREST-RALW, CRIB, Timeflies, MeaTS (Masked RevIN), SEER (MoE + replacement)
│   ├── ablations.py                      # Controlled gate, key-initialization, and Batched Cholesky counterfactuals
│   ├── faults.py                         # Deterministic Markov burst-blackout & recovery-spike fault generators
│   ├── datasets.py                       # Leakage-free chronological loaders, native Air-Quality & extreme burst views
│   ├── engine.py                         # Shared configuration, deterministic seeding, and evaluation harness
│   ├── solver_accel.py                   # Batched FP32 solve & Equal-Mass collinear spectral controls
│   ├── runner.py                         # Unified model builder, SensorFault-Bench & latency evaluation runner
│   └── training.py                       # Fixed-budget cosine training with best validation-MSE checkpointing
├── scripts/
│   ├── train_forecast.py                 # Main uniform 5-seed H=96 & multi-horizon (H in {192,336,720}) trainer
│   ├── eval_sensorfault.py               # External SensorFault-Bench cross-protocol transfer CLI
│   ├── run_diagnostics.py                # Base zero-training mechanism diagnostics (--diag 1 2 3 4)
│   ├── eval_e2e_solver.py                # End-to-end solver co-adaptation evaluator (Block-16 vs. Dispersed-1)
│   ├── benchmark_latency.py              # Synchronized per-batch GPU inference latency profiler
│   ├── benchmark_unified_latency.py      # Single-session RTX 4060 CUDA Graph latency & Prop 1 proximal Spearman audit
│   ├── run_nn_phase1_diagnostics.py      # Dark-patch contraction, Prop 1 Weyl/per-patch audit, 6-regime gate probe, SF MBB CIs
│   ├── train_nn_phase2.py                # Phase 2 99-run matrix: Anchor 2x2 factorial, matched long-horizon & TTR-orig (q=1)
│   ├── run_nn_round3_diagnostics.py      # Air-Quality heavy tails, 5-axis 114-cell OOD grid, Warm/First-Valid init, Cholesky & L scaling
│   ├── train_nn_round3_controls.py       # Kalman-Static/Dyn, Learnable-beta, First-Valid, L=192 & 5-seed MeaTS controls
│   ├── run_nn_round5_audit.py            # Complete G_full = G_obs + G_miss Rayleigh decomposition & block-H MBB / permutation tests
│   ├── run_nn_round6_audit.py            # Remark 1 principal-angle Rayleigh bound, canonical G_bar dominance & MBB B={96,192,288}
│   ├── run_nn_round7_audit.py            # Precision-mass-matched counterfactuals (Raw/Miss/Trace/W_obs), 40-run audit & 12-metric MBB B=192
│   ├── run_seer_baseline.py              # 5-seed SEER (ICML 2026) benchmark & RTX 4060 latency comparison
│   └── reporting/
│       ├── validate_runs.py              # Run integrity & fixed cosine schedule validator
│       ├── paired_stats.py               # Paired t-tests, Holm-Bonferroni, Cohen's d_z & MBB 95% CIs
│       ├── sensorfault_report.py         # SensorFault-Bench degradation & ratio summary builder
│       ├── ablation_summary.py           # Stage 4.5 Task 1 controlled ablation aggregator
│       ├── phase2_analysis.py            # Phase 2 Anchor 2x2 decomposition, Table 5 FFT & TTR-orig summary
│       ├── round3_analysis.py            # Kalman 5-way prior, L=192 scaling & 5-seed MeaTS summary
│       ├── build_base_tables.py          # Base CSV tables, coverage ledger & initial macros
│       ├── build_tables.py               # Complete Neural Networks CSV/LaTeX tables (Tables 1-14, S1-S38) & macros
│       └── build_figures.py              # Publication vector PDF figures (Figure_1.pdf .. Figure_6.pdf)
└── tests/
    ├── test_operators.py                 # Operator causality, dual/primal ridge equivalence & FP16 safety
    ├── test_ablations.py                 # Dual-ref vs. single-ref gate & key-init counterfactual checks
    ├── test_baselines.py                 # Multi-backbone, CREST-RALW, CRIB, Timeflies differentiability checks
    ├── test_pipeline.py                  # Chronological splits, chunking parity & budget validator checks
    ├── test_e2e_solver.py                # Learnable-scalar / diagonal-dual parity & gradient checks
    ├── test_nn_extensions.py             # Kalman-Static/Dyn, Learnable-beta, TTR-orig, First-Valid/Warm-Start, Cholesky, MeaTS, L=192/336
    ├── test_round6_audits.py             # SEER, G_full Rayleigh/trace/PSD identities, Remark 1 bounds & MBB B={96,192,288}
    └── test_round7_audits.py             # Remark 1 2x2 eigenvector-flip counterexample, 1,000 random pairs & precision-matched weights
```

---

## 3. Reproducing Paper Results & Audits

All random seeds are fixed non-date integers: training `{17, 43, 89, 101, 137}` (uniform 5-seed `H=96`, MeaTS, and SEER; `{17, 43, 89}` on 3-seed subsets), validation/test disturbance seed `131`, and dependence-aware MBB / Circular Block Permutation seed `197`.

| Manuscript Target | Scope / Content | Key Entry Point |
| :--- | :--- | :--- |
| Main `H=96` & Long-Horizon Suite (`480` trials) | 300 uniform 5-seed `H=96` trials (60 cells) + 180 long-horizon symmetric 10-model controls (`H in {192, 336, 720}`) | `python scripts/train_forecast.py --datasets ETTh1 ETTm1 Weather Air-Quality --horizons 96 --eta0 0.5 --epochs 60 --patience 8 --eval-batch 64 --chunk-size 256` |
| SensorFault-Bench Transfer (`54` trials) | 9 models × `{clean, robust}` × 3 seeds on external ETTh1 benchmark | `python scripts/eval_sensorfault.py --upstream <path-to-sensorfault-bench> --eta0 0.5 --seeds 17 43 89` |
| Phase 2 Controls (`99` trials) & E2E Solver (`12` trials) | 2×2 Anchor decomposition, matched iTrans `H>96`, `TTR-orig (q=1)`, and `learnable_scalar` / `diag_dual` | `python scripts/train_nn_phase2.py` & `python scripts/eval_e2e_solver.py --device cuda` |
| Round 3 Prior/Init/Scaling (`109` + 4 B1 runs) | 5-way Kalman/Learnable-$\beta$ priors, `First-Valid`, `L=192`, 5-seed `MeaTS` | `python scripts/train_nn_round3_controls.py` & `python scripts/reporting/round3_analysis.py` |
| Round 6 SEER 5-Seed Benchmark (`10` runs) | `SEER` (ICML 2026) under identical ETTh1/Weather 5-seed budget + RTX 4060 latency (`ChannelTokenFormer` excluded via 3 verified source-level barriers) | `python scripts/run_seer_baseline.py --datasets ETTh1 Weather --summarize --latency` |
| Zero-Training Mechanistic & Statistical Audits | Base diagnostics (`--diag 1 2 3 4`), Dark-patch contraction, 6-regime gate, 114-cell OOD, Air-Quality heavy tails, `G_full=G_obs+G_miss` Rayleigh decomposition, Remark 1 Principal-Angle Rayleigh & $\widehat{\Gamma}$ dominance, Precision-Mass-Matched counterfactuals, 40-run MeaTS/SEER audit, MBB $B_{\mathrm{blk}}\in\{96,192,288\}$ & Circular Block Permutation, Unified RTX 4060 CUDA Graph latency | `python scripts/run_diagnostics.py --diag 1 2 3 4`, `scripts/run_nn_phase1_diagnostics.py`, `scripts/run_nn_round3_diagnostics.py`, `scripts/benchmark_unified_latency.py`, `scripts/run_nn_round5_audit.py`, `scripts/run_nn_round6_audit.py`, `scripts/run_nn_round7_audit.py` |
| Paper Tables, Macros & Vector Figures | Regenerate all base/revision CSVs, LaTeX tables (`Tables 1–14`, `S1–S38`), numerical macros & `Figure_1.pdf..Figure_6.pdf` | `python scripts/reporting/build_base_tables.py && python scripts/reporting/build_tables.py && python scripts/reporting/build_figures.py` |

See `docs/REPRODUCIBILITY.md` for complete dataset split details, 764-run trial accounting, protocol definitions, and hardware latency calibration.

---

## 4. Dataset Preparation & Licensing

### Bundled Offline Datasets (Included in `data/`)
- `data/ETTh1.csv` (7 channels, 1-hour cadence, ETT benchmark)
- `data/beijing_air_quality.zip` (72 channels across 12 stations, 1-hour cadence, UCI #501)

### Additional Public Benchmarks (Not Bundled Due to Size)
Place standard public CSVs under `data/` to reproduce the full five-dataset suite:
- `data/ETTm1.csv` (ETT benchmark, 15-min cadence, 7 channels)
- `data/weather.csv` (Max-Planck Biogeochemistry Weather benchmark, 10-min cadence, 21 channels)
- `data/electricity.csv` (UCI ElectricityLoadDiagrams, 1-hour cadence, 321 channels)
- Upstream `SensorFault-Bench` repository pinned at commit `f8f99f57d98e0f4780003a3c5512370e185b2aa6` (passed via `--upstream`)

### License
Released under the **MIT License** (see `LICENSE`, `Copyright (c) 2026 Zida Hao and Yubo Li`).
