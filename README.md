# Prior-Anchored Reliability-Weighted Inverse Tokenization for Fault-Tolerant Multivariate Time Series Forecasting Systems

Anonymous supplementary repository for double-blind peer review.

This repository provides the reference PyTorch implementation and full experiment reproduction suite for **Prior-Anchored Reliability-Weighted Test-Time Regression (RW-TTR)**, a causal inverse tokenization kernel for Transformer-based multivariate time-series forecasters (`PatchTST` and `iTransformer`) under contiguous sensor blackouts and transient recovery spikes.

---

## 1. Quick Start (3-Step Verification)

Run all commands from the repository root.

### Step 1: Install Dependencies

Requires Python 3.10+ and PyTorch 2.2.2+:

```bash
pip install -r requirements.txt
```

### Step 2: Run the 32-Test Offline Verification Suite

All 32 unit tests run completely offline using the bundled fixtures (`data/ETTh1.csv` and `data/beijing_air_quality.zip`):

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
│   ├── ETTh1.csv                     # Bundled ETT hourly fixture (7 channels)
│   └── beijing_air_quality.zip       # Bundled UCI #501 air-quality fixture (72 channels)
├── docs/
│   └── REPRODUCIBILITY.md            # Detailed splits, fixed seeds, hardware & coverage protocol
├── rwttr/
│   ├── operators.py                  # Core RW-TTR operators (dual-reference scan, EMA prior, FP32 dual solve)
│   ├── models.py                     # PatchTST / iTransformer wrappers & end-to-end solver controls
│   ├── baselines.py                  # DLinear, CREST-RALW, CRIB, TimeFlies, Linear & Hard-Mask baselines
│   ├── ablations.py                  # Controlled mechanism counterfactuals & key-initialization variants
│   ├── faults.py                     # Deterministic burst-blackout & recovery-spike fault generators
│   ├── datasets.py                   # Leakage-free chronological dataset loaders & window builders
│   ├── engine.py                     # Shared configuration, evaluation loop, and deterministic seeding
│   ├── solver_accel.py               # Batched FP32 solve & inference-mode CUDA Graph scan kernels
│   ├── runner.py                     # Core training, evaluation & latency benchmark runner
│   └── training.py                   # Fixed-budget cosine training with best validation-MSE checkpointing
├── scripts/
│   ├── train_forecast.py             # Main (H=96), multi-horizon (H in {192,336,720}), and ablation CLI
│   ├── eval_sensorfault.py           # External SensorFault-Bench cross-protocol evaluation CLI
│   ├── run_diagnostics.py            # Zero-training mechanism diagnostics (--diag 1 2 3 4)
│   ├── eval_e2e_solver.py            # End-to-end solver co-adaptation evaluator (Block-16 vs. Dispersed-1)
│   ├── benchmark_latency.py          # Synchronized GPU inference latency profiler (B=1 & batched)
│   └── reporting/
│       ├── validate_runs.py          # Run integrity & schedule adherence validator
│       ├── paired_stats.py           # Cross-seed paired t-tests, Holm-Bonferroni, Cohen's d_z & MBB 95% CIs
│       ├── sensorfault_report.py     # SensorFault-Bench degradation & ratio summary builder
│       ├── ablation_summary.py       # Controlled mechanism ablation aggregator
│       ├── build_tables.py           # Regenerates all CSV/LaTeX tables, 195 macros & coverage ledger
│       └── build_figures.py          # Regenerates all five manuscript vector PDF figures
└── tests/
    ├── test_operators.py             # Operator causality, dual/primal equivalence, FP16 safety
    ├── test_ablations.py             # Dual-reference vs. single-reference gate & key-init checks
    ├── test_baselines.py             # Multi-backbone & external baseline differentiability checks
    ├── test_pipeline.py              # Dataset splits, chunking parity & budget validation checks
    └── test_e2e_solver.py            # End-to-end scalar/diagonal solver parity & gradient checks
```

---

## 3. Reproducing Paper Results

| Manuscript Target | Scope / Content | Script & Key Command |
| :--- | :--- | :--- |
| Main `H=96` Suite (`tab:main_h96`, `tab:paired_summary`, `tab:clean_h96`, `tab:mbb_ci_full`) | 12 models × 5 datasets (`H=96`), paired gains, `SF-Clean`, MBB 95% CIs | `python scripts/train_forecast.py --datasets ETTh1 ETTm1 Weather Air-Quality --horizons 96 --eta0 0.5 --epochs 60 --patience 8 --eval-batch 64 --chunk-size 256 --output results/stage45-formal/local` (for Electricity: `--datasets Electricity --epochs 80 --eval-batch 32`) |
| Long-Horizon Robustness (`tab:long_horizon`, Fig. 2) | ETTh1 & Weather across `H in {192, 336, 720}`, seeds `{17, 43, 89}` | `python scripts/train_forecast.py --datasets ETTh1 Weather --horizons 192 336 720 --seeds 17 43 89 --eta0 0.5 --epochs 60 --patience 8 --eval-batch 64 --chunk-size 256 --output results/stage45-formal/long` |
| SensorFault-Bench Transfer (`tab:sensorfault`) | 9 models × `{clean, robust}` × 3 seeds on external benchmark | `python scripts/eval_sensorfault.py --upstream <path-to-sensorfault-bench> --eta0 0.5 --seeds 17 43 89 --output results/stage45-sensorfault-local` |
| Four Mechanism Diagnostics (`tab:fft_bands`, `tab:solver_swap` Panel A, `tab:gate_shift_spike`, Figs. 3 & 4) | `--diag 1 2 3 4`: key-kernel decay, spectral tertiles, locked-weight solver swaps, Parseval FFT bands, 30-checkpoint gate probe | `python scripts/run_diagnostics.py --diag 1 2 3 4 --output results/stage5-diagnostics` |
| End-to-End Solver Controls (`tab:solver_swap` Panel B, `tab:e2e_solver_app`) | 60-epoch `itrans_learnable_scalar` & `itrans_diag_dual` vs. `itrans_full` (`Block-16` vs. `Dispersed-1`) | `python scripts/train_forecast.py --datasets ETTh1 Weather --horizons 96 --models itrans_learnable_scalar itrans_diag_dual --seeds 17 43 89 --eta0 0.5 --epochs 60 --patience 8 --eval-batch 64 --chunk-size 256 --output results/stage5-e2e-solver/cloud/results/main` then `python scripts/eval_e2e_solver.py --device cuda` |
| Latency Frontier (`tab:latency_pareto`, Fig. 5) | Synchronized warmed-up `B=1` streaming vs. `B=32` batch-amortized P95 latency (`C=7..321`) | `python scripts/benchmark_latency.py --batch 1 --datasets ETTh1 Weather Air-Quality Electricity --output results/stage4-latency-b1` (and `--batch 32 --output results/stage4-latency`) |
| Paper Tables, Macros & Figures | Regenerate all CSV/LaTeX tables, 195 macros, and vector PDFs | `python scripts/reporting/build_tables.py` and `python scripts/reporting/build_figures.py` |

See `docs/REPRODUCIBILITY.md` for controlled ablations (`eta0 = 0`, causal LOCF vs. damped carrier, `crest_ralw`), seed schedules, and coverage verification checks.

---

## 4. Dataset Preparation & Licensing

### Bundled Offline Datasets (Included in `data/`)
- `data/ETTh1.csv` (7 channels, 1-hour cadence, ETT benchmark)
- `data/beijing_air_quality.zip` (72 channels across 12 stations, 1-hour cadence, UCI #501)

### Additional Public Benchmarks (Not Bundled Due to Size)
To reproduce the remaining three benchmark datasets and external SensorFault-Bench transfer experiments, place the standard public files under `data/`:
- `data/ETTm1.csv` (ETT benchmark, 15-min cadence, 7 channels)
- `data/weather.csv` (Max-Planck Biogeochemistry Weather benchmark, 10-min cadence, 21 channels)
- `data/electricity.csv` (UCI ElectricityLoadDiagrams, 1-hour cadence, 321 channels)
- Upstream `SensorFault-Bench` repository pinned at commit `f8f99f57d98e0f4780003a3c5512370e185b2aa6` (passed via `--upstream`)

### License
This codebase is released under the **MIT License** (see `LICENSE`, `Copyright (c) 2026 Anonymous Authors`).

---

## 5. Anonymous Review Notice

This repository is an anonymized mirror prepared exclusively for double-blind peer review. Author names, affiliations, funding acknowledgments, and non-anonymized commit history have been removed. Upon acceptance, the complete deanonymized repository and pretrained model checkpoints will be released publicly.
