# Reproducibility Guide for Prior-Anchored RW-TTR

This document specifies the software environment, datasets, deterministic non-date random seeds, hardware/runtime footprint, verification checks for all **527 formal trials** (`422` Task 3 + `54` Task 2 + `51` Task 1) plus **12 end-to-end solver control trials** (isolated under `results/stage5-e2e-solver/`), and the single-command pipeline that regenerates every CSV table, LaTeX fragment, macro, vector figure, and compiled PDF in the manuscript.

---

## 1. Environment and Dependencies

Run all commands from the repository root.

- **Python & Core Libraries**: Python 3.10+, PyTorch 2.2.2 (CUDA 12.1), NumPy, SciPy, pandas, matplotlib.
- **LaTeX Toolchain**: `pdflatex` (MiKTeX or TeX Live) with standard packages (`lmodern`, `amsmath`, `amssymb`, `amsthm`, `booktabs`, `longtable`, `multirow`, `makecell`, `graphicx`, `xcolor`, `algorithm`, `algpseudocode`, `hyperref`).
- **Unit Verification**: Verify operator causality, exact dual vs. primal ridge agreement, FP16 autocast safety, damped carrier isolation, and zero-initial-precision checks before running experiments:

```bash
python -m unittest discover -s tests -v
# or: pytest -q tests/
```

---

## 2. Datasets, Splits, and Preprocessing

Place raw data archives under `data/`:

| Dataset | Filename under `data/` | Channels `C` | Cadence | Chronological Split | Test Windows (`H=96`) | Source |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| ETTh1 | `ETTh1.csv` | 7 | 1 hour | 12 / 4 / 4 months | 2,785 | Zhou et al. (AAAI 2021) |
| ETTm1 | `ETTm1.csv` | 7 | 15 min | 12 / 4 / 4 months | 11,425 | Zhou et al. (AAAI 2021) |
| Weather | `weather.csv` | 21 | 10 min | 70 / 10 / 20% | 10,444 | Wu et al. (NeurIPS 2021) |
| Beijing Air-Quality | `beijing_air_quality.zip` | 72 | 1 hour | 70 / 10 / 20% | 6,917 | UCI #501 (Zhang et al. 2017) |
| Electricity | `electricity.csv` | 321 | 1 hour | 70 / 10 / 20% | 5,165 | UCI ElectricityLoadDiagrams |

- **Long-horizon valid rolling test windows**: ETTh1 has `2,689` (`H=192`), `2,545` (`H=336`), and `2,161` (`H=720`); Weather has `10,348` (`H=192`), `10,204` (`H=336`), and `9,820` (`H=720`).
- **Leakage prevention**: Channel-wise standardization uses only valid observations from the chronological training segment. Perturbations are applied exclusively to lookback inputs (`L=96`, `P=16`). On Beijing Air-Quality, native missing targets are masked out of both training loss and evaluation metrics. Each run records exact data SHA-256 hashes, split boundaries, and window counts inside its `config.json`.

---

## 3. Deterministic Non-Date Random Seeds

All random seeds are fixed non-date integers (no calendar dates or timestamps are ever used as seeds or identifiers):

| Component | Fixed Seed(s) | Scope / Derivation |
| :--- | :--- | :--- |
| Core `H=96` training seeds | `17, 43, 89, 101, 137` | All 12 models on ETTh1, ETTm1, Weather, Air-Quality; 10 models on Electricity |
| 3-seed subset | `17, 43, 89` | Electricity `dlinear` & `crest_ralw` (`H=96`); all long-horizon (`H in {192, 336, 720}`); Task 1; Task 2 |
| Training disturbance RNG stream | `[seed, dataset_id, 50, 16]` | Passed to `np.random.SeedSequence` (50% missing rate, `B=16` burst length) |
| Validation & test disturbance base seed | `131` | Split IDs `1` (val) and `2` (test), deterministically derived per dataset and window start index |
| Moving-block bootstrap seed | `197` | 2,000 replicates, block length `= H`, chronologically ordered paired test windows |
| Upstream SensorFault-Bench (Task 2) | `eval_data_seed=42`, val `43` | Fixed upstream commit `f8f99f57d98e0f4780003a3c5512370e185b2aa6`; 10,000 shared test anchors |

---

## 4. Experiment Entry Points

### Task 1 · Mechanism & Controlled Ablations (`51` trials)
- **Damped carrier vs. causal LOCF (`24` trials)**: 4 datasets (ETTh1, ETTm1, Weather, Air-Quality) × 2 backbones × 3 seeds (`results/stage45-carrier/`).
- **Zero initial missing precision `eta0 = 0` (`12` trials)**: ETTh1 & Electricity × 2 backbones × 3 seeds (`results/stage45-eta-etth1/`, `results/stage45-eta-electricity/`).
- **CREST RALW verification (`15` trials)**: 5 datasets × 3 seeds (`results/stage45-crest-*/`).
- Aggregation script: `scripts/reporting/ablation_summary.py` (following individual runs via `scripts/train_forecast.py`).

### Task 2 · External SensorFault-Bench (`54` trials)
- 9 models (`patch_linear`, `patch_hard`, `patch_full`, `itrans_linear`, `itrans_full`, `dlinear`, `crest_ralw`, `crib`, `timeflies`) × 2 training regimes (`clean`, `robust`) × 3 seeds (`17, 43, 89`) on upstream ETTh1 with an all-observed test mask.

```bash
python scripts/eval_sensorfault.py \
  --upstream <path-to-sensorfault-bench-repo> \
  --eta0 0.5 --models patch_full --seeds 17 43 89 \
  --output results/stage45-sensorfault-local
```

### Task 3 · Full-Window Main (`H=96`) and Multi-Horizon (`H in {192, 336, 720}`) Suite (`422` trials)
- **`H=96` (`296` trials)**: 4 smaller datasets × 12 models × 5 seeds (`240`) + Electricity 10 models × 5 seeds + 2 models × 3 seeds (`56`).
- **Long horizons (`126` trials)**: ETTh1 & Weather × `H in {192, 336, 720}` × 7 models × 3 seeds (`17, 43, 89`).
- **Unified budgets**: `epochs=T_max=60`, `eval_batch=64`, `chunk_size=256` on the four smaller datasets; `epochs=T_max=80`, `eval_batch=32`, `chunk_size=256` on Electricity; uniform `patience=8` with best validation-MSE checkpoint selection and `eta0=0.5`, `consistency_weight=0.0` for RW-TTR variants.

```bash
python scripts/train_forecast.py \
  --datasets ETTh1 --horizons 96 --models patch_full \
  --eta0 0.5 --epochs 60 --patience 8 --eval-batch 64 --chunk-size 256 \
  --output results/stage45-formal/local
```

### Zero-Training Mechanism Diagnostics (`--diag 1 2 3 4`)
Evaluate converged formal checkpoints (`results/stage45-formal/*/model.pt`) without retraining to generate empirical key-kernel decay (`key_kernel_*.csv`), spectral-concentration tertile bridges (`spectral_bucket_*.csv`), locked-weight solver-swap controls (`solver_swap_*.csv`), exact Parseval 1D FFT residual decompositions (`fft_residual_*.csv`), and the 30-checkpoint Dual-Reference vs. Single-Reference Recovery Spike / True Level Shift probe (`gate_shift_vs_spike.csv`) under `results/stage5-diagnostics/`:

```bash
python scripts/run_diagnostics.py --diag 1 2 3 4 --output results/stage5-diagnostics
```

### End-to-End Solver Co-Adaptation Controls (`12` trials)
Retrain matched iTransformer controls replacing the full Gram inverse with per-head `itrans_learnable_scalar` (initialized at `0.15`) or `itrans_diag_dual` across `{ETTh1, Weather}` × `H=96` × seeds `{17, 43, 89}` under identical formal budgets (`epochs=T_max=60`, `patience=8`, `eta0=0.5`, `eval_batch=64`, `chunk_size=256`). Results reside cleanly in `results/stage5-e2e-solver/` without altering `results/stage45-formal/`:

```bash
python scripts/train_forecast.py --datasets ETTh1 Weather --horizons 96 --models itrans_learnable_scalar itrans_diag_dual --seeds 17 43 89 --eta0 0.5 --epochs 60 --patience 8 --eval-batch 64 --chunk-size 256 --output results/stage5-e2e-solver/cloud/results/main
python scripts/eval_e2e_solver.py --device cuda
```

---

## 5. Coverage Verification (`422 + 54 + 51 = 527` Trials)

Run the following verification command from the repository root to assert exact trial counts across Task 1, Task 2, and Task 3 (verifying `anchors.npz` recomputation, `windows.npz` alignment, cosine schedule adherence, and best-validation checkpoints):

```bash
python -c "
import json
from pathlib import Path
cov = json.loads(Path('paper/tables/coverage.json').read_text(encoding='utf-8'))
t1 = (
    len(list(Path('results/stage45-carrier').glob('*/result.json')))
    + len(list(Path('results/stage45-eta-etth1').glob('*/result.json')))
    + len(list(Path('results/stage45-eta-electricity').glob('*/result.json')))
    + sum(len(list(p.glob('*/result.json'))) for p in Path('results').glob('stage45-crest-*') if p.name != 'stage45-crest-weather-diagnostic')
)
assert cov['sensorfault'] == {'verified': 54, 'expected': 54}, cov
assert cov['forecast']['verified'] == 422 and cov['forecast']['expected'] == 422, cov
assert cov['forecast']['h96'] == {'verified': 296, 'expected': 296}, cov
assert cov['forecast']['long'] == {'verified': 126, 'expected': 126}, cov
assert t1 == 51, f'Expected 51 Task 1 trials, got {t1}'
print(f'ALL VERIFIED: Task3={cov[\"forecast\"][\"verified\"]}/422, Task2={cov[\"sensorfault\"][\"verified\"]}/54, Task1={t1}/51 (Total={422+54+t1})')
"
```

---

## 6. Hardware, Memory, and Runtime Summary

- **Local workstation**: NVIDIA GeForce RTX 4060 Laptop GPU (8 GiB VRAM) + host CPU. Executed all `51` Task 1 trials, `6` CPU DLinear + `2` GPU priority Task 2 trials, `28` Task 3 trials (local ETTh1/Weather/long-horizon shards), and the synchronized GPU latency benchmark (`results/stage4-latency/latency_benchmark.csv`).
- **Cloud compute**: Independent single-GPU Tesla T4 processes (16 GiB VRAM each, strictly `CUDA_VISIBLE_DEVICES=0` and `1` without DDP). Executed `46` Task 2 trials and `394` Task 3 formal trials (plus calibration runs).
- **Measured Task 3 compute footprint**: Across all formal result archives (`422` formal trials + calibration records), cumulative GPU training time is **44.95 GPU-hours** and full-window evaluation time is **4.62 GPU-hours**.
- **Electricity calibration peaks (Tesla T4, `eval_batch=32`, `chunk_size=256`)**: `iTrans Full` peaked at `2.60 / 3.05 GiB` (allocated / reserved) in training and `2.59 / 3.26 GiB` in evaluation; `CRIB` peaked at `0.57 / 0.83 GiB` in training and `0.78 / 1.28 GiB` in evaluation.
- **Inference latency (RTX 4060, synchronized warmed-up batches)**: Batched exact FP32 `torch.linalg.solve` plus inference-mode CUDA Graph Layer-1 scan reduces P95 batch latency from `27.54 ms -> 8.40 ms` (`3.28x`) on ETTh1 PatchTST (`B=32`, `0.26 ms/sample` amortized) and from `26.41 ms -> 9.00 ms` (`2.93x`) on Weather iTransformer (`B=32`). For true single-sample deployment (`B=1`, `results/stage4-latency-b1/latency_benchmark.csv`, generated via `python scripts/benchmark_latency.py --batch 1 --datasets ETTh1 Weather Air-Quality Electricity --output results/stage4-latency-b1`), warmed-up `Patch Full` / `iTrans Full (CUDA Graph)` P95 latency stays within `8.00-8.99 ms` across all four channel scales (`C=7..321`).

---

## 7. One-Command Paper Rebuild

Regenerate every CSV table, LaTeX table fragment (main-text tables, full `SF-Clean`, cross-seed paired t-tests with Holm-Bonferroni `p_adj` & Cohen's `d_z`, MBB 95% CIs, two-panel solver-swap + E2E co-adaptation table, gate probe, accuracy-latency Pareto separating amortized vs. `B=1` P95, FFT bands, and Appendix tables), automated LaTeX numerical macros (`paper/tables/mechanism_numbers.tex`, 195 macros), coverage ledger (`paper/tables/coverage.json`), and all five vector PDF figures (`paper/figures/*.pdf`):

```bash
python scripts/reporting/build_tables.py
```

Then compile the manuscript cleanly with two `pdflatex` passes:

```bash
cd paper
pdflatex -interaction=nonstopmode -halt-on-error rwttr.tex
pdflatex -interaction=nonstopmode -halt-on-error rwttr.tex
```

---

## 8. Credential and Privacy Hygiene

No authentication credentials, remote credential files, or user-specific local absolute paths are stored in the codebase, results summaries, or manuscript sources. Remote runners authenticate strictly via environment credentials supplied outside the repository.
