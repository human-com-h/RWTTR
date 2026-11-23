"""Run Stage 3 R4 experiments: (a) equal-mass consecutive vs dispersed spectral/prediction control;
(b) latency breakdown & vectorization / Cholesky / CUDA Graph / fused CUDA scan benchmark."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from rwttr.models import ForecastModel
from rwttr.ablations import build_recheck_model
from rwttr.engine import EVALUATION_SEED, Series, Settings
from rwttr.operators import RIDGE_SCALE, ridge_update


def build_patch_masks(n_win, n_ch, n_patch, patch_len, active_k, seed):
    """Build equal-mass (sum w = active_k) masks across 4 geometries for all patches."""
    rng = np.random.default_rng(seed)
    masks = {}

    head = np.zeros(patch_len, dtype=np.float32)
    head[:active_k] = 1.0
    masks["consec_head"] = np.broadcast_to(head, (n_win, n_ch, n_patch, patch_len)).copy()

    even_idx = np.round(np.linspace(0, patch_len - 1, active_k)).astype(int)
    even = np.zeros(patch_len, dtype=np.float32)
    even[even_idx] = 1.0
    masks["dispersed_even"] = np.broadcast_to(even, (n_win, n_ch, n_patch, patch_len)).copy()

    total = n_win * n_ch * n_patch
    starts = rng.integers(0, patch_len - active_k + 1, size=total)
    consec_rand = np.zeros((total, patch_len), dtype=np.float32)
    for row, start in enumerate(starts):
        consec_rand[row, start : start + active_k] = 1.0
    masks["consec_rand"] = consec_rand.reshape(n_win, n_ch, n_patch, patch_len)

    disp_rand = np.zeros((total, patch_len), dtype=np.float32)
    for row in range(total):
        idx = rng.choice(patch_len, size=active_k, replace=False)
        disp_rand[row, idx] = 1.0
    masks["dispersed_rand"] = disp_rand.reshape(n_win, n_ch, n_patch, patch_len)
    return masks


def build_sequence_50pct_masks(n_win, length, n_ch, seed):
    """Build exact 48/96 observed masks across consecutive-block and dispersed geometries."""
    rng = np.random.default_rng(seed)
    masks = {}

    def periodic_mask(period, on_len):
        out = np.zeros((n_win, length, n_ch), dtype=bool)
        shifts = rng.integers(0, period, size=(n_win, n_ch))
        base = np.arange(length)
        for w in range(n_win):
            for c in range(n_ch):
                out[w, :, c] = ((base + shifts[w, c]) % period) < on_len
        return out

    masks["block16"] = periodic_mask(32, 16)
    masks["block8"] = periodic_mask(16, 8)
    masks["dispersed1"] = periodic_mask(2, 1)

    disp_rand = np.zeros((n_win, length, n_ch), dtype=bool)
    half = length // 2
    for w in range(n_win):
        for c in range(n_ch):
            disp_rand[w, rng.choice(length, size=half, replace=False), c] = True
    masks["dispersed_rand"] = disp_rand
    return masks


def load_model_from_dir(trial_dir, device):
    cfg = json.loads((trial_dir / "config.json").read_text(encoding="utf-8"))
    ts = cfg["training_settings"]
    model = build_recheck_model(
        method=cfg["method"],
        gate_mode=cfg["gate_mode"],
        use_anchor=cfg["use_anchor"],
        key_init=cfg["key_init"],
        lookback=ts["lookback"],
        horizon=ts["horizon"],
        patch=ts["patch"],
        width=ts["width"],
        heads=ts["target_heads"],
        layers=ts["encoder_layers"],
        dropout=ts["dropout"],
        missing_floor=ts["missing_floor"],
    ).to(device)
    state = torch.load(trial_dir / "model.pt", map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model, cfg


@torch.no_grad()
def analyze_patch_spectral_control(model, clean_values, device, seed=EVALUATION_SEED):
    """Measure equal-mass consecutive vs dispersed spectrum, first-order error, and lag-cosine profile."""
    tok = model.tokenizer
    patches = clean_values.transpose(1, 2).reshape(clean_values.shape[0], clean_values.shape[2], -1, tok.patch)
    keys = torch.nn.functional.normalize(
        tok.keys(patches[..., None]).float() + tok.key_position.float(), dim=-1
    )
    targets = tok.targets(patches[..., None]).float() + tok.target_position.float()
    diagonal = torch.nn.functional.softplus(tok.raw_diagonal.float()) + 1e-3
    anchor = keys.new_zeros((tok.width, tok.heads))

    # Lag similarity profile of keys and whitened keys on clean test patches.
    inv_root = diagonal.rsqrt()
    whitened_keys = keys * inv_root
    cos_mat = (keys @ keys.transpose(-1, -2)).mean(dim=(0, 1, 2)).cpu().numpy()
    wgram_mat = (whitened_keys @ whitened_keys.transpose(-1, -2)).mean(dim=(0, 1, 2)).cpu().numpy()
    wk_norm = torch.nn.functional.normalize(whitened_keys, dim=-1)
    wcos_mat = (wk_norm @ wk_norm.transpose(-1, -2)).mean(dim=(0, 1, 2)).cpu().numpy()

    lag_rows = []
    for lag in range(tok.patch):
        lag_rows.append(
            {
                "lag": lag,
                "key_cos_mean": float(np.diag(cos_mat, k=lag).mean()),
                "whitened_gram_mean": float(np.diag(wgram_mat, k=lag).mean()),
                "whitened_cos_mean": float(np.diag(wcos_mat, k=lag).mean()),
            }
        )

    n_win, n_ch, n_patch, patch_len = patches.shape
    spectral_rows = []
    for active_k in (4, 8, 12):
        masks = build_patch_masks(n_win, n_ch, n_patch, patch_len, active_k, seed + active_k)
        for geom_name, w_np in masks.items():
            weights = torch.as_tensor(w_np, device=device)
            full, metrics = ridge_update(keys, targets, weights, diagonal, anchor, "full", diagnostics=True)
            first, _ = ridge_update(keys, targets, weights, diagonal, anchor, "first", diagnostics=False)
            whitened = diagonal.sqrt()[:, None]
            u_star_norm = (full * whitened).norm(dim=(-2, -1))
            # trace(G) = sum_t w_t ||D^-1/2 k_t||^2
            trace_g = (weights[..., None] * whitened_keys.square()).sum(dim=(-1, -2))
            lam_max = metrics[..., 0] * RIDGE_SCALE
            spec_share = lam_max / trace_g.clamp_min(1e-8)
            err = metrics[..., 1]
            rel_err = err / u_star_norm.clamp_min(1e-8)
            spectral_rows.append(
                {
                    "active_k": active_k,
                    "geometry": geom_name,
                    "lambda_max_over_c_mean": float(metrics[..., 0].mean()),
                    "lambda_max_over_c_p95": float(metrics[..., 0].quantile(0.95)),
                    "trace_over_c_mean": float((trace_g / RIDGE_SCALE).mean()),
                    "spectral_share_mean": float(spec_share.mean()),
                    "spectral_share_p95": float(spec_share.quantile(0.95)),
                    "whitened_error_mean": float(err.mean()),
                    "whitened_error_p95": float(err.quantile(0.95)),
                    "rel_first_error_mean": float(rel_err.mean()),
                    "rel_first_error_p95": float(rel_err.quantile(0.95)),
                }
            )
    return spectral_rows, lag_rows


@torch.no_grad()
def analyze_sequence_prediction_control(model, clean_values, target_values, phase, device, batch_size=32):
    """Evaluate prediction MAE and spectral concentration on exact 50%-missing sequence masks."""
    n_win, length, n_ch = clean_values.shape
    masks = build_sequence_50pct_masks(n_win, length, n_ch, EVALUATION_SEED)
    rows = []
    for geom_name, mask_np in masks.items():
        mask_t = torch.as_tensor(mask_np, device=device)
        maes, mses, specs = [], [], []
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            for start in range(0, n_win, batch_size):
                sl = slice(start, start + batch_size)
                pred, _, diag = model(clean_values[sl], mask_t[sl], phase[sl], diagnostics=True)
                err = pred.float() - target_values[sl]
                maes.append(err.abs().mean(dim=(1, 2)))
                mses.append(err.square().mean(dim=(1, 2)))
                if diag is not None:
                    specs.append(diag)
        mae = float(torch.cat(maes).mean())
        mse = float(torch.cat(mses).mean())
        row = {"geometry": geom_name, "mae": mae, "mse": mse}
        if specs:
            d_all = torch.cat(specs, dim=0)
            row["spectral_ratio_p95"] = float(d_all[..., 0].quantile(0.95))
            row["whitened_error_p95"] = float(d_all[..., 1].quantile(0.95))
        rows.append(row)
    return rows


def run_r4a(args, device):
    out_dir = args.output / "r4a"
    out_dir.mkdir(parents=True, exist_ok=True)
    settings = Settings(10, 32, 32, 192, 384)
    series_cache = {}
    spectral_all, lag_all, seq_all = [], [], []

    for model_dir_str in args.model_dirs:
        model_dir = Path(model_dir_str)
        if not (model_dir / "model.pt").exists():
            print(f"Skipping {model_dir} (no model.pt)", flush=True)
            continue
        model, cfg = load_model_from_dir(model_dir, device)
        ds = cfg["dataset"]
        if ds not in series_cache:
            series = Series(args.data, ds, settings)
            ids = series.selected_ids(2)
            clean, target, phase = series.windows(ids)
            series_cache[ds] = (
                torch.as_tensor(clean, device=device),
                torch.as_tensor(target, device=device),
                torch.as_tensor(phase, device=device),
            )
        clean, target, phase = series_cache[ds]
        meta = {
            "dataset": ds,
            "seed": cfg["seed"],
            "variant": cfg["variant"],
            "key_init": cfg["key_init"],
            "method": cfg["method"],
            "gate_mode": cfg["gate_mode"],
            "stage": "trained",
        }
        spec_rows, lag_rows = analyze_patch_spectral_control(model, clean, device)
        for r in spec_rows:
            spectral_all.append({**meta, **r})
        for r in lag_rows:
            lag_all.append({**meta, **r})
        seq_rows = analyze_sequence_prediction_control(model, clean, target, phase, device)
        for r in seq_rows:
            seq_all.append({**meta, **r})

    # Also include untrained init baselines for key_init comparison at seed 17.
    for ds in ("ETTh1", "Weather"):
        if ds not in series_cache:
            series = Series(args.data, ds, settings)
            ids = series.selected_ids(2)
            clean, target, phase = series.windows(ids)
            series_cache[ds] = (
                torch.as_tensor(clean, device=device),
                torch.as_tensor(target, device=device),
                torch.as_tensor(phase, device=device),
            )
        clean, _, _ = series_cache[ds]
        for key_init in ("default", "zero_bias", "ortho_pos", "smooth_pos"):
            torch.manual_seed(17)
            init_model = build_recheck_model(key_init=key_init).to(device).eval()
            meta = {
                "dataset": ds,
                "seed": 17,
                "variant": f"init_{key_init}",
                "key_init": key_init,
                "method": "full",
                "gate_mode": "current",
                "stage": "init",
            }
            spec_rows, lag_rows = analyze_patch_spectral_control(init_model, clean, device)
            for r in spec_rows:
                spectral_all.append({**meta, **r})
            for r in lag_rows:
                lag_all.append({**meta, **r})

    pd.DataFrame(spectral_all).to_csv(out_dir / "patch_spectral_control.csv", index=False)
    pd.DataFrame(lag_all).to_csv(out_dir / "key_lag_similarity.csv", index=False)
    if seq_all:
        pd.DataFrame(seq_all).to_csv(out_dir / "sequence_prediction_control.csv", index=False)
    print(f"R4a complete -> {out_dir}", flush=True)


def try_compile_fused_scan():
    """Compile a single-launch CUDA DLL for _causal_scan via nvcc + ctypes (no ninja needed)."""
    import ctypes
    import shutil
    import subprocess

    nvcc = shutil.which("nvcc")
    if not nvcc:
        raise RuntimeError("nvcc not found on PATH")
    build_dir = Path("results/recheck-r4/cuda_build")
    build_dir.mkdir(parents=True, exist_ok=True)
    cu_path = build_dir / "rwttr_scan.cu"
    dll_path = build_dir / "rwttr_scan.dll"
    cu_src = r"""
    #include <cuda_runtime.h>
    #include <math.h>

    __global__ void causal_scan_kernel(
        const float* __restrict__ values,
        const unsigned char* __restrict__ observed,
        const float* __restrict__ slope,
        const float* __restrict__ spread,
        float threshold,
        float intercept,
        int B, int L, int C,
        float* __restrict__ carried,
        float* __restrict__ weights,
        float* __restrict__ innovations
    ) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= B * C) return;
        int b = idx / C;
        int c = idx % C;
        float carrier = 0.0f;
        float variance = 1.0f;
        int base = b * L * C + c;
        for (int t = 0; t < L; ++t) {
            int off = base + t * C;
            bool present = observed[off] != 0;
            float reading = present ? values[off] : carrier;
            float delta = reading - carrier;
            float scale = sqrtf(variance);
            float sp = spread[off];
            float innov = fabsf(delta) / (scale * sp + 1e-5f);
            float excess = fmaxf(innov - threshold, 0.0f);
            float logit = intercept - slope[off] * excess;
            float w = 1.0f / (1.0f + expf(-logit));
            float gain = present ? w : 0.0f;
            carrier = carrier + gain * delta;
            float res = fabsf(delta) / sp;
            float capped = fminf(res, 3.0f * scale);
            variance = fmaxf(variance + 0.05f * gain * (capped * capped - variance), 0.01f);
            carried[off] = carrier;
            weights[off] = w;
            innovations[off] = innov;
        }
    }

    extern "C" __declspec(dllexport) void launch_causal_scan(
        const float* values, const unsigned char* observed,
        const float* slope, const float* spread,
        float threshold, float intercept,
        int B, int L, int C,
        float* carried, float* weights, float* innovations,
        void* stream_ptr
    ) {
        int total = B * C;
        int threads = 128;
        int blocks = (total + threads - 1) / threads;
        cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
        causal_scan_kernel<<<blocks, threads, 0, stream>>>(
            values, observed, slope, spread, threshold, intercept, B, L, C,
            carried, weights, innovations
        );
    }
    """
    cu_path.write_text(cu_src, encoding="utf-8")
    subprocess.run(
        [nvcc, "-O3", "--shared", "-Xcompiler", "/MD", str(cu_path), "-o", str(dll_path)],
        check=True, capture_output=True, text=True,
    )
    lib = ctypes.CDLL(str(dll_path.resolve()))
    lib.launch_causal_scan.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.launch_causal_scan.restype = None

    def run_scan(values, observed, slope, spread, threshold, intercept):
        b, length, ch = values.shape
        carried = torch.empty_like(values)
        weights = torch.empty_like(values)
        innovations = torch.empty_like(values)
        obs_u8 = observed.to(torch.uint8).contiguous()
        stream = torch.cuda.current_stream().cuda_stream
        lib.launch_causal_scan(
            values.data_ptr(), obs_u8.data_ptr(), slope.data_ptr(), spread.data_ptr(),
            float(threshold), float(intercept), b, length, ch,
            carried.data_ptr(), weights.data_ptr(), innovations.data_ptr(), stream,
        )
        return carried, weights, innovations

    return run_scan


def benchmark_fn(fn, warmup=10, iters=50):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times)), float(np.percentile(times, 95)), float(np.mean(times))


def run_r4b(args, device):
    out_dir = args.output / "r4b"
    out_dir.mkdir(parents=True, exist_ok=True)
    settings = Settings(5, 32, 32, 192, 384)
    fused_ext = None
    fused_error = None
    try:
        fused_ext = try_compile_fused_scan()
    except Exception as exc:
        fused_error = repr(exc)

    rows = []
    for ds in ("ETTh1", "Weather"):
        series = Series(args.data, ds, settings)
        ids = series.selected_ids(2)[:32]
        clean, _, phase = series.windows(ids)
        x = torch.as_tensor(clean, device=device)
        ph = torch.as_tensor(phase, device=device)
        rng = np.random.default_rng(131)
        m = torch.as_tensor(rng.random(x.shape) > 0.5, device=device)

        torch.manual_seed(17)
        m_lin = ForecastModel("linear").to(device).eval()
        torch.manual_seed(17)
        m_van = ForecastModel("vanilla").to(device).eval()
        torch.manual_seed(17)
        m_base = ForecastModel("full").to(device).eval()
        torch.manual_seed(17)
        m_chol = build_recheck_model(method="full", gate_mode="current", use_anchor=True,
                                     fast_solve=True).to(device).eval()
        m_chol.load_state_dict(m_base.state_dict())

        enc_in = torch.zeros(x.shape[0] * x.shape[2], 6, 128, device=device, dtype=torch.float16)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            p_base, _, _ = m_base(x, m, ph)
            p_chol, _, _ = m_chol(x, m, ph)
            chol_diff = float((p_base - p_chol).abs().max())

            for label, fn in (
                ("linear", lambda: m_lin(x, m, ph)),
                ("vanilla", lambda: m_van(x, m, ph)),
                ("full_baseline", lambda: m_base(x, m, ph)),
                ("full_batched_chol", lambda: m_chol(x, m, ph)),
                ("gate_only_baseline", lambda: m_base.tokenizer.gate(x, m)),
                ("encoder_only", lambda: m_base.encoder(enc_in)),
            ):
                p50, p95, mean = benchmark_fn(fn)
                rows.append(
                    {"dataset": ds, "channels": x.shape[2], "impl": label,
                     "p50_ms": p50, "p95_ms": p95, "mean_ms": mean, "max_abs_diff": 0.0 if label != "full_batched_chol" else chol_diff}
                )

            # Pure-PyTorch CUDAGraph on _causal_scan only (zero cuSOLVER)
            try:
                from rwttr.operators import _causal_scan
                st_v = x.float().contiguous()
                st_o = m.contiguous()
                st_s = torch.ones_like(st_v) * 2.0
                st_p = torch.ones_like(st_v)
                thr = torch.tensor(2.5, device=device)
                itc = torch.tensor(3.0, device=device)
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    for _ in range(3):
                        _causal_scan(st_v, st_o, st_s, st_p, thr, itc)
                torch.cuda.current_stream().wait_stream(s)
                scan_graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(scan_graph):
                    _causal_scan(st_v, st_o, st_s, st_p, thr, itc)
                scan_graph.replay()
                p50, p95, mean = benchmark_fn(lambda: scan_graph.replay())
                rows.append(
                    {"dataset": ds, "channels": x.shape[2], "impl": "scan_only_cudagraph",
                     "p50_ms": p50, "p95_ms": p95, "mean_ms": mean, "max_abs_diff": 0.0}
                )
            except Exception as exc:
                rows.append(
                    {"dataset": ds, "channels": x.shape[2], "impl": "scan_only_cudagraph",
                     "p50_ms": None, "p95_ms": None, "mean_ms": None, "max_abs_diff": None, "error": repr(exc)}
                )

            # Single-call batched ridge solve when use_anchor=False (zero 6-patch loop)
            m_noanchor = build_recheck_model(method="full", gate_mode="current", use_anchor=False).to(device).eval()
            p50, p95, mean = benchmark_fn(lambda: m_noanchor(x, m, ph))
            rows.append(
                {"dataset": ds, "channels": x.shape[2], "impl": "full_noanchor_baseline_gate",
                 "p50_ms": p50, "p95_ms": p95, "mean_ms": mean, "max_abs_diff": None}
            )

            if fused_ext is not None:
                # Fused CUDA scan + batched Cholesky inference model, and fused CUDA scan + no-anchor
                m_fused = build_recheck_model(method="full", gate_mode="current", use_anchor=True,
                                              fast_solve=True).to(device).eval()
                m_fused.load_state_dict(m_base.state_dict())

                def make_fused_gate_forward(self_gate):
                    def fused_gate_forward(values, observed):
                        values_f = values.float().contiguous()
                        obs_b = observed.to(torch.bool).contiguous()
                        alpha1, alpha2, beta, decay, drift, threshold = torch.nn.functional.softplus(self_gate.raw.float()).unbind()
                        ticks = torch.arange(1, values_f.shape[1] + 1, device=values_f.device)[None, :, None]
                        last_seen = torch.where(obs_b, ticks, 0).cummax(dim=1).values
                        missing_age = ticks - last_seen
                        prev_missing = torch.nn.functional.pad(missing_age[:, :-1], (0, 0, 1, 0))
                        recovery = obs_b & (prev_missing > 0)
                        last_recovery = torch.where(recovery, ticks, 0).cummax(dim=1).values
                        boost = torch.where(last_recovery > 0, (-beta * (ticks - last_recovery)).exp(), 0)
                        slope = (alpha1 + alpha2 * boost).float().contiguous()
                        spread = (1 + drift * prev_missing).sqrt().float().contiguous()
                        carrier, observed_weight, innovation = fused_ext(
                            values_f, obs_b, slope, spread, threshold, self_gate.intercept
                        )
                        filled = torch.where(obs_b, values_f, carrier)
                        missing_weight = self_gate.missing_floor + (self_gate.eta0 - self_gate.missing_floor) * (
                            -decay * missing_age
                        ).exp()
                        weights = torch.where(obs_b, observed_weight, missing_weight)
                        return filled, weights, carrier, innovation
                    return fused_gate_forward

                m_fused.tokenizer.gate.forward = make_fused_gate_forward(m_fused.tokenizer.gate)
                p_fused, _, _ = m_fused(x, m, ph)
                fused_diff = float((p_base - p_fused).abs().max())
                p50, p95, mean = benchmark_fn(lambda: m_fused(x, m, ph))
                rows.append(
                    {"dataset": ds, "channels": x.shape[2], "impl": "full_fused_cuda_scan_chol",
                     "p50_ms": p50, "p95_ms": p95, "mean_ms": mean, "max_abs_diff": fused_diff}
                )
                p50_g, p95_g, mean_g = benchmark_fn(lambda: m_fused.tokenizer.gate(x, m))
                rows.append(
                    {"dataset": ds, "channels": x.shape[2], "impl": "gate_only_fused_cuda",
                     "p50_ms": p50_g, "p95_ms": p95_g, "mean_ms": mean_g, "max_abs_diff": fused_diff}
                )
                m_noanchor_fused = build_recheck_model(method="full", gate_mode="current", use_anchor=False).to(device).eval()
                m_noanchor_fused.tokenizer.gate.forward = make_fused_gate_forward(m_noanchor_fused.tokenizer.gate)
                p50, p95, mean = benchmark_fn(lambda: m_noanchor_fused(x, m, ph))
                rows.append(
                    {"dataset": ds, "channels": x.shape[2], "impl": "full_noanchor_fused_cuda_scan",
                     "p50_ms": p50, "p95_ms": p95, "mean_ms": mean, "max_abs_diff": None}
                )

                # Fused CUDA scan + batched solve(A, I) avoiding 6 separate cuSOLVER loop calls
                def run_ainv_full():
                    tok = m_fused.tokenizer
                    filled, weights, _, _ = tok.gate(x, m)
                    b_sz, _, ch = x.shape
                    patches = filled.transpose(1, 2).reshape(b_sz, ch, -1, tok.patch)
                    w_p = weights.transpose(1, 2).reshape_as(patches).float()
                    k_all = torch.nn.functional.normalize(tok.keys(patches[..., None]).float() + tok.key_position.float(), dim=-1)
                    v_all = (tok.targets(patches[..., None]) + tok.target_position).float()
                    diag = torch.nn.functional.softplus(tok.raw_diagonal.float()) + 1e-3
                    inv_root = diag.rsqrt()[:, None]
                    pos = w_p > 0
                    root = torch.where(pos, torch.where(pos, w_p, 1).sqrt(), 0)[..., None]
                    design = root * k_all * inv_root.transpose(-1, -2)
                    gram = design @ design.transpose(-1, -2)
                    eye = torch.eye(tok.patch, device=device).expand_as(gram)
                    a_inv = torch.linalg.solve(gram + RIDGE_SCALE * eye, eye)
                    anchor = tok.initial(ph).reshape(b_sz, 1, tok.width, tok.heads).float()
                    valid = m.transpose(1, 2).reshape_as(patches).any(-1)
                    coeffs = []
                    for idx in range(patches.shape[2]):
                        res = v_all[:, :, idx] - k_all[:, :, idx] @ anchor
                        sol = a_inv[:, :, idx] @ (root[:, :, idx] * res)
                        coef = anchor + inv_root * (design[:, :, idx].transpose(-1, -2) @ sol)
                        coeffs.append(coef)
                        anchor = torch.where(valid[:, :, idx, None, None], anchor + tok.ema * (coef - anchor), anchor)
                    tokens = tok.output(torch.stack(coeffs, dim=2).flatten(-2).to(v_all.dtype))
                    encoded = m_fused.encoder((tokens + m_fused.position).reshape(b_sz * ch, patches.shape[2], tok.width))
                    return m_fused.forecast(encoded.flatten(1)).reshape(b_sz, ch, -1).transpose(1, 2)

                p_ainv = run_ainv_full()
                ainv_diff = float((p_base - p_ainv).abs().max())
                p50, p95, mean = benchmark_fn(run_ainv_full)
                rows.append(
                    {"dataset": ds, "channels": x.shape[2], "impl": "full_fused_cuda_scan_ainv",
                     "p50_ms": p50, "p95_ms": p95, "mean_ms": mean, "max_abs_diff": ainv_diff}
                )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "latency_benchmark.csv", index=False)
    meta = {"fused_cuda_compiled": fused_ext is not None, "fused_error": fused_error, "rows": rows}
    (out_dir / "latency_benchmark.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"R4b complete -> {out_dir}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results/recheck-r4"))
    parser.add_argument("--part", choices=("a", "b", "all"), default="all")
    parser.add_argument("--model-dirs", nargs="*", default=[])
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.set_num_threads(2)
    if args.part in ("a", "all"):
        run_r4a(args, device)
    if args.part in ("b", "all"):
        run_r4b(args, device)


if __name__ == "__main__":
    main()
