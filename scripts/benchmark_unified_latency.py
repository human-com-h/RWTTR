"""Round 4 local zero-training audit for Neural Networks submission.

Strictly no model training, no edits to locked historical directories, and all outputs
written exclusively to results/stage5-nn-round4-audit/.

Diagnostics:
  A. Unified RTX 4060 GPU inference latency benchmark in one single CUDA session
     (warmup >= 100 iters, timed >= 250 synced iters, unified Layer-1 CUDA Graph
     across all RW-TTR variants), covering:
       - 5 datasets main models & baselines at B=32/16 and B=1 (L=96, H=96)
       - ETTh1 & Weather 5-way prior variants + First-Valid + MeaTS at B=32 and B=1
       - ETTh1 & Weather lookback scaling L in {96, 192, 336} at B=32 and B=1
  B. Proximal representation-level Spearman & partial Spearman correlations on all
     30 converged H=96 Full checkpoints:
       - Spearman(lam_max(G), ||u_1 - u*||_F / ||u*||_F)
       - Spearman(lam_max(G)/tr(G), ||u_1 - u*||_F / ||u*||_F)
"""

import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = str(_Path(__file__).resolve().parents[1])
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)

import argparse
from dataclasses import replace
import gc
import time
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr, t as student_t
import torch

from rwttr.datasets import Stage4Series, make_evaluation_stage4
from rwttr.engine import EVALUATION_SEED, Settings, synchronize
from rwttr.runner import build_stage4_model
from scripts.run_diagnostics import (
    BACKBONES,
    BURST,
    DATASETS_H96,
    SEEDS_3,
    index_formal_checkpoints,
    load_formal_model,
    write_csv,
)
from scripts.run_nn_phase1_diagnostics import _extract_fp32_inputs, _safe_eigvalsh
from rwttr.operators import RIDGE_SCALE


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DEFAULT_OUT = ROOT / "results" / "stage5-nn-round4-audit"


def _clear_cuda(models=()):
    for mdl in models:
        tok = getattr(mdl, "tokenizer", None)
        if tok is not None and getattr(tok, "gate", None) is not None:
            tok.gate._scan_graphs.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _stabilize_gpu_clock(device: torch.device, seconds: float = 2.5):
    """Warm up GPU boost clocks prior to latency timing to avoid cold-start skew."""
    if device.type != "cuda":
        return
    a = torch.randn((1024, 1024), device=device, dtype=torch.float16)
    b = torch.randn((1024, 1024), device=device, dtype=torch.float16)
    t_end = time.perf_counter() + seconds
    while time.perf_counter() < t_end:
        _ = a @ b
    synchronize(device)
    del a, b
    torch.cuda.empty_cache()


@torch.no_grad()
def _measure_single_config(
    dataset: str,
    channels: int,
    lookback: int,
    batch: int,
    impl: str,
    model_name: str,
    fast_solve: bool,
    cudagraph_scan: bool,
    vals: torch.Tensor,
    mask: torch.Tensor,
    phase: torch.Tensor,
    settings: Settings,
    device: torch.device,
    warmup: int,
    iters: int,
):
    torch.manual_seed(17)
    model = build_stage4_model(
        model_name,
        channels,
        settings,
        fast_solve=fast_solve,
        cudagraph_scan=cudagraph_scan,
        eta0=0.5,
    ).to(device).eval()
    params = sum(p.numel() for p in model.parameters())

    with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        for _ in range(warmup):
            model(vals, mask, phase)
        synchronize(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        times = []
        gc_was_enabled = gc.isenabled()
        gc.collect()
        gc.disable()
        try:
            for _ in range(iters):
                synchronize(device)
                t0 = time.perf_counter()
                model(vals, mask, phase)
                synchronize(device)
                times.append((time.perf_counter() - t0) * 1000.0)
        finally:
            if gc_was_enabled:
                gc.enable()

    peak_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))
        if device.type == "cuda"
        else 0.0
    )
    _clear_cuda((model,))
    del model

    return {
        "dataset": dataset,
        "channels": channels,
        "lookback": lookback,
        "n_patches": lookback // settings.patch,
        "batch": batch,
        "impl": impl,
        "model": model_name,
        "fast_solve": int(bool(fast_solve)),
        "cudagraph_scan": int(bool(cudagraph_scan)),
        "parameters": params,
        "peak_alloc_mb": peak_mb,
        "p50_ms": float(np.median(times)),
        "p95_ms": float(np.percentile(times, 95)),
        "mean_ms": float(np.mean(times)),
        "warmup_iters": warmup,
        "timed_iters": iters,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
    }


@torch.no_grad()
def run_diagnosis_a(out_dir: Path, device: torch.device, warmup: int = 100, iters: int = 250):
    """Single-session unified RTX 4060 GPU latency benchmark across all paper scenarios."""
    if device.type != "cuda":
        raise RuntimeError("Diagnosis A requires CUDA GPU.")
    try:
        import ctypes
        kernel32 = ctypes.windll.kernel32
        kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), 0x00000080)  # HIGH_PRIORITY_CLASS
    except Exception:
        pass
    t_start = time.perf_counter()
    print(
        f"[Diag A] Starting unified RTX 4060 latency benchmark "
        f"(warmup={warmup}, iters={iters}, device={torch.cuda.get_device_name(device)})",
        flush=True,
    )
    _stabilize_gpu_clock(device, seconds=2.5)

    # Canonical L=96 H=96 specifications (unified Layer-1 CUDA Graph across all RW-TTR variants)
    main_specs = [
        ("patch_linear", "patch_linear", True, True),
        ("patch_vanilla", "patch_vanilla", True, True),
        ("patch_hard", "patch_hard", True, True),
        ("patch_first_fast_cg", "patch_first", True, True),
        ("patch_full_eager", "patch_full", False, False),
        ("patch_full_fast", "patch_full", True, False),
        ("patch_full_fast_cg", "patch_full", True, True),
        ("itrans_linear", "itrans_linear", True, True),
        ("itrans_first_fast_cg", "itrans_first", True, True),
        ("itrans_full_eager", "itrans_full", False, False),
        ("itrans_full_fast_cg", "itrans_full", True, True),
        ("dlinear", "dlinear", True, True),
        ("crest", "crest_ralw", True, True),
        ("crib", "crib", True, True),
        ("timeflies", "timeflies", True, True),
    ]
    prior_meats_specs = [
        ("patch_learnable_beta", "patch_learnable_beta", True, True),
        ("patch_kalman_static", "patch_kalman_static", True, True),
        ("patch_kalman_dyn", "patch_kalman_dyn", True, True),
        ("patch_full_first_valid", "patch_full_first_valid", True, True),
        ("itrans_learnable_beta", "itrans_learnable_beta", True, True),
        ("itrans_kalman_static", "itrans_kalman_static", True, True),
        ("itrans_kalman_dyn", "itrans_kalman_dyn", True, True),
        ("itrans_full_first_valid", "itrans_full_first_valid", True, True),
        ("meats", "meats", True, False),
    ]
    scale_specs = [
        ("patch_linear", "patch_linear", True, True),
        ("patch_full_fast_cg", "patch_full", True, True),
        ("itrans_linear", "itrans_linear", True, True),
        ("itrans_full_fast_cg", "itrans_full", True, True),
    ]

    rows = []
    for ds in DATASETS_H96:
        max_bs = 16 if ds == "Electricity" else 32
        base_set = Settings(60, 96, max_bs, 192, 0, lookback=96, horizon=96)
        series = Stage4Series(DATA_DIR, ds, base_set)
        channels = series.values.shape[1]
        ids_32 = series.ids[2][:max_bs]
        clean_all, obs_all, _, _, phase_all = series.windows(ids_32)
        rng = np.random.default_rng(EVALUATION_SEED)
        synth_all = rng.random(clean_all.shape) > 0.5

        specs_l96 = list(main_specs)
        if ds in ("ETTh1", "Weather"):
            specs_l96.extend(prior_meats_specs)

        for bs in (max_bs, 1):
            mask_np = obs_all[:bs] & synth_all[:bs]
            vals_np = np.where(mask_np, clean_all[:bs], 0.0).astype(np.float32)
            v_g = torch.as_tensor(vals_np, device=device)
            m_g = torch.as_tensor(mask_np, device=device)
            p_g = torch.as_tensor(phase_all[:bs], device=device)

            for impl, mname, fs, cg in specs_l96:
                row = _measure_single_config(
                    ds, channels, 96, bs, impl, mname, fs, cg,
                    v_g, m_g, p_g, base_set, device, warmup, iters,
                )
                rows.append(row)
                print(
                    f"  [L=96] {ds:11s} B={bs:2d} {impl:24s} "
                    f"P50={row['p50_ms']:6.2f} P95={row['p95_ms']:6.2f} ms Mem={row['peak_alloc_mb']:5.1f} MB",
                    flush=True,
                )
            del v_g, m_g, p_g

        # Lookback scaling L in {192, 336} for ETTh1 & Weather (L=96 already measured above)
        if ds in ("ETTh1", "Weather"):
            val_end = series.meta["target_split_end_exclusive"][1]
            for lookback in (192, 336):
                set_l = replace(base_set, lookback=lookback)
                starts = val_end + np.arange(32) * 16
                past = starts[:, None] + np.arange(lookback)
                clean_32 = series.values[past]
                rng_l = np.random.default_rng(EVALUATION_SEED + lookback)
                obs_32 = series.observed[past] & (rng_l.random(clean_32.shape) > 0.5)
                vals_32 = np.where(obs_32, clean_32, 0.0).astype(np.float32)
                phase_32 = series.phase[starts]

                for bs in (32, 1):
                    v_g = torch.as_tensor(vals_32[:bs], device=device)
                    m_g = torch.as_tensor(obs_32[:bs], device=device)
                    p_g = torch.as_tensor(phase_32[:bs], device=device)
                    for impl, mname, fs, cg in scale_specs:
                        row = _measure_single_config(
                            ds, channels, lookback, bs, impl, mname, fs, cg,
                            v_g, m_g, p_g, set_l, device, warmup, iters,
                        )
                        rows.append(row)
                        print(
                            f"  [L={lookback}] {ds:11s} B={bs:2d} {impl:24s} "
                            f"P50={row['p50_ms']:6.2f} P95={row['p95_ms']:6.2f} ms",
                            flush=True,
                        )
                    del v_g, m_g, p_g

    out_path = out_dir / "unified_rtx4060_latency.csv"
    write_csv(out_path, rows)
    print(f"[Diag A] Wrote {len(rows)} rows -> {out_path} in {time.perf_counter() - t_start:.1f}s", flush=True)
    return rows


def _partial_spearman(x, y, z):
    """Exact rank-based partial Spearman correlation r_{xy.z} and two-sided p-value."""
    rx = rankdata(x)
    ry = rankdata(y)
    rz = rankdata(z)
    r_xy = float(np.corrcoef(rx, ry)[0, 1])
    r_xz = float(np.corrcoef(rx, rz)[0, 1])
    r_yz = float(np.corrcoef(ry, rz)[0, 1])
    denom = np.sqrt(max(1e-16, (1.0 - r_xz ** 2) * (1.0 - r_yz ** 2)))
    r_part = float(np.clip((r_xy - r_xz * r_yz) / denom, -0.999999999, 0.999999999))
    df = len(x) - 3
    if df <= 0:
        return r_part, 1.0
    t_stat = r_part * np.sqrt(df / max(1e-16, 1.0 - r_part ** 2))
    p_val = float(2.0 * student_t.sf(abs(t_stat), df=df))
    return r_part, p_val


@torch.no_grad()
def _compute_proximal_window_metrics(model, pb_vals, mask_bool, phase, device):
    """Compute per-window lam_max(G), lam_max(G)/tr(G), and relative ||u1 - u*||_F / ||u*||_F."""
    tok = model.tokenizer
    keys, targets, weights, diagonal, valid, anchor0, _ = _extract_fp32_inputs(model, pb_vals, mask_bool, phase)
    with torch.autocast(device.type, enabled=False):
        inv_root = diagonal.rsqrt()
        pos = weights > 0
        root = torch.where(pos, torch.where(pos, weights, 1.0).sqrt(), 0.0)[..., None]
        design = root * keys * inv_root
        gram_dual = design @ design.transpose(-1, -2)
        eigs = _safe_eigvalsh(gram_dual, chunk_size=8192).clamp_min(0.0)
        lam_max = eigs[..., -1]
        tr_g = eigs.sum(dim=-1)
        active = tr_g > 1e-8
        conc = torch.where(active, lam_max / tr_g.clamp_min(1e-12), torch.zeros_like(tr_g))

        eye_p = torch.eye(tok.patch, device=device, dtype=torch.float32)
        a_inv = torch.linalg.solve(gram_dual + RIDGE_SCALE * eye_p, eye_p.expand_as(gram_dual))
        anchor = anchor0
        rel_err_list = []
        abs_err_list = []
        ustar_norm_list = []
        for p_idx in range(keys.shape[2]):
            r_tilde = root[:, :, p_idx] * (targets[:, :, p_idx] - keys[:, :, p_idx] @ anchor)
            sol = a_inv[:, :, p_idx] @ r_tilde
            d_p = design[:, :, p_idx]
            u_star = d_p.transpose(-1, -2) @ sol
            u_1 = (d_p.transpose(-1, -2) @ r_tilde) / RIDGE_SCALE
            diff_norm = (u_1 - u_star).square().sum(dim=(-1, -2)).sqrt()
            ustar_norm = u_star.square().sum(dim=(-1, -2)).sqrt()
            rel_err = torch.where(
                ustar_norm > 1e-10,
                diff_norm / ustar_norm.clamp_min(1e-12),
                torch.zeros_like(diff_norm),
            )
            abs_err_list.append(diff_norm)
            rel_err_list.append(rel_err)
            ustar_norm_list.append(ustar_norm)

            coeff = anchor + inv_root[:, None] * u_star
            anchor = torch.where(
                valid[:, :, p_idx, None, None],
                anchor + tok.ema * (coeff - anchor),
                anchor,
            )

        abs_err_all = torch.stack(abs_err_list, dim=2)
        rel_err_all = torch.stack(rel_err_list, dim=2)
        ustar_norm_all = torch.stack(ustar_norm_list, dim=2)

        active_u = active & (ustar_norm_all > 1e-10)
        act_cnt = active.sum(dim=(1, 2)).clamp_min(1).float()
        act_u_cnt = active_u.sum(dim=(1, 2)).clamp_min(1).float()

        win_lam = (torch.where(active, lam_max, 0.0).sum(dim=(1, 2)) / act_cnt).cpu().numpy()
        win_conc = (conc.sum(dim=(1, 2)) / act_cnt).cpu().numpy()
        win_rel_u = (torch.where(active_u, rel_err_all, 0.0).sum(dim=(1, 2)) / act_u_cnt).cpu().numpy()
        win_abs_u = (torch.where(active, abs_err_all, 0.0).sum(dim=(1, 2)) / act_cnt).cpu().numpy()
        win_miss = (1.0 - mask_bool.float().mean(dim=(1, 2))).cpu().numpy()
    return win_lam, win_conc, win_rel_u, win_abs_u, win_miss


@torch.no_grad()
def run_diagnosis_b(out_dir: Path, device: torch.device):
    """Compute per-window proximal representation Spearman correlations on 30 H=96 Full checkpoints."""
    t_start = time.perf_counter()
    print("[Diag B] Starting Proposition 1 proximal representation Spearman audit (30 H=96 Full ckpts)...", flush=True)
    ckpts = index_formal_checkpoints()

    per_seed_rows = []
    summary_rows = []

    for dataset in DATASETS_H96:
        t_ds = time.perf_counter()
        bs = 16 if dataset == "Electricity" else 32
        settings = Settings(80 if dataset == "Electricity" else 60, 96, bs, 192, 0, lookback=96, horizon=96)
        series = Stage4Series(DATA_DIR, dataset, settings)
        all_ids = series.ids[2]
        n_win = len(all_ids)
        channels = series.values.shape[1]
        eval_batch = 16 if dataset == "Electricity" else (32 if dataset == "Air-Quality" else 128)
        chunk_size = 256

        chunks = []
        for start in range(0, n_win, chunk_size):
            c_ids = all_ids[start : start + chunk_size]
            pb_data = make_evaluation_stage4(series, BURST, 2, torch.device("cpu"), ids=c_ids, protocols=())
            chunks.append(
                {
                    "values": pb_data["values"],
                    "mask": pb_data["mask"],
                    "phase": pb_data["phase"],
                }
            )

        for backbone in BACKBONES:
            pair_metrics = {
                "lam_max_vs_rel_u": [],
                "spec_conc_vs_rel_u": [],
                "lam_max_vs_abs_u": [],
                "spec_conc_vs_abs_u": [],
            }
            for seed in SEEDS_3:
                ckpt_dir = ckpts[(dataset, 96, f"{backbone}_full", seed)]
                mdl, _, _ = load_formal_model(ckpt_dir, channels, device)

                lams, concs, rel_us, abs_us, misses = [], [], [], [], []
                for ch_d in chunks:
                    n_c = ch_d["values"].shape[0]
                    for b0 in range(0, n_c, eval_batch):
                        sl = slice(b0, b0 + eval_batch)
                        wl, wc, wru, wau, wm = _compute_proximal_window_metrics(
                            mdl,
                            ch_d["values"][sl].to(device),
                            ch_d["mask"][sl].to(device),
                            ch_d["phase"][sl].to(device),
                            device,
                        )
                        lams.append(wl)
                        concs.append(wc)
                        rel_us.append(wru)
                        abs_us.append(wau)
                        misses.append(wm)

                v_lam = np.concatenate(lams)
                v_conc = np.concatenate(concs)
                v_relu = np.concatenate(rel_us)
                v_absu = np.concatenate(abs_us)
                v_miss = np.concatenate(misses)

                for pkey, x_arr, y_arr in (
                    ("lam_max_vs_rel_u", v_lam, v_relu),
                    ("spec_conc_vs_rel_u", v_conc, v_relu),
                    ("lam_max_vs_abs_u", v_lam, v_absu),
                    ("spec_conc_vs_abs_u", v_conc, v_absu),
                ):
                    r_raw, p_raw = spearmanr(x_arr, y_arr)
                    r_part, p_part = _partial_spearman(x_arr, y_arr, v_miss)
                    pair_metrics[pkey].append((float(r_raw), float(p_raw), float(r_part), float(p_part)))
                    per_seed_rows.append(
                        {
                            "dataset": dataset,
                            "backbone": backbone,
                            "seed": seed,
                            "pair": pkey,
                            "n_windows": n_win,
                            "spearman_rho": float(r_raw),
                            "spearman_p": float(p_raw),
                            "partial_spearman_rho": float(r_part),
                            "partial_spearman_p": float(p_part),
                        }
                    )

                _clear_cuda((mdl,))
                del mdl

            for pkey, vals in pair_metrics.items():
                raw_r = [v[0] for v in vals]
                raw_p = [v[1] for v in vals]
                part_r = [v[2] for v in vals]
                part_p = [v[3] for v in vals]
                summary_rows.append(
                    {
                        "dataset": dataset,
                        "backbone": backbone,
                        "pair": pkey,
                        "n_windows": n_win,
                        "n_seeds": len(SEEDS_3),
                        "spearman_rho_mean": float(np.mean(raw_r)),
                        "spearman_rho_std": float(np.std(raw_r, ddof=1)),
                        "spearman_p_max": float(np.max(raw_p)),
                        "partial_spearman_rho_mean": float(np.mean(part_r)),
                        "partial_spearman_rho_std": float(np.std(part_r, ddof=1)),
                        "partial_spearman_p_max": float(np.max(part_p)),
                        "n_pos_raw_seeds": int(sum(r > 0 for r in raw_r)),
                        "n_sig_raw_p005": int(sum(p < 0.05 for p in raw_p)),
                        "n_pos_partial_seeds": int(sum(r > 0 for r in part_r)),
                        "n_sig_partial_p005": int(sum(p < 0.05 for p in part_p)),
                    }
                )
        print(f"[Diag B] {dataset} complete in {time.perf_counter() - t_ds:.1f}s", flush=True)

    # Overall aggregations with exact seed denominators (15 / 15 / 30)
    group_rows = list(summary_rows)
    for scope, bb_filt in (("OVERALL_PATCH", "patch"), ("OVERALL_ITRANS", "itrans"), ("OVERALL_10GROUPS", None)):
        for pkey in ("lam_max_vs_rel_u", "spec_conc_vs_rel_u", "lam_max_vs_abs_u", "spec_conc_vs_abs_u"):
            sub = [r for r in group_rows if r["pair"] == pkey and (bb_filt is None or r["backbone"] == bb_filt)]
            summary_rows.append(
                {
                    "dataset": scope,
                    "backbone": bb_filt if bb_filt else "all",
                    "pair": pkey,
                    "n_windows": int(sum(r["n_windows"] for r in sub)),
                    "n_seeds": int(sum(r["n_seeds"] for r in sub)),
                    "spearman_rho_mean": float(np.mean([r["spearman_rho_mean"] for r in sub])),
                    "spearman_rho_std": float(np.std([r["spearman_rho_mean"] for r in sub], ddof=1)),
                    "spearman_p_max": float(np.max([r["spearman_p_max"] for r in sub])),
                    "partial_spearman_rho_mean": float(np.mean([r["partial_spearman_rho_mean"] for r in sub])),
                    "partial_spearman_rho_std": float(np.std([r["partial_spearman_rho_mean"] for r in sub], ddof=1)),
                    "partial_spearman_p_max": float(np.max([r["partial_spearman_p_max"] for r in sub])),
                    "n_pos_raw_seeds": int(sum(r["n_pos_raw_seeds"] for r in sub)),
                    "n_sig_raw_p005": int(sum(r["n_sig_raw_p005"] for r in sub)),
                    "n_pos_partial_seeds": int(sum(r["n_pos_partial_seeds"] for r in sub)),
                    "n_sig_partial_p005": int(sum(r["n_sig_partial_p005"] for r in sub)),
                }
            )

    write_csv(out_dir / "prop1_proximal_corr_per_seed.csv", per_seed_rows)
    write_csv(out_dir / "prop1_proximal_corr.csv", summary_rows)
    print(f"[Diag B] Wrote {len(summary_rows)} summary rows -> {out_dir / 'prop1_proximal_corr.csv'} in {time.perf_counter() - t_start:.1f}s", flush=True)
    return summary_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", choices=("A", "B"), default=("A", "B"))
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--iters", type=int, default=250)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    torch.set_num_threads(4)

    if "A" in args.tasks:
        run_diagnosis_a(args.out, device, warmup=args.warmup, iters=args.iters)
    if "B" in args.tasks:
        run_diagnosis_b(args.out, device)


if __name__ == "__main__":
    main()
