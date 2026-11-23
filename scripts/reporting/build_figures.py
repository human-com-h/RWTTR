"""Generate the manuscript's publication-grade vector figures from checked CSV tables."""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = str(_Path(__file__).resolve().parents[2])
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)

import argparse
import csv
from pathlib import Path
import textwrap

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DATASETS = ('ETTh1', 'ETTm1', 'Weather', 'Air-Quality', 'Electricity')
VIEWS = ('Pure-Blackout', 'Random-Spike', 'Recovery-Spike')
MODELS = {
    'patch_linear': 'Patch Linear',
    'patch_first': 'Patch First',
    'patch_hard': 'Patch Hard',
    'patch_full': 'Patch Full',
    'itrans_hard': 'iTransformer Hard',
    'itrans_full': 'iTransformer Full',
    'crib': 'CRIB',
    'timeflies': 'Timeflies',
}
BACKBONE_PRETTY = {'patch': 'PatchTST', 'itrans': 'iTransformer'}
# Unified Okabe-Ito inspired publication palette
PALETTE = {
    'patch_full': '#c0392b',    # crimson (RW-TTR Patch Full)
    'itrans_full': '#1f4e79',   # deep navy (RW-TTR iTrans Full)
    'patch_first': '#d97706',   # amber (Matched First-order)
    'patch_hard': '#2a9d8f',    # teal (Hard-Mask)
    'itrans_hard': '#5fa8d3',   # sky blue
    'patch_linear': '#64748b',  # slate gray
    'crib': '#7c3aed',          # muted violet
    'timeflies': '#1e293b',     # charcoal
}


def read(path):
    with path.open(encoding='utf-8', newline='') as source:
        return list(csv.DictReader(source))


def save(fig, path):
    fig.savefig(path, bbox_inches='tight', pad_inches=.08)
    plt.close(fig)


def architecture(out):
    """Draw clean two-layer RW-TTR architecture diagram without overlapping arrows."""
    fig, ax = plt.subplots(figsize=(11.2, 4.35))
    ax.set(xlim=(0, 1), ylim=(0, 1), xticks=[], yticks=[])
    ax.axis('off')

    # Layer 1 & Layer 2 subtle grouping backgrounds
    ax.add_patch(FancyBboxPatch(
        (0.015, 0.56), 0.445, 0.39, boxstyle='round,pad=0.012',
        facecolor='#f8fafc', edgecolor='#94a3b8', linewidth=1.0, linestyle='--'
    ))
    ax.text(0.03, 0.925, 'Layer 1: Causal Reliability & Damped Carrier',
            ha='left', va='top', fontsize=8.8, weight='bold', color='#475569')

    ax.add_patch(FancyBboxPatch(
        (0.495, 0.045), 0.49, 0.905, boxstyle='round,pad=0.012',
        facecolor='#fdf8f3', edgecolor='#c2855a', linewidth=1.0, linestyle='--'
    ))
    ax.text(0.51, 0.925, 'Layer 2: Prior-Anchored Inverse Subspace Solve',
            ha='left', va='top', fontsize=8.8, weight='bold', color='#9a5226')

    nodes = [
        # (x, y, w, h, title, detail, fill, edge)
        (0.115, 0.72, 0.175, 0.22, 'Observed History',
         'Readings $x_t$ and\nobservation mask $m_t$', '#eaf2f8', '#335c81'),
        (0.345, 0.72, 0.205, 0.22, 'Causal Reliability Gate',
         'Dual-ref innovation $z_t$;\nupdate $w_t$ and carrier $b_t$', '#fdebd0', '#b45309'),
        (0.615, 0.72, 0.205, 0.22, 'Patch Feature Map',
         'Build keys $K$, targets $V$,\nand precision $W=\\mathrm{diag}(w)$', '#eaf2f8', '#335c81'),
        (0.615, 0.24, 0.205, 0.22, 'Historical Prior Anchor',
         'Causal EMA anchor $h_0$\nfrom prior valid patches', '#e8f5e9', '#1b7a5e'),
        (0.870, 0.54, 0.205, 0.26, 'Dual Ridge Solve',
         '$(\\tilde{K}\\tilde{K}^\\top\\!+\\!cI_P)S=\\tilde{R}$\n$h^*\\!=\\!h_0\\!+\\!D^{-1/2}\\tilde{K}^\\top S$', '#fce8e6', '#a93226'),
        (0.870, 0.17, 0.205, 0.20, 'Backbone Forecast',
         'Project $h^*$ to token;\nPatchTST / iTransformer', '#eef2ff', '#3730a3'),
    ]

    for x, y, w, h, title, detail, fill, edge in nodes:
        ax.add_patch(FancyBboxPatch(
            (x - w / 2, y - h / 2), w, h, boxstyle='round,pad=0.008',
            facecolor=fill, edgecolor=edge, linewidth=1.25
        ))
        ax.text(x, y + h * 0.24, title, ha='center', va='center',
                weight='bold', fontsize=9.2, color='#1e293b')
        ax.text(x, y - h * 0.16, detail, ha='center', va='center',
                fontsize=8.1, color='#334155', linespacing=1.25)

    arrow_kw = {'arrowstyle': '-|>', 'color': '#334155', 'lw': 1.35, 'mutation_scale': 12}
    # Observed -> Gate
    ax.annotate('', xy=(0.236, 0.72), xytext=(0.209, 0.72), arrowprops=arrow_kw)
    # Gate -> Patch features
    ax.annotate('', xy=(0.506, 0.72), xytext=(0.454, 0.72), arrowprops=arrow_kw)
    ax.text(0.478, 0.748, r'$(\tilde{x}_t, w_t)$', ha='center', va='bottom',
            fontsize=7.8, color='#334155',
            bbox={'boxstyle': 'round,pad=0.10', 'facecolor': 'white', 'edgecolor': 'none', 'alpha': 0.9})
    # Patch features -> Dual ridge solve (clean diagonal into left edge)
    ax.annotate('', xy=(0.761, 0.60), xytext=(0.724, 0.67), arrowprops=arrow_kw)
    # Historical prior -> Dual ridge solve (clean diagonal into lower-left edge)
    ax.annotate('', xy=(0.761, 0.48), xytext=(0.724, 0.29), arrowprops=arrow_kw)
    ax.text(0.748, 0.355, '$h_0$', ha='left', va='center', fontsize=8.8, weight='bold', color='#1b7a5e')
    # Dual ridge solve -> Forecast
    ax.annotate('', xy=(0.870, 0.278), xytext=(0.870, 0.402), arrowprops=arrow_kw)

    # Clean non-overlapping dashed feedback arrow from left-middle of Dual Ridge Solve to top of Historical Prior
    ax.annotate(
        '', xy=(0.615, 0.362), xytext=(0.761, 0.525),
        arrowprops={
            'arrowstyle': '-|>', 'color': '#1b7a5e', 'lw': 1.3, 'linestyle': '--',
            'mutation_scale': 12, 'connectionstyle': 'angle,angleA=180,angleB=90,rad=10'
        }
    )
    ax.text(0.686, 0.498, 'EMA update\n(valid patch, $\\beta\\!=\\!0.25$)',
            ha='center', va='top', color='#1b7a5e', fontsize=7.2, style='italic')

    # Bottom-left concise legend note for dual-layer math
    ax.text(0.025, 0.34,
            'Key Properties:\n'
            '• Dual-ref innovation resolves spike vs. level shift at $t\\!+\\!1$\n'
            '• Damped carrier blocks spike propagation into gaps\n'
            '• Dual solve costs $O(P^3 + P^2 d)$ with $P=16$\n'
            '• Contracts smoothly to $h_0$ under prolonged blackouts',
            ha='left', va='center', fontsize=8.1, color='#334155', linespacing=1.45,
            bbox={'boxstyle': 'round,pad=0.45', 'facecolor': '#ffffff', 'edgecolor': '#cbd5e1', 'lw': 0.9})

    save(fig, out / 'rw_ttr_architecture.pdf')


def equal_mass(out):
    """Equal-budget contiguous (Block-16) vs dispersed missingness contrast."""
    data = read(ROOT / 'results' / 'stage45-analysis' / 'equal_mass_first_full.csv')
    names = [f"{r['dataset']} ({'iTrans' if r['backbone']=='itrans' else 'Patch'})" for r in data]
    metrics = [
        ('spectral_ratio_p95', '(a) Spectral conc., P95'),
        ('whitened_error_p95', '(b) Whitened error, P95'),
        ('mae', '(c) Forecast MAE'),
        ('mse', '(d) Forecast MSE'),
    ]
    fig, axs = plt.subplots(1, 4, figsize=(12.2, 4.7), sharey=True, layout='constrained')
    ypos = np.arange(len(data))
    for ax, (key, label) in zip(axs, metrics):
        for offset, model, color, mlabel in [
            (-.18, 'first', PALETTE['patch_first'], 'Matched First-Order'),
            (.18, 'full', PALETTE['itrans_full'], 'RW-TTR Full (Exact Gram)'),
        ]:
            ax.barh(ypos + offset, [float(r[f'{model}_{key}_delta_pct']) for r in data], .32,
                    label=mlabel, color=color, edgecolor='none', alpha=0.92)
        ax.axvline(0, color='#334155', lw=.85)
        ax.set(title=label, xlabel='Block-16 vs. dispersed (%)')
        ax.grid(axis='x', alpha=.22, linestyle=':')
    axs[0].set_yticks(ypos, labels=names)
    axs[0].invert_yaxis()
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside upper center', ncol=2, frameon=False, fontsize=9.5)
    save(fig, out / 'equal_mass_first_full.pdf')


def robustness_latency(out, data, timings):
    """Top: SF-RecSpike (worst fault) & SF-RndSpike MSE degradation; Bottom: CUDA Graph P95 latency."""
    index = {(r['dataset'], r['model'], r['view']): r for r in data
             if r['horizon'] == '96' and r['metric'] == 'mse' and r['view'].startswith('SF-')}
    groups = ('patch_hard', 'patch_full', 'itrans_hard', 'itrans_full')
    markers = ('o', 's', '^', 'D')
    fig = plt.figure(figsize=(12.0, 6.8), layout='constrained')
    layout = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0])
    a = fig.add_subplot(layout[0, 0])
    b = fig.add_subplot(layout[0, 1])
    latency = fig.add_subplot(layout[1, :])

    for idx_g, (group, marker) in enumerate(zip(groups, markers)):
        color = PALETTE[group]
        label = MODELS[group]
        for i, dataset in enumerate(DATASETS):
            views = {view: r for (d, m, view), r in index.items() if (d, m) == (dataset, group)}
            if 'SF-Clean' not in views or 'SF-RecSpike' not in views or 'SF-RndSpike' not in views:
                continue
            keys = [key for key in views['SF-Clean'] if key.startswith('seed_') and views['SF-Clean'][key]]
            base = np.array([float(views['SF-Clean'][k]) for k in keys])
            rec_y = 100 * (np.array([float(views['SF-RecSpike'][k]) for k in keys]) / base - 1)
            rnd_y = 100 * (np.array([float(views['SF-RndSpike'][k]) for k in keys]) / base - 1)
            xpos = i + (idx_g - 1.5) * 0.15
            a.errorbar(xpos, rec_y.mean(), yerr=rec_y.std(ddof=1),
                       color=color, marker=marker, markersize=6, ls='none', capsize=2.5, elinewidth=1.2)
            b.errorbar(xpos, rnd_y.mean(), yerr=rnd_y.std(ddof=1),
                       color=color, marker=marker, markersize=6, ls='none', capsize=2.5, elinewidth=1.2)
        a.plot([], [], color=color, marker=marker, markersize=6, ls='none', label=label)

    for ax, title in [
        (a, '(a) Recovery-spike degradation (SF-RecSpike; worst SF view in 20/20 pairs)'),
        (b, '(b) Random-spike degradation (SF-RndSpike)'),
    ]:
        ax.set(title=title, ylabel='MSE increase vs. clean (%)', xticks=range(5), xticklabels=DATASETS)
        ax.axhline(0, color='#64748b', lw=0.7, ls='--')
        ax.grid(axis='y', alpha=.22, linestyle=':')
    a.legend(fontsize=8.5, ncol=2, frameon=True, facecolor='white', edgecolor='#e2e8f0', loc='upper left')

    table = {(r['dataset'], r['impl']): r for r in timings}
    cases = [(d, m) for d in DATASETS for m in ('patch', 'itrans') if (d, f'{m}_full_eager') in table]
    xs = np.arange(len(cases))
    eager_vals = [float(table[(d, f'{m}_full_eager')]['p95_ms']) for d, m in cases]
    cg_vals = [float(table[(d, f'{m}_full_fast_cg')]['p95_ms']) for d, m in cases]
    batches = [table[(d, f'{m}_full_eager')]['batch'] for d, m in cases]

    latency.bar(xs - .18, eager_vals, width=.34, color='#94a3b8', label='Eager PyTorch')
    latency.bar(xs + .18, cg_vals, width=.34, color='#1b7a5e', label='Batched exact FP32 solve + CUDA Graph scan')
    for x, ev, cv in zip(xs, eager_vals, cg_vals):
        speedup = ev / cv
        latency.text(x + .18, cv + 1.1, f'{cv:.1f} ms\n({speedup:.2f}$\\times$)',
                     ha='center', va='bottom', fontsize=7.6, color='#14532d', weight='bold')
    xlabels = [f'{d}\n{BACKBONE_PRETTY[m]} (B={bt})' for (d, m), bt in zip(cases, batches)]
    latency.set(
        title='(c) End-to-end RW-TTR Full inference latency (P95, ms per batch)',
        xticks=xs, xticklabels=xlabels, ylabel='P95 latency (ms)',
        ylim=(0, max(eager_vals) * 1.18),
    )
    latency.grid(axis='y', alpha=.22, linestyle=':')
    latency.legend(frameon=False, ncol=2, loc='upper left', fontsize=9)
    save(fig, out / 'sensor_fault_and_cuda_latency.pdf')


def horizons_figure(out, data):
    """Multi-horizon robustness on ETTh1 and Weather across H in {96, 192, 336, 720}."""
    groups = ('patch_linear', 'patch_first', 'patch_hard', 'patch_full', 'itrans_full', 'crib', 'timeflies')
    styles = {
        'patch_full':   dict(ls='-',  lw=2.1, marker='D', ms=4.8, alpha=0.98, zorder=5),
        'itrans_full':  dict(ls='-',  lw=2.1, marker='P', ms=5.0, alpha=0.98, zorder=5),
        'patch_first':  dict(ls='-',  lw=1.7, marker='s', ms=4.2, alpha=0.92, zorder=4),
        'patch_hard':   dict(ls='--', lw=1.3, marker='^', ms=4.0, alpha=0.82, zorder=3),
        'patch_linear': dict(ls=':',  lw=1.3, marker='o', ms=3.8, alpha=0.80, zorder=2),
        'crib':         dict(ls='-.', lw=1.3, marker='X', ms=4.2, alpha=0.82, zorder=3),
        'timeflies':    dict(ls='--', lw=1.3, marker='v', ms=4.2, alpha=0.82, zorder=3),
    }
    datasets = ('ETTh1', 'Weather')
    horizons = (96, 192, 336, 720)
    index = {(r['dataset'], int(r['horizon']), r['model'], r['view']): r for r in data if r['metric'] == 'mae'}
    if not all((d, h, m, 'fixed-rate/' + v) in index for d in datasets for h in horizons for m in groups for v in VIEWS):
        return
    fig, axs = plt.subplots(2, 3, figsize=(12.0, 6.4), sharex=True, sharey='row', layout='constrained')
    panel_tags = [('(a)', '(b)', '(c)'), ('(d)', '(e)', '(f)')]
    for i, dataset in enumerate(datasets):
        for j, view in enumerate(VIEWS):
            ax = axs[i, j]
            for model in groups:
                values = [np.array([float(index[dataset, h, model, 'fixed-rate/' + view][f'seed_{seed}'])
                                    for seed in (17, 43, 89)]) for h in horizons]
                st = styles[model]
                ax.errorbar(
                    horizons, [v.mean() for v in values], yerr=[v.std(ddof=1) for v in values],
                    color=PALETTE[model], linestyle=st['ls'], linewidth=st['lw'],
                    marker=st['marker'], markersize=st['ms'], alpha=st['alpha'],
                    capsize=2.0, elinewidth=0.9, zorder=st['zorder'], label=MODELS[model],
                )
            ax.set(title=f'{panel_tags[i][j]} {dataset} — {view}', xticks=horizons)
            ax.grid(alpha=.22, linestyle=':')
            if j == 0:
                ax.set_ylabel('Forecast MAE')
            if i == 1:
                ax.set_xlabel('Forecast horizon $H$')
    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncol=4, frameon=False, fontsize=9.2)
    save(fig, out / 'multi_horizon_robustness.pdf')


def mechanism_diagnostics(out):
    """2x2 mechanistic closure figure from Step 1 zero-training forward diagnostics."""
    diag_dir = ROOT / 'results' / 'stage5-diagnostics'
    if not (diag_dir / 'key_kernel_summary.csv').is_file():
        return

    kern = read(diag_dir / 'key_kernel_summary.csv')
    buck = read(diag_dir / 'spectral_bucket_summary.csv')
    swap = read(diag_dir / 'solver_swap_summary.csv')
    fft = read(diag_dir / 'fft_residual_summary.csv')

    ds_colors = {
        'ETTh1': '#c0392b',
        'ETTm1': '#d97706',
        'Weather': '#1b7a5e',
        'Air-Quality': '#1f4e79',
        'Electricity': '#7c3aed',
    }
    fig, axs = plt.subplots(2, 2, figsize=(12.2, 7.6), layout='constrained')

    # (a) Empirical whitened key cosine decay across lags 0..15
    ax = axs[0, 0]
    lags = np.arange(16)
    ax.plot(lags, np.exp(-lags / 4.0), ls=':', lw=1.3, color='#475569', label=r'Init $\exp(-\Delta/4)$')
    for ds in DATASETS:
        for bb, ls, suffix in (('patch', '-', ''), ('itrans', '--', None)):
            sub = sorted([r for r in kern if r['dataset'] == ds and r['backbone'] == bb], key=lambda x: int(x['lag']))
            lbl = ds if suffix is not None else None
            ax.plot(lags, [float(r['cos_mean']) for r in sub], ls=ls, lw=1.55,
                    color=ds_colors[ds], alpha=0.92, label=lbl)
    ax.axhline(0, color='#94a3b8', lw=0.8, ls='--')
    ax.set(title=r'(a) Learned whitened key kernel $\hat{\kappa}(\Delta)$ (solid: Patch, dashed: iTrans)',
           xlabel=r'Within-patch lag $\Delta = |t-s|$', ylabel=r'Cosine similarity $\hat{\kappa}(\Delta)$',
           xticks=range(0, 16, 3), ylim=(-0.12, 1.05))
    ax.grid(alpha=.22, linestyle=':')
    ax.legend(fontsize=7.6, ncol=2, frameon=True, facecolor='white', edgecolor='#e2e8f0', loc='upper right')

    # (b) Spectral concentration tertile bridge (iTransformer Full vs First, Pure-Blackout)
    ax = axs[0, 1]
    b_idx = {(r['dataset'], r['backbone'], r['bucket']): float(r['mse_rel_gain_pct_mean']) for r in buck}
    xs = np.arange(len(DATASETS))
    b_colors = {'Low': '#94a3b8', 'Mid': '#5fa8d3', 'High': '#1f4e79'}
    for offset, b_name in ((-0.25, 'Low'), (0.0, 'Mid'), (0.25, 'High')):
        vals = [b_idx[(ds, 'itrans', b_name)] for ds in DATASETS]
        ax.bar(xs + offset, vals, width=0.23, color=b_colors[b_name], label=f'{b_name} conc. tertile')
        for x_pos, v in zip(xs + offset, vals):
            ax.text(x_pos, v + 0.1, f'{v:.1f}%', ha='center', va='bottom', fontsize=6.8, color='#1e293b')
    ax.set(title=r'(b) Spectral-concentration tertiles $\to$ Full vs. First gain (iTrans)',
           xticks=xs, xticklabels=DATASETS, ylabel='Pure-Blackout MSE gain (%)', ylim=(0, 6.8))
    ax.grid(axis='y', alpha=.22, linestyle=':')
    ax.legend(fontsize=8.0, frameon=False, loc='upper right')

    # (c) Fixed-weight solver swap degradation (symlog scale across 5 datasets, 2-backbone mean)
    ax = axs[1, 0]
    s_idx = {(r['dataset'], r['backbone'], r['solver']): float(r['mse_delta_vs_exact_pct']) for r in swap}
    solvers = [('oracle_scalar', r'Oracle $\alpha^\star$'), ('diag_dual', 'Diag Dual'),
               ('cg_k1', 'CG-1'), ('cg_k2', 'CG-2'), ('cg_k3', 'CG-3')]
    s_colors = {'oracle_scalar': '#d97706', 'diag_dual': '#c0392b', 'cg_k1': '#7c3aed',
                'cg_k2': '#2a9d8f', 'cg_k3': '#1f4e79'}
    sx = np.arange(len(DATASETS))
    for k_i, (s_key, s_lbl) in enumerate(solvers):
        offset = (k_i - 2.0) * 0.15
        vals = [0.5 * (s_idx[(ds, 'patch', s_key)] + s_idx[(ds, 'itrans', s_key)]) for ds in DATASETS]
        ax.bar(sx + offset, vals, width=0.14, color=s_colors[s_key], label=s_lbl, alpha=0.92)
    ax.axhline(0, color='#334155', lw=0.8)
    ax.set_yscale('symlog', linthresh=1.0)
    ax.set(title='(c) Locked-weight solver swap vs. Exact (2-backbone mean; CG = Conj. Grad.)',
           xticks=sx, xticklabels=DATASETS, ylabel='MSE increase vs. Exact (%, symlog)',
           ylim=(-0.4, 2200))
    ax.grid(axis='y', alpha=.22, linestyle=':')
    ax.legend(fontsize=7.6, ncol=3, frameon=True, facecolor='white', edgecolor='#e2e8f0', loc='upper left')

    # (d) Multi-horizon residual Parseval FFT band decomposition (First - Full, Pure-Blackout)
    ax = axs[1, 1]
    f_idx = {(r['dataset'], int(r['horizon']), r['view']): r for r in fft}
    cases = [(ds, h) for ds in ('ETTh1', 'Weather') for h in (96, 192, 336, 720)]
    fx = np.arange(len(cases))
    low_diffs = [float(f_idx[(ds, h, 'Pure-Blackout')]['diff_low_first_minus_full']) for ds, h in cases]
    hf_diffs = [float(f_idx[(ds, h, 'Pure-Blackout')]['diff_mid_first_minus_full'])
                + float(f_idx[(ds, h, 'Pure-Blackout')]['diff_high_first_minus_full']) for ds, h in cases]
    tot_diffs = [float(f_idx[(ds, h, 'Pure-Blackout')]['total_diff_first_minus_full']) for ds, h in cases]
    ax.bar(fx - 0.17, low_diffs, width=0.32, color='#1f4e79', label=r'Low band ($f \leq 1/12$)')
    ax.bar(fx + 0.17, hf_diffs, width=0.32, color='#d97706', label=r'Mid+High ($f > 1/12$)')
    ax.scatter(fx, tot_diffs, color='#0f172a', marker='D', s=22, zorder=5, label='Total MSE diff')
    ax.axhline(0, color='#334155', lw=0.85)
    ax.axvline(3.5, color='#94a3b8', lw=0.9, ls='--')
    x_lbls = [f'{ds[:3]}\nH={h}' for ds, h in cases]
    ax.set(title=r'(d) Parseval FFT residual diff (PatchTST, First $-$ Full; $>0$: Full better)',
           xticks=fx, xticklabels=x_lbls, ylabel=r'$\Delta\mathrm{MSE}_{\mathrm{band}}$',
           ylim=(-0.0155, 0.0135))
    ax.grid(axis='y', alpha=.22, linestyle=':')
    ax.legend(fontsize=7.6, ncol=3, frameon=True, facecolor='white', edgecolor='#e2e8f0', loc='upper center')

    save(fig, out / 'mechanism_diagnostics.pdf')


def build(tables, out):
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 9.2,
        'axes.titlesize': 9.6,
        'axes.labelsize': 9.2,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'pdf.fonttype': 42,
    })
    data = read(tables / 'forecast.csv') if (tables / 'forecast.csv').stat().st_size else []
    architecture(out)
    equal_mass(out)
    robustness_latency(out, data, read(tables / 'latency.csv'))
    horizons_figure(out, data)
    mechanism_diagnostics(out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tables', type=Path, default=ROOT / 'paper' / 'tables')
    parser.add_argument('--output', type=Path, default=ROOT / 'paper' / 'figures')
    args = parser.parse_args()
    build(args.tables, args.output)
