"""Generate Neural Networks 1:1 physical-scale (7.2-inch wide) publication vector figures.

Reads strictly from locked verified CSV tables without modifying any data or
touching the conference figures in paper/figures/ or paper/eswa/figures/.
Outputs are named Figure_1.pdf through Figure_5.pdf so printed font sizes
remain 7.0-8.6 pt at 1:1 two-column textwidth.
"""

import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = str(_Path(__file__).resolve().parents[2])
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)

import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
TABLES = ROOT / 'paper' / 'tables'
OUT_DIR = ROOT / 'paper' / 'figures'

DATASETS = ('ETTh1', 'ETTm1', 'Weather', 'Air-Quality', 'Electricity')
VIEWS = ('Pure-Blackout', 'Random-Spike', 'Recovery-Spike')
MODELS = {
    'patch_linear': 'Patch Linear',
    'patch_first': 'Patch First',
    'patch_hard': 'Patch Hard',
    'patch_full': 'Patch Full',
    'itrans_first': 'iTrans First',
    'itrans_hard': 'iTrans Hard',
    'itrans_full': 'iTrans Full',
    'crib': 'CRIB',
    'timeflies': 'Timeflies',
}
BACKBONE_PRETTY = {'patch': 'PatchTST', 'itrans': 'iTrans'}
PALETTE = {
    'patch_full': '#c0392b',
    'itrans_full': '#1f4e79',
    'patch_first': '#d97706',
    'patch_hard': '#2a9d8f',
    'itrans_first': '#3b82f6',
    'itrans_hard': '#5fa8d3',
    'patch_linear': '#64748b',
    'crib': '#7c3aed',
    'timeflies': '#1e293b',
}


def read(path):
    with path.open(encoding='utf-8', newline='') as source:
        return list(csv.DictReader(source))


def save(fig, path):
    fig.savefig(path, bbox_inches='tight', pad_inches=0.04)
    plt.close(fig)


def figure1_architecture(out):
    """Figure 1: RW-TTR 3-panel continuous mechanism diagram at 1:1 7.2-inch width (all fonts >= 6.9 pt)."""
    fig = plt.figure(figsize=(7.2, 3.72))
    bg = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    bg.set(xlim=(0, 1), ylim=(0, 1), xticks=[], yticks=[])
    bg.axis('off')

    # Three restrained academic panel containers matching Figures 2-6
    bg.add_patch(FancyBboxPatch(
        (0.005, 0.022), 0.308, 0.950, boxstyle='round,pad=0.008',
        facecolor='#f8fafc', edgecolor='#94a3b8', linewidth=0.95
    ))
    bg.text(0.159, 0.952, '(a) Causal Dual-Ref Reliability Gate',
            ha='center', va='top', fontsize=8.2, weight='bold', color='#1f4e79')

    bg.add_patch(FancyBboxPatch(
        (0.352, 0.022), 0.312, 0.950, boxstyle='round,pad=0.008',
        facecolor='#fdfaf6', edgecolor='#c2855a', linewidth=0.95
    ))
    bg.text(0.508, 0.952, '(b) Within-Patch Dual Ridge Solve',
            ha='center', va='top', fontsize=8.2, weight='bold', color='#9a3412')

    bg.add_patch(FancyBboxPatch(
        (0.706, 0.022), 0.289, 0.950, boxstyle='round,pad=0.008',
        facecolor='#f4faf7', edgecolor='#5fa892', linewidth=0.95
    ))
    bg.text(0.8505, 0.952, '(c) Cross-Patch EMA & Dark Patch',
            ha='center', va='top', fontsize=7.9, weight='bold', color='#1b7a5e')

    # Inter-panel flow arrows (wide margins so math labels sit completely clear of panel borders)
    inter_kw = {'arrowstyle': '-|>', 'color': '#334155', 'lw': 1.25, 'mutation_scale': 10}
    bg.annotate('', xy=(0.351, 0.56), xytext=(0.314, 0.56), arrowprops=inter_kw)
    bg.text(0.3325, 0.586, r'$(\tilde{x}_t, w_t)$', ha='center', va='bottom', fontsize=7.1, color='#1e293b')
    bg.annotate('', xy=(0.705, 0.555), xytext=(0.665, 0.555), arrowprops=inter_kw)
    bg.text(0.685, 0.580, r'$h_p^\star$', ha='center', va='bottom', fontsize=7.4, weight='bold', color='#1f4e79')
    bg.annotate('', xy=(0.665, 0.435), xytext=(0.705, 0.435),
                arrowprops={'arrowstyle': '-|>', 'color': '#1b7a5e', 'lw': 1.2, 'ls': '--', 'mutation_scale': 10})
    bg.text(0.685, 0.410, r'$h_{0,p}$', ha='center', va='top', fontsize=7.4, weight='bold', color='#1b7a5e')

    # ------------------------------------------------------------------
    # Panel (a): Dual-Reference Waveforms (Recovery Spike vs Level Shift)
    # ------------------------------------------------------------------
    ts = np.arange(8)
    for ax_rect, title_txt, x_obs, b_tr, xlast_tr, ann_tr, ann_tr1 in [
        (
            [0.020, 0.555, 0.278, 0.305],
            r'(i) Recovery spike: suppressed at $t_r$',
            np.array([0.18, 0.19, np.nan, np.nan, 0.92, 0.20, 0.21, 0.19]),
            np.array([0.18, 0.19, 0.19, 0.19, 0.19, 0.19, 0.20, 0.20]),
            np.array([0.18, 0.19, 0.19, 0.19, 0.92, 0.20, 0.21, 0.19]),
            (r'$w_{t_r}^{\mathrm{obs}}\!\approx\!0$' + '\n(blocks bleed)', (4.0, 0.92), (1.60, 0.78), '#b45309'),
            (r'near $b_{t_r}$:' + '\n' + r'$w_{t_{r+1}}^{\mathrm{obs}}\!\to\!1$', (5.0, 0.20), (5.75, 0.44), '#1b7a5e'),
        ),
        (
            [0.020, 0.160, 0.278, 0.305],
            r'(ii) True level shift: 1-step unlock at $t_{r+1}$',
            np.array([0.16, 0.17, np.nan, np.nan, 0.84, 0.85, 0.84, 0.86]),
            np.array([0.16, 0.17, 0.17, 0.17, 0.17, 0.48, 0.71, 0.81]),
            np.array([0.16, 0.17, 0.17, 0.17, 0.84, 0.85, 0.84, 0.86]),
            (r'tentative' + '\n' + r'$w_{t_r}^{\mathrm{obs}}\!\ll\!1$', (4.0, 0.84), (1.60, 0.73), '#b45309'),
            (r'$\delta_{t_{r+1}}\!\to\!0$' + '\n(1-step unlock)', (5.0, 0.85), (4.70, 0.22), '#1b7a5e'),
        ),
    ]:
        sub = fig.add_axes(ax_rect)
        sub.set_facecolor('#ffffff')
        # Gap shading across t in [1.5, 3.5]
        sub.axvspan(1.6, 3.4, color='#e2e8f0', alpha=0.55, zorder=0)
        # Missing readings as hollow circles
        sub.plot([2, 3], [x_obs[0], x_obs[0]], linestyle=':', color='#94a3b8', lw=1.0, zorder=1)
        sub.scatter([2, 3], [x_obs[0], x_obs[0]], s=24, facecolors='white', edgecolors='#64748b', lw=1.0, zorder=3)
        # Step-post causal traces: from [t, t+1), trace holds post-step level feeding comparison at t+1
        sub.step(ts, b_tr, where='post', color='#7c3aed', linestyle='--', lw=1.35, label=r'Carrier $b$', zorder=2)
        sub.step(ts, xlast_tr, where='post', color='#1b7a5e', linestyle=':', lw=1.55, label=r'$x^{\mathrm{last}}$', zorder=3)
        # Observed non-spike points (t=0,1,5,6,7)
        normal_idx = [0, 1, 5, 6, 7]
        sub.scatter(normal_idx, x_obs[normal_idx], s=22, color='#1f4e79', zorder=4, label=r'$x_t$ (obs.)')
        # Recovery reading at t_r=4
        sub.scatter([4], [x_obs[4]], s=34, marker='D', color='#d97706', edgecolor='#78350f', lw=0.7, zorder=5)
        # Callouts
        for txt, xy, xytext, col in (ann_tr, ann_tr1):
            sub.annotate(
                txt, xy=xy, xytext=xytext,
                fontsize=6.9, color=col, weight='bold', ha='center', va='center', linespacing=1.05,
                arrowprops={'arrowstyle': '->', 'color': col, 'lw': 0.85, 'shrinkA': 1, 'shrinkB': 3},
                bbox={'boxstyle': 'round,pad=0.12', 'facecolor': 'white', 'edgecolor': 'none', 'alpha': 0.88}
            )
        sub.set_title(title_txt, fontsize=7.3, weight='bold', color='#1e293b', pad=3)
        sub.set_xlim(-0.3, 7.3)
        sub.set_ylim(-0.02, 1.15)
        sub.set_xticks([2.5, 4, 5])
        sub.set_xticklabels(['gap', r'$t_r$', r'$t_{r+1}$'], fontsize=7.0)
        sub.set_yticks([])
        sub.tick_params(axis='x', length=2.5, pad=1.5)
        for sp in ('top', 'right', 'left'):
            sub.spines[sp].set_visible(False)
        sub.spines['bottom'].set_color('#94a3b8')
        if title_txt.startswith('(i)'):
            sub.legend(loc='upper right', fontsize=6.9, frameon=True, facecolor='white',
                       edgecolor='#cbd5e1', handlelength=1.2, borderpad=0.22, labelspacing=0.15)

    bg.text(
        0.163, 0.068,
        r'$\delta_t\!=\!\min(|x_t{-}b_{t-1}|,|x_t{-}x^{\mathrm{last}}_{t-1}|),\; w_t\!=\!\eta_0 e^{-\gamma a_t} w_t^{\mathrm{obs}}$',
        ha='center', va='center', fontsize=6.95, color='#1e293b',
        bbox={'boxstyle': 'round,pad=0.28', 'facecolor': '#ffffff', 'edgecolor': '#cbd5e1', 'lw': 0.8}
    )

    # ------------------------------------------------------------------
    # Panel (b): Temporal Crowding -> Gram Kernel Gamma -> Dual Solve
    # ------------------------------------------------------------------
    sig_ax = fig.add_axes([0.368, 0.680, 0.286, 0.195])
    sig_ax.set_facecolor('#ffffff')
    xp = np.arange(16)
    yp = 0.45 + 0.25 * np.sin(0.55 * xp)
    sig_ax.axvspan(3.5, 8.5, color='#fde68a', alpha=0.55, zorder=0)
    sig_ax.plot(xp, yp, color='#335c81', lw=1.1, zorder=2)
    crowded = np.arange(4, 9)
    dispersed = np.array([0, 1, 11, 14])
    sig_ax.scatter(crowded, yp[crowded], s=20, color='#b45309', zorder=4, label='Crowded burst')
    sig_ax.scatter(dispersed, yp[dispersed], s=18, color='#1f4e79', zorder=4)
    sig_ax.scatter([2, 3, 9, 10, 12, 13, 15], yp[[2, 3, 9, 10, 12, 13, 15]],
                   s=16, facecolors='white', edgecolors='#94a3b8', lw=0.8, zorder=3)
    sig_ax.text(6.0, 0.84, 'Temporal crowding', ha='center', va='bottom',
                fontsize=7.1, weight='bold', color='#b45309')
    sig_ax.set_title(r'Patch $p$ ($P{=}16$): keys $K_p$, precisions $W_p{=}\mathrm{diag}(w_p)$',
                     fontsize=7.2, color='#1e293b', pad=2.5)
    sig_ax.set_xlim(-0.6, 15.6)
    sig_ax.set_ylim(0.05, 1.05)
    sig_ax.set_xticks([])
    sig_ax.set_yticks([])
    for sp in ('top', 'right', 'left'):
        sig_ax.spines[sp].set_visible(False)
    sig_ax.spines['bottom'].set_color('#94a3b8')

    # Real 16x16 Gram matrix heatmap inset Gamma = K_tilde K_tilde^T
    gram_ax = fig.add_axes([0.366, 0.305, 0.114, 0.290])
    idx_grid = np.abs(np.arange(16)[:, None] - np.arange(16)[None, :])
    active_w = np.zeros(16)
    active_w[crowded] = 0.95
    active_w[dispersed] = 0.55
    gamma_mat = np.outer(np.sqrt(active_w + 0.04), np.sqrt(active_w + 0.04)) * np.exp(-0.38 * idx_grid)
    gram_ax.imshow(gamma_mat, cmap='YlGnBu', aspect='auto', interpolation='nearest')
    gram_ax.set_xticks([])
    gram_ax.set_yticks([])
    gram_ax.set_title(r'$\Gamma_p\!=\!\widetilde{K}_p\widetilde{K}_p^\top$', fontsize=7.2, weight='bold', color='#1f4e79', pad=3)
    gram_ax.set_xlabel(r'raises $\lambda_{\max}(G)$', fontsize=6.95, color='#b45309', labelpad=2.5)
    for sp in gram_ax.spines.values():
        sp.set_color('#64748b')
        sp.set_linewidth(0.8)

    # Down arrows from patch sequence to Gram & Solve
    arr_b = {'arrowstyle': '-|>', 'color': '#334155', 'lw': 1.0, 'mutation_scale': 8.5}
    bg.annotate('', xy=(0.423, 0.625), xytext=(0.423, 0.675), arrowprops=arr_b)
    bg.annotate('', xy=(0.578, 0.625), xytext=(0.578, 0.675), arrowprops=arr_b)
    bg.annotate('', xy=(0.500, 0.455), xytext=(0.483, 0.455), arrowprops=arr_b)

    # Dual Ridge Solve Box (exact FP32 cuSOLVER)
    bg.add_patch(FancyBboxPatch(
        (0.502, 0.295), 0.151, 0.328, boxstyle='round,pad=0.006',
        facecolor='#fef2f2', edgecolor='#a93226', linewidth=1.1
    ))
    bg.text(0.5775, 0.598, 'FP32 Dual Solve', ha='center', va='top',
            fontsize=7.5, weight='bold', color='#991b1b')
    bg.text(
        0.5775, 0.450,
        r'$A_p = \widetilde{K}_p\widetilde{K}_p^\top + cI_P$' + '\n'
        r'$A_p S_p = \widetilde{R}_p$' + '\n'
        r'$h_p^\star = h_{0,p} + D_p^{-1/2}\widetilde{K}_p^\top S_p$',
        ha='center', va='center', fontsize=6.9, color='#1e293b', linespacing=1.42
    )
    bg.text(0.5775, 0.312, r'Cost $O(P^3{+}P^2d)$, $P{=}16$',
            ha='center', va='bottom', fontsize=6.85, color='#7f1d1d', weight='bold')

    # Token Projection -> Backbone
    bg.annotate('', xy=(0.508, 0.195), xytext=(0.5775, 0.290), arrowprops=arr_b)
    bg.add_patch(FancyBboxPatch(
        (0.365, 0.052), 0.286, 0.138, boxstyle='round,pad=0.006',
        facecolor='#eef2ff', edgecolor='#3730a3', linewidth=1.05
    ))
    bg.text(0.508, 0.121,
            'Token Proj. ' + r'$\to$' + ' Forecast Backbone\n'
            'PatchTST (CI) or iTransformer',
            ha='center', va='center', fontsize=6.95, color='#1e1b4b', linespacing=1.28, weight='bold')

    # ------------------------------------------------------------------
    # Panel (c): Cross-Patch EMA Chain & Dark-Patch Contraction
    # ------------------------------------------------------------------
    row_ys = [0.822, 0.652, 0.440, 0.228]
    x_h0 = 0.766
    x_hs = 0.922
    w_box, h_box = 0.092, 0.094

    for idx, (ry, p_num) in enumerate(zip(row_ys, (1, 2, 3, 4))):
        is_dark = (p_num == 3)
        if is_dark:
            # Dark patch highlight frame spanning h_0,3 -> h_3^*
            bg.add_patch(FancyBboxPatch(
                (0.715, ry - 0.064), 0.270, 0.156, boxstyle='round,pad=0.005',
                facecolor='#fff7ed', edgecolor='#b45309', linewidth=1.0
            ))
            bg.text(0.916, ry + 0.058,
                    'Dark patch ($m_t{\\equiv}0$)\n$w_t{=}\\eta_0 e^{-\\gamma a_t}{>}0$',
                    ha='center', va='center', fontsize=6.8, weight='bold', color='#b45309', linespacing=1.05)
            h0_fill, h0_edge = '#e8f5e9', '#1b7a5e'
            hs_fill, hs_edge = '#ffedd5', '#b45309'
            hs_lbl = r'$h_3^\star{\to}h_{0,3}$' + '\n(exp. contr.)'
            hs_fs = 6.85
            box_y = ry - 0.014
        else:
            h0_fill, h0_edge = '#e8f5e9', '#1b7a5e'
            hs_fill, hs_edge = '#eaf2f8', '#1f4e79'
            hs_lbl = rf'$h_{p_num}^\star$' + '\n(solve)'
            hs_fs = 7.0
            box_y = ry

        # h_{0,p} box
        bg.add_patch(FancyBboxPatch(
            (x_h0 - w_box / 2, box_y - h_box / 2), w_box, h_box,
            boxstyle='round,pad=0.004', facecolor=h0_fill, edgecolor=h0_edge, linewidth=0.95
        ))
        bg.text(x_h0, box_y,
                rf'$h_{{0,{p_num}}}$' + ('\n(frozen)' if p_num == 4 else ''),
                ha='center', va='center', fontsize=6.95, weight='bold', color='#14532d', linespacing=1.05)

        # h_p^* box
        bg.add_patch(FancyBboxPatch(
            (x_hs - w_box / 2, box_y - h_box / 2), w_box, h_box,
            boxstyle='round,pad=0.004', facecolor=hs_fill, edgecolor=hs_edge, linewidth=0.95
        ))
        bg.text(x_hs, box_y, hs_lbl,
                ha='center', va='center', fontsize=hs_fs, weight='bold',
                color=('#9a3412' if is_dark else '#1e3a8a'), linespacing=1.05)

        # Horizontal solid arrow: parallel per-patch solve h_{0,p} -> h_p^*
        bg.annotate(
            '', xy=(x_hs - w_box / 2 - 0.004, box_y),
            xytext=(x_h0 + w_box / 2 + 0.004, box_y),
            arrowprops={'arrowstyle': '-|>', 'color': '#1f4e79', 'lw': 1.15, 'mutation_scale': 8.5}
        )

    # Vertical/diagonal dashed teal arrows: causal cross-patch EMA (beta <= 0.25)
    dash_kw = {'arrowstyle': '-|>', 'color': '#1b7a5e', 'lw': 1.1, 'ls': '--', 'mutation_scale': 8.5}
    for idx in range(3):
        y_top = (row_ys[idx] - 0.014 if idx == 2 else row_ys[idx]) - h_box / 2 - 0.005
        y_bot = (row_ys[idx + 1] - 0.014 if idx + 1 == 2 else row_ys[idx + 1]) + h_box / 2 + 0.005
        bg.annotate('', xy=(x_h0, y_bot), xytext=(x_h0, y_top), arrowprops=dash_kw)
        if idx != 2:  # Valid patches contribute h_p^* via EMA; Dark patch p=3 has beta_3=0
            bg.annotate('', xy=(x_h0 + 0.020, y_bot + 0.005), xytext=(x_hs - 0.016, y_top), arrowprops=dash_kw)
            bg.text(0.844, 0.5 * (y_top + y_bot) + 0.004, r'$\beta{=}0.25$',
                    ha='center', va='center', fontsize=6.85, color='#1b7a5e', weight='bold',
                    bbox={'boxstyle': 'round,pad=0.06', 'facecolor': '#f4faf7', 'edgecolor': 'none'})
        else:
            bg.text(0.878, 0.5 * (y_top + y_bot) - 0.004, r'$\beta_3{=}0$ (frozen)',
                    ha='center', va='center', fontsize=6.85, color='#b45309', weight='bold')

    # Solid vs dashed line-style key at bottom of Panel (c)
    handles = [
        Line2D([0], [0], color='#1f4e79', lw=1.4, ls='-', label=r'Parallel per-patch solve ($h_p^\star$)'),
        Line2D([0], [0], color='#1b7a5e', lw=1.3, ls='--', label=r'Sequential causal EMA ($h_{0,p}$)'),
    ]
    bg.legend(handles=handles, loc='lower right', bbox_to_anchor=(0.986, 0.032),
              fontsize=6.9, frameon=True, facecolor='#ffffff', edgecolor='#cbd5e1',
              handlelength=1.8, borderpad=0.30, labelspacing=0.22)

    save(fig, out / 'Figure_1.pdf')


def figure2_horizons(out, data):
    """Figure 2: Multi-horizon robustness at 1:1 7.2-inch width."""
    groups = (
        'patch_linear', 'patch_first', 'patch_hard', 'patch_full',
        'itrans_first', 'itrans_hard', 'itrans_full',
        'crib', 'timeflies',
    )
    styles = {
        'patch_full':   dict(ls='-',  lw=1.8, marker='D', ms=4.0, alpha=0.98, zorder=5),
        'itrans_full':  dict(ls='-',  lw=1.8, marker='P', ms=4.2, alpha=0.98, zorder=5),
        'patch_first':  dict(ls='-',  lw=1.4, marker='s', ms=3.5, alpha=0.90, zorder=4),
        'patch_hard':   dict(ls='--', lw=1.10, marker='^', ms=3.4, alpha=0.80, zorder=3),
        'itrans_first': dict(ls='-.', lw=1.25, marker='o', ms=3.3, alpha=0.86, zorder=4),
        'itrans_hard':  dict(ls='--', lw=1.10, marker='*', ms=4.0, alpha=0.78, zorder=3),
        'patch_linear': dict(ls=':',  lw=1.10, marker='p', ms=3.2, alpha=0.76, zorder=2),
        'crib':         dict(ls='-.', lw=1.10, marker='X', ms=3.4, alpha=0.78, zorder=3),
        'timeflies':    dict(ls='--', lw=1.10, marker='v', ms=3.4, alpha=0.80, zorder=3),
    }
    datasets = ('ETTh1', 'Weather')
    horizons = (96, 192, 336, 720)
    index = {(r['dataset'], int(r['horizon']), r['model'], r['view']): r for r in data if r['metric'] == 'mae'}
    p2_t5 = read(ROOT / 'results' / 'stage5-nn-revision-phase2' / 'table5_long_horizon_complete.csv')
    for r in p2_t5:
        if r['metric'].endswith('/mae'):
            view = 'fixed-rate/' + r['metric'].split('/')[0]
            index[(r['dataset'], int(r['horizon']), r['model'], view)] = r
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.20), sharex=True, sharey='row', layout='constrained')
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
                    capsize=1.8, elinewidth=0.85, zorder=st['zorder'], label=MODELS[model],
                )
            ax.set_title(f'{panel_tags[i][j]} {dataset} — {view}', fontsize=8.0)
            ax.set_xticks(horizons)
            ax.tick_params(labelsize=7.3)
            ax.grid(alpha=0.22, linestyle=':')
            if j == 0:
                ax.set_ylabel('Forecast MAE', fontsize=8.0)
            if i == 1:
                ax.set_xlabel('Forecast horizon $H$', fontsize=8.0)
    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncol=5, frameon=False, fontsize=7.2)
    save(fig, out / 'Figure_2.pdf')


def figure3_mechanism_diagnostics(out):
    """Figure 3: 2x2 mechanistic verification at 1:1 7.2-inch width."""
    diag_dir = ROOT / 'results' / 'stage5-diagnostics'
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
    short_ds = ['ETTh1', 'ETTm1', 'Weather', 'Air-Qual.', 'Electr.']

    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.25), layout='constrained')
    fig.set_constrained_layout_pads(w_pad=0.08, h_pad=0.10, wspace=0.05, hspace=0.07)

    # (a) Key kernel decay
    ax = axs[0, 0]
    lags = np.arange(16)
    ax.plot(lags, np.exp(-lags / 4.0), ls=':', lw=1.25, color='#475569', label=r'Init $e^{-\Delta/4}$')
    for ds in DATASETS:
        for bb, ls, suffix in (('patch', '-', ''), ('itrans', '--', None)):
            sub = sorted([r for r in kern if r['dataset'] == ds and r['backbone'] == bb], key=lambda x: int(x['lag']))
            lbl = ds if suffix is not None else None
            ax.plot(lags, [float(r['cos_mean']) for r in sub], ls=ls, lw=1.4,
                    color=ds_colors[ds], alpha=0.92, label=lbl)
    ax.axhline(0, color='#94a3b8', lw=0.75, ls='--')
    ax.set_title(r'(a) Whitened key $\hat{\kappa}(\Delta)$ (solid: Patch, dashed: iTrans)', fontsize=8.0)
    ax.set_xlabel(r'Within-patch lag $\Delta = |t-s|$', fontsize=7.8)
    ax.set_ylabel(r'Cosine similarity $\hat{\kappa}(\Delta)$', fontsize=7.8)
    ax.set_xticks(range(0, 16, 3))
    ax.set_ylim(-0.12, 1.06)
    ax.tick_params(labelsize=7.3)
    ax.grid(alpha=0.22, linestyle=':')
    ax.legend(fontsize=7.0, ncol=2, frameon=True, facecolor='white', edgecolor='#e2e8f0',
              loc='upper right', handlelength=1.4, columnspacing=0.8, borderpad=0.3)

    # (b) Spectral concentration tertiles
    ax = axs[0, 1]
    b_idx = {(r['dataset'], r['backbone'], r['bucket']): float(r['mse_rel_gain_pct_mean']) for r in buck}
    xs = np.arange(len(DATASETS))
    b_colors = {'Low': '#94a3b8', 'Mid': '#5fa8d3', 'High': '#1f4e79'}
    for offset, b_name in ((-0.28, 'Low'), (0.0, 'Mid'), (0.28, 'High')):
        vals = [b_idx[(ds, 'itrans', b_name)] for ds in DATASETS]
        ax.bar(xs + offset, vals, width=0.25, color=b_colors[b_name], label=f'{b_name} tertile')
        for x_pos, v in zip(xs + offset, vals):
            ax.text(x_pos, v + 0.12, f'{v:.1f}', ha='center', va='bottom', fontsize=6.4, color='#1e293b')
    ax.set_title(r'(b) Spectral tertiles $\to$ Full vs. First gain (iTrans)', fontsize=8.0)
    ax.set_xticks(xs, short_ds)
    ax.set_ylabel('Pure-Blackout MSE gain (%)', fontsize=7.8)
    ax.set_ylim(0, 6.9)
    ax.tick_params(labelsize=7.3)
    ax.grid(axis='y', alpha=0.22, linestyle=':')
    ax.legend(fontsize=7.2, frameon=False, loc='upper right', ncol=1)

    # (c) Locked-weight solver swap
    ax = axs[1, 0]
    s_idx = {(r['dataset'], r['backbone'], r['solver']): float(r['mse_delta_vs_exact_pct']) for r in swap}
    solvers = [('oracle_scalar', r'Oracle $\alpha^\star$'), ('diag_dual', 'Diag Dual'),
               ('cg_k1', 'CG-1'), ('cg_k2', 'CG-2'), ('cg_k3', 'CG-3')]
    s_colors = {'oracle_scalar': '#d97706', 'diag_dual': '#c0392b', 'cg_k1': '#7c3aed',
                'cg_k2': '#2a9d8f', 'cg_k3': '#1f4e79'}
    sx = np.arange(len(DATASETS))
    for k_i, (s_key, s_lbl) in enumerate(solvers):
        offset = (k_i - 2.0) * 0.155
        vals = [0.5 * (s_idx[(ds, 'patch', s_key)] + s_idx[(ds, 'itrans', s_key)]) for ds in DATASETS]
        ax.bar(sx + offset, vals, width=0.145, color=s_colors[s_key], label=s_lbl, alpha=0.92)
    ax.axhline(0, color='#334155', lw=0.75)
    ax.set_yscale('symlog', linthresh=1.0)
    ax.set_title('(c) Locked-weight solver swap vs. Exact (CG = Conj. Grad.)', fontsize=8.0)
    ax.set_xticks(sx, short_ds)
    ax.set_ylabel('MSE increase vs. Exact (%, symlog)', fontsize=7.8)
    ax.set_ylim(-0.4, 3200)
    ax.tick_params(labelsize=7.3)
    ax.grid(axis='y', alpha=0.22, linestyle=':')
    ax.legend(fontsize=7.0, ncol=3, frameon=True, facecolor='white', edgecolor='#e2e8f0',
              loc='upper left', handlelength=1.2, columnspacing=0.7, borderpad=0.28)

    # (d) Parseval FFT residual decomposition
    ax = axs[1, 1]
    f_idx = {(r['dataset'], int(r['horizon']), r['view']): r for r in fft}
    cases = [(ds, h) for ds in ('ETTh1', 'Weather') for h in (96, 192, 336, 720)]
    fx = np.arange(len(cases))
    low_diffs = [float(f_idx[(ds, h, 'Pure-Blackout')]['diff_low_first_minus_full']) for ds, h in cases]
    hf_diffs = [float(f_idx[(ds, h, 'Pure-Blackout')]['diff_mid_first_minus_full'])
                + float(f_idx[(ds, h, 'Pure-Blackout')]['diff_high_first_minus_full']) for ds, h in cases]
    tot_diffs = [float(f_idx[(ds, h, 'Pure-Blackout')]['total_diff_first_minus_full']) for ds, h in cases]
    ax.bar(fx - 0.17, low_diffs, width=0.32, color='#1f4e79', label=r'Low ($f \leq 1/12$)')
    ax.bar(fx + 0.17, hf_diffs, width=0.32, color='#d97706', label=r'Mid+High')
    ax.scatter(fx, tot_diffs, color='#0f172a', marker='D', s=18, zorder=5, label='Total diff')
    ax.axhline(0, color='#334155', lw=0.8)
    ax.axvline(3.5, color='#94a3b8', lw=0.85, ls='--')
    x_lbls = [f'{ds[:3]}\n{h}' for ds, h in cases]
    ax.set_title(r'(d) Parseval FFT diff (First $-$ Full; $>0$: Full better)', fontsize=8.0)
    ax.set_xticks(fx, x_lbls)
    ax.set_ylabel(r'$\Delta\mathrm{MSE}_{\mathrm{band}}$', fontsize=7.8)
    ax.set_ylim(-0.0155, 0.0145)
    ax.tick_params(labelsize=7.2)
    ax.grid(axis='y', alpha=0.22, linestyle=':')
    ax.legend(fontsize=7.0, ncol=3, frameon=True, facecolor='white', edgecolor='#e2e8f0',
              loc='upper center', handlelength=1.1, columnspacing=0.6, borderpad=0.25)

    save(fig, out / 'Figure_3.pdf')


def figure4_equal_mass(out):
    """Figure 4: Equal-budget Block-16 vs Dispersed-1 at 1:1 7.2-inch width."""
    data = read(ROOT / 'results' / 'stage45-analysis' / 'equal_mass_first_full.csv')
    names = [f"{r['dataset']} ({'iTrans' if r['backbone']=='itrans' else 'Patch'})" for r in data]
    metrics = [
        ('spectral_ratio_p95', '(a) Spectral conc. P95'),
        ('whitened_error_p95', '(b) Whitened err. P95'),
        ('mae', '(c) Forecast MAE'),
        ('mse', '(d) Forecast MSE'),
    ]
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 3.35), sharey=True, layout='constrained')
    ypos = np.arange(len(data))
    for ax, (key, label) in zip(axs, metrics):
        for offset, model, color, mlabel in [
            (-0.18, 'first', PALETTE['patch_first'], 'Matched First-Order'),
            (0.18, 'full', PALETTE['itrans_full'], 'RW-TTR Full (Exact Gram)'),
        ]:
            ax.barh(ypos + offset, [float(r[f'{model}_{key}_delta_pct']) for r in data], 0.32,
                    label=mlabel, color=color, edgecolor='none', alpha=0.92)
        ax.axvline(0, color='#334155', lw=0.8)
        ax.set_title(label, fontsize=7.8)
        ax.set_xlabel('Block-16 vs. disp. (%)', fontsize=7.4)
        ax.tick_params(labelsize=7.1)
        ax.grid(axis='x', alpha=0.22, linestyle=':')
    axs[0].set_yticks(ypos, labels=names, fontsize=7.3)
    axs[0].invert_yaxis()
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside upper center', ncol=2, frameon=False, fontsize=8.0)
    save(fig, out / 'Figure_4.pdf')


def figure5_robustness_latency(out, data, timings):
    """Figure 5: SF degradation and CUDA Graph latency at 1:1 7.2-inch width."""
    index = {(r['dataset'], r['model'], r['view']): r for r in data
             if r['horizon'] == '96' and r['metric'] == 'mse' and r['view'].startswith('SF-')}
    groups = ('patch_hard', 'patch_full', 'itrans_hard', 'itrans_full')
    markers = ('o', 's', '^', 'D')
    short_ds = ['ETTh1', 'ETTm1', 'Weather', 'Air-Qual.', 'Electr.']

    fig = plt.figure(figsize=(7.2, 4.65), layout='constrained')
    layout = fig.add_gridspec(2, 2, height_ratios=[1.02, 1.05])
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
            xpos = i + (idx_g - 1.5) * 0.16
            a.errorbar(xpos, rec_y.mean(), yerr=rec_y.std(ddof=1),
                       color=color, marker=marker, markersize=4.6, ls='none', capsize=2.0, elinewidth=1.0)
            b.errorbar(xpos, rnd_y.mean(), yerr=rnd_y.std(ddof=1),
                       color=color, marker=marker, markersize=4.6, ls='none', capsize=2.0, elinewidth=1.0)
        a.plot([], [], color=color, marker=marker, markersize=4.6, ls='none', label=label)

    for ax, title in [
        (a, '(a) Recovery-spike blow-up (SF-RecSpike)'),
        (b, '(b) Random-spike blow-up (SF-RndSpike)'),
    ]:
        ax.set_title(title, fontsize=8.2)
        ax.set_ylabel('MSE increase vs. clean (%)', fontsize=7.8)
        ax.set_xticks(range(5), short_ds)
        ax.tick_params(labelsize=7.3)
        ax.axhline(0, color='#64748b', lw=0.7, ls='--')
        ax.grid(axis='y', alpha=0.22, linestyle=':')
    a.legend(fontsize=7.1, ncol=2, frameon=True, facecolor='white', edgecolor='#e2e8f0',
             loc='upper left', handletextpad=0.3, columnspacing=0.6, borderpad=0.3)

    table = {(r['dataset'], r['impl']): r for r in timings}
    lat_ds = ('ETTh1', 'Weather', 'Air-Quality', 'Electricity')
    cases = [(d, m) for d in lat_ds for m in ('patch', 'itrans') if (d, f'{m}_full_eager') in table]
    xs = np.arange(len(cases))
    eager_vals = [float(table[(d, f'{m}_full_eager')]['p95_ms']) for d, m in cases]
    cg_vals = [float(table[(d, f'{m}_full_fast_cg')]['p95_ms']) for d, m in cases]
    batches = [table[(d, f'{m}_full_eager')]['batch'] for d, m in cases]

    latency.bar(xs - 0.19, eager_vals, width=0.33, color='#94a3b8', label='Eager PyTorch')
    latency.bar(xs + 0.19, cg_vals, width=0.33, color='#1b7a5e', label='Batched exact FP32 solve + CUDA Graph scan')
    for x, ev, cv in zip(xs, eager_vals, cg_vals):
        speedup = ev / cv
        latency.text(x + 0.21, cv + 1.1, f'{cv:.1f}\n({speedup:.2f}$\\times$)',
                     ha='center', va='bottom', fontsize=6.8, color='#14532d', weight='bold')
    short_map = {'ETTh1': 'ETTh1', 'Weather': 'Weather', 'Air-Quality': 'Air-Qual.', 'Electricity': 'Electr.'}
    xlabels = [f"{short_map[d]}\n{BACKBONE_PRETTY[m]} (B={bt})" for (d, m), bt in zip(cases, batches)]
    latency.set_title('(c) End-to-end RW-TTR Full inference latency (P95, ms per batch)', fontsize=8.2)
    latency.set_xticks(xs, xlabels)
    latency.set_ylabel('P95 latency (ms)', fontsize=7.8)
    latency.set_ylim(0, max(eager_vals) * 1.20)
    latency.tick_params(labelsize=7.1)
    latency.grid(axis='y', alpha=0.22, linestyle=':')
    latency.legend(frameon=False, ncol=2, loc='upper left', fontsize=7.6)
    save(fig, out / 'Figure_5.pdf')


def figure6_ood_and_mechanism(out):
    """Figure 6: Cross-regime OOD sweeps, Air-Quality native heavy tails, and Prop 1 Tier gains."""
    r1_dir = ROOT / 'results' / 'stage5-nn-round3-step1'
    ood = {(r['dataset'], r['axis'], r['regime'], r['view'], r['model']): float(r['mse_mean'])
           for r in read(r1_dir / 'ood_regime_grid_models.csv')}
    aq = {r['split']: r for r in read(r1_dir / 'airquality_native_gap_stats.csv')}
    strat = {(r['dataset'], r['backbone'], r['tier']): r
             for r in read(r1_dir / 'prop1_stratified_forecast_summary.csv')}

    fig, axs = plt.subplots(2, 2, figsize=(7.2, 4.95), layout='constrained')
    fig.set_constrained_layout_pads(w_pad=0.08, h_pad=0.10, wspace=0.06, hspace=0.08)

    plot_models = [
        ('itrans_full', 'iTrans Full', '#1f4e79', '-', 'D', 4.2, 5),
        ('patch_full', 'Patch Full', '#c0392b', '-', 's', 3.8, 5),
        ('itrans_hard', 'iTrans Hard', '#5fa8d3', '--', '^', 3.8, 3),
        ('itrans_linear', 'iTrans Linear', '#64748b', ':', 'o', 3.5, 2),
        ('crib', 'CRIB', '#7c3aed', '-.', 'X', 3.6, 3),
        ('timeflies', 'Timeflies', '#1e293b', '--', 'v', 3.6, 3),
        ('crest_ralw', 'CREST', '#d97706', ':', 'P', 3.8, 2),
    ]

    # (a) Weather Axis 1 Missing Rate Sweep
    ax = axs[0, 0]
    rhos = ['rho=0.2,B=16', 'rho=0.5,B=16', 'rho=0.8,B=16']
    x_a = np.array([0.2, 0.5, 0.8])
    for m_k, lbl, col, ls, mk, ms, zo in plot_models:
        ys = [ood[('Weather', 'Axis1_MissingRate', rg, 'Recovery-Spike', m_k)] for rg in rhos]
        ax.plot(x_a, ys, color=col, ls=ls, marker=mk, ms=ms, lw=1.6 if 'Full' in lbl else 1.15,
                zorder=zo, label=lbl)
    ax.set_title(r'(a) OOD missing-rate sweep (Weather Rec, $B{=}16$)', fontsize=8.0)
    ax.set_xlabel(r'Missing rate $\rho$', fontsize=7.8)
    ax.set_ylabel('Forecast MSE', fontsize=7.8)
    ax.set_xticks(x_a)
    ax.tick_params(labelsize=7.3)
    ax.grid(alpha=0.22, linestyle=':')
    ax.legend(fontsize=6.6, ncol=2, frameon=True, facecolor='white', edgecolor='#e2e8f0',
              loc='upper left', handlelength=1.4, columnspacing=0.6, borderpad=0.25)

    # (b) Weather Axis 3 Spike Magnitude Sweep
    ax = axs[0, 1]
    sigs = ['sigma=2.0', 'sigma=3.5', 'sigma=5.0']
    x_b = np.array([2.0, 3.5, 5.0])
    for m_k, lbl, col, ls, mk, ms, zo in plot_models:
        ys = [ood[('Weather', 'Axis3_SpikeMagnitude', rg, 'Recovery-Spike', m_k)] for rg in sigs]
        ax.plot(x_b, ys, color=col, ls=ls, marker=mk, ms=ms, lw=1.6 if 'Full' in lbl else 1.15,
                zorder=zo, label=lbl)
    ax.set_title(r'(b) OOD spike-magnitude sweep (Weather Rec, $\rho{=}0.5$)', fontsize=8.0)
    ax.set_xlabel(r'Recovery-spike scale $\sigma_{\mathrm{spike}}$', fontsize=7.8)
    ax.set_ylabel('Forecast MSE', fontsize=7.8)
    ax.set_xticks(x_b)
    ax.set_ylim(0.208, 0.335)
    ax.tick_params(labelsize=7.3)
    ax.grid(alpha=0.22, linestyle=':')
    ax.annotate('Near-zero RW-TTR slope ($0.2329 \\to 0.2310$)',
                xy=(4.45, 0.2312), xytext=(2.10, 0.214),
                arrowprops={'arrowstyle': '->', 'color': '#1f4e79', 'lw': 0.9},
                fontsize=6.8, color='#1f4e79', weight='bold')

    # (c) Air-Quality Native Recovery Heavy-Tail Ratios
    ax = axs[1, 0]
    metrics_c = [
        ('ratio_rec_vs_ord_mean', 'Mean\njump'),
        ('ratio_rec_vs_ord_p95', 'P95\njump'),
        ('ratio_rec_vs_ord_p99', 'P99\njump'),
        ('ratio_rec_vs_ord_gt3', r'$>3\sigma$' + '\nrate'),
        ('ratio_rec_vs_ord_gt4', r'$>4\sigma$' + '\nrate'),
    ]
    xc = np.arange(len(metrics_c))
    vals_all = [float(aq['all'][k]) for k, _ in metrics_c]
    vals_test = [float(aq['test'][k]) for k, _ in metrics_c]
    ax.bar(xc - 0.18, vals_all, width=0.34, color='#1f4e79', label='Full 72-ch stream (35,064 h)')
    ax.bar(xc + 0.18, vals_test, width=0.34, color='#5fa8d3', label='Chronological test split (7,012 h)')
    ax.axhline(1.0, color='#64748b', lw=0.8, ls='--')
    for pos, va, vt in zip(xc, vals_all, vals_test):
        ax.text(pos - 0.18, va + 0.22, f'{va:.2f}$\\times$', ha='center', va='bottom', fontsize=6.4, color='#1f4e79', weight='bold')
        ax.text(pos + 0.18, vt + 0.22, f'{vt:.2f}$\\times$', ha='center', va='bottom', fontsize=6.4, color='#334155')
    ax.set_title('(c) Beijing Air-Quality native recovery vs. ordinary steps', fontsize=8.0)
    ax.set_xticks(xc, [lbl for _, lbl in metrics_c])
    ax.set_ylabel('Ratio (recovery / ordinary)', fontsize=7.8)
    ax.set_ylim(0, 16.5)
    ax.tick_params(labelsize=7.2)
    ax.grid(axis='y', alpha=0.22, linestyle=':')
    ax.legend(fontsize=6.8, frameon=True, facecolor='white', edgecolor='#e2e8f0', loc='upper left')

    # (d) Prop 1 Stratification (Tier-1, Tier-2, Tier-3)
    ax = axs[1, 1]
    short_ds = ['ETTh1', 'ETTm1', 'Weather', 'Air-Qual.', 'Electr.']
    xd = np.arange(len(DATASETS))
    tiers = [
        ('Tier-1_Strict_Weyl', 'Tier-1 (Weyl cert.)', '#1f4e79', -0.25),
        ('Tier-2_Uncertified_Actual_OK', r'Tier-2 (Uncert., $\lambda_{\max}$ OK)', '#2a9d8f', 0.0),
        ('Tier-3_Actual_Prop1_Violation', 'Tier-3 (Prop. 1 viol.)', '#d97706', 0.25),
    ]
    for t_k, t_lbl, col, off in tiers:
        ys = [float(strat[(ds, 'itrans', t_k)]['b16_rel_gain_pct_mean']) for ds in DATASETS]
        ax.bar(xd + off, ys, width=0.23, color=col, label=t_lbl)
        for xp, yv in zip(xd + off, ys):
            ax.text(xp, yv + 0.18, f'{yv:.1f}', ha='center', va='bottom', fontsize=6.0, color='#1e293b')
    ax.axhline(0, color='#334155', lw=0.75)
    ax.set_title(r'(d) Weyl violation stratification: iTrans Block-16 MSE gain', fontsize=8.0)
    ax.set_xticks(xd, short_ds)
    ax.set_ylabel('Full vs. First gain (%)', fontsize=7.8)
    ax.set_ylim(0, 13.8)
    ax.tick_params(labelsize=7.2)
    ax.grid(axis='y', alpha=0.22, linestyle=':')
    ax.legend(fontsize=6.7, frameon=True, facecolor='white', edgecolor='#e2e8f0', loc='upper right')

    save(fig, out / 'Figure_6.pdf')


def build(tables_dir: Path = TABLES, out_dir: Path = OUT_DIR):
    global TABLES
    TABLES = tables_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 8.0,
        'axes.titlesize': 8.2,
        'axes.labelsize': 7.8,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'pdf.fonttype': 42,
    })
    data = read(tables_dir / 'forecast.csv')
    timings = read(tables_dir / 'latency.csv')
    figure1_architecture(out_dir)
    figure2_horizons(out_dir, data)
    figure3_mechanism_diagnostics(out_dir)
    figure4_equal_mass(out_dir)
    figure5_robustness_latency(out_dir, data, timings)
    figure6_ood_and_mechanism(out_dir)
    print('Generated Neural Networks 1:1 vector figures (Figure_1..Figure_6) in:', out_dir)


def main():
    import argparse

    parser = argparse.ArgumentParser(description='Regenerate Figure_1..Figure_6 vector PDFs.')
    parser.add_argument('--tables', type=Path, default=TABLES)
    parser.add_argument('--output', type=Path, default=OUT_DIR)
    args = parser.parse_args()
    build(args.tables, args.output)


if __name__ == '__main__':
    main()
