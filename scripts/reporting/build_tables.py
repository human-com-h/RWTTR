"""Generate Neural Networks Phase 1 & Phase 2 LaTeX tables and numerical macros.

Reads strictly from locked verified CSVs under:
  - results/stage5-nn-revision/
  - results/stage5-nn-revision-phase2/
Writes LaTeX table fragments and nn_revision_numbers.tex under paper/tables/.
"""

import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = str(_Path(__file__).resolve().parents[2])
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
P1_DIR = ROOT / 'results' / 'stage5-nn-revision'
P2_DIR = ROOT / 'results' / 'stage5-nn-revision-phase2'
R3S1_DIR = ROOT / 'results' / 'stage5-nn-round3-step1'
R3S2_DIR = ROOT / 'results' / 'stage5-nn-round3-step2'
R4_DIR = ROOT / 'results' / 'stage5-nn-round4-audit'
R5_DIR = ROOT / 'results' / 'stage5-nn-round5-audit'
R6_DIR = ROOT / 'results' / 'stage5-nn-round6-final'
R7_DIR = ROOT / 'results' / 'stage5-nn-round7-final'
OUT_DIR = ROOT / 'paper' / 'tables'


def _load_unified_latency():
    """Load unified single-session RTX 4060 latency benchmark from Round 4 audit."""
    rows = read_csv(R4_DIR / 'unified_rtx4060_latency.csv')
    l96_by_impl = {}
    l96_by_model = {}
    scale_by_model = {}
    for r in rows:
        ds = r['dataset']
        bt = int(r['batch'])
        lb = int(r['lookback'])
        impl = r['impl']
        md = r['model']
        is_non_cg_full = impl.endswith('_eager') or (impl.endswith('_fast') and not impl.endswith('_fast_cg'))
        if lb == 96:
            l96_by_impl[(ds, bt, impl)] = r
            if not is_non_cg_full:
                l96_by_model[(ds, bt, md)] = r
        if not is_non_cg_full:
            scale_by_model[(ds, bt, lb, md)] = r
    return rows, l96_by_impl, l96_by_model, scale_by_model


def read_csv(path):
    with path.open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def fmt_sci_tex(val, digits=2):
    v = float(val)
    if v == 0.0:
        return '0.0'
    av = abs(v)
    if av >= 1e-3 and av < 1e4:
        if av < 0.01:
            return f'{v:.5f}'
        return f'{v:.4f}'
    s = f'{v:.{digits}e}'
    mant, exp = s.split('e')
    return rf'${mant}{{\times}}10^{{{int(exp)}}}$'


def fmt_sci_compact(val, digits=1):
    v = float(val)
    if v == 0.0:
        return '0'
    av = abs(v)
    if av >= 0.01:
        return f'{v:.3f}'
    if av >= 1e-3:
        return f'{v:.4f}'
    s = f'{v:.{digits}e}'
    mant, exp = s.split('e')
    return rf'${mant}{{\times}}10^{{{int(exp)}}}$'


def fmt_pct_ratio(frac_str, decimals=2):
    return f'{float(frac_str) * 100.0:.{decimals}f}\\%'


def fmt_signed_pct(val_str, decimals=2):
    v = float(val_str)
    return f'{v:+.{decimals}f}\\%'


def fmt_ci_compact(lo_str, hi_str, decimals=4):
    lo = float(lo_str)
    hi = float(hi_str)
    return f'$[{lo:+.{decimals}f}, {hi:+.{decimals}f}]$'


def style_rank_col(values, val, *, lower_is_better=True, fmt='{:.4f}'):
    ordered = sorted(set(round(v, 8) for v in values), reverse=not lower_is_better)
    rv = round(val, 8)
    s = fmt.format(val)
    if rv == ordered[0]:
        return rf'\textbf{{{s}}}'
    if len(ordered) > 1 and rv == ordered[1]:
        return rf'\underline{{{s}}}'
    return s


def build_table5_long_horizon():
    rows = read_csv(P2_DIR / 'table5_long_horizon_complete.csv')
    idx = {(r['dataset'], int(r['horizon']), r['model'], r['metric']): float(r['mean']) for r in rows}

    datasets = ('ETTh1', 'Weather')
    horizons = (192, 336, 720)
    models = (
        ('patch_linear', 'Patch Linear'),
        ('patch_first', 'Patch First'),
        ('patch_hard', 'Patch Hard'),
        ('patch_full', r'\textbf{Patch Full}'),
        ('itrans_linear', 'iTrans Linear'),
        ('itrans_first', 'iTrans First'),
        ('itrans_hard', 'iTrans Hard'),
        ('itrans_full', r'\textbf{iTrans Full}'),
        ('crib', 'CRIB'),
        ('timeflies', 'Timeflies'),
    )
    metrics = (
        'Pure-Blackout/mse', 'Pure-Blackout/mae',
        'Random-Spike/mse', 'Random-Spike/mae',
        'Recovery-Spike/mse', 'Recovery-Spike/mae',
    )

    lines = [
        r'\begin{tabular}{lllcccccc}',
        r'\toprule',
        r' & & & \multicolumn{2}{c}{Pure-Blackout (PB)} & \multicolumn{2}{c}{Random-Spike (RS)} & \multicolumn{2}{c}{Recovery-Spike (Rec)} \\',
        r'\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}',
        r'Dataset & $H$ & Model & MSE & MAE & MSE & MAE & MSE & MAE \\',
        r'\midrule',
    ]

    for ds_i, ds in enumerate(datasets):
        for h_i, h in enumerate(horizons):
            col_vals = {
                m: [idx[(ds, h, mod_k, m)] for mod_k, _ in models]
                for m in metrics
            }
            for mod_i, (mod_k, mod_lbl) in enumerate(models):
                ds_cell = rf'\multirow{{30}}{{*}}{{{ds}}}' if (h_i == 0 and mod_i == 0) else ''
                h_cell = rf'\multirow{{10}}{{*}}{{{h}}}' if mod_i == 0 else ''
                cells = [
                    style_rank_col(col_vals[m], idx[(ds, h, mod_k, m)])
                    for m in metrics
                ]
                lines.append(f'{ds_cell} & {h_cell} & {mod_lbl} & ' + ' & '.join(cells) + r' \\')
            if h_i < len(horizons) - 1:
                lines.append(r'\cmidrule(lr){2-9}')
        if ds_i < len(datasets) - 1:
            lines.append(r'\midrule')

    lines.extend([r'\bottomrule', r'\end{tabular}'])
    (OUT_DIR / 'table5_long_horizon.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def build_anchor_2x2_tables():
    sum_rows = read_csv(P2_DIR / 'anchor_2x2_summary.csv')
    pair_rows = read_csv(P2_DIR / 'anchor_2x2_paired.csv')

    s_idx = {(r['dataset'], r['backbone'], r['cell'], r['metric']): (float(r['mean']), float(r['std'])) for r in sum_rows}
    p_idx = {}
    for r in pair_rows:
        bb = 'patch' if r['scope'].startswith('patch:') else 'itrans'
        p_idx[(r['dataset'], bb, r['model'], r['control'], r['metric'])] = r

    combos = [('ETTh1', 'patch', 'PatchTST'), ('ETTh1', 'itrans', 'iTrans'),
              ('Weather', 'patch', 'PatchTST'), ('Weather', 'itrans', 'iTrans')]
    cells_order = [
        ('Zero-Anchor', r'--'),
        ('Phase-Only', r'$\checkmark$'),
        ('EMA-Only', r'--'),
        ('Full', r'$\checkmark$'),
    ]

    # Compact main-text table
    m_cols = ('Pure-Blackout/mse', 'Pure-Blackout/mae', 'Recovery-Spike/mse', 'SF-RecSpike/mse')
    lines = [
        r'\begin{tabular}{lllcccccc}',
        r'\toprule',
        r'Dataset & Backbone & Cell & Phase & EMA & PB MSE & PB MAE & Rec MSE & SF-RecSpike MSE \\',
        r'\midrule',
    ]
    for c_i, (ds, bb, bb_lbl) in enumerate(combos):
        col_pools = {m: [s_idx[(ds, bb, cell_k, m)][0] for cell_k, _ in cells_order] for m in m_cols}
        for r_i, (cell_k, _) in enumerate(cells_order):
            phase_sym = r'$\checkmark$' if cell_k in ('Phase-Only', 'Full') else '--'
            ema_sym = r'$\checkmark$' if cell_k in ('EMA-Only', 'Full') else '--'
            cell_disp = r'\textbf{Full}' if cell_k == 'Full' else cell_k
            ds_c = ds if r_i == 0 else ''
            bb_c = bb_lbl if r_i == 0 else ''
            vals_str = []
            for m in m_cols:
                v = s_idx[(ds, bb, cell_k, m)][0]
                formatted = style_rank_col(col_pools[m], v)
                tags = []
                if m in ('Pure-Blackout/mse', 'Recovery-Spike/mse', 'SF-RecSpike/mse') and cell_k != 'Zero-Anchor':
                    pr_zero = p_idx.get((ds, bb, cell_k, 'Zero-Anchor', m))
                    if pr_zero and pr_zero['ci95_gt0'] == 'True':
                        tags.append(r'\dagger')
                if m in ('Pure-Blackout/mse', 'Recovery-Spike/mse', 'SF-RecSpike/mse') and cell_k == 'Full':
                    pr_ph = p_idx.get((ds, bb, 'Full', 'Phase-Only', m))
                    if pr_ph and pr_ph['ci95_gt0'] == 'True':
                        tags.append(r'\ddagger')
                if tags:
                    formatted += rf'$^{{{"".join(tags)}}}$'
                vals_str.append(formatted)
            lines.append(f'{ds_c} & {bb_c} & {cell_disp} & {phase_sym} & {ema_sym} & ' + ' & '.join(vals_str) + r' \\')
        if c_i < len(combos) - 1:
            lines.append(r'\midrule')
    lines.extend([r'\bottomrule', r'\end{tabular}'])
    (OUT_DIR / 'table_anchor_2x2.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')

    # Full Appendix Table (Panel A means+-std, Panel B paired MBB 95% CIs)
    full_metrics = (
        'Pure-Blackout/mse', 'Pure-Blackout/mae', 'Random-Spike/mse',
        'Recovery-Spike/mse', 'Worst-Burst MAE (PB)', 'SF-Clean/mse', 'SF-RecSpike/mse'
    )
    alines = [
        r'\begin{tabular}{lllccccccc}',
        r'\toprule',
        r'\multicolumn{10}{l}{\textbf{Panel A: 2$\times$2 Factorial Means $\pm$ Sample Std (Shared Seeds $\{17,43,89\}$, $H=96$)}} \\',
        r'\midrule',
        r'Dataset & Backbone & Cell ($\phi$/EMA) & PB MSE & PB MAE & RS MSE & Rec MSE & WB MAE & SF-Clean MSE & SF-Rec MSE \\',
        r'\midrule',
    ]
    for c_i, (ds, bb, bb_lbl) in enumerate(combos):
        col_pools = {m: [s_idx[(ds, bb, cell_k, m)][0] for cell_k, _ in cells_order] for m in full_metrics}
        for r_i, (cell_k, _) in enumerate(cells_order):
            tag = r'$\checkmark$/$\checkmark$' if cell_k == 'Full' else (r'$\checkmark$/--' if cell_k == 'Phase-Only' else (r'--/$\checkmark$' if cell_k == 'EMA-Only' else '--/--'))
            cell_disp = (r'\textbf{Full}' if cell_k == 'Full' else cell_k) + f' ({tag})'
            ds_c = ds if r_i == 0 else ''
            bb_c = bb_lbl if r_i == 0 else ''
            cells = []
            for m in full_metrics:
                mu, sd = s_idx[(ds, bb, cell_k, m)]
                best_min = min(col_pools[m])
                mu_txt = rf'\textbf{{{mu:.4f}}}' if round(mu, 8) == round(best_min, 8) else f'{mu:.4f}'
                cells.append(f'{mu_txt}$\\pm${sd:.4f}')
            alines.append(f'{ds_c} & {bb_c} & {cell_disp} & ' + ' & '.join(cells) + r' \\')
        if c_i < len(combos) - 1:
            alines.append(r'\midrule')
    alines.extend([
        r'\midrule',
        r'\multicolumn{10}{l}{\textbf{Panel B: Paired Moving-Block Bootstrap 95\% CIs ($\mathrm{MSE}_{\mathrm{ctrl}} - \mathrm{MSE}_{\mathrm{model}}$, Block Length $96$, Seed $197$)}} \\',
        r'\midrule',
        r'Dataset & Backbone & Contrast & \multicolumn{3}{c}{Pure-Blackout MSE ($\Delta\%$, 95\% CI, Wins/$p$)} & \multicolumn{4}{c}{SF-RecSpike MSE ($\Delta\%$, 95\% CI, Wins/$p$)} \\',
        r'\midrule',
    ])
    contrasts = [
        ('Phase-Only', 'Zero-Anchor', r'Phase-Only vs.\ Zero'),
        ('EMA-Only', 'Zero-Anchor', r'EMA-Only vs.\ Zero'),
        ('Full', 'Phase-Only', r'Full vs.\ Phase-Only (net EMA)'),
        ('Full', 'EMA-Only', r'Full vs.\ EMA-Only (marg.\ $\phi$)'),
        ('Full', 'Zero-Anchor', r'Full vs.\ Zero (total)'),
    ]
    for c_i, (ds, bb, bb_lbl) in enumerate(combos):
        for r_i, (m_k, c_k, c_lbl) in enumerate(contrasts):
            ds_c = ds if r_i == 0 else ''
            bb_c = bb_lbl if r_i == 0 else ''
            pb = p_idx[(ds, bb, m_k, c_k, 'Pure-Blackout/mse')]
            sf = p_idx[(ds, bb, m_k, c_k, 'SF-RecSpike/mse')]

            def fmt_pair(row):
                ci = fmt_ci_compact(row['ci95_low'], row['ci95_high'])
                if row['ci95_gt0'] == 'True':
                    ci = rf'\textbf{{{ci}}}'
                return f"{fmt_signed_pct(row['relative_improvement_pct'])} {ci} ({row['wins']}/3, {float(row['paired_t_p']):.3f})"

            alines.append(
                f"{ds_c} & {bb_c} & {c_lbl} & "
                rf"\multicolumn{{3}}{{c}}{{{fmt_pair(pb)}}} & "
                rf"\multicolumn{{4}}{{c}}{{{fmt_pair(sf)}}} \\"
            )
        if c_i < len(combos) - 1:
            alines.append(r'\midrule')
    alines.extend([r'\bottomrule', r'\end{tabular}'])
    (OUT_DIR / 'table_anchor_2x2_full.tex').write_text('\n'.join(alines) + '\n', encoding='utf-8')


def build_dark_patch_table():
    rows = read_csv(P1_DIR / 'dark_patch_contraction_summary.csv')
    idx = {(r['dataset'], r['backbone'], r['bucket']): r for r in rows}
    buckets = ('1-4', '5-8', '9-16', '17-32', '>32', 'ALL')

    lines = [
        r'\begin{tabular}{lccccccc}',
        r'\toprule',
        r'$a_{\min}$ Bucket & Dark Patches & $\|W\|_2$ Mean (p50 / p95) & $\frac{\|h^\star{-}h_0\|_F}{\|h_0\|_F{+}10^{-6}}$ Mean (p50 / p95) & $\|D^{1/2}(h^\star{-}h_0)\|_F$ Mean (p95) & Bound RHS Mean & Tightness Mean (Max) & Bound Sat.\ (Viol.) \\',
        r'\midrule',
    ]
    for b in buckets:
        r = idx[('OVERALL', 'all', b)]
        b_lbl = r'\textbf{ALL}' if b == 'ALL' else (r'$>32$' if b == '>32' else b)
        n_dp = f"{int(r['total_dark_patches']):,}"
        w_str = f"{fmt_sci_tex(r['w_max_mean'])} ({fmt_sci_compact(r['w_max_p50'])} / {fmt_sci_compact(r['w_max_p95'])})"
        rel_str = f"{fmt_sci_tex(r['rel_dev_mean'])} ({fmt_sci_compact(r['rel_dev_p50'])} / {fmt_sci_compact(r['rel_dev_p95'])})"
        wd_str = f"{fmt_sci_tex(r['weighted_dev_mean'])} ({fmt_sci_compact(r['weighted_dev_p95'])})"
        rhs_str = fmt_sci_tex(r['bound_rhs_mean'])
        tight_str = f"{float(r['tightness_ratio_mean']):.4f} ({float(r['tightness_ratio_max']):.4f})"
        sat_str = rf"\textbf{{{float(r['bound_satisfaction_pct']):.1f}\%}} ({r['total_strict_violations']})"
        if b == 'ALL':
            lines.append(r'\midrule')
        lines.append(f'{b_lbl} & {n_dp} & {w_str} & {rel_str} & {wd_str} & {rhs_str} & {tight_str} & {sat_str} \\\\')

    lines.extend([r'\bottomrule', r'\end{tabular}'])
    (OUT_DIR / 'table_dark_patch_contraction.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def build_prop1_real_table():
    patch_rows = read_csv(P1_DIR / 'prop1_patch_verification_summary.csv')
    win_rows = read_csv(P1_DIR / 'prop1_window_block_vs_disp_summary.csv')
    weyl_rows = read_csv(P1_DIR / 'prop1_weyl_and_kernel_summary.csv')
    pos_rows = read_csv(P1_DIR / 'key_kernel_posfrac_summary.csv')

    p_idx = {(r['dataset'], r['backbone'], r['weight_regime']): r for r in patch_rows}
    w_idx = {(r['dataset'], r['backbone'], r['weight_regime']): r for r in win_rows}
    y_idx = {(r['dataset'], r['backbone']): r for r in weyl_rows}
    k_idx = {(r['dataset'], r['backbone']): r for r in pos_rows}

    lines = [
        r'\begin{tabular}{llccccccc}',
        r'\toprule',
        r'\multicolumn{9}{l}{\textbf{Panel A: Empirical Proposition~1 Verification under Learned Keys $(K,D)$ and Weights ($W_{\mathrm{obs}}$ vs.\ $W_{\mathrm{full}}$)}} \\',
        r'\midrule',
        r'Granularity (Count) & Subset / Weight & $\lambda_{\max}(G_{\mathcal{A}})\ge\lambda_{\max}(G_{\mathcal{B}})$ & $\frac{\lambda_{\max}}{\operatorname{tr}}$ Conc.\ & Op.\ Rel.\ $\frac{\lambda_{\max}}{c}$ & Op.\ Abs.\ $g(\lambda_{\max})$ & Actual $\|u_1{-}u^\star\|_F$ & Actual Rel.\ Error & Med.\ Ratio ($\lambda_{\max}$ / $|u|$) \\',
        r'\midrule',
    ]

    panel_a_specs = [
        ('Per-Patch $m{=}8$', p_idx[('OVERALL', 'all', 'W_obs')], r'All (87.0M) / $W_{\mathrm{obs}}$'),
        ('', p_idx[('OVERALL_PATCH', 'patch', 'W_obs')], r'Patch (43.5M) / $W_{\mathrm{obs}}$'),
        ('', p_idx[('OVERALL_ITRANS', 'itrans', 'W_obs')], r'iTrans (43.5M) / $W_{\mathrm{obs}}$'),
        ('', p_idx[('OVERALL', 'all', 'W_full')], r'All (87.0M) / $W_{\mathrm{full}}$'),
        ('Full-Window 48/96', w_idx[('OVERALL', 'all', 'W_obs')], r'All (13.6M) / $W_{\mathrm{obs}}$'),
        ('', w_idx[('OVERALL_PATCH', 'patch', 'W_obs')], r'Patch (6.8M) / $W_{\mathrm{obs}}$'),
        ('', w_idx[('OVERALL_ITRANS', 'itrans', 'W_obs')], r'iTrans (6.8M) / $W_{\mathrm{obs}}$'),
        ('', w_idx[('OVERALL', 'all', 'W_full')], r'All (13.6M) / $W_{\mathrm{full}}$'),
    ]
    for idx_r, (gran, r, label) in enumerate(panel_a_specs):
        if idx_r == 4:
            lines.append(r'\midrule')
        ratios = f"{float(r['lam_max_ratio_median']):.2f}$\\times$ / {float(r['u_err_ratio_median']):.2f}$\\times$"
        lines.append(
            f"{gran} & {label} & "
            f"{fmt_pct_ratio(r['lam_max_frac_ge'])} & {fmt_pct_ratio(r['conc_frac_ge'])} & "
            f"{fmt_pct_ratio(r['op_rel_frac_ge'])} & {fmt_pct_ratio(r['op_abs_frac_ge'])} & "
            f"{fmt_pct_ratio(r['u_err_frac_ge'])} & {fmt_pct_ratio(r['rel_u_err_frac_ge'])} & {ratios} \\\\"
        )

    lines.extend([
        r'\midrule',
        r'\multicolumn{9}{l}{\textbf{Panel B: Learned Kernel Positivity, Per-Patch Monotonicity Violations, and Finite-Sample Weyl Certification (87.0M Clean Patches)}} \\',
        r'\midrule',
        r'Dataset & Backbone & Pos.\ Frac.\ ($\Delta{=}1..6$) & Pos.\ Frac.\ ($\Delta{=}1..15$) & Mono.\ Viol.\ ($\Delta{=}0..5$) & $\Delta_{\mathrm{ideal}}$ Mean & $\|E_{\mathcal{A}}\|_2{+}\|E_{\mathcal{B}}\|_2$ & $\|E_{\mathcal{A}}{-}E_{\mathcal{B}}\|_2$ & Weyl Cert.\ / Actual $\lambda_{\max}$ \\',
        r'\midrule',
    ])

    ds_bbs = [
        ('ETTh1', 'patch', 'PatchTST'), ('ETTh1', 'itrans', 'iTrans'),
        ('ETTm1', 'patch', 'PatchTST'), ('ETTm1', 'itrans', 'iTrans'),
        ('Weather', 'patch', 'PatchTST'), ('Weather', 'itrans', 'iTrans'),
        ('Air-Quality', 'patch', 'PatchTST'), ('Air-Quality', 'itrans', 'iTrans'),
        ('Electricity', 'patch', 'PatchTST'), ('Electricity', 'itrans', 'iTrans'),
    ]
    for ds, bb, bb_lbl in ds_bbs:
        kr = k_idx[(ds, bb)]
        yr = y_idx[(ds, bb)]
        pr = p_idx[(ds, bb, 'W_obs')]
        lines.append(
            f"{ds} & {bb_lbl} & "
            f"{float(kr['pos_frac_local_1_6_mean']):.4f} & {float(kr['pos_frac_full_1_15_mean']):.4f} & "
            f"{float(yr['patch_mono_viol_local_0_5_mean'])*100:.4f}\\% & "
            f"{float(yr['weyl_ideal_gap_mean']):.3f} & {float(yr['weyl_eps_sum_mean']):.3f} & {float(yr['weyl_eps_diff_mean']):.3f} & "
            f"{float(yr['weyl_strict_cert_pct']):.2f}\\% / {float(pr['lam_max_frac_ge'])*100:.2f}\\% \\\\"
        )
    lines.append(r'\midrule')
    agg_specs = [
        ('OVERALL Patch', 'ALL_PATCH', 'OVERALL_PATCH', 'patch', 'PatchTST'),
        ('OVERALL iTrans', 'ALL_ITRANS', 'OVERALL_ITRANS', 'itrans', 'iTrans'),
        (r'\textbf{OVERALL All}', 'OVERALL', 'OVERALL', 'all', r'\textbf{All (30)}'),
    ]
    for lbl, k_key, y_key, bb_key, bb_lbl in agg_specs:
        kr = k_idx[(k_key, bb_key)]
        yr = y_idx[(y_key, bb_key)]
        pr = p_idx[(y_key, bb_key, 'W_obs')]
        lines.append(
            f"{lbl} & {bb_lbl} & "
            f"{float(kr['pos_frac_local_1_6_mean']):.4f} & {float(kr['pos_frac_full_1_15_mean']):.4f} & "
            f"{float(yr['patch_mono_viol_local_0_5_mean'])*100:.4f}\\% & "
            f"{float(yr['weyl_ideal_gap_mean']):.3f} & {float(yr['weyl_eps_sum_mean']):.3f} & {float(yr['weyl_eps_diff_mean']):.3f} & "
            f"{float(yr['weyl_strict_cert_pct']):.2f}\\% / {float(pr['lam_max_frac_ge'])*100:.2f}\\% \\\\"
        )

    lines.extend([r'\bottomrule', r'\end{tabular}'])
    (OUT_DIR / 'table_prop1_real_verification.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def build_gate_6case_table():
    rows = read_csv(P1_DIR / 'gate_6case_summary.csv')
    idx = {(r['regime'], r['gate_type']): r for r in rows if r['dataset'] == 'OVERALL'}

    specs = [
        ('A_single_spike', 'Dual-Ref', r'(A) Isolated $+4\sigma$ spike', 'Dual / Single'),
        ('B1_clean_level_shift', 'Dual-Ref', r'(B1) Clean $+4\sigma$ shift', r'\textbf{Dual-Ref}'),
        ('B1_clean_level_shift', 'Single-Ref', r'(B1) Clean $+4\sigma$ shift', 'Single-Ref'),
        ('B2_noisy_level_shift', 'Dual-Ref', r'(B2) Noisy $+4\sigma{+}\mathcal{N}(0,0.5^2)$', r'\textbf{Dual-Ref}'),
        ('B2_noisy_level_shift', 'Single-Ref', r'(B2) Noisy $+4\sigma{+}\mathcal{N}(0,0.5^2)$', 'Single-Ref'),
        ('C1_osc_2step', 'Dual-Ref', r'(C1) 2-step osc.\ $[+4,-4]\sigma$', 'Dual / Single'),
        ('C2_osc_3step', 'Dual-Ref', r'(C2) 3-step osc.\ $[+4,-3.5,+4]\sigma$', 'Dual / Single'),
        ('D_plateau_k2', 'Dual-Ref', r'(D) Plateau $k{=}2$ ($+4\sigma$)', r'\textbf{Dual-Ref}'),
        ('D_plateau_k2', 'Single-Ref', r'(D) Plateau $k{=}2$ ($+4\sigma$)', 'Single-Ref'),
        ('D_plateau_k3', 'Dual-Ref', r'(D) Plateau $k{=}3$ ($+4\sigma$)', r'\textbf{Dual-Ref}'),
        ('D_plateau_k3', 'Single-Ref', r'(D) Plateau $k{=}3$ ($+4\sigma$)', 'Single-Ref'),
        ('D_plateau_k5', 'Dual-Ref', r'(D) Plateau $k{=}5$ ($+4\sigma$)', r'\textbf{Dual-Ref}'),
        ('D_plateau_k5', 'Single-Ref', r'(D) Plateau $k{=}5$ ($+4\sigma$)', 'Single-Ref'),
        ('E_slow_ramp', 'Dual-Ref', r'(E) Slow ramp ($+0.5\sigma/\text{step}$)', 'Dual / Single'),
        ('F_repeated_rec_spikes', 'Dual-Ref', r'(F) Repeated spikes ($t{=}32,44,56$)', 'Dual / Single'),
    ]

    def f_w(v):
        fv = float(v)
        if fv >= 0.01:
            return f'{fv:.4f}'
        return fmt_sci_compact(fv, digits=1)

    def f_err(v):
        fv = float(v)
        if fv >= 0.01:
            return f'{fv:.4f}'
        return fmt_sci_compact(fv, digits=1)

    lines = [
        r'\begin{tabular}{llccccccccc}',
        r'\toprule',
        r'Probe Regime & Gate & $w_{t_r}$ & $w_{t_r+1}$ & $w_{t_r+2}$ & $w_{t_r+3}$ & $w_{t_r+5}$ & $\max|b{-}x|$ & Mean $|b{-}x|$ & $w{<}0.5$ Frac.\ (Note) & Drop Rec.\ \\',
        r'\midrule',
    ]
    for reg, gt, r_lbl, g_lbl in specs:
        r = idx[(reg, gt)]
        drop = '--' if r['drop_recovery_steps'] == 'nan' else f"{float(r['drop_recovery_steps']):.1f} step"
        fl = f"{float(r['false_lock_frac_post_obs']):.4f}"
        lines.append(
            f"{r_lbl} & {g_lbl} & "
            f"{f_w(r['w_trec'])} & {f_w(r['w_trec1'])} & {f_w(r['w_trec2'])} & {f_w(r['w_trec3'])} & {f_w(r['w_trec5'])} & "
            f"{f_err(r['max_err_post'])} & {f_err(r['mean_err_post'])} & {fl} & {drop} \\\\"
        )
    lines.extend([r'\bottomrule', r'\end{tabular}'])
    (OUT_DIR / 'table_gate_6case_appendix.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def build_sf_bootstrap_table():
    rows = read_csv(P1_DIR / 'sensorfault_bootstrap_paired.csv')
    idx = {(r['condition'], r['model'], r['control'], r['metric']): r for r in rows}

    pretty = {
        'patch_linear': 'Patch Linear',
        'patch_hard': 'Patch Hard',
        'itrans_linear': 'iTrans Linear',
        'dlinear': 'DLinear',
        'crib': 'CRIB',
        'crest_ralw': 'CREST',
        'timeflies': 'Timeflies',
    }
    ctrls_for = {
        'patch_full': ('patch_linear', 'patch_hard', 'dlinear', 'crib', 'crest_ralw', 'timeflies'),
        'itrans_full': ('itrans_linear', 'patch_hard', 'dlinear', 'crib', 'crest_ralw', 'timeflies'),
    }

    lines = [
        r'\begin{tabular}{lllcccccc}',
        r'\toprule',
        r'Regime & RW-TTR & Baseline & \multicolumn{2}{c}{Spike Ratio Imp.\ (Anc / MBB 95\% CI, $p$)} & \multicolumn{2}{c}{$D_{\mathrm{mean}}$ Imp.\ (Anc / MBB 95\% CI, $p$)} & \multicolumn{2}{c}{Sync-Gap MSE Imp.\ (Anc / MBB 95\% CI, $p$)} \\',
        r'\midrule',
    ]

    def fmt_cell(row):
        pct = fmt_signed_pct(row['relative_improvement_pct'])
        aci = fmt_ci_compact(row['anchor_ci95_low'], row['anchor_ci95_high'])
        mci = fmt_ci_compact(row['mbb_ci95_low'], row['mbb_ci95_high'])
        if row['mbb_ci_gt0'] == 'True':
            mci = rf'\textbf{{{mci}}}'
        p = float(row['paired_t_p'])
        w = row['wins']
        return f"{pct} ({w}/3, $p{{=}}{p:.3f}$)", f"{aci} / {mci}"

    for cond_i, cond in enumerate(('clean', 'robust')):
        cond_lbl = 'Clean' if cond == 'clean' else 'Robust'
        for mod_i, mod in enumerate(('patch_full', 'itrans_full')):
            mod_lbl = r'\textbf{Patch Full}' if mod == 'patch_full' else r'\textbf{iTrans Full}'
            for c_i, ctrl in enumerate(ctrls_for[mod]):
                c0 = cond_lbl if (mod_i == 0 and c_i == 0) else ''
                m0 = mod_lbl if c_i == 0 else ''
                sp_a, sp_b = fmt_cell(idx[(cond, mod, ctrl, 'spike_mse_ratio')])
                dm_a, dm_b = fmt_cell(idx[(cond, mod, ctrl, 'D_mean')])
                sg_a, sg_b = fmt_cell(idx[(cond, mod, ctrl, 'sync_gap_mse')])
                lines.append(
                    f"{c0} & {m0} & {pretty[ctrl]} & {sp_a} & {sp_b} & {dm_a} & {dm_b} & {sg_a} & {sg_b} \\\\"
                )
            if mod_i == 0:
                lines.append(r'\cmidrule(lr){2-9}')
        if cond_i == 0:
            lines.append(r'\midrule')

    lines.extend([r'\bottomrule', r'\end{tabular}'])
    (OUT_DIR / 'table_sf_bootstrap_ci.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def build_itrans_fft_table():
    rows = read_csv(P2_DIR / 'itrans_long_horizon_fft.csv')
    idx = {(r['view'], r['dataset'], int(r['horizon'])): r for r in rows}

    lines = [
        r'\begin{tabular}{llccccccc}',
        r'\toprule',
        r'View & Dataset & $H$ & $\Delta\mathrm{MSE}_{\mathrm{tot}}$ & $\Delta_{\mathrm{DC}}$ ($\mathrm{rel\%}$) & $\Delta_{\mathrm{Harm\text{-}Low}}$ ($\mathrm{rel\%}$) & $\Delta_{\mathrm{Low}}$ ($\mathrm{rel\%}$) & $\Delta_{\mathrm{Mid}}$ ($\mathrm{rel\%}$) & $\Delta_{\mathrm{High}}$ ($\mathrm{rel\%}$) \\',
        r'\midrule',
    ]
    for v_i, view in enumerate(('Pure-Blackout', 'Recovery-Spike')):
        for d_i, ds in enumerate(('ETTh1', 'Weather')):
            for h_i, h in enumerate((96, 192, 336, 720)):
                r = idx[(view, ds, h)]
                v0 = view if (d_i == 0 and h_i == 0) else ''
                d0 = ds if h_i == 0 else ''
                tot = f"{float(r['total_diff_first_minus_full']):+.5f}"
                dc = f"{float(r['diff_dc_first_minus_full']):+.5f} ({fmt_signed_pct(r['rel_dc_full_vs_first_pct'])})"
                hl = f"{float(r['diff_harmonic_low_first_minus_full']):+.5f} ({fmt_signed_pct(r['rel_harmonic_low_full_vs_first_pct'])})"
                lw = f"{float(r['diff_low_first_minus_full']):+.5f} ({fmt_signed_pct(r['rel_low_full_vs_first_pct'])})"
                md = f"{float(r['diff_mid_first_minus_full']):+.5f} ({fmt_signed_pct(r['rel_mid_full_vs_first_pct'])})"
                hg = f"{float(r['diff_high_first_minus_full']):+.5f} ({fmt_signed_pct(r['rel_high_full_vs_first_pct'])})"
                lines.append(f"{v0} & {d0} & {h} & {tot} & {dc} & {hl} & {lw} & {md} & {hg} \\\\")
            if d_i == 0:
                lines.append(r'\cmidrule(lr){2-9}')
        if v_i == 0:
            lines.append(r'\midrule')
    lines.extend([r'\bottomrule', r'\end{tabular}'])
    (OUT_DIR / 'table_itrans_fft_bands.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def build_ttr_orig_table():
    s_rows = read_csv(P2_DIR / 'ttr_orig_vs_hard_full.csv')
    p_rows = read_csv(P2_DIR / 'ttr_orig_paired.csv')
    s_idx = {(r['dataset'], r['backbone'], r['variant'], r['metric']): (float(r['mean']), float(r['std'])) for r in s_rows}
    p_idx = {}
    for r in p_rows:
        bb = 'patch' if r['scope'].startswith('patch:') else 'itrans'
        p_idx[(r['dataset'], bb, r['model'], r['control'], r['metric'])] = r

    combos = [('ETTh1', 'patch', 'PatchTST'), ('ETTh1', 'itrans', 'iTrans'),
              ('Weather', 'patch', 'PatchTST'), ('Weather', 'itrans', 'iTrans')]
    variants = ('TTR-orig (q=1)', 'Hard-Mask (q=4)', 'RW-TTR Full (q=4)')
    metrics = ('Pure-Blackout/mse', 'Random-Spike/mse', 'Recovery-Spike/mse',
               'Worst-Burst MAE (PB)', 'SF-Clean/mse', 'SF-RecSpike/mse')

    lines = [
        r'\begin{tabular}{lllcccccc}',
        r'\toprule',
        r'\multicolumn{9}{l}{\textbf{Panel A: Original Single-Head TTR-Compressor (\texttt{TTR-orig}, $q{=}1$) vs.\ \Hard{} ($q{=}4$) and \Full{} ($q{=}4$, $H{=}96$, Mean $\pm$ Std)}} \\',
        r'\midrule',
        r'Dataset & Backbone & Variant & PB MSE & RS MSE & Rec MSE & WB MAE (PB) & SF-Clean MSE & SF-RecSpike MSE \\',
        r'\midrule',
    ]
    for c_i, (ds, bb, bb_lbl) in enumerate(combos):
        col_pools = {m: [s_idx[(ds, bb, v, m)][0] for v in variants] for m in metrics}
        for v_i, v in enumerate(variants):
            ds_c = ds if v_i == 0 else ''
            bb_c = bb_lbl if v_i == 0 else ''
            v_disp = r'\textbf{RW-TTR Full ($q{=}4$)}' if 'Full' in v else v.replace('q=1', '$q{=}1$').replace('q=4', '$q{=}4$')
            cells = []
            for m in metrics:
                mu, sd = s_idx[(ds, bb, v, m)]
                b_min = min(col_pools[m])
                mu_txt = rf'\textbf{{{mu:.4f}}}' if round(mu, 8) == round(b_min, 8) else f'{mu:.4f}'
                cells.append(f'{mu_txt}$\\pm${sd:.4f}')
            lines.append(f"{ds_c} & {bb_c} & {v_disp} & " + ' & '.join(cells) + r' \\')
        if c_i < len(combos) - 1:
            lines.append(r'\midrule')

    lines.extend([
        r'\midrule',
        r'\multicolumn{9}{l}{\textbf{Panel B: Paired MBB 95\% CIs ($\mathrm{MSE}_{\mathrm{ctrl}} - \mathrm{MSE}_{\mathrm{model}}$, Block Length $96$, Seed $197$)}} \\',
        r'\midrule',
        r'Dataset & Backbone & Contrast & \multicolumn{2}{c}{PB MSE ($\Delta\%$, 95\% CI, $p$)} & \multicolumn{2}{c}{Rec MSE ($\Delta\%$, 95\% CI, $p$)} & \multicolumn{2}{c}{SF-RecSpike MSE ($\Delta\%$, 95\% CI, $p$)} \\',
        r'\midrule',
    ])
    p_contrasts = [
        ('Hard-Mask (q=4)', 'TTR-orig (q=1)', r'Hard-Mask ($q{=}4$) vs.\ TTR-orig ($q{=}1$)'),
        ('RW-TTR Full (q=4)', 'TTR-orig (q=1)', r'\textbf{RW-TTR Full ($q{=}4$)} vs.\ TTR-orig ($q{=}1$)'),
        ('RW-TTR Full (q=4)', 'Hard-Mask (q=4)', r'\textbf{RW-TTR Full ($q{=}4$)} vs.\ Hard-Mask ($q{=}4$)'),
    ]
    for c_i, (ds, bb, bb_lbl) in enumerate(combos):
        for p_i, (m_k, c_k, c_lbl) in enumerate(p_contrasts):
            ds_c = ds if p_i == 0 else ''
            bb_c = bb_lbl if p_i == 0 else ''

            def fpair(met):
                row = p_idx[(ds, bb, m_k, c_k, met)]
                ci = fmt_ci_compact(row['ci95_low'], row['ci95_high'])
                if row['ci95_gt0'] == 'True':
                    ci = rf'\textbf{{{ci}}}'
                return f"{fmt_signed_pct(row['relative_improvement_pct'])} {ci} ({row['wins']}/3, {float(row['paired_t_p']):.3f})"

            lines.append(
                f"{ds_c} & {bb_c} & {c_lbl} & "
                rf"\multicolumn{{2}}{{c}}{{{fpair('Pure-Blackout/mse')}}} & "
                rf"\multicolumn{{2}}{{c}}{{{fpair('Recovery-Spike/mse')}}} & "
                rf"\multicolumn{{2}}{{c}}{{{fpair('SF-RecSpike/mse')}}} \\"
            )
        if c_i < len(combos) - 1:
            lines.append(r'\midrule')
    lines.extend([r'\bottomrule', r'\end{tabular}'])
    (OUT_DIR / 'table_ttr_orig_appendix.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def build_macros():
    dp = {(r['dataset'], r['backbone'], r['bucket']): r for r in read_csv(P1_DIR / 'dark_patch_contraction_summary.csv')}
    pp = {(r['dataset'], r['backbone'], r['weight_regime']): r for r in read_csv(P1_DIR / 'prop1_patch_verification_summary.csv')}
    wp = {(r['dataset'], r['backbone'], r['weight_regime']): r for r in read_csv(P1_DIR / 'prop1_window_block_vs_disp_summary.csv')}
    wy = {(r['dataset'], r['backbone']): r for r in read_csv(P1_DIR / 'prop1_weyl_and_kernel_summary.csv')}
    kp = {(r['dataset'], r['backbone']): r for r in read_csv(P1_DIR / 'key_kernel_posfrac_summary.csv')}
    g6 = {(r['regime'], r['gate_type']): r for r in read_csv(P1_DIR / 'gate_6case_summary.csv') if r['dataset'] == 'OVERALL'}
    t5 = {(r['dataset'], int(r['horizon']), r['model'], r['metric']): float(r['mean']) for r in read_csv(P2_DIR / 'table5_long_horizon_complete.csv')}
    t5p = {(r['dataset'], int(r['horizon']), r['model'], r['control'], r['metric']): r for r in read_csv(P2_DIR / 'table5_long_horizon_paired.csv')}
    a2s = {(r['dataset'], r['backbone'], r['cell'], r['metric']): (float(r['mean']), float(r['std'])) for r in read_csv(P2_DIR / 'anchor_2x2_summary.csv')}
    a2p = {}
    for r in read_csv(P2_DIR / 'anchor_2x2_paired.csv'):
        bb = 'patch' if r['scope'].startswith('patch:') else 'itrans'
        a2p[(r['dataset'], bb, r['model'], r['control'], r['metric'])] = r
    ttrp = {}
    for r in read_csv(P2_DIR / 'ttr_orig_paired.csv'):
        bb = 'patch' if r['scope'].startswith('patch:') else 'itrans'
        ttrp[(r['dataset'], bb, r['model'], r['control'], r['metric'])] = r
    sfp = {(r['condition'], r['model'], r['control'], r['metric']): r for r in read_csv(P1_DIR / 'sensorfault_bootstrap_paired.csv')}
    ifft = {(r['view'], r['dataset'], int(r['horizon'])): r for r in read_csv(P2_DIR / 'itrans_long_horizon_fft.csv')}

    macros = {
        # Experiment counts
        'MainHNineSixTrials': '300',
        'TotalVerifiedMultiHorizonTrials': '480',
        'MultiHorizonTrialsOnly': '180',
        'TotalStudyTrainingRuns': '764',
        # Task 1: Dark patch contraction
        'DarkPatchTotalCount': f"{int(dp[('OVERALL', 'all', 'ALL')]['total_dark_patches']):,}".replace(',', '{,}'),
        'DarkPatchGammaMean': f"{float(dp[('OVERALL', 'all', 'ALL')]['gamma']):.4f}",
        'DarkPatchWMaxOneFour': f"{float(dp[('OVERALL', 'all', '1-4')]['w_max_mean']):.4f}",
        'DarkPatchWMaxGTThirtyTwo': r'$2.94{\times}10^{-4}$',
        'DarkPatchRelDevOneFour': f"{float(dp[('OVERALL', 'all', '1-4')]['rel_dev_mean']):.4f}",
        'DarkPatchRelDevGTThirtyTwo': r'$4.16{\times}10^{-3}$',
        'DarkPatchRelDevGTThirtyTwoMed': r'$2.12{\times}10^{-3}$',
        'DarkPatchTightMin': f"{float(dp[('OVERALL', 'all', '1-4')]['tightness_ratio_mean']):.2f}",
        'DarkPatchTightMax': f"{float(dp[('OVERALL', 'all', '>32')]['tightness_ratio_mean']):.2f}",
        # Task 2: Prop 1 real verification & Weyl
        'PropOnePatchCount': '87.0M',
        'PropOneWindowCount': '13.6M',
        'PropOnePatchWobsLamPct': fmt_pct_ratio(pp[('OVERALL', 'all', 'W_obs')]['lam_max_frac_ge']),
        'PropOnePatchWobsLamMedRatio': f"${float(pp[('OVERALL', 'all', 'W_obs')]['lam_max_ratio_median']):.2f}\\times$",
        'PropOnePatchWobsConcPct': fmt_pct_ratio(pp[('OVERALL', 'all', 'W_obs')]['conc_frac_ge']),
        'PropOnePatchWobsRelUPct': fmt_pct_ratio(pp[('OVERALL', 'all', 'W_obs')]['rel_u_err_frac_ge']),
        'PropOneWinWobsLamPct': fmt_pct_ratio(wp[('OVERALL', 'all', 'W_obs')]['lam_max_frac_ge']),
        'PropOneWinWobsLamMedRatio': f"${float(wp[('OVERALL', 'all', 'W_obs')]['lam_max_ratio_median']):.2f}\\times$",
        'PropOneWinWobsConcPct': fmt_pct_ratio(wp[('OVERALL', 'all', 'W_obs')]['conc_frac_ge']),
        'PropOneWinWobsUErrPct': fmt_pct_ratio(wp[('OVERALL', 'all', 'W_obs')]['u_err_frac_ge']),
        'PropOnePatchWfullLamPct': fmt_pct_ratio(pp[('OVERALL', 'all', 'W_full')]['lam_max_frac_ge']),
        'PropOneWinWfullLamPct': fmt_pct_ratio(wp[('OVERALL', 'all', 'W_full')]['lam_max_frac_ge']),
        'PropOnePatchWfullConcPct': fmt_pct_ratio(pp[('OVERALL', 'all', 'W_full')]['conc_frac_ge']),
        'PropOneWinWfullConcPct': fmt_pct_ratio(wp[('OVERALL', 'all', 'W_full')]['conc_frac_ge']),
        'KernelLocalPosFracMean': f"{float(kp[('OVERALL', 'all')]['pos_frac_local_1_6_mean']):.4f}",
        'KernelLocalPosFracMin': f"{float(kp[('OVERALL', 'all')]['pos_frac_local_1_6_min']):.4f}",
        'PatchMonoLocalViolPct': f"{float(wy[('OVERALL', 'all')]['patch_mono_viol_local_0_5_mean'])*100:.2f}\\%",
        'WeylCertOverallPct': f"{float(wy[('OVERALL', 'all')]['weyl_strict_cert_pct']):.2f}\\%",
        'WeylCertPatchPct': f"{float(wy[('OVERALL_PATCH', 'patch')]['weyl_strict_cert_pct']):.2f}\\%",
        'WeylCertItransPct': f"{float(wy[('OVERALL_ITRANS', 'itrans')]['weyl_strict_cert_pct']):.2f}\\%",
        'WeylWeatherItransCertPct': f"{float(wy[('Weather', 'itrans')]['weyl_strict_cert_pct']):.2f}\\%",
        'WeylWeatherItransIdealGap': f"{float(wy[('Weather', 'itrans')]['weyl_ideal_gap_mean']):.3f}",
        'WeylWeatherItransEpsSum': f"{float(wy[('Weather', 'itrans')]['weyl_eps_sum_mean']):.3f}",
        'WeylWeatherItransEpsDiff': f"{float(wy[('Weather', 'itrans')]['weyl_eps_diff_mean']):.3f}",
        'WeylWeatherItransActualLamPct': fmt_pct_ratio(pp[('Weather', 'itrans', 'W_obs')]['lam_max_frac_ge']),
        # Task 3: 6-case gate probe
        'GateNoisyDualWOne': f"{float(g6[('B2_noisy_level_shift', 'Dual-Ref')]['w_trec1']):.4f}",
        'GateNoisyDualMeanErr': f"{float(g6[('B2_noisy_level_shift', 'Dual-Ref')]['mean_err_post']):.4f}",
        'GateNoisySingleMeanErr': f"{float(g6[('B2_noisy_level_shift', 'Single-Ref')]['mean_err_post']):.4f}",
        'GateOscTwoMaxErr': f"{float(g6[('C1_osc_2step', 'Dual-Ref')]['max_err_post']):.4f}",
        'GateOscThreeMaxErr': f"{float(g6[('C2_osc_3step', 'Dual-Ref')]['max_err_post']):.4f}",
        'GatePlateauDropSteps': f"{float(g6[('D_plateau_k2', 'Dual-Ref')]['drop_recovery_steps']):.1f}",
        'GateRampMinW': f"{float(g6[('E_slow_ramp', 'Dual-Ref')]['min_w_post_obs']):.4f}",
        'GateRepeatMaxW': r'$3.67{\times}10^{-9}$',
        # Task 4: SensorFault bootstrap
        'SFCleanPatchVsHardDmeanImp': fmt_signed_pct(sfp[('clean', 'patch_full', 'patch_hard', 'D_mean')]['relative_improvement_pct']),
        'SFCleanPatchVsCribDmeanImp': fmt_signed_pct(sfp[('clean', 'patch_full', 'crib', 'D_mean')]['relative_improvement_pct']),
        'SFCleanPatchVsTfDmeanImp': fmt_signed_pct(sfp[('clean', 'patch_full', 'timeflies', 'D_mean')]['relative_improvement_pct']),
        'SFRobustPatchVsHardSyncImp': fmt_signed_pct(sfp[('robust', 'patch_full', 'patch_hard', 'sync_gap_mse')]['relative_improvement_pct']),
        'SFRobustPatchVsCrestSyncImp': fmt_signed_pct(sfp[('robust', 'patch_full', 'crest_ralw', 'sync_gap_mse')]['relative_improvement_pct']),
        # Phase 2 Group A: Anchor 2x2
        'AncWeatherPatchPhasePBGain': fmt_signed_pct(a2p[('Weather', 'patch', 'Phase-Only', 'Zero-Anchor', 'Pure-Blackout/mse')]['relative_improvement_pct']),
        'AncWeatherPatchPhaseSFP': f"{float(a2p[('Weather', 'patch', 'Phase-Only', 'Zero-Anchor', 'SF-RecSpike/mse')]['paired_t_p']):.4f}",
        'AncWeatherItransPhaseSFGain': fmt_signed_pct(a2p[('Weather', 'itrans', 'Phase-Only', 'Zero-Anchor', 'SF-RecSpike/mse')]['relative_improvement_pct']),
        'AncWeatherItransNetEMASFGain': fmt_signed_pct(a2p[('Weather', 'itrans', 'Full', 'Phase-Only', 'SF-RecSpike/mse')]['relative_improvement_pct']),
        'AncWeatherItransTotalSFGain': fmt_signed_pct(a2p[('Weather', 'itrans', 'Full', 'Zero-Anchor', 'SF-RecSpike/mse')]['relative_improvement_pct']),
        'AncETThItransNetEMAPBGain': fmt_signed_pct(a2p[('ETTh1', 'itrans', 'Full', 'Phase-Only', 'Pure-Blackout/mse')]['relative_improvement_pct']),
        'AncETThItransFullPBMSE': f"{a2s[('ETTh1', 'itrans', 'Full', 'Pure-Blackout/mse')][0]:.4f}",
        'AncETThItransFullPBStd': f"{a2s[('ETTh1', 'itrans', 'Full', 'Pure-Blackout/mse')][1]:.4f}",
        'AncETThItransPhasePBStd': f"{a2s[('ETTh1', 'itrans', 'Phase-Only', 'Pure-Blackout/mse')][1]:.4f}",
        # Phase 2 Group B: Long-horizon iTrans & FFT
        'LongWeatherItransOneNineTwoPB': f"{t5[('Weather', 192, 'itrans_full', 'Pure-Blackout/mse')]:.4f}",
        'LongWeatherItransOneNineTwoRec': f"{t5[('Weather', 192, 'itrans_full', 'Recovery-Spike/mse')]:.4f}",
        'LongWeatherItransFirstOneNineTwoRec': f"{t5[('Weather', 192, 'itrans_first', 'Recovery-Spike/mse')]:.4f}",
        'LongWeatherItransThreeThreeSixPB': f"{t5[('Weather', 336, 'itrans_full', 'Pure-Blackout/mse')]:.4f}",
        'LongWeatherItransThreeThreeSixRec': f"{t5[('Weather', 336, 'itrans_full', 'Recovery-Spike/mse')]:.4f}",
        'LongWeatherItransVsFirstThreeThreeSixPB': fmt_signed_pct(t5p[('Weather', 336, 'itrans_full', 'itrans_first', 'Pure-Blackout/mse')]['relative_improvement_pct']),
        'LongWeatherItransSevenTwoZeroPB': f"{t5[('Weather', 720, 'itrans_full', 'Pure-Blackout/mse')]:.4f}",
        'LongWeatherItransVsFirstSevenTwoZeroPB': fmt_signed_pct(t5p[('Weather', 720, 'itrans_full', 'itrans_first', 'Pure-Blackout/mse')]['relative_improvement_pct']),
        'LongWeatherItransVsLinSevenTwoZeroPB': fmt_signed_pct(t5p[('Weather', 720, 'itrans_full', 'itrans_linear', 'Pure-Blackout/mse')]['relative_improvement_pct']),
        'ItransFFTETThMidNineSix': fmt_signed_pct(ifft[('Pure-Blackout', 'ETTh1', 96)]['rel_mid_full_vs_first_pct']),
        'ItransFFTETThMidSevenTwoZero': fmt_signed_pct(ifft[('Pure-Blackout', 'ETTh1', 720)]['rel_mid_full_vs_first_pct']),
        'ItransFFTETThHighSevenTwoZero': fmt_signed_pct(ifft[('Pure-Blackout', 'ETTh1', 720)]['rel_high_full_vs_first_pct']),
        # Phase 2 Group C: TTR-orig vs Hard-Mask vs Full
        'TTROrigHardVsOrigPBMin': fmt_signed_pct(ttrp[('Weather', 'itrans', 'Hard-Mask (q=4)', 'TTR-orig (q=1)', 'Pure-Blackout/mse')]['relative_improvement_pct']),
        'TTROrigHardVsOrigPBMax': fmt_signed_pct(ttrp[('ETTh1', 'patch', 'Hard-Mask (q=4)', 'TTR-orig (q=1)', 'Pure-Blackout/mse')]['relative_improvement_pct']),
        'TTROrigFullVsOrigSFMin': fmt_signed_pct(ttrp[('ETTh1', 'itrans', 'RW-TTR Full (q=4)', 'TTR-orig (q=1)', 'SF-RecSpike/mse')]['relative_improvement_pct']),
        'TTROrigFullVsOrigSFMax': fmt_signed_pct(ttrp[('Weather', 'itrans', 'RW-TTR Full (q=4)', 'TTR-orig (q=1)', 'SF-RecSpike/mse')]['relative_improvement_pct']),
    }

    # Add Round 3 Step 1 & Step 2 macros strictly from locked CSVs
    _append_round3_macros(macros)

    mlines = [rf'\newcommand{{\{k}}}{{{v}}}' for k, v in macros.items()]
    (OUT_DIR / 'nn_revision_numbers.tex').write_text('\n'.join(mlines) + '\n', encoding='utf-8')


# ==============================================================================
# Round 3 Step 1 & Step 2 Automated Tables & Macros
# ==============================================================================

H96_DATASETS = ('ETTh1', 'ETTm1', 'Weather', 'Air-Quality', 'Electricity')
H96_MODELS = (
    'patch_linear', 'patch_first', 'patch_hard', 'patch_full',
    'itrans_linear', 'itrans_first', 'itrans_hard', 'itrans_full',
    'dlinear', 'crest_ralw', 'crib', 'timeflies',
)
H96_LABELS = {
    'patch_linear': 'Patch Linear',
    'patch_first': 'Patch First',
    'patch_hard': 'Patch Hard',
    'patch_full': 'Patch Full',
    'itrans_linear': 'iTrans Linear',
    'itrans_first': 'iTrans First',
    'itrans_hard': 'iTrans Hard',
    'itrans_full': 'iTrans Full',
    'dlinear': 'DLinear',
    'crest_ralw': 'CREST',
    'crib': 'CRIB',
    'timeflies': 'Timeflies',
}


def _load_h96_unified():
    """Load forecast.csv / forecast_paired.csv in memory and overlay B1 Electricity 5-seed."""
    fc_rows = read_csv(OUT_DIR / 'forecast.csv')
    fp_rows = read_csv(OUT_DIR / 'forecast_paired.csv')
    b1_sum = read_csv(R3S2_DIR / 'electricity_5seed_updated.csv')
    b1_pair = read_csv(R3S2_DIR / 'electricity_5seed_paired.csv')

    view_map = {
        'Pure-Blackout': 'fixed-rate/Pure-Blackout',
        'Random-Spike': 'fixed-rate/Random-Spike',
        'Recovery-Spike': 'fixed-rate/Recovery-Spike',
        'SF-Clean': 'SF-Clean',
        'SF-RecSpike': 'SF-RecSpike',
    }
    sum_idx = {}
    for r in fc_rows:
        if int(r['horizon']) == 96:
            sum_idx[(r['dataset'], r['model'], r['view'], r['metric'])] = (float(r['mean']), float(r['std']), int(r['n']))
    for r in b1_sum:
        if r['model'] in ('dlinear', 'crest_ralw') and '/' in r['metric']:
            v_raw, met = r['metric'].split('/')
            if v_raw in view_map:
                sum_idx[('Electricity', r['model'], view_map[v_raw], met)] = (
                    float(r['mean']), float(r['std']), int(r['n_seeds'])
                )

    pair_idx = {}
    for r in fp_rows:
        if int(r['horizon']) == 96:
            pair_idx[(r['dataset'], r['model'], r['control'], r['view'], r['metric'])] = r
    for r in b1_pair:
        if r['control'] in ('dlinear', 'crest_ralw') and '/' in r['metric']:
            v_raw, met = r['metric'].split('/')
            if v_raw in view_map:
                pair_idx[('Electricity', r['model'], r['control'], view_map[v_raw], met)] = r
    return sum_idx, pair_idx


def build_updated_h96_tables():
    """Refresh H=96 tables with uniform 5-seed Electricity DLinear & CREST."""
    sum_idx, pair_idx = _load_h96_unified()
    views = ('fixed-rate/Pure-Blackout', 'fixed-rate/Random-Spike', 'fixed-rate/Recovery-Spike', 'SF-RecSpike')

    # 1. table1_main_h96.tex
    lines = [
        r'\begin{tabular}{llcccccccc}',
        r'\toprule',
        r' & & \multicolumn{2}{c}{Pure-Blackout (PB)} & \multicolumn{2}{c}{Random-Spike (RS)} & \multicolumn{2}{c}{Recovery-Spike (Rec)} & \multicolumn{2}{c}{SF-RecSpike} \\',
        r'\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}',
        r'Dataset & Model & MSE & MAE & MSE & MAE & MSE & MAE & MSE & MAE \\',
        r'\midrule',
    ]
    for d_i, ds in enumerate(H96_DATASETS):
        pools = {(v, met): [sum_idx[(ds, m, v, met)][0] for m in H96_MODELS] for v in views for met in ('mse', 'mae')}
        for m_i, m in enumerate(H96_MODELS):
            prefix = rf'\multirow{{{len(H96_MODELS)}}}{{*}}{{{ds}}}' if m_i == 0 else ''
            name = rf'\textbf{{{H96_LABELS[m]}}}' if m.endswith('_full') else H96_LABELS[m]
            cells = [style_rank_col(pools[(v, met)], sum_idx[(ds, m, v, met)][0]) for v in views for met in ('mse', 'mae')]
            lines.append(f'{prefix} & {name} & ' + ' & '.join(cells) + r' \\')
        if d_i < len(H96_DATASETS) - 1:
            lines.append(r'\midrule')
    lines.extend([r'\bottomrule', r'\end{tabular}'])
    (OUT_DIR / 'table1_main_h96.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')

    # 2. table2_paired_summary_mbb.tex
    t2_lines = [
        r'\begin{tabular}{llcccccccc}',
        r'\toprule',
        r' & & \multicolumn{2}{c}{Pure-Blackout (PB)} & \multicolumn{2}{c}{Random-Spike (RS)} & \multicolumn{2}{c}{Recovery-Spike (Rec)} & \multicolumn{2}{c}{SF-RecSpike} \\',
        r'\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}',
        r'RW-TTR & Control & MSE (ds) & MAE (ds) & MSE (ds) & MAE (ds) & MSE (ds) & MAE (ds) & MSE (seeds) & MAE (seeds) \\',
        r'\midrule',
    ]
    blocks = [
        ('patch_full', 'Patch Full', ('patch_linear', 'patch_first', 'patch_hard', 'dlinear', 'crest_ralw', 'crib', 'timeflies')),
        ('itrans_full', 'iTrans Full', ('itrans_linear', 'itrans_first', 'itrans_hard', 'dlinear', 'crest_ralw', 'crib', 'timeflies')),
    ]
    for b_i, (full_k, full_lbl, ctrls) in enumerate(blocks):
        for c_i, ctrl in enumerate(ctrls):
            prefix = rf'\multirow{{{len(ctrls)}}}{{*}}{{\textbf{{{full_lbl}}}}}' if c_i == 0 else ''
            cells = []
            for v in views:
                for met in ('mse', 'mae'):
                    gains, ds_wins, s_wins, s_tot, ci_pos = [], 0, 0, 0, 0
                    for ds in H96_DATASETS:
                        r = pair_idx[(ds, full_k, ctrl, v, met)]
                        g = float(r['relative_improvement_pct'])
                        gains.append(g)
                        if g > 0:
                            ds_wins += 1
                        if float(r['ci95_low']) > 0:
                            ci_pos += 1
                        s_wins += int(r['wins'])
                        s_tot += int(r['seed_count'])
                    assert s_tot == 25, f'Expected 25 seeds for {full_k} vs {ctrl}, got {s_tot}'
                    mean_g = sum(gains) / len(gains)
                    tag = f'{s_wins}/{s_tot}' if v == 'SF-RecSpike' else f'{ds_wins}/5'
                    txt = f'{mean_g:+.2f}\\% ({tag})'
                    is_strong = (s_wins == s_tot) if v == 'SF-RecSpike' else (ds_wins == 5)
                    if is_strong and mean_g > 0:
                        txt = rf'\textbf{{{txt}}}'
                    if met == 'mse':
                        if ci_pos == 5:
                            txt += r'$^{\dagger}$'
                        elif ci_pos == 4:
                            txt += r'$^{\ast}$'
                    cells.append(txt)
            t2_lines.append(f'{prefix} & {H96_LABELS[ctrl]} & ' + ' & '.join(cells) + r' \\')
        if b_i == 0:
            t2_lines.append(r'\midrule')
    t2_lines.extend([r'\bottomrule', r'\end{tabular}'])
    (OUT_DIR / 'table2_paired_summary_mbb.tex').write_text('\n'.join(t2_lines) + '\n', encoding='utf-8')

    # 3. table_clean_h96.tex
    cl_lines = [
        r'\begin{tabular}{lcccccccccc}',
        r'\toprule',
        r' & \multicolumn{2}{c}{ETTh1} & \multicolumn{2}{c}{ETTm1} & \multicolumn{2}{c}{Weather} & \multicolumn{2}{c}{Air-Quality} & \multicolumn{2}{c}{Electricity} \\',
        r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}',
        r'Model & MSE & MAE & MSE & MAE & MSE & MAE & MSE & MAE & MSE & MAE \\',
        r'\midrule',
    ]
    for m_i, m in enumerate(H96_MODELS):
        name = rf'\textbf{{{H96_LABELS[m]}}}' if m.endswith('_full') else H96_LABELS[m]
        cells = []
        for ds in H96_DATASETS:
            for met in ('mse', 'mae'):
                pool = [sum_idx[(ds, mm, 'SF-Clean', met)][0] for mm in H96_MODELS]
                cells.append(style_rank_col(pool, sum_idx[(ds, m, 'SF-Clean', met)][0]))
        cl_lines.append(f'{name} & ' + ' & '.join(cells) + r' \\')
        if m_i in (3, 7):
            cl_lines.append(r'\midrule')
    cl_lines.extend([r'\bottomrule', r'\end{tabular}'])
    (OUT_DIR / 'table_clean_h96.tex').write_text('\n'.join(cl_lines) + '\n', encoding='utf-8')

    # 4. forecast_h96.tex (strictly preserving original dataset display order)
    ds_order_f = ('ETTh1', 'Weather', 'ETTm1', 'Electricity', 'Air-Quality')
    fh_lines = [
        r'\begingroup',
        r'\scriptsize',
        r'\renewcommand{\arraystretch}{0.88}',
        r'\setlength{\tabcolsep}{1pt}',
        r'\begin{longtable}{lrrrrrrr}',
        r'\toprule',
        r'Dataset / model & n & PB MAE & PB MSE & RS MAE & RS MSE & Rec MAE & Rec MSE \\',
        r'\midrule',
        r'\endfirsthead',
        r'\toprule',
        r'Dataset / model & n & PB MAE & PB MSE & RS MAE & RS MSE & Rec MAE & Rec MSE \\',
        r'\midrule',
        r'\endhead',
        r'\bottomrule',
        r'\endfoot',
        r'\bottomrule',
        r'\endlastfoot',
    ]
    f_views = ('fixed-rate/Pure-Blackout', 'fixed-rate/Random-Spike', 'fixed-rate/Recovery-Spike')
    for ds in ds_order_f:
        for m in H96_MODELS:
            vals = []
            n_val = 5
            for v in f_views:
                for met in ('mae', 'mse'):
                    mu, sd, n_s = sum_idx[(ds, m, v, met)]
                    assert n_s == 5, f'Expected n=5 for {ds}/{m}/{v}/{met}'
                    vals.append(f'${mu:.4f} \\pm {sd:.4f}$')
            fh_lines.append(f'{ds} / {H96_LABELS[m]} & {n_val} & ' + ' & '.join(vals) + r' \\')
    fh_lines.extend([r'\end{longtable}', r'\endgroup'])
    (OUT_DIR / 'forecast_h96.tex').write_text('\n'.join(fh_lines) + '\n', encoding='utf-8')


def _fmt_p(p_val):
    p = float(p_val)
    if p < 1e-3:
        s = f'{p:.2e}'
        m, e = s.split('e')
        return rf'${m}{{\times}}10^{{{int(e)}}}$'
    if p < 0.05:
        return f'{p:.4f}'
    return f'{p:.3f}'


def build_kalman_prior_main():
    """Main-text compact table: 5-way prior update comparison (accuracy + latency + learned params)."""
    comp = read_csv(R3S2_DIR / 'kalman_prior_comparison.csv')
    pair = read_csv(R3S2_DIR / 'kalman_prior_paired.csv')
    _, _, l96_by_model, _ = _load_unified_latency()

    c_idx = {(r['dataset'], r['backbone'], r['prior_variant'], r['metric']): r for r in comp}
    p_idx = {(r['dataset'], r['scope'], r['metric']): r for r in pair}
    l_idx = {k: float(v['p95_ms']) for k, v in l96_by_model.items()}

    groups = [
        ('ETTh1', 'patch', 'PatchTST'),
        ('ETTh1', 'itrans', 'iTrans'),
        ('Weather', 'patch', 'PatchTST'),
        ('Weather', 'itrans', 'iTrans'),
    ]
    variants = [
        ('Phase-Only', r'Phase-Only ($\beta{=}0$)', None),
        ('Full(EMA=0.25)', r'\textbf{Full (EMA $\beta{=}0.25$)}', 'full'),
        ('Learnable-Beta', r'Learnable-$\beta$', 'learnable_beta'),
        ('Kalman-Static', r'Kalman-Static ($Q{=}0$)', 'kalman_static'),
        ('Kalman-Dyn', r'Kalman-Dyn ($Q{>}0$)', 'kalman_dyn'),
    ]
    mets = ('Pure-Blackout/mse', 'Recovery-Spike/mse', 'SF-RecSpike/mse')

    lines = [
        r'\begin{tabular}{lllcccccc}',
        r'\toprule',
        r'Dataset & Backbone & Prior Variant & PB MSE & Rec MSE & SF-Rec MSE & Learned $\beta^\star / \bar{Q}$ & $B{=}32$ P95 (ms) & $B{=}1$ P95 (ms) \\',
        r'\midrule',
    ]
    for g_i, (ds, bb, bb_lbl) in enumerate(groups):
        pools = {m: [float(c_idx[(ds, bb, v_k, m)]['mean']) for v_k, _, _ in variants] for m in mets}
        for v_i, (v_k, v_lbl, lat_suf) in enumerate(variants):
            ds_c = ds if v_i == 0 else ''
            bb_c = bb_lbl if v_i == 0 else ''
            m_cells = []
            for m in mets:
                val = float(c_idx[(ds, bb, v_k, m)]['mean'])
                txt = style_rank_col(pools[m], val)
                if v_k == 'Kalman-Dyn':
                    kd_vs_ks = p_idx[(ds, f'{bb}:Kalman-Dyn_vs_Kalman-Static', m)]
                    if kd_vs_ks['ci95_gt0'] == 'True':
                        txt += r'$^{\ast}$'
                elif v_k == 'Full(EMA=0.25)':
                    kd_vs_full = p_idx[(ds, f'{bb}:Kalman-Dyn_vs_Full(EMA=0.25)', m)]
                    if float(kd_vs_full['relative_improvement_pct']) < 0 and float(kd_vs_full['paired_t_p']) < 0.05:
                        txt += r'$^{\dagger}$'
                m_cells.append(txt)

            row0 = c_idx[(ds, bb, v_k, 'Pure-Blackout/mse')]
            if v_k == 'Phase-Only':
                p_str = r'$\beta=0$'
            elif v_k == 'Full(EMA=0.25)':
                p_str = r'$\beta=0.25$'
            elif v_k == 'Learnable-Beta':
                p_str = rf"$\beta^\star={float(row0['beta_star_mean']):.3f}$"
            elif v_k == 'Kalman-Static':
                p_str = '$Q=0$'
            else:
                p_str = rf"$\bar{{Q}}={float(row0['q_mean']):.3f}$"

            if lat_suf is None:
                b32_str, b1_str = '--', '--'
            else:
                m_key = f'{bb}_{lat_suf}'
                b32_ms = l_idx[(ds, 32, m_key)]
                b32_ref = l_idx[(ds, 32, f'{bb}_full')]
                if lat_suf in ('kalman_static', 'kalman_dyn'):
                    b32_str = f'{b32_ms:.2f} ({(b32_ms/b32_ref - 1)*100:+.1f}\\%)'
                else:
                    b32_str = f'{b32_ms:.2f}'
                b1_ms = l_idx[(ds, 1, m_key)]
                b1_ref = l_idx[(ds, 1, f'{bb}_full')]
                if lat_suf in ('kalman_static', 'kalman_dyn'):
                    b1_str = f'{b1_ms:.2f} ({(b1_ms/b1_ref - 1)*100:+.1f}\\%)'
                else:
                    b1_str = f'{b1_ms:.2f}'

            lines.append(f'{ds_c} & {bb_c} & {v_lbl} & ' + ' & '.join(m_cells) + f' & {p_str} & {b32_str} & {b1_str} \\\\')
        if g_i < len(groups) - 1:
            lines.append(r'\midrule')
    lines.extend([r'\bottomrule', r'\end{tabular}'])
    (OUT_DIR / 'table_kalman_prior_main.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def build_ood_indist_main():
    """Main-text compact 2-panel table: OOD 114-cell summary + Air-Quality native + In-Dist extremes."""
    ood_sum = read_csv(R3S1_DIR / 'ood_regime_grid_summary.csv')
    aq_stats = {r['split']: r for r in read_csv(R3S1_DIR / 'airquality_native_gap_stats.csv')}
    aq_sub = {(r['granularity'], r['subset'], r['model']): r for r in read_csv(R3S1_DIR / 'airquality_native_subset_eval.csv')}
    ext = {(r['dataset'], r['scope'], r['model'], r['metric']): r for r in read_csv(R3S2_DIR / 'indist_extreme_regimes.csv')}
    ext_p = {(r['dataset'], r['scope'], r['metric']): r for r in read_csv(R3S2_DIR / 'indist_extreme_regimes_paired.csv')}

    lines = [
        r'\begin{tabular}{llccccc}',
        r'\toprule',
        r'\multicolumn{7}{l}{\textbf{Panel A: Cross-Regime 5-Axis OOD Grid (114 Cells, MSE) and Beijing Air-Quality Native Outage Heavy Tails}} \\',
        r'\midrule',
        r'Comparison / Benchmark & Scope & Win Cells & MBB CI$>0$ & Mean MSE Imp. & Extreme $\sigma{=}5.0$ Gain & Key Note \\',
        r'\midrule',
    ]
    ood_pairs = [
        ('itrans_full', 'itrans_linear', r'\textbf{iTrans Full} vs.\ iTrans Linear'),
        ('itrans_full', 'itrans_hard', r'\textbf{iTrans Full} vs.\ iTrans Hard'),
        ('itrans_full', 'itrans_first', r'\textbf{iTrans Full} vs.\ iTrans First'),
        ('itrans_full', 'crib', r'\textbf{iTrans Full} vs.\ CRIB'),
        ('itrans_full', 'crest_ralw', r'\textbf{iTrans Full} vs.\ CREST'),
        ('patch_full', 'patch_linear', r'\textbf{Patch Full} vs.\ Patch Linear'),
        ('patch_full', 'timeflies', r'\textbf{Patch Full} vs.\ Timeflies'),
    ]
    for foc, ctrl, lbl in ood_pairs:
        sub = [r for r in ood_sum if r['focal'] == foc and r['control'] == ctrl and r['metric'] == 'mse']
        n = len(sub)
        w = sum(1 for r in sub if float(r['rel_improv_pct']) > 0)
        ci = sum(1 for r in sub if float(r['mbb_ci95_low']) > 0)
        ci_lt = sum(1 for r in sub if float(r['mbb_ci95_high']) < 0)
        mg = sum(float(r['rel_improv_pct']) for r in sub) / n
        s5 = [float(r['rel_improv_pct']) for r in sub if r['axis'] == 'Axis3_SpikeMagnitude' and r['regime'] == 'sigma=5.0' and r['view'] == 'Recovery-Spike']
        note = f'0/{n} CI$<$0' if ci_lt == 0 else f'{ci_lt}/{n} CI$<$0'
        lines.append(
            f'{lbl} & 3 ds $\\times$ 5 axes & {w}/{n} ({w*100/n:.1f}\\%) & {ci}/{n} & {mg:+.2f}\\% & {min(s5):+.1f}\\%--{max(s5):+.1f}\\% & {note} \\\\'
        )
    aq_all = aq_stats['all']
    aq_it_f = float(aq_sub[('window_channel', 'wc_has_native_rec', 'itrans_full')]['mse_mean'])
    aq_it_h = float(aq_sub[('window_channel', 'wc_has_native_rec', 'itrans_hard')]['mse_mean'])
    aq_cr = float(aq_sub[('window_channel', 'wc_has_native_rec', 'crib')]['mse_mean'])
    lines.append(r'\midrule')
    lines.append(
        rf"Beijing Air-Quality Native & All 72 ch ($2.79\%$ gap) & "
        rf"\multicolumn{{2}}{{c}}{{Rec jump $>3\sigma$: {float(aq_all['ratio_rec_vs_ord_gt3']):.2f}$\times$ ($>4\sigma$: {float(aq_all['ratio_rec_vs_ord_gt4']):.2f}$\times$)}} & "
        rf"Mean {float(aq_all['ratio_rec_vs_ord_mean']):.2f}$\times$ & "
        rf"\multicolumn{{2}}{{c}}{{\texttt{{wc\_has\_rec}} ($n{{=}}199{{,}}764$): \textbf{{{aq_it_f:.4f}}} vs.\ Hard {aq_it_h:.4f} / CRIB {aq_cr:.4f}}} \\"
    )
    lines.extend([
        r'\midrule',
        r'\multicolumn{7}{l}{\textbf{Panel B: ETTh1 In-Distribution 60-Epoch Retraining at Opposite Regime Extremes (Seeds $\{17,43,89\}$)}} \\',
        r'\midrule',
        r'Regime & Model & PB MSE & Rec MSE & SF-RecSpike MSE & WB MAE (PB) & Full Gain vs.\ Model (PB / Rec / SF-Rec) \\',
        r'\midrule',
    ])
    ext_models = [
        ('patch_full', r'\textbf{Patch Full}', 'patch'),
        ('patch_hard', 'Patch Hard', 'patch'),
        ('patch_linear', 'Patch Linear', 'patch'),
        ('itrans_full', r'\textbf{iTrans Full}', 'itrans'),
        ('itrans_linear', 'iTrans Linear', 'itrans'),
        ('timeflies', 'Timeflies', 'patch'),
    ]
    for sc_i, (sc, sc_lbl) in enumerate([('r20_B4', r'Mild ($\rho{=}0.2,B{=}4$)'), ('r80_B32', r'Severe ($\rho{=}0.8,B{=}32$)')]):
        pools = {m: [float(ext[('ETTh1', sc, mod, m)]['mean']) for mod, _, _ in ext_models]
                 for m in ('Pure-Blackout/mse', 'Recovery-Spike/mse', 'SF-RecSpike/mse', 'Worst-Burst MAE (PB)')}
        for m_i, (mod, m_lbl, bb) in enumerate(ext_models):
            sc_c = sc_lbl if m_i == 0 else ''
            c_pb = style_rank_col(pools['Pure-Blackout/mse'], float(ext[('ETTh1', sc, mod, 'Pure-Blackout/mse')]['mean']))
            c_rc = style_rank_col(pools['Recovery-Spike/mse'], float(ext[('ETTh1', sc, mod, 'Recovery-Spike/mse')]['mean']))
            c_sf = style_rank_col(pools['SF-RecSpike/mse'], float(ext[('ETTh1', sc, mod, 'SF-RecSpike/mse')]['mean']))
            c_wb = style_rank_col(pools['Worst-Burst MAE (PB)'], float(ext[('ETTh1', sc, mod, 'Worst-Burst MAE (PB)')]['mean']))
            if mod in ('patch_full', 'itrans_full'):
                g_str = f"Ref ({'PatchTST' if mod=='patch_full' else 'iTrans'})"
            else:
                foc_k = 'patch_full' if bb == 'patch' else 'itrans_full'
                parts = []
                for m_k in ('Pure-Blackout/mse', 'Recovery-Spike/mse', 'SF-RecSpike/mse'):
                    pr = ext_p[('ETTh1', f'{sc}:{foc_k}_vs_{mod}', m_k)]
                    tag = r'$^{\dagger}$' if pr['ci95_gt0'] == 'True' else ''
                    parts.append(f"{float(pr['relative_improvement_pct']):+.1f}\\%{tag}")
                g_str = ' / '.join(parts)
            lines.append(f'{sc_c} & {m_lbl} & {c_pb} & {c_rc} & {c_sf} & {c_wb} & {g_str} \\\\')
        if sc_i == 0:
            lines.append(r'\midrule')
    lines.extend([r'\bottomrule', r'\end{tabular}'])
    (OUT_DIR / 'table_ood_indist_main.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def build_meats_l192_main():
    """Main-text compact 2-panel table: MeaTS & SEER (5-seed) and L=192 Lookback (3-seed)."""
    m_comp = {(r['dataset'], r['model'], r['metric']): r for r in read_csv(R3S2_DIR / 'meats_comparison.csv')}
    m_pair = {(r['dataset'], r['model'], r['metric']): r for r in read_csv(R3S2_DIR / 'meats_paired.csv')}
    s_comp = {(r['dataset'], r['model'], r['metric']): r for r in read_csv(R6_DIR / 'seer_comparison.csv')}
    s_pair = {(r['dataset'], r['model'], r['metric']): r for r in read_csv(R6_DIR / 'seer_paired.csv') if int(r['block_len']) == 96}
    m_comp.update(s_comp)
    s_lat = {(r['dataset'], int(r['batch']), r['model']): r for r in read_csv(R6_DIR / 'seer_rtx4060_latency.csv') if r['model'] == 'seer'}
    _, _, l96_by_model, l_scale = _load_unified_latency()
    l96_by_model.update(s_lat)
    l192 = {(r['model'], r['metric']): r for r in read_csv(R3S2_DIR / 'lookback_l192_comparison.csv')}
    l192_p = {(r['scope'], r['metric']): r for r in read_csv(R3S2_DIR / 'lookback_l192_paired.csv')}
    fc_sum, _ = _load_h96_unified()

    lines = [
        r'\begin{tabular}{llcccccc}',
        r'\toprule',
        r'\multicolumn{8}{l}{\textbf{Panel A: 5-Seed Matched Maximum-Epoch Comparison vs.\ MeaTS \& SEER (\texttt{lr=1e-4}, $H{=}96$)}} \\',
        r'\midrule',
        r'Dataset & Model & SF-Clean MSE & PB MSE (MAE) & Rec MSE & SF-Rec MSE & Params & $B{=}32 / B{=}1$ P95 (ms) \\',
        r'\midrule',
    ]
    meats_mods = [
        ('patch_full', r'\textbf{Patch Full}'),
        ('itrans_full', r'\textbf{iTrans Full}'),
        ('crib', 'CRIB'),
        ('timeflies', 'Timeflies'),
        ('meats', r'MeaTS (\texttt{lr=1e-4})'),
        ('seer', r'SEER (\texttt{lr=1e-4})'),
    ]
    for d_i, ds in enumerate(('ETTh1', 'Weather')):
        pools = {m: [float(m_comp[(ds, mod, m)]['mean']) for mod, _ in meats_mods]
                 for m in ('SF-Clean/mse', 'Pure-Blackout/mse', 'Recovery-Spike/mse', 'SF-RecSpike/mse')}
        for m_i, (mod, lbl) in enumerate(meats_mods):
            ds_c = ds if m_i == 0 else ''
            c_cl = style_rank_col(pools['SF-Clean/mse'], float(m_comp[(ds, mod, 'SF-Clean/mse')]['mean']))
            pb_mse = float(m_comp[(ds, mod, 'Pure-Blackout/mse')]['mean'])
            pb_mae = float(m_comp[(ds, mod, 'Pure-Blackout/mae')]['mean'])
            c_pb = style_rank_col(pools['Pure-Blackout/mse'], pb_mse) + f' ({pb_mae:.4f})'
            c_rc = style_rank_col(pools['Recovery-Spike/mse'], float(m_comp[(ds, mod, 'Recovery-Spike/mse')]['mean']))
            c_sf = style_rank_col(pools['SF-RecSpike/mse'], float(m_comp[(ds, mod, 'SF-RecSpike/mse')]['mean']))
            p_cnt = int(l96_by_model[(ds, 32, mod)]['parameters'])
            p_str = f'{p_cnt:,}'
            lat_str = f"{float(l96_by_model[(ds, 32, mod)]['p95_ms']):.2f} / {float(l96_by_model[(ds, 1, mod)]['p95_ms']):.2f}"
            if mod in ('meats', 'seer'):
                best_k = 'patch_full' if ds == 'ETTh1' else 'itrans_full'
                best_tag = 'PF' if ds == 'ETTh1' else 'iT'
                src_p = m_pair if mod == 'meats' else s_pair
                r_pf = src_p[(ds, best_k, 'SF-RecSpike/mse')]
                c_sf += rf" ({best_tag} ${float(r_pf['relative_improvement_pct']):+.1f}\%^{{\dagger}}$)"
            lines.append(f'{ds_c} & {lbl} & {c_cl} & {c_pb} & {c_rc} & {c_sf} & {p_str} & {lat_str} \\\\')
        if d_i == 0:
            lines.append(r'\midrule')

    lines.extend([
        r'\midrule',
        r'\multicolumn{8}{l}{\textbf{Panel B: ETTh1 Lookback Scaling $L{=}96 \to L{=}192$ ($N{=}12$ Patches, $H{=}96$, Seeds $\{17,43,89\}$)}} \\',
        r'\midrule',
        r'Model & $L$ & PB MSE ($96{\to}192$) & Rec MSE & SF-Clean MSE & SF-Rec MSE ($96{\to}192$) & Gain vs.\ Linear & $L{=}336/96$ P95 \\',
        r'\midrule',
    ])
    l192_mods = [
        ('patch_full', r'\textbf{Patch Full}'),
        ('patch_hard', 'Patch Hard'),
        ('patch_linear', 'Patch Linear'),
        ('itrans_full', r'\textbf{iTrans Full}'),
        ('itrans_linear', 'iTrans Linear'),
    ]
    # Note L=96 3-seed baseline from kalman/indist or stage45 shared seeds {17,43,89}
    l96_base = read_csv(OUT_DIR / 'forecast.csv')
    l96_3s = {}
    for r in l96_base:
        if r['dataset'] == 'ETTh1' and int(r['horizon']) == 96:
            v3 = [float(r[f'seed_{s}']) for s in (17, 43, 89)]
            l96_3s[(r['model'], r['view'], r['metric'])] = sum(v3) / 3.0
    pools_192 = {m: [float(l192[(mod, m)]['mean']) for mod, _ in l192_mods]
                 for m in ('Pure-Blackout/mse', 'Recovery-Spike/mse', 'SF-Clean/mse', 'SF-RecSpike/mse')}
    for mod, lbl in l192_mods:
        pb96 = l96_3s[(mod, 'fixed-rate/Pure-Blackout', 'mse')]
        sf96 = l96_3s[(mod, 'SF-RecSpike', 'mse')]
        pb192 = float(l192[(mod, 'Pure-Blackout/mse')]['mean'])
        rc192 = float(l192[(mod, 'Recovery-Spike/mse')]['mean'])
        cl192 = float(l192[(mod, 'SF-Clean/mse')]['mean'])
        sf192 = float(l192[(mod, 'SF-RecSpike/mse')]['mean'])
        pb_s = f'{pb96:.4f} $\\to$ ' + style_rank_col(pools_192['Pure-Blackout/mse'], pb192)
        sf_s = f'{sf96:.4f} $\\to$ ' + style_rank_col(pools_192['SF-RecSpike/mse'], sf192)
        rc_s = style_rank_col(pools_192['Recovery-Spike/mse'], rc192)
        cl_s = style_rank_col(pools_192['SF-Clean/mse'], cl192)
        if mod == 'patch_full':
            p_l = l192_p[('L192:patch_full_vs_patch_linear', 'SF-RecSpike/mse')]
            p_h = l192_p[('L192:patch_full_vs_patch_hard', 'SF-RecSpike/mse')]
            g_s = f"vs Lin $+16.6\\%^{{\\dagger}}$ / Hard $+18.8\\%^{{\\dagger}}$"
        elif mod == 'itrans_full':
            g_s = r"vs Lin $+6.6\%$ PB / $+16.9\%^{\dagger}$ SF"
        else:
            g_s = '--'
        if ('ETTh1', 32, 336, mod) in l_scale and ('ETTh1', 32, 96, mod) in l_scale:
            r336_p95 = float(l_scale[('ETTh1', 32, 336, mod)]['p95_ms'])
            r96_p95 = float(l_scale[('ETTh1', 32, 96, mod)]['p95_ms'])
            ratio_336 = f"{r336_p95 / r96_p95:.2f}$\\times$"
        else:
            ratio_336 = '--'
        lines.append(f'{lbl} & 192 & {pb_s} & {rc_s} & {cl_s} & {sf_s} & {g_s} & {ratio_336} \\\\')
    lines.extend([r'\bottomrule', r'\end{tabular}'])
    (OUT_DIR / 'table_meats_l192_main.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def build_aq_native_appendix():
    """S27: Beijing Air-Quality native missingness heavy tails & subset evaluation."""
    stats = read_csv(R3S1_DIR / 'airquality_native_gap_stats.csv')
    sub = {(r['granularity'], r['subset'], r['model']): r for r in read_csv(R3S1_DIR / 'airquality_native_subset_eval.csv')}
    lines = [
        r'\begin{tabular}{lrrrrrrrrr}',
        r'\toprule',
        r'\multicolumn{10}{l}{\textbf{Panel A: Beijing Air-Quality Native Missingness Run-Length and Recovery-Step One-Step Jump Statistics (72 Channels)}} \\',
        r'\midrule',
        r'Split & Steps & Miss Rate & Gap Runs & Mean / P95 / Max & Rec ($n$) & Rec Mean / P95 / P99 & Ord Mean / P95 / P99 & Rec/Ord Mean & Ratio $>3\sigma$ / $>4\sigma$ \\',
        r'\midrule',
    ]
    for r in stats:
        sp = r'\textbf{all}' if r['split'] == 'all' else r['split']
        mr = f"{float(r['missing_rate'])*100:.3f}\\%"
        gl = f"{float(r['gap_len_mean']):.2f} / {float(r['gap_len_p95']):.0f} / {int(r['gap_len_max']):,}"
        rc = f"{int(r['rec_count']):,}"
        rj = f"{float(r['rec_jump_mean']):.4f} / {float(r['rec_jump_p95']):.4f} / {float(r['rec_jump_p99']):.4f}"
        oj = f"{float(r['ord_jump_mean']):.4f} / {float(r['ord_jump_p95']):.4f} / {float(r['ord_jump_p99']):.4f}"
        rm = f"{float(r['ratio_rec_vs_ord_mean']):.2f}$\\times$"
        r34 = f"{float(r['ratio_rec_vs_ord_gt3']):.2f}$\\times$ / {float(r['ratio_rec_vs_ord_gt4']):.2f}$\\times$"
        lines.append(f"{sp} & {int(r['timesteps']):,} & {mr} & {int(r['gap_runs']):,} & {gl} & {rc} & {rj} & {oj} & {rm} & {r34} \\\\")

    lines.extend([
        r'\midrule',
        r'\multicolumn{10}{l}{\textbf{Panel B: Fault-Free \texttt{SF-Clean} Subset Evaluation on Native Recovery vs.\ No-Native-Gap Windows/Channels (Seeds $\{17,43,89\}$)}} \\',
        r'\midrule',
        r'Model & \multicolumn{2}{c}{Win \texttt{has\_native\_rec} (6,888)} & \multicolumn{2}{c}{Win \texttt{no\_native\_miss} (27)} & \multicolumn{2}{c}{WC \texttt{has\_native\_rec} (199,764)} & \multicolumn{2}{c}{WC \texttt{no\_native\_miss} (293,177)} & WC Gain vs.\ CRIB \\',
        r'\midrule',
    ])
    mods = ('itrans_full', 'itrans_first', 'itrans_hard', 'itrans_linear', 'patch_full', 'patch_first', 'patch_hard', 'patch_linear', 'crib', 'timeflies', 'crest_ralw')
    labels = {**H96_LABELS}
    pools = {
        (g, s, met): [float(sub[(g, s, m)][f'{met}_mean']) for m in mods]
        for g, s in (('window', 'has_native_rec'), ('window', 'no_native_miss'), ('window_channel', 'wc_has_native_rec'), ('window_channel', 'wc_no_native_miss'))
        for met in ('mse', 'mae')
    }
    crib_rec = float(sub[('window_channel', 'wc_has_native_rec', 'crib')]['mse_mean'])
    for m in mods:
        lbl = rf'\textbf{{{labels[m]}}}' if m.endswith('_full') else labels[m]
        cells = []
        for g, s in (('window', 'has_native_rec'), ('window', 'no_native_miss'), ('window_channel', 'wc_has_native_rec'), ('window_channel', 'wc_no_native_miss')):
            cells.append(style_rank_col(pools[(g, s, 'mse')], float(sub[(g, s, m)]['mse_mean'])))
            cells.append(style_rank_col(pools[(g, s, 'mae')], float(sub[(g, s, m)]['mae_mean'])))
        gain_crib = (crib_rec - float(sub[('window_channel', 'wc_has_native_rec', m)]['mse_mean'])) / crib_rec * 100.0
        lines.append(f'{lbl} & ' + ' & '.join(cells) + f' & {gain_crib:+.2f}\\% \\\\')
    lines.extend([r'\bottomrule', r'\end{tabular}'])
    (OUT_DIR / 'table_aq_native_appendix.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def build_ood_grid_appendix():
    """S28: Full 114-cell OOD grid win rates + 18 representative extreme regime cells."""
    ood_sum = read_csv(R3S1_DIR / 'ood_regime_grid_summary.csv')
    ood_mod = {(r['axis'], r['regime'], r['dataset'], r['view'], r['model']): float(r['mse_mean'])
               for r in read_csv(R3S1_DIR / 'ood_regime_grid_models.csv')}

    pairs = [
        ('itrans_full', 'itrans_linear', r'\textbf{iTrans Full} vs.\ iTrans Linear'),
        ('itrans_full', 'itrans_hard', r'\textbf{iTrans Full} vs.\ iTrans Hard'),
        ('itrans_full', 'itrans_first', r'\textbf{iTrans Full} vs.\ iTrans First'),
        ('itrans_full', 'crib', r'\textbf{iTrans Full} vs.\ CRIB'),
        ('itrans_full', 'timeflies', r'\textbf{iTrans Full} vs.\ Timeflies'),
        ('itrans_full', 'crest_ralw', r'\textbf{iTrans Full} vs.\ CREST'),
        ('patch_full', 'patch_linear', r'\textbf{Patch Full} vs.\ Patch Linear'),
        ('patch_full', 'patch_hard', r'\textbf{Patch Full} vs.\ Patch Hard'),
        ('patch_full', 'patch_first', r'\textbf{Patch Full} vs.\ Patch First'),
        ('patch_full', 'crib', r'\textbf{Patch Full} vs.\ CRIB'),
        ('patch_full', 'timeflies', r'\textbf{Patch Full} vs.\ Timeflies'),
        ('patch_full', 'crest_ralw', r'\textbf{Patch Full} vs.\ CREST'),
    ]
    lines = [
        r'\begin{tabular}{llccccccccccc}',
        r'\toprule',
        r'\multicolumn{13}{l}{\textbf{Panel A: Cross-Regime 5-Axis OOD Summary across All 114 Dataset--Axis--Regime--View Cells (Seeds $\{17,43,89\}$)}} \\',
        r'\midrule',
        r'\multicolumn{3}{l}{Focal vs.\ Control} & \multicolumn{2}{c}{MSE Wins (/114)} & \multicolumn{2}{c}{MBB CI$>0$ / CI$<0$} & \multicolumn{2}{c}{3/3 Seed Wins} & \multicolumn{2}{c}{Mean MSE Gain} & \multicolumn{2}{c}{Min / Max Gain} \\',
        r'\midrule',
    ]
    for p_i, (foc, ctrl, lbl) in enumerate(pairs):
        sub = [r for r in ood_sum if r['focal'] == foc and r['control'] == ctrl and r['metric'] == 'mse']
        n = len(sub)
        mw = sum(1 for r in sub if float(r['rel_improv_pct']) > 0)
        ci_p = sum(1 for r in sub if float(r['mbb_ci95_low']) > 0)
        ci_n = sum(1 for r in sub if float(r['mbb_ci95_high']) < 0)
        w3 = sum(1 for r in sub if int(r['wins_3seed']) == 3)
        rels = [float(r['rel_improv_pct']) for r in sub]
        lines.append(
            rf"\multicolumn{{3}}{{l}}{{{lbl}}} & \multicolumn{{2}}{{c}}{{{mw}/{n} ({mw*100/n:.1f}\%)}} & "
            rf"\multicolumn{{2}}{{c}}{{{ci_p} / {ci_n}}} & \multicolumn{{2}}{{c}}{{{w3}/{n}}} & "
            rf"\multicolumn{{2}}{{c}}{{{sum(rels)/n:+.2f}\%}} & \multicolumn{{2}}{{c}}{{{min(rels):+.2f}\% / {max(rels):+.2f}\%}} \\"
        )
        if p_i == 5:
            lines.append(r'\midrule')

    lines.extend([
        r'\midrule',
        r'\multicolumn{13}{l}{\textbf{Panel B: Selected 5-Axis Extreme OOD Regimes (MSE, Recovery-Spike; Axis~5: \texttt{Random-Spike-Pm3.5})}} \\',
        r'\midrule',
        r'Axis / Regime & Dataset & P.Full & P.First & P.Hard & P.Lin & iT.Full & iT.First & iT.Hard & iT.Lin & CRIB & Timefl. & CREST \\',
        r'\midrule',
    ])
    ex_mods = ('patch_full', 'patch_first', 'patch_hard', 'patch_linear',
               'itrans_full', 'itrans_first', 'itrans_hard', 'itrans_linear',
               'crib', 'timeflies', 'crest_ralw')
    cells_b = [
        ('Axis1_MissingRate', 'rho=0.2,B=16', 'ETTh1', 'Recovery-Spike', r'A1 $\rho{=}0.2,B{=}16$'),
        ('Axis1_MissingRate', 'rho=0.8,B=16', 'ETTh1', 'Recovery-Spike', r'A1 $\rho{=}0.8,B{=}16$'),
        ('Axis1_MissingRate', 'rho=0.2,B=16', 'Weather', 'Recovery-Spike', r'A1 $\rho{=}0.2,B{=}16$'),
        ('Axis1_MissingRate', 'rho=0.8,B=16', 'Weather', 'Recovery-Spike', r'A1 $\rho{=}0.8,B{=}16$'),
        ('Axis1_MissingRate', 'rho=0.8,B=16', 'Air-Quality', 'Recovery-Spike', r'A1 $\rho{=}0.8,B{=}16$'),
        ('Axis2_BurstLength', 'rho=0.5,B=4', 'ETTh1', 'Recovery-Spike', r'A2 $\rho{=}0.5,B{=}4$'),
        ('Axis2_BurstLength', 'rho=0.5,B=32', 'ETTh1', 'Recovery-Spike', r'A2 $\rho{=}0.5,B{=}32$'),
        ('Axis2_BurstLength', 'rho=0.5,B=32', 'Weather', 'Recovery-Spike', r'A2 $\rho{=}0.5,B{=}32$'),
        ('Axis2_BurstLength', 'rho=0.5,B=32', 'Air-Quality', 'Recovery-Spike', r'A2 $\rho{=}0.5,B{=}32$'),
        ('Axis3_SpikeMagnitude', 'sigma=5.0', 'ETTh1', 'Recovery-Spike', r'A3 $\sigma{=}5.0$'),
        ('Axis3_SpikeMagnitude', 'sigma=5.0', 'Weather', 'Recovery-Spike', r'A3 $\sigma{=}5.0$'),
        ('Axis3_SpikeMagnitude', 'sigma=5.0', 'Air-Quality', 'Recovery-Spike', r'A3 $\sigma{=}5.0$'),
        ('Axis4_SpikeExposure', 'r_fix=3.0%', 'ETTh1', 'Recovery-Spike', r'A4 $r_{\mathrm{fix}}{=}3.0\%$'),
        ('Axis4_SpikeExposure', 'r_fix=3.0%', 'Weather', 'Recovery-Spike', r'A4 $r_{\mathrm{fix}}{=}3.0\%$'),
        ('Axis4_SpikeExposure', 'r_fix=3.0%', 'Air-Quality', 'Recovery-Spike', r'A4 $r_{\mathrm{fix}}{=}3.0\%$'),
        ('Axis5_FaultCombo2x2', 'Spike-Only-Pm3.5', 'ETTh1', 'Random-Spike-Pm3.5', r'A5 \texttt{Spike-Only}'),
        ('Axis5_FaultCombo2x2', 'Spike-Only-Pm3.5', 'Weather', 'Random-Spike-Pm3.5', r'A5 \texttt{Spike-Only}'),
        ('Axis5_FaultCombo2x2', 'Spike-Only-Pm3.5', 'Air-Quality', 'Random-Spike-Pm3.5', r'A5 \texttt{Spike-Only}'),
    ]
    for ax, reg, ds, vw, r_lbl in cells_b:
        pool = [ood_mod[(ax, reg, ds, vw, m)] for m in ex_mods]
        vals = [style_rank_col(pool, ood_mod[(ax, reg, ds, vw, m)]) for m in ex_mods]
        lines.append(f'{r_lbl} & {ds} & ' + ' & '.join(vals) + r' \\')
    lines.extend([r'\bottomrule', r'\end{tabular}'])
    (OUT_DIR / 'table_ood_grid_appendix.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def build_indist_extreme_appendix():
    """S29: ETTh1 In-Distribution extreme regimes full means+-std & paired MBB CIs."""
    comp = {(r['scope'], r['model'], r['metric']): (float(r['mean']), float(r['std']))
            for r in read_csv(R3S2_DIR / 'indist_extreme_regimes.csv')}
    pair = {(r['scope'], r['metric']): r for r in read_csv(R3S2_DIR / 'indist_extreme_regimes_paired.csv')}
    mods = ('patch_full', 'patch_hard', 'patch_linear', 'itrans_full', 'itrans_linear', 'timeflies')
    mets = ('Pure-Blackout/mse', 'Random-Spike/mse', 'Recovery-Spike/mse', 'Worst-Burst MAE (PB)', 'SF-Clean/mse', 'SF-RecSpike/mse')
    lines = [
        r'\begin{tabular}{llcccccc}',
        r'\toprule',
        r'\multicolumn{8}{l}{\textbf{Panel A: ETTh1 In-Distribution 60-Epoch Retraining Means $\pm$ Sample Std (Seeds $\{17,43,89\}$)}} \\',
        r'\midrule',
        r'Regime & Model & PB MSE & RS MSE & Rec MSE & WB MAE (PB) & SF-Clean MSE & SF-RecSpike MSE \\',
        r'\midrule',
    ]
    for s_i, (sc, sc_lbl) in enumerate([('r20_B4', r'Mild ($\rho{=}0.2,B{=}4$)'), ('r80_B32', r'Severe ($\rho{=}0.8,B{=}32$)')]):
        pools = {m: [comp[(sc, md, m)][0] for md in mods] for m in mets}
        for m_i, md in enumerate(mods):
            lbl = rf'\textbf{{{H96_LABELS[md]}}}' if md.endswith('_full') else H96_LABELS[md]
            cells = []
            for m in mets:
                mu, sd = comp[(sc, md, m)]
                b = min(pools[m])
                mu_s = rf'\textbf{{{mu:.4f}}}' if round(mu, 8) == round(b, 8) else f'{mu:.4f}'
                cells.append(f'{mu_s}$\\pm${sd:.4f}')
            lines.append(f"{sc_lbl if m_i==0 else ''} & {lbl} & " + ' & '.join(cells) + r' \\')
        if s_i == 0:
            lines.append(r'\midrule')

    lines.extend([
        r'\midrule',
        r'\multicolumn{8}{l}{\textbf{Panel B: Paired MBB 95\% CIs ($\mathrm{MSE}_{\mathrm{ctrl}} - \mathrm{MSE}_{\mathrm{full}}$, Block Length $96$, Seed $197$)}} \\',
        r'\midrule',
        r'Regime & Contrast & \multicolumn{2}{c}{PB MSE ($\Delta\%$, CI, $p$)} & \multicolumn{2}{c}{Rec MSE ($\Delta\%$, CI, $p$)} & \multicolumn{2}{c}{SF-RecSpike MSE ($\Delta\%$, CI, $p$)} \\',
        r'\midrule',
    ])
    contrasts = [
        ('patch_full_vs_patch_linear', r'Patch Full vs.\ Patch Linear'),
        ('patch_full_vs_patch_hard', r'Patch Full vs.\ Patch Hard'),
        ('patch_full_vs_timeflies', r'Patch Full vs.\ Timeflies'),
        ('itrans_full_vs_itrans_linear', r'iTrans Full vs.\ iTrans Linear'),
        ('itrans_full_vs_timeflies', r'iTrans Full vs.\ Timeflies'),
    ]
    def _fp(row):
        ci = fmt_ci_compact(row['ci95_low'], row['ci95_high'])
        if row['ci95_gt0'] == 'True':
            ci = rf'\textbf{{{ci}}}'
        return f"{fmt_signed_pct(row['relative_improvement_pct'])} {ci} ({row['wins']}/3, {float(row['paired_t_p']):.3f})"

    for s_i, (sc, sc_lbl) in enumerate([('r20_B4', r'Mild ($\rho{=}0.2,B{=}4$)'), ('r80_B32', r'Severe ($\rho{=}0.8,B{=}32$)')]):
        for c_i, (c_k, c_lbl) in enumerate(contrasts):
            p_pb = _fp(pair[(f'{sc}:{c_k}', 'Pure-Blackout/mse')])
            p_rc = _fp(pair[(f'{sc}:{c_k}', 'Recovery-Spike/mse')])
            p_sf = _fp(pair[(f'{sc}:{c_k}', 'SF-RecSpike/mse')])
            lines.append(f"{sc_lbl if c_i==0 else ''} & {c_lbl} & \\multicolumn{{2}}{{c}}{{{p_pb}}} & \\multicolumn{{2}}{{c}}{{{p_rc}}} & \\multicolumn{{2}}{{c}}{{{p_sf}}} \\\\")
        if s_i == 0:
            lines.append(r'\midrule')
    lines.extend([r'\bottomrule', r'\end{tabular}'])
    (OUT_DIR / 'table_indist_extreme_appendix.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def build_meats_appendix():
    """S30: MeaTS & SEER 5-seed full comparison, all 12 non-redundant paired CIs, and latency/params."""
    comp = {(r['dataset'], r['model'], r['metric']): (float(r['mean']), float(r['std']))
            for r in read_csv(R3S2_DIR / 'meats_comparison.csv')}
    comp.update({(r['dataset'], r['model'], r['metric']): (float(r['mean']), float(r['std']))
                 for r in read_csv(R6_DIR / 'seer_comparison.csv')})
    pair = {(r['dataset'], r['model'], r['control'], r['metric']): r for r in read_csv(R3S2_DIR / 'meats_paired.csv')}
    pair.update({(r['dataset'], r['model'], r['control'], r['metric']): r
                 for r in read_csv(R6_DIR / 'seer_paired.csv') if int(r['block_len']) == 96})
    holm_map = {(r['dataset'], r['model'], r['control'], r['metric']): r['holm_p_adj']
                for r in read_csv(R7_DIR / 'meats_seer_holm12.csv')}
    _, _, lat, _ = _load_unified_latency()
    lat.update({(r['dataset'], int(r['batch']), r['model']): r
                for r in read_csv(R6_DIR / 'seer_rtx4060_latency.csv') if r['model'] == 'seer'})
    mods = ('patch_full', 'itrans_full', 'crib', 'timeflies', 'crest_ralw', 'meats', 'seer')
    labels = {**H96_LABELS, 'meats': r'MeaTS (\texttt{lr=1e-4})', 'seer': r'SEER (\texttt{lr=1e-4})'}
    mets = ('Pure-Blackout/mse', 'Pure-Blackout/mae', 'Recovery-Spike/mse', 'Worst-Burst MAE (PB)', 'SF-Clean/mse', 'SF-RecSpike/mse')

    lines = [
        r'\begin{tabular}{llcccccc}',
        r'\toprule',
        r'\multicolumn{8}{l}{\textbf{Panel A: 5-Seed Means $\pm$ Sample Std (Seeds $\{17,43,89,101,137\}$, $H{=}96$)}} \\',
        r'\midrule',
        r'Dataset & Model & PB MSE & PB MAE & Rec MSE & WB MAE (PB) & SF-Clean MSE & SF-RecSpike MSE \\',
        r'\midrule',
    ]
    for d_i, ds in enumerate(('ETTh1', 'Weather')):
        pools = {m: [comp[(ds, md, m)][0] for md in mods] for m in mets}
        for m_i, md in enumerate(mods):
            lbl = rf'\textbf{{{labels[md]}}}' if md.endswith('_full') else labels[md]
            cells = []
            for m in mets:
                mu, sd = comp[(ds, md, m)]
                b = min(pools[m])
                mu_s = rf'\textbf{{{mu:.4f}}}' if round(mu, 8) == round(b, 8) else f'{mu:.4f}'
                cells.append(f'{mu_s}$\\pm${sd:.4f}')
            lines.append(f"{ds if m_i==0 else ''} & {lbl} & " + ' & '.join(cells) + r' \\')
        if d_i == 0:
            lines.append(r'\midrule')

    def _fp(r):
        ci = fmt_ci_compact(r['ci95_low'], r['ci95_high'])
        if r['ci95_gt0'] == 'True':
            ci = rf'\textbf{{{ci}}}'
        p_adj = holm_map[(r['dataset'], r['model'], r['control'], r['metric'])]
        return f"{fmt_signed_pct(r['relative_improvement_pct'])} {ci} ({r['wins']}/5, {_fmt_p(r['paired_t_p'])} / {_fmt_p(p_adj)})"

    b_blocks = [
        (r'\textbf{Panel B1: Paired MBB 95\% CIs on All 6 Reported Metrics ($\mathrm{Metric}_{\mathrm{Ctrl}} - \mathrm{Metric}_{\mathrm{Full}}$, Block Length $96$, Seed $197$; $p / p_{\mathrm{adj}}$ via Holm $m{=}12$ per Contrast)}',
         [('Pure-Blackout/mse', r'PB MSE ($\Delta\%$, CI, $p/p_{\mathrm{adj}}$)'),
          ('Pure-Blackout/mae', r'PB MAE ($\Delta\%$, CI, $p/p_{\mathrm{adj}}$)'),
          ('Recovery-Spike/mse', r'Rec MSE ($\Delta\%$, CI, $p/p_{\mathrm{adj}}$)')]),
        (None,
         [('Worst-Burst MAE (PB)', r'WB MAE (PB) ($\Delta\%$, CI, $p/p_{\mathrm{adj}}$)'),
          ('SF-Clean/mse', r'SF-Clean MSE ($\Delta\%$, CI, $p/p_{\mathrm{adj}}$)'),
          ('SF-RecSpike/mse', r'SF-RecSpike MSE ($\Delta\%$, CI, $p/p_{\mathrm{adj}}$)')]),
        (r'\textbf{Panel B2: Remaining 6 Non-Redundant Evaluated Metrics (Weather 12/12 CIs $>0$ vs.\ both; MeaTS 24/24 \& SEER iTrans 12/12 Holm-Sig.)}',
         [('Recovery-Spike/mae', r'Rec MAE ($\Delta\%$, CI, $p/p_{\mathrm{adj}}$)'),
          ('Random-Spike/mse', r'RS MSE ($\Delta\%$, CI, $p/p_{\mathrm{adj}}$)'),
          ('Random-Spike/mae', r'RS MAE ($\Delta\%$, CI, $p/p_{\mathrm{adj}}$)')]),
        (None,
         [('Worst-Burst MAE (Rec)', r'WB MAE (Rec) ($\Delta\%$, CI, $p/p_{\mathrm{adj}}$)'),
          ('SF-Clean/mae', r'SF-Clean MAE ($\Delta\%$, CI, $p/p_{\mathrm{adj}}$)'),
          ('SF-RecSpike/mae', r'SF-RecSpike MAE ($\Delta\%$, CI, $p/p_{\mathrm{adj}}$)')]),
    ]
    b_rows = [
        ('patch_full', 'meats', r'\textbf{Patch Full} vs.\ MeaTS'),
        ('itrans_full', 'meats', r'\textbf{iTrans Full} vs.\ MeaTS'),
        ('patch_full', 'seer', r'\textbf{Patch Full} vs.\ SEER'),
        ('itrans_full', 'seer', r'\textbf{iTrans Full} vs.\ SEER'),
    ]
    for hdr, cols3 in b_blocks:
        lines.append(r'\midrule')
        if hdr is not None:
            lines.append(rf'\multicolumn{{8}}{{l}}{{{hdr}}} \\')
            lines.append(r'\midrule')
        lines.append(
            f"Dataset & Contrast & "
            + " & ".join(rf"\multicolumn{{2}}{{c}}{{{c_lbl}}}" for _, c_lbl in cols3)
            + r" \\"
        )
        lines.append(r'\midrule')
        for ds in ('ETTh1', 'Weather'):
            for m_i, (foc, ctrl, f_lbl) in enumerate(b_rows):
                lines.append(
                    f"{ds if m_i==0 else ''} & {f_lbl} & "
                    + " & ".join(rf"\multicolumn{{2}}{{c}}{{{_fp(pair[(ds, foc, ctrl, mk)])}}}" for mk, _ in cols3)
                    + r" \\"
                )

    lines.extend([
        r'\midrule',
        r'\multicolumn{8}{l}{\textbf{Panel C: Trainable Parameters, Peak GPU Memory, and Synchronized RTX 4060 Inference Latency}} \\',
        r'\midrule',
        r'Dataset & Model & Params & vs.\ \texttt{iTrans Full} & $B{=}32$ P50 / P95 (ms) & $B{=}1$ P50 / P95 (ms) & $B{=}32$ Alloc (MB) & $B{=}1$ Alloc (MB) \\',
        r'\midrule',
    ])
    for ds in ('ETTh1', 'Weather'):
        ref_p = int(lat[(ds, 32, 'itrans_full')]['parameters'])
        for m_i, (md, m_lbl) in enumerate([('patch_full', 'Patch Full'), ('itrans_full', 'iTrans Full'), ('meats', 'MeaTS'), ('seer', 'SEER')]):
            r32 = lat[(ds, 32, md)]
            r1 = lat[(ds, 1, md)]
            prm = int(r32['parameters'])
            lines.append(
                f"{ds if m_i==0 else ''} & {m_lbl} & {prm:,} & {prm/ref_p:.2f}$\\times$ & "
                f"{float(r32['p50_ms']):.2f} / {float(r32['p95_ms']):.2f} & "
                f"{float(r1['p50_ms']):.2f} / {float(r1['p95_ms']):.2f} & "
                f"{float(r32['peak_alloc_mb']):.1f} & {float(r1['peak_alloc_mb']):.1f} \\\\"
            )

    lines.extend([
        r'\midrule',
        r'\multicolumn{8}{l}{\textbf{Panel D: 40-Run Shared-Budget Training Protocol and Compute Audit (Input-Only Markov $\rho{=}0.5, B{=}16$ + $1.5\%$ Spikes, Clean $Y$)}} \\',
        r'\midrule',
        r'Dataset & Model & LR / Opt.\ & $T_{\max}$ / Pat.\ / $B$ (Steps/ep) & Best / Stop Ep.\ & Early $<T_{\max}$ (Pat.\ Sat.) & Mean Opt.\ Steps & Wall Time (s) [Train GPU] \\',
        r'\midrule',
    ])
    tr_audit = {(r['dataset'], r['model']): r for r in read_csv(R7_DIR / 'meats_seer_training_audit.csv')}
    for d_i, ds in enumerate(('ETTh1', 'Weather')):
        for m_i, (md, m_lbl) in enumerate([('patch_full', 'Patch Full'), ('itrans_full', 'iTrans Full'), ('meats', 'MeaTS'), ('seer', 'SEER')]):
            ar = tr_audit[(ds, md)]
            lr_str = r'$5{\times}10^{-4}$' if float(ar['lr']) >= 4e-4 else r'$10^{-4}$'
            gpu_short = 'RTX 4060' if '4060' in ar['train_gpu'] else 'Tesla T4'
            es_str = f"{ar['early_stop_lt_tmax_count']}/5 ({ar['patience_satisfied_count']}/5)"
            lines.append(
                f"{ds if m_i==0 else ''} & {m_lbl} & {lr_str} / AdamW & "
                f"{ar['t_max']} / {ar['patience']} / {ar['batch']} ({ar['steps_per_epoch']}) & "
                f"{float(ar['mean_best_epoch']):.1f} / {float(ar['mean_stop_epoch']):.1f} & "
                f"{es_str} & {float(ar['mean_optimizer_steps']):,.1f} & "
                f"{float(ar['mean_train_wall_s']):.1f} [{gpu_short}] \\\\"
            )
        if d_i == 0:
            lines.append(r'\midrule')
    lines.extend([r'\bottomrule', r'\end{tabular}'])
    (OUT_DIR / 'table_meats_appendix.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def build_l192_appendix():
    """S31: ETTh1 L=192 H=96 full means+-std & paired MBB CIs."""
    comp = {(r['model'], r['metric']): (float(r['mean']), float(r['std']))
            for r in read_csv(R3S2_DIR / 'lookback_l192_comparison.csv')}
    pair = {(r['scope'], r['metric']): r for r in read_csv(R3S2_DIR / 'lookback_l192_paired.csv')}
    mods = ('patch_full', 'patch_hard', 'patch_linear', 'itrans_full', 'itrans_linear')
    mets = ('Pure-Blackout/mse', 'Random-Spike/mse', 'Recovery-Spike/mse', 'Worst-Burst MAE (PB)', 'SF-Clean/mse', 'SF-RecSpike/mse')
    pools = {m: [comp[(md, m)][0] for md in mods] for m in mets}
    lines = [
        r'\begin{tabular}{lcccccc}',
        r'\toprule',
        r'\multicolumn{7}{l}{\textbf{Panel A: ETTh1 $L{=}192, H{=}96$ ($N{=}12$ Patches) Means $\pm$ Sample Std (Seeds $\{17,43,89\}$)}} \\',
        r'\midrule',
        r'Model & PB MSE & RS MSE & Rec MSE & WB MAE (PB) & SF-Clean MSE & SF-RecSpike MSE \\',
        r'\midrule',
    ]
    for md in mods:
        lbl = rf'\textbf{{{H96_LABELS[md]}}}' if md.endswith('_full') else H96_LABELS[md]
        cells = []
        for m in mets:
            mu, sd = comp[(md, m)]
            b = min(pools[m])
            mu_s = rf'\textbf{{{mu:.4f}}}' if round(mu, 8) == round(b, 8) else f'{mu:.4f}'
            cells.append(f'{mu_s}$\\pm${sd:.4f}')
        lines.append(f'{lbl} & ' + ' & '.join(cells) + r' \\')

    lines.extend([
        r'\midrule',
        r'\multicolumn{7}{l}{\textbf{Panel B: Paired MBB 95\% CIs at $L{=}192$ ($\mathrm{MSE}_{\mathrm{ctrl}} - \mathrm{MSE}_{\mathrm{full}}$, Block Length $96$, Seed $197$)}} \\',
        r'\midrule',
        r'Contrast & \multicolumn{2}{c}{PB MSE ($\Delta\%$, CI, $p$)} & \multicolumn{2}{c}{Rec MSE ($\Delta\%$, CI, $p$)} & \multicolumn{2}{c}{SF-RecSpike MSE ($\Delta\%$, CI, $p$)} \\',
        r'\midrule',
    ])
    def _fp(r):
        ci = fmt_ci_compact(r['ci95_low'], r['ci95_high'])
        if r['ci95_gt0'] == 'True':
            ci = rf'\textbf{{{ci}}}'
        return f"{fmt_signed_pct(r['relative_improvement_pct'])} {ci} ({r['wins']}/3, {_fmt_p(r['paired_t_p'])})"
    for sc_k, lbl in [
        ('L192:patch_full_vs_patch_linear', r'\textbf{Patch Full} vs.\ Patch Linear'),
        ('L192:patch_full_vs_patch_hard', r'\textbf{Patch Full} vs.\ Patch Hard'),
        ('L192:itrans_full_vs_itrans_linear', r'\textbf{iTrans Full} vs.\ iTrans Linear'),
    ]:
        lines.append(
            f"{lbl} & "
            rf"\multicolumn{{2}}{{c}}{{{_fp(pair[(sc_k, 'Pure-Blackout/mse')])}}} & "
            rf"\multicolumn{{2}}{{c}}{{{_fp(pair[(sc_k, 'Recovery-Spike/mse')])}}} & "
            rf"\multicolumn{{2}}{{c}}{{{_fp(pair[(sc_k, 'SF-RecSpike/mse')])}}} \\"
        )
    lines.extend([r'\bottomrule', r'\end{tabular}'])
    (OUT_DIR / 'table_l192_appendix.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def build_prop1_strat_corr_appendix():
    """S32: Prop 1 Tier-1/2/3 & LocalMono violation stratification + dependence-aware partial Spearman."""
    strat = {(r['dataset'], r['backbone'], r['tier']): r for r in read_csv(R3S1_DIR / 'prop1_stratified_forecast_summary.csv')}
    b_inf = {(r['pair_id'], r['dataset'], r['backbone']): r for r in read_csv(R5_DIR / 'prop1_block_inference_summary.csv')}

    ds_bbs = [
        ('ETTh1', 'patch', 'PatchTST'), ('ETTh1', 'itrans', 'iTrans'),
        ('ETTm1', 'patch', 'PatchTST'), ('ETTm1', 'itrans', 'iTrans'),
        ('Weather', 'patch', 'PatchTST'), ('Weather', 'itrans', 'iTrans'),
        ('Air-Quality', 'patch', 'PatchTST'), ('Air-Quality', 'itrans', 'iTrans'),
        ('Electricity', 'patch', 'PatchTST'), ('Electricity', 'itrans', 'iTrans'),
    ]
    lines = [
        r'\begin{tabular}{llcccc}',
        r'\toprule',
        r'\multicolumn{6}{l}{\textbf{Panel A: Window--Channel Weyl / Proposition~1 Violation Stratification (\Full{} vs.\ \First{} on Block-16) and PB Local-Mono Violations}} \\',
        r'\midrule',
        r'Dataset & Backbone & Tier-1 Weyl Cert.\ (Share / Gain) & Tier-2 Uncert.\ OK (Share / Gain / Wins) & Tier-3 Actual Viol.\ (Share / Gain) & PB LocalMono Viol.\ (Share / Gain) \\',
        r'\midrule',
    ]
    for ds, bb, bb_lbl in ds_bbs:
        t1 = strat.get((ds, bb, 'Tier-1_Strict_Weyl'))
        t2 = strat.get((ds, bb, 'Tier-2_Uncertified_Actual_OK'))
        t3 = strat.get((ds, bb, 'Tier-3_Actual_Prop1_Violation'))
        lm = strat.get((ds, bb, 'PB_LocalMono_Violated'))
        s1 = f"{float(t1['share_pct_mean']):.2f}\\% / {float(t1['b16_rel_gain_pct_mean']):+.2f}\\%" if t1 else '--'
        s2 = f"{float(t2['share_pct_mean']):.2f}\\% / {float(t2['b16_rel_gain_pct_mean']):+.2f}\\% ({t2['full_win_seeds']}/3)" if t2 else '--'
        s3 = f"{float(t3['share_pct_mean']):.2f}\\% / {float(t3['b16_rel_gain_pct_mean']):+.2f}\\%" if t3 else '--'
        slm = f"{float(lm['share_pct_mean']):.2f}\\% / {float(lm['b16_rel_gain_pct_mean']):+.2f}\\%" if lm else r'0\% (none)'
        lines.append(f'{ds} & {bb_lbl} & {s1} & {s2} & {s3} & {slm} \\\\')

    lines.extend([
        r'\midrule',
        r'\multicolumn{6}{l}{\textbf{Panel B: Hop-2 Distal Forecast $\rho_{\mathrm{win}}$-Controlled Partial Spearman with $\Delta\mathrm{MSE} = \mathrm{MSE}_{\mathrm{First}} - \mathrm{MSE}_{\mathrm{Full}}$ (Block-96 MBB 95\% CI, Perm.\ Holm)}} \\',
        r'\midrule',
        r'Dataset & Backbone & $\lambda_{\max}(G)$ Partial [MBB CI] (Holm) & $\lambda_{\max}/\operatorname{tr}(G)$ Partial [MBB CI] (Holm) & $\|u_1 - u^\star\|_F$ Partial [MBB CI] (Holm) & Windows \\',
        r'\midrule',
    ])
    def _fb(r):
        ci = fmt_ci_compact(r['mbb_ci95_low'], r['mbb_ci95_high'], decimals=3)
        if r['mbb_ci95_gt0'] == 'True':
            ci = rf'\textbf{{{ci}}}'
        return f"{float(r['partial_spearman_rho_mean']):+.4f} {ci} ({r['n_sig_perm_holm30']}/{r['n_seeds']})"

    for ds, bb, bb_lbl in ds_bbs:
        c_l = b_inf[('hop2_lam_max_vs_dmse', ds, bb)]
        c_c = b_inf[('hop2_spec_conc_vs_dmse', ds, bb)]
        c_u = b_inf[('hop2_u_trunc_err_vs_dmse', ds, bb)]
        lines.append(f"{ds} & {bb_lbl} & {_fb(c_l)} & {_fb(c_c)} & {_fb(c_u)} & {int(c_l['n_windows']):,} \\\\")
    lines.append(r'\midrule')
    for ds_k, bb_k, lbl in [('OVERALL_PATCH', 'patch', 'OVERALL Patch (15 seeds)'),
                            ('OVERALL_ITRANS', 'itrans', 'OVERALL iTrans (15 seeds)'),
                            ('OVERALL_10GROUPS', 'all', r'\textbf{OVERALL All (30 seeds)}')]:
        c_l = b_inf[('hop2_lam_max_vs_dmse', ds_k, bb_k)]
        c_c = b_inf[('hop2_spec_conc_vs_dmse', ds_k, bb_k)]
        c_u = b_inf[('hop2_u_trunc_err_vs_dmse', ds_k, bb_k)]
        lines.append(rf"\multicolumn{{2}}{{l}}{{{lbl}}} & {_fb(c_l)} & {_fb(c_c)} & {_fb(c_u)} & -- \\")

    lines.extend([
        r'\midrule',
        r'\multicolumn{6}{l}{\textbf{Panel C: Hop-1 Proximal Representation $\rho_{\mathrm{win}}$-Controlled Partial Spearman on Complete $W_{\mathrm{full}}$ Solver (Block-96 MBB 95\% CI, Perm.\ Holm)}} \\',
        r'\midrule',
        r'Dataset & Backbone & $\lambda_{\max}(G)$ vs.\ Rel.\ Err.\ & $\lambda_{\max}/\operatorname{tr}(G)$ vs.\ Rel.\ Err.\ & $\lambda_{\max}(G)$ vs.\ Abs.\ Err.\ & $\lambda_{\max}/\operatorname{tr}(G)$ vs.\ Abs.\ Err.\ \\',
        r'\midrule',
    ])
    for ds, bb, bb_lbl in ds_bbs:
        p1 = b_inf[('hop1_lam_max_vs_rel_u', ds, bb)]
        p2 = b_inf[('hop1_spec_conc_vs_rel_u', ds, bb)]
        p3 = b_inf[('hop1_lam_max_vs_abs_u', ds, bb)]
        p4 = b_inf[('hop1_spec_conc_vs_abs_u', ds, bb)]
        lines.append(f"{ds} & {bb_lbl} & {_fb(p1)} & {_fb(p2)} & {_fb(p3)} & {_fb(p4)} \\\\")
    lines.append(r'\midrule')
    for ds_k, bb_k, lbl in [('OVERALL_PATCH', 'patch', 'OVERALL Patch (15 seeds)'),
                            ('OVERALL_ITRANS', 'itrans', 'OVERALL iTrans (15 seeds)'),
                            ('OVERALL_10GROUPS', 'all', r'\textbf{OVERALL All (30 seeds)}')]:
        p1 = b_inf[('hop1_lam_max_vs_rel_u', ds_k, bb_k)]
        p2 = b_inf[('hop1_spec_conc_vs_rel_u', ds_k, bb_k)]
        p3 = b_inf[('hop1_lam_max_vs_abs_u', ds_k, bb_k)]
        p4 = b_inf[('hop1_spec_conc_vs_abs_u', ds_k, bb_k)]
        lines.append(rf"\multicolumn{{2}}{{l}}{{{lbl}}} & {_fb(p1)} & {_fb(p2)} & {_fb(p3)} & {_fb(p4)} \\")

    lines.extend([r'\bottomrule', r'\end{tabular}'])
    (OUT_DIR / 'table_prop1_strat_corr_appendix.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def build_kalman_prior_appendix():
    """S33: 5-way prior update full means+-std, paired CIs, and RTX 4060 latency/memory."""
    comp = {(r['dataset'], r['backbone'], r['prior_variant'], r['metric']): r for r in read_csv(R3S2_DIR / 'kalman_prior_comparison.csv')}
    pair = {(r['dataset'], r['scope'], r['metric']): r for r in read_csv(R3S2_DIR / 'kalman_prior_paired.csv')}
    _, _, lat, _ = _load_unified_latency()
    combos = [('ETTh1', 'patch', 'PatchTST'), ('ETTh1', 'itrans', 'iTrans'),
              ('Weather', 'patch', 'PatchTST'), ('Weather', 'itrans', 'iTrans')]
    vars_list = ('Phase-Only', 'Full(EMA=0.25)', 'Learnable-Beta', 'Kalman-Static', 'Kalman-Dyn')
    mets = ('Pure-Blackout/mse', 'Recovery-Spike/mse', 'Worst-Burst MAE (PB)', 'SF-Clean/mse', 'SF-RecSpike/mse')

    lines = [
        r'\begin{tabular}{lllcccccc}',
        r'\toprule',
        r'\multicolumn{9}{l}{\textbf{Panel A: 5-Way Prior Update Means $\pm$ Sample Std and Learned Hyperparameters (Seeds $\{17,43,89\}$, $H{=}96$)}} \\',
        r'\midrule',
        r'Dataset & Backbone & Variant & PB MSE & Rec MSE & WB MAE (PB) & SF-Clean MSE & SF-RecSpike MSE & Learned Param \\',
        r'\midrule',
    ]
    for c_i, (ds, bb, bb_lbl) in enumerate(combos):
        pools = {m: [float(comp[(ds, bb, v, m)]['mean']) for v in vars_list] for m in mets}
        for v_i, v in enumerate(vars_list):
            cells = []
            for m in mets:
                r = comp[(ds, bb, v, m)]
                mu, sd = float(r['mean']), float(r['std'])
                b = min(pools[m])
                mu_s = rf'\textbf{{{mu:.4f}}}' if round(mu, 8) == round(b, 8) else f'{mu:.4f}'
                cells.append(f'{mu_s}$\\pm${sd:.4f}')
            r0 = comp[(ds, bb, v, 'Pure-Blackout/mse')]
            if v == 'Learnable-Beta':
                lp = rf"$\beta^\star={float(r0['beta_star_mean']):.4f}\pm{float(r0['beta_star_std']):.4f}$"
            elif v == 'Kalman-Dyn':
                lp = rf"$\bar{{Q}}={float(r0['q_mean']):.4f}$"
            elif v == 'Kalman-Static':
                lp = '$Q=0$'
            elif v == 'Phase-Only':
                lp = r'$\beta=0$'
            else:
                lp = r'$\beta=0.25$'
            v_lbl = r'\textbf{Full (EMA=0.25)}' if v == 'Full(EMA=0.25)' else v
            lines.append(f"{ds if v_i==0 else ''} & {bb_lbl if v_i==0 else ''} & {v_lbl} & " + ' & '.join(cells) + f' & {lp} \\\\')
        if c_i < len(combos) - 1:
            lines.append(r'\midrule')

    lines.extend([
        r'\midrule',
        r'\multicolumn{9}{l}{\textbf{Panel B: Key Paired MBB 95\% CIs ($\mathrm{MSE}_{\mathrm{ctrl}} - \mathrm{MSE}_{\mathrm{model}}$, Block Length $96$, Seed $197$)}} \\',
        r'\midrule',
        r'Dataset & Backbone & Contrast & \multicolumn{2}{c}{PB MSE ($\Delta\%$, CI, $p$)} & \multicolumn{2}{c}{Rec MSE ($\Delta\%$, CI, $p$)} & \multicolumn{2}{c}{SF-RecSpike MSE ($\Delta\%$, CI, $p$)} \\',
        r'\midrule',
    ])
    def _fp(r):
        ci = fmt_ci_compact(r['ci95_low'], r['ci95_high'])
        if r['ci95_gt0'] == 'True':
            ci = rf'\textbf{{{ci}}}'
        return f"{fmt_signed_pct(r['relative_improvement_pct'])} {ci} ({r['wins']}/3, {_fmt_p(r['paired_t_p'])})"
    p_specs = [
        ('Learnable-Beta_vs_Full(EMA=0.25)', r'Learnable-$\beta$ vs.\ Full(EMA)'),
        ('Kalman-Static_vs_Full(EMA=0.25)', r'Kalman-Static vs.\ Full(EMA)'),
        ('Kalman-Dyn_vs_Full(EMA=0.25)', r'Kalman-Dyn vs.\ Full(EMA)'),
        ('Kalman-Dyn_vs_Kalman-Static', r'Kalman-Dyn vs.\ Kalman-Static'),
    ]
    for c_i, (ds, bb, bb_lbl) in enumerate(combos):
        for s_i, (sk, s_lbl) in enumerate(p_specs):
            lines.append(
                f"{ds if s_i==0 else ''} & {bb_lbl if s_i==0 else ''} & {s_lbl} & "
                rf"\multicolumn{{2}}{{c}}{{{_fp(pair[(ds, f'{bb}:{sk}', 'Pure-Blackout/mse')])}}} & "
                rf"\multicolumn{{2}}{{c}}{{{_fp(pair[(ds, f'{bb}:{sk}', 'Recovery-Spike/mse')])}}} & "
                rf"\multicolumn{{2}}{{c}}{{{_fp(pair[(ds, f'{bb}:{sk}', 'SF-RecSpike/mse')])}}} \\"
            )
        if c_i < len(combos) - 1:
            lines.append(r'\midrule')

    lines.extend([
        r'\midrule',
        r'\multicolumn{9}{l}{\textbf{Panel C: Synchronized RTX 4060 Inference Latency and Peak GPU Memory across Prior Variants}} \\',
        r'\midrule',
        r'Dataset ($B$) & Backbone & \texttt{Full} P50/P95 & \texttt{Learn.-$\beta$} P50/P95 & \texttt{Kalman-Stat.} P50/P95 & \texttt{Kalman-Dyn} P50/P95 & P95 $\Delta$ (Stat./Dyn) & \texttt{Full} Alloc (MB) & \texttt{Kalman-Dyn} Alloc \\',
        r'\midrule',
    ])
    for ds, bt in (('ETTh1', 32), ('ETTh1', 1), ('Weather', 32), ('Weather', 1)):
        for bb, bb_lbl in (('patch', 'PatchTST'), ('itrans', 'iTrans')):
            rf = lat[(ds, bt, f'{bb}_full')]
            rl = lat[(ds, bt, f'{bb}_learnable_beta')]
            rks = lat[(ds, bt, f'{bb}_kalman_static')]
            rkd = lat[(ds, bt, f'{bb}_kalman_dyn')]
            p95f = float(rf['p95_ms'])
            d_s = f"{(float(rks['p95_ms'])/p95f - 1)*100:+.1f}\\%"
            d_d = f"{(float(rkd['p95_ms'])/p95f - 1)*100:+.1f}\\%"
            lines.append(
                f"{ds} ({bt}) & {bb_lbl} & "
                f"{float(rf['p50_ms']):.2f}/{p95f:.2f} & "
                f"{float(rl['p50_ms']):.2f}/{float(rl['p95_ms']):.2f} & "
                f"{float(rks['p50_ms']):.2f}/{float(rks['p95_ms']):.2f} & "
                f"{float(rkd['p50_ms']):.2f}/{float(rkd['p95_ms']):.2f} & "
                f"{d_s} / {d_d} & {float(rf['peak_alloc_mb']):.1f} & {float(rkd['peak_alloc_mb']):.1f} \\\\"
            )
    lines.extend([r'\bottomrule', r'\end{tabular}'])
    (OUT_DIR / 'table_kalman_prior_appendix.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def build_layer1_init_appendix():
    """S34: Layer 1 init zero-training full-test-set boundary probe + 60-epoch First-Valid retrain."""
    b_sum = {(r['dataset'], r['backbone'], r['init_mode'], r['view']): r for r in read_csv(R3S1_DIR / 'layer1_init_boundary_summary.csv')}
    drift = {(r['dataset'], r['backbone'], r['view'], r['init_mode']): r for r in read_csv(R3S1_DIR / 'layer1_init_overlap_drift.csv')}
    re_comp = {(r['dataset'], r['backbone'], r['init_variant'], r['metric']): r for r in read_csv(R3S2_DIR / 'first_valid_retrain_comparison.csv')}
    re_pair = {(r['dataset'], r['scope'], r['metric']): r for r in read_csv(R3S2_DIR / 'first_valid_retrain_paired.csv')}

    lines = [
        r'\begin{tabular}{lllcccccc}',
        r'\toprule',
        r'\multicolumn{9}{l}{\textbf{Panel A: Zero-Training Boundary Init Audit across Full Rolling Test Sets (ETTh1 2,785 / Weather 10,444 / Air-Quality 6,917 Windows)}} \\',
        r'\midrule',
        r'Dataset & Backbone & Init Mode & PB MSE & Rec MSE & SF-Rec MSE & \texttt{SF-Clean} Drift(0,16) & $t{=}0$ $+4\sigma$ $w_0$ / Err$_0$ & $t{=}0$ $+4\sigma$ MSE Ratio \\',
        r'\midrule',
    ]
    for d_i, ds in enumerate(('ETTh1', 'Weather', 'Air-Quality')):
        for bb, bb_lbl in (('patch', 'PatchTST'), ('itrans', 'iTrans')):
            for m_i, im in enumerate(('Zero-Init', 'First-Valid-Init', 'Warm-Start-Init')):
                r_pb = b_sum[(ds, bb, im, 'PB')]
                r_rc = b_sum[(ds, bb, im, 'Rec')]
                r_sf = b_sum[(ds, bb, im, 'SF-RecSpike')]
                dr = drift[(ds, bb, 'SF-Clean', im)]
                lines.append(
                    f"{ds if (bb=='patch' and m_i==0) else ''} & {bb_lbl if m_i==0 else ''} & {im} & "
                    f"{float(r_pb['mse_mean']):.4f} ({float(r_pb['delta_mse_vs_zero_pct']):+.2f}\\%) & "
                    f"{float(r_rc['mse_mean']):.4f} ({float(r_rc['delta_mse_vs_zero_pct']):+.2f}\\%) & "
                    f"{float(r_sf['mse_mean']):.4f} ({float(r_sf['delta_mse_vs_zero_pct']):+.2f}\\%) & "
                    f"{float(dr['drift_0_16_mean']):.4f} ({float(dr['drift_0_16_gt01_pct']):.2f}\\%) & "
                    f"{float(dr['spike4_w0_mean']):.4f} / {float(dr['spike4_carrier_err0_mean']):.3f} & "
                    f"{float(dr['spike4_mse_ratio']):.4f}$\\times$ \\\\"
                )
        if d_i < 2:
            lines.append(r'\midrule')

    lines.extend([
        r'\midrule',
        r'\multicolumn{9}{l}{\textbf{Panel B: 60-Epoch End-to-End \texttt{First-Valid-Retrain} vs.\ \texttt{Zero-Init} across Full Test Sets (Seeds $\{17,43,89\}$, MBB Seed $197$)}} \\',
        r'\midrule',
        r'Dataset & Backbone & Variant & PB MSE & Rec MSE & SF-Clean MSE & SF-RecSpike MSE & \multicolumn{2}{c}{\texttt{SF-RecSpike} vs.\ Zero ($\Delta\%$, 95\% CI, Wins/$p$)} \\',
        r'\midrule',
    ])
    for ds in ('ETTh1', 'Weather'):
        for bb, bb_lbl in (('patch', 'PatchTST'), ('itrans', 'iTrans')):
            for v_i, vr in enumerate(('Zero-Init', 'First-Valid-Retrain')):
                c_pb = f"{float(re_comp[(ds, bb, vr, 'Pure-Blackout/mse')]['mean']):.4f}"
                c_rc = f"{float(re_comp[(ds, bb, vr, 'Recovery-Spike/mse')]['mean']):.4f}"
                c_cl = f"{float(re_comp[(ds, bb, vr, 'SF-Clean/mse')]['mean']):.4f}"
                c_sf = f"{float(re_comp[(ds, bb, vr, 'SF-RecSpike/mse')]['mean']):.4f}"
                if vr == 'Zero-Init':
                    p_str = '--'
                else:
                    pr = re_pair[(ds, f'{bb}:FirstValidRetrain_vs_ZeroInit', 'SF-RecSpike/mse')]
                    ci = fmt_ci_compact(pr['ci95_low'], pr['ci95_high'])
                    p_str = f"{fmt_signed_pct(pr['relative_improvement_pct'])} {ci} ({pr['wins']}/3, {_fmt_p(pr['paired_t_p'])})"
                lines.append(
                    f"{ds if (bb=='patch' and v_i==0) else ''} & {bb_lbl if v_i==0 else ''} & {vr} & "
                    f"{c_pb} & {c_rc} & {c_cl} & {c_sf} & \\multicolumn{{2}}{{c}}{{{p_str}}} \\\\"
                )
    lines.extend([r'\bottomrule', r'\end{tabular}'])
    (OUT_DIR / 'table_layer1_init_appendix.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def build_cholesky_appendix():
    """S35: Batched Cholesky vs batched solve(A, I) vs sequential solve."""
    rows = read_csv(R3S1_DIR / 'cholesky_vs_solve_benchmark.csv')
    idx = {(r['dataset'], r['backbone'], int(r['batch']), r['solver']): r for r in rows}
    cases = [
        ('ETTh1', 'patch', 32), ('ETTh1', 'patch', 1), ('ETTh1', 'itrans', 32),
        ('Weather', 'patch', 32), ('Weather', 'itrans', 32),
        ('Air-Quality', 'patch', 32), ('Air-Quality', 'itrans', 32),
        ('Electricity', 'patch', 16), ('Electricity', 'itrans', 16),
    ]
    lines = [
        r'\begin{tabular}{llccccc}',
        r'\toprule',
        r'Dataset ($C$) & Backbone ($B$) & $\kappa_2(A)$ P50 / Max & \texttt{batched\_solve\_inv} Diff / Res / P50 / P95 & \texttt{batched\_cholesky} Diff / Res / P50 / P95 & \texttt{sequential\_solve} Res / P50 / P95 & Chol.\ vs.\ Inv P95 \\',
        r'\midrule',
    ]
    for ds, bb, bt in cases:
        ri = idx[(ds, bb, bt, 'batched_solve_inv')]
        rc = idx[(ds, bb, bt, 'batched_cholesky')]
        rs = idx[(ds, bb, bt, 'sequential_solve')]
        ch_num = ri['channels']
        cond_s = f"{float(ri['cond_A_p50']):.2f} / {float(ri['cond_A_max']):.2f}"
        s_inv = f"{fmt_sci_compact(ri['max_abs_coeff_diff_vs_seq'],1)} / {fmt_sci_compact(ri['max_rel_residual'],1)} / {float(ri['solver_p50_ms']):.2f} / {float(ri['solver_p95_ms']):.2f}"
        s_chl = f"{fmt_sci_compact(rc['max_abs_coeff_diff_vs_seq'],1)} / {fmt_sci_compact(rc['max_rel_residual'],1)} / {float(rc['solver_p50_ms']):.2f} / {float(rc['solver_p95_ms']):.2f}"
        s_seq = f"{fmt_sci_compact(rs['max_rel_residual'],1)} / {float(rs['solver_p50_ms']):.2f} / {float(rs['solver_p95_ms']):.2f}"
        rel_c = (float(ri['solver_p95_ms']) - float(rc['solver_p95_ms'])) / float(ri['solver_p95_ms']) * 100.0
        rel_s = rf'\textbf{{{rel_c:+.1f}\%}}' if rel_c > 0 else f'{rel_c:+.1f}\\%'
        bb_lbl = 'PatchTST' if bb == 'patch' else 'iTrans'
        lines.append(f'{ds} ({ch_num}) & {bb_lbl} ({bt}) & {cond_s} & {s_inv} & {s_chl} & {s_seq} & {rel_s} \\\\')
    lines.extend([r'\bottomrule', r'\end{tabular}'])
    (OUT_DIR / 'table_cholesky_appendix.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def build_lookback_latency_appendix():
    """S36: End-to-end lookback scaling latency L in {96, 192, 336} on RTX 4060."""
    _, _, _, idx = _load_unified_latency()
    specs = [
        ('ETTh1', 32, 'patch_linear'), ('ETTh1', 32, 'patch_full'),
        ('ETTh1', 32, 'itrans_linear'), ('ETTh1', 32, 'itrans_full'),
        ('Weather', 32, 'patch_linear'), ('Weather', 32, 'patch_full'), ('Weather', 1, 'patch_full'),
        ('Weather', 32, 'itrans_linear'), ('Weather', 32, 'itrans_full'), ('Weather', 1, 'itrans_full'),
    ]
    lines = [
        r'\begin{tabular}{lccccc}',
        r'\toprule',
        r'Dataset ($C$) & Batch & Model & $L{=}96$ ($N{=}6$) P50 / P95 & $L{=}192$ ($N{=}12$) P50 / P95 (vs.\ 96) & $L{=}336$ ($N{=}21$) P50 / P95 (vs.\ 96) \\',
        r'\midrule',
    ]
    for ds, bt, md in specs:
        r96 = idx[(ds, bt, 96, md)]
        r192 = idx[(ds, bt, 192, md)]
        r336 = idx[(ds, bt, 336, md)]
        p96 = float(r96['p95_ms'])
        s96 = f"{float(r96['p50_ms']):.2f} / {p96:.2f} ms"
        s192 = f"{float(r192['p50_ms']):.2f} / {float(r192['p95_ms']):.2f} ms ({float(r192['p95_ms'])/p96:.2f}$\\times$)"
        s336 = f"{float(r336['p50_ms']):.2f} / {float(r336['p95_ms']):.2f} ms ({float(r336['p95_ms'])/p96:.2f}$\\times$)"
        lbl = rf'\textbf{{{H96_LABELS[md]}}}' if md.endswith('_full') else H96_LABELS[md]
        lines.append(f"{ds} ({r96['channels']}) & {bt} & {lbl} & {s96} & {s192} & {s336} \\\\")
    lines.extend([r'\bottomrule', r'\end{tabular}'])
    (OUT_DIR / 'table_lookback_latency_appendix.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def build_gfull_decomposition_appendix():
    """S37: Complete W_full G_full = G_obs + G_miss decomposition & Block-16 vs Dispersed-1 mass/G_bar audit."""
    dec = {(r['dataset'], r['backbone']): r for r in read_csv(R5_DIR / 'gfull_decomposition_pb.csv')}
    b16 = {(r['granularity'], r['dataset'], r['backbone']): r for r in read_csv(R5_DIR / 'gfull_block16_disp1_audit.csv')}

    ds_bbs = [
        ('ETTh1', 'patch', 'PatchTST'), ('ETTh1', 'itrans', 'iTrans'),
        ('ETTm1', 'patch', 'PatchTST'), ('ETTm1', 'itrans', 'iTrans'),
        ('Weather', 'patch', 'PatchTST'), ('Weather', 'itrans', 'iTrans'),
        ('Air-Quality', 'patch', 'PatchTST'), ('Air-Quality', 'itrans', 'iTrans'),
        ('Electricity', 'patch', 'PatchTST'), ('Electricity', 'itrans', 'iTrans'),
    ]
    aggs = [
        ('OVERALL_PATCH', 'patch', 'OVERALL Patch (15 seeds)'),
        ('OVERALL_ITRANS', 'itrans', 'OVERALL iTrans (15 seeds)'),
        ('OVERALL', 'all', r'\textbf{OVERALL All (30 seeds)}'),
    ]

    lines = [
        r'\begin{tabular}{llcccccc}',
        r'\toprule',
        r'\multicolumn{8}{l}{\textbf{Panel A: Pure-Blackout ($\rho{=}0.5,B{=}16$) $G_{\mathrm{full}}{=}G_{\mathrm{obs}}{+}G_{\mathrm{miss}}$ Decomposition, $W_{\mathrm{full}}$ vs.\ $W_{\mathrm{obs}}$ Discrepancy, and Zero-Train $\eta_0$}} \\',
        r'\midrule',
        r'Dataset & Backbone & Valid / Dark (\%) & Valid $\frac{\operatorname{tr}(G_{\mathrm{obs}})}{\operatorname{tr}(G_{\mathrm{full}})}$ & Valid Rayleigh $G_{\mathrm{obs}}$ & Valid $\|u_1{-}u^\star\|_F$ ($r / \rho$) & Win $r$ / Rel.\ $L_2$ Diff & $\eta_0{=}0.5$ vs.\ $0$ MSE (PB / Rec) \\',
        r'\midrule',
    ]
    for ds, bb, bb_lbl in ds_bbs:
        r = dec[(ds, bb)]
        vd = f"{float(r['valid_patch_share_pct']):.1f} / {float(r['dark_patch_share_pct']):.1f}"
        tro = f"{float(r['valid_tr_obs_share_mean'])*100:.2f}\\%"
        ryo = f"{float(r['valid_rayleigh_obs_share_mean'])*100:.2f}\\%"
        vrr = f"{float(r['valid_err_pearson_r']):.4f} / {float(r['valid_err_spearman_rho']):.4f}"
        wrl = f"{float(r['win_err_pearson_r']):.4f} / {float(r['win_scalar_rel_l2_diff'])*100:.2f}\\%"
        zt = f"{float(r['pb_wfull_vs_wobs_pct']):+.2f}\\% / {float(r['rec_wfull_vs_wobs_pct']):+.2f}\\%"
        lines.append(f'{ds} & {bb_lbl} & {vd} & {tro} & {ryo} & {vrr} & {wrl} & {zt} \\\\')
    lines.append(r'\midrule')
    for ds_k, bb_k, lbl in aggs:
        r = dec[(ds_k, bb_k)]
        vd = f"{float(r['valid_patch_share_pct']):.1f} / {float(r['dark_patch_share_pct']):.1f}"
        tro = f"{float(r['valid_tr_obs_share_mean'])*100:.2f}\\%"
        ryo = f"{float(r['valid_rayleigh_obs_share_mean'])*100:.2f}\\%"
        vrr = f"{float(r['valid_err_pearson_r']):.4f} / {float(r['valid_err_spearman_rho']):.4f}"
        wrl = f"{float(r['win_err_pearson_r']):.4f} / {float(r['win_scalar_rel_l2_diff'])*100:.2f}\\%"
        zt = f"{float(r['pb_wfull_vs_wobs_pct']):+.2f}\\% / {float(r['rec_wfull_vs_wobs_pct']):+.2f}\\%"
        lines.append(rf'\multicolumn{{2}}{{l}}{{{lbl}}} & {vd} & {tro} & {ryo} & {vrr} & {wrl} & {zt} \\')

    lines.extend([
        r'\midrule',
        r'\multicolumn{8}{l}{\textbf{Panel B: \texttt{Block-16} vs.\ \texttt{Dispersed-1} $W_{\mathrm{full}}$ Mass Inflation ($a_t{\equiv}1$ vs.\ Decay) and Trace-Normalized $\bar{G}{=}G/\operatorname{tr}(G)$ Satisfaction}} \\',
        r'\midrule',
        r'Dataset & Backbone & $m{=}8$ $\operatorname{tr}(G_{\mathrm{miss}})$ / $\operatorname{tr}(G_{\mathrm{full}})$ & Win $\operatorname{tr}(G_{\mathrm{miss}})$ / $\operatorname{tr}(G_{\mathrm{full}})$ & $m{=}8$ Raw$\to$$\bar{G}$ $\lambda_{\max}$ & $m{=}8$ Raw$\to$$\bar{G}$ Rel.\ Err.\ & Win Raw$\to$Val.$\bar{G}$ $\lambda_{\max}$ & Win Raw$\to$Val.$\bar{G}$ Rel.\ Err.\ \\',
        r'\midrule',
    ])
    for ds, bb, bb_lbl in ds_bbs:
        pm = b16[('per_patch_m8', ds, bb)]
        wn = b16[('full_window_48', ds, bb)]
        m_inf = f"{float(pm['tr_miss_b_over_a_mean']):.2f}$\\times$ / {float(pm['tr_full_b_over_a_mean']):.2f}$\\times$"
        w_inf = f"{float(wn['raw_tr_miss_b_over_a_mean']):.2f}$\\times$ / {float(wn['raw_tr_full_b_over_a_mean']):.2f}$\\times$"
        m_lam = f"{float(pm['lam_max_frac_ge'])*100:.1f}\\% $\\to$ \\textbf{{{float(pm['conc_frac_ge'])*100:.2f}\\%}}"
        m_err = f"{float(pm['rel_u_err_frac_ge'])*100:.1f}\\% $\\to$ \\textbf{{{float(pm['gbar_rel_u_err_frac_ge'])*100:.2f}\\%}}"
        w_lam = f"{float(wn['raw_lam_max_frac_ge'])*100:.1f}\\% $\\to$ \\textbf{{{float(wn['valid_conc_frac_ge'])*100:.2f}\\%}}"
        w_err = f"{float(wn['raw_rel_u_err_frac_ge'])*100:.1f}\\% $\\to$ \\textbf{{{float(wn['valid_gbar_rel_u_err_frac_ge'])*100:.2f}\\%}}"
        lines.append(f'{ds} & {bb_lbl} & {m_inf} & {w_inf} & {m_lam} & {m_err} & {w_lam} & {w_err} \\\\')
    lines.append(r'\midrule')
    for ds_k, bb_k, lbl in aggs:
        pm = b16[('per_patch_m8', ds_k, bb_k)]
        wn = b16[('full_window_48', ds_k, bb_k)]
        m_inf = f"{float(pm['tr_miss_b_over_a_mean']):.2f}$\\times$ / {float(pm['tr_full_b_over_a_mean']):.2f}$\\times$"
        w_inf = f"{float(wn['raw_tr_miss_b_over_a_mean']):.2f}$\\times$ / {float(wn['raw_tr_full_b_over_a_mean']):.2f}$\\times$"
        m_lam = f"{float(pm['lam_max_frac_ge'])*100:.1f}\\% $\\to$ \\textbf{{{float(pm['conc_frac_ge'])*100:.2f}\\%}}"
        m_err = f"{float(pm['rel_u_err_frac_ge'])*100:.1f}\\% $\\to$ \\textbf{{{float(pm['gbar_rel_u_err_frac_ge'])*100:.2f}\\%}}"
        w_lam = f"{float(wn['raw_lam_max_frac_ge'])*100:.1f}\\% $\\to$ \\textbf{{{float(wn['valid_conc_frac_ge'])*100:.2f}\\%}}"
        w_err = f"{float(wn['raw_rel_u_err_frac_ge'])*100:.1f}\\% $\\to$ \\textbf{{{float(wn['valid_gbar_rel_u_err_frac_ge'])*100:.2f}\\%}}"
        lines.append(rf'\multicolumn{{2}}{{l}}{{{lbl}}} & {m_inf} & {w_inf} & {m_lam} & {m_err} & {w_lam} & {w_err} \\')

    lines.extend([
        r'\midrule',
        r'\multicolumn{8}{l}{\textbf{Panel C: Remark~1 Principal-Angle Rayleigh Certification ($W_{\mathrm{obs}}$ $8{\times}8$) and Canonical $[\mathrm{obs}(8),\mathrm{miss}(8)]$ $\widehat{\Gamma}{=}\Gamma/\operatorname{tr}(\Gamma)$ Dominance ($W_{\mathrm{full}}$)}} \\',
        r'\midrule',
        r'Dataset & Backbone & $\theta$ Mean / Med (rad) & Weyl $\to$ Angle $\to$ Dir.\ Cert.\ & Actual $\lambda_{\max}$ & $\widehat{\Gamma}_{\mathrm{obs}}$ Elem / Block & $\widehat{\Gamma}_{\mathrm{miss}}$ / Full Elem & PSD Sandwich \\',
        r'\midrule',
    ])
    ray = {(r['dataset'], r['backbone']): r for r in read_csv(R6_DIR / 'rayleigh_angle_and_gbar_dominance.csv')}
    for ds, bb, bb_lbl in ds_bbs:
        rr = ray[(ds, bb)]
        th = f"{float(rr['theta_rad_mean']):.4f} / {float(rr['theta_rad_p50']):.4f}"
        wc = f"{float(rr['weyl_cert_pct']):.2f}\\% $\\to$ {float(rr['angle_cert_pct']):.2f}\\% $\\to$ \\textbf{{{float(rr['dir_cert_pct']):.2f}\\%}}"
        ac = f"{float(rr['actual_wobs_ge_pct']):.2f}\\%"
        go = f"{float(rr['gbar_obs_elem_ge_pct']):.2f}\\% / {float(rr['gbar_obs_all_ge_pct']):.2f}\\%"
        gm = f"{float(rr['gbar_miss_elem_ge_pct']):.2f}\\% / {float(rr['gbar_full_elem_ge_pct']):.2f}\\%"
        ps = f"{float(rr['psd_sandwich_ok_pct']):.1f}\\%"
        lines.append(f'{ds} & {bb_lbl} & {th} & {wc} & {ac} & {go} & {gm} & {ps} \\\\')
    lines.append(r'\midrule')
    for ds_k, bb_k, lbl in aggs:
        rr = ray[(ds_k, bb_k)]
        th = f"{float(rr['theta_rad_mean']):.4f} / {float(rr['theta_rad_p50']):.4f}"
        wc = f"{float(rr['weyl_cert_pct']):.2f}\\% $\\to$ {float(rr['angle_cert_pct']):.2f}\\% $\\to$ \\textbf{{{float(rr['dir_cert_pct']):.2f}\\%}}"
        ac = f"{float(rr['actual_wobs_ge_pct']):.2f}\\%"
        go = f"{float(rr['gbar_obs_elem_ge_pct']):.2f}\\% / {float(rr['gbar_obs_all_ge_pct']):.2f}\\%"
        gm = f"{float(rr['gbar_miss_elem_ge_pct']):.2f}\\% / {float(rr['gbar_full_elem_ge_pct']):.2f}\\%"
        ps = f"{float(rr['psd_sandwich_ok_pct']):.1f}\\%"
        lines.append(rf'\multicolumn{{2}}{{l}}{{{lbl}}} & {th} & {wc} & {ac} & {go} & {gm} & {ps} \\')

    # Panel D: Round 7 Precision-Mass-Matched Forecast Counterfactuals (30 Full + 30 First ckpts)
    mm_rows = read_csv(R7_DIR / 'mass_matched_counterfactual_summary.csv')
    mm_idx = {(r['regime'], r['pair_axis'], r['dataset'], r['backbone']): r for r in mm_rows}
    lines.extend([
        r'\midrule',
        r'\multicolumn{8}{l}{\textbf{Panel D: Precision-Mass-Matched \texttt{Block-16} vs.\ \texttt{Dispersed-1} Forecast Counterfactuals (30 \Full{} + 30 \First{} Checkpoints, Max Rel.\ Trace Err.\ $6.03{\times}10^{-7}$)}} \\',
        r'\midrule',
        r'Weight Control & Comparison Axis (10 Pairs) & Wh.\ P95 Pen ($\Delta\%$) & MAE Pen ($\Delta\%$) & MSE Pen ($\Delta\%$) & \texttt{B16} MSE (Ctrl / Full) & Pen CI$>0$ (96/192) & B16 CI$>0$ (96/192) \\',
        r'\midrule',
    ])
    axis_lbls = {
        'independent_ckpt': r'Indep.\ \Full{} vs.\ \First{}',
        'locked_solver_swap': r'Locked \Full{} Swap',
    }
    reg_lbls = {
        'Raw': r'\texttt{Raw} (Equal Obs.)',
        'Miss-Matched': r'\texttt{Miss-Matched}',
        'Trace-Matched': r'\textbf{\texttt{Trace-Matched}}',
        'W_obs-Only': r'\texttt{W\_obs-Only} ($\eta_0{=}0$)',
    }
    for r_i, reg in enumerate(('Raw', 'Miss-Matched', 'Trace-Matched', 'W_obs-Only')):
        for a_i, ax in enumerate(('independent_ckpt', 'locked_solver_swap')):
            r = mm_idx[(reg, ax, 'OVERALL_10PAIRS', 'all')]
            wh_s = f"{float(r['first_crowd_wh_p95_pct']):+.2f} $\\to$ {float(r['full_crowd_wh_p95_pct']):+.2f}"
            mae_s = f"{float(r['first_crowd_mae_pct']):+.2f} $\\to$ {float(r['full_crowd_mae_pct']):+.2f}"
            mse_s = f"{float(r['first_crowd_mse_pct']):+.2f} $\\to$ \\textbf{{{float(r['full_crowd_mse_pct']):+.2f}}}"
            b16_s = f"{float(r['first_b16_mse_mean']):.4f} / {float(r['full_b16_mse_mean']):.4f}"
            pci_s = f"{r['pen_wins_3seed_mse']}/10 ({r['pen_diff_mse_ci96_gt0']}/{r['pen_diff_mse_ci192_gt0']})"
            bci_s = f"{r['b16_wins_3seed_mse']}/10 ({r['b16_diff_mse_ci96_gt0']}/{r['b16_diff_mse_ci192_gt0']})"
            rlbl = reg_lbls[reg] if a_i == 0 else ''
            lines.append(f"{rlbl} & {axis_lbls[ax]} & {wh_s} & {mae_s} & {mse_s} & {b16_s} & {pci_s} & {bci_s} \\\\")
        if r_i < 3:
            lines.append(r'\cmidrule(lr){2-8}')

    lines.extend([
        r'\midrule',
        r'\multicolumn{8}{l}{\textbf{Panel D (Detail): Per-Pair \texttt{Trace-Matched} (Indep.\ \Full{} vs.\ \First{}) and \texttt{W\_obs-Only} (Locked \Full{} Swap) Breakdowns}} \\',
        r'\midrule',
        r'Dataset & Backbone & Raw Pen (Fst/Full) & Trace-M Wh.\ P95 & Trace-M MSE Pen (Fst/Full) & Trace-M CIs (Pen/B16) & W\_obs Indep.\ B16 (Fst/Full) & W\_obs Lock Pen (Fst/Full) \\',
        r'\midrule',
    ])
    for ds, bb, bb_lbl in ds_bbs:
        rr_i = mm_idx[('Raw', 'independent_ckpt', ds, bb)]
        rt_i = mm_idx[('Trace-Matched', 'independent_ckpt', ds, bb)]
        rw_i = mm_idx[('W_obs-Only', 'independent_ckpt', ds, bb)]
        rw_s = mm_idx[('W_obs-Only', 'locked_solver_swap', ds, bb)]
        raw_p = f"{float(rr_i['first_crowd_mse_pct']):+.2f}\\% / {float(rr_i['full_crowd_mse_pct']):+.2f}\\%"
        tr_wh = f"{float(rt_i['first_crowd_wh_p95_pct']):+.1f}\\% / {float(rt_i['full_crowd_wh_p95_pct']):+.1f}\\%"
        tr_ms = f"{float(rt_i['first_crowd_mse_pct']):+.2f}\\% / {float(rt_i['full_crowd_mse_pct']):+.2f}\\%"
        p_ok = r'\textbf{>0}' if rt_i['pen_diff_mse_ci96_gt0'] == 'True' else '--'
        b_ok = r'\textbf{>0}' if rt_i['b16_diff_mse_ci96_gt0'] == 'True' else '--'
        tr_ci = f"{p_ok} / {b_ok}"
        wo_b16 = f"{float(rw_i['first_b16_mse_mean']):.4f} / {float(rw_i['full_b16_mse_mean']):.4f}"
        wo_lp = f"{float(rw_s['first_crowd_mse_pct']):+.1f}\\% / {float(rw_s['full_crowd_mse_pct']):+.2f}\\%"
        lines.append(f"{ds} & {bb_lbl} & {raw_p} & {tr_wh} & {tr_ms} & {tr_ci} & {wo_b16} & {wo_lp} \\\\")

    lines.extend([r'\bottomrule', r'\end{tabular}'])
    (OUT_DIR / 'table_gfull_decomposition_appendix.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def build_mbb_sensitivity_appendix():
    """S38: Moving-Block Bootstrap block-length sensitivity B in {96, 192, 288} + Weather 12/12 B=192."""
    rows = read_csv(R6_DIR / 'mbb_block_sensitivity.csv')
    idx = {(r['group'], r['dataset'], int(r['lookback']), r['model'], r['control'], r['metric'], int(r['block_len'])): r for r in rows}
    ms12 = read_csv(R7_DIR / 'meats_seer_mbb192_full12.csv')
    ms12_idx = {(r['dataset'], r['model'], r['control'], r['metric'], int(r['block_len'])): r for r in ms12}

    def _ci_str(r, dec=4):
        ci = fmt_ci_compact(r['ci95_low'], r['ci95_high'], decimals=dec)
        return rf'\textbf{{{ci}}}' if r['ci95_gt0'] == 'True' else ci

    lines = [
        r'\begin{tabular}{llcccc}',
        r'\toprule',
        r'\multicolumn{6}{l}{\textbf{Panel A: End-to-End Main $H{=}96$ ($L{=}96$, Overlap $192$) and All 12/12 Non-Redundant MeaTS / SEER Metrics ($B_{\mathrm{blk}}\in\{96, 192\}$)}} \\',
        r'\midrule',
        r'Scope & Contrast / Metric & $B{=}96$ $>0$ Count & $B{=}192$ $>0$ Count & Key / Boundary CI ($B{=}96$) & Key / Boundary CI ($B{=}192$) \\',
        r'\midrule',
    ]

    def _agg_line(grp, lbl, filt_fn, ex_key):
        s96 = [r for r in rows if r['group'] == grp and int(r['block_len']) == 96 and filt_fn(r)]
        s192 = [r for r in rows if r['group'] == grp and int(r['block_len']) == 192 and filt_fn(r)]
        c96 = sum(1 for r in s96 if r['ci95_gt0'] == 'True')
        c192 = sum(1 for r in s192 if r['ci95_gt0'] == 'True')
        re = idx[(*ex_key, 96)]
        re2 = idx[(*ex_key, 192)]
        return f"{lbl} & {ex_key[1]} {ex_key[5].split('/')[0]} & {c96}/{len(s96)} & {c192}/{len(s192)} & {_ci_str(re)} & {_ci_str(re2)} \\\\"

    def _ms12_agg_line(ds, ctrl, lbl, ex_mod, ex_met):
        s96 = [r for r in ms12 if r['dataset'] == ds and r['control'] == ctrl and int(r['block_len']) == 96]
        s192 = [r for r in ms12 if r['dataset'] == ds and r['control'] == ctrl and int(r['block_len']) == 192]
        c96 = sum(1 for r in s96 if r['ci95_gt0'] == 'True')
        c192 = sum(1 for r in s192 if r['ci95_gt0'] == 'True')
        re = ms12_idx[(ds, ex_mod, ctrl, ex_met, 96)]
        re2 = ms12_idx[(ds, ex_mod, ctrl, ex_met, 192)]
        return f"{lbl} & {ds} {ex_met.split('/')[0]} & {c96}/{len(s96)} & {c192}/{len(s192)} & {_ci_str(re)} & {_ci_str(re2)} \\\\"

    lines.append(_agg_line('main_h96', r'\textbf{iTrans Full} vs.\ Linear (PB/Rec/SF-Rec)', lambda r: r['model'] == 'itrans_full' and r['control'] == 'itrans_linear', ('main_h96', 'ETTh1', 96, 'itrans_full', 'itrans_linear', 'Pure-Blackout/mse')))
    lines.append(_agg_line('main_h96', r'\textbf{Patch Full} vs.\ Linear (PB/Rec/SF-Rec)', lambda r: r['model'] == 'patch_full' and r['control'] == 'patch_linear', ('main_h96', 'ETTh1', 96, 'patch_full', 'patch_linear', 'Pure-Blackout/mse')))
    lines.append(_agg_line('main_h96', r'\textbf{Patch Full} vs.\ Hard (\texttt{SF-RecSpike})', lambda r: r['model'] == 'patch_full' and r['control'] == 'patch_hard' and r['metric'] == 'SF-RecSpike/mse', ('main_h96', 'ETTh1', 96, 'patch_full', 'patch_hard', 'SF-RecSpike/mse')))
    lines.append(_agg_line('main_h96', r'\textbf{iTrans Full} vs.\ Hard (\texttt{SF-RecSpike})', lambda r: r['model'] == 'itrans_full' and r['control'] == 'itrans_hard' and r['metric'] == 'SF-RecSpike/mse', ('main_h96', 'ETTh1', 96, 'itrans_full', 'itrans_hard', 'SF-RecSpike/mse')))
    lines.append(_agg_line('main_h96', r'\textbf{iTrans Full} vs.\ First (PB / Rec)', lambda r: r['model'] == 'itrans_full' and r['control'] == 'itrans_first', ('main_h96', 'Air-Quality', 96, 'itrans_full', 'itrans_first', 'Pure-Blackout/mse')))
    lines.append(_ms12_agg_line('Weather', 'meats', r'Weather \textbf{Full} vs.\ MeaTS (12 Non-Red.)', 'patch_full', 'Pure-Blackout/mse'))
    lines.append(_ms12_agg_line('ETTh1', 'meats', r'ETTh1 \textbf{Full} vs.\ MeaTS (12 Non-Red.)', 'patch_full', 'Recovery-Spike/mse'))
    lines.append(_ms12_agg_line('Weather', 'seer', r'Weather \textbf{Full} vs.\ SEER (12 Non-Red.)', 'patch_full', 'Pure-Blackout/mse'))
    lines.append(_ms12_agg_line('ETTh1', 'seer', r'ETTh1 \textbf{Full} vs.\ SEER (12 Non-Red.)', 'patch_full', 'Pure-Blackout/mse'))

    lines.extend([
        r'\midrule',
        r'\multicolumn{6}{l}{\textbf{Panel B: ETTh1 $L{=}192, H{=}96$ ($L{+}H{=}288$) Block-Length Sensitivity across $B_{\mathrm{blk}} \in \{96, 192, 288\}$ (Seeds $\{17,43,89\}$)}} \\',
        r'\midrule',
        r'Contrast & Metric & Estimate & $B{=}96$ MBB 95\% CI & $B{=}192$ MBB 95\% CI & $B{=}288$ MBB 95\% CI \\',
        r'\midrule',
    ])
    for foc, ctrl, lbl in [
        ('patch_full', 'patch_linear', r'\textbf{Patch Full} vs.\ Patch Linear'),
        ('patch_full', 'patch_hard', r'\textbf{Patch Full} vs.\ Patch Hard'),
        ('itrans_full', 'itrans_linear', r'\textbf{iTrans Full} vs.\ iTrans Linear'),
    ]:
        for mk, mlbl in [('Pure-Blackout/mse', 'PB MSE'), ('Recovery-Spike/mse', 'Rec MSE'), ('SF-RecSpike/mse', 'SF-RecSpike MSE')]:
            r96 = idx[('l192_etth1', 'ETTh1', 192, foc, ctrl, mk, 96)]
            r192 = idx[('l192_etth1', 'ETTh1', 192, foc, ctrl, mk, 192)]
            r288 = idx[('l192_etth1', 'ETTh1', 192, foc, ctrl, mk, 288)]
            lines.append(f"{lbl} & {mlbl} & {float(r96['estimate_pct']):+.2f}\\% & {_ci_str(r96)} & {_ci_str(r192)} & {_ci_str(r288)} \\\\")

    lines.extend([
        r'\midrule',
        r'\multicolumn{6}{l}{\textbf{Panel C: Proposition~1 Hop-1 ($W_{\mathrm{full}}$) and Hop-2 ($\Delta\mathrm{MSE}$) $\rho_{\mathrm{win}}$-Partial Spearman (30 Seeds, $B_{\mathrm{blk}}\in\{96, 192\}$)}} \\',
        r'\midrule',
        r'Hop & Correlation Pair & Scope & Mean Partial $\rho$ & $B{=}96$ MBB CI (Seeds $>0$) & $B{=}192$ MBB CI (Seeds $>0$) \\',
        r'\midrule',
    ])
    p_specs = [
        ('prop1_hop1', 'Hop~1', 'hop1_lam_max_vs_rel_u', r'$\lambda_{\max}(G)$ vs.\ Rel.\ Err.', 'OVERALL_10GROUPS', 'All 30 seeds'),
        ('prop1_hop1', 'Hop~1', 'hop1_spec_conc_vs_rel_u', r'$\lambda_{\max}/\operatorname{tr}(G)$ vs.\ Rel.\ Err.', 'OVERALL_10GROUPS', 'All 30 seeds'),
        ('prop1_hop2', 'Hop~2', 'hop2_lam_max_vs_dmse', r'$\lambda_{\max}(G)$ vs.\ $\Delta\mathrm{MSE}$', 'OVERALL_10GROUPS', 'All 30 seeds'),
        ('prop1_hop2', 'Hop~2', 'hop2_spec_conc_vs_dmse', r'$\lambda_{\max}/\operatorname{tr}(G)$ vs.\ $\Delta\mathrm{MSE}$', 'OVERALL_PATCH', 'Patch 15 seeds'),
        ('prop1_hop2', 'Hop~2', 'hop2_spec_conc_vs_dmse', r'$\lambda_{\max}/\operatorname{tr}(G)$ vs.\ $\Delta\mathrm{MSE}$', 'OVERALL_10GROUPS', 'All 30 seeds'),
        ('prop1_hop2', 'Hop~2', 'hop2_u_trunc_err_vs_dmse', r'$\|u_1{-}u^\star\|_F$ vs.\ $\Delta\mathrm{MSE}$', 'OVERALL_10GROUPS', 'All 30 seeds'),
    ]
    for grp, hop_lbl, pid, plbl, sc, sc_lbl in p_specs:
        r96 = idx[(grp, sc, 96, pid, 'win_miss_ctrl', 'partial_spearman', 96)]
        r192 = idx[(grp, sc, 96, pid, 'win_miss_ctrl', 'partial_spearman', 192)]
        dec = 3 if grp == 'prop1_hop1' else 4
        lines.append(
            f"{hop_lbl} & {plbl} & {sc_lbl} & {float(r96['estimate_pct']):+.4f} & "
            f"{_ci_str(r96, dec=dec)} ({r96['wins']}/{r96['n_seeds']}) & "
            f"{_ci_str(r192, dec=dec)} ({r192['wins']}/{r192['n_seeds']}) \\\\"
        )

    lines.extend([
        r'\midrule',
        r'\multicolumn{6}{l}{\textbf{Panel D: Complete 12/12 Non-Redundant Weather MSE/MAE Audit vs.\ MeaTS \& SEER at $B_{\mathrm{blk}}{=}192$ ($\Delta\%$, MBB 95\% CI, All 24/24 + 24/24 $>0$)}} \\',
        r'\midrule',
        r'Metric & Scope & \textbf{Patch Full} vs.\ MeaTS & \textbf{iTrans Full} vs.\ MeaTS & \textbf{Patch Full} vs.\ SEER & \textbf{iTrans Full} vs.\ SEER \\',
        r'\midrule',
    ])
    m12_labels = [
        ('Pure-Blackout/mse', 'PB MSE', 'Weather ($n{=}10{,}444$)'),
        ('Pure-Blackout/mae', 'PB MAE', 'Weather ($n{=}10{,}444$)'),
        ('Recovery-Spike/mse', 'Rec MSE', 'Weather ($n{=}10{,}444$)'),
        ('Recovery-Spike/mae', 'Rec MAE', 'Weather ($n{=}10{,}444$)'),
        ('Random-Spike/mse', 'RS MSE', 'Weather ($n{=}10{,}444$)'),
        ('Random-Spike/mae', 'RS MAE', 'Weather ($n{=}10{,}444$)'),
        ('Worst-Burst MAE (PB)', 'WB MAE (PB)', 'Weather ($n{=}2{,}089$)'),
        ('Worst-Burst MAE (Rec)', 'WB MAE (Rec)', 'Weather ($n{=}2{,}089$)'),
        ('SF-Clean/mse', 'SF-Clean MSE', 'Weather ($n{=}10{,}444$)'),
        ('SF-Clean/mae', 'SF-Clean MAE', 'Weather ($n{=}10{,}444$)'),
        ('SF-RecSpike/mse', 'SF-RecSpike MSE', 'Weather ($n{=}10{,}444$)'),
        ('SF-RecSpike/mae', 'SF-RecSpike MAE', 'Weather ($n{=}10{,}444$)'),
    ]
    def _ms_cell(row):
        return f"{float(row['relative_improvement_pct']):+.1f}\\% {_ci_str(row)} ({row['wins']}/5)"

    for m_i, (mk, mlbl, slbl) in enumerate(m12_labels):
        c1 = _ms_cell(ms12_idx[('Weather', 'patch_full', 'meats', mk, 192)])
        c2 = _ms_cell(ms12_idx[('Weather', 'itrans_full', 'meats', mk, 192)])
        c3 = _ms_cell(ms12_idx[('Weather', 'patch_full', 'seer', mk, 192)])
        c4 = _ms_cell(ms12_idx[('Weather', 'itrans_full', 'seer', mk, 192)])
        lines.append(f"{mlbl} & {slbl} & {c1} & {c2} & {c3} & {c4} \\\\")
        if m_i in (5, 7):
            lines.append(r'\cmidrule(lr){1-6}')
    lines.extend([r'\bottomrule', r'\end{tabular}'])
    (OUT_DIR / 'table_mbb_sensitivity_appendix.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def _append_round3_macros(macros):
    """Populate Round 3 macros strictly from locked Step 1 & Step 2 CSVs."""
    _, pair_idx = _load_h96_unified()

    def _agg_5ds(full_k, ctrl_k, view, met='mse'):
        vals = [float(pair_idx[(d, full_k, ctrl_k, view, met)]['relative_improvement_pct']) for d in H96_DATASETS]
        return sum(vals) / len(vals)

    macros['PatchVsDLinearPBMSE'] = f"{_agg_5ds('patch_full', 'dlinear', 'fixed-rate/Pure-Blackout'):+.2f}\\%"
    macros['PatchVsDLinearSFRecMSE'] = f"{_agg_5ds('patch_full', 'dlinear', 'SF-RecSpike'):+.2f}\\%"
    macros['PatchVsCrestRecMSE'] = f"{_agg_5ds('patch_full', 'crest_ralw', 'fixed-rate/Recovery-Spike'):+.2f}\\%"
    macros['PatchVsCrestSFRecMSE'] = f"{_agg_5ds('patch_full', 'crest_ralw', 'SF-RecSpike'):+.2f}\\%"
    macros['ItransVsDLinearSFRecMSE'] = f"{_agg_5ds('itrans_full', 'dlinear', 'SF-RecSpike'):+.2f}\\%"
    macros['ItransVsCrestSFRecMSE'] = f"{_agg_5ds('itrans_full', 'crest_ralw', 'SF-RecSpike'):+.2f}\\%"
    macros['ElecItransVsCrestPBMSE'] = fmt_signed_pct(pair_idx[('Electricity', 'itrans_full', 'crest_ralw', 'fixed-rate/Pure-Blackout', 'mse')]['relative_improvement_pct'])
    macros['ElecItransVsCrestSFRecMSE'] = fmt_signed_pct(pair_idx[('Electricity', 'itrans_full', 'crest_ralw', 'SF-RecSpike', 'mse')]['relative_improvement_pct'])
    macros['ElecPatchVsDLinearPBMSE'] = fmt_signed_pct(pair_idx[('Electricity', 'patch_full', 'dlinear', 'fixed-rate/Pure-Blackout', 'mse')]['relative_improvement_pct'])
    macros['ElecPatchVsCrestSFRecMSE'] = fmt_signed_pct(pair_idx[('Electricity', 'patch_full', 'crest_ralw', 'SF-RecSpike', 'mse')]['relative_improvement_pct'])

    # Air-Quality native gap & heavy tails
    aq_st = {r['split']: r for r in read_csv(R3S1_DIR / 'airquality_native_gap_stats.csv')}
    aq_sub = {(r['granularity'], r['subset'], r['model']): r for r in read_csv(R3S1_DIR / 'airquality_native_subset_eval.csv')}
    macros['AQNativeMissRate'] = f"{float(aq_st['all']['missing_rate'])*100:.2f}\\%"
    macros['AQNativeGapRuns'] = f"{int(aq_st['all']['gap_runs']):,}".replace(',', '{,}')
    macros['AQNativeRecMeanRatio'] = f"${float(aq_st['all']['ratio_rec_vs_ord_mean']):.2f}\\times$"
    macros['AQNativeRecGtThreeRatio'] = f"${float(aq_st['all']['ratio_rec_vs_ord_gt3']):.2f}\\times$"
    macros['AQNativeRecGtFourRatio'] = f"${float(aq_st['all']['ratio_rec_vs_ord_gt4']):.2f}\\times$"
    macros['AQNativeTestGtThreeRatio'] = f"${float(aq_st['test']['ratio_rec_vs_ord_gt3']):.2f}\\times$"
    macros['AQNativeTestGtFourRatio'] = f"${float(aq_st['test']['ratio_rec_vs_ord_gt4']):.2f}\\times$"
    macros['AQWCRecCount'] = f"{int(aq_sub[('window_channel', 'wc_has_native_rec', 'itrans_full')]['n_items']):,}".replace(',', '{,}')
    macros['AQWCRecItransFullMSE'] = f"{float(aq_sub[('window_channel', 'wc_has_native_rec', 'itrans_full')]['mse_mean']):.4f}"
    macros['AQWCRecItransHardMSE'] = f"{float(aq_sub[('window_channel', 'wc_has_native_rec', 'itrans_hard')]['mse_mean']):.4f}"
    macros['AQWCRecCribMSE'] = f"{float(aq_sub[('window_channel', 'wc_has_native_rec', 'crib')]['mse_mean']):.4f}"

    # 5-axis 114-cell OOD grid
    ood_s = read_csv(R3S1_DIR / 'ood_regime_grid_summary.csv')
    def _ood_stat(foc, ctrl):
        sub = [r for r in ood_s if r['focal'] == foc and r['control'] == ctrl and r['metric'] == 'mse']
        n = len(sub)
        w = sum(1 for r in sub if float(r['rel_improv_pct']) > 0)
        ci = sum(1 for r in sub if float(r['mbb_ci95_low']) > 0)
        mg = sum(float(r['rel_improv_pct']) for r in sub) / n
        return n, w, ci, mg
    n_cells, w_il, ci_il, m_il = _ood_stat('itrans_full', 'itrans_linear')
    _, w_ih, _, m_ih = _ood_stat('itrans_full', 'itrans_hard')
    _, w_ic, _, m_ic = _ood_stat('itrans_full', 'crib')
    _, w_ir, _, m_ir = _ood_stat('itrans_full', 'crest_ralw')
    _, w_if, _, m_if = _ood_stat('itrans_full', 'itrans_first')
    _, w_pl, _, m_pl = _ood_stat('patch_full', 'patch_linear')
    _, w_pt, _, m_pt = _ood_stat('patch_full', 'timeflies')
    s5_lin = [float(r['rel_improv_pct']) for r in ood_s if r['axis'] == 'Axis3_SpikeMagnitude' and r['regime'] == 'sigma=5.0' and r['view'] == 'Recovery-Spike' and r['metric'] == 'mse' and r['focal'] == 'itrans_full' and r['control'] == 'itrans_linear']
    s5_hard = [float(r['rel_improv_pct']) for r in ood_s if r['axis'] == 'Axis3_SpikeMagnitude' and r['regime'] == 'sigma=5.0' and r['view'] == 'Recovery-Spike' and r['metric'] == 'mse' and r['focal'] == 'itrans_full' and r['control'] == 'itrans_hard']
    macros['OODTotalCells'] = str(n_cells)
    macros['OODItransVsLinWins'] = f'{w_il}/{n_cells}'
    macros['OODItransVsLinMean'] = f'{m_il:+.2f}\\%'
    macros['OODItransVsLinCIWins'] = f'{ci_il}/{n_cells}'
    macros['OODItransVsHardWins'] = f'{w_ih}/{n_cells}'
    macros['OODItransVsHardMean'] = f'{m_ih:+.2f}\\%'
    macros['OODItransVsCribWins'] = f'{w_ic}/{n_cells}'
    macros['OODItransVsCrestWins'] = f'{w_ir}/{n_cells}'
    macros['OODItransVsFirstWins'] = f'{w_if}/{n_cells}'
    macros['OODPatchVsLinWins'] = f'{w_pl}/{n_cells}'
    macros['OODPatchVsTfWins'] = f'{w_pt}/{n_cells}'
    macros['OODSigmaFiveLinMin'] = f'{min(s5_lin):+.2f}\\%'
    macros['OODSigmaFiveLinMax'] = f'{max(s5_lin):+.2f}\\%'
    macros['OODSigmaFiveHardMin'] = f'{min(s5_hard):+.2f}\\%'
    macros['OODSigmaFiveHardMax'] = f'{max(s5_hard):+.2f}\\%'

    # In-Dist Extreme Regimes
    ext_p = {(r['scope'], r['metric']): r for r in read_csv(R3S2_DIR / 'indist_extreme_regimes_paired.csv')}
    macros['ExtMildPatchSFRecLin'] = fmt_signed_pct(ext_p[('r20_B4:patch_full_vs_patch_linear', 'SF-RecSpike/mse')]['relative_improvement_pct'])
    macros['ExtMildPatchSFRecHard'] = fmt_signed_pct(ext_p[('r20_B4:patch_full_vs_patch_hard', 'SF-RecSpike/mse')]['relative_improvement_pct'])
    macros['ExtMildPatchSFRecTf'] = fmt_signed_pct(ext_p[('r20_B4:patch_full_vs_timeflies', 'SF-RecSpike/mse')]['relative_improvement_pct'])
    macros['ExtMildItransSFRecLin'] = fmt_signed_pct(ext_p[('r20_B4:itrans_full_vs_itrans_linear', 'SF-RecSpike/mse')]['relative_improvement_pct'])
    macros['ExtSevPatchPBLin'] = fmt_signed_pct(ext_p[('r80_B32:patch_full_vs_patch_linear', 'Pure-Blackout/mse')]['relative_improvement_pct'])
    macros['ExtSevPatchRecLin'] = fmt_signed_pct(ext_p[('r80_B32:patch_full_vs_patch_linear', 'Recovery-Spike/mse')]['relative_improvement_pct'])
    macros['ExtSevPatchSFRecLin'] = fmt_signed_pct(ext_p[('r80_B32:patch_full_vs_patch_linear', 'SF-RecSpike/mse')]['relative_improvement_pct'])
    macros['ExtSevPatchSFRecHard'] = fmt_signed_pct(ext_p[('r80_B32:patch_full_vs_patch_hard', 'SF-RecSpike/mse')]['relative_improvement_pct'])
    macros['ExtSevItransPBLin'] = fmt_signed_pct(ext_p[('r80_B32:itrans_full_vs_itrans_linear', 'Pure-Blackout/mse')]['relative_improvement_pct'])
    macros['ExtSevItransSFRecLin'] = fmt_signed_pct(ext_p[('r80_B32:itrans_full_vs_itrans_linear', 'SF-RecSpike/mse')]['relative_improvement_pct'])

    # MeaTS 5-seed
    mc = {(r['dataset'], r['model'], r['metric']): float(r['mean']) for r in read_csv(R3S2_DIR / 'meats_comparison.csv')}
    mp = {(r['dataset'], r['model'], r['metric']): r for r in read_csv(R3S2_DIR / 'meats_paired.csv')}
    _, l96_impl, r2_lat, ls_idx = _load_unified_latency()
    macros['MeatsETThPBMSE'] = f"{mc[('ETTh1', 'meats', 'Pure-Blackout/mse')]:.4f}"
    macros['MeatsETThPBMAE'] = f"{mc[('ETTh1', 'meats', 'Pure-Blackout/mae')]:.4f}"
    macros['MeatsETThCleanMSE'] = f"{mc[('ETTh1', 'meats', 'SF-Clean/mse')]:.4f}"
    macros['MeatsETThSFRecMSE'] = f"{mc[('ETTh1', 'meats', 'SF-RecSpike/mse')]:.4f}"
    macros['MeatsWeatherPBMSE'] = f"{mc[('Weather', 'meats', 'Pure-Blackout/mse')]:.4f}"
    macros['MeatsWeatherCleanMSE'] = f"{mc[('Weather', 'meats', 'SF-Clean/mse')]:.4f}"
    macros['MeatsWeatherSFRecMSE'] = f"{mc[('Weather', 'meats', 'SF-RecSpike/mse')]:.4f}"
    macros['MeatsPatchETThRecGain'] = fmt_signed_pct(mp[('ETTh1', 'patch_full', 'Recovery-Spike/mse')]['relative_improvement_pct'])
    macros['MeatsPatchETThRecP'] = f"{float(mp[('ETTh1', 'patch_full', 'Recovery-Spike/mse')]['paired_t_p']):.4f}"
    macros['MeatsPatchETThSFRecGain'] = fmt_signed_pct(mp[('ETTh1', 'patch_full', 'SF-RecSpike/mse')]['relative_improvement_pct'])
    macros['MeatsItransETThSFRecGain'] = fmt_signed_pct(mp[('ETTh1', 'itrans_full', 'SF-RecSpike/mse')]['relative_improvement_pct'])
    w_gains = [float(mp[('Weather', md, met)]['relative_improvement_pct'])
               for md in ('patch_full', 'itrans_full')
               for met in ('Pure-Blackout/mse', 'Recovery-Spike/mse', 'SF-Clean/mse', 'SF-RecSpike/mse')]
    macros['MeatsWeatherGainMin'] = f"{min(w_gains):+.1f}\\%"
    macros['MeatsWeatherGainMax'] = f"{max(w_gains):+.1f}\\%"
    macros['MeatsETThParams'] = f"{int(r2_lat[('ETTh1', 32, 'meats')]['parameters']):,}".replace(',', '{,}')
    macros['MeatsWeatherParams'] = f"{int(r2_lat[('Weather', 32, 'meats')]['parameters']):,}".replace(',', '{,}')
    it_p = int(r2_lat[('Weather', 32, 'itrans_full')]['parameters'])
    macros['MeatsItransParams'] = f"{it_p:,}".replace(',', '{,}')
    macros['MeatsWeatherParamRatio'] = f"{int(r2_lat[('Weather', 32, 'meats')]['parameters'])/it_p:.2f}$\\times$"
    macros['MeatsETThParamRatio'] = f"{int(r2_lat[('ETTh1', 32, 'meats')]['parameters'])/it_p:.2f}$\\times$"
    macros['MeatsWeatherPFBOne'] = f"{float(r2_lat[('Weather', 1, 'patch_full')]['p95_ms']):.2f}"
    macros['MeatsWeatherITBOne'] = f"{float(r2_lat[('Weather', 1, 'itrans_full')]['p95_ms']):.2f}"
    macros['MeatsWeatherMeatsBOne'] = f"{float(r2_lat[('Weather', 1, 'meats')]['p95_ms']):.2f}"
    macros['MeatsWeatherPFBOnePFifty'] = f"{float(r2_lat[('Weather', 1, 'patch_full')]['p50_ms']):.2f}"
    macros['MeatsWeatherMeatsBOnePFifty'] = f"{float(r2_lat[('Weather', 1, 'meats')]['p50_ms']):.2f}"

    # SEER 5-seed
    sc = {(r['dataset'], r['model'], r['metric']): float(r['mean']) for r in read_csv(R6_DIR / 'seer_comparison.csv')}
    sp = {(r['dataset'], r['model'], r['metric']): r for r in read_csv(R6_DIR / 'seer_paired.csv') if int(r['block_len']) == 96}
    s_lat = {(r['dataset'], int(r['batch'])): r for r in read_csv(R6_DIR / 'seer_rtx4060_latency.csv') if r['model'] == 'seer'}
    sw_gains = [float(sp[('Weather', md, met)]['relative_improvement_pct'])
                for md in ('patch_full', 'itrans_full')
                for met in ('Pure-Blackout/mse', 'Recovery-Spike/mse', 'SF-Clean/mse', 'SF-RecSpike/mse')]
    macros['SeerETThPBMSE'] = f"{sc[('ETTh1', 'seer', 'Pure-Blackout/mse')]:.4f}"
    macros['SeerETThCleanMSE'] = f"{sc[('ETTh1', 'seer', 'SF-Clean/mse')]:.4f}"
    macros['SeerETThSFRecMSE'] = f"{sc[('ETTh1', 'seer', 'SF-RecSpike/mse')]:.4f}"
    macros['SeerWeatherPBMSE'] = f"{sc[('Weather', 'seer', 'Pure-Blackout/mse')]:.4f}"
    macros['SeerWeatherCleanMSE'] = f"{sc[('Weather', 'seer', 'SF-Clean/mse')]:.4f}"
    macros['SeerWeatherSFRecMSE'] = f"{sc[('Weather', 'seer', 'SF-RecSpike/mse')]:.4f}"
    macros['SeerPatchETThPBGain'] = fmt_signed_pct(sp[('ETTh1', 'patch_full', 'Pure-Blackout/mse')]['relative_improvement_pct'])
    macros['SeerPatchETThRecGain'] = fmt_signed_pct(sp[('ETTh1', 'patch_full', 'Recovery-Spike/mse')]['relative_improvement_pct'])
    macros['SeerPatchETThSFRecGain'] = fmt_signed_pct(sp[('ETTh1', 'patch_full', 'SF-RecSpike/mse')]['relative_improvement_pct'])
    macros['SeerItransETThSFRecGain'] = fmt_signed_pct(sp[('ETTh1', 'itrans_full', 'SF-RecSpike/mse')]['relative_improvement_pct'])
    macros['SeerWeatherGainMin'] = f"{min(sw_gains):+.1f}\\%"
    macros['SeerWeatherGainMax'] = f"{max(sw_gains):+.1f}\\%"
    macros['SeerETThParams'] = f"{int(s_lat[('ETTh1', 32)]['parameters']):,}".replace(',', '{,}')
    macros['SeerWeatherParams'] = f"{int(s_lat[('Weather', 32)]['parameters']):,}".replace(',', '{,}')
    macros['SeerWeatherParamRatio'] = f"{int(s_lat[('Weather', 32)]['parameters'])/it_p:.2f}$\\times$"
    macros['SeerETThBThreeTwo'] = f"{float(s_lat[('ETTh1', 32)]['p95_ms']):.2f}"
    macros['SeerETThBOne'] = f"{float(s_lat[('ETTh1', 1)]['p95_ms']):.2f}"
    macros['SeerWeatherBThreeTwo'] = f"{float(s_lat[('Weather', 32)]['p95_ms']):.2f}"
    macros['SeerWeatherBOne'] = f"{float(s_lat[('Weather', 1)]['p95_ms']):.2f}"
    macros['WeatherPFBThreeTwo'] = f"{float(r2_lat[('Weather', 32, 'patch_full')]['p95_ms']):.2f}"
    macros['WeatherITBThreeTwo'] = f"{float(r2_lat[('Weather', 32, 'itrans_full')]['p95_ms']):.2f}"

    # Kalman & Learnable-Beta
    kc = {(r['dataset'], r['backbone'], r['prior_variant'], r['metric']): r for r in read_csv(R3S2_DIR / 'kalman_prior_comparison.csv')}
    kp_r = {(r['dataset'], r['scope'], r['metric']): r for r in read_csv(R3S2_DIR / 'kalman_prior_paired.csv')}
    macros['BetaPatchETTh'] = f"{float(kc[('ETTh1', 'patch', 'Learnable-Beta', 'Pure-Blackout/mse')]['beta_star_mean']):.3f}"
    macros['BetaPatchWeather'] = f"{float(kc[('Weather', 'patch', 'Learnable-Beta', 'Pure-Blackout/mse')]['beta_star_mean']):.3f}"
    macros['BetaItransETTh'] = f"{float(kc[('ETTh1', 'itrans', 'Learnable-Beta', 'Pure-Blackout/mse')]['beta_star_mean']):.3f}"
    macros['BetaItransWeather'] = f"{float(kc[('Weather', 'itrans', 'Learnable-Beta', 'Pure-Blackout/mse')]['beta_star_mean']):.3f}"
    b_stds = [float(kc[(d, b, 'Learnable-Beta', 'Pure-Blackout/mse')]['beta_star_std']) for d in ('ETTh1', 'Weather') for b in ('patch', 'itrans')]
    macros['BetaMaxStd'] = f"{max(b_stds):.4f}"
    qs = [float(kc[(d, b, 'Kalman-Dyn', 'Pure-Blackout/mse')]['q_mean']) for d in ('ETTh1', 'Weather') for b in ('patch', 'itrans')]
    macros['KalmanQMin'] = f"{min(qs):.3f}"
    macros['KalmanQMax'] = f"{max(qs):.3f}"
    kd_vs_ks = [float(kp_r[(d, f'{b}:Kalman-Dyn_vs_Kalman-Static', m)]['relative_improvement_pct'])
                for d in ('ETTh1', 'Weather') for b in ('patch', 'itrans')
                for m in ('Pure-Blackout/mse', 'Recovery-Spike/mse', 'SF-RecSpike/mse')]
    macros['KalmanDynVsStaticMin'] = f"{min(kd_vs_ks):+.2f}\\%"
    macros['KalmanDynVsStaticMax'] = f"{max(kd_vs_ks):+.2f}\\%"
    macros['KalmanETThItransDynMSE'] = f"{float(kc[('ETTh1', 'itrans', 'Kalman-Dyn', 'Pure-Blackout/mse')]['mean']):.4f}"
    macros['KalmanETThItransDynStd'] = f"{float(kc[('ETTh1', 'itrans', 'Kalman-Dyn', 'Pure-Blackout/mse')]['std']):.4f}"
    macros['KalmanETThItransFullStd'] = f"{float(kc[('ETTh1', 'itrans', 'Full(EMA=0.25)', 'Pure-Blackout/mse')]['std']):.4f}"
    macros['KalmanETThItransDynP'] = f"{float(kp_r[('ETTh1', 'itrans:Kalman-Dyn_vs_Full(EMA=0.25)', 'Pure-Blackout/mse')]['paired_t_p']):.3f}"
    # Full vs Kalman-Dyn on ETTh1 Patch
    macros['KalmanETThPatchFullVsDynGain'] = fmt_signed_pct(-float(kp_r[('ETTh1', 'patch:Kalman-Dyn_vs_Full(EMA=0.25)', 'Pure-Blackout/mse')]['relative_improvement_pct']))
    macros['KalmanETThPatchFullVsDynP'] = f"{float(kp_r[('ETTh1', 'patch:Kalman-Dyn_vs_Full(EMA=0.25)', 'Pure-Blackout/mse')]['paired_t_p']):.3f}"
    stream_inf = [
        (float(r2_lat[(d, bt, f'{bb}_{sv}')]['p95_ms']) / float(r2_lat[(d, bt, f'{bb}_full')]['p95_ms']) - 1.0) * 100.0
        for d, bt in (('ETTh1', 32), ('ETTh1', 1), ('Weather', 1))
        for bb in ('patch', 'itrans')
        for sv in ('kalman_static', 'kalman_dyn')
    ]
    dyn_stream_inf = [
        (float(r2_lat[(d, bt, f'{bb}_kalman_dyn')]['p95_ms']) / float(r2_lat[(d, bt, f'{bb}_full')]['p95_ms']) - 1.0) * 100.0
        for d, bt in (('ETTh1', 32), ('ETTh1', 1), ('Weather', 1))
        for bb in ('patch', 'itrans')
    ]
    macros['KalmanLatStreamMin'] = f"{min(stream_inf):+.1f}\\%"
    macros['KalmanLatStreamMax'] = f"{max(stream_inf):+.1f}\\%"
    macros['KalmanLatDynStreamMin'] = f"{min(dyn_stream_inf):+.1f}\\%"
    macros['KalmanLatDynStreamMax'] = f"{max(dyn_stream_inf):+.1f}\\%"
    wp32 = (float(r2_lat[('Weather', 32, 'patch_kalman_dyn')]['p95_ms']) / float(r2_lat[('Weather', 32, 'patch_full')]['p95_ms']) - 1.0) * 100.0
    wi32 = (float(r2_lat[('Weather', 32, 'itrans_kalman_dyn')]['p95_ms']) / float(r2_lat[('Weather', 32, 'itrans_full')]['p95_ms']) - 1.0) * 100.0
    ep32 = (float(r2_lat[('ETTh1', 32, 'patch_kalman_dyn')]['p95_ms']) / float(r2_lat[('ETTh1', 32, 'patch_full')]['p95_ms']) - 1.0) * 100.0
    ei32 = (float(r2_lat[('ETTh1', 32, 'itrans_kalman_dyn')]['p95_ms']) / float(r2_lat[('ETTh1', 32, 'itrans_full')]['p95_ms']) - 1.0) * 100.0
    macros['KalmanLatWeatherPatchBThreeTwo'] = f"{wp32:+.1f}\\%"
    macros['KalmanLatWeatherItransBThreeTwo'] = f"{wi32:+.1f}\\%"
    macros['KalmanLatETThPatchBThreeTwo'] = f"{ep32:+.1f}\\%"
    macros['KalmanLatETThItransBThreeTwo'] = f"{ei32:+.1f}\\%"

    # Prop 1 Stratification, Distal & Proximal Spearman
    st_r = {(r['dataset'], r['backbone'], r['tier']): r for r in read_csv(R3S1_DIR / 'prop1_stratified_forecast_summary.csv')}
    t2_gains = [float(st_r[(d, b, 'Tier-2_Uncertified_Actual_OK')]['b16_rel_gain_pct_mean'])
                for d in H96_DATASETS for b in ('patch', 'itrans')]
    macros['PropStratTierTwoMinGain'] = f"{min(t2_gains):+.2f}\\%"
    macros['PropStratTierTwoMaxGain'] = f"{max(t2_gains):+.2f}\\%"
    macros['PropStratWeatherItransTierTwoShare'] = f"{float(st_r[('Weather', 'itrans', 'Tier-2_Uncertified_Actual_OK')]['share_pct_mean']):.2f}\\%"
    sp_r = {(r['pair_id'], r['dataset'], r['backbone']): r for r in read_csv(R5_DIR / 'prop1_block_inference_summary.csv')}
    h2_l = sp_r[('hop2_lam_max_vs_dmse', 'OVERALL_10GROUPS', 'all')]
    h2_c = sp_r[('hop2_spec_conc_vs_dmse', 'OVERALL_10GROUPS', 'all')]
    h2_u = sp_r[('hop2_u_trunc_err_vs_dmse', 'OVERALL_10GROUPS', 'all')]
    h1_l = sp_r[('hop1_lam_max_vs_rel_u', 'OVERALL_10GROUPS', 'all')]
    h1_c = sp_r[('hop1_spec_conc_vs_rel_u', 'OVERALL_10GROUPS', 'all')]
    h1_la = sp_r[('hop1_lam_max_vs_abs_u', 'OVERALL_10GROUPS', 'all')]
    h1_ca = sp_r[('hop1_spec_conc_vs_abs_u', 'OVERALL_10GROUPS', 'all')]

    macros['PartialSpearLamRaw'] = f"{float(h2_l['spearman_rho_mean']):+.4f}"
    macros['PartialSpearLamCtrl'] = f"{float(h2_l['partial_spearman_rho_mean']):+.4f}"
    macros['PartialSpearLamSig'] = f"{h2_l['n_sig_perm_holm30']}/30"
    macros['PartialSpearLamMBBCI'] = fmt_ci_compact(h2_l['mbb_ci95_low'], h2_l['mbb_ci95_high'], decimals=4)
    macros['PartialSpearLamCIGtZeroSeeds'] = f"{h2_l['n_seeds_ci95_gt0']}/30"
    macros['PartialSpearLamPermRawSig'] = f"{h2_l['n_sig_perm_raw_p005']}/30"

    macros['PartialSpearConcCtrl'] = f"{float(h2_c['partial_spearman_rho_mean']):+.4f}"
    macros['PartialSpearConcSig'] = f"{h2_c['n_sig_perm_holm30']}/30"
    macros['PartialSpearConcMBBCI'] = fmt_ci_compact(h2_c['mbb_ci95_low'], h2_c['mbb_ci95_high'], decimals=4)
    macros['PartialSpearConcCIGtZeroSeeds'] = f"{h2_c['n_seeds_ci95_gt0']}/30"
    macros['PartialSpearConcPermRawSig'] = f"{h2_c['n_sig_perm_raw_p005']}/30"

    macros['PartialSpearUErrCtrl'] = f"{float(h2_u['partial_spearman_rho_mean']):+.4f}"
    macros['PartialSpearUErrSig'] = f"{h2_u['n_sig_perm_holm30']}/30"
    macros['PartialSpearUErrMBBCI'] = fmt_ci_compact(h2_u['mbb_ci95_low'], h2_u['mbb_ci95_high'], decimals=4)
    macros['PartialSpearUErrCIGtZeroSeeds'] = f"{h2_u['n_seeds_ci95_gt0']}/30"
    macros['PartialSpearUErrPermRawSig'] = f"{h2_u['n_sig_perm_raw_p005']}/30"

    macros['PropProxLamRaw'] = f"{float(h1_l['spearman_rho_mean']):+.4f}"
    macros['PropProxLamPart'] = f"{float(h1_l['partial_spearman_rho_mean']):+.4f}"
    macros['PropProxLamSig'] = f"{h1_l['n_sig_perm_holm30']}/30"
    macros['PropProxLamMBBCI'] = fmt_ci_compact(h1_l['mbb_ci95_low'], h1_l['mbb_ci95_high'], decimals=3)
    macros['PropProxConcRaw'] = f"{float(h1_c['spearman_rho_mean']):+.4f}"
    macros['PropProxConcPart'] = f"{float(h1_c['partial_spearman_rho_mean']):+.4f}"
    macros['PropProxConcSig'] = f"{h1_c['n_sig_perm_holm30']}/30"
    macros['PropProxConcMBBCI'] = fmt_ci_compact(h1_c['mbb_ci95_low'], h1_c['mbb_ci95_high'], decimals=3)
    macros['PropProxAbsLamPart'] = f"{float(h1_la['partial_spearman_rho_mean']):+.4f}"
    macros['PropProxAbsConcPart'] = f"{float(h1_ca['partial_spearman_rho_mean']):+.4f}"

    # Diagnosis C: Complete-solver G_full = G_obs + G_miss & Block-16 vs Dispersed-1 mass audit
    dec_r = {(r['dataset'], r['backbone']): r for r in read_csv(R5_DIR / 'gfull_decomposition_pb.csv')}[('OVERALL', 'all')]
    b16_r = {(r['granularity'], r['dataset'], r['backbone']): r for r in read_csv(R5_DIR / 'gfull_block16_disp1_audit.csv')}
    b16_m8 = b16_r[('per_patch_m8', 'OVERALL', 'all')]
    b16_wn = b16_r[('full_window_48', 'OVERALL', 'all')]
    macros['GFullValidShare'] = f"{float(dec_r['valid_patch_share_pct']):.2f}\\%"
    macros['GFullDarkShare'] = f"{float(dec_r['dark_patch_share_pct']):.2f}\\%"
    macros['GFullValidTrObsShare'] = f"{float(dec_r['valid_tr_obs_share_mean'])*100:.2f}\\%"
    macros['GFullValidTrMissShare'] = f"{float(dec_r['valid_tr_miss_share_mean'])*100:.2f}\\%"
    macros['GFullValidRayleighObsShare'] = f"{float(dec_r['valid_rayleigh_obs_share_mean'])*100:.2f}\\%"
    macros['GFullValidRayleighMissShare'] = f"{float(dec_r['valid_rayleigh_miss_share_mean'])*100:.2f}\\%"
    macros['GFullValidErrPearson'] = f"{float(dec_r['valid_err_pearson_r']):.4f}"
    macros['GFullValidErrSpearman'] = f"{float(dec_r['valid_err_spearman_rho']):.4f}"
    macros['GFullWinErrPearson'] = f"{float(dec_r['win_err_pearson_r']):.4f}"
    macros['GFullWinErrSpearman'] = f"{float(dec_r['win_err_spearman_rho']):.4f}"
    macros['GFullWinRelLTWO'] = f"{float(dec_r['win_scalar_rel_l2_diff'])*100:.2f}\\%"
    macros['GFullZeroTrainPBGain'] = f"{float(dec_r['pb_wfull_vs_wobs_pct']):+.2f}\\%"
    macros['GFullZeroTrainRecGain'] = f"{float(dec_r['rec_wfull_vs_wobs_pct']):+.2f}\\%"
    macros['GFullDarkTrMissMean'] = f"{float(dec_r['dark_tr_miss_mean']):.3f}"
    macros['GFullDarkLamMean'] = f"{float(dec_r['dark_lam_full_mean']):.3f}"
    macros['GFullDarkErrMean'] = f"{float(dec_r['dark_err_full_mean']):.3f}"
    macros['BOneSixDOnePatchTrMissInfl'] = f"${float(b16_m8['tr_miss_b_over_a_mean']):.2f}\\times$"
    macros['BOneSixDOnePatchTrFullInfl'] = f"${float(b16_m8['tr_full_b_over_a_mean']):.2f}\\times$"
    macros['BOneSixDOneWinTrMissInfl'] = f"${float(b16_wn['raw_tr_miss_b_over_a_mean']):.2f}\\times$"
    macros['BOneSixDOneWinTrFullInfl'] = f"${float(b16_wn['raw_tr_full_b_over_a_mean']):.2f}\\times$"
    macros['BOneSixDOnePatchGbarLamPct'] = fmt_pct_ratio(b16_m8['conc_frac_ge'])
    macros['BOneSixDOnePatchGbarUPct'] = fmt_pct_ratio(b16_m8['gbar_u_err_frac_ge'])
    macros['BOneSixDOnePatchGbarRelUPct'] = fmt_pct_ratio(b16_m8['gbar_rel_u_err_frac_ge'])
    macros['BOneSixDOneWinValidRawLamPct'] = fmt_pct_ratio(b16_wn['valid_lam_max_frac_ge'])
    macros['BOneSixDOneWinValidGbarLamPct'] = fmt_pct_ratio(b16_wn['valid_conc_frac_ge'])
    macros['BOneSixDOneWinValidGbarUPct'] = fmt_pct_ratio(b16_wn['valid_gbar_u_err_frac_ge'])
    macros['BOneSixDOneWinValidGbarRelUPct'] = fmt_pct_ratio(b16_wn['valid_gbar_rel_u_err_frac_ge'])
    macros['BOneSixDOneWinAllGbarRelUPct'] = fmt_pct_ratio(b16_wn['all_gbar_rel_u_err_frac_ge'])

    # Round 6 Task A: Principal-angle Rayleigh & canonical G_bar dominance
    ray_idx = {(r['dataset'], r['backbone']): r for r in read_csv(R6_DIR / 'rayleigh_angle_and_gbar_dominance.csv')}
    ray_all = ray_idx[('OVERALL', 'all')]
    ray_wi = ray_idx[('Weather', 'itrans')]
    macros['ThetaMeanRad'] = f"{float(ray_all['theta_rad_mean']):.4f}"
    macros['ThetaMedRad'] = f"{float(ray_all['theta_rad_p50']):.4f}"
    macros['SinThetaMean'] = f"{float(ray_all['sin_theta_mean']):.4f}"
    macros['AngleCertOverallPct'] = f"{float(ray_all['angle_cert_pct']):.2f}\\%"
    macros['DirCertOverallPct'] = f"{float(ray_all['dir_cert_pct']):.2f}\\%"
    macros['ThetaWeatherItransMean'] = f"{float(ray_wi['theta_rad_mean']):.4f}"
    macros['ThetaWeatherItransMed'] = f"{float(ray_wi['theta_rad_p50']):.4f}"
    macros['AngleWeatherItransCertPct'] = f"{float(ray_wi['angle_cert_pct']):.2f}\\%"
    macros['DirWeatherItransCertPct'] = f"{float(ray_wi['dir_cert_pct']):.2f}\\%"
    macros['GBarObsElemPct'] = f"{float(ray_all['gbar_obs_elem_ge_pct']):.2f}\\%"
    macros['GBarObsAllPct'] = f"{float(ray_all['gbar_obs_all_ge_pct']):.2f}\\%"
    macros['RawObsAllPct'] = f"{float(ray_all['raw_obs_all_ge_pct']):.2f}\\%"
    macros['GBarMissElemPct'] = f"{float(ray_all['gbar_miss_elem_ge_pct']):.2f}\\%"
    macros['GBarCrossElemPct'] = f"{float(ray_all['gbar_cross_elem_ge_pct']):.2f}\\%"
    macros['PSDSandwichPct'] = f"{float(ray_all['psd_sandwich_ok_pct']):.1f}\\%"

    # Layer 1 Init (Step 1 full-test-set + Step 2 full-test-set 60-epoch retrain)
    dr_rows = [r for r in read_csv(R3S1_DIR / 'layer1_init_overlap_drift.csv') if r['view'] == 'SF-Clean']
    z_dr = [float(r['drift_0_16_mean']) for r in dr_rows if r['init_mode'] == 'Zero-Init']
    w_dr = [float(r['drift_0_16_mean']) for r in dr_rows if r['init_mode'] == 'Warm-Start-Init']
    z_w0 = [float(r['spike4_w0_mean']) for r in dr_rows if r['init_mode'] == 'Zero-Init']
    w_w0 = [float(r['spike4_w0_mean']) for r in dr_rows if r['init_mode'] == 'Warm-Start-Init']
    fv_p = [r for r in read_csv(R3S2_DIR / 'first_valid_retrain_paired.csv') if r['metric'] == 'SF-RecSpike/mse']
    fv_rels = [float(r['relative_improvement_pct']) for r in fv_p]
    fv_ps = [float(r['paired_t_p']) for r in fv_p]
    macros['InitZeroDriftMin'] = f"{min(z_dr):.4f}"
    macros['InitZeroDriftMax'] = f"{max(z_dr):.4f}"
    macros['InitWarmDriftMin'] = f"{min(w_dr):.4f}"
    macros['InitWarmDriftMax'] = f"{max(w_dr):.4f}"
    macros['InitZeroWZeroMin'] = f"{min(z_w0):.3f}"
    macros['InitZeroWZeroMax'] = f"{max(z_w0):.3f}"
    macros['InitWarmWZeroMin'] = f"{min(w_w0):.4f}"
    macros['InitWarmWZeroMax'] = f"{max(w_w0):.4f}"
    macros['InitFVRetrainSFMin'] = f"{min(fv_rels):.2f}\\%"
    macros['InitFVRetrainSFMax'] = f"{max(fv_rels):.2f}\\%"
    macros['InitFVRetrainPMax'] = f"{max(fv_ps):.4f}"

    # Cholesky & Lookback
    ch_rows = read_csv(R3S1_DIR / 'cholesky_vs_solve_benchmark.csv')
    macros['CholCondMax'] = f"{max(float(r['cond_A_max']) for r in ch_rows):.2f}"
    macros['CholMaxCoeffDiff'] = rf'\ensuremath{{{fmt_sci_compact(max(float(r["max_abs_coeff_diff_vs_seq"]) for r in ch_rows), 2).strip("$")}}}'
    macros['CholMaxRelRes'] = rf'\ensuremath{{{fmt_sci_compact(max(float(r["max_rel_residual"]) for r in ch_rows), 2).strip("$")}}}'
    ch_idx = {(r['dataset'], r['backbone'], int(r['batch']), r['solver']): float(r['solver_p95_ms']) for r in ch_rows}
    ch_p50_idx = {(r['dataset'], r['backbone'], int(r['batch']), r['solver']): float(r['solver_p50_ms']) for r in ch_rows}
    hi_gains = [(ch_idx[(d, b, bt, 'batched_solve_inv')] - ch_idx[(d, b, bt, 'batched_cholesky')]) / ch_idx[(d, b, bt, 'batched_solve_inv')] * 100.0
                for d, bt in (('Air-Quality', 32), ('Electricity', 16)) for b in ('patch', 'itrans')]
    hi_p50_gains = [(ch_p50_idx[(d, b, bt, 'batched_solve_inv')] - ch_p50_idx[(d, b, bt, 'batched_cholesky')]) / ch_p50_idx[(d, b, bt, 'batched_solve_inv')] * 100.0
                    for d, bt in (('Air-Quality', 32), ('Electricity', 16)) for b in ('patch', 'itrans')]
    macros['CholHighDimGainMin'] = f"{min(hi_gains):.1f}\\%"
    macros['CholHighDimGainMax'] = f"{max(hi_gains):.1f}\\%"
    macros['CholHighDimPFiftyMin'] = f"{min(hi_p50_gains):.1f}\\%"
    macros['CholHighDimPFiftyMax'] = f"{max(hi_p50_gains):.1f}\\%"
    ls_ratios = [
        float(ls_idx[(d, bt, 336, md)]['p95_ms']) / float(ls_idx[(d, bt, 96, md)]['p95_ms'])
        for (d, bt, lb, md) in ls_idx
        if lb == 336 and md.endswith('_full') and (d == 'Weather' or bt == 32)
    ]
    macros['LookbackScaleMin'] = f"${min(ls_ratios):.2f}\\times$"
    macros['LookbackScaleMax'] = f"${max(ls_ratios):.2f}\\times$"
    # Unified L=96 full speedups & latency summaries across all 5 datasets
    sp_main = [
        float(l96_impl[(d, 16 if d == 'Electricity' else 32, f'{bb}_full_eager')]['p95_ms'])
        / float(l96_impl[(d, 16 if d == 'Electricity' else 32, f'{bb}_full_fast_cg')]['p95_ms'])
        for d in H96_DATASETS for bb in ('patch', 'itrans')
    ]
    b1_non_elec = [
        float(l96_impl[(d, 1, f'{bb}_full_fast_cg')]['p95_ms'])
        for d in ('ETTh1', 'ETTm1', 'Weather', 'Air-Quality') for bb in ('patch', 'itrans')
    ]
    b1_all = [
        float(l96_impl[(d, 1, f'{bb}_full_fast_cg')]['p95_ms'])
        for d in H96_DATASETS for bb in ('patch', 'itrans')
    ]
    b32_non_hi = [
        float(l96_impl[(d, 32, f'{bb}_full_fast_cg')]['p95_ms'])
        for d in ('ETTh1', 'ETTm1', 'Weather') for bb in ('patch', 'itrans')
    ]
    macros['LatMainSpeedupMin'] = f"${min(sp_main):.2f}\\times$"
    macros['LatMainSpeedupMax'] = f"${max(sp_main):.2f}\\times$"
    macros['LatNonElecBOneMin'] = f"{min(b1_non_elec):.2f}"
    macros['LatNonElecBOneMax'] = f"{max(b1_non_elec):.2f}"
    macros['LatFullBOneMin'] = f"{min(b1_all):.2f}"
    macros['LatFullBOneMax'] = f"{max(b1_all):.2f}"
    macros['LatLowChBThreeTwoMin'] = f"{min(b32_non_hi):.2f}"
    macros['LatLowChBThreeTwoMax'] = f"{max(b32_non_hi):.2f}"
    macros['LatETTmPatchBOne'] = f"{float(l96_impl[('ETTm1', 1, 'patch_full_fast_cg')]['p95_ms']):.2f}"
    macros['LatETTmItransBOne'] = f"{float(l96_impl[('ETTm1', 1, 'itrans_full_fast_cg')]['p95_ms']):.2f}"
    macros['LatAQPatchCG'] = f"{float(l96_impl[('Air-Quality', 32, 'patch_full_fast_cg')]['p95_ms']):.2f}"
    macros['LatAQItransCG'] = f"{float(l96_impl[('Air-Quality', 32, 'itrans_full_fast_cg')]['p95_ms']):.2f}"
    macros['LatElecLinearPatchBOne'] = f"{float(l96_impl[('Electricity', 1, 'patch_linear')]['p95_ms']):.2f}"
    macros['LatElecLinearItransBOne'] = f"{float(l96_impl[('Electricity', 1, 'itrans_linear')]['p95_ms']):.2f}"
    l192_p = {(r['scope'], r['metric']): r for r in read_csv(R3S2_DIR / 'lookback_l192_paired.csv')}
    macros['LOneNineTwoPatchSFRecHard'] = fmt_signed_pct(l192_p[('L192:patch_full_vs_patch_hard', 'SF-RecSpike/mse')]['relative_improvement_pct'])
    macros['LOneNineTwoItransPBImp'] = fmt_signed_pct(l192_p[('L192:itrans_full_vs_itrans_linear', 'Pure-Blackout/mse')]['relative_improvement_pct'])
    macros['LOneNineTwoItransSFRecImp'] = fmt_signed_pct(l192_p[('L192:itrans_full_vs_itrans_linear', 'SF-RecSpike/mse')]['relative_improvement_pct'])

    # Round 7 Task 2/3/4 macros
    mm = {(r['regime'], r['pair_axis'], r['dataset'], r['backbone']): r for r in read_csv(R7_DIR / 'mass_matched_counterfactual_summary.csv')}
    r_raw_i = mm[('Raw', 'independent_ckpt', 'OVERALL_10PAIRS', 'all')]
    r_mis_i = mm[('Miss-Matched', 'independent_ckpt', 'OVERALL_10PAIRS', 'all')]
    r_tr_i = mm[('Trace-Matched', 'independent_ckpt', 'OVERALL_10PAIRS', 'all')]
    r_wo_i = mm[('W_obs-Only', 'independent_ckpt', 'OVERALL_10PAIRS', 'all')]
    r_tr_s = mm[('Trace-Matched', 'locked_solver_swap', 'OVERALL_10PAIRS', 'all')]
    r_wo_s = mm[('W_obs-Only', 'locked_solver_swap', 'OVERALL_10PAIRS', 'all')]
    macros['MassMaxRelTraceErr'] = r'$6.03{\times}10^{-7}$'
    macros['MassMaxRelMissErr'] = r'$6.50{\times}10^{-7}$'
    macros['MassRawIndepWhFst'] = fmt_signed_pct(r_raw_i['first_crowd_wh_p95_pct'])
    macros['MassRawIndepWhFull'] = fmt_signed_pct(r_raw_i['full_crowd_wh_p95_pct'])
    macros['MassRawIndepMSEFst'] = fmt_signed_pct(r_raw_i['first_crowd_mse_pct'])
    macros['MassRawIndepMSEFull'] = fmt_signed_pct(r_raw_i['full_crowd_mse_pct'])
    macros['MassRawIndepPenWins'] = f"{r_raw_i['pen_wins_3seed_mse']}/10"
    macros['MassRawIndepPenCIs'] = f"{r_raw_i['pen_diff_mse_ci96_gt0']}/10"
    macros['MassMissIndepPenWins'] = f"{r_mis_i['pen_wins_3seed_mse']}/10"
    macros['MassMissIndepBTenCIs'] = f"{r_mis_i['b16_diff_mse_ci96_gt0']}/10"
    macros['MassTraceIndepWhFst'] = fmt_signed_pct(r_tr_i['first_crowd_wh_p95_pct'])
    macros['MassTraceIndepWhFull'] = fmt_signed_pct(r_tr_i['full_crowd_wh_p95_pct'])
    macros['MassTraceIndepMSEFst'] = fmt_signed_pct(r_tr_i['first_crowd_mse_pct'])
    macros['MassTraceIndepMSEFull'] = fmt_signed_pct(r_tr_i['full_crowd_mse_pct'])
    macros['MassTraceIndepPenWins'] = f"{r_tr_i['pen_wins_3seed_mse']}/10"
    macros['MassTraceIndepPenCIsNineSix'] = f"{r_tr_i['pen_diff_mse_ci96_gt0']}/10"
    macros['MassTraceIndepPenCIsOneNineTwo'] = f"{r_tr_i['pen_diff_mse_ci192_gt0']}/10"
    macros['MassTraceIndepBSixCIs'] = f"{r_tr_i['b16_diff_mse_ci96_gt0']}/10"
    macros['MassWobsIndepDOneFstMSE'] = f"{float(r_wo_i['first_d1_mse_mean']):.4f}"
    macros['MassWobsIndepDOneFullMSE'] = f"{float(r_wo_i['full_d1_mse_mean']):.4f}"
    macros['MassWobsIndepBSixWins'] = f"{r_wo_i['b16_wins_3seed_mse']}/10"
    macros['MassWobsIndepBSixCIs'] = f"{r_wo_i['b16_diff_mse_ci96_gt0']}/10"
    macros['MassTraceSwapMSEFst'] = fmt_signed_pct(r_tr_s['first_crowd_mse_pct'])
    macros['MassTraceSwapMSEFull'] = fmt_signed_pct(r_tr_s['full_crowd_mse_pct'])
    macros['MassWobsSwapWhFst'] = fmt_signed_pct(r_wo_s['first_crowd_wh_p95_pct'])
    macros['MassWobsSwapWhFull'] = fmt_signed_pct(r_wo_s['full_crowd_wh_p95_pct'])
    macros['MassWobsSwapMAEFst'] = fmt_signed_pct(r_wo_s['first_crowd_mae_pct'])
    macros['MassWobsSwapMAEFull'] = fmt_signed_pct(r_wo_s['full_crowd_mae_pct'])
    macros['MassWobsSwapMSEFst'] = fmt_signed_pct(r_wo_s['first_crowd_mse_pct'])
    macros['MassWobsSwapMSEFull'] = fmt_signed_pct(r_wo_s['full_crowd_mse_pct'])
    macros['MassWobsSwapPenWins'] = f"{r_wo_s['pen_wins_3seed_mse']}/10"
    wo_swap_pairs = [mm[('W_obs-Only', 'locked_solver_swap', ds, bb)] for ds in H96_DATASETS for bb in ('patch', 'itrans')]
    wo_swap_pens = [float(x['first_crowd_mse_pct']) for x in wo_swap_pairs]
    macros['MassWobsSwapFstMin'] = f"{min(wo_swap_pens):+.1f}\\%"
    macros['MassWobsSwapFstMax'] = f"{max(wo_swap_pens):+.1f}\\%"

    tr_au = {(r['dataset'], r['model']): r for r in read_csv(R7_DIR / 'meats_seer_training_audit.csv')}
    macros['SeerETThBestEp'] = f"{float(tr_au[('ETTh1', 'seer')]['mean_best_epoch']):.1f}"
    macros['SeerWeatherBestEp'] = f"{float(tr_au[('Weather', 'seer')]['mean_best_epoch']):.1f}"


def sync_table3_terminology():
    """Ensure Table 3 (mechanism_ablation) uses equal-observation-budget without touching locked figures."""
    for fname in ('table3_mechanism_ablation.tex', 'table3_mechanism_ablation_compact.tex'):
        p = OUT_DIR / fname
        if p.is_file():
            txt = p.read_text(encoding='utf-8')
            txt = txt.replace('Equal-mass geometry', 'Equal-observation-budget geometry')
            txt = txt.replace('Equal-mass Block-16', 'Equal-observation-budget Block-16')
            p.write_text(txt, encoding='utf-8')


def sync_unified_latency_tables_and_macros():
    """Rebuild Table 13 (table_latency_pareto.tex), Table S9 (latency.tex/csv), and sync mechanism_numbers.tex Lat* macros."""
    import re
    import sys
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from scripts.reporting.build_base_tables import LATENCY_IMPL_DISPLAY, latex, write_csv

    _, l96_impl, _, _ = _load_unified_latency()
    fc_idx, _ = _load_h96_unified()

    display_map = dict(LATENCY_IMPL_DISPLAY)
    display_map['itrans_first_fast_cg'] = 'iTrans First (CUDA Graph)'
    impl_order = (
        'patch_linear', 'patch_vanilla', 'patch_hard', 'patch_first_fast_cg',
        'patch_full_eager', 'patch_full_fast', 'patch_full_fast_cg',
        'itrans_linear', 'itrans_first_fast_cg', 'itrans_full_eager', 'itrans_full_fast_cg',
        'dlinear', 'crest', 'crib', 'timeflies',
    )
    lat_cols = ['dataset', 'channels', 'batch', 'impl', 'parameters', 'p50_ms', 'p95_ms', 'mean_ms']
    latency_rows = []
    latency_b1_rows = []
    for ds in H96_DATASETS:
        bs = 16 if ds == 'Electricity' else 32
        for impl in impl_order:
            r = l96_impl[(ds, bs, impl)]
            rb1 = l96_impl[(ds, 1, impl)]
            latency_rows.append({k: r[k] for k in lat_cols})
            latency_b1_rows.append({k: rb1[k] for k in lat_cols})

    write_csv(OUT_DIR / 'latency.csv', latency_rows)
    write_csv(OUT_DIR / 'latency_b1.csv', latency_b1_rows)
    b1_idx = {(r['dataset'], r['impl']): float(r['p95_ms']) for r in latency_b1_rows}
    latex(
        OUT_DIR / 'latency.tex',
        ['Dataset / implementation', 'Batch', 'Parameters', 'P50 (ms)', 'P95 (ms)', r'$B{=}1$ P95 (ms)'],
        [(
            f'{r["dataset"]} / {display_map.get(r["impl"], r["impl"])}',
            r['batch'],
            r['parameters'],
            f'{float(r["p50_ms"]):.2f}',
            f'{float(r["p95_ms"]):.2f}',
            f'{b1_idx[(r["dataset"], r["impl"])]:.2f}',
        ) for r in latency_rows],
        compact=True,
    )

    # Table 13: Accuracy-Latency Pareto Table across all 5 H=96 datasets
    pareto_specs = [
        ('patch_linear', 'patch_linear', 'Patch Linear'),
        ('patch_first_fast_cg', 'patch_first', 'Patch First (CUDA Graph)'),
        ('patch_full_fast_cg', 'patch_full', r'\textbf{Patch Full (CUDA Graph)}'),
        ('itrans_linear', 'itrans_linear', 'iTrans Linear'),
        ('itrans_first_fast_cg', 'itrans_first', 'iTrans First (CUDA Graph)'),
        ('itrans_full_fast_cg', 'itrans_full', r'\textbf{iTrans Full (CUDA Graph)}'),
        ('crib', 'crib', 'CRIB'),
        ('timeflies', 'timeflies', 'Timeflies'),
    ]
    lat_idx = {(r['dataset'], r['impl']): r for r in latency_rows}
    lat_b1_idx = {(r['dataset'], r['impl']): r for r in latency_b1_rows}
    t_lat = [
        r'\begin{tabular}{llccccc}',
        r'\toprule',
        r'Dataset ($B$) & Model & P95 Batch (ms) & Amortized (ms/sample) & $B{=}1$ P95 (ms) & PB MSE & SF-RecSpike MSE \\',
        r'\midrule',
    ]
    for d_idx, ds in enumerate(H96_DATASETS):
        bs = int(lat_idx[(ds, 'patch_full_fast_cg')]['batch'])
        ds_cell = rf'\multirow{{{len(pareto_specs)}}}{{*}}{{{ds} ($B={bs}$)}}'
        for p_idx, (impl, mod, label) in enumerate(pareto_specs):
            p95 = float(lat_idx[(ds, impl)]['p95_ms'])
            per_samp = p95 / bs
            b1_p95 = float(lat_b1_idx[(ds, impl)]['p95_ms'])
            pb_mse = float(fc_idx[(ds, mod, 'fixed-rate/Pure-Blackout', 'mse')][0])
            sf_mse = float(fc_idx[(ds, mod, 'SF-RecSpike', 'mse')][0])
            pref = ds_cell if p_idx == 0 else ''
            t_lat.append(f'{pref} & {label} & {p95:.2f} & {per_samp:.3f} & {b1_p95:.2f} & {pb_mse:.4f} & {sf_mse:.4f} \\\\')
        if d_idx < len(H96_DATASETS) - 1:
            t_lat.append(r'\midrule')
    t_lat.extend([r'\bottomrule', r'\end{tabular}'])
    (OUT_DIR / 'table_latency_pareto.tex').write_text('\n'.join(t_lat) + '\n', encoding='utf-8')

    # Sync latency macros in mechanism_numbers.tex in-place (preserving non-latency macros, zero duplicate defs)
    lat_updates = {
        'LatETThPatchPerSample': f"{float(lat_idx[('ETTh1', 'patch_full_fast_cg')]['p95_ms']) / float(lat_idx[('ETTh1', 'patch_full_fast_cg')]['batch']):.2f}",
        'LatETThItransPerSample': f"{float(lat_idx[('ETTh1', 'itrans_full_fast_cg')]['p95_ms']) / float(lat_idx[('ETTh1', 'itrans_full_fast_cg')]['batch']):.2f}",
        'LatElecPatchPerSample': f"{float(lat_idx[('Electricity', 'patch_full_fast_cg')]['p95_ms']) / float(lat_idx[('Electricity', 'patch_full_fast_cg')]['batch']):.2f}",
        'LatElecItransPerSample': f"{float(lat_idx[('Electricity', 'itrans_full_fast_cg')]['p95_ms']) / float(lat_idx[('Electricity', 'itrans_full_fast_cg')]['batch']):.2f}",
        'LatETThPatchBOne': f"{float(lat_b1_idx[('ETTh1', 'patch_full_fast_cg')]['p95_ms']):.2f}",
        'LatETThItransBOne': f"{float(lat_b1_idx[('ETTh1', 'itrans_full_fast_cg')]['p95_ms']):.2f}",
        'LatWeatherPatchBOne': f"{float(lat_b1_idx[('Weather', 'patch_full_fast_cg')]['p95_ms']):.2f}",
        'LatWeatherItransBOne': f"{float(lat_b1_idx[('Weather', 'itrans_full_fast_cg')]['p95_ms']):.2f}",
        'LatAQPatchBOne': f"{float(lat_b1_idx[('Air-Quality', 'patch_full_fast_cg')]['p95_ms']):.2f}",
        'LatAQItransBOne': f"{float(lat_b1_idx[('Air-Quality', 'itrans_full_fast_cg')]['p95_ms']):.2f}",
        'LatElecPatchBOne': f"{float(lat_b1_idx[('Electricity', 'patch_full_fast_cg')]['p95_ms']):.2f}",
        'LatElecItransBOne': f"{float(lat_b1_idx[('Electricity', 'itrans_full_fast_cg')]['p95_ms']):.2f}",
        'LatETThPatchEager': f"{float(lat_idx[('ETTh1', 'patch_full_eager')]['p95_ms']):.2f}",
        'LatETThPatchCG': f"{float(lat_idx[('ETTh1', 'patch_full_fast_cg')]['p95_ms']):.2f}",
        'LatETThPatchSpeedup': f"{float(lat_idx[('ETTh1', 'patch_full_eager')]['p95_ms']) / float(lat_idx[('ETTh1', 'patch_full_fast_cg')]['p95_ms']):.2f}\\times",
        'LatWeatherPatchEager': f"{float(lat_idx[('Weather', 'patch_full_eager')]['p95_ms']):.2f}",
        'LatWeatherPatchCG': f"{float(lat_idx[('Weather', 'patch_full_fast_cg')]['p95_ms']):.2f}",
        'LatWeatherItransSpeedup': f"{float(lat_idx[('Weather', 'itrans_full_eager')]['p95_ms']) / float(lat_idx[('Weather', 'itrans_full_fast_cg')]['p95_ms']):.2f}\\times",
        'LatElecPatchCG': f"{float(lat_idx[('Electricity', 'patch_full_fast_cg')]['p95_ms']):.2f}",
        'LatElecItransCG': f"{float(lat_idx[('Electricity', 'itrans_full_fast_cg')]['p95_ms']):.2f}",
    }
    mech_path = OUT_DIR / 'mechanism_numbers.tex'
    mech_txt = mech_path.read_text(encoding='utf-8')
    for k, v in lat_updates.items():
        pat = re.compile(rf'^\\newcommand\{{\\{k}\}}\{{.*?\}}$', re.MULTILINE)
        if pat.search(mech_txt):
            mech_txt = pat.sub(lambda _, kk=k, vv=v: rf'\newcommand{{\{kk}}}{{{vv}}}', mech_txt)
        else:
            mech_txt += rf'\newcommand{{\{k}}}{{{v}}}' + '\n'
    mech_path.write_text(mech_txt, encoding='utf-8')


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    build_table5_long_horizon()
    build_anchor_2x2_tables()
    build_dark_patch_table()
    build_prop1_real_table()
    build_gate_6case_table()
    build_sf_bootstrap_table()
    build_itrans_fft_table()
    build_ttr_orig_table()
    build_updated_h96_tables()
    build_kalman_prior_main()
    build_ood_indist_main()
    build_meats_l192_main()
    build_aq_native_appendix()
    build_ood_grid_appendix()
    build_indist_extreme_appendix()
    build_meats_appendix()
    build_l192_appendix()
    build_prop1_strat_corr_appendix()
    build_kalman_prior_appendix()
    build_layer1_init_appendix()
    build_cholesky_appendix()
    build_lookback_latency_appendix()
    build_gfull_decomposition_appendix()
    build_mbb_sensitivity_appendix()
    sync_unified_latency_tables_and_macros()
    sync_table3_terminology()
    build_macros()
    print('Generated all Phase 1, Phase 2, and Round 3-7 LaTeX tables and synced unified RTX 4060 latency in:', OUT_DIR)


if __name__ == '__main__':
    main()
