#!/usr/bin/env python3
"""Generate publication figures (vector PDF + 200 DPI PNG) for the arXiv report.

Every plotted number is read from ``stats_manifest.json`` (written by build_stats_and_tables.py)
or, for validation curves, from the archived run summaries. All figures pass the shared
``check_legibility`` gate in make_method_figures.py (>= 7.5 pt printed at 6.6 in text width,
no overlapping labels).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import make_method_figures as mmf
from make_method_figures import font_floor, save_fig

ROOT = Path('/workspace/TurboSOAP')
REPORTS = ROOT / 'reports'
OUT_DIR = ROOT / 'paper' / 'arxiv_202612'
MANIFEST_PATH = OUT_DIR / 'stats_manifest.json'

TOKENS_PER_STEP = 128 * 1024
C_TXT = '#374151'

# Frame-coded palette:
#   First-order: gray / amber
#   Track I (Rotated-frame SOAP): navy / blue / teal / indigo
#   Track II (World-frame Coupled KL-Shampoo): crimson / burnt-orange / rust
STYLE = {
    'AdamW': ('#5c636a', 's'),
    'Muon': ('#b45309', 'D'),
    '2-sided SOAP': ('#1e3a8a', 'P'),
    '2-sided SOAP (tuned)': ('#2563eb', 'H'),
    '1-sided SOAP': ('#0284c7', 'o'),
    'ProcrustesSOAP': ('#0d9488', '^'),
    'ProcrustesSOAP + tail rot.': ('#0891b2', 'v'),
    'CoreRes-SOAP': ('#6d28d9', 'd'),
    'Grafted Shampoo': ('#9d174d', '<'),
    'Dense Coupled KL': ('#be123c', 'h'),
    '1-sided Coupled KL': ('#e11d48', 'D'),
    'SpikeFlat-KL high': ('#c2410c', '*'),
    'SpikeFlat-KL low': ('#ea580c', 'X'),
}


def _rc(fs: float) -> None:
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': fs,
        'axes.titlesize': fs + 1.0,
        'axes.titleweight': 'bold',
        'axes.labelsize': fs + 0.5,
        'xtick.labelsize': fs,
        'ytick.labelsize': fs,
        'legend.fontsize': fs,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.grid': True,
        'grid.alpha': 0.25,
        'grid.linestyle': '--',
    })


def load_manifest() -> dict[str, Any]:
    return json.loads(MANIFEST_PATH.read_text())


def _label(ax: plt.Axes, x: float, y: float, text: str, tx: float, ty: float, color: str, fs: float,
           ha: str = 'left') -> None:
    """Method label placed at data coordinates (tx, ty) with a separate non-blocking leader line."""
    ax.annotate(
        '', xy=(x, y), xytext=(tx, ty), textcoords='data',
        arrowprops=dict(arrowstyle='-', color=color, lw=1.0, shrinkA=4, shrinkB=5, alpha=0.75), zorder=4,
    )
    ax.text(
        tx, ty, text, ha=ha, va='center', fontsize=fs, color=color, fontweight='bold', zorder=6,
        bbox=dict(boxstyle='round,pad=0.06', fc='white', ec='none', alpha=0.85),
    )


def _point(ax: plt.Axes, x: float, y: float, sd: float | None, color: str, marker: str) -> None:
    ms = {'*': 16, 'X': 12.5, 'p': 12.5, 'P': 11.5}.get(marker, 10)
    if sd is not None:
        ax.errorbar(x, y, yerr=sd, fmt=marker, color=color, markersize=ms, capsize=4, elinewidth=1.8,
                    markeredgecolor='white', markeredgewidth=0.8, zorder=5)
    else:
        ax.plot(x, y, marker, color=color, markersize=ms, markerfacecolor='white', markeredgewidth=2.2, zorder=5)


# =============================================================================
# Main results figure: held-out loss vs. optimizer-state bytes (1 x 2, broken y-axis)
# =============================================================================
ARMS_124 = [
    ('adamw', 'AdamW (FP32)', STYLE['AdamW']),
    ('regular_soap', '2-sided SOAP (FP32)', STYLE['2-sided SOAP']),
    ('turbosoap_1side', '1-sided SOAP', STYLE['1-sided SOAP']),
    ('shampoo', 'Grafted Shampoo (1-sided)', STYLE['Grafted Shampoo']),
    ('shampoo_kl', 'Dense Coupled KL', STYLE['Dense Coupled KL']),
    ('shampoo_kl_1side', '1-sided Coupled KL', STYLE['1-sided Coupled KL']),
    ('sf_factored_r384', r'SpikeFlat-KL ($r$=384)', STYLE['SpikeFlat-KL high']),
    ('sf_factored_r192', r'SpikeFlat-KL ($r$=192)', STYLE['SpikeFlat-KL low']),
]
ARMS_417 = [
    ('adamw', 'AdamW (FP32)', STYLE['AdamW']),
    ('regular_soap', r'2-sided SOAP (FP32)', STYLE['2-sided SOAP']),
    ('regular_soap_lr2.5e-3', r'2-sided SOAP (FP32, tuned LR)', STYLE['2-sided SOAP (tuned)']),
    ('turbosoap_1side', '1-sided SOAP', STYLE['1-sided SOAP']),
    ('procrustes_1side_pe8', '1-sided ProcrustesSOAP', STYLE['ProcrustesSOAP']),
    ('subspace_l_r384', r'CoreRes-SOAP (hybrid, $r$=384)', STYLE['CoreRes-SOAP']),
    # 417M Track II reference: dense coupled KL-Shampoo at its best full-horizon learning rate (0.9e-3).
    ('shampoo_kl_lr0.9e-3', 'Dense Coupled KL', STYLE['Dense Coupled KL']),
    ('shampoo_kl_1side', '1-sided Coupled KL', STYLE['1-sided Coupled KL']),
    ('sf_factored_r384', r'SpikeFlat-KL ($r$=384)', STYLE['SpikeFlat-KL high']),
    ('sf_factored_r256', r'SpikeFlat-KL ($r$=256)', STYLE['SpikeFlat-KL low']),
]
# Shared legend: one entry per marker (the low-rank SpikeFlat-KL marker is r=192 at 124M and r=256 at 417M).
FRONTIER_LEGEND = [
    ('AdamW (FP32)', 'AdamW'), ('Grafted Shampoo (1-sided)', 'Grafted Shampoo'),
    ('2-sided SOAP (FP32)', '2-sided SOAP'), ('2-sided SOAP (FP32, tuned LR)', '2-sided SOAP (tuned)'),
    ('1-sided SOAP', '1-sided SOAP'), ('1-sided ProcrustesSOAP', 'ProcrustesSOAP'),
    (r'CoreRes-SOAP (hybrid, $r$=384)', 'CoreRes-SOAP'), ('Dense Coupled KL', 'Dense Coupled KL'),
    ('1-sided Coupled KL', '1-sided Coupled KL'),
    (r'SpikeFlat-KL ($r$=384)', 'SpikeFlat-KL high'), (r'SpikeFlat-KL ($r$=192 / 256)', 'SpikeFlat-KL low'),
]
MS = {'*': 16, 'X': 12.5, 'p': 12.5, 'P': 11.5}


def _break_marks(ax_top: plt.Axes, ax_bot: plt.Axes) -> None:
    kw = dict(marker=[(-1, -0.6), (1, 0.6)], markersize=11, linestyle='none', color='#333333', mec='#333333',
              mew=1.3, clip_on=False, zorder=10)
    ax_top.plot([0], [0], transform=ax_top.transAxes, **kw)
    ax_bot.plot([0], [1], transform=ax_bot.transAxes, **kw)


def make_fig1_frontier(m: dict[str, Any]) -> None:
    W_IN, H_IN = 12.4, 6.5
    fs = font_floor(W_IN, margin=1.08)
    _rc(fs)
    fig = plt.figure(figsize=(W_IN, H_IN))
    ratio = 4.15                                         # bottom : top height, equal nats per inch on both
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, ratio], hspace=0.06, wspace=0.20,
                          left=0.085, right=0.985, top=0.925, bottom=0.39)
    panels = (
        ('exp_124m', ARMS_124, '(a) 124M, 2.2B tokens ($n$=3)', (3.0300, 3.0610), 3.0860,
         {'regular_soap': 1.0}, [('shampoo_kl', 'Dense Coupled KL', (-12, 0), 'right'),
                                 ('turbosoap_1side', '1-sided SOAP', (0, 22), 'center'),
                                 ('shampoo_kl_1side', '1-sided\nCoupled KL', (14, 2), 'left'),
                                 ('sf_factored_r192', r'SpikeFlat-KL ($r$=192)', (14, 12), 'left')]),
        ('exp_417m', ARMS_417, '(b) 417M, 4.2B tokens ($n$=2)', (2.7605, 2.7855), 2.8193,
         {'regular_soap': 0.95, 'regular_soap_lr2.5e-3': 1.05, 'turbosoap_1side': 0.96, 'procrustes_1side_pe8': 1.04},
         [('shampoo_kl_lr0.9e-3', 'Dense Coupled KL', (0, 17), 'center'),
          ('turbosoap_1side', '1-sided SOAP', (13, -9), 'left'),
          ('shampoo_kl_1side', '1-sided\nCoupled KL', (-13, 0), 'right'),
          ('sf_factored_r256', r'SpikeFlat-KL ($r$=256)', (12, 20), 'left')]),
    )
    for col, (exp, arms, title, ylim_bot, top_lo, jitter, callouts) in enumerate(panels):
        ax_t = fig.add_subplot(gs[0, col])
        ax_b = fig.add_subplot(gs[1, col], sharex=ax_t)
        span = ylim_bot[1] - ylim_bot[0]
        ax_b.set_ylim(*ylim_bot)
        ax_t.set_ylim(top_lo, top_lo + span / ratio)
        data = m[exp]
        sty = {k: st for k, _, st in arms}
        xy = {}
        for key, _, (color, marker) in arms:
            r = data[key]
            x = r['bytes_per_param'] * jitter.get(key, 1.0)
            xy[key] = (x, r['sealed_mean'])
            for ax in (ax_t, ax_b):
                ax.errorbar(x, r['sealed_mean'], yerr=r['sealed_sd'], fmt=marker, color=color,
                            markersize=MS.get(marker, 10), capsize=4, elinewidth=1.8, markeredgecolor='white',
                            markeredgewidth=0.8, zorder=5)
        for ax in (ax_t, ax_b):
            ax.set_xscale('log')
            ax.axvline(4.0, color='#444444', ls='--', lw=1.4, zorder=1)
            ax.set_xlim(1.6, 38.0)
        ax_t.spines['bottom'].set_visible(False)
        ax_t.tick_params(axis='x', which='both', bottom=False, labelbottom=False)
        ax_t.set_yticks([round(data['adamw']['sealed_mean'], 2)])
        ax_t.grid(axis='x', visible=False)
        _break_marks(ax_t, ax_b)
        ax_b.set_xticks([2, 4, 8, 16, 32])
        ax_b.set_xticklabels(['2', '4', '8', '16', '32'])
        ax_b.minorticks_off()
        ax_b.set_xlabel('state bytes per matrix parameter (log scale)')
        if col == 0:
            ax_b.set_ylabel(r'held-out CE $\downarrow$')
        ax_t.set_title(title, loc='left')
        ax_t.annotate('AdamW (FP32)', xy=xy['adamw'], xytext=(14, 0), textcoords='offset points', fontsize=fs,
                      color=STYLE['AdamW'][0], fontweight='bold', ha='left', va='center')
        for key, text, off, ha in callouts:
            ax_b.annotate(text, xy=xy[key], xytext=off, textcoords='offset points', fontsize=fs, color=sty[key][0],
                          fontweight='bold', ha=ha, va='center', zorder=6)
    handles = [plt.Line2D([], [], ls='none', marker=STYLE[sk][1], color=STYLE[sk][0],
                          markersize=MS.get(STYLE[sk][1], 10) - 1, markeredgecolor='white') for _, sk in FRONTIER_LEGEND]
    handles.append(plt.Line2D([], [], color='#444444', ls='--', lw=1.4))
    fig.legend(handles, [lbl for lbl, _ in FRONTIER_LEGEND] + ['BF16 AdamW would use 4.0'], loc='lower center', bbox_to_anchor=(0.53, 0.0), ncol=3,
               frameon=False, fontsize=fs, handletextpad=0.3, columnspacing=1.6)
    save_fig(fig, 'fig1_frontier')


# =============================================================================
# Stepwise SOAP ablation (single panel; loss change with optimizer time and bytes as text columns)
# =============================================================================
LADDER = [
    ('exp_417m_ladder', 'rung0_reg_fp32_perm', 'R0: 2-sided SOAP (FP32, per-tensor QR)', '2-sided SOAP'),
    ('exp_417m_ladder', 'rung1_reg_fp32_ov', r'R1: + overlap $V$ transport', '2-sided SOAP'),
    ('exp_417m_ladder', 'rung2_bf16mvq_hh10_ov', r'R2: + BF16 moments and basis', 'Muon'),
    ('exp_417m_ladder', 'rung3_turbosoap_2side', 'R3: + batched block orthogonalization', '2-sided SOAP (tuned)'),
    ('exp_417m_ladder', 'rung4_turbosoap_1side', 'R4: + drop MLP-axis factor (1-sided SOAP)', '1-sided SOAP'),
    ('exp_417m_ladder', 'ctrl_rung3_2side_lr2.8e-3', r'Control: R3 at 1.4$\times$ learning rate', '2-sided SOAP (tuned)'),
    ('exp_417m_ladder', 'alt_procrustes_2side_p10q50_vsum_fixed', r'2-sided ProcrustesSOAP (10 polar steps)$^\ddagger$', 'ProcrustesSOAP'),
    ('exp_417m_ladder', 'alt_procrustes_2side_p10q50_exp25', r'  + 25% tail rotation$^\ddagger$', 'ProcrustesSOAP + tail rot.'),
    ('exp_417m_algo_4k', 'procrustes_2side_pe8_p3', '2-sided ProcrustesSOAP (8 polar steps)', 'ProcrustesSOAP'),
]


def make_fig2_ladder(m: dict[str, Any]) -> None:
    W_IN, H_IN = 12.4, 4.5
    fs = font_floor(W_IN)
    _rc(fs)
    fig, ax = plt.subplots(figsize=(W_IN, H_IN))
    yi = np.arange(len(LADDER))[::-1].astype(float)
    yi[-3:] -= 0.5
    ax.axvline(0.0, color='#444444', lw=1.2, zorder=1)
    x_ms, x_bp = 0.0121, 0.0152
    for y, (exp, key, lbl, sk) in zip(yi, LADDER):
        r = m[exp][key]
        color, marker = STYLE[sk]
        se = None if key == 'rung0_reg_fp32_perm' else r['delta_vs_r0_se']
        ax.errorbar(r['delta_vs_r0'], y, xerr=se, fmt=marker, color=color, markersize=10, capsize=3.5,
                    elinewidth=1.8, markeredgecolor='white', markeredgewidth=0.8, zorder=5)
        ax.text(x_ms, y, f"{r['opt_ms']:.0f}", fontsize=fs, ha='right', va='center', color=C_TXT)
        ax.text(x_bp, y, f"{r['bytes_per_param']:.1f}", fontsize=fs, ha='right', va='center', color=C_TXT)
    ax.text(x_ms, yi[0] + 1.0, 'opt (ms)', fontsize=fs, ha='right', va='center', color=C_TXT, fontweight='bold')
    ax.text(x_bp, yi[0] + 1.0, 'B/p', fontsize=fs, ha='right', va='center', color=C_TXT, fontweight='bold')
    ax.set_yticks(yi)
    ax.set_yticklabels([lbl for _, _, lbl, _ in LADDER])
    ax.set_ylim(yi[-1] - 0.7, yi[0] + 1.5)
    ax.set_xlim(-0.0078, 0.0156)
    ax.set_xticks([-0.005, 0.0, 0.005])
    ax.set_xticklabels(['-0.005', '0', '+0.005'])
    ax.axvspan(0.0092, 0.0156, color='white', zorder=2, lw=0)
    ax.grid(axis='y', visible=False)
    ax.set_xlabel(r'$\Delta$ dev CE vs. R0 ($\pm$1 window SE; lower is better)', x=0.36)
    fig.tight_layout()
    save_fig(fig, 'fig2_ladder')


# =============================================================================
# Systems figure: single-matrix refresh cost vs. width + 70B optimizer time vs. state bytes (1 x 2)
# =============================================================================
def make_fig3_systems(m: dict[str, Any]) -> None:
    W_IN, H_IN = 12.6, 4.45
    fs = font_floor(W_IN, margin=1.06)
    _rc(fs)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W_IN, H_IN), gridspec_kw=dict(width_ratios=[1.0, 1.22]))

    fr = m['systems']['factor_refresh']
    dims = [r['dim'] for r in fr]
    xi = np.arange(len(dims))
    series = [
        ('householder_ms', 'Householder QR', '2-sided SOAP'),
        ('bcgs2_ms', 'batched block orthogonalization', '1-sided SOAP'),
        ('procrustes_ms', r'top-$k$ panel refresh ($k=d/8$)', 'ProcrustesSOAP'),
        ('sf_scholqr3_fp32_ms', r'thin sketch refresh ($s \leq 544$)', 'SpikeFlat-KL high'),
    ]
    for field, lbl, sk in series:
        color, marker = STYLE[sk]
        ax1.plot(xi, [r[field] for r in fr], marker=marker, ms=(13 if marker == '*' else 8), lw=2.2, color=color, label=lbl)
    ax1.set_yscale('log')
    ax1.set_xticks(xi)
    ax1.set_xticklabels([str(d) for d in dims])
    ax1.set_ylim(0.6, 6000.0)
    ax1.set_xlim(-0.25, len(dims) - 0.75)
    ax1.set_xlabel('matrix width $d$')
    ax1.set_ylabel('one refresh (ms, log scale)')
    ax1.set_title('(a) Refresh cost of one factor', loc='left')
    ax1.legend(loc='upper left', ncol=1, frameon=False, handlelength=1.6, borderaxespad=0.3, labelspacing=0.3)

    s70 = {r['arm']: r for r in m['systems']['scaled_70b'] if r.get('status') == 'ok'}
    pts_70 = [
        ('adamw', 'AdamW (FP32)', STYLE['AdamW'], (-12, 14), 'right'),
        ('sf_factored_r512', r'SpikeFlat-KL ($r$=512)', STYLE['SpikeFlat-KL high'], (-6, 19), 'left'),
        ('subspace_both_r512', 'CoreRes-SOAP (dual-axis)', STYLE['CoreRes-SOAP'], (14, -4), 'left'),
        ('procrustes_1side_p10q50', '1-sided ProcrustesSOAP', STYLE['ProcrustesSOAP'], (-14, 0), 'right'),
        ('turbosoap_1side', '1-sided SOAP', STYLE['1-sided SOAP'], (0, 18), 'center'),
    ]
    # Region with less state than BF16 AdamW (255 GiB): shaded, so labels never sit on a reference line.
    ax2.axvspan(60.0, 255.0, color='#64748b', alpha=0.13, lw=0, zorder=0)
    ax2.text(157.0, 1.02, 'below\nBF16 AdamW\n(255 GiB)', fontsize=fs, color='#444444', ha='center', va='bottom', linespacing=1.1)
    for arm, lbl, (col, mk), off, ha in pts_70:
        r = s70[arm]
        x = r['matrix_state_gib']
        y = r['opt_mean_scaled_ms'] / 1000.0
        ax2.plot(x, y, mk, color=col, markersize={'*': 16, 'P': 11.5}.get(mk, 10.5), markeredgecolor='white',
                 markeredgewidth=0.9, zorder=5)
        ax2.annotate(lbl, xy=(x, y), xytext=off, textcoords='offset points', fontsize=fs, color=col,
                     fontweight='bold', ha=ha, va='center', zorder=6)
    ax2.set_yscale('log')
    ax2.set_xlim(60, 600)
    ax2.set_ylim(0.9, 100.0)
    ax2.set_xlabel('70B matrix state (GiB)')
    ax2.set_ylabel('70B optimizer step (s, log scale)')
    ax2.set_title('(b) 70B: optimizer time vs. state', loc='left')

    fig.tight_layout(w_pad=2.4)
    save_fig(fig, 'fig3_systems')


# =============================================================================
# Appendix Figure: paired dev-CE improvement over AdamW vs. training step (1 x 2)
# =============================================================================
def _curve(run_dir: Path, name: str) -> tuple[np.ndarray, np.ndarray]:
    s = json.loads((run_dir / f'{name}_summary.json').read_text())
    return (np.array([v['step'] for v in s['validations']], dtype=np.float64),
            np.array([v['ce'] for v in s['validations']], dtype=np.float64))


LR_CONTROL_DIR = REPORTS / 'fw_417m_kl_lr_control_20261214'   # full-horizon coupled KL-Shampoo learning-rate control
STAGE2_DIR = REPORTS / 'fw_full_horizon_stage2_20261213'   # full-horizon one-sided coupled KL-Shampoo runs


def paired_delta_curves(run_dir: Path, prefix: str, seeds: tuple[int, ...],
                        arm_dir: Path | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    deltas, grid = [], None
    for sd in seeds:
        st_a, ce_a = _curve(run_dir, f'adamw_s{sd}')
        st_b, ce_b = _curve(arm_dir or run_dir, f'{prefix}_s{sd}')
        assert np.array_equal(st_a, st_b), f'eval grid mismatch: {prefix}_s{sd}'
        if grid is None:
            grid = st_a
        assert np.array_equal(grid, st_a)
        deltas.append(ce_b - ce_a)
    mat = np.stack(deltas)
    sdv = mat.std(axis=0, ddof=1) if len(seeds) > 1 else np.zeros(mat.shape[1])
    return grid, mat.mean(axis=0), sdv


def make_fig4_convergence(m: dict[str, Any]) -> None:
    W_IN, H_IN = 12.4, 9.6
    fs = font_floor(W_IN, margin=1.045)
    _rc(fs)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W_IN, H_IN))

    sty124 = {k: st for k, _, st in ARMS_124}
    sty417 = {k: st for k, _, st in ARMS_417}
    lab124 = {k: lb for k, lb, _ in ARMS_124}
    lab417 = {k: lb for k, lb, _ in ARMS_417}
    s3, s2 = (206, 207, 208), (206, 207)
    arms_124 = [
        ('regular_soap_lr2.0e-3', 'regular_soap', s3),
        ('turbosoap_lr2.5e-3', 'turbosoap_1side', s3),
        ('shampoo', 'shampoo', s3),
        ('shampoo_kl_2side_w200', 'shampoo_kl', s3),
        ('shampoo_kl_1side_w200', 'shampoo_kl_1side', s3, STAGE2_DIR),
        ('sf_factored_r384_w200', 'sf_factored_r384', s3),
        ('sf_factored_r192_w200', 'sf_factored_r192', s3),
    ]
    arms_417 = [
        ('regular_soap', 'regular_soap', s2),
        ('regular_soap_lr2.5e-3', 'regular_soap_lr2.5e-3', s2),
        ('turbosoap', 'turbosoap_1side', s2),
        ('procrustes_1side_pe8', 'procrustes_1side_pe8', s2),
        ('subspace_l_r384', 'subspace_l_r384', s2),
        ('shampoo_kl_2side_lr0.9e-3', 'shampoo_kl_lr0.9e-3', s2, LR_CONTROL_DIR),
        ('shampoo_kl_1side', 'shampoo_kl_1side', s2, STAGE2_DIR),
        ('sf_factored_r384', 'sf_factored_r384', s2),
        ('sf_factored_r256', 'sf_factored_r256', s2),
    ]
    panels = (
        (ax1, REPORTS / 'fw_chinchilla_124m_2p2b_20261205', arms_124, sty124, lab124, '(a) 124M ($n$=3)', 16_800,
         (-0.130, 0.014)),
        (ax2, REPORTS / 'fw_417m_4p2b_20261206', arms_417, sty417, lab417, '(b) 417M ($n$=2)', 32_000,
         (-0.090, 0.024)),
    )
    for ax, run_dir, arms, sty, lab, title, total, ylim in panels:
        ax.axhline(0.0, color=STYLE['AdamW'][0], lw=2.0, ls='--', zorder=2)
        ax.text(total / 1000.0 * 0.99, 0.0015, 'AdamW', fontsize=fs, color=STYLE['AdamW'][0], ha='right', va='bottom')
        for prefix, key, seeds, *arm_dir in arms:
            st, mean, sdv = paired_delta_curves(run_dir, prefix, seeds, arm_dir[0] if arm_dir else None)
            keep = st > 0
            color, marker = sty[key]
            x = st[keep] / 1000.0
            ms = {'*': 13, 'X': 9, 'p': 9}.get(marker, 7.5)
            ax.plot(x, mean[keep], color=color, ls='-', lw=2.2, marker=marker, ms=ms, zorder=4)
            if len(seeds) > 1:
                ax.fill_between(x, (mean - sdv)[keep], (mean + sdv)[keep], color=color, alpha=0.12, lw=0, zorder=3)
        ax.set_xlim(0, total / 1000.0 * 1.02)
        ax.set_ylim(*ylim)
        ax.set_xlabel('training step (thousands)')
        ax.set_ylabel(r'dev CE $-$ AdamW dev CE ($\downarrow$)')
        ax.set_title(title, loc='left', pad=fs * 3.4)
        top = ax.secondary_xaxis('top', functions=(lambda k: k * 1000.0 * TOKENS_PER_STEP / 1e9,
                                                   lambda b: b * 1e9 / TOKENS_PER_STEP / 1000.0))
        top.set_xlabel('tokens (B)', fontsize=fs)
        top.tick_params(labelsize=fs)
    leg = [(lbl, sk) for lbl, sk in FRONTIER_LEGEND if sk != 'AdamW']
    handles = [plt.Line2D([], [], color=STYLE[sk][0], lw=2.2, marker=STYLE[sk][1],
                          ms={'*': 13, 'X': 9, 'p': 9}.get(STYLE[sk][1], 7.5)) for _, sk in leg]
    fig.legend(handles, [lbl for lbl, _ in leg], loc='lower center', bbox_to_anchor=(0.52, 0.0), ncol=3,
               frameon=False, fontsize=fs, handlelength=1.6, columnspacing=1.4, handletextpad=0.4)
    fig.tight_layout(w_pad=1.8, rect=(0, 0.17, 1, 1))
    save_fig(fig, 'fig4_convergence')


def main() -> None:
    mmf.main()
    m = load_manifest()
    make_fig1_frontier(m)
    make_fig2_ladder(m)
    make_fig3_systems(m)
    make_fig4_convergence(m)
    # Remove stale duplicate appendix figure if present
    for ext in ('pdf', 'png'):
        for stem in ('fig_wide915m_appendix', 'fig3_width_synergy', 'fig_mechanisms'):
            stale = mmf.FIG_DIR / f'{stem}.{ext}'
            if stale.exists():
                stale.unlink()
    print('Legibility (printed at 6.6 in):')
    for name, v in mmf.LEGIBILITY.items():
        print(f"  {name:24s} saved width {v['saved_width_in']:.2f} in, scale {v['print_scale']:.3f}, "
              f"min printed font {v['min_print_pt']:.2f} pt")
    print(f'Generated {len(mmf.LEGIBILITY)} figures in {mmf.FIG_DIR}')


if __name__ == '__main__':
    main()
