#!/usr/bin/env python3
"""Generate the regime overview (fig0_overview) and numerical mechanism showcase (fig_mechanisms).

All curves and matrices in fig_mechanisms are computed deterministically on CPU directly
from the repository's actual primitives (`procrustes_soap.py` and `spikeflat_kl.py`),
and exact summary metrics are archived to `mechanism_demo.json`.

Both figures (and those in make_figures.py) pass through ``check_legibility``: every visible
text element must print at >= 7.5 pt when the saved (tight-bbox) figure is scaled to the
6.6-inch text width, and labelled texts must not overlap one another.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.text import Text
import numpy as np
import torch

ROOT = Path('/workspace/TurboSOAP')
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from procrustes_soap import qr_basis_bcgs2_cholqr, procrustes_panel_guarded  # noqa: E402
from spikeflat_kl import woodbury_params_from_sketch  # noqa: E402

OUT_DIR = ROOT / 'paper' / 'arxiv_202612'
FIG_DIR = OUT_DIR / 'figures'
DEMO_JSON = OUT_DIR / 'mechanism_demo.json'

TEXT_WIDTH_IN = 6.6
MIN_PRINT_PT = 7.5

C_DARK = '#1f2937'
C_MUTED = '#4b5563'
C_FULL = '#0068a8'       # full tracked basis
C_FULL_BG = '#cfe6f6'
C_SUB = '#6a3d9a'        # tracked top-k / rank-r subspace
C_SUB_BG = '#e4d6f1'
C_SPIKE = '#197538'      # SpikeFlat-KL spike subspace
C_SPIKE_BG = '#cdebd5'
C_FLAT = '#9ca3af'       # unrotated / flat complement
C_FLAT_BG = '#f1f2f4'
C_FP32_EC = '#c85200'
C_SF_EC = C_SPIKE
C_BF16_EC = C_FULL


# =============================================================================
# Legibility gate shared by all figure scripts
# =============================================================================
def _text_items(fig: plt.Figure) -> list[Text]:
    out = []
    for t in fig.findobj(Text):
        if t.get_visible() and t.get_text().strip() and t.get_figure() is fig:
            out.append(t)
    return out


def check_legibility(fig: plt.Figure, name: str, *, min_pt: float = MIN_PRINT_PT,
                     text_width_in: float = TEXT_WIDTH_IN) -> dict[str, float]:
    """Assert printed font size >= min_pt at the target text width and no label-label overlaps."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bb = fig.get_tightbbox(renderer)
    width_in = float(bb.width) + 2 * 0.1  # savefig pad_inches=0.1
    scale = text_width_in / width_in
    texts = _text_items(fig)
    small = []
    for t in texts:
        ext = t.get_window_extent(renderer)
        if ext.width <= 0 or ext.height <= 0:
            continue
        pt = t.get_fontsize() * scale
        if pt < min_pt - 1e-6:
            small.append((t.get_text()[:50], round(pt, 2)))
    assert not small, f'{name}: {len(small)} text items print below {min_pt} pt: {small[:8]}'
    # Overlap test on free-standing labels/annotations (axes texts + figure texts), not ticks.
    labels = []
    for ax in fig.axes:
        labels += [t for t in ax.texts if t.get_visible() and t.get_text().strip()]
    labels += [t for t in fig.texts if t.get_visible() and t.get_text().strip()]
    boxes = [(t.get_text()[:40], t.get_window_extent(renderer).expanded(1.0, 1.0)) for t in labels]
    overlaps = []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i][1], boxes[j][1]
            ix = min(a.x1, b.x1) - max(a.x0, b.x0)
            iy = min(a.y1, b.y1) - max(a.y0, b.y0)
            if ix > 1.0 and iy > 1.0:
                overlaps.append((boxes[i][0], boxes[j][0]))
    assert not overlaps, f'{name}: overlapping labels {overlaps[:6]}'
    min_print = min(t.get_fontsize() for t in texts) * scale
    return {'saved_width_in': width_in, 'print_scale': scale, 'min_print_pt': min_print}


LEGIBILITY: dict[str, dict[str, float]] = {}


def save_fig(fig: plt.Figure, name: str, text_width_in: float = TEXT_WIDTH_IN) -> None:
    LEGIBILITY[name] = check_legibility(fig, name, text_width_in=text_width_in)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f'{name}.pdf', bbox_inches='tight', pad_inches=0.1)
    fig.savefig(FIG_DIR / f'{name}.png', dpi=200, bbox_inches='tight', pad_inches=0.1)
    plt.close(fig)


def font_floor(fig_width_in: float, margin: float = 1.04) -> float:
    """Nominal font size that prints at MIN_PRINT_PT when the figure is scaled to TEXT_WIDTH_IN."""
    return MIN_PRINT_PT * fig_width_in / TEXT_WIDTH_IN * margin


# =============================================================================
# Figure 1: regime overview (2 x 2)
# =============================================================================
def _box(ax, x, y, w, h, fc, ec, *, lw=1.6, ls='-', rad=0.04, z=3, hatch=None):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={rad}', facecolor=fc,
                       edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z, hatch=hatch)
    ax.add_patch(p)
    return p


def _rect(ax, x, y, w, h, fc, ec, *, lw=1.6, ls='-', z=4, hatch=None):
    p = Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z, hatch=hatch)
    ax.add_patch(p)
    return p


def _segments(ax, x, y, length, thick, segs, vertical):
    """Draw a basis strip split into segments [(frac, kind)] along its length."""
    style = {
        'full': (C_FULL_BG, C_FULL, '-', None),
        'sub': (C_SUB_BG, C_SUB, '-', None),
        'spike': (C_SPIKE_BG, C_SPIKE, '-', None),
        'flat': (C_FLAT_BG, C_FLAT, (0, (3, 2)), None),
    }
    pos = 0.0
    centers = []
    for frac, kind in segs:
        fc, ec, ls, hatch = style[kind]
        seg = frac * length
        if vertical:  # fill from the top downwards
            yy = y + length - pos - seg
            _rect(ax, x, yy, thick, seg, fc, ec, ls=ls, hatch=hatch)
            centers.append((x + thick / 2, yy + seg / 2))
        else:
            _rect(ax, x + pos, y, seg, thick, fc, ec, ls=ls, hatch=hatch)
            centers.append((x + pos + seg / 2, y + thick / 2))
        pos += seg
    return centers


def _note(ax, text, xy_text, xy_point, color, fs, elbow=False):
    ax.annotate(
        text, xy=xy_point, xytext=xy_text, fontsize=fs, color=color, ha='left', va='center', zorder=7,
        arrowprops=dict(arrowstyle='-', color=color, lw=1.4, shrinkA=3, shrinkB=0,
                        connectionstyle=('angle,angleA=180,angleB=90,rad=0' if elbow else 'arc3,rad=0')),
    )


def make_fig0_overview() -> None:
    W_IN, H_IN = 11.6, 7.02
    fs = font_floor(W_IN)                 # ~13.7 pt nominal -> >= 7.5 pt printed at 6.6 in
    fig = plt.figure(figsize=(W_IN, H_IN))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W_IN)
    ax.set_ylim(0, H_IN)
    ax.set_aspect('equal')
    ax.axis('off')
    renderer = fig.canvas.get_renderer()

    # ---- colour legend (shared), laid out by measured text width ----
    leg = [
        ('full', 'full tracked basis'),
        ('sub', r'tracked top-$k$ / rank-$r$ subspace'),
        ('spike', 'spike subspace'),
        ('flat', 'unrotated / flat complement'),
    ]
    items = []
    for kind, txt in leg:
        t = ax.text(0, 5.77, txt, fontsize=fs, color=C_DARK, va='center', ha='left')  # row under the shared step
        items.append((kind, t, t.get_window_extent(renderer).width / fig.dpi))
    sw, pad_in, gap_in = 0.36, 0.10, 0.40
    total = sum(sw + pad_in + w for _, _, w in items) + gap_in * (len(items) - 1)
    lx = (W_IN - total) / 2
    for kind, t, w in items:
        _segments(ax, lx, 5.66, sw, 0.22, [(1.0, kind)], vertical=False)
        t.set_x(lx + sw + pad_in)
        lx += sw + pad_in + w + gap_in

    # ---- shared step (every method): reuse the previous basis, multiply by the current factor, re-orthogonalize ----
    sy, sh = 6.08, 0.86
    _box(ax, 0.06, sy, W_IN - 0.12, sh, '#f8fafc', C_DARK, lw=1.6, rad=0.08, z=1)
    ax.text(0.26, sy + sh / 2, 'Shared step', fontsize=fs + 0.6, fontweight='bold', color=C_DARK, ha='left', va='center', zorder=6)
    steps = [
        (3.22, r'previous basis $Q_{t-1}$'),
        (5.78, r'apply factor $C_t\,Q_{t-1}$'),
        (8.18, 're-orthogonalize'),
        (10.30, r'new basis $Q_t$'),
    ]
    for (cx, txt) in steps:
        ax.text(cx, sy + sh / 2, txt, fontsize=fs, color=C_DARK, ha='center', va='center', zorder=6,
                bbox=dict(boxstyle='round,pad=0.28', fc='#ffffff', ec=C_FULL, lw=1.3))
    for x0a, x1a in ((4.30, 4.56), (7.00, 7.26), (9.12, 9.40)):
        ax.annotate('', xy=(x1a, sy + sh / 2), xytext=(x0a, sy + sh / 2),
                    arrowprops=dict(arrowstyle='-|>', color=C_DARK, lw=1.6), zorder=6)

    margin, gap = 0.06, 0.14
    card_w = (W_IN - 2 * margin - gap) / 2
    card_h = (5.48 - margin - gap) / 2
    origins = [
        (margin, margin + card_h + gap), (margin + card_w + gap, margin + card_h + gap),
        (margin, margin), (margin + card_w + gap, margin),
    ]
    dm, dff = r'$d_{\mathrm{model}}$', r'$d_{\mathrm{ff}}$'
    # notes: (strip, segment index, text, colour, note y offset from W bottom, elbow)
    cards = [
        dict(
            title='Track I-A: One-sided SOAP', accent=C_FULL,
            rows=[(1.0, 'full')], cols=[(1.0, 'flat')], core_frac=None,
            notes=[('rows', 0, r'$Q_L$: full basis', C_FULL, 0.40, False),
                   ('cols', 0, dff + ' axis: unrotated', '#4b5563', 1.00, False)],
            footer='Rotate Adam along the model axis only.',
        ),
        dict(
            title=r'Track I-B: ProcrustesSOAP (top-$k$ panel)', accent='#0d9488',
            rows=[(0.32, 'sub'), (0.68, 'full')], cols=[(1.0, 'flat')], core_frac=None,
            notes=[('rows', 0, r'top-$k$ panel: rotated', C_SUB, 0.60, False),
                   ('rows', 1, 'tail: minimal shift', C_FULL, 0.17, False),
                   ('cols', 0, dff + ' axis: unrotated', '#4b5563', 1.00, False)],
            footer='Update the leading eigenspace and' + '\n' + 'minimally rotate the tail.',
        ),
        dict(
            title='Track I-C: CoreRes-SOAP (low-rank wide axis)', accent=C_SUB,
            rows=[(1.0, 'full')], cols=[(0.28, 'sub'), (0.72, 'flat')], core_frac=0.28,
            notes=[('rows', 0, r'$Q_L$: full basis', C_FULL, 0.30, False),
                   ('cols', 0, r'$Q_R$: rank-$r$ core', C_SUB, 1.14, True),
                   ('cols', 1, 'no wide-axis rotation', '#4b5563', 0.86, False)],
            footer='Track a low-rank core and optimize' + '\n' + 'its residual separately.',
        ),
        dict(
            title='Track II: SpikeFlat-KL (low rank on both axes)', accent=C_SPIKE,
            rows=[(0.32, 'spike'), (0.68, 'flat')], cols=[(0.20, 'spike'), (0.80, 'flat')], core_frac=None,
            notes=[('rows', 0, r'rank-$r$ spike subspace', C_SPIKE, 0.60, False),
                   ('rows', 1, r'flat tail: scalar $w_\perp$', '#4b5563', 0.17, False),
                   ('cols', 0, r'uniform rank-$r$ on ' + dff, C_SPIKE, 1.14, True)],
            footer='Low-rank whitening along both axes,' + '\n' + 'with no moment transport.',
        ),
    ]

    for (x0, y0), c in zip(origins, cards):
        acc = c['accent']
        _box(ax, x0, y0, card_w, card_h, '#ffffff', acc, lw=2.0, rad=0.08, z=1)
        tb_h = 0.40
        _box(ax, x0, y0 + card_h - tb_h, card_w, tb_h, acc, acc, lw=0, rad=0.08, z=2)
        _rect(ax, x0, y0 + card_h - tb_h, card_w, 0.1, acc, acc, lw=0, z=2)
        ax.text(x0 + 0.16, y0 + card_h - tb_h / 2, c['title'], fontsize=fs + 0.6, fontweight='bold',
                color='white', ha='left', va='center', zorder=5)

        # ---- matrix schematic: W (d_model x d_ff), row basis strip right, column basis strip on top ----
        w_w, w_h = 2.05, 2.05 * 3 / 8          # d_ff ~ (8/3) d_model
        wx, wy = x0 + 0.62, y0 + 0.98
        strip, sgap = 0.21, 0.07
        rx = wx + w_w + sgap
        ty = wy + w_h + sgap
        cf = c['core_frac']
        if cf:
            _rect(ax, wx, wy, w_w * cf, w_h, C_SUB_BG, C_DARK, lw=0, z=3)
            _rect(ax, wx + w_w * cf, wy, w_w * (1 - cf), w_h, C_FLAT_BG, C_DARK, lw=0, z=3)
            ax.plot([wx + w_w * cf] * 2, [wy, wy + w_h], color=C_SUB, lw=1.5, ls=(0, (3, 2)), zorder=4)
            _rect(ax, wx, wy, w_w, w_h, 'none', C_DARK, lw=1.8, z=5)
            ax.text(wx + w_w * cf / 2, wy + w_h / 2, 'proj.\ncore', fontsize=fs, color=C_SUB, ha='center', va='center',
                    fontweight='bold', linespacing=0.95, zorder=6)
            ax.text(wx + w_w * (cf + 1) / 2, wy + w_h / 2, 'orth.\nresidual', fontsize=fs, color=C_MUTED, ha='center',
                    va='center', fontweight='bold', linespacing=0.95, zorder=6)
        else:
            _rect(ax, wx, wy, w_w, w_h, '#fafafa', C_DARK, lw=1.8, z=3)
            ax.text(wx + w_w / 2, wy + w_h / 2, r'$W$', fontsize=fs + 5, color=C_DARK, ha='center', va='center', zorder=6)
        row_c = _segments(ax, rx, wy, w_h, strip, c['rows'], vertical=True)
        col_c = _segments(ax, wx, ty, w_w, strip, c['cols'], vertical=False)
        ax.text(wx - 0.08, wy + w_h / 2, dm, fontsize=fs, rotation=90, ha='right', va='center', color=C_DARK)
        ax.text(wx - 0.08, ty + strip / 2, dff, fontsize=fs, ha='right', va='center', color=C_DARK)

        nx = rx + strip + 0.30
        for side, idx, txt, col, dy, elbow in c['notes']:
            ny = wy + dy
            if side == 'rows':
                pt = (rx + strip, row_c[idx][1])
            elif elbow:
                pt = (col_c[idx][0], ty + strip)
            else:
                pt = (wx + w_w, ty + strip / 2) if idx == len(c['cols']) - 1 else (col_c[idx][0], ty + strip)
            _note(ax, txt, (nx, ny), pt, col, fs, elbow=elbow)

        # ---- footer sentence ----
        ax.plot([x0 + 0.15, x0 + card_w - 0.15], [y0 + 0.83, y0 + 0.83], color='#e5e7eb', lw=1.2, zorder=2)
        ax.text(x0 + card_w / 2, y0 + 0.42, c['footer'], fontsize=fs, fontweight='bold', color=C_DARK,
                ha='center', va='center', linespacing=1.3, zorder=6)

    save_fig(fig, 'fig0_overview')


# =============================================================================
# Figure 2: numerical mechanisms (1 x 3)
# =============================================================================
def make_fig_mechanisms() -> dict[str, Any]:
    """3-panel real CPU numerical showcase computed from procrustes_soap.py and spikeflat_kl.py.

      (a) Procrustes (T o T) structured transport heatmap
      (b) SpikeFlat-KL coupled -1/2 Woodbury whitening vs. uncoupled -1/4
      (c) Stiefel basis conditioning sigma_i(Q) vs. ill-conditioned C
    """
    torch.manual_seed(20261208)
    np.random.seed(20261208)

    # Track I figure (transport structure + basis conditioning) prints at 0.84 text width;
    # Track II figure (spike-and-flat gains) prints at 0.50 text width.
    TW_SOAP, TW_KL = 0.84 * TEXT_WIDTH_IN, 0.50 * TEXT_WIDTH_IN
    W_IN, H_IN = 10.6, 5.4
    fs = MIN_PRINT_PT * W_IN / TW_SOAP * 1.04
    fig, (ax1, ax3) = plt.subplots(1, 2, figsize=(W_IN, H_IN), gridspec_kw=dict(width_ratios=[1.0, 1.12]))
    W_KL, H_KL = 6.4, 5.6
    fs_kl = MIN_PRINT_PT * W_KL / TW_KL * 1.04
    fig_kl, ax2 = plt.subplots(figsize=(W_KL, H_KL))
    axes = (ax1, ax3)

    # Keep exact RNG draw order (Stiefel -> SpikeFlat -> Procrustes) so archived metrics stay invariant.
    # ---- Panel (c) data: Stiefel conditioning vs. BF16 covariance ----
    d_a = 256
    idx_a = np.arange(1, d_a + 1, dtype=np.float64)
    lam_true = torch.tensor(idx_a ** (-2.8), dtype=torch.float32)
    q_star, _ = torch.linalg.qr(torch.randn(d_a, d_a, dtype=torch.float32))
    cov_fp32 = (q_star * lam_true.unsqueeze(0)) @ q_star.T
    cov_fp32 = 0.5 * (cov_fp32 + cov_fp32.T)

    cov_bf16 = cov_fp32.to(torch.bfloat16).float()
    cov_bf16 = 0.5 * (cov_bf16 + cov_bf16.T)
    eig_bf16 = torch.linalg.eigvalsh(cov_bf16).flip(0).abs().numpy()
    eig_fp32 = torch.linalg.eigvalsh(cov_fp32).flip(0).clamp_min(1e-12).numpy()

    skew_a = torch.randn(d_a, d_a, dtype=torch.float32)
    skew_a = 0.03 * (skew_a - skew_a.T) / np.sqrt(d_a)
    q_init = torch.matrix_exp(skew_a) @ q_star
    q_bf16, _, ok_a, _ = qr_basis_bcgs2_cholqr(
        cov_fp32.unsqueeze(0), q_init.unsqueeze(0), torch.bfloat16, num_panels=8, orth_tol=1e-2
    )
    q_bf16_f = q_bf16[0].float()
    sv_q_bf16 = torch.linalg.svdvals(q_bf16_f).numpy()
    kappa_c = float(eig_fp32[0] / eig_fp32[-1])
    kappa_q = float(sv_q_bf16[0] / sv_q_bf16[-1])
    orth_err_q = float(torch.linalg.matrix_norm(q_bf16_f.T @ q_bf16_f - torch.eye(d_a), ord=2).item())
    tail_rel_err_bf16_cov = float(np.median(np.abs(eig_bf16[128:] - eig_fp32[128:]) / eig_fp32[128:]))

    # ---- Panel (b) data: coupled -1/2 spike-and-flat whitening ----
    d_b, r_b, r_ext_b = 256, 32, 40
    eps_rel = 1e-3
    idx_b = np.arange(1, d_b + 1, dtype=np.float64)
    lam_b = torch.tensor(idx_b ** (-1.6), dtype=torch.float32)
    q_star_b, _ = torch.linalg.qr(torch.randn(d_b, d_b, dtype=torch.float32))
    cov_b = (q_star_b * lam_b.unsqueeze(0)) @ q_star_b.T
    q_ext_b = q_star_b[:, :r_ext_b].unsqueeze(0).contiguous()
    y_ext_b = torch.bmm(cov_b.unsqueeze(0), q_ext_b)
    tr_b = lam_b.sum().view(1)

    diff_w, tau = woodbury_params_from_sketch(
        y_ext_b, q_ext_b, tr_b, 1.0, r=r_b, dim=d_b, eps_rel=eps_rel
    )
    tau_val = float(tau[0].item())
    w_sf = np.full(d_b, tau_val, dtype=np.float64)
    w_sf[:r_b] = (diff_w[0] + tau[0]).numpy()

    eps_abs = eps_rel * float(tr_b.item()) / float(d_b) + 1e-12
    w_oracle_half = (lam_b.numpy() + eps_abs) ** (-0.5)
    w_quarter = ((lam_b.numpy() + eps_abs) ** (-0.25)) * (w_oracle_half[0] / ((lam_b.numpy()[0] + eps_abs) ** (-0.25)))

    # ---- Panel (a) data: Procrustes (T o T) transport heatmap ----
    d_c, k_c = 64, 16
    idx_c = np.arange(1, d_c + 1, dtype=np.float64)
    lam_c = torch.tensor(idx_c ** (-1.5), dtype=torch.float32)
    q0_c, _ = torch.linalg.qr(torch.randn(d_c, d_c, dtype=torch.float32))
    a_skew = torch.randn(d_c, d_c, dtype=torch.float32)
    a_skew = 0.14 * (a_skew - a_skew.T) / np.sqrt(d_c)
    rot_c = torch.matrix_exp(a_skew)
    q_rot = rot_c @ q0_c
    cov1_c = (q_rot * lam_c.unsqueeze(0)) @ q_rot.T
    cov1_c = 0.5 * (cov1_c + cov1_c.T)

    scores_c = (q0_c * (cov1_c @ q0_c)).sum(dim=-2).unsqueeze(0)
    q_new_c, order_c, ok_c, _ = procrustes_panel_guarded(
        cov1_c.unsqueeze(0), q0_c.to(torch.bfloat16).unsqueeze(0), scores_c,
        k=k_c, compute_dtype=torch.bfloat16, basis_dtype=torch.bfloat16,
        qr_passes=3, polar_mode='pe10', orth_tol=1e-2,
    )
    q0_ord = q0_c[:, order_c[0]]
    qn_f = q_new_c[0].float()
    t_mat = (qn_f.T @ q0_ord).numpy()
    t_sq = t_mat ** 2
    t_log = np.log10(np.maximum(t_sq, 1e-8))

    tail_diag_mean = float(np.mean(np.diag(t_sq)[k_c:]))
    tail_offdiag_max = float(np.max(t_sq[k_c:, k_c:] - np.diag(np.diag(t_sq[k_c:, k_c:]))))
    proc_orth_err = float(torch.linalg.matrix_norm(qn_f.T @ qn_f - torch.eye(d_c), ord=2).item())

    for a in axes:
        a.tick_params(labelsize=fs)
    ax2.tick_params(labelsize=fs_kl)

    # ---- (a) Procrustes (T o T) ----
    im = ax1.imshow(t_log, cmap='YlGnBu', vmin=-6.0, vmax=0.0, origin='upper', aspect='equal', interpolation='nearest')
    ax1.axvline(k_c - 0.5, color='#dc2626', lw=1.6, ls='--')
    ax1.axhline(k_c - 0.5, color='#dc2626', lw=1.6, ls='--')
    # Block labels sit outside the heatmap (top edge) so nothing covers the data.
    ax1.text(k_c / 2 - 0.5, -2.2, 'head', fontsize=fs, color='#991b1b', ha='center', va='bottom')
    ax1.text((k_c + d_c) / 2 - 0.5, -2.2, 'tail', fontsize=fs, color='#991b1b', ha='center', va='bottom')
    cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.03)
    cbar.set_label(r'$\log_{10} T_{ij}^2$', fontsize=fs)
    cbar.ax.tick_params(labelsize=fs)
    ticks = [0, 15, 31, 47, 63]
    ax1.set_xticks(ticks)
    ax1.set_xticklabels([str(t + 1) for t in ticks])
    ax1.set_yticks(ticks)
    ax1.set_yticklabels([str(t + 1) for t in ticks])
    ax1.set_xlabel('old basis index $j$', fontsize=fs + 0.5)
    ax1.set_ylabel('new basis index $i$', fontsize=fs + 0.5)
    ax1.set_title(rf'(a) Panel-refresh transport $T \odot T$', fontsize=fs + 1, fontweight='bold', pad=fs * 1.9)

    # ---- (b) SpikeFlat-KL coupled -1/2 whitening ----
    ax2.axvspan(r_b, d_b, color='#f3f4f6', alpha=0.8, zorder=0)
    ax2.axvline(r_b, color=C_MUTED, ls=':', lw=1.3)
    ax2.plot(idx_b, w_oracle_half, color=C_DARK, lw=2.6, alpha=0.6, label=r'oracle $(\lambda_i+\delta)^{-1/2}$')
    ax2.plot(idx_b, w_sf, color=C_SF_EC, lw=2.4, label=rf'SpikeFlat-KL ($r={r_b}$)')
    ax2.plot(idx_b, w_quarter, color='#d97706', lw=2.0, ls='--', label=r'uncoupled $(\lambda_i+\delta)^{-1/4}$')
    ax2.text(r_b + 4, 1.05, rf'$r={r_b}$', fontsize=fs_kl, color=C_MUTED, ha='left', va='bottom')
    ax2.text(250, 18.5, r'$w_\perp = (\bar{\lambda}_\perp + \delta)^{-1/2}$' + '\n' + rf'$= {tau_val:.1f}$ (flat tail)',
             fontsize=fs_kl, fontweight='bold', color=C_SF_EC, ha='right', va='center', linespacing=1.2)
    ax2.set_yscale('log')
    ax2.set_xlim(1, d_b)
    ax2.set_ylim(0.75, float(w_oracle_half[-1]) * 1.8)
    ax2.set_xlabel('eigenmode index $i$', fontsize=fs_kl + 0.5)
    ax2.set_ylabel(r'whitening gain $w_i$', fontsize=fs_kl + 0.5)
    ax2.grid(True, alpha=0.25, ls='--')
    for sp in ('top', 'right'):
        ax2.spines[sp].set_visible(False)
    ax2.legend(loc='upper center', bbox_to_anchor=(0.5, -0.20), frameon=False, fontsize=fs_kl, handlelength=1.8,
               ncol=1, borderaxespad=0.0)

    # ---- (c) Stiefel conditioning ----
    ax3.plot(idx_a, eig_fp32 / eig_fp32[0], color=C_FP32_EC, lw=2.3,
             label=rf'FP32 $\lambda_i(C)$, $\kappa \approx {kappa_c / 1e6:.1f}{{\times}}10^6$')
    ax3.plot(idx_a, np.maximum(eig_bf16 / eig_fp32[0], 1e-8), color='#b91c1c', lw=1.6, ls='--', alpha=0.9,
             label=r'$|\lambda_i(\mathrm{BF16}(C))|$: sign flips ($\lambda_i<0$)')
    ax3.plot(idx_a, sv_q_bf16, color=C_BF16_EC, lw=2.6, label=r'BF16 $\sigma_i(Q)$ (BCGS2)')
    ax3.axhline(2.0 ** (-8), color='#9ca3af', ls=':', lw=1.3)
    ax3.text(250, 2.0 ** (-8) / 1.5, r'BF16 roundoff $2^{-8}$', fontsize=fs, color='#6b7280', ha='right', va='top')
    ax3.text(250, 0.30, f'$\\kappa(Q) = {kappa_q:.3f}$\n$\\|Q^\\top Q - I\\|_2 = {orth_err_q:.3f}$', fontsize=fs,
             fontweight='bold', color=C_BF16_EC, ha='right', va='top', linespacing=1.2)
    ax3.set_yscale('log')
    ax3.set_xlim(1, d_a)
    ax3.set_ylim(1e-7, 4.0)
    ax3.set_xlabel('eigenmode index $i$', fontsize=fs + 0.5)
    ax3.set_ylabel('normalized magnitude', fontsize=fs + 0.5)
    ax3.set_title(r'(b) Basis vs. covariance in BF16', fontsize=fs + 1, fontweight='bold', pad=fs * 1.9)
    ax3.grid(True, alpha=0.25, ls='--')
    for sp in ('top', 'right'):
        ax3.spines[sp].set_visible(False)
    ax3.legend(loc='upper center', bbox_to_anchor=(0.5, -0.24), frameon=False, fontsize=fs, handlelength=1.8,
               ncol=1, borderaxespad=0.0)

    fig.tight_layout(w_pad=1.6)
    save_fig(fig, 'fig_mech_soap', text_width_in=TW_SOAP)
    fig_kl.tight_layout()
    save_fig(fig_kl, 'fig_mech_kl', text_width_in=TW_KL)

    stats = {
        'seed': 20261208,
        'panel_a_procrustes_transport': {
            'dim': d_c,
            'k': k_c,
            'procrustes_ok': bool(ok_c[0].item()),
            'q_new_orth_err_2': proc_orth_err,
            'tail_diag_t2_mean': tail_diag_mean,
            'tail_offdiag_t2_max': tail_offdiag_max,
        },
        'panel_b_spikeflat_woodbury': {
            'dim': d_b,
            'rank': r_b,
            'r_ext': r_ext_b,
            'eps_rel': eps_rel,
            'tau': tau_val,
            'w_mode_1': float(w_sf[0]),
            'w_mode_r': float(w_sf[r_b - 1]),
            'oracle_mode_r': float(w_oracle_half[r_b - 1]),
            'max_head_rel_err': float(np.max(np.abs(w_sf[:r_b] - w_oracle_half[:r_b]) / w_oracle_half[:r_b])),
        },
        'panel_c_stiefel_vs_bf16_cov': {
            'dim': d_a,
            'kappa_cov_fp32': kappa_c,
            'kappa_q_bf16': kappa_q,
            'q_bf16_orth_err_2': orth_err_q,
            'bcgs2_ok': bool(ok_a[0].item()),
            'bf16_cov_tail_median_rel_err': tail_rel_err_bf16_cov,
        },
    }
    DEMO_JSON.write_text(json.dumps(stats, indent=2) + '\n')
    return stats


def main() -> None:
    make_fig0_overview()
    stats = make_fig_mechanisms()
    print(f'Generated fig0_overview, fig_mech_soap and fig_mech_kl in {FIG_DIR}')
    print(json.dumps(stats, indent=2))
    print(json.dumps(LEGIBILITY, indent=2))


if __name__ == '__main__':
    main()
