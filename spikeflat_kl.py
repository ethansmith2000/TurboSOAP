"""Production Spike-and-Flat Woodbury KL-Shampoo optimizer (strict O(d * r) memory & refresh).

Sibling module to ``procrustes_soap.py`` and ``bf16_soap.py`` (neither modified). Implements:
  - Strict ``O(d * r)`` two-sided coupled KL-Shampoo with ZERO ``d x d`` covariance/basis
    matrices and ZERO momentum/variance basis transport:
        P_L = tau_L I + Q_L diag(d_L) Q_L^T,   P_R = tau_R I + Q_R diag(d_R) Q_R^T
    where ``Q_L in R^{m x r_L}`` tracks the top-``r_L`` coupled subspace via a scale-invariant
    FP32 linear-EMA sketch ``Y_L <- b Y_L + (1-b) (1/n) (G P_R)((G P_R)^T Q_L)`` plus exact
    scalar trace EMA ``tr_L = EMA(||G P_R||_F^2 / n)``, and ``tau_L = (sigma_perp^2 + eps)^{-1/2}``
    provides exact trace-calibrated Ledoit-Wolf spectral shrinkage across the ``(d - r)`` tail.
  - Two 10k multi-seed + 417M scale-up confirmed modes:
      * ``adam_sandwich=True`` (default, strict ``O(d * r_max)`` scale-safe; ``0.91x``
        FP32 AdamW state at 109M, ``0.72x`` at 417M, ``0.60x`` at 7B): unconditionally SPD
        Adam-first ``V^{-1/4}`` sandwich
        ``U = v_hat^{-1/4} * (P_L (v_hat^{-1/4} * (M / bc1)) P_R)`` feeding unit-variance
        ``G~ = G / (sqrt(v/bc2) + eps)`` into the coupled Spike-and-Flat KL sketches,
        still with ZERO ``V`` transport. Provides per-neuron diagonal scaling across the
        ``(d - r)`` tail so constant ``rank_cap=256`` scales cleanly to wide MLPs (``ff>=4096``).
      * ``adam_sandwich=False`` (ultra-lean zero-``V`` mode, ``0.66x`` FP32 AdamW state at
        109M, ``0.47x`` at 417M cap-256 / ``0.78x`` at proportional ``r=d/4``): zero ``V``
        buffer, pure Woodbury ``P_L M P_R``; best paired with proportional ``rank_cap``.
  - Compiled fullgraph ordinary step and compiled fullgraph stacked ``2*b`` ``sCholQR3`` +
    ``trans_Y`` refresh (strict IEEE FP32 inside ``sCholQR3``, single CPU-GPU ``all_ok``
    sync per refresh step, safe lane-masked writes, and exact per-lane Householder QR
    fallback on any rank-collapsed lane).
  - Optional zero-copy logical splitting for fused QKV / SwiGLU weights (``split_fused`` =
    ``'none' | 'qkv_only' | 'unfused'``) with no shadow parameter copies.
  - Ergonomic production safeguards: automatic FP32 decoupled AdamW fallback for 1D /
    embedding / ``precondition=False`` / tiny (<4) parameters, versioned ``state_dict`` /
    ``load_state_dict`` preserving exact FP32/BF16 dtypes across resume, safe partial or
    full ``grad is None`` lane skipping, configurable ``rms_cap``, and
    ``torch.enable_grad()`` closure handling.
"""
from __future__ import annotations

from collections import OrderedDict
from functools import partial
import math

import torch

from procrustes_soap import BF16, FP32, _apply_param_update, cholqr_shifted_guarded, mm32


# -----------------------------------------------------------------------------
# Pure functional Woodbury & compiled refresh primitives (0 graph breaks)
# -----------------------------------------------------------------------------
def _apply_woodbury_left(
    x: torch.Tensor,
    q_r: torch.Tensor,
    diff_w: torch.Tensor,
    tau: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Apply (tau I + Q_r diag(diff_w) Q_r^T) @ X in O(mnr)."""
    qx = mm32(q_r.transpose(-1, -2), x)
    qx = qx * diff_w.unsqueeze(-1)
    out = x.float() * tau.view(-1, 1, 1) + mm32(q_r, qx.to(out_dtype))
    return out.to(out_dtype)


def _apply_woodbury_right(
    x: torch.Tensor,
    q_r: torch.Tensor,
    diff_w: torch.Tensor,
    tau: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Apply X @ (tau I + Q_r diag(diff_w) Q_r^T) in O(mnr)."""
    xq = mm32(x, q_r)
    xq = xq * diff_w.unsqueeze(-2)
    out = x.float() * tau.view(-1, 1, 1) + mm32(xq.to(out_dtype), q_r.transpose(-1, -2))
    return out.to(out_dtype)


def _ord_spikeflat_kl(
    params, grads, m, yl, ql_ext, d_l, tau_l, tr_l,
    yr, qr_ext, d_r, tau_r, tr_r, age, lr, *,
    r_l: int, r_r: int, beta1: float, cov_beta: float,
    rms_cap: float, weight_decay: float, state_dtype: torch.dtype,
):
    """Compiled fullgraph ordinary step for zero-V Spike-and-Flat Woodbury KL-Shampoo."""
    g = torch.stack(grads)
    b, m_d, n_d = g.shape
    gf = g.float()
    gs = g.to(state_dtype)
    mf = beta1 * m.float() + (1.0 - beta1) * gf
    bc1_inv = 1.0 / (1.0 - beta1 ** age)

    ql = ql_ext[:, :, :r_l].contiguous()
    qr = qr_ext[:, :, :r_r].contiguous()
    pm = _apply_woodbury_left(mf.to(state_dtype), ql, d_l, tau_l, state_dtype)
    u = _apply_woodbury_right(pm, qr, d_r, tau_r, state_dtype).float() * bc1_inv
    if rms_cap > 0.0:
        u_rms = u.square().mean(dim=(1, 2)).sqrt().clamp_min(1e-12)
        cap_scale = torch.minimum(torch.ones_like(u_rms), rms_cap / u_rms)
        u = u * cap_scale.view(b, 1, 1)
    _apply_param_update(params, u, lr, 1.0 - lr * weight_decay)
    m.copy_(mf.to(state_dtype))

    gpr = _apply_woodbury_right(gs, qr, d_r, tau_r, state_dtype)
    plg = _apply_woodbury_left(gs, ql, d_l, tau_l, state_dtype)
    gpr_q = torch.bmm(gpr.transpose(-1, -2), ql_ext)
    yl.mul_(cov_beta).add_(mm32(gpr, gpr_q), alpha=(1.0 - cov_beta) / float(n_d))
    tr_l.mul_(cov_beta).add_(gpr.float().square().sum(dim=(1, 2)), alpha=(1.0 - cov_beta) / float(n_d))

    plg_q = torch.bmm(plg, qr_ext)
    yr.mul_(cov_beta).add_(mm32(plg.transpose(-1, -2), plg_q), alpha=(1.0 - cov_beta) / float(m_d))
    tr_r.mul_(cov_beta).add_(plg.float().square().sum(dim=(1, 2)), alpha=(1.0 - cov_beta) / float(m_d))


def _ord_spikeflat_kl_adam_sandwich(
    params, grads, m, v, yl, ql_ext, d_l, tau_l, tr_l,
    yr, qr_ext, d_r, tau_r, tr_r, age, lr, *,
    r_l: int, r_r: int, beta1: float, beta2: float, cov_beta: float,
    eps: float, rms_cap: float, weight_decay: float, state_dtype: torch.dtype,
):
    """Compiled fullgraph ordinary step for Adam-first V^{-1/4} SPD-sandwich Spike-and-Flat KL."""
    g = torch.stack(grads)
    b, m_d, n_d = g.shape
    gf = g.float()
    mf = beta1 * m.float() + (1.0 - beta1) * gf
    vf = beta2 * v.float() + (1.0 - beta2) * gf.square()
    bc1_inv = 1.0 / (1.0 - beta1 ** age)
    bc2_inv = 1.0 / (1.0 - beta2 ** age)
    v_inv = ((vf * bc2_inv).sqrt() + eps).reciprocal()
    v_q_inv = v_inv.sqrt()

    ql = ql_ext[:, :, :r_l].contiguous()
    qr = qr_ext[:, :, :r_r].contiguous()
    ms = ((mf * bc1_inv) * v_q_inv).to(state_dtype)
    pm = _apply_woodbury_left(ms, ql, d_l, tau_l, state_dtype)
    u = _apply_woodbury_right(pm, qr, d_r, tau_r, state_dtype).float() * v_q_inv
    if rms_cap > 0.0:
        u_rms = u.square().mean(dim=(1, 2)).sqrt().clamp_min(1e-12)
        cap_scale = torch.minimum(torch.ones_like(u_rms), rms_cap / u_rms)
        u = u * cap_scale.view(b, 1, 1)
    _apply_param_update(params, u, lr, 1.0 - lr * weight_decay)
    m.copy_(mf.to(state_dtype))
    v.copy_(vf.to(state_dtype))

    gt = (gf * v_inv).to(state_dtype)
    gpr = _apply_woodbury_right(gt, qr, d_r, tau_r, state_dtype)
    plg = _apply_woodbury_left(gt, ql, d_l, tau_l, state_dtype)
    gpr_q = torch.bmm(gpr.transpose(-1, -2), ql_ext)
    yl.mul_(cov_beta).add_(mm32(gpr, gpr_q), alpha=(1.0 - cov_beta) / float(n_d))
    tr_l.mul_(cov_beta).add_(gpr.float().square().sum(dim=(1, 2)), alpha=(1.0 - cov_beta) / float(n_d))

    plg_q = torch.bmm(plg, qr_ext)
    yr.mul_(cov_beta).add_(mm32(plg.transpose(-1, -2), plg_q), alpha=(1.0 - cov_beta) / float(m_d))
    tr_r.mul_(cov_beta).add_(plg.float().square().sum(dim=(1, 2)), alpha=(1.0 - cov_beta) / float(m_d))


def _ord_spikeflat_kl_factored_sandwich(
    params, grads, m, vr, vc, yl, ql_ext, d_l, tau_l, tr_l,
    yr, qr_ext, d_r, tau_r, tr_r, age, lr, *,
    r_l: int, r_r: int, beta1: float, beta2: float, cov_beta: float,
    eps: float, rms_cap: float, weight_decay: float, state_dtype: torch.dtype,
):
    """Compiled fullgraph ordinary step for Adafactor row/col factored-V V^{-1/4} sandwich Spike-and-Flat KL."""
    g = torch.stack(grads)
    b, m_d, n_d = g.shape
    gf = g.float()
    mf = beta1 * m.float() + (1.0 - beta1) * gf
    gf_sq = gf.square()
    vrf = beta2 * vr + (1.0 - beta2) * gf_sq.mean(dim=-1)
    vcf = beta2 * vc + (1.0 - beta2) * gf_sq.mean(dim=-2)
    bc1_inv = 1.0 / (1.0 - beta1 ** age)
    bc2_inv = 1.0 / (1.0 - beta2 ** age)
    vr_hat = vrf * bc2_inv
    vc_hat = vcf * bc2_inv
    v_mean = vr_hat.mean(dim=-1, keepdim=True).clamp_min(1e-30)
    sr = (vr_hat / v_mean).sqrt().unsqueeze(-1)
    sc = vc_hat.sqrt().unsqueeze(-2)
    v_inv = (sr * sc + eps).reciprocal()
    v_q_inv = v_inv.sqrt()

    ql = ql_ext[:, :, :r_l].contiguous()
    qr = qr_ext[:, :, :r_r].contiguous()
    ms = ((mf * bc1_inv) * v_q_inv).to(state_dtype)
    pm = _apply_woodbury_left(ms, ql, d_l, tau_l, state_dtype)
    u = _apply_woodbury_right(pm, qr, d_r, tau_r, state_dtype).float() * v_q_inv
    if rms_cap > 0.0:
        u_rms = u.square().mean(dim=(1, 2)).sqrt().clamp_min(1e-12)
        cap_scale = torch.minimum(torch.ones_like(u_rms), rms_cap / u_rms)
        u = u * cap_scale.view(b, 1, 1)
    _apply_param_update(params, u, lr, 1.0 - lr * weight_decay)
    m.copy_(mf.to(state_dtype))
    vr.copy_(vrf)
    vc.copy_(vcf)

    gt = (gf * v_inv).to(state_dtype)
    gpr = _apply_woodbury_right(gt, qr, d_r, tau_r, state_dtype)
    plg = _apply_woodbury_left(gt, ql, d_l, tau_l, state_dtype)
    gpr_q = torch.bmm(gpr.transpose(-1, -2), ql_ext)
    yl.mul_(cov_beta).add_(mm32(gpr, gpr_q), alpha=(1.0 - cov_beta) / float(n_d))
    tr_l.mul_(cov_beta).add_(gpr.float().square().sum(dim=(1, 2)), alpha=(1.0 - cov_beta) / float(n_d))

    plg_q = torch.bmm(plg, qr_ext)
    yr.mul_(cov_beta).add_(mm32(plg.transpose(-1, -2), plg_q), alpha=(1.0 - cov_beta) / float(m_d))
    tr_r.mul_(cov_beta).add_(plg.float().square().sum(dim=(1, 2)), alpha=(1.0 - cov_beta) / float(m_d))


def _ord_spikeflat_kl_factored_identity(
    params, grads, m, vr, vc, age, lr, *,
    beta1: float, beta2: float, eps: float, rms_cap: float,
    weight_decay: float, state_dtype: torch.dtype,
):
    """Compiled fullgraph ordinary step for Factored-V identity control (P_L = P_R = I)."""
    g = torch.stack(grads)
    b = g.shape[0]
    gf = g.float()
    mf = beta1 * m.float() + (1.0 - beta1) * gf
    gf_sq = gf.square()
    vrf = beta2 * vr + (1.0 - beta2) * gf_sq.mean(dim=-1)
    vcf = beta2 * vc + (1.0 - beta2) * gf_sq.mean(dim=-2)
    bc1_inv = 1.0 / (1.0 - beta1 ** age)
    bc2_inv = 1.0 / (1.0 - beta2 ** age)
    vr_hat = vrf * bc2_inv
    vc_hat = vcf * bc2_inv
    v_mean = vr_hat.mean(dim=-1, keepdim=True).clamp_min(1e-30)
    sr = (vr_hat / v_mean).sqrt().unsqueeze(-1)
    sc = vc_hat.sqrt().unsqueeze(-2)
    v_inv = (sr * sc + eps).reciprocal()
    u = (mf * bc1_inv) * v_inv
    if rms_cap > 0.0:
        u_rms = u.square().mean(dim=(1, 2)).sqrt().clamp_min(1e-12)
        cap_scale = torch.minimum(torch.ones_like(u_rms), rms_cap / u_rms)
        u = u * cap_scale.view(b, 1, 1)
    _apply_param_update(params, u, lr, 1.0 - lr * weight_decay)
    m.copy_(mf.to(state_dtype))
    vr.copy_(vrf)
    vc.copy_(vcf)


def woodbury_params_from_sketch(
    y_ext: torch.Tensor,
    q_ext: torch.Tensor,
    tr: torch.Tensor,
    bc2: torch.Tensor | float,
    *,
    r: int,
    dim: int,
    eps_rel: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract Rayleigh top-r eigenvalues and exact trace-calibrated flat tail floor tau."""
    qf = q_ext[:, :, :r].float()
    yf = y_ext[:, :, :r].float()
    lam = (qf * yf).sum(dim=-2).clamp_min(0.0) / bc2
    tr_hat = tr.clamp_min(0.0) / bc2
    lam_sum = lam.sum(dim=-1)
    tail_mean = ((tr_hat - lam_sum) / float(max(1, dim - r))).clamp_min(0.0)
    eps = eps_rel * (tr_hat / float(dim)) + 1e-12
    lam_eff = torch.maximum(lam, tail_mean.unsqueeze(-1))
    tau = (tail_mean + eps).pow(-0.5)
    diff_w = (lam_eff + eps.unsqueeze(-1)).pow(-0.5) - tau.unsqueeze(-1)
    return diff_w.contiguous(), tau.contiguous()


def _post_qr_transport_and_ritz(
    y_ord: torch.Tensor,
    q_ord: torch.Tensor,
    u_new: torch.Tensor,
    ok: torch.Tensor,
    tr: torch.Tensor | None,
    *,
    dim: int,
    eps_rel: float,
    sketch_transport: str,
    use_ritz: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Graphable post-QR sketch transport (proj or Cholesky-Nystrom) + optional full-subspace Ritz."""
    t_ext = torch.bmm(q_ord.transpose(-1, -2), u_new)
    y_proj = torch.bmm(y_ord, t_ext)
    b_sz, _, s_ext = y_ord.shape

    if sketch_transport == 'nystrom' and s_ext < dim and tr is not None:
        eye_s = torch.eye(s_ext, device=y_ord.device, dtype=FP32)
        qt_y = torch.bmm(q_ord.transpose(-1, -2), y_ord)
        b_sym = 0.5 * (qt_y + qt_y.transpose(-1, -2))
        delta = (eps_rel * (tr.clamp_min(0.0) / float(dim))).clamp_min(1e-12)
        b_reg = b_sym + delta.view(b_sz, 1, 1) * eye_s
        l_mat, info = torch.linalg.cholesky_ex(b_reg, upper=False, check_errors=False)
        ok_c = ok & (info == 0)
        l_safe = torch.where(ok_c.view(b_sz, 1, 1), l_mat, eye_s)
        sol = torch.cholesky_solve(torch.bmm(y_ord.transpose(-1, -2), u_new), l_safe, upper=False)
        y_nys = torch.bmm(y_ord, sol)
        yl_inv = torch.linalg.solve_triangular(l_safe, y_ord.transpose(-1, -2), upper=False)
        tr_nys = yl_inv.square().sum(dim=(-2, -1))
        tail_rem = ((tr.clamp_min(0.0) - tr_nys) / float(dim - s_ext)).clamp_min(0.0)
        e_res = u_new - torch.bmm(q_ord, t_ext)
        y_cand = y_nys + tail_rem.view(b_sz, 1, 1) * e_res
        y_new = torch.where(ok_c.view(b_sz, 1, 1), y_cand, y_proj)
    else:
        y_new = y_proj

    if use_ritz:
        eye_s = torch.eye(s_ext, device=y_new.device, dtype=FP32)
        ut_y = torch.bmm(u_new.transpose(-1, -2), y_new)
        b_s = 0.5 * (ut_y + ut_y.transpose(-1, -2))
        ok_bs = ok & torch.isfinite(b_s).flatten(1).all(dim=1)
        tie_break = torch.arange(s_ext, 0, -1, device=y_new.device, dtype=FP32).diag()
        b_s_safe = torch.where(ok_bs.view(b_sz, 1, 1), b_s, tie_break.unsqueeze(0))
        _, r_vecs = torch.linalg.eigh(b_s_safe)
        r_desc = r_vecs.flip(-1)
        idx_max = r_desc.abs().argmax(dim=-2, keepdim=True)
        sgn = torch.where(r_desc.gather(-2, idx_max) >= 0, 1.0, -1.0)
        r_desc = r_desc * sgn
        ok_r = ok_bs & torch.isfinite(r_desc).flatten(1).all(dim=1)
        r_rot = torch.where(ok_r.view(b_sz, 1, 1), r_desc, eye_s.unsqueeze(0))
        u_new = torch.bmm(u_new, r_rot)
        y_new = torch.bmm(y_new, r_rot)
        ok = ok & ok_r

    return u_new, y_new, ok


def _refresh_factor_graphable(
    y_ext: torch.Tensor,
    q_ext: torch.Tensor,
    *,
    state_dtype: torch.dtype,
    qr_passes: int,
    orth_tol: float,
    tr: torch.Tensor | None = None,
    eps_rel: float = 1e-3,
    sketch_transport: str = 'proj',
    use_ritz: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Graphable sorted guarded sCholQR(2 or 3) + sketch transport + optional Ritz (zero CPU syncs)."""
    qf = q_ext.float()
    scores = (qf * y_ext).sum(dim=-2)
    order = scores.argsort(dim=-1, descending=True)
    idx = order.unsqueeze(-2).expand_as(y_ext)
    y_ord = y_ext.gather(-1, idx)
    q_ord = qf.gather(-1, idx)
    u_new, ok, _ = cholqr_shifted_guarded(y_ord, passes=qr_passes, orth_tol=orth_tol)
    if sketch_transport == 'proj' and not use_ritz:
        t_ext = torch.bmm(q_ord.transpose(-1, -2), u_new)
        y_new = torch.bmm(y_ord, t_ext)
    else:
        u_new, y_new, ok = _post_qr_transport_and_ritz(
            y_ord, q_ord, u_new, ok, tr,
            dim=y_ext.shape[-2], eps_rel=eps_rel,
            sketch_transport=sketch_transport, use_ritz=use_ritz,
        )
    return u_new.to(state_dtype).contiguous(), y_new.contiguous(), ok


def _refresh_spikeflat_pair(
    yl: torch.Tensor, ql_ext: torch.Tensor, tr_l: torch.Tensor,
    d_l: torch.Tensor, tau_l: torch.Tensor,
    yr: torch.Tensor, qr_ext: torch.Tensor, tr_r: torch.Tensor,
    d_r: torch.Tensor, tau_r: torch.Tensor,
    bc2: torch.Tensor, *,
    r_l: int, r_r: int, m_d: int, n_d: int,
    eps_rel: float, qr_passes: int, orth_tol: float, state_dtype: torch.dtype, stack_lr: bool,
    sketch_transport: str = 'proj', use_ritz: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compiled fullgraph Spike-and-Flat pair refresh with safe lane-masked writes."""
    mean_l = (tr_l / float(m_d)).clamp_min(1e-24)
    mean_r = (tr_r / float(n_d)).clamp_min(1e-24)
    gamma = (mean_l / mean_r).sqrt()
    yl_b = yl / gamma.view(-1, 1, 1)
    tr_lb = tr_l / gamma
    yr_b = yr * gamma.view(-1, 1, 1)
    tr_rb = tr_r * gamma

    if stack_lr:
        b = yl.shape[0]
        y_cat = torch.cat([yl_b, yr_b], dim=0)
        q_cat = torch.cat([ql_ext, qr_ext], dim=0)
        tr_cat = torch.cat([tr_lb, tr_rb], dim=0)
        u_cat, y_cat_n, ok_cat = _refresh_factor_graphable(
            y_cat, q_cat, state_dtype=state_dtype, qr_passes=qr_passes, orth_tol=orth_tol,
            tr=tr_cat, eps_rel=eps_rel, sketch_transport=sketch_transport, use_ritz=use_ritz,
        )
        ql_n, qr_n = u_cat[:b], u_cat[b:]
        yl_n, yr_n = y_cat_n[:b], y_cat_n[b:]
        ok_l, ok_r = ok_cat[:b], ok_cat[b:]
    else:
        ql_n, yl_n, ok_l = _refresh_factor_graphable(
            yl_b, ql_ext, state_dtype=state_dtype, qr_passes=qr_passes, orth_tol=orth_tol,
            tr=tr_lb, eps_rel=eps_rel, sketch_transport=sketch_transport, use_ritz=use_ritz,
        )
        qr_n, yr_n, ok_r = _refresh_factor_graphable(
            yr_b, qr_ext, state_dtype=state_dtype, qr_passes=qr_passes, orth_tol=orth_tol,
            tr=tr_rb, eps_rel=eps_rel, sketch_transport=sketch_transport, use_ritz=use_ritz,
        )

    d_ln, tau_ln = woodbury_params_from_sketch(
        yl_n, ql_n, tr_lb, bc2, r=r_l, dim=m_d, eps_rel=eps_rel
    )
    d_rn, tau_rn = woodbury_params_from_sketch(
        yr_n, qr_n, tr_rb, bc2, r=r_r, dim=n_d, eps_rel=eps_rel
    )

    # Commit gauge-balanced traces unconditionally; mask basis/sketch/Woodbury updates per healthy lane
    # so any failed lane retains exact gauge-balanced (yl_b, ql_ext) for Householder QR fallback.
    tr_l.copy_(tr_lb)
    tr_r.copy_(tr_rb)
    ml = ok_l.view(-1, 1, 1)
    mr = ok_r.view(-1, 1, 1)
    ql_ext.copy_(torch.where(ml, ql_n, ql_ext))
    yl.copy_(torch.where(ml, yl_n, yl_b))
    d_l.copy_(torch.where(ok_l.unsqueeze(-1), d_ln, d_l))
    tau_l.copy_(torch.where(ok_l, tau_ln, tau_l))

    qr_ext.copy_(torch.where(mr, qr_n, qr_ext))
    yr.copy_(torch.where(mr, yr_n, yr_b))
    d_r.copy_(torch.where(ok_r.unsqueeze(-1), d_rn, d_r))
    tau_r.copy_(torch.where(ok_r, tau_rn, tau_r))
    return ok_l, ok_r


def _infer_split_spec(name: str, shape: tuple[int, ...], split_fused: str) -> tuple[int, int] | None:
    """Detect zero-copy logical split (split_dim, n_chunks) for fused MHA QKV / SwiGLU projections."""
    if split_fused == 'none' or len(shape) != 2:
        return None
    m_d, n_d = shape
    lname = name.lower()
    if any(tok in lname for tok in ('to_qkv', 'qkv', 'c_attn')) and m_d == 3 * n_d:
        return (0, 3)
    if split_fused == 'unfused':
        if any(tok in lname for tok in ('proj_in', 'gate_up', 'w12', 'fc_in')) and (m_d % 2 == 0) and (m_d // 2 >= 4):
            return (0, 2)
    return None


def _compute_rank(dim: int, rank_frac: float, rank_cap: int, oversample: int) -> tuple[int, int]:
    """Compute top-r Spike rank and oversampled sketch width ext <= dim (strictly 1 <= r < dim)."""
    r = min(rank_cap, max(1, int(round(dim * rank_frac))))
    r = min(r, max(1, dim // 2), dim - 1)
    ext = min(dim, r + max(0, oversample))
    return r, ext


# -----------------------------------------------------------------------------
# Production Optimizer Class
# -----------------------------------------------------------------------------
class SpikeFlatKLShampoo(torch.optim.Optimizer):
    """Strict O(d * r) Two-Sided Spike-and-Flat Woodbury KL-Shampoo optimizer.

    Args:
        params: Iterable of parameters or parameter-group dicts (supports per-group
            ``lr``, ``betas``, ``shampoo_beta``, ``eps``, ``weight_decay``,
            ``precondition`` (bool), ``param_names``, and optional ``split_chunks``).
        lr: Learning rate (default ``1.275e-3``).
        betas: ``(beta1, beta2)`` for momentum and (when ``adam_sandwich=True`` or
            AdamW fallback) second-moment EMA (default ``(0.95, 0.95)``).
        shampoo_beta: Exponential decay for the coupled linear-EMA sketches ``Y_L, Y_R``
            and scalar traces ``tr_L, tr_R`` (default ``0.95``).
        eps: Numerical epsilon for AdamW / Adam-sandwich denominator (default ``1e-8``).
        weight_decay: Decoupled weight decay (default ``0.05``).
        refresh_freq: Refresh interval ``T`` in steps (default ``2``; ``1`` refreshes every step).
        warmup_refresh_steps: Refresh every step for ``age <= warmup_refresh_steps`` to
            eliminate cold-start drift (default ``15``).
        rank_frac: Target top-r fraction of each matrix dimension (default ``0.25``).
        rank_cap: Maximum top-r rank per factor (default ``256``).
        oversample: Extra oversampling columns ``p`` in sketch ``Y_ext`` (default ``32``).
        eps_rel: Relative ridge damping ``eps_rel * (tr / d)`` on eigenvalues & flat tail
            (default ``1e-3``).
        rms_cap: Optional safety ceiling on per-matrix update RMS; set ``None`` or ``<= 0``
            to disable (default ``1.0``).
        adam_sandwich: If ``True`` (default), wraps an unconditionally SPD Adam-first
            ``V^{-1/4}`` sandwich around the coupled Spike-and-Flat KL operator (``0.91x``
            AdamW state at 109M, ``0.72x`` at 417M, zero ``V`` transport; preserves
            per-neuron scaling across the ``(d - r)`` tail under constant ``rank_cap``).
            If ``False``, uses ultra-lean zero-``V`` pure Woodbury KL-Shampoo (best paired
            with proportional ``rank_cap`` on wide MLPs).
        split_fused: Zero-copy logical splitting mode for fused QKV/SwiGLU weights:
            ``'none'`` (default, standard unfused models), ``'qkv_only'``, or ``'unfused'``.
        qr_passes: Number of shifted Cholesky-QR passes inside the guarded refresh
            (``2`` or ``3``; default ``3``, ``2`` gives ~15% faster refresh with exact
            ``orth_tol`` Householder fallback protection).
        orth_tol: Spectral-upper-bound orthogonality tolerance ``||U^T U - I||_inf`` for
            guarded ``sCholQR`` before per-lane Householder fallback (default ``1e-2``).
        state_dtype: Storage dtype for ``m``, optional ``v``, and bases ``Q_L, Q_R``
            (default ``torch.bfloat16``; sketches ``Y_L, Y_R`` and Woodbury scalars always
            stay FP32).
        compile_kernels: Use ``torch.compile(fullgraph=True, dynamic=False)`` on CUDA
            for both ordinary and stacked refresh kernels (default ``True``).
    """

    _is_spikeflat_kl = True

    def __init__(
        self,
        params,
        *,
        lr: float = 1.275e-3,
        betas: tuple[float, float] = (0.95, 0.95),
        shampoo_beta: float = 0.95,
        eps: float = 1e-8,
        weight_decay: float = 0.05,
        refresh_freq: int = 2,
        warmup_refresh_steps: int = 15,
        rank_frac: float = 0.25,
        rank_cap: int = 256,
        oversample: int = 32,
        eps_rel: float = 1e-3,
        rms_cap: float | None = 1.0,
        adam_sandwich: bool = True,
        sandwich_mode: str | None = None,
        identity_whiteners: bool = False,
        split_fused: str = 'none',
        qr_passes: int = 3,
        orth_tol: float = 1e-2,
        tf32_refresh: bool = False,
        sketch_transport: str = 'proj',
        use_ritz: bool = False,
        state_dtype: torch.dtype = BF16,
        compile_kernels: bool = True,
    ):
        if refresh_freq < 1:
            raise ValueError(f'refresh_freq must be >= 1, got {refresh_freq}')
        if warmup_refresh_steps < 0:
            raise ValueError(f'warmup_refresh_steps must be >= 0, got {warmup_refresh_steps}')
        if not (0.0 < rank_frac <= 0.5):
            raise ValueError(f'rank_frac must be in (0, 0.5], got {rank_frac}')
        if rank_cap < 1:
            raise ValueError(f'rank_cap must be >= 1, got {rank_cap}')
        if oversample < 0:
            raise ValueError(f'oversample must be >= 0, got {oversample}')
        if sandwich_mode is None:
            resolved_sandwich = 'dense' if bool(adam_sandwich) else 'none'
        else:
            if sandwich_mode not in ('dense', 'factored', 'none'):
                raise ValueError(f"sandwich_mode must be 'dense', 'factored', or 'none', got {sandwich_mode!r}")
            resolved_sandwich = str(sandwich_mode)
        if bool(identity_whiteners) and resolved_sandwich != 'factored':
            raise ValueError("identity_whiteners=True requires sandwich_mode='factored'")
        if split_fused not in ('none', 'qkv_only', 'unfused'):
            raise ValueError(f"split_fused must be 'none', 'qkv_only', or 'unfused', got {split_fused!r}")
        if qr_passes not in (2, 3):
            raise ValueError(f'qr_passes must be 2 or 3, got {qr_passes}')
        if sketch_transport not in ('proj', 'nystrom'):
            raise ValueError(f"sketch_transport must be 'proj' or 'nystrom', got {sketch_transport!r}")
        if state_dtype not in (BF16, FP32):
            raise ValueError(f'state_dtype must be bfloat16 or float32, got {state_dtype}')

        raw = list(params)
        if raw and isinstance(raw[0], torch.Tensor):
            raw = [dict(params=raw)]

        grouped: OrderedDict = OrderedDict()
        for g in raw:
            vals = list(g['params'])
            names = g.get('param_names', [f'param_{i}' for i in range(len(vals))])
            if len(names) != len(vals):
                raise ValueError('param_names length must match params length')
            g_lr = float(g.get('lr', lr))
            g_pk = float(g.get('peak_lr', g_lr))
            g_wd = float(g.get('weight_decay', weight_decay))
            g_betas = tuple(g.get('betas', betas))
            g_cb = float(g.get('shampoo_beta', shampoo_beta))
            g_eps = float(g.get('eps', eps))
            g_precond = bool(g.get('precondition', True))
            explicit_split = g.get('split_chunks', None)

            for nm, p in zip(names, vals):
                split_spec = None
                if g_precond and p.ndim == 2:
                    if explicit_split is not None:
                        s_dim, n_ch = int(explicit_split[0]), int(explicit_split[1])
                        if s_dim not in (0, 1) or n_ch < 1 or p.shape[s_dim] % n_ch != 0:
                            raise ValueError(f'Invalid split_chunks={explicit_split} for shape {tuple(p.shape)}')
                        split_spec = (s_dim, n_ch) if n_ch > 1 else None
                    else:
                        split_spec = _infer_split_spec(nm, tuple(p.shape), split_fused)

                if g_precond and p.ndim == 2:
                    cm, cn = tuple(p.shape)
                    if split_spec is not None:
                        if split_spec[0] == 0:
                            cm //= split_spec[1]
                        else:
                            cn //= split_spec[1]
                    mode = 'spikeflat' if min(cm, cn) >= 4 else 'adamw'
                    chunk_shape = (cm, cn)
                else:
                    mode = 'adamw'
                    split_spec = None
                    chunk_shape = tuple(p.shape)

                key = (
                    mode, tuple(p.shape), split_spec, p.device, p.dtype,
                    g_lr, g_pk, g_wd, g_betas, g_cb, g_eps,
                )
                tgt = grouped.setdefault(
                    key,
                    dict(
                        params=[], param_names=[], precond_mode=mode,
                        split_spec=split_spec, chunk_shape=chunk_shape,
                        lr=g_lr, peak_lr=g_pk, weight_decay=g_wd,
                        betas=g_betas, shampoo_beta=g_cb, eps=g_eps,
                        state_dtype=state_dtype,
                    ),
                )
                tgt['params'].append(p)
                tgt['param_names'].append(nm)

        defaults = dict(
            lr=float(lr), betas=tuple(betas), shampoo_beta=float(shampoo_beta),
            eps=float(eps), weight_decay=float(weight_decay), state_dtype=state_dtype,
        )
        super().__init__(list(grouped.values()), defaults)

        self.refresh_freq = int(refresh_freq)
        self.warmup_refresh_steps = int(warmup_refresh_steps)
        self.rank_frac = float(rank_frac)
        self.rank_cap = int(rank_cap)
        self.oversample = int(oversample)
        self.eps_rel = float(eps_rel)
        self.rms_cap = None if (rms_cap is None or float(rms_cap) <= 0.0) else float(rms_cap)
        self.sandwich_mode = resolved_sandwich
        self.adam_sandwich = (resolved_sandwich == 'dense')
        self.identity_whiteners = bool(identity_whiteners)
        self.split_fused = str(split_fused)
        self.qr_passes = int(qr_passes)
        self.orth_tol = float(orth_tol)
        self.tf32_refresh = bool(tf32_refresh)
        self.sketch_transport = str(sketch_transport)
        self.use_ritz = bool(use_ritz)
        self.state_dtype = state_dtype
        self.compile_kernels = bool(compile_kernels)

        self.call = 0
        self.last_event: str | None = None
        self.refresh_fallbacks = 0
        self.refresh_log: list[dict[str, int]] = []
        self._ord_fns: dict = {}
        self._ref_fns: dict = {}

    def _rank(self, dim: int) -> tuple[int, int]:
        return _compute_rank(dim, self.rank_frac, self.rank_cap, self.oversample)

    def _get_ord_fn(self, group: dict, m_d: int, n_d: int):
        dev = group['params'][0].device.type
        r_l, _ = self._rank(m_d)
        r_r, _ = self._rank(n_d)
        cap_val = 0.0 if self.rms_cap is None else self.rms_cap
        st_dt = group['state_dtype']
        key = (
            self.sandwich_mode, self.identity_whiteners, dev, r_l, r_r, group['betas'],
            group['shampoo_beta'], group['eps'], cap_val, group['weight_decay'], st_dt,
        )
        if key not in self._ord_fns:
            if self.identity_whiteners:
                base = _ord_spikeflat_kl_factored_identity
            elif self.sandwich_mode == 'dense':
                base = _ord_spikeflat_kl_adam_sandwich
            elif self.sandwich_mode == 'factored':
                base = _ord_spikeflat_kl_factored_sandwich
            else:
                base = _ord_spikeflat_kl
            fn = (
                torch.compile(base, fullgraph=True, dynamic=False)
                if (self.compile_kernels and dev == 'cuda')
                else base
            )
            if self.identity_whiteners:
                self._ord_fns[key] = partial(
                    fn, beta1=group['betas'][0], beta2=group['betas'][1],
                    eps=group['eps'], rms_cap=cap_val,
                    weight_decay=group['weight_decay'], state_dtype=st_dt,
                )
            elif self.sandwich_mode in ('dense', 'factored'):
                self._ord_fns[key] = partial(
                    fn, r_l=r_l, r_r=r_r, beta1=group['betas'][0], beta2=group['betas'][1],
                    cov_beta=group['shampoo_beta'], eps=group['eps'], rms_cap=cap_val,
                    weight_decay=group['weight_decay'], state_dtype=st_dt,
                )
            else:
                self._ord_fns[key] = partial(
                    fn, r_l=r_l, r_r=r_r, beta1=group['betas'][0],
                    cov_beta=group['shampoo_beta'], rms_cap=cap_val,
                    weight_decay=group['weight_decay'], state_dtype=st_dt,
                )
        return self._ord_fns[key]

    def _get_ref_fn(self, group: dict, m_d: int, n_d: int, r_l: int, ext_l: int, r_r: int, ext_r: int):
        dev = group['params'][0].device.type
        st_dt = group['state_dtype']
        stack_lr = (m_d == n_d) and (ext_l == ext_r) and (ext_l >= 16)
        key = (
            dev, m_d, n_d, r_l, ext_l, r_r, ext_r, self.eps_rel, self.qr_passes, self.orth_tol,
            st_dt, stack_lr, self.sketch_transport, self.use_ritz,
        )
        if key not in self._ref_fns:
            fn = (
                torch.compile(_refresh_spikeflat_pair, fullgraph=True, dynamic=False)
                if (self.compile_kernels and dev == 'cuda')
                else _refresh_spikeflat_pair
            )
            self._ref_fns[key] = partial(
                fn, r_l=r_l, r_r=r_r, m_d=m_d, n_d=n_d, eps_rel=self.eps_rel,
                qr_passes=self.qr_passes, orth_tol=self.orth_tol, state_dtype=st_dt, stack_lr=stack_lr,
                sketch_transport=self.sketch_transport, use_ritz=self.use_ritz,
            )
        return self._ref_fns[key]

    @staticmethod
    def _unpack_views(params, split_spec):
        if split_spec is None:
            return params
        s_dim, n_ch = split_spec
        return tuple(c for p in params for c in p.chunk(n_ch, dim=s_dim))

    @staticmethod
    def _unpack_grads(params, split_spec, fill_missing_zero: bool = False):
        if split_spec is None:
            if fill_missing_zero:
                return tuple(p.grad if p.grad is not None else torch.zeros_like(p) for p in params)
            return tuple(p.grad for p in params)
        s_dim, n_ch = split_spec
        out = []
        for p in params:
            g = p.grad if p.grad is not None else (torch.zeros_like(p) if fill_missing_zero else None)
            if g is None:
                out.extend([None] * n_ch)
            else:
                for ch in g.chunk(n_ch, dim=s_dim):
                    out.append(ch if ch.is_contiguous() else ch.contiguous())
        return tuple(out)

    @staticmethod
    def _cold_init_thin_q_pair(
        g_mat: torch.Tensor, ext_l: int, ext_r: int, state_dtype: torch.dtype,
        chunk_elems: int = 8_388_608,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Chunked single-SVD cold init returning (ql_ext, qr_ext) with bounded peak VRAM."""
        b, m_d, n_d = g_mat.shape
        dev = g_mat.device
        ql_out = torch.empty(b, m_d, ext_l, device=dev, dtype=state_dtype)
        qr_out = torch.empty(b, n_d, ext_r, device=dev, dtype=state_dtype)
        chunk_b = max(1, int(chunk_elems) // max(1, m_d * n_d))

        def _finish(q_init: torch.Tensor, ext: int, dim: int) -> torch.Tensor:
            if q_init.shape[-1] < ext:
                pad = torch.randn(q_init.shape[0], dim, ext - q_init.shape[-1], device=dev, dtype=FP32)
                pad = pad - torch.bmm(q_init, torch.bmm(q_init.transpose(-1, -2), pad))
                pad = torch.linalg.qr(pad, mode='reduced').Q
                q_init = torch.cat([q_init, pad], dim=-1)
            return q_init.to(state_dtype)

        for i0 in range(0, b, chunk_b):
            i1 = min(b, i0 + chunk_b)
            u, _, vh = torch.linalg.svd(g_mat[i0:i1].float(), full_matrices=False)
            ql_out[i0:i1].copy_(_finish(u[:, :, :ext_l], ext_l, m_d))
            qr_out[i0:i1].copy_(_finish(vh.transpose(-1, -2)[:, :, :ext_r], ext_r, n_d))
            del u, vh
        return ql_out.contiguous(), qr_out.contiguous()

    @staticmethod
    def _cold_init_thin_q(g_mat: torch.Tensor, ext: int, side: str, state_dtype: torch.dtype) -> torch.Tensor:
        ql, qr = SpikeFlatKLShampoo._cold_init_thin_q_pair(g_mat, ext, ext, state_dtype)
        return ql if side == 'left' else qr

    def _householder_fallback_lane(
        self, s: dict, side: str, i: int, r: int, dim: int, bc2_now: float, state_dtype: torch.dtype
    ):
        """Exact IEEE-FP32 Householder QR fallback on a single already-balanced failed lane."""
        yk, qk, trk, dk, tk = (
            ('yl', 'ql_ext', 'tr_l', 'd_l', 'tau_l')
            if side == 'l'
            else ('yr', 'qr_ext', 'tr_r', 'd_r', 'tau_r')
        )
        y_i = s[yk][i:i + 1]
        q_i = s[qk][i:i + 1].float()
        scores = (q_i * y_i).sum(dim=-2)
        order = scores.argsort(dim=-1, descending=True)
        idx = order.unsqueeze(-2).expand_as(y_i)
        y_ord = y_i.gather(-1, idx)
        q_ord = q_i.gather(-1, idx)
        u_new = torch.linalg.qr(y_ord, mode='reduced').Q
        if self.sketch_transport == 'proj' and not self.use_ritz:
            t_ext = torch.bmm(q_ord.transpose(-1, -2), u_new)
            y_new = torch.bmm(y_ord, t_ext)
        else:
            ok_one = torch.ones(1, device=y_i.device, dtype=torch.bool)
            u_new, y_new, _ = _post_qr_transport_and_ritz(
                y_ord, q_ord, u_new, ok_one, s[trk][i:i + 1],
                dim=dim, eps_rel=self.eps_rel,
                sketch_transport=self.sketch_transport, use_ritz=self.use_ritz,
            )
        q_st = u_new.to(state_dtype).contiguous()
        y_fp32 = y_new.contiguous()
        d_new, tau_new = woodbury_params_from_sketch(
            y_fp32, q_st, s[trk][i:i + 1], bc2_now, r=r, dim=dim, eps_rel=self.eps_rel
        )
        s[qk][i:i + 1].copy_(q_st)
        s[yk][i:i + 1].copy_(y_fp32)
        s[dk][i:i + 1].copy_(d_new)
        s[tk][i:i + 1].copy_(tau_new)

    def _step_adamw_group(self, group: dict, params):
        """Decoupled FP32 AdamW fallback for 1D / embedding / precondition=False / tiny tensors."""
        beta1, beta2 = group['betas']
        eps, lr, wd = group['eps'], group['lr'], group['weight_decay']
        s = self.state[params[0]]
        if not s:
            b = len(params)
            shape = params[0].shape
            dev = params[0].device
            s['m'] = torch.zeros((b, *shape), device=dev, dtype=FP32)
            s['v'] = torch.zeros_like(s['m'])
            s['step'] = torch.zeros(b, device=dev, dtype=torch.int64)
        for i, p in enumerate(params):
            if p.grad is None:
                continue
            s['step'][i].add_(1)
            step_t = int(s['step'][i].item())
            corr = math.sqrt(1.0 - beta2 ** step_t) / (1.0 - beta1 ** step_t)
            gf = p.grad.float()
            mf = beta1 * s['m'][i] + (1.0 - beta1) * gf
            vf = beta2 * s['v'][i] + (1.0 - beta2) * gf.square()
            u = mf / (vf.sqrt() + eps)
            p.copy_((p - lr * corr * u) * (1.0 - lr * wd))
            s['m'][i].copy_(mf)
            s['v'][i].copy_(vf)

    def _step_partial_spikeflat(
        self, group: dict, s: dict, p_views, g_views, age: int, do_ref: bool
    ):
        """Eager lane-masked update when only a subset of params in a batched group have grads."""
        m_d, n_d = group['chunk_shape']
        r_l, _ = self._rank(m_d)
        r_r, _ = self._rank(n_d)
        beta1, beta2 = group['betas']
        cb = group['shampoo_beta']
        eps, lr, wd = group['eps'], group['lr'], group['weight_decay']
        st_dt = group['state_dtype']
        cap_val = 0.0 if self.rms_cap is None else self.rms_cap
        bc1 = 1.0 - beta1 ** age
        bc2_v = 1.0 - beta2 ** age
        bc2_c = 1.0 - cb ** (age + 1)

        for i, (pv, gv) in enumerate(zip(p_views, g_views)):
            if gv is None:
                continue
            g = gv.unsqueeze(0)
            gf = g.float()
            mf = beta1 * s['m'][i:i + 1].float() + (1.0 - beta1) * gf
            if self.identity_whiteners:
                gf_sq = gf.square()
                vrf = beta2 * s['vr'][i:i + 1] + (1.0 - beta2) * gf_sq.mean(dim=-1)
                vcf = beta2 * s['vc'][i:i + 1] + (1.0 - beta2) * gf_sq.mean(dim=-2)
                vr_hat = vrf / bc2_v
                vc_hat = vcf / bc2_v
                v_mean = vr_hat.mean(dim=-1, keepdim=True).clamp_min(1e-30)
                sr = (vr_hat / v_mean).sqrt().unsqueeze(-1)
                sc = vc_hat.sqrt().unsqueeze(-2)
                v_inv = (sr * sc + eps).reciprocal()
                u = (mf / bc1) * v_inv
                if cap_val > 0.0:
                    u_rms = u.square().mean(dim=(1, 2)).sqrt().clamp_min(1e-12)
                    cap_scale = torch.minimum(torch.ones_like(u_rms), cap_val / u_rms)
                    u = u * cap_scale.view(1, 1, 1)
                pv.copy_((pv - lr * u[0]) * (1.0 - lr * wd))
                s['m'][i].copy_(mf[0].to(st_dt))
                s['vr'][i].copy_(vrf[0])
                s['vc'][i].copy_(vcf[0])
                continue
            ql_ext = s['ql_ext'][i:i + 1]
            qr_ext = s['qr_ext'][i:i + 1]
            ql = ql_ext[:, :, :r_l]
            qr = qr_ext[:, :, :r_r]
            d_l, tau_l = s['d_l'][i:i + 1], s['tau_l'][i:i + 1]
            d_r, tau_r = s['d_r'][i:i + 1], s['tau_r'][i:i + 1]

            if self.sandwich_mode == 'dense':
                vf = beta2 * s['v'][i:i + 1].float() + (1.0 - beta2) * gf.square()
                v_sqrt = (vf / bc2_v).sqrt() + eps
                v_q = v_sqrt.sqrt()
                ms = ((mf / bc1) / v_q).to(st_dt)
                pm = _apply_woodbury_left(ms, ql, d_l, tau_l, st_dt)
                u = _apply_woodbury_right(pm, qr, d_r, tau_r, st_dt).float() / v_q
                s['v'][i].copy_(vf[0].to(st_dt))
                g_sk = (gf / v_sqrt).to(st_dt)
            elif self.sandwich_mode == 'factored':
                gf_sq = gf.square()
                vrf = beta2 * s['vr'][i:i + 1] + (1.0 - beta2) * gf_sq.mean(dim=-1)
                vcf = beta2 * s['vc'][i:i + 1] + (1.0 - beta2) * gf_sq.mean(dim=-2)
                vr_hat = vrf / bc2_v
                vc_hat = vcf / bc2_v
                v_mean = vr_hat.mean(dim=-1, keepdim=True).clamp_min(1e-30)
                vf_hat = (vr_hat.unsqueeze(-1) * vc_hat.unsqueeze(-2)) / v_mean.unsqueeze(-1)
                v_sqrt = vf_hat.sqrt() + eps
                v_q = v_sqrt.sqrt()
                ms = ((mf / bc1) / v_q).to(st_dt)
                pm = _apply_woodbury_left(ms, ql, d_l, tau_l, st_dt)
                u = _apply_woodbury_right(pm, qr, d_r, tau_r, st_dt).float() / v_q
                s['vr'][i].copy_(vrf[0])
                s['vc'][i].copy_(vcf[0])
                g_sk = (gf / v_sqrt).to(st_dt)
            else:
                pm = _apply_woodbury_left(mf.to(st_dt), ql, d_l, tau_l, st_dt)
                u = _apply_woodbury_right(pm, qr, d_r, tau_r, st_dt).float() / bc1
                g_sk = g.to(st_dt)

            if cap_val > 0.0:
                u_rms = u.square().mean(dim=(1, 2)).sqrt().clamp_min(1e-12)
                cap_scale = torch.minimum(torch.ones_like(u_rms), cap_val / u_rms)
                u = u * cap_scale.view(1, 1, 1)
            pv.copy_((pv - lr * u[0]) * (1.0 - lr * wd))
            s['m'][i].copy_(mf[0].to(st_dt))

            gpr = _apply_woodbury_right(g_sk, qr, d_r, tau_r, st_dt)
            plg = _apply_woodbury_left(g_sk, ql, d_l, tau_l, st_dt)
            gpr_q = torch.bmm(gpr.transpose(-1, -2), ql_ext)
            s['yl'][i:i + 1].mul_(cb).add_(mm32(gpr, gpr_q), alpha=(1.0 - cb) / float(n_d))
            s['tr_l'][i:i + 1].mul_(cb).add_(gpr.float().square().sum(dim=(1, 2)), alpha=(1.0 - cb) / float(n_d))
            plg_q = torch.bmm(plg, qr_ext)
            s['yr'][i:i + 1].mul_(cb).add_(mm32(plg.transpose(-1, -2), plg_q), alpha=(1.0 - cb) / float(m_d))
            s['tr_r'][i:i + 1].mul_(cb).add_(plg.float().square().sum(dim=(1, 2)), alpha=(1.0 - cb) / float(m_d))

            if do_ref:
                mean_l = (s['tr_l'][i:i + 1] / float(m_d)).clamp_min(1e-24)
                mean_r = (s['tr_r'][i:i + 1] / float(n_d)).clamp_min(1e-24)
                gamma = (mean_l / mean_r).sqrt()
                s['yl'][i:i + 1].div_(gamma.view(1, 1, 1))
                s['tr_l'][i:i + 1].div_(gamma)
                s['yr'][i:i + 1].mul_(gamma.view(1, 1, 1))
                s['tr_r'][i:i + 1].mul_(gamma)
                self._householder_fallback_lane(s, 'l', i, r_l, m_d, bc2_c, st_dt)
                self._householder_fallback_lane(s, 'r', i, r_r, n_d, bc2_c, st_dt)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        if torch.is_autocast_enabled('cuda') or torch.is_autocast_enabled('cpu'):
            raise ValueError('Run SpikeFlatKLShampoo outside autocast')

        for group in self.param_groups:
            for p in group['params']:
                if p.grad is not None and p.grad.is_sparse:
                    raise ValueError('Sparse gradients are unsupported')

        self.call += 1
        age = self.call - 1
        do_ref = (not self.identity_whiteners) and (age > 0) and (
            (age % self.refresh_freq == 0) or (age <= self.warmup_refresh_steps)
        )
        self.last_event = 'cold' if age == 0 else ('refresh' if do_ref else 'ordinary')

        prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if torch.cuda.is_available() else False
        ref_groups: list = []
        fb_this_call = 0

        try:
            for group in self.param_groups:
                params = tuple(group['params'])
                if all(p.grad is None for p in params):
                    continue
                if group['precond_mode'] == 'adamw':
                    self._step_adamw_group(group, params)
                    continue

                split_spec = group['split_spec']
                m_d, n_d = group['chunk_shape']
                dev = params[0].device
                cb = group['shampoo_beta']
                st_dt = group['state_dtype']
                r_l, ext_l = self._rank(m_d)
                r_r, ext_r = self._rank(n_d)
                p_views = self._unpack_views(params, split_spec)
                b_eff = len(p_views)
                s = self.state[params[0]]

                if not s:
                    if self.identity_whiteners:
                        s['m'] = torch.zeros(b_eff, m_d, n_d, device=dev, dtype=st_dt)
                        s['vr'] = torch.zeros(b_eff, m_d, device=dev, dtype=FP32)
                        s['vc'] = torch.zeros(b_eff, n_d, device=dev, dtype=FP32)
                        s['age'] = torch.zeros((), device=dev, dtype=FP32)
                        s['lr'] = torch.tensor(group['lr'], device=dev, dtype=FP32)
                        continue
                    g_views = self._unpack_grads(params, split_spec, fill_missing_zero=True)
                    gs = torch.stack(g_views).to(st_dt)
                    gf = gs.float()
                    s['m'] = torch.zeros(b_eff, m_d, n_d, device=dev, dtype=st_dt)
                    bc2_0 = 1.0 - cb
                    if self.sandwich_mode == 'dense':
                        v_hat0 = gf.square()
                        s['v'] = torch.zeros_like(s['m'])
                        gt = (gf / (v_hat0.sqrt().add_(group['eps']))).to(st_dt)
                        del v_hat0, gf, gs
                        ql_ext, qr_ext = self._cold_init_thin_q_pair(gt, ext_l, ext_r, st_dt)
                        yl = bc2_0 * (
                            0.5 * ql_ext.float()
                            + 0.5 * mm32(gt, torch.bmm(gt.transpose(-1, -2), ql_ext)) / float(n_d)
                        )
                        yr = bc2_0 * (
                            0.5 * qr_ext.float()
                            + 0.5 * mm32(gt.transpose(-1, -2), torch.bmm(gt, qr_ext)) / float(m_d)
                        )
                        gt_sq_sum = gt.float().square().sum(dim=(1, 2))
                        tr_l = bc2_0 * (0.5 * float(m_d) + 0.5 * gt_sq_sum / float(n_d))
                        tr_r = bc2_0 * (0.5 * float(n_d) + 0.5 * gt_sq_sum / float(m_d))
                        del gt, gt_sq_sum
                    elif self.sandwich_mode == 'factored':
                        s['vr'] = torch.zeros(b_eff, m_d, device=dev, dtype=FP32)
                        s['vc'] = torch.zeros(b_eff, n_d, device=dev, dtype=FP32)
                        gf_sq = gf.square()
                        vr0 = gf_sq.mean(dim=-1, keepdim=True)
                        vc0 = gf_sq.mean(dim=-2, keepdim=True)
                        v_hat0 = (vr0 * vc0) / vr0.mean(dim=-2, keepdim=True).clamp_min(1e-30)
                        gt = (gf / (v_hat0.sqrt().add_(group['eps']))).to(st_dt)
                        del gf_sq, vr0, vc0, v_hat0, gf, gs
                        ql_ext, qr_ext = self._cold_init_thin_q_pair(gt, ext_l, ext_r, st_dt)
                        yl = bc2_0 * (
                            0.5 * ql_ext.float()
                            + 0.5 * mm32(gt, torch.bmm(gt.transpose(-1, -2), ql_ext)) / float(n_d)
                        )
                        yr = bc2_0 * (
                            0.5 * qr_ext.float()
                            + 0.5 * mm32(gt.transpose(-1, -2), torch.bmm(gt, qr_ext)) / float(m_d)
                        )
                        gt_sq_sum = gt.float().square().sum(dim=(1, 2))
                        tr_l = bc2_0 * (0.5 * float(m_d) + 0.5 * gt_sq_sum / float(n_d))
                        tr_r = bc2_0 * (0.5 * float(n_d) + 0.5 * gt_sq_sum / float(m_d))
                        del gt, gt_sq_sum
                    else:
                        g_sq_sum = gf.square().sum(dim=(1, 2))
                        g_rms = (g_sq_sum / float(m_d * n_d)).clamp_min(1e-16).sqrt()
                        del gf
                        ql_ext, qr_ext = self._cold_init_thin_q_pair(gs, ext_l, ext_r, st_dt)
                        yl = bc2_0 * (
                            0.5 * g_rms.view(b_eff, 1, 1) * ql_ext.float()
                            + 0.5 * mm32(gs, torch.bmm(gs.transpose(-1, -2), ql_ext))
                            / (float(n_d) * g_rms.view(b_eff, 1, 1))
                        )
                        yr = bc2_0 * (
                            0.5 * g_rms.view(b_eff, 1, 1) * qr_ext.float()
                            + 0.5 * mm32(gs.transpose(-1, -2), torch.bmm(gs, qr_ext))
                            / (float(m_d) * g_rms.view(b_eff, 1, 1))
                        )
                        tr_l = bc2_0 * (
                            0.5 * float(m_d) * g_rms
                            + 0.5 * g_sq_sum / (float(n_d) * g_rms)
                        )
                        tr_r = bc2_0 * (
                            0.5 * float(n_d) * g_rms
                            + 0.5 * g_sq_sum / (float(m_d) * g_rms)
                        )
                        del gs, g_sq_sum
                    d_l, tau_l = woodbury_params_from_sketch(
                        yl, ql_ext, tr_l, bc2_0, r=r_l, dim=m_d, eps_rel=self.eps_rel
                    )
                    d_r, tau_r = woodbury_params_from_sketch(
                        yr, qr_ext, tr_r, bc2_0, r=r_r, dim=n_d, eps_rel=self.eps_rel
                    )
                    s.update(
                        ql_ext=ql_ext, qr_ext=qr_ext, yl=yl.contiguous(), yr=yr.contiguous(),
                        tr_l=tr_l.contiguous(), tr_r=tr_r.contiguous(),
                        d_l=d_l, tau_l=tau_l, d_r=d_r, tau_r=tau_r,
                        age=torch.zeros((), device=dev, dtype=FP32),
                        lr=torch.tensor(group['lr'], device=dev, dtype=FP32),
                        bc2=torch.tensor(bc2_0, device=dev, dtype=FP32),
                    )
                    continue

                if any(p.grad is None for p in params):
                    g_views = self._unpack_grads(params, split_spec, fill_missing_zero=False)
                    self._step_partial_spikeflat(group, s, p_views, g_views, age, do_ref)
                    continue

                g_views = self._unpack_grads(params, split_spec, fill_missing_zero=False)
                s['age'].fill_(age)
                s['lr'].fill_(group['lr'])
                ord_fn = self._get_ord_fn(group, m_d, n_d)
                if self.identity_whiteners:
                    ord_fn(
                        p_views, g_views, s['m'], s['vr'], s['vc'],
                        s['age'], s['lr'],
                    )
                elif self.sandwich_mode == 'dense':
                    ord_fn(
                        p_views, g_views, s['m'], s['v'],
                        s['yl'], s['ql_ext'], s['d_l'], s['tau_l'], s['tr_l'],
                        s['yr'], s['qr_ext'], s['d_r'], s['tau_r'], s['tr_r'],
                        s['age'], s['lr'],
                    )
                elif self.sandwich_mode == 'factored':
                    ord_fn(
                        p_views, g_views, s['m'], s['vr'], s['vc'],
                        s['yl'], s['ql_ext'], s['d_l'], s['tau_l'], s['tr_l'],
                        s['yr'], s['qr_ext'], s['d_r'], s['tau_r'], s['tr_r'],
                        s['age'], s['lr'],
                    )
                else:
                    ord_fn(
                        p_views, g_views, s['m'],
                        s['yl'], s['ql_ext'], s['d_l'], s['tau_l'], s['tr_l'],
                        s['yr'], s['qr_ext'], s['d_r'], s['tau_r'], s['tr_r'],
                        s['age'], s['lr'],
                    )
                if do_ref:
                    ref_groups.append((group, s, m_d, n_d, r_l, ext_l, r_r, ext_r))

            if ref_groups:
                if torch.cuda.is_available():
                    torch.backends.cuda.matmul.allow_tf32 = self.tf32_refresh
                pending_checks = []
                for group, s, m_d, n_d, r_l, ext_l, r_r, ext_r in ref_groups:
                    cb = group['shampoo_beta']
                    bc2_now = 1.0 - cb ** (age + 1)
                    s['bc2'].fill_(bc2_now)
                    ref_fn = self._get_ref_fn(group, m_d, n_d, r_l, ext_l, r_r, ext_r)
                    ok_l, ok_r = ref_fn(
                        s['yl'], s['ql_ext'], s['tr_l'], s['d_l'], s['tau_l'],
                        s['yr'], s['qr_ext'], s['tr_r'], s['d_r'], s['tau_r'],
                        s['bc2'],
                    )
                    pending_checks.append((group, s, ok_l, ok_r, r_l, r_r, m_d, n_d, bc2_now))

                # Single CPU-GPU sync across all refreshed groups per step.
                all_ok = torch.cat([torch.cat([ok_l, ok_r]) for _, _, ok_l, ok_r, *_ in pending_checks]).all()
                if not bool(all_ok):
                    for group, s, ok_l, ok_r, r_l, r_r, m_d, n_d, bc2_now in pending_checks:
                        st_dt = group['state_dtype']
                        for i in (~ok_l).nonzero(as_tuple=False).flatten().tolist():
                            fb_this_call += 1
                            self._householder_fallback_lane(s, 'l', i, r_l, m_d, bc2_now, st_dt)
                        for i in (~ok_r).nonzero(as_tuple=False).flatten().tolist():
                            fb_this_call += 1
                            self._householder_fallback_lane(s, 'r', i, r_r, n_d, bc2_now, st_dt)
                self.refresh_fallbacks += fb_this_call
        finally:
            if torch.cuda.is_available():
                torch.backends.cuda.matmul.allow_tf32 = prev_tf32

        if do_ref:
            self.refresh_log.append(dict(age=age, fallbacks=fb_this_call))
        return loss

    def state_bytes(self) -> int:
        seen = set()
        total = 0
        for s in self.state.values():
            for t in s.values():
                if isinstance(t, torch.Tensor):
                    key = (t.data_ptr(), t.numel(), t.element_size())
                    if key not in seen:
                        seen.add(key)
                        total += t.numel() * t.element_size()
        return total

    def state_dict(self):
        result = super().state_dict()
        result['spikeflat_kl_meta'] = dict(
            version=1,
            call=self.call,
            refresh_freq=self.refresh_freq,
            warmup_refresh_steps=self.warmup_refresh_steps,
            rank_frac=self.rank_frac,
            rank_cap=self.rank_cap,
            oversample=self.oversample,
            eps_rel=self.eps_rel,
            rms_cap=self.rms_cap,
            adam_sandwich=self.adam_sandwich,
            sandwich_mode=self.sandwich_mode,
            identity_whiteners=self.identity_whiteners,
            split_fused=self.split_fused,
            qr_passes=self.qr_passes,
            orth_tol=self.orth_tol,
            tf32_refresh=self.tf32_refresh,
            sketch_transport=self.sketch_transport,
            use_ritz=self.use_ritz,
            state_dtype=str(self.state_dtype),
            refresh_fallbacks=self.refresh_fallbacks,
            group_modes=[g['precond_mode'] for g in self.param_groups],
            group_shapes=[[list(p.shape) for p in g['params']] for g in self.param_groups],
            group_splits=[list(g['split_spec']) if g['split_spec'] is not None else None for g in self.param_groups],
            refresh_log=[dict(r) for r in self.refresh_log],
        )
        return result

    def load_state_dict(self, saved):
        meta = saved.get('spikeflat_kl_meta')
        if not meta or meta.get('version') != 1:
            raise ValueError('Missing or incompatible spikeflat_kl_meta (version 1 required)')
        for field in (
            'refresh_freq', 'warmup_refresh_steps', 'rank_frac', 'rank_cap', 'oversample',
            'eps_rel', 'rms_cap', 'adam_sandwich', 'split_fused', 'orth_tol',
        ):
            if meta.get(field) != getattr(self, field):
                raise ValueError(
                    f'Checkpoint policy mismatch on {field}: {meta.get(field)} vs {getattr(self, field)}'
                )
        if meta.get('qr_passes', 3) != self.qr_passes:
            raise ValueError(
                f'Checkpoint policy mismatch on qr_passes: {meta.get("qr_passes", 3)} vs {self.qr_passes}'
            )
        saved_sm = meta.get('sandwich_mode', 'dense' if meta.get('adam_sandwich') else 'none')
        if saved_sm != self.sandwich_mode:
            raise ValueError(
                f'Checkpoint policy mismatch on sandwich_mode: {saved_sm} vs {self.sandwich_mode}'
            )
        if bool(meta.get('identity_whiteners', False)) != self.identity_whiteners:
            raise ValueError(
                f'Checkpoint policy mismatch on identity_whiteners: {meta.get("identity_whiteners", False)} vs {self.identity_whiteners}'
            )
        if meta.get('sketch_transport', 'proj') != self.sketch_transport:
            raise ValueError(
                f'Checkpoint policy mismatch on sketch_transport: {meta.get("sketch_transport", "proj")} vs {self.sketch_transport}'
            )
        if bool(meta.get('use_ritz', False)) != self.use_ritz:
            raise ValueError(
                f'Checkpoint policy mismatch on use_ritz: {meta.get("use_ritz", False)} vs {self.use_ritz}'
            )
        if meta.get('state_dtype') != str(self.state_dtype):
            raise ValueError(
                f'Checkpoint state_dtype mismatch: {meta.get("state_dtype")} vs {str(self.state_dtype)}'
            )
        cur_modes = [g['precond_mode'] for g in self.param_groups]
        cur_shapes = [[list(p.shape) for p in g['params']] for g in self.param_groups]
        cur_splits = [list(g['split_spec']) if g['split_spec'] is not None else None for g in self.param_groups]
        if (
            meta.get('group_modes') != cur_modes
            or meta.get('group_shapes') != cur_shapes
            or meta.get('group_splits') != cur_splits
        ):
            raise ValueError('Checkpoint group modes/shapes/splits mismatch')
        if len(saved['param_groups']) != len(self.param_groups):
            raise ValueError('Checkpoint group count mismatch')
        for prev_g, cur_g in zip(saved['param_groups'], self.param_groups):
            for name in ('betas', 'shampoo_beta'):
                prev_val = tuple(prev_g.get(name)) if isinstance(prev_g.get(name), list) else prev_g.get(name)
                if prev_val != cur_g.get(name):
                    raise ValueError(f'Checkpoint config mismatch on {name}')

        # Capture exact pre-cast state tensors by saved param ID so pure-BF16 model weights
        # never truncate FP32 sketches (yl/yr) or Woodbury scalars during super().load_state_dict().
        saved_ids = [pid for g in saved['param_groups'] for pid in g['params']]
        cur_params = [p for g in self.param_groups for p in g['params']]
        if len(saved_ids) != len(cur_params):
            raise ValueError('Checkpoint parameter count mismatch')
        raw_state_by_param = {
            p: saved['state'][pid]
            for pid, p in zip(saved_ids, cur_params)
            if pid in saved['state']
        }

        super().load_state_dict(saved)
        self.call = int(meta['call'])
        self.refresh_fallbacks = int(meta.get('refresh_fallbacks', 0))
        self.refresh_log = [dict(r) for r in meta.get('refresh_log', [])]

        # Restore exact mixed dtypes directly from pre-cast tensors.
        for group in self.param_groups:
            params = group['params']
            p0 = params[0]
            raw_s = raw_state_by_param.get(p0)
            if not raw_s:
                continue
            s = self.state[p0]
            dev = p0.device
            if group['precond_mode'] == 'adamw':
                s['m'] = raw_s['m'].detach().clone().to(device=dev, dtype=FP32).contiguous()
                s['v'] = raw_s['v'].detach().clone().to(device=dev, dtype=FP32).contiguous()
                s['step'] = raw_s['step'].detach().clone().to(device=dev, dtype=torch.int64).contiguous()
            else:
                st_dt = group['state_dtype']
                s['m'] = raw_s['m'].detach().clone().to(device=dev, dtype=st_dt).contiguous()
                if self.sandwich_mode == 'dense' and 'v' in raw_s:
                    s['v'] = raw_s['v'].detach().clone().to(device=dev, dtype=st_dt).contiguous()
                elif self.sandwich_mode == 'factored':
                    if 'vr' in raw_s:
                        s['vr'] = raw_s['vr'].detach().clone().to(device=dev, dtype=FP32).contiguous()
                    if 'vc' in raw_s:
                        s['vc'] = raw_s['vc'].detach().clone().to(device=dev, dtype=FP32).contiguous()
                if self.identity_whiteners:
                    for fp32_key in ('age', 'lr'):
                        s[fp32_key] = raw_s[fp32_key].detach().clone().to(device=dev, dtype=FP32).contiguous()
                else:
                    s['ql_ext'] = raw_s['ql_ext'].detach().clone().to(device=dev, dtype=st_dt).contiguous()
                    s['qr_ext'] = raw_s['qr_ext'].detach().clone().to(device=dev, dtype=st_dt).contiguous()
                    for fp32_key in ('yl', 'yr', 'tr_l', 'tr_r', 'd_l', 'tau_l', 'd_r', 'tau_r', 'age', 'lr', 'bc2'):
                        s[fp32_key] = raw_s[fp32_key].detach().clone().to(device=dev, dtype=FP32).contiguous()
