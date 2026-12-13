"""Production Guarded Procrustes-SOAP optimizer (FP32 covariance, BF16 moments/bases).

Sibling module to ``bf16_soap.py`` (which remains untouched). Implements:
  - Mixed-precision storage: world-frame FP32 covariance ``C`` with BF16 ``M, V, Q``
    (recovers ~83% of the BF16->FP32 validation-loss gap at +0.45 GiB on 109M).
  - Guarded top-k Procrustes head-panel refresh (``sCholQR3`` + cuSOLVER-free exact
    Remez degree-5 Polar Express ``PE10`` or ``QDWH2+PE4``/``QDWH5``) with pre-cast
    ``O(k^2)`` spectral-upper-bound residual guards (``||U1^T U1 - I||_inf``,
    ``||Rp^T Rp - I||_inf``, and ``S = Rp^T M_ov`` symmetry/PSD checks) and safe lane
    masking prior to any in-place state writes.
  - Exact ``O(mnk)`` doubly-stochastic variance transport (``sV``) derived from the
    algebraic identity ``T_21 = -X R_p^T`` (zero ``n x n`` matmuls; algebraic
    equivalence against dense ``(T_L^2) V (T_R^2)^T`` under exact orthogonal overlap,
    with small BF16 rounding drift).
  - Panel-blocked IEEE-FP32 ``BCGS2-CholQR(p=8)`` full-basis reset with an exact
    full-matrix ``||Q^T Q - I||_inf`` cross-panel orthogonality guard (~3x faster than
    cuSOLVER Householder QR, with per-item Householder fallback on any failed lane).
  - Optional decoupled 1-step BF16 Newton-Schulz orthogonality polish (``ns_freq``).
  - Explicit 3-stage static ``torch.cuda.CUDAGraph`` capture for refresh events with
    zero-copy ``(2, b, n, n)`` square L/R stacking and un-graphed compiled in-place
    ordinary steps (0 Dynamo graph breaks).
  - Ergonomic production safeguards: versioned ``state_dict`` / ``load_state_dict``
    preserving exact dtypes across resume, safe ``grad is None`` skipping,
    ``max_precond_dim`` one-sided / AdamW fallback, and ``torch.enable_grad()`` closure
    handling.
"""
from collections import OrderedDict
from functools import partial
import math

import torch

BF16 = torch.bfloat16
FP32 = torch.float32
FP64 = torch.float64
STATE_KEYS = ('m', 'v', 'cl', 'cr', 'ql', 'qr')


# -----------------------------------------------------------------------------
# Exact Remez optimal degree-5 odd polynomial schedule (Polar Express)
# -----------------------------------------------------------------------------
def _remez_odd_deg5(ell: float, u: float = 1.0, iters: int = 40):
    """Solve minimax_{a,b,c} max_{x in [ell, u]} |a x + b x^3 + c x^5 - 1| via Remez exchange."""
    nodes = torch.tensor(
        [ell, ell + 0.30 * (u - ell), ell + 0.72 * (u - ell), u], dtype=FP64
    )
    signs = torch.tensor([-1.0, 1.0, -1.0, 1.0], dtype=FP64)
    ones = torch.ones(4, dtype=FP64)
    a = b = c = err = 0.0
    for _ in range(iters):
        mat = torch.stack([nodes, nodes ** 3, nodes ** 5, -signs], dim=1)
        sol = torch.linalg.solve(mat, ones)
        a, b, c, err = float(sol[0]), float(sol[1]), float(sol[2]), float(sol[3])
        disc = 9.0 * b * b - 20.0 * a * c
        if disc <= 0.0 or abs(c) < 1e-30:
            break
        sq = math.sqrt(disc)
        r1 = (-3.0 * b - sq) / (10.0 * c)
        r2 = (-3.0 * b + sq) / (10.0 * c)
        roots = sorted(math.sqrt(r) for r in (r1, r2) if r > 0.0)
        if len(roots) == 2 and ell < roots[0] < roots[1] < u:
            new_nodes = torch.tensor([ell, roots[0], roots[1], u], dtype=FP64)
            if float((new_nodes - nodes).abs().max()) < 1e-14:
                nodes = new_nodes
                break
            nodes = new_nodes
        else:
            break
    return a, b, c, abs(err)


def polar_express_deg5_schedule(l0: float, steps: int, safety_u: float = 1.0002):
    """Generate `steps` exact degree-5 odd polynomials mapping [l0, safety_u] -> [1-eps, 1]."""
    ell = float(l0)
    sched = []
    for t in range(steps):
        if ell > 0.999999:
            sched.append((1.875, -1.25, 0.375))
            continue
        a, b, c, err = _remez_odd_deg5(ell, u=safety_u)
        if t < steps - 1:
            scale = 1.0 / (1.0 + err)
            a, b, c = a * scale, b * scale, c * scale
            ell = (1.0 - err) / (1.0 + err)
        else:
            ell = 1.0 - err
        sched.append((a, b, c))
    return tuple(sched), ell


def _qdwh_step_scalar(x: float, ell: float):
    dd = (4.0 * (1.0 - ell * ell) / (ell ** 4)) ** (1.0 / 3.0)
    sqd = math.sqrt(1.0 + dd)
    a = sqd + 0.5 * math.sqrt(8.0 - 4.0 * dd + 8.0 * (2.0 - ell * ell) / (ell * ell * sqd))
    b_c = (a - 1.0) ** 2 / 4.0
    c = a + b_c - 1.0
    ell_next = ell * (a + b_c * ell * ell) / (1.0 + c * ell * ell)
    x_next = x * (a + b_c * x * x) / (1.0 + c * x * x)
    return x_next, ell_next


def _qdwh2_min_after_1e5(l0: float = 1e-4) -> float:
    x, ell = 1e-5, l0
    for _ in range(2):
        x, ell = _qdwh_step_scalar(x, ell)
    return x


POLAR_PE4_AFTER_QDWH2, _ = polar_express_deg5_schedule(
    _qdwh2_min_after_1e5() * 0.9, steps=4, safety_u=1.005
)
_PE10_PRESCALE = 1.05  # Keeps ||M_ov / 1.05||_2 <= 1.0 even for drifted BF16 Q
POLAR_PE10_PURE, _ = polar_express_deg5_schedule(
    1e-5 / _PE10_PRESCALE, steps=10, safety_u=1.0005
)
_PE8_PRESCALE = 1.01  # Keeps ||M_ov / 1.01||_2 <= 1.0 under BF16 basis drift (~3e-3)
POLAR_PE8_PURE, _ = polar_express_deg5_schedule(
    1e-4 / _PE8_PRESCALE, steps=8, safety_u=1.0005
)
_PE5_PRESCALE = 1.01  # 5-step Remez Polar Express on [1e-2, 1] (~1.5e-6 ripple; pair with tf32_z1=False)
POLAR_PE5_PURE, _ = polar_express_deg5_schedule(
    1e-2 / _PE5_PRESCALE, steps=5, safety_u=1.0005
)


# -----------------------------------------------------------------------------
# Core low-level primitives (precision-safe & CUDAGraph-safe)
# -----------------------------------------------------------------------------
def mm32(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """BF16 tensor-core operands with FP32 accumulation/output on CUDA."""
    if a.dtype == BF16:
        if a.is_cuda:
            return torch.bmm(a, b, out_dtype=FP32)
        return torch.bmm(a.double(), b.double()).float()
    return torch.bmm(a, b)


def covariance_ema(old: torch.Tensor, g: torch.Tensor, beta: float) -> torch.Tensor:
    """Update world-frame covariance EMA C <- beta C + (1-beta) G G^T."""
    if old.dtype == g.dtype:
        return torch.baddbmm(old, g, g.transpose(-1, -2), beta=beta, alpha=1.0 - beta)
    product = mm32(g, g.transpose(-1, -2))
    return (beta * old.float() + (1.0 - beta) * product).to(old.dtype)


def trsm_chol_solve_right_lower(b_mat: torch.Tensor, l_lower: torch.Tensor) -> torch.Tensor:
    """Solve X (L L^T) = B <=> X = B L^{-T} L^{-1} via two batched TRSM calls."""
    y = torch.linalg.solve_triangular(l_lower.transpose(-1, -2), b_mat, upper=True, left=False)
    return torch.linalg.solve_triangular(l_lower, y, upper=False, left=False)


def _gram_row_abs_err(u: torch.Tensor, eye_k: torch.Tensor) -> torch.Tensor:
    """Row L1 norms of |U^T U - I|; row max equals ||U^T U - I||_inf >= ||U^T U - I||_2."""
    g = torch.bmm(u.transpose(-1, -2), u) - eye_k
    return g.abs().sum(dim=-1)


def _cholqr_shifted_with_rows(z: torch.Tensor, passes: int = 3, shift_s1: float | None = None,
                              orth_tol: float = 1e-2):
    """Column-normalized Shifted Cholesky-QR in FP32 returning (U, ok, diag_row_abs_err, orth_err)."""
    b, n, k = z.shape
    eye = torch.eye(k, device=z.device, dtype=FP32)
    col_norm = z.norm(dim=-2, keepdim=True)
    ok = col_norm.amin(dim=(-2, -1)) > 1e-30
    u = z * col_norm.clamp_min(1e-30).reciprocal()

    s1 = float(shift_s1) if shift_s1 is not None else max(1e-5, 2.5e-7 * math.sqrt(n) * k)
    shifts = (s1, 0.0) if passes == 2 else (s1, 1e-6, 0.0)
    for shift in shifts:
        g = torch.bmm(u.transpose(-1, -2), u)
        if shift > 0.0:
            g = g + (shift * eye)
        l_mat, info = torch.linalg.cholesky_ex(g, upper=False, check_errors=False)
        ok_step = info == 0
        ok = ok & ok_step
        l_safe = torch.where(ok_step.view(b, 1, 1), l_mat, eye)
        u = torch.linalg.solve_triangular(l_safe.transpose(-1, -2), u, upper=True, left=False)
    row_err = _gram_row_abs_err(u, eye)
    orth_err = row_err.amax(dim=-1)
    # IEEE-754: (NaN < orth_tol) is False, automatically catching upstream NaN/Inf.
    ok = ok & (orth_err < orth_tol)
    return u, ok, row_err, orth_err


def cholqr_shifted_guarded(z: torch.Tensor, passes: int = 3, shift_s1: float | None = None,
                           orth_tol: float = 1e-2):
    """Guarded Shifted Cholesky-QR in IEEE FP32 with safe lane substitution & ||U^T U - I||_inf check."""
    u, ok, _, orth_err = _cholqr_shifted_with_rows(z, passes=passes, shift_s1=shift_s1, orth_tol=orth_tol)
    return u, ok, orth_err


def _apply_pe_deg5(x: torch.Tensor, sched) -> torch.Tensor:
    for a, b_c, c in sched:
        g = torch.bmm(x.transpose(-1, -2), x)
        g2 = torch.bmm(g, g)
        x = a * x + torch.bmm(x, b_c * g + c * g2)
    return x


def polar_qdwh_guarded(m_ov: torch.Tensor, steps: int = 5, l0: float = 1e-4, orth_tol: float = 1e-2):
    """Guarded Cholesky-QDWH polar factor in IEEE FP32 with ||R^T R - I||_inf check."""
    b, k, _ = m_ov.shape
    eye = torch.eye(k, device=m_ov.device, dtype=FP32)
    ok = torch.isfinite(m_ov).flatten(1).all(1)
    x = torch.where(ok.view(b, 1, 1), m_ov, eye.expand(b, k, k))
    ell = l0
    for _ in range(steps):
        dd = (4.0 * (1.0 - ell * ell) / (ell ** 4)) ** (1.0 / 3.0)
        sqd = math.sqrt(1.0 + dd)
        a = sqd + 0.5 * math.sqrt(8.0 - 4.0 * dd + 8.0 * (2.0 - ell * ell) / (ell * ell * sqd))
        b_c = (a - 1.0) ** 2 / 4.0
        c = a + b_c - 1.0
        ell = ell * (a + b_c * ell * ell) / (1.0 + c * ell * ell)
        g = eye + c * torch.bmm(x.transpose(-1, -2), x)
        g = torch.where(ok.view(b, 1, 1), g, eye)
        l_mat, info = torch.linalg.cholesky_ex(g, upper=False, check_errors=False)
        ok = ok & (info == 0)
        l_safe = torch.where(ok.view(b, 1, 1), l_mat, eye)
        y = trsm_chol_solve_right_lower(x, l_safe)
        bc = b_c / c
        x = bc * x + (a - bc) * y
    orth_err = _gram_row_abs_err(x, eye).amax(dim=-1)
    ok = ok & torch.isfinite(orth_err) & (orth_err < orth_tol) & torch.isfinite(x).flatten(1).all(1)
    return x, ok, orth_err


def polar_qdwh2_pe4_guarded(m_ov: torch.Tensor, l0: float = 1e-4, orth_tol: float = 1e-2):
    """Hybrid polar solver: 2 Cholesky-QDWH steps + 4 exact Remez degree-5 Polar Express steps."""
    b, k, _ = m_ov.shape
    eye = torch.eye(k, device=m_ov.device, dtype=FP32)
    ok = torch.isfinite(m_ov).flatten(1).all(1)
    x = torch.where(ok.view(b, 1, 1), m_ov, eye.expand(b, k, k))
    ell = l0
    for _ in range(2):
        dd = (4.0 * (1.0 - ell * ell) / (ell ** 4)) ** (1.0 / 3.0)
        sqd = math.sqrt(1.0 + dd)
        a = sqd + 0.5 * math.sqrt(8.0 - 4.0 * dd + 8.0 * (2.0 - ell * ell) / (ell * ell * sqd))
        b_c = (a - 1.0) ** 2 / 4.0
        c = a + b_c - 1.0
        ell = ell * (a + b_c * ell * ell) / (1.0 + c * ell * ell)
        g = eye + c * torch.bmm(x.transpose(-1, -2), x)
        g = torch.where(ok.view(b, 1, 1), g, eye)
        l_mat, info = torch.linalg.cholesky_ex(g, upper=False, check_errors=False)
        ok = ok & (info == 0)
        l_safe = torch.where(ok.view(b, 1, 1), l_mat, eye)
        y = trsm_chol_solve_right_lower(x, l_safe)
        bc = b_c / c
        x = bc * x + (a - bc) * y
    x = _apply_pe_deg5(x, POLAR_PE4_AFTER_QDWH2)
    orth_err = _gram_row_abs_err(x, eye).amax(dim=-1)
    ok = ok & torch.isfinite(orth_err) & (orth_err < orth_tol) & torch.isfinite(x).flatten(1).all(1)
    return x, ok, orth_err


def polar_pe10_guarded(m_ov: torch.Tensor, orth_tol: float = 1e-2):
    """100% cuSOLVER-free IEEE FP32 10-step Quintic Polar Express (exact down to sigma_min=1e-5)."""
    k = m_ov.shape[-1]
    eye = torch.eye(k, device=m_ov.device, dtype=FP32)
    x = _apply_pe_deg5(m_ov * (1.0 / _PE10_PRESCALE), POLAR_PE10_PURE)
    orth_err = _gram_row_abs_err(x, eye).amax(dim=-1)
    ok = orth_err < orth_tol
    return x, ok, orth_err


def polar_pe8_guarded(m_ov: torch.Tensor, orth_tol: float = 1e-2):
    """8-step Remez Polar Express on [1e-4, 1] (24 matmuls, ~3.5e-5 spectral / ~3.3e-4 inf-norm at k=256)."""
    k = m_ov.shape[-1]
    eye = torch.eye(k, device=m_ov.device, dtype=FP32)
    x = _apply_pe_deg5(m_ov * (1.0 / _PE8_PRESCALE), POLAR_PE8_PURE)
    orth_err = _gram_row_abs_err(x, eye).amax(dim=-1)
    ok = orth_err < orth_tol
    return x, ok, orth_err


def polar_pe5_guarded(m_ov: torch.Tensor, orth_tol: float = 1e-2):
    """5-step Remez Polar Express on [1e-2, 1] (15 matmuls, ~1.5e-6 ripple; pair with tf32_z1=False)."""
    k = m_ov.shape[-1]
    eye = torch.eye(k, device=m_ov.device, dtype=FP32)
    x = _apply_pe_deg5(m_ov * (1.0 / _PE5_PRESCALE), POLAR_PE5_PURE)
    orth_err = _gram_row_abs_err(x, eye).amax(dim=-1)
    ok = orth_err < orth_tol
    return x, ok, orth_err


# -----------------------------------------------------------------------------
# Guarded Procrustes head-panel refresh (standalone + 3-stage CUDAGraph helpers)
# -----------------------------------------------------------------------------
def _explorer_k_head(k: int, explorer_frac: float) -> int:
    if explorer_frac <= 0.0 or k <= 1:
        return 0
    return k - max(1, min(k - 1, int(round(k * explorer_frac))))


def _panel_stage1_z1(cov: torch.Tensor, q: torch.Tensor, scores: torch.Tensor,
                     k: int, compute_dtype, k_head: int = 0,
                     exp_offset: torch.Tensor | None = None):
    base_order = scores.argsort(dim=-1, descending=True)
    if k_head > 0 and k_head < k and exp_offset is not None:
        head_idx = base_order[..., :k_head]
        tail_idx = base_order[..., k_head:]
        n_tail = tail_idx.shape[-1]
        rot = (torch.arange(n_tail, device=scores.device, dtype=torch.int64) + exp_offset) % n_tail
        tail_rot = tail_idx.gather(-1, rot.expand_as(tail_idx))
        order = torch.cat([head_idx, tail_rot], dim=-1)
    else:
        order = base_order
    q_ord = q.gather(-1, order.unsqueeze(-2).expand_as(q))
    q1 = q_ord[..., :k]
    q2 = q_ord[..., k:]
    q1_f = q1.float()
    if cov.dtype == FP32:
        z1 = torch.bmm(cov, q1_f)
    else:
        z1 = mm32(cov.to(compute_dtype), q1.to(compute_dtype))
    return order, q1_f, q2, z1


def _panel_stage2_ieee(q1_f: torch.Tensor, z1: torch.Tensor, qr_passes: int,
                       polar_mode: str, compute_dtype, orth_tol: float = 1e-2):
    b, _, k = z1.shape
    u1, ok_qr, _ = cholqr_shifted_guarded(z1, passes=qr_passes, orth_tol=orth_tol)
    m_ov = torch.bmm(q1_f.transpose(-1, -2), u1)
    if polar_mode == 'pe5':
        r_p, ok_p, _ = polar_pe5_guarded(m_ov, orth_tol=orth_tol)
    elif polar_mode == 'pe8':
        r_p, ok_p, _ = polar_pe8_guarded(m_ov, orth_tol=orth_tol)
    elif polar_mode == 'pe10':
        r_p, ok_p, _ = polar_pe10_guarded(m_ov, orth_tol=orth_tol)
    elif polar_mode == 'qdwh2_pe4':
        r_p, ok_p, _ = polar_qdwh2_pe4_guarded(m_ov, l0=1e-4, orth_tol=orth_tol)
    elif polar_mode == 'qdwh5':
        r_p, ok_p, _ = polar_qdwh_guarded(m_ov, steps=5, l0=1e-4, orth_tol=orth_tol)
    elif polar_mode == 'qdwh6':
        r_p, ok_p, _ = polar_qdwh_guarded(m_ov, steps=6, l0=1e-4, orth_tol=orth_tol)
    else:
        raise ValueError(f'Unknown polar_mode: {polar_mode}')

    # Verify polar alignment S = R_p^T M_ov has small skew-symmetry and non-negative diagonal,
    # bounding ||(Q2_new)^T U1||_2 <= 0.5 * ||S - S^T||_2 <= 0.5 * ||S - S^T||_F,
    # and factor SPD I + sym(S) (certifying lambda_min(sym(S)) > -1) for stage-3 TRSM solve W1 (I + S) = X.
    s0 = torch.bmm(r_p.transpose(-1, -2), m_ov)
    asym = 0.5 * (s0 - s0.transpose(-1, -2)).norm(dim=(-2, -1))
    s_dmin = s0.diagonal(dim1=-2, dim2=-1).amin(dim=-1)
    sym_s = 0.5 * (s0 + s0.transpose(-1, -2))
    eye_k = torch.eye(k, device=z1.device, dtype=FP32)
    ok_pre = ok_qr & ok_p & (asym < orth_tol) & (s_dmin >= -orth_tol)
    l_b, info_b = torch.linalg.cholesky_ex(
        torch.where(ok_pre.view(b, 1, 1), eye_k + sym_s, eye_k),
        upper=False, check_errors=False,
    )
    ok = ok_pre & (info_b == 0)
    l_b_safe = torch.where(ok.view(b, 1, 1), l_b, eye_k)
    p_c = (u1 + torch.bmm(q1_f, r_p)).to(compute_dtype)
    return u1, m_ov, r_p, l_b_safe, p_c, ok


def _panel_stage3_update(q_old: torch.Tensor, order: torch.Tensor, q2: torch.Tensor,
                         u1: torch.Tensor, m_ov: torch.Tensor, r_p: torch.Tensor,
                         l_b_safe: torch.Tensor, p_c: torch.Tensor, ok: torch.Tensor,
                         compute_dtype, basis_dtype):
    b, _, k = u1.shape
    eye_k = torch.eye(k, device=q_old.device, dtype=compute_dtype)
    u1_c = u1.to(compute_dtype)
    q2_c = q2.to(compute_dtype)
    x_f = mm32(q2_c.transpose(-1, -2), u1_c)
    w1_c = trsm_chol_solve_right_lower(x_f, l_b_safe).to(compute_dtype)
    q2_new = torch.baddbmm(q2_c, p_c, w1_c.transpose(-1, -2), beta=1.0, alpha=-1.0).to(basis_dtype)
    q_cand = torch.cat([u1.to(basis_dtype), q2_new], dim=-1)
    ok_f = ok & torch.isfinite(x_f.sum(dim=(-2, -1)))
    ok_3d = ok_f.view(b, 1, 1)
    q_new = torch.where(ok_3d, q_cand, q_old)
    d_tail = (1.0 - x_f.square().sum(dim=-1)).clamp_min(0.0).to(compute_dtype)
    fac = (
        order,
        torch.where(ok_3d, m_ov.to(compute_dtype), eye_k),
        torch.where(ok_3d, r_p.to(compute_dtype), eye_k),
        torch.where(ok_3d, x_f.to(compute_dtype), torch.zeros_like(w1_c)),
        torch.where(ok_3d, w1_c, torch.zeros_like(w1_c)),
        torch.where(ok_f.view(b, 1), d_tail, torch.ones_like(d_tail)),
    )
    return q_new, ok_f, fac


def procrustes_panel_guarded(cov: torch.Tensor, q: torch.Tensor, scores: torch.Tensor,
                             k: int, compute_dtype=BF16, basis_dtype=BF16, *,
                             qr_passes: int = 3, polar_mode: str = 'pe10',
                             orth_tol: float = 1e-2):
    """Guarded top-k Procrustes head-panel refresh (single-call functional entry point)."""
    order, q1_f, q2, z1 = _panel_stage1_z1(cov, q, scores, k, compute_dtype)
    u1, m_ov, r_p, l_b_safe, p_c, ok = _panel_stage2_ieee(
        q1_f, z1, qr_passes, polar_mode, compute_dtype, orth_tol=orth_tol
    )
    q_new, ok_f, fac = _panel_stage3_update(
        q, order, q2, u1, m_ov, r_p, l_b_safe, p_c, ok, compute_dtype, basis_dtype
    )
    return q_new, order, ok_f, fac


# -----------------------------------------------------------------------------
# Full-basis QR solvers: Householder fallback + Full-Gram-Guarded BCGS2-CholQR
# -----------------------------------------------------------------------------
def qr_basis_householder(cov: torch.Tensor, q: torch.Tensor, basis_dtype):
    """Exact ordered FP32 Householder QR basis refresh."""
    c_f, old_f = cov.float(), q.float()
    z = torch.bmm(c_f, old_f)
    order = (old_f * z).sum(-2).argsort(dim=-1, descending=True)
    ordered = z.gather(-1, order.unsqueeze(-2).expand_as(z))
    q_new = torch.linalg.qr(ordered).Q.to(basis_dtype).contiguous()
    return q_new, order


def _bcgs2_power_order(cov: torch.Tensor, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Subspace-iteration power step Z = C @ Q + descending Rayleigh column order (IEEE FP32)."""
    c_f, old_f = cov.float(), q.float()
    z = torch.bmm(c_f, old_f)
    order = (old_f * z).sum(-2).argsort(dim=-1, descending=True)
    ordered = z.gather(-1, order.unsqueeze(-2).expand_as(z))
    return ordered, order


def _bcgs2_orth_ordered(ordered: torch.Tensor, q: torch.Tensor, order: torch.Tensor, basis_dtype, *,
                        num_panels: int = 8, orth_tol: float = 1e-2):
    """Panel-Blocked 2-Pass Classical Gram-Schmidt + Per-Panel Guarded sCholQR3 (IEEE FP32).

    Must run with ``allow_tf32 = False``. Accumulates the exact full-matrix
    ``||Q_fp32^T Q_fp32 - I||_inf`` across BOTH diagonal and off-diagonal cross-panel blocks.
    """
    b, n, _ = q.shape
    col_norms = ordered.norm(dim=-2, keepdim=True)
    ok = col_norms.amin(dim=(-2, -1)) > 1e-30
    z_unit = ordered * col_norms.clamp_min(1e-30).reciprocal()

    bp = max(8, n // max(1, num_panels))
    slices = []
    start = 0
    while start < n:
        end = n if (n - start < bp + bp // 2) else min(n, start + bp)
        slices.append((start, end))
        start = end

    row_abs = torch.zeros(b, n, device=q.device, dtype=FP32)
    q_panels = []
    for s_idx, e_idx in slices:
        w = z_unit[:, :, s_idx:e_idx]
        if q_panels:
            q_prev = torch.cat(q_panels, dim=-1)
            for _ in range(2):  # BCGS2: two IEEE FP32 passes
                h = torch.bmm(q_prev.transpose(-1, -2), w)
                w = w - torch.bmm(q_prev, h)
        q_j, ok_j, diag_rows, _ = _cholqr_shifted_with_rows(w, passes=3, orth_tol=orth_tol)
        ok = ok & ok_j
        row_abs[:, s_idx:e_idx] = row_abs[:, s_idx:e_idx] + diag_rows
        if q_panels:
            # Exact upper-triangular cross-panel Gram check folded symmetrically into row_abs
            cross = torch.bmm(q_prev.transpose(-1, -2), q_j).abs()
            row_abs[:, :s_idx] = row_abs[:, :s_idx] + cross.sum(dim=-1)
            row_abs[:, s_idx:e_idx] = row_abs[:, s_idx:e_idx] + cross.sum(dim=-2)
        q_panels.append(q_j)

    full_gram_inf = row_abs.amax(dim=-1)
    ok = ok & (full_gram_inf < orth_tol)
    q_fp32 = torch.cat(q_panels, dim=-1)
    q_new = torch.where(ok.view(b, 1, 1), q_fp32.to(basis_dtype), q)
    return q_new, order, ok, q_fp32


def qr_basis_bcgs2_cholqr(cov: torch.Tensor, q: torch.Tensor, basis_dtype, *,
                          num_panels: int = 8, orth_tol: float = 1e-2):
    """Panel-Blocked 2-Pass Classical Gram-Schmidt + Per-Panel Guarded sCholQR3."""
    ordered, order = _bcgs2_power_order(cov, q)
    return _bcgs2_orth_ordered(ordered, q, order, basis_dtype, num_panels=num_panels, orth_tol=orth_tol)


# -----------------------------------------------------------------------------
# Moment & Variance transport (dense + exact O(mnk) structured doubly-stochastic)
# -----------------------------------------------------------------------------
def transport_moment_dense(m: torch.Tensor, old_l: torch.Tensor, old_r: torch.Tensor,
                           new_l: torch.Tensor, new_r: torch.Tensor, compute_dtype):
    world = torch.bmm(old_l.to(compute_dtype), m.to(compute_dtype))
    world = torch.bmm(world, old_r.to(compute_dtype).transpose(-1, -2))
    proj = torch.bmm(new_l.to(compute_dtype).transpose(-1, -2), world)
    if m.dtype == FP32:
        return mm32(proj, new_r.to(compute_dtype)).float()
    return torch.bmm(proj, new_r.to(compute_dtype)).to(m.dtype)


def transport_variance_dense(v: torch.Tensor, old_l: torch.Tensor, old_r: torch.Tensor,
                             new_l: torch.Tensor, new_r: torch.Tensor, compute_dtype):
    """Exact uncorrelated doubly-stochastic variance transport: V+ = (T_L^2) V (T_R^2)^T."""
    tl = mm32(new_l.to(compute_dtype).transpose(-1, -2), old_l.to(compute_dtype))
    tr = mm32(new_r.to(compute_dtype).transpose(-1, -2), old_r.to(compute_dtype))
    pl = tl.square().to(compute_dtype)
    pr = tr.square().to(compute_dtype)
    tmp = torch.bmm(pl, v.to(compute_dtype))
    return mm32(tmp, pr.transpose(-1, -2)).clamp_min(0.0).to(v.dtype)


def transport_moment_structured(m: torch.Tensor, fac_l, fac_r, compute_dtype):
    """Direct O(mnk) two-sided M transport with zero full-matrix transpose copies."""
    ord_l, m_ov_l, r_p_l, x_l, w1_l, _ = fac_l
    m_ord = m.gather(-2, ord_l.unsqueeze(-1).expand_as(m)).to(compute_dtype)
    kl = m_ov_l.shape[-1]
    m1, m2 = m_ord[:, :kl, :], m_ord[:, kl:, :]
    m1_n = torch.bmm(m_ov_l.transpose(-1, -2), m1) + torch.bmm(x_l.transpose(-1, -2), m2)
    tmp_l = m1_n + torch.bmm(r_p_l.transpose(-1, -2), m1)
    m2_n = torch.baddbmm(m2, w1_l, tmp_l, beta=1.0, alpha=-1.0)
    m_mid = torch.cat([m1_n, m2_n], dim=-2)

    ord_r, m_ov_r, r_p_r, x_r, w1_r, _ = fac_r
    m_mid = m_mid.gather(-1, ord_r.unsqueeze(-2).expand_as(m_mid))
    kr = m_ov_r.shape[-1]
    r1, r2 = m_mid[:, :, :kr], m_mid[:, :, kr:]
    r1_n = torch.bmm(r1, m_ov_r) + torch.bmm(r2, x_r)
    tmp_r = r1_n + torch.bmm(r1, r_p_r)
    r2_n = torch.baddbmm(r2, tmp_r, w1_r.transpose(-1, -2), beta=1.0, alpha=-1.0)
    return torch.cat([r1_n, r2_n], dim=-1).to(m.dtype)


def transport_variance_structured(v: torch.Tensor, fac_l, fac_r, compute_dtype):
    """Exact O(mnk) doubly-stochastic V transport (zero n x n matmuls).

    Since M_ov = R_p S and W1 = X (I + S)^{-1}, T_21 = -W1 (M_ov^T + R_p^T) = -X R_p^T
    identically, so ||T_{21, j,:}||_2^2 = ||X_{j,:}||_2^2 and
    P = [[(M_ov^T)^2, (X^T)^2], [(X R_p^T)^2, diag(1 - ||X_{j,:}||_2^2)]]
    is strictly doubly stochastic (every row sum and column sum equals 1).
    """
    ord_l, m_ov_l, r_p_l, x_l, _, d_tail_l = fac_l
    v_ord = v.gather(-2, ord_l.unsqueeze(-1).expand_as(v)).to(compute_dtype)
    kl = m_ov_l.shape[-1]
    p11_l = m_ov_l.transpose(-1, -2).square()
    p12_l = x_l.transpose(-1, -2).square()
    p21_l = torch.bmm(x_l, r_p_l.transpose(-1, -2)).square()
    v1, v2 = v_ord[:, :kl, :], v_ord[:, kl:, :]
    v1_n = torch.bmm(p11_l, v1) + torch.bmm(p12_l, v2)
    v2_n = torch.bmm(p21_l, v1) + d_tail_l.unsqueeze(-1) * v2
    v_mid = torch.cat([v1_n, v2_n], dim=-2)

    ord_r, m_ov_r, r_p_r, x_r, _, d_tail_r = fac_r
    v_mid = v_mid.gather(-1, ord_r.unsqueeze(-2).expand_as(v_mid))
    kr = m_ov_r.shape[-1]
    p11_r = m_ov_r.square()
    p12_r = x_r.square()
    p21_r_t = torch.bmm(r_p_r, x_r.transpose(-1, -2)).square()
    vr1, vr2 = v_mid[:, :, :kr], v_mid[:, :, kr:]
    vr1_n = torch.bmm(vr1, p11_r) + torch.bmm(vr2, p12_r)
    vr2_n = torch.bmm(vr1, p21_r_t) + vr2 * d_tail_r.unsqueeze(-2)
    return torch.cat([vr1_n, vr2_n], dim=-1).clamp_min(0.0).to(v.dtype)


def transport_moment_structured_one_sided(m: torch.Tensor, fac, side: str, compute_dtype):
    """Direct O(mnk) one-sided M transport ('left' or 'right') with zero full-matrix copies."""
    ord_i, m_ov, r_p, x_mat, w1_mat, _ = fac
    mc = m.to(compute_dtype)
    k = m_ov.shape[-1]
    if side == 'left':
        m_ord = mc.gather(-2, ord_i.unsqueeze(-1).expand_as(mc))
        m1, m2 = m_ord[:, :k, :], m_ord[:, k:, :]
        m1_n = torch.bmm(m_ov.transpose(-1, -2), m1) + torch.bmm(x_mat.transpose(-1, -2), m2)
        tmp = m1_n + torch.bmm(r_p.transpose(-1, -2), m1)
        m2_n = torch.baddbmm(m2, w1_mat, tmp, beta=1.0, alpha=-1.0)
        return torch.cat([m1_n, m2_n], dim=-2).to(m.dtype)
    if side == 'right':
        m_ord = mc.gather(-1, ord_i.unsqueeze(-2).expand_as(mc))
        r1, r2 = m_ord[:, :, :k], m_ord[:, :, k:]
        r1_n = torch.bmm(r1, m_ov) + torch.bmm(r2, x_mat)
        tmp = r1_n + torch.bmm(r1, r_p)
        r2_n = torch.baddbmm(r2, tmp, w1_mat.transpose(-1, -2), beta=1.0, alpha=-1.0)
        return torch.cat([r1_n, r2_n], dim=-1).to(m.dtype)
    raise ValueError(f'Invalid side: {side}')


def transport_variance_structured_one_sided(v: torch.Tensor, fac, side: str, compute_dtype):
    """Exact O(mnk) doubly-stochastic one-sided V transport ('left' or 'right')."""
    ord_i, m_ov, r_p, x_mat, _, d_tail = fac
    vc = v.to(compute_dtype)
    k = m_ov.shape[-1]
    if side == 'left':
        v_ord = vc.gather(-2, ord_i.unsqueeze(-1).expand_as(vc))
        p11 = m_ov.transpose(-1, -2).square()
        p12 = x_mat.transpose(-1, -2).square()
        p21 = torch.bmm(x_mat, r_p.transpose(-1, -2)).square()
        v1, v2 = v_ord[:, :k, :], v_ord[:, k:, :]
        v1_n = torch.bmm(p11, v1) + torch.bmm(p12, v2)
        v2_n = torch.bmm(p21, v1) + d_tail.unsqueeze(-1) * v2
        return torch.cat([v1_n, v2_n], dim=-2).clamp_min(0.0).to(v.dtype)
    if side == 'right':
        v_ord = vc.gather(-1, ord_i.unsqueeze(-2).expand_as(vc))
        p11 = m_ov.square()
        p12 = x_mat.square()
        p21_t = torch.bmm(r_p, x_mat.transpose(-1, -2)).square()
        vr1, vr2 = v_ord[:, :, :k], v_ord[:, :, k:]
        vr1_n = torch.bmm(vr1, p11) + torch.bmm(vr2, p12)
        vr2_n = torch.bmm(vr1, p21_t) + vr2 * d_tail.unsqueeze(-2)
        return torch.cat([vr1_n, vr2_n], dim=-1).clamp_min(0.0).to(v.dtype)
    raise ValueError(f'Invalid side: {side}')


def _transport_moment_one_sided(m: torch.Tensor, old_q: torch.Tensor, new_q: torch.Tensor,
                                side: str, compute_dtype):
    t = mm32(new_q.to(compute_dtype).transpose(-1, -2), old_q.to(compute_dtype)).to(compute_dtype)
    mc = m.to(compute_dtype)
    out = torch.bmm(t, mc) if side == 'left' else torch.bmm(mc, t.transpose(-1, -2))
    return out.to(m.dtype)


def _transport_variance_one_sided(v: torch.Tensor, old_q: torch.Tensor, new_q: torch.Tensor,
                                  side: str, compute_dtype):
    t = mm32(new_q.to(compute_dtype).transpose(-1, -2), old_q.to(compute_dtype))
    p = t.square().to(compute_dtype)
    vc = v.to(compute_dtype)
    out = mm32(p, vc) if side == 'left' else mm32(vc, p.transpose(-1, -2))
    return out.clamp_min(0.0).to(v.dtype)


def ns1_polish_inplace(ql: torch.Tensor, qr: torch.Tensor, compute_dtype=BF16, basis_dtype=BF16):
    """1-step Newton-Schulz orthogonality polish Q <- Q - 0.5 Q (Q^T Q - I)."""
    m_d, n_d = ql.shape[-1], qr.shape[-1]
    eye_l = torch.eye(m_d, device=ql.device, dtype=FP32)
    eye_r = torch.eye(n_d, device=qr.device, dtype=FP32)
    ql_c, qr_c = ql.to(compute_dtype), qr.to(compute_dtype)
    gl = mm32(ql_c.transpose(-1, -2), ql_c) - eye_l
    gr = mm32(qr_c.transpose(-1, -2), qr_c) - eye_r
    ql.copy_(torch.baddbmm(ql_c, ql_c, gl.to(compute_dtype), beta=1.0, alpha=-0.5).to(basis_dtype))
    qr.copy_(torch.baddbmm(qr_c, qr_c, gr.to(compute_dtype), beta=1.0, alpha=-0.5).to(basis_dtype))


def ns1_polish_one_sided_inplace(q_s: torch.Tensor, compute_dtype=BF16, basis_dtype=BF16):
    """1-step Newton-Schulz orthogonality polish for one-sided basis Q."""
    d = q_s.shape[-1]
    eye = torch.eye(d, device=q_s.device, dtype=FP32)
    qc = q_s.to(compute_dtype)
    g = mm32(qc.transpose(-1, -2), qc) - eye
    q_s.copy_(torch.baddbmm(qc, qc, g.to(compute_dtype), beta=1.0, alpha=-0.5).to(basis_dtype))


# -----------------------------------------------------------------------------
# Compiled ordinary-step kernels (in-place so buffer addresses stay static!)
# -----------------------------------------------------------------------------
def _apply_param_update(params, u: torch.Tensor, step_lr, decay):
    """Update a tuple of FP32 parameters in-place without stacking/copying weights."""
    for param, u_i in zip(params, u.unbind(0)):
        param.copy_((param - step_lr * u_i) * decay)


def _ordinary_group_inplace(params, grads, m, v, cl_m, cr_m, ql, qr, age, lr, *,
                            beta1, beta2, cov_beta, eps, weight_decay, compute_dtype):
    gb = torch.stack(grads).to(compute_dtype)
    ql_c, qr_c = ql.to(compute_dtype), qr.to(compute_dtype)
    projected = torch.bmm(torch.bmm(ql_c.transpose(-1, -2), gb), qr_c)
    mf = beta1 * m.float() + (1.0 - beta1) * projected.float()
    vf = beta2 * v.float() + (1.0 - beta2) * projected.float().square()
    u = (mf / (vf.sqrt() + eps)).to(compute_dtype)
    u = mm32(torch.bmm(ql_c, u), qr_c.transpose(-1, -2))
    correction = torch.sqrt(1.0 - beta2 ** age) / (1.0 - beta1 ** age)
    _apply_param_update(params, u.float(), lr * correction, 1.0 - lr * weight_decay)
    m.copy_(mf.to(m.dtype))
    v.copy_(vf.to(v.dtype))
    if cl_m.dtype == gb.dtype:
        cl_m.baddbmm_(gb, gb.transpose(-1, -2), beta=cov_beta, alpha=1.0 - cov_beta)
        cr_m.baddbmm_(gb.transpose(-1, -2), gb, beta=cov_beta, alpha=1.0 - cov_beta)
    else:
        cl_m.mul_(cov_beta).add_(mm32(gb, gb.transpose(-1, -2)), alpha=1.0 - cov_beta)
        cr_m.mul_(cov_beta).add_(mm32(gb.transpose(-1, -2), gb), alpha=1.0 - cov_beta)


def _ordinary_one_sided_group_inplace(params, grads, m, v, c_s, q_s, age, lr, *,
                                      side: str, beta1, beta2, cov_beta, eps, weight_decay, compute_dtype):
    gb = torch.stack(grads).to(compute_dtype)
    qc = q_s.to(compute_dtype)
    projected = torch.bmm(qc.transpose(-1, -2), gb) if side == 'left' else torch.bmm(gb, qc)
    mf = beta1 * m.float() + (1.0 - beta1) * projected.float()
    vf = beta2 * v.float() + (1.0 - beta2) * projected.float().square()
    u_e = (mf / (vf.sqrt() + eps)).to(compute_dtype)
    u = mm32(qc, u_e) if side == 'left' else mm32(u_e, qc.transpose(-1, -2))
    correction = torch.sqrt(1.0 - beta2 ** age) / (1.0 - beta1 ** age)
    _apply_param_update(params, u.float(), lr * correction, 1.0 - lr * weight_decay)
    m.copy_(mf.to(m.dtype))
    v.copy_(vf.to(v.dtype))
    g_cov = gb if side == 'left' else gb.transpose(-1, -2)
    if c_s.dtype == gb.dtype:
        c_s.baddbmm_(g_cov, g_cov.transpose(-1, -2), beta=cov_beta, alpha=1.0 - cov_beta)
    else:
        c_s.mul_(cov_beta).add_(mm32(g_cov, g_cov.transpose(-1, -2)), alpha=1.0 - cov_beta)


def _panel_width(n: int, panel_frac: float) -> int:
    if n <= 2 or panel_frac >= 1.0:
        return 0
    k = int(round(n * panel_frac))
    lo = 8 if n >= 64 else 1
    k = max(lo, min(n - 1, k))
    return k if 1 <= k < n else 0


# -----------------------------------------------------------------------------
# Production Optimizer: ProcrustesSOAP
# -----------------------------------------------------------------------------
class ProcrustesSOAP(torch.optim.Optimizer):
    """Batched Guarded Procrustes-SOAP with FP32 covariance, exact O(mnk) V transport,
    full-Gram-guarded BCGS2-CholQR resets, and static CUDA graphs.

    Recommended presets:
      - Balanced default (18.3 ms opt on 109M, 5.3x vs BCGS2 at n=8192):
            ``proc_freq=10, qr_freq=50, ns_freq=0, panel_v_policy='structured'``
      - Ultra-lean (16.0 ms opt on 109M):
            ``proc_freq=10, qr_freq=200, ns_freq=50, panel_v_policy='structured'``
      - Quality ceiling (31.7 ms opt on 109M):
            ``proc_freq=0, qr_freq=10, ns_freq=0, qr_v_policy='dense'``
    """
    _is_stacked_soap = True

    def __init__(
        self,
        params,
        *,
        lr: float = 1.5e-3,
        betas: tuple[float, float] = (0.95, 0.95),
        shampoo_beta: float = 0.95,
        eps: float = 1e-8,
        weight_decay: float = 0.05,
        proc_freq: int = 10,
        qr_freq: int = 50,
        ns_freq: int = 0,
        panel_frac: float = 0.125,
        polar_mode: str = 'pe10',
        qr_passes: int = 3,
        panel_v_policy: str = 'structured',
        qr_v_policy: str = 'dense',
        qr_backend: str = 'bcgs2',
        bcgs2_panels: int = 8,
        orth_tol: float = 1e-2,
        max_precond_dim: int = 10000,
        explorer_frac: float = 0.0,
        state_dtype=BF16,
        cov_dtype=FP32,
        basis_dtype=BF16,
        compute_dtype=BF16,
        tf32_z1: bool = True,
        use_cudagraphs: bool = True,
        compile_kernels: bool = True,
    ):
        for dt_name, dt in (('state_dtype', state_dtype), ('cov_dtype', cov_dtype),
                            ('basis_dtype', basis_dtype), ('compute_dtype', compute_dtype)):
            if dt not in (FP32, BF16):
                raise ValueError(f'{dt_name} must be torch.float32 or torch.bfloat16')
        if len(betas) != 2 or any(not math.isfinite(b) or not 0.0 <= b < 1.0 for b in betas):
            raise ValueError('Invalid betas')
        if not math.isfinite(shampoo_beta) or not 0.0 <= shampoo_beta < 1.0:
            raise ValueError('Invalid shampoo_beta')
        if any(not math.isfinite(x) for x in (lr, eps, weight_decay)) or lr < 0 or eps <= 0 or weight_decay < 0:
            raise ValueError('Invalid scalar hyperparameters')
        if type(proc_freq) is not int or proc_freq < 0:
            raise ValueError('proc_freq must be a non-negative int')
        if type(qr_freq) is not int or qr_freq < 0:
            raise ValueError('qr_freq must be a non-negative int')
        if type(ns_freq) is not int or ns_freq < 0:
            raise ValueError('ns_freq must be a non-negative int')
        if not (0.0 < panel_frac <= 1.0):
            raise ValueError('panel_frac must be in (0, 1]')
        if polar_mode not in ('pe5', 'pe8', 'pe10', 'qdwh2_pe4', 'qdwh5', 'qdwh6'):
            raise ValueError(f'Invalid polar_mode: {polar_mode}')
        if qr_passes not in (2, 3):
            raise ValueError('qr_passes must be 2 or 3')
        if panel_v_policy not in ('structured', 'dense', 'permutation'):
            raise ValueError(f'Invalid panel_v_policy: {panel_v_policy}')
        if qr_v_policy not in ('dense', 'permutation'):
            raise ValueError(f'Invalid qr_v_policy: {qr_v_policy}')
        if qr_backend not in ('bcgs2', 'householder'):
            raise ValueError(f'Invalid qr_backend: {qr_backend}')
        if type(bcgs2_panels) is not int or bcgs2_panels < 1:
            raise ValueError('bcgs2_panels must be a positive int')
        if not math.isfinite(orth_tol) or orth_tol <= 0.0:
            raise ValueError('orth_tol must be positive')
        if type(max_precond_dim) is not int or max_precond_dim < 1:
            raise ValueError('max_precond_dim must be a positive int')
        if not math.isfinite(explorer_frac) or not (0.0 <= float(explorer_frac) < 1.0):
            raise ValueError('explorer_frac must be in [0.0, 1.0)')

        raw_groups = list(params)
        if raw_groups and isinstance(raw_groups[0], torch.Tensor):
            raw_groups = [dict(params=raw_groups)]

        grouped = OrderedDict()
        seen = set()
        for group in raw_groups:
            precond_enabled = bool(group.get('precondition', True))
            for key, expected in dict(
                shampoo_beta=shampoo_beta, eps=eps,
                state_dtype=state_dtype, cov_dtype=cov_dtype,
                basis_dtype=basis_dtype, compute_dtype=compute_dtype,
            ).items():
                if key in group and group[key] != expected:
                    raise ValueError(f'Per-group override unsupported for {key}')
            group_betas = tuple(group.get('betas', betas))
            if len(group_betas) != 2 or any(not math.isfinite(b) or not 0.0 <= b < 1.0 for b in group_betas):
                raise ValueError('Invalid group betas')
            if precond_enabled and group_betas != tuple(betas):
                raise ValueError('Per-group override unsupported for betas on preconditioned groups')
            values = list(group['params'])
            names = group.get('param_names', [str(i) for i in range(len(values))])
            if len(values) != len(names):
                raise ValueError('param_names length mismatch')
            for name, p in zip(names, values):
                if p.dtype != FP32 or not p.is_contiguous():
                    raise ValueError('Require contiguous FP32 master parameters')
                if id(p) in seen:
                    raise ValueError('Duplicate parameter')
                seen.add(id(p))
                rate = group.get('lr', lr)
                decay = group.get('weight_decay', weight_decay)
                peak = group.get('peak_lr', rate)
                if any(not math.isfinite(x) or x < 0 for x in (rate, decay, peak)):
                    raise ValueError('Invalid group hyperparameters')
                if precond_enabled and p.ndim == 2:
                    pre_l = p.shape[0] <= max_precond_dim
                    pre_r = p.shape[1] <= max_precond_dim
                    mode = 'two_sided' if (pre_l and pre_r) else ('left' if pre_l else ('right' if pre_r else 'adamw'))
                else:
                    mode = 'adamw'
                key = (mode, tuple(p.shape), p.device, rate, decay, peak, group_betas)
                target = grouped.setdefault(
                    key,
                    dict(params=[], param_names=[], lr=rate, peak_lr=peak, weight_decay=decay,
                         betas=group_betas, precond_mode=mode),
                )
                target['params'].append(p)
                target['param_names'].append(name)

        eff_freq = proc_freq if proc_freq > 0 else (qr_freq if qr_freq > 0 else 1)
        defaults = dict(
            lr=lr, betas=tuple(betas), shampoo_beta=shampoo_beta, eps=eps, weight_decay=weight_decay,
            state_dtype=state_dtype, cov_dtype=cov_dtype, basis_dtype=basis_dtype,
            compute_dtype=compute_dtype, precondition_frequency=eff_freq,
        )
        super().__init__(list(grouped.values()), defaults)

        self.proc_freq = proc_freq
        self.qr_freq = qr_freq
        self.ns_freq = ns_freq
        self.panel_frac = float(panel_frac)
        self.polar_mode = polar_mode
        self.qr_passes = qr_passes
        self.panel_v_policy = panel_v_policy
        self.qr_v_policy = qr_v_policy
        self.qr_backend = qr_backend
        self.bcgs2_panels = bcgs2_panels
        self.orth_tol = float(orth_tol)
        self.max_precond_dim = max_precond_dim
        self.explorer_frac = float(explorer_frac)
        self.tf32_z1 = bool(tf32_z1)
        self.use_cudagraphs = bool(use_cudagraphs)
        self.compile_kernels = bool(compile_kernels)

        self.call = 0
        self.last_event = None
        self.last_basis_refreshes = 0
        self.last_hard_reset_events = 0
        self.proc_refresh_log = []
        self.qr_refresh_log = []
        self.proc_fallback_causes = {
            'qr': 0, 'polar': 0, 'asym': 0, 's_dmin': 0, 'chol_i_plus_s': 0, 'nan': 0,
        }

        self._ord_fns = {}
        self._ord_1s_fns = {}
        self._ns_fns = {}
        self._ns_1s_fns = {}
        self._sq_backing = {}
        self._proc_graphs = {}
        self._qr_graphs = {}
        self._proc_1s_runners = {}
        self._qr_1s_runners = {}
        self._exp_offsets = {}
        self._exp_offset_tensors = {}
        self._c_s1 = None
        self._c_s2 = None
        self._c_s3 = None
        self._c_bcgs = {}
        self._c_bcgs_pow = None

    @property
    def proc_fallbacks(self) -> int:
        return sum(r['fallbacks'] for r in self.proc_refresh_log)

    @property
    def qr_fallbacks(self) -> int:
        return sum(r['fallbacks'] for r in self.qr_refresh_log)

    def _compile_if(self, fn, device_type: str):
        if not self.compile_kernels or device_type != 'cuda':
            return fn
        return torch.compile(fn, fullgraph=True, dynamic=False)

    def _get_ordinary_fn(self, group):
        dev_type = group['params'][0].device.type
        key = (dev_type, group['betas'], group['shampoo_beta'], group['eps'],
               group['weight_decay'], group['compute_dtype'])
        if key not in self._ord_fns:
            fn = self._compile_if(_ordinary_group_inplace, dev_type)
            self._ord_fns[key] = partial(
                fn,
                beta1=group['betas'][0], beta2=group['betas'][1],
                cov_beta=group['shampoo_beta'], eps=group['eps'],
                weight_decay=group['weight_decay'], compute_dtype=group['compute_dtype'],
            )
        return self._ord_fns[key]

    def _get_ordinary_one_sided_fn(self, group):
        dev_type = group['params'][0].device.type
        side = group['precond_mode']
        key = (side, dev_type, group['betas'], group['shampoo_beta'], group['eps'],
               group['weight_decay'], group['compute_dtype'])
        if key not in self._ord_1s_fns:
            fn = self._compile_if(_ordinary_one_sided_group_inplace, dev_type)
            self._ord_1s_fns[key] = partial(
                fn,
                side=side,
                beta1=group['betas'][0], beta2=group['betas'][1],
                cov_beta=group['shampoo_beta'], eps=group['eps'],
                weight_decay=group['weight_decay'], compute_dtype=group['compute_dtype'],
            )
        return self._ord_1s_fns[key]

    def _get_ns_fn(self, group):
        dev_type = group['params'][0].device.type
        key = (dev_type, group['compute_dtype'], group['basis_dtype'])
        if key not in self._ns_fns:
            fn = self._compile_if(ns1_polish_inplace, dev_type)
            self._ns_fns[key] = partial(
                fn, compute_dtype=group['compute_dtype'], basis_dtype=group['basis_dtype']
            )
        return self._ns_fns[key]

    def _get_ns_one_sided_fn(self, group):
        dev_type = group['params'][0].device.type
        key = (dev_type, group['compute_dtype'], group['basis_dtype'])
        if key not in self._ns_1s_fns:
            fn = self._compile_if(ns1_polish_one_sided_inplace, dev_type)
            self._ns_1s_fns[key] = partial(
                fn, compute_dtype=group['compute_dtype'], basis_dtype=group['basis_dtype']
            )
        return self._ns_1s_fns[key]

    def _diagnose_single_panel_failure(self, cov_1: torch.Tensor, q_1: torch.Tensor, sc_1: torch.Tensor,
                                       k: int, compute_dt, k_head: int = 0,
                                       exp_off: torch.Tensor | None = None) -> str:
        """Identify the exact guard that tripped on a failed 1 x n x n lane before repair."""
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if cov_1.is_cuda else False
        try:
            if not (bool(torch.isfinite(cov_1).all()) and bool(torch.isfinite(q_1).all())):
                return 'nan'
            if cov_1.is_cuda:
                torch.backends.cuda.matmul.allow_tf32 = self.tf32_z1
            _, q1_f, _, z1 = _panel_stage1_z1(
                cov_1, q_1, sc_1, k, compute_dt, k_head=k_head, exp_offset=exp_off
            )
            if cov_1.is_cuda:
                torch.backends.cuda.matmul.allow_tf32 = False
            if not bool(torch.isfinite(z1).all()):
                return 'nan'
            u1, ok_qr, err_qr = cholqr_shifted_guarded(z1, passes=self.qr_passes, orth_tol=self.orth_tol)
            if not bool(ok_qr.all()):
                return 'qr'
            m_ov = torch.bmm(q1_f.transpose(-1, -2), u1)
            if self.polar_mode == 'pe5':
                r_p, ok_p, err_p = polar_pe5_guarded(m_ov, orth_tol=self.orth_tol)
            elif self.polar_mode == 'pe8':
                r_p, ok_p, err_p = polar_pe8_guarded(m_ov, orth_tol=self.orth_tol)
            elif self.polar_mode == 'pe10':
                r_p, ok_p, err_p = polar_pe10_guarded(m_ov, orth_tol=self.orth_tol)
            elif self.polar_mode == 'qdwh2_pe4':
                r_p, ok_p, err_p = polar_qdwh2_pe4_guarded(m_ov, l0=1e-4, orth_tol=self.orth_tol)
            elif self.polar_mode == 'qdwh5':
                r_p, ok_p, err_p = polar_qdwh_guarded(m_ov, steps=5, l0=1e-4, orth_tol=self.orth_tol)
            else:
                r_p, ok_p, err_p = polar_qdwh_guarded(m_ov, steps=6, l0=1e-4, orth_tol=self.orth_tol)
            if not bool(ok_p.all()):
                return 'polar'
            s0 = torch.bmm(r_p.transpose(-1, -2), m_ov)
            asym = 0.5 * (s0 - s0.transpose(-1, -2)).norm(dim=(-2, -1))
            if not bool(torch.isfinite(asym).all()):
                return 'nan'
            if float(asym.max()) >= self.orth_tol:
                return 'asym'
            s_dmin = s0.diagonal(dim1=-2, dim2=-1).amin(dim=-1)
            if float(s_dmin.min()) < -self.orth_tol:
                return 's_dmin'
            eye_k = torch.eye(k, device=z1.device, dtype=FP32)
            sym_s = 0.5 * (s0 + s0.transpose(-1, -2))
            _, info_b = torch.linalg.cholesky_ex(eye_k + sym_s, upper=False, check_errors=False)
            if int(info_b.max()) != 0:
                return 'chol_i_plus_s'
            ratios = {
                'qr': float(err_qr.max()) / self.orth_tol,
                'polar': float(err_p.max()) / self.orth_tol,
                'asym': float(asym.max()) / self.orth_tol,
                's_dmin': float((-s_dmin).max()) / self.orth_tol,
            }
            return max(ratios, key=ratios.__getitem__)
        finally:
            if cov_1.is_cuda:
                torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    def _get_panel_stages(self, device_type: str):
        if self._c_s1 is None:
            self._c_s1 = self._compile_if(_panel_stage1_z1, device_type)
            self._c_s2 = self._compile_if(_panel_stage2_ieee, device_type)
            self._c_s3 = self._compile_if(_panel_stage3_update, device_type)
        return self._c_s1, self._c_s2, self._c_s3

    def _get_bcgs_fn(self, group):
        dev_type = group['params'][0].device.type
        basis_dt = group['basis_dtype']
        key = (dev_type, basis_dt)
        if key not in self._c_bcgs:
            p = self.bcgs2_panels
            tol = self.orth_tol
            def _bcgs_all(cov_i, q_i):
                qn, order_out, ok, _ = qr_basis_bcgs2_cholqr(
                    cov_i, q_i, basis_dt, num_panels=p, orth_tol=tol
                )
                return qn, order_out, ok
            self._c_bcgs[key] = self._compile_if(_bcgs_all, dev_type)
        return self._c_bcgs[key]

    def _get_or_build_proc_runner(self, gi: int, group: dict, s: dict):
        if gi in self._proc_graphs:
            return self._proc_graphs[gi]

        m_s, v_s, cl_s, cr_s, ql_s, qr_s = (s[k] for k in STATE_KEYS)
        b, m_d, n_d = m_s.shape
        k_l = _panel_width(m_d, self.panel_frac)
        k_r = _panel_width(n_d, self.panel_frac)
        if k_l == 0 or k_r == 0:
            return None

        compute_dt = group['compute_dtype']
        basis_dt = group['basis_dtype']
        c_s1, c_s2, c_s3 = self._get_panel_stages(m_s.device.type)
        is_sq = (m_d == n_d) and (gi in self._sq_backing)
        c_both, q_both = self._sq_backing[gi] if is_sq else (None, None)

        ok_l_buf = torch.empty(b, device=m_s.device, dtype=torch.bool)
        ok_r_buf = torch.empty(b, device=m_s.device, dtype=torch.bool)
        v_pol = self.panel_v_policy
        tol = self.orth_tol
        kh_l = _explorer_k_head(k_l, self.explorer_frac)
        kh_r = _explorer_k_head(k_r, self.explorer_frac)
        exp_off_l = None
        exp_off_r = None
        if kh_l > 0:
            init_l = int(self._exp_offsets.get((gi, 'l'), 0))
            exp_off_l = torch.tensor(init_l, device=m_s.device, dtype=torch.int64)
            self._exp_offset_tensors[(gi, 'l')] = exp_off_l
        if not is_sq and kh_r > 0:
            init_r = int(self._exp_offsets.get((gi, 'r'), 0))
            exp_off_r = torch.tensor(init_r, device=m_s.device, dtype=torch.int64)
            self._exp_offset_tensors[(gi, 'r')] = exp_off_r

        def _mv_update(m_i, v_i, ql_o, qr_o, ql_n, qr_n, fl, fr, ok_both):
            ok3 = ok_both.view(b, 1, 1)
            mn = transport_moment_structured(m_i, fl, fr, compute_dt)
            if v_pol == 'structured':
                vn = transport_variance_structured(v_i, fl, fr, compute_dt)
            elif v_pol == 'dense':
                vn = transport_variance_dense(v_i, ql_o, qr_o, ql_n, qr_n, compute_dt)
            else:
                o_l, o_r = fl[0], fr[0]
                vn = v_i.gather(-2, o_l.unsqueeze(-1).expand_as(v_i)).gather(
                    -1, o_r.unsqueeze(-2).expand_as(v_i)
                )
            m_i.copy_(torch.where(ok3, mn, m_i))
            v_i.copy_(torch.where(ok3, vn, v_i))
            ql_o.copy_(torch.where(ok3, ql_n, ql_o))
            qr_o.copy_(torch.where(ok3, qr_n, qr_o))

        c_mv = self._compile_if(_mv_update, m_s.device.type)

        def run_once():
            sc_l, sc_r = v_s.float().sum(-1), v_s.float().sum(-2)
            if is_sq:
                cb = c_both.view(2 * b, m_d, m_d)
                qb = q_both.view(2 * b, m_d, m_d)
                scb = torch.cat([sc_l, sc_r], dim=0)
                if m_s.is_cuda:
                    torch.backends.cuda.matmul.allow_tf32 = self.tf32_z1
                ord_b, q1f_b, q2_b, z1_b = c_s1(cb, qb, scb, k_l, compute_dt, kh_l, exp_off_l)
                if m_s.is_cuda:
                    torch.backends.cuda.matmul.allow_tf32 = False
                u1_b, mov_b, rp_b, lb_b, pc_b, ok_b = c_s2(
                    q1f_b, z1_b, self.qr_passes, self.polar_mode, compute_dt, tol
                )
                if m_s.is_cuda:
                    torch.backends.cuda.matmul.allow_tf32 = True
                qn_b, okf_b, fac_b = c_s3(
                    qb, ord_b, q2_b, u1_b, mov_b, rp_b, lb_b, pc_b, ok_b, compute_dt, basis_dt
                )
                q_ln, q_rn = qn_b[:b], qn_b[b:]
                ok_l, ok_r = okf_b[:b], okf_b[b:]
                fac_l = tuple(t[:b] for t in fac_b)
                fac_r = tuple(t[b:] for t in fac_b)
            else:
                if m_s.is_cuda:
                    torch.backends.cuda.matmul.allow_tf32 = self.tf32_z1
                o_l, q1f_l, q2_l, z1_l = c_s1(cl_s, ql_s, sc_l, k_l, compute_dt, kh_l, exp_off_l)
                o_r, q1f_r, q2_r, z1_r = c_s1(cr_s, qr_s, sc_r, k_r, compute_dt, kh_r, exp_off_r)
                if m_s.is_cuda:
                    torch.backends.cuda.matmul.allow_tf32 = False
                u1_l, mov_l, rp_l, lb_l, pc_l, ok_l0 = c_s2(
                    q1f_l, z1_l, self.qr_passes, self.polar_mode, compute_dt, tol
                )
                u1_r, mov_r, rp_r, lb_r, pc_r, ok_r0 = c_s2(
                    q1f_r, z1_r, self.qr_passes, self.polar_mode, compute_dt, tol
                )
                if m_s.is_cuda:
                    torch.backends.cuda.matmul.allow_tf32 = True
                q_ln, ok_l, fac_l = c_s3(
                    ql_s, o_l, q2_l, u1_l, mov_l, rp_l, lb_l, pc_l, ok_l0, compute_dt, basis_dt
                )
                q_rn, ok_r, fac_r = c_s3(
                    qr_s, o_r, q2_r, u1_r, mov_r, rp_r, lb_r, pc_r, ok_r0, compute_dt, basis_dt
                )
            ok_both = ok_l & ok_r
            c_mv(m_s, v_s, ql_s, qr_s, q_ln, q_rn, fac_l, fac_r, ok_both)
            ok_l_buf.copy_(ok_l)
            ok_r_buf.copy_(ok_r)
            if exp_off_l is not None:
                exp_off_l.add_(k_l - kh_l).remainder_(m_d - kh_l)
            if exp_off_r is not None:
                exp_off_r.add_(k_r - kh_r).remainder_(n_d - kh_r)

        keepalive = [t for t in (ok_l_buf, ok_r_buf, exp_off_l, exp_off_r) if t is not None]
        if self.use_cudagraphs and m_s.is_cuda:
            snap = (m_s.clone(), v_s.clone(), ql_s.clone(), qr_s.clone())
            el_val = int(exp_off_l.item()) if exp_off_l is not None else 0
            er_val = int(exp_off_r.item()) if exp_off_r is not None else 0
            prev_tf32 = torch.backends.cuda.matmul.allow_tf32
            sw = torch.cuda.Stream()
            sw.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(sw):
                for _ in range(3):
                    run_once()
                    m_s.copy_(snap[0]); v_s.copy_(snap[1]); ql_s.copy_(snap[2]); qr_s.copy_(snap[3])
                    if exp_off_l is not None:
                        exp_off_l.fill_(el_val)
                    if exp_off_r is not None:
                        exp_off_r.fill_(er_val)
            torch.cuda.current_stream().wait_stream(sw)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                run_once()
            m_s.copy_(snap[0]); v_s.copy_(snap[1]); ql_s.copy_(snap[2]); qr_s.copy_(snap[3])
            if exp_off_l is not None:
                exp_off_l.fill_(el_val)
            if exp_off_r is not None:
                exp_off_r.fill_(er_val)
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32
            torch.cuda.synchronize()
            entry = (g, keepalive, ok_l_buf, ok_r_buf, run_once)
        else:
            entry = (None, keepalive, ok_l_buf, ok_r_buf, run_once)
        self._proc_graphs[gi] = entry
        return entry

    def _get_or_build_qr_runner(self, gi: int, group: dict, s: dict):
        if gi in self._qr_graphs:
            return self._qr_graphs[gi]

        m_s, v_s, cl_s, cr_s, ql_s, qr_s = (s[k] for k in STATE_KEYS)
        b = m_s.shape[0]
        compute_dt = group['compute_dtype']
        ok_l_buf = torch.empty(b, device=m_s.device, dtype=torch.bool)
        ok_r_buf = torch.empty(b, device=m_s.device, dtype=torch.bool)
        c_bcgs = self._get_bcgs_fn(group)
        qv_pol = self.qr_v_policy

        def _qr_mv_update(m_i, v_i, ql_o, qr_o, ql_n, qr_n, o_l, o_r, ok_both):
            ok3 = ok_both.view(b, 1, 1)
            mn = transport_moment_dense(m_i, ql_o, qr_o, ql_n, qr_n, compute_dt)
            if qv_pol == 'dense':
                vn = transport_variance_dense(v_i, ql_o, qr_o, ql_n, qr_n, compute_dt)
            else:
                vn = v_i.gather(-2, o_l.unsqueeze(-1).expand_as(v_i)).gather(
                    -1, o_r.unsqueeze(-2).expand_as(v_i)
                )
            m_i.copy_(torch.where(ok3, mn, m_i))
            v_i.copy_(torch.where(ok3, vn, v_i))
            ql_o.copy_(torch.where(ok3, ql_n, ql_o))
            qr_o.copy_(torch.where(ok3, qr_n, qr_o))

        c_qmv = self._compile_if(_qr_mv_update, m_s.device.type)

        def run_once():
            if m_s.is_cuda:
                torch.backends.cuda.matmul.allow_tf32 = False
            q_ln, o_l, ok_l = c_bcgs(cl_s, ql_s)
            q_rn, o_r, ok_r = c_bcgs(cr_s, qr_s)
            if m_s.is_cuda:
                torch.backends.cuda.matmul.allow_tf32 = True
            ok_both = ok_l & ok_r
            c_qmv(m_s, v_s, ql_s, qr_s, q_ln, q_rn, o_l, o_r, ok_both)
            ok_l_buf.copy_(ok_l)
            ok_r_buf.copy_(ok_r)

        keepalive = [ok_l_buf, ok_r_buf]
        if self.use_cudagraphs and m_s.is_cuda:
            snap = (m_s.clone(), v_s.clone(), ql_s.clone(), qr_s.clone())
            prev_tf32 = torch.backends.cuda.matmul.allow_tf32
            sw = torch.cuda.Stream()
            sw.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(sw):
                for _ in range(3):
                    run_once()
                    m_s.copy_(snap[0]); v_s.copy_(snap[1]); ql_s.copy_(snap[2]); qr_s.copy_(snap[3])
            torch.cuda.current_stream().wait_stream(sw)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                run_once()
            m_s.copy_(snap[0]); v_s.copy_(snap[1]); ql_s.copy_(snap[2]); qr_s.copy_(snap[3])
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32
            torch.cuda.synchronize()
            entry = (g, keepalive, ok_l_buf, ok_r_buf, run_once)
        else:
            entry = (None, keepalive, ok_l_buf, ok_r_buf, run_once)
        self._qr_graphs[gi] = entry
        return entry

    def _repair_failed_lanes_householder(self, group: dict, s: dict, bad_mask: torch.Tensor, use_vtrans: bool):
        """Eager per-item IEEE-FP32 Householder QR repair on ONLY failed lanes."""
        compute_dt = group['compute_dtype']
        basis_dt = group['basis_dtype']
        idxs = bad_mask.nonzero(as_tuple=False).flatten().tolist()
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        if s['m'].is_cuda:
            torch.backends.cuda.matmul.allow_tf32 = False
        try:
            for i in idxs:
                ql_old = s['ql'][i:i + 1]
                qr_old = s['qr'][i:i + 1]
                q_ln, o_l = qr_basis_householder(s['cl'][i:i + 1], ql_old, basis_dt)
                q_rn, o_r = qr_basis_householder(s['cr'][i:i + 1], qr_old, basis_dt)
                m_old = s['m'][i:i + 1]
                v_old = s['v'][i:i + 1]
                mn = transport_moment_dense(m_old, ql_old, qr_old, q_ln, q_rn, compute_dt)
                if use_vtrans:
                    vn = transport_variance_dense(v_old, ql_old, qr_old, q_ln, q_rn, compute_dt)
                else:
                    vn = v_old.gather(-2, o_l.unsqueeze(-1).expand_as(v_old)).gather(
                        -1, o_r.unsqueeze(-2).expand_as(v_old)
                    )
                s['ql'][i].copy_(q_ln[0])
                s['qr'][i].copy_(q_rn[0])
                s['m'][i].copy_(mn[0])
                s['v'][i].copy_(vn[0])
        finally:
            if s['m'].is_cuda:
                torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        return len(idxs)

    def _step_partial_two_sided(self, group: dict, s: dict, params, age: int,
                                do_qr: bool, do_proc: bool, do_ns: bool):
        """Eager lane-masked fallback when only a subset of params in a batched group have grads."""
        beta1, beta2 = group['betas']
        cov_beta = group['shampoo_beta']
        eps, lr, wd = group['eps'], group['lr'], group['weight_decay']
        compute_dt, basis_dt = group['compute_dtype'], group['basis_dtype']
        corr = math.sqrt(1.0 - beta2 ** age) / (1.0 - beta1 ** age)
        active = [i for i, p in enumerate(params) if p.grad is not None]
        for i in active:
            p = params[i]
            g = p.grad.unsqueeze(0).to(compute_dt)
            ql, qr = s['ql'][i:i + 1], s['qr'][i:i + 1]
            ql_c, qr_c = ql.to(compute_dt), qr.to(compute_dt)
            proj = torch.bmm(torch.bmm(ql_c.transpose(-1, -2), g), qr_c)
            mf = beta1 * s['m'][i:i + 1].float() + (1.0 - beta1) * proj.float()
            vf = beta2 * s['v'][i:i + 1].float() + (1.0 - beta2) * proj.float().square()
            u = (mf / (vf.sqrt() + eps)).to(compute_dt)
            u = mm32(torch.bmm(ql_c, u), qr_c.transpose(-1, -2))[0].float()
            p.copy_((p - lr * corr * u) * (1.0 - lr * wd))
            s['m'][i].copy_(mf[0].to(s['m'].dtype))
            s['v'][i].copy_(vf[0].to(s['v'].dtype))
            s['cl'][i].copy_(covariance_ema(s['cl'][i:i + 1], g, cov_beta)[0])
            s['cr'][i].copy_(covariance_ema(s['cr'][i:i + 1], g.transpose(-1, -2), cov_beta)[0])
            if do_qr or do_proc:
                q_ln, o_l = qr_basis_householder(s['cl'][i:i + 1], ql, basis_dt)
                q_rn, o_r = qr_basis_householder(s['cr'][i:i + 1], qr, basis_dt)
                mn = transport_moment_dense(s['m'][i:i + 1], ql, qr, q_ln, q_rn, compute_dt)
                use_vt = (self.qr_v_policy == 'dense') if do_qr else (self.panel_v_policy in ('structured', 'dense'))
                if use_vt:
                    vn = transport_variance_dense(s['v'][i:i + 1], ql, qr, q_ln, q_rn, compute_dt)
                else:
                    vn = s['v'][i:i + 1].gather(-2, o_l.unsqueeze(-1).expand_as(s['v'][i:i + 1])).gather(
                        -1, o_r.unsqueeze(-2).expand_as(s['v'][i:i + 1])
                    )
                s['ql'][i].copy_(q_ln[0]); s['qr'][i].copy_(q_rn[0])
                s['m'][i].copy_(mn[0]); s['v'][i].copy_(vn[0])
            if do_ns:
                ns1_polish_inplace(s['ql'][i:i + 1], s['qr'][i:i + 1], compute_dt, basis_dt)

    def _get_or_build_one_sided_proc_runner(self, gi: int, group: dict, s: dict):
        if gi in self._proc_1s_runners:
            return self._proc_1s_runners[gi]

        side = group['precond_mode']
        m_s, v_s, c_s, q_s = s['m'], s['v'], s['c'], s['q']
        b, _, dim_q = q_s.shape
        k_side = _panel_width(dim_q, self.panel_frac)
        if k_side == 0:
            return None

        compute_dt = group['compute_dtype']
        basis_dt = group['basis_dtype']
        c_s1, c_s2, c_s3 = self._get_panel_stages(m_s.device.type)
        ok_buf = torch.empty(b, device=m_s.device, dtype=torch.bool)
        v_pol = self.panel_v_policy
        tol = self.orth_tol
        kh = _explorer_k_head(k_side, self.explorer_frac)
        exp_off = None
        if kh > 0:
            init_off = int(self._exp_offsets.get((gi, '1s'), 0))
            exp_off = torch.tensor(init_off, device=m_s.device, dtype=torch.int64)
            self._exp_offset_tensors[(gi, '1s')] = exp_off

        def _mv_update(m_i, v_i, q_o, q_n, fac, ok_mask):
            ok3 = ok_mask.view(b, 1, 1)
            mn = transport_moment_structured_one_sided(m_i, fac, side, compute_dt)
            if v_pol == 'structured':
                vn = transport_variance_structured_one_sided(v_i, fac, side, compute_dt)
            elif v_pol == 'dense':
                vn = _transport_variance_one_sided(v_i, q_o, q_n, side, compute_dt)
            else:
                ord_i = fac[0]
                if side == 'left':
                    vn = v_i.gather(-2, ord_i.unsqueeze(-1).expand_as(v_i))
                else:
                    vn = v_i.gather(-1, ord_i.unsqueeze(-2).expand_as(v_i))
            m_i.copy_(torch.where(ok3, mn, m_i))
            v_i.copy_(torch.where(ok3, vn, v_i))
            q_o.copy_(torch.where(ok3, q_n, q_o))

        c_mv = self._compile_if(_mv_update, m_s.device.type)
        sum_dim = -1 if side == 'left' else -2

        def run_once():
            sc = v_s.float().sum(sum_dim)
            if m_s.is_cuda:
                torch.backends.cuda.matmul.allow_tf32 = self.tf32_z1
            ord_i, q1f, q2, z1 = c_s1(c_s, q_s, sc, k_side, compute_dt, kh, exp_off)
            if m_s.is_cuda:
                torch.backends.cuda.matmul.allow_tf32 = False
            u1, mov, rp, lb, pc, ok0 = c_s2(
                q1f, z1, self.qr_passes, self.polar_mode, compute_dt, tol
            )
            if m_s.is_cuda:
                torch.backends.cuda.matmul.allow_tf32 = True
            q_n, ok_f, fac = c_s3(
                q_s, ord_i, q2, u1, mov, rp, lb, pc, ok0, compute_dt, basis_dt
            )
            c_mv(m_s, v_s, q_s, q_n, fac, ok_f)
            ok_buf.copy_(ok_f)
            if exp_off is not None:
                exp_off.add_(k_side - kh).remainder_(dim_q - kh)

        keepalive = [t for t in (ok_buf, exp_off) if t is not None]
        if self.use_cudagraphs and m_s.is_cuda:
            snap = (m_s.clone(), v_s.clone(), q_s.clone())
            e_val = int(exp_off.item()) if exp_off is not None else 0
            prev_tf32 = torch.backends.cuda.matmul.allow_tf32
            sw = torch.cuda.Stream()
            sw.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(sw):
                for _ in range(3):
                    run_once()
                    m_s.copy_(snap[0]); v_s.copy_(snap[1]); q_s.copy_(snap[2])
                    if exp_off is not None:
                        exp_off.fill_(e_val)
            torch.cuda.current_stream().wait_stream(sw)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                run_once()
            m_s.copy_(snap[0]); v_s.copy_(snap[1]); q_s.copy_(snap[2])
            if exp_off is not None:
                exp_off.fill_(e_val)
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32
            torch.cuda.synchronize()
            entry = (g, keepalive, ok_buf, run_once, k_side, kh, exp_off)
        else:
            entry = (None, keepalive, ok_buf, run_once, k_side, kh, exp_off)
        self._proc_1s_runners[gi] = entry
        return entry

    def _get_or_build_one_sided_qr_runner(self, gi: int, group: dict, s: dict):
        if gi in self._qr_1s_runners:
            return self._qr_1s_runners[gi]

        side = group['precond_mode']
        m_s, v_s, c_s, q_s = s['m'], s['v'], s['c'], s['q']
        b = m_s.shape[0]
        compute_dt = group['compute_dtype']
        ok_buf = torch.empty(b, device=m_s.device, dtype=torch.bool)
        c_bcgs = self._get_bcgs_fn(group)
        qv_pol = self.qr_v_policy

        def _mv_update(m_i, v_i, q_o, q_n, o_i, ok_mask):
            ok3 = ok_mask.view(b, 1, 1)
            mn = _transport_moment_one_sided(m_i, q_o, q_n, side, compute_dt)
            if qv_pol == 'dense':
                vn = _transport_variance_one_sided(v_i, q_o, q_n, side, compute_dt)
            else:
                if side == 'left':
                    vn = v_i.gather(-2, o_i.unsqueeze(-1).expand_as(v_i))
                else:
                    vn = v_i.gather(-1, o_i.unsqueeze(-2).expand_as(v_i))
            m_i.copy_(torch.where(ok3, mn, m_i))
            v_i.copy_(torch.where(ok3, vn, v_i))
            q_o.copy_(torch.where(ok3, q_n, q_o))

        c_qmv = self._compile_if(_mv_update, m_s.device.type)

        def run_once():
            if m_s.is_cuda:
                torch.backends.cuda.matmul.allow_tf32 = False
            q_n, o_i, ok_i = c_bcgs(c_s, q_s)
            if m_s.is_cuda:
                torch.backends.cuda.matmul.allow_tf32 = True
            c_qmv(m_s, v_s, q_s, q_n, o_i, ok_i)
            ok_buf.copy_(ok_i)

        keepalive = [ok_buf]
        if self.use_cudagraphs and m_s.is_cuda:
            snap = (m_s.clone(), v_s.clone(), q_s.clone())
            prev_tf32 = torch.backends.cuda.matmul.allow_tf32
            sw = torch.cuda.Stream()
            sw.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(sw):
                for _ in range(3):
                    run_once()
                    m_s.copy_(snap[0]); v_s.copy_(snap[1]); q_s.copy_(snap[2])
            torch.cuda.current_stream().wait_stream(sw)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                run_once()
            m_s.copy_(snap[0]); v_s.copy_(snap[1]); q_s.copy_(snap[2])
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32
            torch.cuda.synchronize()
            entry = (g, keepalive, ok_buf, run_once)
        else:
            entry = (None, keepalive, ok_buf, run_once)
        self._qr_1s_runners[gi] = entry
        return entry

    def _repair_one_sided_failed_lanes(self, group: dict, s: dict, bad_mask: torch.Tensor, use_vtrans: bool) -> int:
        side = group['precond_mode']
        compute_dt, basis_dt = group['compute_dtype'], group['basis_dtype']
        idxs = bad_mask.nonzero(as_tuple=False).flatten().tolist()
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if s['m'].is_cuda else False
        if s['m'].is_cuda:
            torch.backends.cuda.matmul.allow_tf32 = False
        try:
            for i in idxs:
                q_old = s['q'][i:i + 1]
                q_n, o_i = qr_basis_householder(s['c'][i:i + 1], q_old, basis_dt)
                mn = _transport_moment_one_sided(s['m'][i:i + 1], q_old, q_n, side, compute_dt)
                if use_vtrans:
                    vn = _transport_variance_one_sided(s['v'][i:i + 1], q_old, q_n, side, compute_dt)
                else:
                    if side == 'left':
                        vn = s['v'][i:i + 1].gather(-2, o_i.unsqueeze(-1).expand_as(s['v'][i:i + 1]))
                    else:
                        vn = s['v'][i:i + 1].gather(-1, o_i.unsqueeze(-2).expand_as(s['v'][i:i + 1]))
                s['q'][i].copy_(q_n[0])
                s['m'][i].copy_(mn[0])
                s['v'][i].copy_(vn[0])
        finally:
            if s['m'].is_cuda:
                torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        return len(idxs)

    def _step_partial_one_sided_group(self, group: dict, s: dict, params, age: int,
                                      do_qr: bool, do_proc: bool, do_ns: bool):
        side = group['precond_mode']
        beta1, beta2 = group['betas']
        cov_beta = group['shampoo_beta']
        eps, lr, wd = group['eps'], group['lr'], group['weight_decay']
        compute_dt, basis_dt = group['compute_dtype'], group['basis_dtype']
        state_dt = group['state_dtype']
        dim_q = s['q'].shape[-1]
        corr = math.sqrt(1.0 - beta2 ** age) / (1.0 - beta1 ** age)
        active = [i for i, p in enumerate(params) if p.grad is not None]
        proc_fb = 0
        qr_fb = 0
        for i in active:
            p = params[i]
            g = p.grad.unsqueeze(0).to(compute_dt)
            q = s['q'][i:i + 1]
            q_c = q.to(compute_dt)
            proj = torch.bmm(q_c.transpose(-1, -2), g) if side == 'left' else torch.bmm(g, q_c)
            mf = beta1 * s['m'][i:i + 1].float() + (1.0 - beta1) * proj.float()
            vf = beta2 * s['v'][i:i + 1].float() + (1.0 - beta2) * proj.float().square()
            u_e = (mf / (vf.sqrt() + eps)).to(compute_dt)
            u = (mm32(q_c, u_e) if side == 'left' else mm32(u_e, q_c.transpose(-1, -2)))[0].float()
            p.copy_((p - lr * corr * u) * (1.0 - lr * wd))
            s['m'][i].copy_(mf[0].to(state_dt))
            s['v'][i].copy_(vf[0].to(state_dt))
            g_cov = g if side == 'left' else g.transpose(-1, -2)
            s['c'][i].copy_(covariance_ema(s['c'][i:i + 1], g_cov, cov_beta)[0])
            if do_qr or do_proc:
                k_side = _panel_width(dim_q, self.panel_frac) if do_proc else 0
                if do_proc and k_side > 0:
                    sc = s['v'][i:i + 1].float().sum(-1 if side == 'left' else -2)
                    q_n, order, ok, _ = procrustes_panel_guarded(
                        s['c'][i:i + 1], q, sc, k_side, compute_dt, basis_dt,
                        qr_passes=self.qr_passes, polar_mode=self.polar_mode, orth_tol=self.orth_tol,
                    )
                    if not bool(ok.all()):
                        cause = self._diagnose_single_panel_failure(
                            s['c'][i:i + 1], q, sc, k_side, compute_dt
                        )
                        self.proc_fallback_causes[cause] += 1
                        proc_fb += 1
                        q_n, order = qr_basis_householder(s['c'][i:i + 1], q, basis_dt)
                else:
                    q_n, order = qr_basis_householder(s['c'][i:i + 1], q, basis_dt)
                mn = _transport_moment_one_sided(s['m'][i:i + 1], q, q_n, side, compute_dt)
                use_vt = (self.qr_v_policy == 'dense') if do_qr else (self.panel_v_policy in ('structured', 'dense'))
                if use_vt:
                    vn = _transport_variance_one_sided(s['v'][i:i + 1], q, q_n, side, compute_dt)
                else:
                    if side == 'left':
                        vn = s['v'][i:i + 1].gather(-2, order.unsqueeze(-1).expand_as(s['v'][i:i + 1]))
                    else:
                        vn = s['v'][i:i + 1].gather(-1, order.unsqueeze(-2).expand_as(s['v'][i:i + 1]))
                s['q'][i].copy_(q_n[0]); s['m'][i].copy_(mn[0]); s['v'][i].copy_(vn[0])
            if do_ns:
                ns1_polish_one_sided_inplace(s['q'][i:i + 1], compute_dt, basis_dt)
        return proc_fb, qr_fb

    def _step_one_sided_group(self, gi: int, group: dict, params, age: int,
                              do_qr: bool, do_proc: bool, do_ns: bool,
                              pending_repairs: list | None = None,
                              pending_ns: list | None = None) -> tuple[int, int]:
        """Batched compiled one-sided preconditioning when one matrix dim exceeds max_precond_dim."""
        side = group['precond_mode']  # 'left' or 'right'
        cov_beta = group['shampoo_beta']
        compute_dt, basis_dt = group['compute_dtype'], group['basis_dtype']
        state_dt, cov_dt = group['state_dtype'], group['cov_dtype']
        s = self.state[params[0]]
        b = len(params)
        m_d, n_d = params[0].shape
        dev = params[0].device
        dim_q = m_d if side == 'left' else n_d

        if not s:
            s['m'] = torch.zeros(b, m_d, n_d, device=dev, dtype=state_dt)
            s['v'] = torch.zeros_like(s['m'])
            grads = tuple(p.grad if p.grad is not None else torch.zeros_like(p) for p in params)
            gb = torch.stack(grads).to(compute_dt)
            c0 = torch.zeros(b, dim_q, dim_q, device=dev, dtype=cov_dt)
            s['c'] = covariance_ema(c0, gb if side == 'left' else gb.transpose(-1, -2), cov_beta)
            mat = s['c'].float()
            mat = 0.5 * (mat + mat.transpose(-1, -2))
            s['q'] = torch.linalg.eigh(mat).eigenvectors.flip(-1).to(basis_dt).contiguous()
            s['age'] = torch.zeros((), device=dev, dtype=FP32)
            s['lr'] = torch.tensor(group['lr'], device=dev, dtype=FP32)
            return 0, 0

        if any(p.grad is None for p in params):
            return self._step_partial_one_sided_group(group, s, params, age, do_qr, do_proc, do_ns)

        grads = tuple(p.grad for p in params)
        s['age'].fill_(age)
        s['lr'].fill_(group['lr'])
        self._get_ordinary_one_sided_fn(group)(
            params, grads, s['m'], s['v'], s['c'], s['q'], s['age'], s['lr']
        )

        grp_proc = do_proc
        grp_qr = do_qr
        k_side = _panel_width(dim_q, self.panel_frac)
        if grp_proc and k_side == 0:
            grp_proc, grp_qr = False, True

        proc_fb = 0
        qr_fb = 0
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if torch.cuda.is_available() else False
        if grp_qr:
            use_bcgs = (self.qr_backend == 'bcgs2') and (dim_q % self.bcgs2_panels == 0) and (dim_q >= 64)
            if use_bcgs:
                g_qr, _, ok_buf, run_qr = self._get_or_build_one_sided_qr_runner(gi, group, s)
                if g_qr is not None:
                    g_qr.replay()
                else:
                    run_qr()
                    if s['m'].is_cuda:
                        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
                if pending_repairs is not None:
                    pending_repairs.append(('1s_qr', group, s, ok_buf))
                else:
                    bad = ~ok_buf
                    if bool(bad.any()):
                        qr_fb += self._repair_one_sided_failed_lanes(
                            group, s, bad, use_vtrans=(self.qr_v_policy == 'dense')
                        )
            else:
                if s['m'].is_cuda:
                    torch.backends.cuda.matmul.allow_tf32 = False
                q_n, o_i = qr_basis_householder(s['c'], s['q'], basis_dt)
                if s['m'].is_cuda:
                    torch.backends.cuda.matmul.allow_tf32 = prev_tf32
                mn = _transport_moment_one_sided(s['m'], s['q'], q_n, side, compute_dt)
                if self.qr_v_policy == 'dense':
                    vn = _transport_variance_one_sided(s['v'], s['q'], q_n, side, compute_dt)
                else:
                    if side == 'left':
                        vn = s['v'].gather(-2, o_i.unsqueeze(-1).expand_as(s['v']))
                    else:
                        vn = s['v'].gather(-1, o_i.unsqueeze(-2).expand_as(s['v']))
                s['q'].copy_(q_n); s['m'].copy_(mn); s['v'].copy_(vn)
        elif grp_proc:
            g_pr, _, ok_buf, run_pr, k_w, kh_w, exp_off_w = self._get_or_build_one_sided_proc_runner(gi, group, s)
            if g_pr is not None:
                g_pr.replay()
            else:
                run_pr()
                if s['m'].is_cuda:
                    torch.backends.cuda.matmul.allow_tf32 = prev_tf32
            if pending_repairs is not None:
                pending_repairs.append(('1s_proc', group, s, ok_buf, side, dim_q, k_w, kh_w, exp_off_w, compute_dt))
            else:
                bad = ~ok_buf
                if bool(bad.any()):
                    sum_dim = -1 if side == 'left' else -2
                    sc_all = s['v'].float().sum(sum_dim)
                    eo_prev = (
                        (exp_off_w - (k_w - kh_w)).remainder(dim_q - kh_w)
                        if (exp_off_w is not None and kh_w > 0) else None
                    )
                    for idx in bad.nonzero(as_tuple=False).flatten().tolist():
                        cause = self._diagnose_single_panel_failure(
                            s['c'][idx:idx + 1], s['q'][idx:idx + 1], sc_all[idx:idx + 1],
                            k_w, compute_dt, k_head=kh_w, exp_off=eo_prev,
                        )
                        self.proc_fallback_causes[cause] += 1
                    proc_fb += self._repair_one_sided_failed_lanes(
                        group, s, bad, use_vtrans=(self.panel_v_policy in ('structured', 'dense'))
                    )

        if do_ns:
            if pending_ns is not None:
                pending_ns.append(('1s', group, s))
            else:
                self._get_ns_one_sided_fn(group)(s['q'])
        return proc_fb, qr_fb

    def _step_adamw_group(self, group: dict, params, age: int):
        """Decoupled AdamW fallback for non-2D, precondition=False, or oversized parameters."""
        beta1, beta2 = group['betas']
        eps, lr, wd = group['eps'], group['lr'], group['weight_decay']
        state_dt = group['state_dtype']
        s = self.state[params[0]]
        if not s:
            b = len(params)
            shape = params[0].shape
            dev = params[0].device
            s['m'] = torch.zeros((b, *shape), device=dev, dtype=state_dt)
            s['v'] = torch.zeros_like(s['m'])
            s['step'] = torch.zeros((), device=dev, dtype=torch.int64)
        s['step'].add_(1)
        step_t = int(s['step'].item())
        corr = math.sqrt(1.0 - beta2 ** step_t) / (1.0 - beta1 ** step_t)
        for i, p in enumerate(params):
            if p.grad is None:
                continue
            gf = p.grad.float()
            mf = beta1 * s['m'][i].float() + (1.0 - beta1) * gf
            vf = beta2 * s['v'][i].float() + (1.0 - beta2) * gf.square()
            u = mf / (vf.sqrt() + eps)
            p.copy_((p - lr * corr * u) * (1.0 - lr * wd))
            s['m'][i].copy_(mf.to(state_dt))
            s['v'][i].copy_(vf.to(state_dt))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        if torch.is_autocast_enabled():
            raise ValueError('Run ProcrustesSOAP outside autocast')

        for group in self.param_groups:
            for p in group['params']:
                if p.grad is not None and p.grad.is_sparse:
                    raise ValueError('Sparse gradients are unsupported')

        self.call += 1
        age = self.call - 1
        do_qr = (age > 0) and (self.qr_freq > 0) and (age % self.qr_freq == 0)
        do_proc = (age > 0) and (not do_qr) and (self.proc_freq > 0) and (age % self.proc_freq == 0)
        do_ns = (age > 0) and (not do_qr) and (self.ns_freq > 0) and (age % self.ns_freq == 0)

        if age == 0:
            event = 'cold'
        elif do_qr:
            event = 'qr'
        elif do_proc and do_ns:
            event = 'proc+ns'
        elif do_proc:
            event = 'proc'
        elif do_ns:
            event = 'ns_polish'
        else:
            event = 'ordinary'
        self.last_event = event
        self.last_basis_refreshes = int(do_qr or do_proc)
        self.last_hard_reset_events = int(do_qr)

        proc_fb_this_call = 0
        qr_fb_this_call = 0
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if torch.cuda.is_available() else False
        pending_repairs: list = []
        pending_ns: list = []

        try:
            for gi, group in enumerate(self.param_groups):
                params = tuple(group['params'])
                if all(p.grad is None for p in params):
                    continue
                mode = group['precond_mode']
                if mode == 'adamw':
                    self._step_adamw_group(group, params, age)
                    continue
                if mode in ('left', 'right'):
                    p_fb, q_fb = self._step_one_sided_group(
                        gi, group, params, age, do_qr, do_proc, do_ns,
                        pending_repairs=pending_repairs, pending_ns=pending_ns,
                    )
                    proc_fb_this_call += p_fb
                    qr_fb_this_call += q_fb
                    continue

                # Standard dense two-sided batched path
                has_missing = any(p.grad is None for p in params)
                s = self.state[params[0]]
                if not s:
                    b = len(params)
                    m_d, n_d = params[0].shape
                    dev = params[0].device
                    compute_dt, basis_dt = group['compute_dtype'], group['basis_dtype']
                    cov_dt = group['cov_dtype']
                    s['m'] = torch.zeros(b, m_d, n_d, device=dev, dtype=group['state_dtype'])
                    s['v'] = torch.zeros_like(s['m'])
                    grads = tuple(p.grad if p.grad is not None else torch.zeros_like(p) for p in params)
                    gb = torch.stack(grads).to(compute_dt)
                    if m_d == n_d:
                        c_both = torch.zeros(2, b, m_d, m_d, device=dev, dtype=cov_dt)
                        c_both[0].copy_(covariance_ema(c_both[0], gb, group['shampoo_beta']))
                        c_both[1].copy_(covariance_ema(c_both[1], gb.transpose(-1, -2), group['shampoo_beta']))
                        q_both = torch.empty(2, b, m_d, m_d, device=dev, dtype=basis_dt)
                        for idx_c in (0, 1):
                            mat = c_both[idx_c].float()
                            mat = 0.5 * (mat + mat.transpose(-1, -2))
                            q_both[idx_c].copy_(torch.linalg.eigh(mat).eigenvectors.flip(-1).to(basis_dt))
                        self._sq_backing[gi] = (c_both, q_both)
                        s['cl'], s['cr'] = c_both[0], c_both[1]
                        s['ql'], s['qr'] = q_both[0], q_both[1]
                    else:
                        s['cl'] = covariance_ema(torch.zeros(b, m_d, m_d, device=dev, dtype=cov_dt), gb, group['shampoo_beta'])
                        s['cr'] = covariance_ema(torch.zeros(b, n_d, n_d, device=dev, dtype=cov_dt), gb.transpose(-1, -2), group['shampoo_beta'])
                        for ck, qk in (('cl', 'ql'), ('cr', 'qr')):
                            mat = s[ck].float()
                            mat = 0.5 * (mat + mat.transpose(-1, -2))
                            s[qk] = torch.linalg.eigh(mat).eigenvectors.flip(-1).to(basis_dt).contiguous()
                    s['age'] = torch.zeros((), device=dev)
                    s['lr'] = torch.tensor(group['lr'], device=dev)
                    continue

                if has_missing:
                    self._step_partial_two_sided(group, s, params, age, do_qr, do_proc, do_ns)
                    continue

                grads = tuple(p.grad for p in params)
                s['age'].fill_(age)
                s['lr'].fill_(group['lr'])
                self._get_ordinary_fn(group)(
                    params, grads, s['m'], s['v'], s['cl'], s['cr'], s['ql'], s['qr'], s['age'], s['lr']
                )

                # Promote tiny matrices (k == 0) from proc to qr automatically
                grp_proc = do_proc
                grp_qr = do_qr
                if grp_proc and (_panel_width(params[0].shape[0], self.panel_frac) == 0 or
                                 _panel_width(params[0].shape[1], self.panel_frac) == 0):
                    grp_proc, grp_qr = False, True

                if grp_qr:
                    if self.qr_backend == 'bcgs2':
                        g_qr, _, ok_l_b, ok_r_b, run_qr = self._get_or_build_qr_runner(gi, group, s)
                        if g_qr is not None:
                            g_qr.replay()
                        else:
                            run_qr()
                            if s['m'].is_cuda:
                                torch.backends.cuda.matmul.allow_tf32 = prev_tf32
                        pending_repairs.append(('2s_qr', group, s, ok_l_b, ok_r_b))
                    else:
                        compute_dt, basis_dt = group['compute_dtype'], group['basis_dtype']
                        if s['m'].is_cuda:
                            torch.backends.cuda.matmul.allow_tf32 = False
                        q_ln, o_l = qr_basis_householder(s['cl'], s['ql'], basis_dt)
                        q_rn, o_r = qr_basis_householder(s['cr'], s['qr'], basis_dt)
                        if s['m'].is_cuda:
                            torch.backends.cuda.matmul.allow_tf32 = prev_tf32
                        mn = transport_moment_dense(s['m'], s['ql'], s['qr'], q_ln, q_rn, compute_dt)
                        if self.qr_v_policy == 'dense':
                            vn = transport_variance_dense(s['v'], s['ql'], s['qr'], q_ln, q_rn, compute_dt)
                        else:
                            vn = s['v'].gather(-2, o_l.unsqueeze(-1).expand_as(s['v'])).gather(
                                -1, o_r.unsqueeze(-2).expand_as(s['v'])
                            )
                        s['ql'].copy_(q_ln); s['qr'].copy_(q_rn)
                        s['m'].copy_(mn); s['v'].copy_(vn)
                elif grp_proc:
                    g_pr, _, ok_l_b, ok_r_b, run_pr = self._get_or_build_proc_runner(gi, group, s)
                    if g_pr is not None:
                        g_pr.replay()
                    else:
                        run_pr()
                        if s['m'].is_cuda:
                            torch.backends.cuda.matmul.allow_tf32 = prev_tf32
                    pending_repairs.append(('2s_proc', gi, group, s, params, ok_l_b, ok_r_b))

                if do_ns:
                    pending_ns.append(('2s', group, s))

            # Single consolidated CPU-GPU guard sync across all refreshed groups per step.
            if pending_repairs:
                ok_tensors = [
                    item[3] if item[0].startswith('1s_')
                    else ((item[3] & item[4]) if item[0] == '2s_qr' else (item[5] & item[6]))
                    for item in pending_repairs
                ]
                if not bool(torch.cat(ok_tensors).all()):
                    for item in pending_repairs:
                        kind = item[0]
                        if kind == '1s_qr':
                            _, group, s, ok_buf = item
                            bad = ~ok_buf
                            if bool(bad.any()):
                                qr_fb_this_call += self._repair_one_sided_failed_lanes(
                                    group, s, bad, use_vtrans=(self.qr_v_policy == 'dense')
                                )
                        elif kind == '1s_proc':
                            _, group, s, ok_buf, side, dim_q, k_w, kh_w, exp_off_w, compute_dt = item
                            bad = ~ok_buf
                            if bool(bad.any()):
                                sum_dim = -1 if side == 'left' else -2
                                sc_all = s['v'].float().sum(sum_dim)
                                eo_prev = (
                                    (exp_off_w - (k_w - kh_w)).remainder(dim_q - kh_w)
                                    if (exp_off_w is not None and kh_w > 0) else None
                                )
                                for idx in bad.nonzero(as_tuple=False).flatten().tolist():
                                    cause = self._diagnose_single_panel_failure(
                                        s['c'][idx:idx + 1], s['q'][idx:idx + 1], sc_all[idx:idx + 1],
                                        k_w, compute_dt, k_head=kh_w, exp_off=eo_prev,
                                    )
                                    self.proc_fallback_causes[cause] += 1
                                proc_fb_this_call += self._repair_one_sided_failed_lanes(
                                    group, s, bad, use_vtrans=(self.panel_v_policy in ('structured', 'dense'))
                                )
                        elif kind == '2s_qr':
                            _, group, s, ok_l_b, ok_r_b = item
                            bad = ~(ok_l_b & ok_r_b)
                            if bool(bad.any()):
                                qr_fb_this_call += self._repair_failed_lanes_householder(
                                    group, s, bad, use_vtrans=(self.qr_v_policy == 'dense')
                                )
                        else:  # '2s_proc'
                            _, gi, group, s, params, ok_l_b, ok_r_b = item
                            bad = ~(ok_l_b & ok_r_b)
                            if bool(bad.any()):
                                compute_dt = group['compute_dtype']
                                m_d, n_d = params[0].shape
                                k_l = _panel_width(m_d, self.panel_frac)
                                k_r = _panel_width(n_d, self.panel_frac)
                                kh_l = _explorer_k_head(k_l, self.explorer_frac)
                                kh_r = _explorer_k_head(k_r, self.explorer_frac)
                                eo_l = self._exp_offset_tensors.get((gi, 'l'))
                                eo_r = self._exp_offset_tensors.get((gi, 'r')) if m_d != n_d else eo_l
                                sc_l_all = s['v'].float().sum(-1)
                                sc_r_all = s['v'].float().sum(-2)
                                for idx in bad.nonzero(as_tuple=False).flatten().tolist():
                                    if not bool(ok_l_b[idx]):
                                        eo_l_prev = ((eo_l - (k_l - kh_l)).remainder(m_d - kh_l) if (eo_l is not None and kh_l > 0) else None)
                                        cause_l = self._diagnose_single_panel_failure(
                                            s['cl'][idx:idx + 1], s['ql'][idx:idx + 1], sc_l_all[idx:idx + 1],
                                            k_l, compute_dt, k_head=kh_l, exp_off=eo_l_prev,
                                        )
                                        self.proc_fallback_causes[cause_l] += 1
                                    if not bool(ok_r_b[idx]):
                                        eo_r_prev = ((eo_r - (k_r - kh_r)).remainder(n_d - kh_r) if (eo_r is not None and kh_r > 0) else None)
                                        cause_r = self._diagnose_single_panel_failure(
                                            s['cr'][idx:idx + 1], s['qr'][idx:idx + 1], sc_r_all[idx:idx + 1],
                                            k_r, compute_dt, k_head=kh_r, exp_off=eo_r_prev,
                                        )
                                        self.proc_fallback_causes[cause_r] += 1
                                proc_fb_this_call += self._repair_failed_lanes_householder(
                                    group, s, bad, use_vtrans=(self.panel_v_policy in ('structured', 'dense'))
                                )

            for ns_kind, group, s in pending_ns:
                if ns_kind == '1s':
                    self._get_ns_one_sided_fn(group)(s['q'])
                else:
                    self._get_ns_fn(group)(s['ql'], s['qr'])
        finally:
            if torch.cuda.is_available():
                torch.backends.cuda.matmul.allow_tf32 = prev_tf32

        if do_proc:
            self.proc_refresh_log.append(dict(age=age, fallbacks=proc_fb_this_call))
        if do_qr:
            self.qr_refresh_log.append(dict(age=age, fallbacks=qr_fb_this_call))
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
        exp_offsets = {
            f'{gi}:{tag}': int(t.item())
            for (gi, tag), t in self._exp_offset_tensors.items()
        }
        result['procrustes_soap_meta'] = dict(
            version=1,
            call=self.call,
            proc_freq=self.proc_freq,
            qr_freq=self.qr_freq,
            ns_freq=self.ns_freq,
            panel_frac=self.panel_frac,
            polar_mode=self.polar_mode,
            qr_passes=self.qr_passes,
            panel_v_policy=self.panel_v_policy,
            qr_v_policy=self.qr_v_policy,
            qr_backend=self.qr_backend,
            bcgs2_panels=self.bcgs2_panels,
            orth_tol=self.orth_tol,
            max_precond_dim=self.max_precond_dim,
            explorer_frac=self.explorer_frac,
            tf32_z1=self.tf32_z1,
            group_modes=[g['precond_mode'] for g in self.param_groups],
            group_shapes=[[list(p.shape) for p in g['params']] for g in self.param_groups],
            proc_refresh_log=[dict(r) for r in self.proc_refresh_log],
            qr_refresh_log=[dict(r) for r in self.qr_refresh_log],
            proc_fallback_causes=dict(self.proc_fallback_causes),
            exp_offsets=exp_offsets,
        )
        return result

    def load_state_dict(self, saved):
        meta = saved.get('procrustes_soap_meta')
        if not meta or meta.get('version') != 1:
            raise ValueError('Missing or incompatible procrustes_soap_meta (version 1 required)')
        for field in (
            'proc_freq', 'qr_freq', 'ns_freq', 'panel_frac', 'polar_mode', 'qr_passes',
            'panel_v_policy', 'qr_v_policy', 'qr_backend', 'bcgs2_panels', 'orth_tol',
            'max_precond_dim',
        ):
            if meta.get(field) != getattr(self, field):
                raise ValueError(f'Checkpoint policy mismatch on {field}: {meta.get(field)} vs {getattr(self, field)}')
        if float(meta.get('explorer_frac', 0.0)) != self.explorer_frac:
            raise ValueError(
                f'Checkpoint policy mismatch on explorer_frac: {meta.get("explorer_frac", 0.0)} vs {self.explorer_frac}'
            )
        if 'tf32_z1' in meta and bool(meta['tf32_z1']) != self.tf32_z1:
            raise ValueError(
                f'Checkpoint policy mismatch on tf32_z1: {meta["tf32_z1"]} vs {self.tf32_z1}'
            )
        cur_modes = [g['precond_mode'] for g in self.param_groups]
        cur_shapes = [[list(p.shape) for p in g['params']] for g in self.param_groups]
        if meta.get('group_modes') != cur_modes or meta.get('group_shapes') != cur_shapes:
            raise ValueError('Checkpoint group modes/shapes mismatch')
        if len(saved['param_groups']) != len(self.param_groups):
            raise ValueError('Checkpoint group count mismatch')
        for prev_g, cur_g in zip(saved['param_groups'], self.param_groups):
            for name in ('state_dtype', 'cov_dtype', 'basis_dtype', 'compute_dtype', 'betas', 'shampoo_beta'):
                if prev_g.get(name) != cur_g.get(name):
                    raise ValueError(f'Checkpoint precision/config mismatch on {name}')

        super().load_state_dict(saved)
        self.call = int(meta['call'])
        self.proc_refresh_log = [dict(r) for r in meta.get('proc_refresh_log', [])]
        self.qr_refresh_log = [dict(r) for r in meta.get('qr_refresh_log', [])]
        saved_causes = meta.get('proc_fallback_causes') or {}
        for ck in self.proc_fallback_causes:
            self.proc_fallback_causes[ck] = int(saved_causes.get(ck, 0))
        self._exp_offsets = {}
        for key_str, val in (meta.get('exp_offsets') or {}).items():
            gi_str, tag = key_str.split(':', 1)
            self._exp_offsets[(int(gi_str), tag)] = int(val)
        self._exp_offset_tensors.clear()
        # Clear captured CUDA graphs & square views so they re-bind cleanly to reloaded buffers
        self._proc_graphs.clear()
        self._qr_graphs.clear()
        self._proc_1s_runners.clear()
        self._qr_1s_runners.clear()
        self._sq_backing.clear()

        for gi, group in enumerate(self.param_groups):
            params = group['params']
            s = self.state[params[0]]
            if not s:
                continue
            mode = group['precond_mode']
            dev = params[0].device
            s['m'] = s['m'].to(group['state_dtype']).contiguous()
            s['v'] = s['v'].to(group['state_dtype']).contiguous()
            if mode == 'two_sided':
                m_d, n_d = params[0].shape
                if m_d == n_d:
                    c_both = torch.stack(
                        [s['cl'].to(group['cov_dtype']), s['cr'].to(group['cov_dtype'])], dim=0
                    ).contiguous()
                    q_both = torch.stack(
                        [s['ql'].to(group['basis_dtype']), s['qr'].to(group['basis_dtype'])], dim=0
                    ).contiguous()
                    self._sq_backing[gi] = (c_both, q_both)
                    s['cl'], s['cr'] = c_both[0], c_both[1]
                    s['ql'], s['qr'] = q_both[0], q_both[1]
                else:
                    s['cl'] = s['cl'].to(group['cov_dtype']).contiguous()
                    s['cr'] = s['cr'].to(group['cov_dtype']).contiguous()
                    s['ql'] = s['ql'].to(group['basis_dtype']).contiguous()
                    s['qr'] = s['qr'].to(group['basis_dtype']).contiguous()
            elif mode in ('left', 'right'):
                s['c'] = s['c'].to(group['cov_dtype']).contiguous()
                s['q'] = s['q'].to(group['basis_dtype']).contiguous()
                if 'age' not in s:
                    s['age'] = torch.zeros((), device=dev, dtype=FP32)
                if 'lr' not in s:
                    s['lr'] = torch.tensor(group['lr'], device=dev, dtype=FP32)
