"""Validate and benchmark optimized Procrustes head-panel refresh + O(mnk) structured V transport.

Checks:
  1. Real-snapshot stability across all 2,560 refreshes (d=256..2048, n up to 8192):
       - sCholQR3 + QDWH6 (baseline: 0/2560 fails)
       - sCholQR3 + QDWH5 (L0=1e-4)
       - sCholQR3 + QDWH4 (L0=1e-4)
       - sCholQR2 + QDWH5 (2-pass shifted CholQR + 5-step QDWH)
  2. Accuracy of O(mnk) structured V transport vs dense (T_L^2) V (T_R^2)^T:
       - Relative Frobenius diff, exact column-sum conservation, non-negativity, permutation limit.
  3. Toy-matrix wall-clock benchmarks (RTX 5090, under gpu-claim):
       - Single-matrix (b=1) full refresh event across n = 512, 1024, 2048, 4096, 8192:
           QR+vtrans vs warm vs proc_old(+dense vtrans) vs proc_opt(+struct vtrans)
       - 109M full refresh event (4 shapes x b=12) + ordinary_group default vs reduce-overhead (CUDA graphs)
       - MoE batched (n=512 b=64, n=1024 b=128, n=2048 b=64)
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('MKL_NUM_THREADS', '4')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('TORCHINDUCTOR_COMPILE_THREADS', '2')

import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch._dynamo

torch._dynamo.config.recompile_limit = 256
torch._dynamo.config.accumulated_recompile_limit = 4096

ROOT = Path('/workspace/TurboSOAP')
SCRATCH = Path('/root/.gemini/antigravity/brain/b6c0f11b-9a3d-449b-aa19-2101319e48da/scratch')
sys.path[:0] = [str(ROOT), str(ROOT / 'benchmarks'), str(SCRATCH)]

import bf16_soap as bs
import closed_loop_2k_screen as cl
from refresh_study_common import eigh_basis, coordinate_matrix, residuals, highest

BF16, FP32 = torch.bfloat16, torch.float32
DATA_ROOT = Path('/workspace/data/turbosoap_refresh_study_20261120')
BETA_10 = 0.95 ** 10


# -----------------------------------------------------------------------------
# Optimized primitives (zero redundant contiguous/transposes, batched TRSM,
# structured O(mnk) V transport)
# -----------------------------------------------------------------------------
def trsm_chol_solve_right_lower(b_mat: torch.Tensor, l_lower: torch.Tensor) -> torch.Tensor:
    """Solve X (L L^T) = B <=> X = B L^{-T} L^{-1} via two batched cuBLAS TRSM calls."""
    y = torch.linalg.solve_triangular(l_lower.transpose(-1, -2), b_mat, upper=True, left=False)
    return torch.linalg.solve_triangular(l_lower, y, upper=False, left=False)


def cholqr_shifted_opt(z: torch.Tensor, passes: int = 3):
    """Column-normalized Shifted Cholesky-QR (2 or 3 passes) in IEEE FP32, zero per-pass where-copies."""
    _, n, k = z.shape
    eye = torch.eye(k, device=z.device, dtype=FP32)
    u = z / z.norm(dim=-2, keepdim=True).clamp_min(1e-30)
    s1 = max(1e-5, 2.5e-7 * math.sqrt(n) * k)
    shifts = (s1, 0.0) if passes == 2 else (s1, 1e-6, 0.0)
    infos = torch.zeros(z.shape[0], device=z.device, dtype=torch.int32)
    for shift in shifts:
        g = torch.bmm(u.transpose(-1, -2), u)
        if shift > 0.0:
            g = g + (shift * eye)
        l_mat, info = torch.linalg.cholesky_ex(g, upper=False, check_errors=False)
        infos = infos | info
        u = torch.linalg.solve_triangular(l_mat.transpose(-1, -2), u, upper=True, left=False)
    return u, infos


def polar_qdwh_opt(m_ov: torch.Tensor, steps: int = 5, l0: float = 1e-4):
    """Cholesky-branch QDWH polar factor via batched TRSM, zero per-pass where-copies."""
    k = m_ov.shape[-1]
    eye = torch.eye(k, device=m_ov.device, dtype=FP32)
    x, ell = m_ov, l0
    infos = torch.zeros(m_ov.shape[0], device=m_ov.device, dtype=torch.int32)
    for _ in range(steps):
        dd = (4.0 * (1.0 - ell * ell) / (ell ** 4)) ** (1.0 / 3.0)
        sqd = math.sqrt(1.0 + dd)
        a = sqd + 0.5 * math.sqrt(8.0 - 4.0 * dd + 8.0 * (2.0 - ell * ell) / (ell * ell * sqd))
        b_c = (a - 1.0) ** 2 / 4.0
        c = a + b_c - 1.0
        ell = ell * (a + b_c * ell * ell) / (1.0 + c * ell * ell)
        g = eye + c * torch.bmm(x.transpose(-1, -2), x)
        l_mat, info = torch.linalg.cholesky_ex(g, upper=False, check_errors=False)
        infos = infos | info
        y = trsm_chol_solve_right_lower(x, l_mat)
        bc = b_c / c
        x = bc * x + (a - bc) * y
    return x, infos


def qr_basis_scholqr3(cov: torch.Tensor, q: torch.Tensor, basis_dtype, passes: int = 3):
    """Full-width batched Shifted Cholesky-QR3 drop-in for qr_basis (zero cuSOLVER geqrf!)."""
    c, old = cov.float(), q.float()
    z = torch.bmm(c, old)
    order = (old * z).sum(-2).argsort(dim=-1, descending=True)
    ordered = z.gather(-1, order.unsqueeze(-2).expand_as(z))
    u, infos = cholqr_shifted_opt(ordered, passes=passes)
    q_new = u.to(basis_dtype)
    ok = (infos == 0) & torch.isfinite(q_new).flatten(1).all(1)
    return q_new, order, ok


def procrustes_panel_opt(cov: torch.Tensor, q: torch.Tensor, scores: torch.Tensor,
                         k: int, compute_dtype, basis_dtype,
                         qr_passes: int = 3, qdwh_steps: int = 5):
    """Optimized top-k Procrustes head-panel refresh (no redundant contiguous copies, casts, or matmuls)."""
    order = scores.argsort(dim=-1, descending=True)
    q_ord = q.gather(-1, order.unsqueeze(-2).expand_as(q))
    q1 = q_ord[..., :k]
    q2 = q_ord[..., k:]

    q1_f = q1.float()
    if cov.dtype == FP32:
        z1 = torch.bmm(cov, q1_f)
    else:
        z1 = bs.mm32(cov.to(compute_dtype), q1.to(compute_dtype))

    u1, i_qr = cholqr_shifted_opt(z1, passes=qr_passes)
    m_ov = torch.bmm(q1_f.transpose(-1, -2), u1)
    r_p, i_p = polar_qdwh_opt(m_ov, steps=qdwh_steps, l0=1e-4)

    u1_c = u1.to(compute_dtype)
    q2_c = q2.to(compute_dtype)
    x_f = bs.mm32(q2_c.transpose(-1, -2), u1_c)

    # Single matmul for sym_s = 0.5 * (R_p^T M_ov + (R_p^T M_ov)^T)
    s0 = torch.bmm(r_p.transpose(-1, -2), m_ov)
    sym_s = 0.5 * (s0 + s0.transpose(-1, -2))
    eye_k = torch.eye(k, device=q.device, dtype=FP32)
    l_b, i_b = torch.linalg.cholesky_ex(eye_k + sym_s, upper=False, check_errors=False)
    w1_c = trsm_chol_solve_right_lower(x_f, l_b).to(compute_dtype)

    p_c = (u1 + torch.bmm(q1_f, r_p)).to(compute_dtype)
    q2_new = torch.baddbmm(q2_c, p_c, w1_c.transpose(-1, -2), beta=1.0, alpha=-1.0).to(basis_dtype)
    q_new = torch.cat([u1.to(basis_dtype), q2_new], dim=-1)
    ok = ((i_qr | i_p | i_b) == 0) & torch.isfinite(q_new).flatten(1).all(1)
    # Exact FP32 tail diagonal d_j = (1 - ||X_{j,:}||_2^2)_+ reused by doubly-stochastic V transport
    d_tail_c = (1.0 - x_f.square().sum(dim=-1)).clamp_min(0.0).to(compute_dtype)
    fac = (order, m_ov.to(compute_dtype), r_p.to(compute_dtype), x_f.to(compute_dtype), w1_c, d_tail_c)
    return q_new, order, ok, fac


def transport_m_opt(m: torch.Tensor, fac_l, fac_r, compute_dtype):
    """Direct O(mnk) two-sided M transport with ZERO full-matrix transpose/contiguous copies."""
    # Left: M <- T_L M_ord
    ord_l, m_ov_l, r_p_l, x_l, w1_l, _ = fac_l
    m_ord = m.gather(-2, ord_l.unsqueeze(-1).expand_as(m)).to(compute_dtype)
    kl = m_ov_l.shape[-1]
    m1, m2 = m_ord[:, :kl, :], m_ord[:, kl:, :]
    m1_n = torch.bmm(m_ov_l.transpose(-1, -2), m1) + torch.bmm(x_l.transpose(-1, -2), m2)
    tmp_l = m1_n + torch.bmm(r_p_l.transpose(-1, -2), m1)
    m2_n = torch.baddbmm(m2, w1_l, tmp_l, beta=1.0, alpha=-1.0)
    m_mid = torch.cat([m1_n, m2_n], dim=-2)

    # Right: M <- M_mid_ord T_R^T  (direct right-side contraction, NO transpose copies!)
    ord_r, m_ov_r, r_p_r, x_r, w1_r, _ = fac_r
    m_mid = m_mid.gather(-1, ord_r.unsqueeze(-2).expand_as(m_mid))
    kr = m_ov_r.shape[-1]
    r1, r2 = m_mid[:, :, :kr], m_mid[:, :, kr:]
    r1_n = torch.bmm(r1, m_ov_r) + torch.bmm(r2, x_r)
    tmp_r = r1_n + torch.bmm(r1, r_p_r)
    r2_n = torch.baddbmm(r2, tmp_r, w1_r.transpose(-1, -2), beta=1.0, alpha=-1.0)
    return torch.cat([r1_n, r2_n], dim=-1).to(m.dtype)


def transport_v_structured_opt(v: torch.Tensor, fac_l, fac_r, compute_dtype):
    """Exact O(mnk) doubly-stochastic V transport (ZERO n x n matmuls!).

    Algebraic identity: since M_ov = R_p S and W1 = X (I + S)^{-1},
      T21 = -W1 (M_ov^T + R_p^T) = -X (I+S)^{-1} (I+S) R_p^T = -X R_p^T  (exact!)
      => T21 T21^T = X X^T  => ||T21_{j,:}||_2^2 = ||X_{j,:}||_2^2!
    Therefore P = [[(M_ov^T)^2, (X^T)^2], [(X R_p^T)^2, diag(1 - ||X_{j,:}||_2^2)]]
    has BOTH exact row sums = 1.0 AND exact column sums = 1.0 (strictly doubly stochastic),
    matches dense T^2 identically on P11/P12/P21, and costs only O(mnk) = 0.5 n^3 vs 6 n^3!
    """
    # Left side: V <- P_L V_ord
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

    # Right side: V <- V_mid_ord P_R^T (direct right-side contraction, zero transposes!)
    ord_r, m_ov_r, r_p_r, x_r, _, d_tail_r = fac_r
    v_mid = v_mid.gather(-1, ord_r.unsqueeze(-2).expand_as(v_mid))
    kr = m_ov_r.shape[-1]
    p11_r = m_ov_r.square()                                    # (P11_r)^T = M_ov^2
    p12_r = x_r.square()                                       # (P12_r)^T = X^2
    p21_r_t = torch.bmm(r_p_r, x_r.transpose(-1, -2)).square() # (P21_r)^T = (R_p X^T)^2
    vr1, vr2 = v_mid[:, :, :kr], v_mid[:, :, kr:]
    vr1_n = torch.bmm(vr1, p11_r) + torch.bmm(vr2, p12_r)
    vr2_n = torch.bmm(vr1, p21_r_t) + vr2 * d_tail_r.unsqueeze(-2)
    return torch.cat([vr1_n, vr2_n], dim=-1).clamp_min(0.0).to(v.dtype)


# -----------------------------------------------------------------------------
# 1. Real-snapshot stability check: sCholQR2/3 x QDWH4/5/6 on d=256..2048
# -----------------------------------------------------------------------------
@torch.no_grad()
def run_snapshot_stability():
    print("=== 1. Real-Snapshot Stability (d=256..2048, 2,560 refreshes) ===")
    ref = json.loads((SCRATCH / 'step2_replay.json').read_text())['widths']
    configs = [
        ('sCholQR3+QDWH6', 3, 6),
        ('sCholQR3+QDWH5', 3, 5),
        ('sCholQR3+QDWH4', 3, 4),
        ('sCholQR2+QDWH5', 2, 5),
        ('sCholQR2+QDWH4', 2, 4),
    ]
    summary = {}
    for cname, qp, qs in configs:
        summary[cname] = {}
        line = [f"  {cname:15s}:"]
        for d in [256, 512, 1024, 2048]:
            wdir = DATA_ROOT / f'd{d}'
            meta = json.loads((wdir / 'meta.json').read_text())
            ages = meta['snapshot_ages']
            groups = {}
            for f in meta['factors']:
                groups.setdefault(f['dim'], []).append(f['index'])
            rC_b, rC_a, rCw_b, rCw_a = [], [], [], []
            n_fail = n_tot = 0
            max_ph40_full = 0.0
            for dim, idxs in sorted(groups.items()):
                k = max(8, dim // 8)
                q = vsum = c_prev = None
                for slot, age in enumerate(ages):
                    arrs = [np.load(wdir / f'f{i}_bf16.npy', mmap_mode='r')[slot] for i in idxs]
                    c = torch.from_numpy(np.stack(arrs).view(np.int16)).cuda().view(BF16)
                    if age == 0:
                        q = eigh_basis(c)
                        with highest():
                            vsum = coordinate_matrix(c, q).diagonal(dim1=-2, dim2=-1).float().clone()
                        c_prev = c
                        continue
                    with highest():
                        dc = c.float() - BETA_10 * c_prev.float()
                        qf = q.float()
                        vsum = (BETA_10 * vsum + (qf * torch.bmm(dc, qf)).sum(dim=-2)).clamp_min(0.0)
                    in_late = (age >= 500)
                    if in_late:
                        rc, rcw, _ = residuals(coordinate_matrix(c, q))
                        rC_b.extend(rc.cpu().tolist()); rCw_b.extend(rcw.cpu().tolist())
                    if age % 50 == 0:
                        q, ord_q = bs.qr_basis(c, q, BF16)
                        vsum = vsum.gather(-1, ord_q)
                    else:
                        with highest():
                            q, ord_p, ok, _ = procrustes_panel_opt(c, q, vsum, k, BF16, BF16, qr_passes=qp, qdwh_steps=qs)
                        vsum = vsum.gather(-1, ord_p)
                        n_tot += ok.numel()
                        n_fail += int((~ok).sum().item())
                        if in_late and age % 50 == 40:
                            with highest():
                                qf2 = q.float()
                                fg = ((torch.bmm(qf2.transpose(-1, -2), qf2) - torch.eye(dim, device='cuda')).norm(dim=(-2, -1)) / math.sqrt(dim)).max().item()
                                max_ph40_full = max(max_ph40_full, fg)
                    if in_late:
                        rc, rcw, _ = residuals(coordinate_matrix(c, q))
                        rC_a.extend(rc.cpu().tolist()); rCw_a.extend(rcw.cpu().tolist())
                    c_prev = c
            rC_int = 0.5 * (sum(rC_b) / len(rC_b) + sum(rC_a) / len(rC_a))
            rCw_int = 0.5 * (sum(rCw_b) / len(rCw_b) + sum(rCw_a) / len(rCw_a))
            rf = ref[f'd{d}']['proc_vsum_u1_k8']
            summary[cname][f'd{d}'] = dict(fails=n_fail, total=n_tot, rC=rC_int, ref_rC=rf['rC_interval'], rCw=rCw_int, ph40_full=max_ph40_full)
            line.append(f"d{d}:f={n_fail}/{n_tot} rC={rC_int:.4f}({rf['rC_interval']:.4f}) g40={max_ph40_full:.4f}")
        print(" | ".join(line), flush=True)

    # Also test full-width sCholQR3 as a drop-in replacement for cuSOLVER qr_basis on the QR50 reset steps!
    summary['full_sCholQR3_QR50'] = {}
    line_q = ["  full_sCholQR3  :"]
    for d in [256, 512, 1024, 2048]:
        wdir = DATA_ROOT / f'd{d}'
        meta = json.loads((wdir / 'meta.json').read_text())
        ages = meta['snapshot_ages']
        groups = {}
        for f in meta['factors']:
            groups.setdefault(f['dim'], []).append(f['index'])
        n_fail = n_tot = 0
        max_orth = 0.0
        max_rc_diff = 0.0
        for dim, idxs in sorted(groups.items()):
            q = None
            for slot, age in enumerate(ages):
                arrs = [np.load(wdir / f'f{i}_bf16.npy', mmap_mode='r')[slot] for i in idxs]
                c = torch.from_numpy(np.stack(arrs).view(np.int16)).cuda().view(BF16)
                if age == 0:
                    q = eigh_basis(c)
                    continue
                if age % 50 == 0:
                    q_ref, _ = bs.qr_basis(c, q, BF16)
                    with highest():
                        q_sc, _, ok = qr_basis_scholqr3(c, q, BF16, passes=3)
                        n_tot += ok.numel()
                        n_fail += int((~ok).sum().item())
                        if ok.any():
                            qf = q_sc[ok].float()
                            og = ((torch.bmm(qf.transpose(-1, -2), qf) - torch.eye(dim, device='cuda')).norm(dim=(-2, -1)) / math.sqrt(dim)).max().item()
                            max_orth = max(max_orth, og)
                            rc_ref, _, _ = residuals(coordinate_matrix(c[ok], q_ref[ok]))
                            rc_sc, _, _ = residuals(coordinate_matrix(c[ok], q_sc[ok]))
                            max_rc_diff = max(max_rc_diff, float((rc_sc - rc_ref).abs().max().item()))
                    q = torch.where(ok.view(-1, 1, 1), q_sc, q_ref)
        summary['full_sCholQR3_QR50'][f'd{d}'] = dict(fails=n_fail, total=n_tot, max_orth=max_orth, max_rc_diff=max_rc_diff)
        line_q.append(f"d{d}:f={n_fail}/{n_tot} g={max_orth:.4f} ΔrC={max_rc_diff:.4f}")
    print(" | ".join(line_q), flush=True)
    return summary


# -----------------------------------------------------------------------------
# 2. Accuracy parity of transport_m_opt & transport_v_structured_opt
# -----------------------------------------------------------------------------
@torch.no_grad()
def run_transport_parity():
    print("\n=== 2. Transport Parity & Conservation Check ===")
    torch.manual_seed(7)
    b, m, n = 4, 512, 256
    kl, kr = m // 8, n // 8
    uL, _ = torch.linalg.qr(torch.randn(b, m, m, device='cuda'))
    uR, _ = torch.linalg.qr(torch.randn(b, n, n, device='cuda'))
    cL = torch.bmm(uL * torch.logspace(0, -3, m, device='cuda').view(1, 1, -1), uL.transpose(-1, -2))
    cR = torch.bmm(uR * torch.logspace(0, -3, n, device='cuda').view(1, 1, -1), uR.transpose(-1, -2))
    # Perturb Q mildly (realistic 10-step drift!)
    aL = torch.randn(b, m, m, device='cuda') * (0.15 / math.sqrt(m)); aL = 0.5 * (aL - aL.transpose(-1, -2))
    aR = torch.randn(b, n, n, device='cuda') * (0.15 / math.sqrt(n)); aR = 0.5 * (aR - aR.transpose(-1, -2))
    qL = torch.bmm(uL, torch.matrix_exp(aL)).bfloat16()
    qR = torch.bmm(uR, torch.matrix_exp(aR)).bfloat16()
    M = torch.randn(b, m, n, device='cuda', dtype=BF16)
    V = torch.exp(torch.randn(b, m, n, device='cuda') * 2.0).bfloat16()  # heavy-tailed realistic V!
    scL, scR = V.float().sum(-1), V.float().sum(-2)

    with highest():
        qLn, _, okL, facL = procrustes_panel_opt(cL, qL, scL, kl, BF16, BF16, qr_passes=3, qdwh_steps=5)
        qRn, _, okR, facR = procrustes_panel_opt(cR, qR, scR, kr, BF16, BF16, qr_passes=3, qdwh_steps=5)
    assert bool(okL.all()) and bool(okR.all())

    M_opt = transport_m_opt(M, facL, facR, BF16)
    M_ref = bs.transport_moment(M, qL, qR, qLn, qRn, BF16)
    m_rel = float((M_opt.float() - M_ref.float()).norm() / M_ref.float().norm())

    V_struct = transport_v_structured_opt(V, facL, facR, BF16)
    V_dense = cl.transport_variance_doubly_stochastic(V, qL, qR, qLn, qRn, BF16)
    V_ones = transport_v_structured_opt(torch.ones_like(V), facL, facR, BF16)
    row_sum_err = float((V_ones.float() - 1.0).abs().max())
    v_rel = float((V_struct.float() - V_dense.float()).norm() / V_dense.float().norm())
    v_head_rel = float((V_struct[:, :kl, :kr].float() - V_dense[:, :kl, :kr].float()).norm() / V_dense[:, :kl, :kr].float().norm())
    e_in = float(V.float().sum())
    e_st = float(V_struct.float().sum())
    e_dn = float(V_dense.float().sum())
    print(f"  M_opt vs dense rel_err = {m_rel:.4f}")
    print(f"  V_struct vs V_dense: full_rel={v_rel:.4f}, head_rel={v_head_rel:.4f}, min_val={float(V_struct.min()):.2e}, "
          f"ones_max_err={row_sum_err:.4f}, energy(struct/in)={e_st/e_in:.5f}, energy(dense/in)={e_dn/e_in:.5f}", flush=True)
    return dict(m_rel=m_rel, v_full_rel=v_rel, v_head_rel=v_head_rel, ones_max_err=row_sum_err,
                energy_struct=e_st / e_in, energy_dense=e_dn / e_in)


# -----------------------------------------------------------------------------
# 3. Wall-clock toy benchmarks (b=1 single matrix, 109M full event, MoE, CUDA graphs)
# -----------------------------------------------------------------------------
def bench(fn, iters=20, warmup=5):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


@torch.no_grad()
def run_toy_benchmarks(qr_passes: int, qdwh_steps: int):
    print(f"\n=== 3a. Single-Matrix (b=1) Full Refresh Event (Basis + M + V transport), opt=({qr_passes}p,{qdwh_steps}q) ===")
    out = dict(single_matrix=[], event_109m={}, moe=[], ordinary_cudagraph={})

    for n in [512, 1024, 2048, 4096, 8192]:
        b = 1
        k = n // 8
        u, _ = torch.linalg.qr(torch.randn(b, n, n, device='cuda'))
        C = torch.bmm(u * torch.logspace(0, -3, n, device='cuda').view(1, 1, -1), u.transpose(-1, -2))  # FP32 C!
        C_bf = C.bfloat16()
        Q = u.bfloat16().contiguous()
        M = torch.randn(b, n, n, device='cuda', dtype=BF16)
        V = torch.rand(b, n, n, device='cuda', dtype=BF16) + 0.01

        def ev_qr_vtrans():
            qLn, _ = bs.qr_basis(C, Q, BF16)
            qRn, _ = bs.qr_basis(C, Q, BF16)
            Mn = bs.transport_moment(M, Q, Q, qLn, qRn, BF16)
            Vn = cl.transport_variance_doubly_stochastic(V, Q, Q, qLn, qRn, BF16)
            return qLn, qRn, Mn, Vn

        def ev_warm():
            qLn = bs.warm_basis(C_bf, Q, BF16, BF16)
            qRn = bs.warm_basis(C_bf, Q, BF16, BF16)
            Mn = bs.transport_moment(M, Q, Q, qLn, qRn, BF16)
            return qLn, qRn, Mn

        def ev_proc_old_denseV():
            scL, scR = V.float().sum(-1), V.float().sum(-2)
            qLn, _, _, facL = cl.procrustes_panel_basis(C, Q, scL, k, BF16, BF16)
            qRn, _, _, facR = cl.procrustes_panel_basis(C, Q, scR, k, BF16, BF16)
            Mn = cl.transport_right_procrustes(cl.transport_left_procrustes(M, facL, BF16), facR, BF16, BF16)
            Vn = cl.transport_variance_doubly_stochastic(V, Q, Q, qLn, qRn, BF16)
            return qLn, qRn, Mn, Vn

        def ev_proc_opt_structV():
            scL, scR = V.float().sum(-1), V.float().sum(-2)
            qLn, _, _, facL = procrustes_panel_opt(C, Q, scL, k, BF16, BF16, qr_passes=qr_passes, qdwh_steps=qdwh_steps)
            qRn, _, _, facR = procrustes_panel_opt(C, Q, scR, k, BF16, BF16, qr_passes=qr_passes, qdwh_steps=qdwh_steps)
            Mn = transport_m_opt(M, facL, facR, BF16)
            Vn = transport_v_structured_opt(V, facL, facR, BF16)
            return qLn, qRn, Mn, Vn

        def ev_proc_opt_noV():
            scL, scR = V.float().sum(-1), V.float().sum(-2)
            qLn, oL, _, facL = procrustes_panel_opt(C, Q, scL, k, BF16, BF16, qr_passes=qr_passes, qdwh_steps=qdwh_steps)
            qRn, oR, _, facR = procrustes_panel_opt(C, Q, scR, k, BF16, BF16, qr_passes=qr_passes, qdwh_steps=qdwh_steps)
            Mn = transport_m_opt(M, facL, facR, BF16)
            Vn = V.gather(-2, oL.unsqueeze(-1).expand_as(V)).gather(-1, oR.unsqueeze(-2).expand_as(V))
            return qLn, qRn, Mn, Vn

        def ev_scholqr_vtrans():
            qLn, _, _ = qr_basis_scholqr3(C, Q, BF16, passes=3)
            qRn, _, _ = qr_basis_scholqr3(C, Q, BF16, passes=3)
            Mn = bs.transport_moment(M, Q, Q, qLn, qRn, BF16)
            Vn = cl.transport_variance_doubly_stochastic(V, Q, Q, qLn, qRn, BF16)
            return qLn, qRn, Mn, Vn

        c_scqr = torch.compile(ev_scholqr_vtrans, fullgraph=True, dynamic=False)
        c_warm = torch.compile(ev_warm, fullgraph=True, dynamic=False, options={'emulate_precision_casts': True})
        c_old  = torch.compile(ev_proc_old_denseV, fullgraph=True, dynamic=False, options={'emulate_precision_casts': True})
        c_opt  = torch.compile(ev_proc_opt_structV, fullgraph=True, dynamic=False)
        c_nov  = torch.compile(ev_proc_opt_noV, fullgraph=True, dynamic=False)

        iters = 8 if n >= 4096 else 25
        t_qr = bench(ev_qr_vtrans, iters=max(3, iters // 2), warmup=2)
        t_warm = bench(c_warm, iters=iters)
        with highest():
            t_scqr = bench(c_scqr, iters=iters)
            t_old = bench(c_old, iters=iters)
            t_opt = bench(c_opt, iters=iters)
            t_nov = bench(c_nov, iters=iters)
        print(f"  n={n:4d} b=1 (k={k:4d}) | QR+dV={t_qr:6.2f}ms | sCQR3+dV={t_scqr:6.2f}ms | warm={t_warm:6.2f}ms | old+dV={t_old:6.2f}ms | opt+sV={t_opt:5.2f}ms (noV={t_nov:5.2f}ms) | "
              f"QR/opt={t_qr/t_opt:5.1f}x QR/sCQR3={t_qr/t_scqr:4.1f}x old/opt={t_old/t_opt:4.2f}x", flush=True)
        out['single_matrix'].append(dict(n=n, k=k, qr_ms=t_qr, scholqr3_ms=t_scqr, warm_ms=t_warm,
                                         old_denseV_ms=t_old, opt_structV_ms=t_opt, opt_noV_ms=t_nov))

    print("\n=== 3b. 109M Full Refresh Event (4 stacked shapes x b=12, FP32 C) ===")
    tot = dict(qr=0.0, scqr3=0.0, warm=0.0, old_dV=0.0, opt_sV=0.0, opt_noV=0.0)
    for m_d, n_d in [(2304, 768), (768, 768), (3072, 768), (768, 1536)]:
        b = 12
        kL, kR = m_d // 8, n_d // 8
        uL, _ = torch.linalg.qr(torch.randn(b, m_d, m_d, device='cuda'))
        uR, _ = torch.linalg.qr(torch.randn(b, n_d, n_d, device='cuda'))
        CL = torch.bmm(uL * torch.logspace(0, -3, m_d, device='cuda').view(1, 1, -1), uL.transpose(-1, -2))
        CR = torch.bmm(uR * torch.logspace(0, -3, n_d, device='cuda').view(1, 1, -1), uR.transpose(-1, -2))
        QL, QR_m = uL.bfloat16().contiguous(), uR.bfloat16().contiguous()
        M = torch.randn(b, m_d, n_d, device='cuda', dtype=BF16)
        V = torch.rand(b, m_d, n_d, device='cuda', dtype=BF16) + 0.01

        def ev_qr():
            qLn, _ = bs.qr_basis(CL, QL, BF16)
            qRn, _ = bs.qr_basis(CR, QR_m, BF16)
            Mn = bs.transport_moment(M, QL, QR_m, qLn, qRn, BF16)
            Vn = cl.transport_variance_doubly_stochastic(V, QL, QR_m, qLn, qRn, BF16)
            return qLn, qRn, Mn, Vn

        def ev_scqr():
            qLn, _, _ = qr_basis_scholqr3(CL, QL, BF16, passes=3)
            qRn, _, _ = qr_basis_scholqr3(CR, QR_m, BF16, passes=3)
            Mn = bs.transport_moment(M, QL, QR_m, qLn, qRn, BF16)
            Vn = cl.transport_variance_doubly_stochastic(V, QL, QR_m, qLn, qRn, BF16)
            return qLn, qRn, Mn, Vn

        def ev_wm():
            qLn = bs.warm_basis(CL.bfloat16(), QL, BF16, BF16)
            qRn = bs.warm_basis(CR.bfloat16(), QR_m, BF16, BF16)
            Mn = bs.transport_moment(M, QL, QR_m, qLn, qRn, BF16)
            return qLn, qRn, Mn

        def ev_old():
            scL, scR = V.float().sum(-1), V.float().sum(-2)
            qLn, _, _, facL = cl.procrustes_panel_basis(CL, QL, scL, kL, BF16, BF16)
            qRn, _, _, facR = cl.procrustes_panel_basis(CR, QR_m, scR, kR, BF16, BF16)
            Mn = cl.transport_right_procrustes(cl.transport_left_procrustes(M, facL, BF16), facR, BF16, BF16)
            Vn = cl.transport_variance_doubly_stochastic(V, QL, QR_m, qLn, qRn, BF16)
            return qLn, qRn, Mn, Vn

        def ev_opt():
            scL, scR = V.float().sum(-1), V.float().sum(-2)
            qLn, _, _, facL = procrustes_panel_opt(CL, QL, scL, kL, BF16, BF16, qr_passes=qr_passes, qdwh_steps=qdwh_steps)
            qRn, _, _, facR = procrustes_panel_opt(CR, QR_m, scR, kR, BF16, BF16, qr_passes=qr_passes, qdwh_steps=qdwh_steps)
            Mn = transport_m_opt(M, facL, facR, BF16)
            Vn = transport_v_structured_opt(V, facL, facR, BF16)
            return qLn, qRn, Mn, Vn

        def ev_nov():
            scL, scR = V.float().sum(-1), V.float().sum(-2)
            qLn, oL, _, facL = procrustes_panel_opt(CL, QL, scL, kL, BF16, BF16, qr_passes=qr_passes, qdwh_steps=qdwh_steps)
            qRn, oR, _, facR = procrustes_panel_opt(CR, QR_m, scR, kR, BF16, BF16, qr_passes=qr_passes, qdwh_steps=qdwh_steps)
            Mn = transport_m_opt(M, facL, facR, BF16)
            Vn = V.gather(-2, oL.unsqueeze(-1).expand_as(V)).gather(-1, oR.unsqueeze(-2).expand_as(V))
            return qLn, qRn, Mn, Vn

        c_sc  = torch.compile(ev_scqr, fullgraph=True, dynamic=False)
        c_wm  = torch.compile(ev_wm, fullgraph=True, dynamic=False, options={'emulate_precision_casts': True})
        c_old = torch.compile(ev_old, fullgraph=True, dynamic=False, options={'emulate_precision_casts': True})
        c_opt = torch.compile(ev_opt, fullgraph=True, dynamic=False)
        c_nov = torch.compile(ev_nov, fullgraph=True, dynamic=False)

        tq = bench(ev_qr, iters=5, warmup=2)
        tw = bench(c_wm, iters=20)
        with highest():
            ts = bench(c_sc, iters=20)
            to = bench(c_old, iters=20)
            tn = bench(c_opt, iters=20)
            tv = bench(c_nov, iters=20)
        tot['qr'] += tq; tot['scqr3'] += ts; tot['warm'] += tw; tot['old_dV'] += to; tot['opt_sV'] += tn; tot['opt_noV'] += tv
        out['event_109m'][f'{m_d}x{n_d}'] = dict(qr_ms=tq, scholqr3_ms=ts, warm_ms=tw, old_dV_ms=to, opt_sV_ms=tn, opt_noV_ms=tv)
        print(f"  {m_d:4d}x{n_d:4d}: QR+dV={tq:6.2f}ms | sCQR3+dV={ts:5.2f}ms | warm={tw:5.2f}ms | old+dV={to:5.2f}ms | opt+sV={tn:5.2f}ms (noV={tv:5.2f}ms)", flush=True)
    print(f"  TOTAL 109M: QR+dV={tot['qr']:6.2f}ms | sCQR3+dV={tot['scqr3']:5.2f}ms | warm={tot['warm']:5.2f}ms | old+dV={tot['old_dV']:5.2f}ms | opt+sV={tot['opt_sV']:5.2f}ms (noV={tot['opt_noV']:5.2f}ms) | "
          f"QR/opt={tot['qr']/tot['opt_sV']:.1f}x QR/sCQR3={tot['qr']/tot['scqr3']:.1f}x old/opt={tot['old_dV']/tot['opt_sV']:.2f}x", flush=True)
    out['event_109m']['TOTAL'] = tot

    print("\n=== 3c. MoE Batched Full Refresh Event (Basis + M + V) ===")
    for n, b in [(512, 64), (1024, 128), (2048, 64)]:
        k = n // 8
        u, _ = torch.linalg.qr(torch.randn(b, n, n, device='cuda'))
        C = torch.bmm(u * torch.logspace(0, -3, n, device='cuda').view(1, 1, -1), u.transpose(-1, -2))
        Q = u.bfloat16().contiguous()
        M = torch.randn(b, n, n, device='cuda', dtype=BF16)
        V = torch.rand(b, n, n, device='cuda', dtype=BF16) + 0.01

        def ev_qr_m():
            qLn, _ = bs.qr_basis(C, Q, BF16)
            qRn, _ = bs.qr_basis(C, Q, BF16)
            Mn = bs.transport_moment(M, Q, Q, qLn, qRn, BF16)
            Vn = cl.transport_variance_doubly_stochastic(V, Q, Q, qLn, qRn, BF16)
            return qLn, qRn, Mn, Vn

        def ev_scqr_m():
            qLn, _, _ = qr_basis_scholqr3(C, Q, BF16, passes=3)
            qRn, _, _ = qr_basis_scholqr3(C, Q, BF16, passes=3)
            Mn = bs.transport_moment(M, Q, Q, qLn, qRn, BF16)
            Vn = cl.transport_variance_doubly_stochastic(V, Q, Q, qLn, qRn, BF16)
            return qLn, qRn, Mn, Vn

        def ev_wm_m():
            qLn = bs.warm_basis(C.bfloat16(), Q, BF16, BF16)
            qRn = bs.warm_basis(C.bfloat16(), Q, BF16, BF16)
            Mn = bs.transport_moment(M, Q, Q, qLn, qRn, BF16)
            return qLn, qRn, Mn

        def ev_opt_m():
            scL, scR = V.float().sum(-1), V.float().sum(-2)
            qLn, _, _, facL = procrustes_panel_opt(C, Q, scL, k, BF16, BF16, qr_passes=qr_passes, qdwh_steps=qdwh_steps)
            qRn, _, _, facR = procrustes_panel_opt(C, Q, scR, k, BF16, BF16, qr_passes=qr_passes, qdwh_steps=qdwh_steps)
            Mn = transport_m_opt(M, facL, facR, BF16)
            Vn = transport_v_structured_opt(V, facL, facR, BF16)
            return qLn, qRn, Mn, Vn

        c_sc_m = torch.compile(ev_scqr_m, fullgraph=True, dynamic=False)
        c_wm_m = torch.compile(ev_wm_m, fullgraph=True, dynamic=False, options={'emulate_precision_casts': True})
        c_opt_m = torch.compile(ev_opt_m, fullgraph=True, dynamic=False)
        tq = bench(ev_qr_m, iters=3, warmup=1)
        tw = bench(c_wm_m, iters=10)
        with highest():
            ts = bench(c_sc_m, iters=10)
            tn = bench(c_opt_m, iters=10)
        print(f"  MoE n={n:4d} b={b:3d}: QR+dV={tq:7.2f}ms | sCQR3+dV={ts:6.2f}ms | warm={tw:6.2f}ms | opt+sV={tn:6.2f}ms | QR/opt={tq/tn:5.1f}x QR/sCQR3={tq/ts:4.1f}x warm/opt={tw/tn:4.2f}x", flush=True)
        out['moe'].append(dict(n=n, b=b, qr_ms=tq, scholqr3_ms=ts, warm_ms=tw, opt_sV_ms=tn))

    print("\n=== 3d. Ordinary Step (109M 4 shapes, FP32 C): compile options & fused baddbmm C-EMA ===")
    def ordinary_fused_c(p, g, state, age, lr, *, beta1, beta2, cov_beta, eps, weight_decay):
        m, v, cl_m, cr_m, ql, qr = state
        gb = g.to(BF16)
        projected = torch.bmm(torch.bmm(ql.transpose(-1, -2), gb), qr)
        mf = beta1 * m.float() + (1.0 - beta1) * projected.float()
        vf = beta2 * v.float() + (1.0 - beta2) * projected.float().square()
        u = (mf / (vf.sqrt() + eps)).to(BF16)
        u = bs.mm32(torch.bmm(ql, u), qr.transpose(-1, -2))
        correction = torch.sqrt(1.0 - beta2 ** age) / (1.0 - beta1 ** age)
        new_p = (p - lr * correction * u) * (1.0 - lr * weight_decay)
        # Single-GEMM fused FP32/TF32 covariance EMA: eliminates 453 MB intermediate `product` buffer!
        new_cl = torch.baddbmm(cl_m, g, g.transpose(-1, -2), beta=cov_beta, alpha=1.0 - cov_beta)
        new_cr = torch.baddbmm(cr_m, g.transpose(-1, -2), g, beta=cov_beta, alpha=1.0 - cov_beta)
        return new_p, (mf.to(m.dtype), vf.to(v.dtype), new_cl, new_cr, ql, qr)

    tot_def = tot_noem = tot_badd = tot_cg = 0.0
    for m_d, n_d in [(2304, 768), (768, 768), (3072, 768), (768, 1536)]:
        b = 12
        p = torch.randn(b, m_d, n_d, device='cuda')
        g = torch.randn(b, m_d, n_d, device='cuda')
        st_in = (
            torch.randn(b, m_d, n_d, device='cuda', dtype=BF16),
            torch.rand(b, m_d, n_d, device='cuda', dtype=BF16) + 0.01,
            torch.eye(m_d, device='cuda').expand(b, m_d, m_d).clone(),
            torch.eye(n_d, device='cuda').expand(b, n_d, n_d).clone(),
            torch.eye(m_d, device='cuda', dtype=BF16).expand(b, m_d, m_d).clone(),
            torch.eye(n_d, device='cuda', dtype=BF16).expand(b, n_d, n_d).clone(),
        )
        age = torch.tensor(10.0, device='cuda')
        lr = torch.tensor(1.5e-3, device='cuda')
        cfg = dict(beta1=0.95, beta2=0.95, cov_beta=0.95, eps=1e-8, weight_decay=0.05,
                   event='ordinary', compute_dtype=BF16, basis_dtype=BF16, panel_frac=0.125, v_transport=False)
        cfg_f = dict(beta1=0.95, beta2=0.95, cov_beta=0.95, eps=1e-8, weight_decay=0.05)
        f_def  = torch.compile(lambda p, g, s, a, l: cl.ext_matrix_step(p, g, s, a, l, **cfg),
                               fullgraph=True, dynamic=False, options={'emulate_precision_casts': True})
        f_noem = torch.compile(lambda p, g, s, a, l: cl.ext_matrix_step(p, g, s, a, l, **cfg),
                               fullgraph=True, dynamic=False)
        f_badd = torch.compile(lambda p, g, s, a, l: ordinary_fused_c(p, g, s, a, l, **cfg_f),
                               fullgraph=True, dynamic=False)
        f_cg   = torch.compile(lambda p, g, s, a, l: ordinary_fused_c(p, g, s, a, l, **cfg_f),
                               fullgraph=True, dynamic=False, mode='reduce-overhead')
        td = bench(lambda: f_def(p, g, st_in, age, lr), iters=30)
        te = bench(lambda: f_noem(p, g, st_in, age, lr), iters=30)
        tb = bench(lambda: f_badd(p, g, st_in, age, lr), iters=30)
        try:
            def run_cg():
                torch.compiler.cudagraph_mark_step_begin()
                return f_cg(p, g, st_in, age, lr)
            tc = bench(run_cg, iters=30)
        except Exception as exc:
            print(f"    (reduce-overhead error on {m_d}x{n_d}: {exc})")
            tc = float('nan')
        tot_def += td; tot_noem += te; tot_badd += tb; tot_cg += tc
        print(f"  {m_d:4d}x{n_d:4d}: def(emul)={td:.2f}ms | no_emul={te:.2f}ms | baddbmm_C={tb:.2f}ms | baddbmm+CG={tc:.2f}ms")
    print(f"  TOTAL 109M ordinary: def={tot_def:.2f}ms | no_emul={tot_noem:.2f}ms | baddbmm_C={tot_badd:.2f}ms | baddbmm+CG={tot_cg:.2f}ms", flush=True)
    out['ordinary_cudagraph'] = dict(default_ms=tot_def, no_emulate_ms=tot_noem, baddbmm_c_ms=tot_badd, baddbmm_cg_ms=tot_cg)
    return out


if __name__ == '__main__':
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('high')
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False

    stab = run_snapshot_stability()
    par = run_transport_parity()

    # Pick fastest zero-failure (qr_passes, qdwh_steps) from snapshot stability
    best_qp, best_qs = 3, 6
    for cname, qp, qs in [('sCholQR2+QDWH4', 2, 4), ('sCholQR2+QDWH5', 2, 5), ('sCholQR3+QDWH4', 3, 4), ('sCholQR3+QDWH5', 3, 5), ('sCholQR3+QDWH6', 3, 6)]:
        tot_f = sum(stab[cname][f'd{d}']['fails'] for d in [256, 512, 1024, 2048])
        max_dr = max(abs(stab[cname][f'd{d}']['rC'] - stab[cname][f'd{d}']['ref_rC']) for d in [256, 512, 1024, 2048])
        if tot_f == 0 and max_dr < 0.002:
            best_qp, best_qs = qp, qs
            print(f"\n>>> Selected fastest zero-failure config for timing: {cname} (max |ΔrC|={max_dr:.4f})")
            break

    tim = run_toy_benchmarks(best_qp, best_qs)
    res = dict(stability=stab, parity=par, chosen=(best_qp, best_qs), timings=tim)
    out_p = SCRATCH / 'bench_optimized_proc.json'
    out_p.write_text(json.dumps(res, indent=2) + '\n')
    print(f"\nSAVED -> {out_p}", flush=True)
