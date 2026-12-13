"""Test CUDA-graphed opt+sV (eliminating ~75us/kernel CPU launch overhead),
TF32 z1 + IEEE kxk island stability, stacked L+R for square shapes, and in-place ordinary step."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('MKL_NUM_THREADS', '4')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('TORCHINDUCTOR_COMPILE_THREADS', '2')

import json, math, sys
from pathlib import Path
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
import bench_optimized_proc as bp
from refresh_study_common import eigh_basis, coordinate_matrix, residuals, highest

BF16, FP32 = torch.bfloat16, torch.float32
DATA_ROOT = Path('/workspace/data/turbosoap_refresh_study_20261120')
BETA_10 = 0.95 ** 10


def bench(fn, iters=25, warmup=5, mark_cg=False):
    for _ in range(warmup):
        if mark_cg:
            torch.compiler.cudagraph_mark_step_begin()
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        if mark_cg:
            torch.compiler.cudagraph_mark_step_begin()
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def procrustes_panel_tf32z1(cov, q, scores, k, compute_dtype, basis_dtype, qr_passes=2, qdwh_steps=4):
    """Same as procrustes_panel_opt, assuming TF32 is ON for z1 = C @ Q1 and calling
    sCholQR2 + QDWH4 + sym_s in IEEE FP32. (In compiled mode we split z1 vs IEEE core or run under highest.)"""
    order = scores.argsort(dim=-1, descending=True)
    q_ord = q.gather(-1, order.unsqueeze(-2).expand_as(q))
    q1 = q_ord[..., :k]
    q2 = q_ord[..., k:]
    q1_f = q1.float()
    z1 = torch.bmm(cov, q1_f) if cov.dtype == FP32 else bs.mm32(cov.to(compute_dtype), q1.to(compute_dtype))
    return order, q1_f, q2, z1


def procrustes_panel_core(order, q1_f, q2, z1, compute_dtype, basis_dtype, qr_passes=2, qdwh_steps=4):
    k = q1_f.shape[-1]
    u1, i_qr = bp.cholqr_shifted_opt(z1, passes=qr_passes)
    m_ov = torch.bmm(q1_f.transpose(-1, -2), u1)
    r_p, i_p = bp.polar_qdwh_opt(m_ov, steps=qdwh_steps, l0=1e-4)
    u1_c = u1.to(compute_dtype)
    q2_c = q2.to(compute_dtype)
    x_f = bs.mm32(q2_c.transpose(-1, -2), u1_c)
    s0 = torch.bmm(r_p.transpose(-1, -2), m_ov)
    sym_s = 0.5 * (s0 + s0.transpose(-1, -2))
    eye_k = torch.eye(k, device=q1_f.device, dtype=FP32)
    l_b, i_b = torch.linalg.cholesky_ex(eye_k + sym_s, upper=False, check_errors=False)
    w1_c = bp.trsm_chol_solve_right_lower(x_f, l_b).to(compute_dtype)
    p_c = (u1 + torch.bmm(q1_f, r_p)).to(compute_dtype)
    q2_new = torch.baddbmm(q2_c, p_c, w1_c.transpose(-1, -2), beta=1.0, alpha=-1.0).to(basis_dtype)
    q_new = torch.cat([u1.to(basis_dtype), q2_new], dim=-1)
    ok = ((i_qr | i_p | i_b) == 0) & torch.isfinite(q_new).flatten(1).all(1)
    d_tail_c = (1.0 - x_f.square().sum(dim=-1)).clamp_min(0.0).to(compute_dtype)
    fac = (order, m_ov.to(compute_dtype), r_p.to(compute_dtype), x_f.to(compute_dtype), w1_c, d_tail_c)
    return q_new, order, ok, fac


@torch.no_grad()
def check_tf32z1_stability():
    print("=== 1. Real-Snapshot Stability: TF32 z1 + IEEE (sCholQR2+QDWH4) (2,560 refreshes) ===")
    ref = json.loads((SCRATCH / 'step2_replay.json').read_text())['widths']
    res = {}
    line = ["  TF32-z1+2p4q:"]
    for d in [256, 512, 1024, 2048]:
        wdir = DATA_ROOT / f'd{d}'
        meta = json.loads((wdir / 'meta.json').read_text())
        ages = meta['snapshot_ages']
        groups = {}
        for f in meta['factors']:
            groups.setdefault(f['dim'], []).append(f['index'])
        rC_b, rC_a = [], []
        n_fail = n_tot = 0
        max_ph40 = 0.0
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
                    rc, _, _ = residuals(coordinate_matrix(c, q))
                    rC_b.extend(rc.cpu().tolist())
                if age % 50 == 0:
                    q, ord_q = bs.qr_basis(c, q, BF16)
                    vsum = vsum.gather(-1, ord_q)
                else:
                    # z1 in TF32 (cov cast to FP32, matmul precision='high'), IEEE FP32 core!
                    order, q1_f, q2, z1 = procrustes_panel_tf32z1(c.float(), q, vsum, k, BF16, BF16)
                    with highest():
                        q, ord_p, ok, _ = procrustes_panel_core(order, q1_f, q2, z1, BF16, BF16, qr_passes=2, qdwh_steps=4)
                    vsum = vsum.gather(-1, ord_p)
                    n_tot += ok.numel()
                    n_fail += int((~ok).sum().item())
                    if in_late and age % 50 == 40:
                        with highest():
                            qf2 = q.float()
                            fg = ((torch.bmm(qf2.transpose(-1, -2), qf2) - torch.eye(dim, device='cuda')).norm(dim=(-2, -1)) / math.sqrt(dim)).max().item()
                            max_ph40 = max(max_ph40, fg)
                if in_late:
                    rc, _, _ = residuals(coordinate_matrix(c, q))
                    rC_a.extend(rc.cpu().tolist())
                c_prev = c
        rC_int = 0.5 * (sum(rC_b) / len(rC_b) + sum(rC_a) / len(rC_a))
        rf = ref[f'd{d}']['proc_vsum_u1_k8']['rC_interval']
        res[f'd{d}'] = dict(fails=n_fail, total=n_tot, rC=rC_int, ref_rC=rf, g40=max_ph40)
        line.append(f"d{d}:f={n_fail}/{n_tot} rC={rC_int:.4f}({rf:.4f}) g40={max_ph40:.4f}")
    print(" | ".join(line), flush=True)
    return res


@torch.no_grad()
def bench_cudagraph_refresh():
    out = dict(single_matrix=[], event_109m={}, moe=[], ordinary_inplace={})
    print("\n=== 2a. Single-Matrix (b=1) opt+sV: Default vs CUDA-Graph vs Stacked-LR+CUDA-Graph ===")
    for n in [512, 1024, 2048, 4096, 8192]:
        b, k = 1, n // 8
        u, _ = torch.linalg.qr(torch.randn(b, n, n, device='cuda'))
        C = torch.bmm(u * torch.logspace(0, -3, n, device='cuda').view(1, 1, -1), u.transpose(-1, -2))
        Q = u.bfloat16().contiguous()
        M = torch.randn(b, n, n, device='cuda', dtype=BF16)
        V = torch.rand(b, n, n, device='cuda', dtype=BF16) + 0.01

        def ev_opt(C_in, Q_in, M_in, V_in):
            scL, scR = V_in.float().sum(-1), V_in.float().sum(-2)
            qLn, _, _, facL = bp.procrustes_panel_opt(C_in, Q_in, scL, k, BF16, BF16, qr_passes=2, qdwh_steps=4)
            qRn, _, _, facR = bp.procrustes_panel_opt(C_in, Q_in, scR, k, BF16, BF16, qr_passes=2, qdwh_steps=4)
            Mn = bp.transport_m_opt(M_in, facL, facR, BF16)
            Vn = bp.transport_v_structured_opt(V_in, facL, facR, BF16)
            return qLn, qRn, Mn, Vn

        def ev_opt_stacked_lr(C_in, Q_in, M_in, V_in):
            # Stack L and R along batch dim for square matrices -> 1 panel pass instead of 2!
            sc_both = torch.cat([V_in.float().sum(-1), V_in.float().sum(-2)], dim=0)
            C_both = torch.cat([C_in, C_in], dim=0)
            Q_both = torch.cat([Q_in, Q_in], dim=0)
            q_both, ord_b, _, fac_b = bp.procrustes_panel_opt(C_both, Q_both, sc_both, k, BF16, BF16, qr_passes=2, qdwh_steps=4)
            qLn, qRn = q_both[:b], q_both[b:]
            facL = tuple(t[:b] for t in fac_b)
            facR = tuple(t[b:] for t in fac_b)
            Mn = bp.transport_m_opt(M_in, facL, facR, BF16)
            Vn = bp.transport_v_structured_opt(V_in, facL, facR, BF16)
            return qLn, qRn, Mn, Vn

        def ev_warm(C_bf, Q_in, M_in):
            qLn = bs.warm_basis(C_bf, Q_in, BF16, BF16)
            qRn = bs.warm_basis(C_bf, Q_in, BF16, BF16)
            Mn = bs.transport_moment(M_in, Q_in, Q_in, qLn, qRn, BF16)
            return qLn, qRn, Mn

        c_def = torch.compile(ev_opt, fullgraph=True, dynamic=False)
        c_cg  = torch.compile(ev_opt, fullgraph=True, dynamic=False, mode='reduce-overhead')
        c_st  = torch.compile(ev_opt_stacked_lr, fullgraph=True, dynamic=False, mode='reduce-overhead')
        c_wcg = torch.compile(ev_warm, fullgraph=True, dynamic=False, mode='reduce-overhead')

        C_bf = C.bfloat16()
        iters = 10 if n >= 4096 else 30
        tw_cg = bench(lambda: c_wcg(C_bf, Q, M), iters=iters, mark_cg=True)
        with highest():
            t_def = bench(lambda: c_def(C, Q, M, V), iters=iters)
            t_cg  = bench(lambda: c_cg(C, Q, M, V), iters=iters, mark_cg=True)
            t_st  = bench(lambda: c_st(C, Q, M, V), iters=iters, mark_cg=True)
        print(f"  n={n:4d} b=1 | warm+CG={tw_cg:6.2f}ms | opt_def={t_def:5.2f}ms | opt+CG={t_cg:5.2f}ms | opt+stackLR+CG={t_st:5.2f}ms | "
              f"def/CG={t_def/t_cg:.2f}x def/stCG={t_def/t_st:.2f}x warmCG/stCG={tw_cg/t_st:.2f}x", flush=True)
        out['single_matrix'].append(dict(n=n, warm_cg_ms=tw_cg, opt_def_ms=t_def, opt_cg_ms=t_cg, opt_stack_cg_ms=t_st))

    print("\n=== 2b. 109M Full Refresh Event (4 shapes x b=12, FP32 C): Default vs CUDA-Graph (+stackLR on 768x768) ===")
    tot_wcg = tot_def = tot_cg = tot_nov_cg = 0.0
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

        def ev_opt(CL_i, CR_i, QL_i, QR_i, M_i, V_i):
            scL, scR = V_i.float().sum(-1), V_i.float().sum(-2)
            if m_d == n_d:
                qb, _, _, fb = bp.procrustes_panel_opt(
                    torch.cat([CL_i, CR_i], 0), torch.cat([QL_i, QR_i], 0),
                    torch.cat([scL, scR], 0), kL, BF16, BF16, qr_passes=2, qdwh_steps=4)
                qLn, qRn = qb[:b], qb[b:]
                facL = tuple(t[:b] for t in fb)
                facR = tuple(t[b:] for t in fb)
            else:
                qLn, _, _, facL = bp.procrustes_panel_opt(CL_i, QL_i, scL, kL, BF16, BF16, qr_passes=2, qdwh_steps=4)
                qRn, _, _, facR = bp.procrustes_panel_opt(CR_i, QR_i, scR, kR, BF16, BF16, qr_passes=2, qdwh_steps=4)
            Mn = bp.transport_m_opt(M_i, facL, facR, BF16)
            Vn = bp.transport_v_structured_opt(V_i, facL, facR, BF16)
            return qLn, qRn, Mn, Vn

        def ev_nov(CL_i, CR_i, QL_i, QR_i, M_i, V_i):
            scL, scR = V_i.float().sum(-1), V_i.float().sum(-2)
            if m_d == n_d:
                qb, ob, _, fb = bp.procrustes_panel_opt(
                    torch.cat([CL_i, CR_i], 0), torch.cat([QL_i, QR_i], 0),
                    torch.cat([scL, scR], 0), kL, BF16, BF16, qr_passes=2, qdwh_steps=4)
                qLn, qRn = qb[:b], qb[b:]
                oL, oR = ob[:b], ob[b:]
                facL = tuple(t[:b] for t in fb)
                facR = tuple(t[b:] for t in fb)
            else:
                qLn, oL, _, facL = bp.procrustes_panel_opt(CL_i, QL_i, scL, kL, BF16, BF16, qr_passes=2, qdwh_steps=4)
                qRn, oR, _, facR = bp.procrustes_panel_opt(CR_i, QR_i, scR, kR, BF16, BF16, qr_passes=2, qdwh_steps=4)
            Mn = bp.transport_m_opt(M_i, facL, facR, BF16)
            Vn = V_i.gather(-2, oL.unsqueeze(-1).expand_as(V_i)).gather(-1, oR.unsqueeze(-2).expand_as(V_i))
            return qLn, qRn, Mn, Vn

        def ev_wm(CL_b, CR_b, QL_i, QR_i, M_i):
            qLn = bs.warm_basis(CL_b, QL_i, BF16, BF16)
            qRn = bs.warm_basis(CR_b, QR_i, BF16, BF16)
            Mn = bs.transport_moment(M_i, QL_i, QR_i, qLn, qRn, BF16)
            return qLn, qRn, Mn

        c_def = torch.compile(ev_opt, fullgraph=True, dynamic=False)
        c_cg  = torch.compile(ev_opt, fullgraph=True, dynamic=False, mode='reduce-overhead')
        c_ncg = torch.compile(ev_nov, fullgraph=True, dynamic=False, mode='reduce-overhead')
        c_wcg = torch.compile(ev_wm, fullgraph=True, dynamic=False, mode='reduce-overhead')

        CL_b, CR_b = CL.bfloat16(), CR.bfloat16()
        tw = bench(lambda: c_wcg(CL_b, CR_b, QL, QR_m, M), iters=25, mark_cg=True)
        with highest():
            td = bench(lambda: c_def(CL, CR, QL, QR_m, M, V), iters=25)
            tc = bench(lambda: c_cg(CL, CR, QL, QR_m, M, V), iters=25, mark_cg=True)
            tn = bench(lambda: c_ncg(CL, CR, QL, QR_m, M, V), iters=25, mark_cg=True)
        tot_wcg += tw; tot_def += td; tot_cg += tc; tot_nov_cg += tn
        out['event_109m'][f'{m_d}x{n_d}'] = dict(warm_cg_ms=tw, opt_def_ms=td, opt_cg_ms=tc, opt_nov_cg_ms=tn)
        print(f"  {m_d:4d}x{n_d:4d}: warm+CG={tw:5.2f}ms | opt_def={td:5.2f}ms | opt+sV+CG={tc:5.2f}ms (noV+CG={tn:5.2f}ms)", flush=True)
    print(f"  TOTAL 109M: warm+CG={tot_wcg:5.2f}ms | opt_def={tot_def:5.2f}ms | opt+sV+CG={tot_cg:5.2f}ms (noV+CG={tot_nov_cg:5.2f}ms) | "
          f"def/CG={tot_def/tot_cg:.2f}x warmCG/optCG={tot_wcg/tot_cg:.2f}x", flush=True)
    out['event_109m']['TOTAL'] = dict(warm_cg_ms=tot_wcg, opt_def_ms=tot_def, opt_cg_ms=tot_cg, opt_nov_cg_ms=tot_nov_cg)

    print("\n=== 2c. MoE Batched: Default vs CUDA-Graph + Stacked-LR ===")
    for n, b in [(512, 64), (1024, 128), (2048, 64)]:
        k = n // 8
        u, _ = torch.linalg.qr(torch.randn(b, n, n, device='cuda'))
        C = torch.bmm(u * torch.logspace(0, -3, n, device='cuda').view(1, 1, -1), u.transpose(-1, -2))
        Q = u.bfloat16().contiguous()
        M = torch.randn(b, n, n, device='cuda', dtype=BF16)
        V = torch.rand(b, n, n, device='cuda', dtype=BF16) + 0.01

        def ev_st(C_i, Q_i, M_i, V_i):
            sc_both = torch.cat([V_i.float().sum(-1), V_i.float().sum(-2)], dim=0)
            q_both, _, _, fac_b = bp.procrustes_panel_opt(
                torch.cat([C_i, C_i], 0), torch.cat([Q_i, Q_i], 0), sc_both, k, BF16, BF16, qr_passes=2, qdwh_steps=4)
            qLn, qRn = q_both[:b], q_both[b:]
            facL = tuple(t[:b] for t in fac_b)
            facR = tuple(t[b:] for t in fac_b)
            Mn = bp.transport_m_opt(M_i, facL, facR, BF16)
            Vn = bp.transport_v_structured_opt(V_i, facL, facR, BF16)
            return qLn, qRn, Mn, Vn

        c_cg = torch.compile(ev_st, fullgraph=True, dynamic=False, mode='reduce-overhead')
        with highest():
            tc = bench(lambda: c_cg(C, Q, M, V), iters=12, mark_cg=True)
        print(f"  MoE n={n:4d} b={b:3d}: opt+sV+stackLR+CG={tc:6.2f}ms", flush=True)
        out['moe'].append(dict(n=n, b=b, opt_stack_cg_ms=tc))

    print("\n=== 2d. Ordinary Step (109M 4 shapes, FP32 C): Functional vs In-Place (default & CUDA-Graph) ===")
    def ordinary_inplace(p, g, m, v, cl_m, cr_m, ql, qr, age, lr):
        gb = g.to(BF16)
        projected = torch.bmm(torch.bmm(ql.transpose(-1, -2), gb), qr)
        mf = 0.95 * m.float() + 0.05 * projected.float()
        vf = 0.95 * v.float() + 0.05 * projected.float().square()
        u = (mf / (vf.sqrt() + 1e-8)).to(BF16)
        u = bs.mm32(torch.bmm(ql, u), qr.transpose(-1, -2))
        correction = torch.sqrt(1.0 - 0.95 ** age) / (1.0 - 0.95 ** age)
        p.sub_(u, alpha=lr * correction).mul_(1.0 - lr * 0.05)
        m.copy_(mf.to(BF16))
        v.copy_(vf.to(BF16))
        cl_m.mul_(0.95).add_(bs.mm32(gb, gb.transpose(-1, -2)), alpha=0.05)
        cr_m.mul_(0.95).add_(bs.mm32(gb.transpose(-1, -2), gb), alpha=0.05)

    tot_func = tot_inp = tot_inpcg = 0.0
    for m_d, n_d in [(2304, 768), (768, 768), (3072, 768), (768, 1536)]:
        b = 12
        p = torch.randn(b, m_d, n_d, device='cuda')
        g = torch.randn(b, m_d, n_d, device='cuda')
        m_s = torch.randn(b, m_d, n_d, device='cuda', dtype=BF16)
        v_s = torch.rand(b, m_d, n_d, device='cuda', dtype=BF16) + 0.01
        cl_s = torch.eye(m_d, device='cuda').expand(b, m_d, m_d).clone()
        cr_s = torch.eye(n_d, device='cuda').expand(b, n_d, n_d).clone()
        ql_s = torch.eye(m_d, device='cuda', dtype=BF16).expand(b, m_d, m_d).clone()
        qr_s = torch.eye(n_d, device='cuda', dtype=BF16).expand(b, n_d, n_d).clone()
        st_in = (m_s, v_s, cl_s, cr_s, ql_s, qr_s)
        age = torch.tensor(10.0, device='cuda')
        lr = torch.tensor(1.5e-3, device='cuda')
        cfg = dict(beta1=0.95, beta2=0.95, cov_beta=0.95, eps=1e-8, weight_decay=0.05,
                   event='ordinary', compute_dtype=BF16, basis_dtype=BF16, panel_frac=0.125, v_transport=False)
        f_func  = torch.compile(lambda p, g, s, a, l: cl.ext_matrix_step(p, g, s, a, l, **cfg), fullgraph=True, dynamic=False)
        f_inp   = torch.compile(ordinary_inplace, fullgraph=True, dynamic=False)
        f_inpcg = torch.compile(ordinary_inplace, fullgraph=True, dynamic=False, mode='reduce-overhead')
        tf = bench(lambda: f_func(p, g, st_in, age, lr), iters=30)
        ti = bench(lambda: f_inp(p, g, m_s, v_s, cl_s, cr_s, ql_s, qr_s, age, lr), iters=30)
        tc = bench(lambda: f_inpcg(p, g, m_s, v_s, cl_s, cr_s, ql_s, qr_s, age, lr), iters=30, mark_cg=True)
        tot_func += tf; tot_inp += ti; tot_inpcg += tc
        print(f"  {m_d:4d}x{n_d:4d}: functional={tf:.2f}ms | inplace={ti:.2f}ms | inplace+CG={tc:.2f}ms")
    print(f"  TOTAL 109M ordinary: functional={tot_func:.2f}ms | inplace={tot_inp:.2f}ms | inplace+CG={tot_inpcg:.2f}ms", flush=True)
    out['ordinary_inplace'] = dict(functional_ms=tot_func, inplace_ms=tot_inp, inplace_cg_ms=tot_inpcg)
    return out


if __name__ == '__main__':
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('high')
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    stab = check_tf32z1_stability()
    tim = bench_cudagraph_refresh()
    res = dict(tf32_z1_stability=stab, timings=tim)
    out_p = SCRATCH / 'bench_cudagraph_and_tf32z1.json'
    out_p.write_text(json.dumps(res, indent=2) + '\n')
    print(f"\nSAVED -> {out_p}", flush=True)
