"""Micro-profile per-op cost inside procrustes_panel_opt & test pure-GEMM replacements."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import math, sys, time
from pathlib import Path
import torch

ROOT = Path('/workspace/TurboSOAP')
SCRATCH = Path('/root/.gemini/antigravity/brain/b6c0f11b-9a3d-449b-aa19-2101319e48da/scratch')
sys.path[:0] = [str(ROOT), str(ROOT / 'benchmarks'), str(SCRATCH)]

from refresh_study_common import highest
import bench_optimized_proc as bp

BF16, FP32 = torch.bfloat16, torch.float32


def bench(fn, iters=30, warmup=5):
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
def main():
    torch.set_float32_matmul_precision('high')
    for det in [True, False]:
        torch.use_deterministic_algorithms(det)
        print(f"\n=== Per-op breakdown (deterministic={det}) ===")
        for b, n, k in [(1, 512, 64), (12, 768, 96), (12, 3072, 384), (1, 4096, 512), (1, 8192, 1024)]:
            g = torch.randn(b, k, k, device='cuda', dtype=FP32)
            spd = torch.bmm(g.transpose(-1, -2), g) + k * torch.eye(k, device='cuda', dtype=FP32)
            z = torch.randn(b, n, k, device='cuda', dtype=FP32)
            l_mat, _ = torch.linalg.cholesky_ex(spd, upper=False, check_errors=False)
            c_mat = torch.randn(b, n, n, device='cuda', dtype=FP32)
            q1 = torch.randn(b, n, k, device='cuda', dtype=FP32)
            q2 = torch.randn(b, n, n - k, device='cuda', dtype=BF16)
            u1c = torch.randn(b, n, k, device='cuda', dtype=BF16)

            with highest():
                t_chol = bench(lambda: torch.linalg.cholesky_ex(spd, upper=False, check_errors=False))
                t_trsm_k = bench(lambda: torch.linalg.solve_triangular(l_mat, g, upper=False, left=False))
                t_trsm_n = bench(lambda: torch.linalg.solve_triangular(l_mat.transpose(-1, -2), z, upper=True, left=False))
                t_bmm_kk = bench(lambda: torch.bmm(g, g))
                t_bmm_nk = bench(lambda: torch.bmm(z.transpose(-1, -2), z))
                t_z1_ieee = bench(lambda: torch.bmm(c_mat, q1))
            t_z1_tf32 = bench(lambda: torch.bmm(c_mat, q1))
            t_x_bf16 = bench(lambda: torch.bmm(q2.transpose(-1, -2), u1c, out_dtype=FP32))

            print(f"  b={b:2d} n={n:4d} k={k:4d} | chol={t_chol:.3f}ms | trsm(k)={t_trsm_k:.3f}ms | trsm(n)={t_trsm_n:.3f}ms | "
                  f"bmm(k,k)={t_bmm_kk:.3f}ms | bmm(n,k)={t_bmm_nk:.3f}ms | z1(ieee)={t_z1_ieee:.3f}ms z1(tf32)={t_z1_tf32:.3f}ms | x(bf16)={t_x_bf16:.3f}ms", flush=True)

    # Also test: does cholesky_ex work batched across stacked [L, R] or is cusolver potrf simply slow per call?
    # And check pure-GEMM Cholesky-free polar (IEEE FP32 Polar Express / Newton-Schulz) + Schulz inverse for (I+S)^{-1}!
    torch.use_deterministic_algorithms(True)
    print("\n=== Test: Compiled vs Eager cholesky_ex / QDWH4 vs Pure-GEMM Polar (10-step IEEE FP32) ===")
    for b, k in [(1, 64), (12, 96), (12, 384), (1, 512), (1, 1024)]:
        m_ov = torch.randn(b, k, k, device='cuda', dtype=FP32) / math.sqrt(k)

        def qdwh4(x):
            return bp.polar_qdwh_opt(x, steps=4, l0=1e-4)[0]

        def ns_polar_10(x):
            # 10-step cubic/quintic pure-GEMM polar iteration (timing proxy for Polar Express / optimal deg-3/5)
            # First normalize by Frobenius norm (cheap upper bound on ||X||_2) -> actually M_ov already has ||M_ov||_2 <= 1!
            y = x
            for _ in range(10):
                a = torch.bmm(y.transpose(-1, -2), y)
                y = 1.5 * y - 0.5 * torch.bmm(y, a)
            return y

        def schulz_inv_4(a):
            # Exact (I+S)^{-1} for eigenvalues in [1, 2]
            eye = torch.eye(k, device=a.device, dtype=FP32)
            y = (2.0 / 3.0) * eye.expand(b, k, k)
            for _ in range(4):
                y = torch.bmm(y, 2.0 * eye - torch.bmm(a, y))
            return y

        c_qdwh = torch.compile(qdwh4, fullgraph=True, dynamic=False)
        c_ns10 = torch.compile(ns_polar_10, fullgraph=True, dynamic=False)
        c_inv4 = torch.compile(schulz_inv_4, fullgraph=True, dynamic=False)
        spd = torch.bmm(m_ov.transpose(-1, -2), m_ov) + torch.eye(k, device='cuda', dtype=FP32)
        with highest():
            tq = bench(lambda: c_qdwh(m_ov))
            tn = bench(lambda: c_ns10(m_ov))
            ti = bench(lambda: c_inv4(spd))
            tc_inv = bench(lambda: bp.trsm_chol_solve_right_lower(
                m_ov, torch.linalg.cholesky_ex(spd, upper=False, check_errors=False)[0]))
        print(f"  b={b:2d} k={k:4d} | QDWH4={tq:.3f}ms vs PureGEMM-NS10={tn:.3f}ms ({tq/tn:.1f}x) | "
              f"Chol+2TRSM={tc_inv:.3f}ms vs SchulzInv4={ti:.3f}ms ({tc_inv/ti:.1f}x)", flush=True)

if __name__ == '__main__':
    main()
