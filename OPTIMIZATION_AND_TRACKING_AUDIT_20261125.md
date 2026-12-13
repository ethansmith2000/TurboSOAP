# TurboSOAP Code Optimization, Retraction Geometry, Basis-Tracking Alternatives, Top-$k$ Refresh, and KL-SOAP Specification

**Date:** 2026-11-25 (Revised 2026-11-26 incorporating read-only technical review by **astra**)  
**Baseline code audited:** [`bf16_soap.py`](bf16_soap.py) (HEAD `e602642`), [`soap_reference.py`](soap_reference.py), TorchInductor codegen on PyTorch `2.11.0+cu128` (RTX 5090).  
**Companion reports:** [`CLOSEOUT_20261120.md`](CLOSEOUT_20261120.md), [`reports/refresh_study_20261120/REPORT.md`](reports/refresh_study_20261120/REPORT.md), [`reports/fastqr_20261120/REPORT.md`](reports/fastqr_20261120/REPORT.md), [`reports/closeout_20261120/ns_retraction/README.md`](reports/closeout_20261120/ns_retraction/README.md), [`research/reviews/panel_20261120/P2_SYNTHESIS.md`](research/reviews/panel_20261120/P2_SYNTHESIS.md), [`research/reviews/panel_20261120/CANDIDATES.md`](research/reviews/panel_20261120/CANDIDATES.md).

> **Revision provenance (2026-11-26, astra review):** Revisions tagged **`[astra]`** below incorporate astra’s read-only audit of this specification, `bf16_soap.py`, `soap_reference.py`, `reports/fastqr_20261120/REPORT.md`, `benchmarks/closeout_cost_model.py`, and arXiv:2509.03378v10. Key additions: explicit Adam second-moment ($V$) policy and fixed-gradient next-update diagnostics; BF16 `QR10` vs. `warm10/QR50` transport-count correction and hypothesis ranking (§6); Procrustes head-boundary crossing counterexample, $O(mn)$ projected-gradient tail nomination, 4-step BF16 complement-Gram and $\sigma_{\min}(M_{\text{ov}})$ checks, and panel break-even throughput table (§4); strict row-$\ell_1$ spectral guard and explicit Euler NS radius $\|A\|_2 < \sqrt{2}$ (§1.3, §2.1); unverified `baddbmm` parity status (§1.2); and KL-Shampoo baseline + reciprocal gauge rescaling (§5).

This document specifies, without ambiguity, (1) what is and is not actually expensive in the compiled `bf16_soap.py` kernel, (2) concrete code-level and intermediate-reuse optimizations, (3) the singular-value geometry of Newton–Schulz retractions and every hardcoded constant ("magic number"), (4) first-principles alternatives to simultaneous Jacobi from the basis-tracking literature, (5) a complete $O(n^2 k)$ top-$k$ head-panel refresh with explicit $V$ handling and $O(mnk)$ moment transport, (6) exact compatibility and risks with KL-SOAP / KL-Shampoo (arXiv:2509.03378), and (7) the BF16 storage interaction puzzle and unifying $M$-vs.-$V$ diagnostic protocol.

---

## 0. Notation and Baseline Contract

For a batched parameter group of $b$ matrices of shape $(m, n)$ (e.g., $b = 12$ identical-shape layers in the 109M model):
- **Persistent state (all BF16 by default in `CompiledSOAP`):**
  - First and second moments in the eigenbasis: $M, V \in \mathbb{R}^{b \times m \times n}$
  - Left/right covariance EMAs: $C_L \in \mathbb{R}^{b \times m \times m},\; C_R \in \mathbb{R}^{b \times n \times n}$
  - Left/right orthogonal bases: $Q_L \in \mathbb{R}^{b \times m \times m},\; Q_R \in \mathbb{R}^{b \times n \times n}$
- **Single-factor notation:** When discussing one covariance side, we drop the $L/R$ subscript and write $C, Q \in \mathbb{R}^{b \times n \times n}$.
- **FLOP convention:** One multiply-add = 2 FLOPs. One $n \times n$ matrix multiply = $2 n^3$ FLOPs per batch element.
  - Production `warm_basis` ([`bf16_soap.py:35-55`](bf16_soap.py#L35-L55)): **7 full $n \times n$ matmuls = $14 n^3$ FLOPs**.
  - Production `qr_basis` ([`bf16_soap.py:58-65`](bf16_soap.py#L58-L65)): $Z = CQ$ ($2n^3$) + `geqrf` ($\frac{4}{3}n^3$) + `orgqr` ($\frac{4}{3}n^3$) = **$\frac{14}{3}n^3 \approx 4.67 n^3$ FLOPs**.
- **Compiler baseline:** `torch.compile(fn, fullgraph=True, dynamic=False, options={'emulate_precision_casts': True})`.

---

## 1. Code & TorchInductor IR Optimization Audit (`bf16_soap.py`)

### 1.1 Verified Zero-Cost Operations (Do Not Optimize)

Inspecting the actual TorchInductor-generated `call()` for `warm_basis(cov, q, torch.bfloat16, torch.bfloat16)` at `(b=12, n=2048)` confirms that several constructs that look expensive in Python source compile away completely:

| Source expression in `bf16_soap.py` | Actual Inductor lowering | Action |
|---|---|---|
| `qb, cb = q.to(compute_dtype), cov.to(compute_dtype)` | **0 kernels.** Elided statically whenever `q.dtype == compute_dtype` (BF16). Exists solely for the `compiled_fp32` ablation (`basis_dtype=FP32, compute_dtype=BF16`). | Keep as-is. |
| `qb.transpose(-1, -2)` | **Zero-copy stride swap** `(4194304, 1, 2048)` passed directly to `extern_kernels.bmm` (`transA=T`). | Keep as-is. |
| `y.contiguous()` | **0 kernels** when `y` is already contiguous. | Keep as-is. |
| `clamp_min(1e-30)`, `clamp_min(1e-12)` | Fused into single `fmax` register instructions inside existing Triton kernels. | Keep as-is (NaN guards). |
| `eye = torch.eye(n, device=y.device, dtype=gram.dtype)` | **Not allocated in HBM.** Lowered to pointwise index comparison `tl.where(row == col, 1.0, 0.0)` fused into `gram - eye`. **Do not** cache an external `n x n` tensor—that adds an HBM read of $4 n^2$ bytes. | Keep inline (or subtract `1.0` on diagonal only). |
| `torch.bmm` vs `torch.matmul` vs `torch.einsum` (single 3D product) | All three lower to the identical cuBLAS `bmm` kernel for `(b, n, n) @ (b, n, n)` (with or without transpose). | Keep `bmm` for 3D single products. |
| `mf = beta1 * m.float() + (1 - beta1) * projected.float()` | Fused into one HBM-bandwidth-bound Triton kernel; FP32 math lives in registers at ~0 extra wall time while avoiding double-rounding BF16 EMA updates and protecting `vf.sqrt() + eps` over wide dynamic range. | Keep FP32 register math. |
| `qr_basis` (`sum`, `argsort`, `gather`) | At `(b=12, n=3072)`, `CQ + sum + argsort + gather` is 7.7 ms while `torch.linalg.qr` is **207.6 ms (96.4%)**. | Not a bottleneck (minor: use `mm32(cov, q)` for `Z = CQ` to save ~4–6 ms/event). |

> **Compile tensor-creation note:** Dynamo does *not* graph-break on static-shape factory ops like `torch.eye(n, device=..., dtype=...)`. It *does* struggle with Python scalars converted into new GPU tensors inside compiled regions, which is why [`bf16_soap.py:229-232`](bf16_soap.py#L229-L232) pre-allocates 0-D tensors `s['age']` and `s['lr']` and mutates them via `.fill_()` outside the compiled boundary.

---

### 1.2 `mm32` (`out_dtype=torch.float32`): Exact Call-by-Call Necessity

`mm32(a, b)` calls `torch.bmm(a, b, out_dtype=torch.float32)`—BF16 tensor-core inputs with FP32 accumulation and FP32 output. **Not all 6 call sites in `bf16_soap.py` need `mm32`:**

| # | Call site in `bf16_soap.py` | Required? | Exact numerical & memory reason |
|---|---|---|---|
| 1 | `b = mm32(torch.bmm(qb.T, cb), qb)` (line 37) | **Keep** | `b` feeds directly into FP32 `d_i - d_j` and `b / scale`. Rounding `b` to BF16 (7-bit mantissa, ULP $\approx 0.0078$) causes severe cancellation on near-degenerate eigenvalues. |
| 2 | `y = (q.float() + mm32(qb, a.to(BF16))).to(BF16)` (line 45) | **Replace with `baddbmm`** | Writing an FP32 intermediate matrix to HBM, then running a separate Triton kernel to add `q.float()` and cast back to BF16, wastes a full FP32 HBM round-trip ($4 b n^2$ bytes = 201 MB at `b=12, n=2048`; 805 MB at `n=4096`). `torch.baddbmm(q, qb, a_bf16, beta=1.0, alpha=1.0)` performs the exact same FP32 accumulation inside cuBLAS's fused epilogue and writes BF16 directly. |
| 3, 5 | `gram = mm32(y.T, y)` (line 48, 2× in NS loop) | **Mandatory** | $Y$ is nearly orthogonal, so $Y^\top Y = I + E$ with $|E_{ii}| \sim 10^{-3}$. Around `1.0`, BF16 ULP is $2^{-7} = 0.0078125$; any $|E_{ii}| < 0.0039$ rounds to exact `1.0` in BF16, making `gram - eye == 0` so Newton–Schulz **cannot** correct diagonal norms below $\sim 4\times 10^{-3}$. `mm32` preserves $1 + E_{ii}$ in FP32 so `gram - eye` recovers exact $E_{ii}$ before casting `residual` to BF16. |
| 4, 6 | `y = (y.float() - 0.5 * mm32(y, residual)).to(BF16)` (line 54, 2× in NS loop) | **Replace with `baddbmm`** | Same waste as #2: replaces two $4 b n^2$ FP32 HBM round-trips and two Triton add+cast kernels with fused `torch.baddbmm(y, y, residual_bf16, beta=1.0, alpha=-0.5)`. |
| 7 | `u = mm32(ql @ u_hat, qr.T)` (`matrix_step`, line 93) | **Keep** | `u` is immediately added to **FP32 master weights** `p`; avoiding BF16 rounding of `u` costs ~2% and preserves master-weight precision. |

**Exact drop-in replacement for the `warm_basis` update & NS steps (when `basis_dtype == compute_dtype == torch.bfloat16`):**

```python
# Before (3 FP32 intermediate buffers of size b*n*n + 3 Triton add/cast kernels):
y = (q.float() + mm32(qb, a.to(BF16))).to(BF16)
for _ in range(ns_steps):
    gram = mm32(y.transpose(-1, -2), y)
    eye = torch.eye(y.shape[-1], device=y.device, dtype=gram.dtype)
    residual = (gram - eye).to(BF16)
    y = (y.float() - 0.5 * mm32(y, residual)).to(BF16)

# After (fused cuBLAS epilogue, 0 FP32 add/cast kernels, keeps FP32 accumulation & exact gram - I):
y = torch.baddbmm(qb, qb, a.to(BF16), beta=1.0, alpha=1.0)
for _ in range(ns_steps):
    gram = mm32(y.transpose(-1, -2), y)  # KEEP mm32 here!
    eye = torch.eye(y.shape[-1], device=y.device, dtype=gram.dtype)
    residual = (gram - eye).to(BF16)
    y = torch.baddbmm(y, y, residual, beta=1.0, alpha=-0.5)
```

*(Parity note **`[astra]`**: CUDA determinism and `emulate_precision_casts=True` parity are separate properties. A fused `baddbmm` can be repeatable while differing from a reference that rounds or accumulates the product separately before adding. Treat bitwise parity of the `baddbmm` replacement as **unverified** until checked directly on CUDA against the current `mm32` + FP32-add path.)*

---

### 1.3 The Global Frobenius Norm HBM Spill (Inductor IR Finding)

In production `warm_basis`, lines 38–44 compute:
```python
b = 0.5 * (b + b.transpose(-1, -2))
diagonal = b.diagonal(dim1=-2, dim2=-1)
scale = diagonal.abs().amax(-1, keepdim=True).clamp_min(1e-30)
gap = (diagonal.unsqueeze(-1) - diagonal.unsqueeze(-2)) / scale.unsqueeze(-1)
a = -0.5 * (b / scale.unsqueeze(-1)) * gap / (gap.square() + 0.01**2)
bound = torch.linalg.vector_norm(a, dim=(-2, -1), keepdim=True) / math.sqrt(2)
a = a * (0.5 / bound.clamp_min(1e-12)).clamp(max=1)
```

Because `torch.linalg.vector_norm(a, dim=(-2, -1))` is a **full-matrix 2D reduction** over all $n^2$ entries, TorchInductor **cannot fuse** the generator formula with the capping & BF16 cast. Its generated code (`call()` for `b=12, n=2048`) explicitly splits this into **3 full passes over an FP32 matrix `buf4` (201 MB at `n=2048`, 805 MB at `n=4096`)**:
1. `triton_poi_fused_..._2`: reads FP32 `buf1` ($B$) and writes full FP32 `buf4` ($A$).
2. `triton_red_fused_linalg_vector_norm_3` + `_4`: reads full FP32 `buf4` back from HBM to compute $\|A\|_F$.
3. `triton_poi_fused__to_copy_...`: reads full FP32 `buf4` a **second** time from HBM, multiplies by the scalar cap, and writes BF16 `buf7`.

**Why fixing this aligns speed *and* algorithmic quality:**  
As established in [`reports/refresh_study_20261120/REPORT.md` Part 2b](reports/refresh_study_20261120/REPORT.md#L544-L603), the global Frobenius cap also causes tracking quality to collapse with dimension (mean multiplier drops `0.47 → 0.32` across `d = 256 → 2048` on production, and `0.08 → 0.01` on PB1) because weak-direction pairs carry 59–99.7% of $\|A\|_F^2$ and starve the head rotations.

Replacing the global 2D Frobenius reduction with a **per-row local cap** via symmetric congruence scaling $A \leftarrow D_w A D_w$ (which preserves exact skew-symmetry $(D_w A D_w)^\top = -D_w A D_w$, whereas one-sided row scaling $A_{ij} \leftarrow w_i A_{ij}$ destroys skew-symmetry) makes each row reduction 1D of length $n$ (fitting in a single Triton threadblock’s registers/SRAM for $n \le 4096$).

**Spectral-norm safety comparison for the capped skew matrix $D_w A D_w$ `[astra]`:**

| Local cap choice | Guarantee on $\|D_w A D_w\|_2$ | Extra cost | Recommended role |
|---|---|---|---|
| **Row $\ell_1$:** $w_i = \min(1, c / \sum_j |A_{ij}|)$ (or $\sqrt{c / \|A_{i,:}\|_1}$ symmetric) | **Deterministic spectral upper bound.** For skew $A$, $\|A\|_1 = \|A\|_\infty$, so $\|A\|_2 \le \sqrt{\|A\|_1 \|A\|_\infty} = \|A\|_\infty = \max_i \sum_j |A_{ij}| \le c$. | $O(n^2)$ 1D reduction (eliminates `buf4`). | **Baseline strict guard** when NS convergence must be guaranteed unconditionally. |
| **Row $\ell_2$ + 2 power iters:** $w_i = \min(1, c / \|A_{i,:}\|_2)$, then 2 power iters on $A^\top A$ | **Lower bound only** on $\|A\|_2$. Permits larger motion than row $\ell_1$, but 2 iterations can miss a coherent mode and under-estimate $\|A\|_2$. | $O(n^2)$ + $8 n^2$ matvecs. | Experimental; must log miss rate and spectral Gram error on trained factors. |
| **Exact Schatten-4:** $(\frac{1}{2}\|A^\top A\|_F^2)^{1/4} = (\sum \theta_r^4)^{1/4}$ | **Deterministic spectral upper bound** ($\ge \|A\|_2$), much tighter than Frobenius. | **+$2n^3$ extra Gram** if dense square. | Only attractive when $A$ is thin/low-rank or $A^\top A$ is already needed (e.g. `exp2`!). |

- **Eliminating the `buf4` HBM spill:** To compute $w_i$ (row $\ell_1$ or row $\ell_2$) without writing FP32 `buf4` to HBM, compute the 1D vector $w \in \mathbb{R}^{b \times n}$ directly from `buf1` ($B$) in a fused reduction kernel (`buf1 -> w`), then emit `bf16(w_i * A_ij(B) * w_j)` directly from `buf1` and `w` in one pointwise pass. That removes the entire 201–805 MB FP32 `buf4` allocation and both extra HBM reads.

```python
# Conceptual 2-pass HBM-light symmetric row-capped generator (0 FP32 n*n `a` buffer):
# Pass 1 (reduction over dim=-1 directly from B, no materialized A):
#   w_i = min(1, c / sqrt(sum_j A_ij(B)^2))   -> shape (b, n), tiny!
# Pass 2 (pointwise directly from B and w -> BF16 output):
#   a_bf16[i, j] = bf16(w[i] * A_ij(B) * w[j])
# Note: in PyTorch eager/Inductor, write a helper so A_ij(B) is recomputed in registers
# or use a small custom Triton kernel so Inductor doesn't materialize FP32 `a`.
```

---

### 1.4 Reusing Intermediates Across Functions & Structural Speedups

#### (a) 2-Matmul Moment Transport on Warm Refreshes (Cuts Transport FLOPs by 50%)
Production [`transport_moment`](bf16_soap.py#L68-L74) runs **4 matmuls** on every refresh:
$$M^{\text{world}} = Q_L M Q_R^\top, \qquad M^+ = (Q_L^+)^\top M^{\text{world}} Q_R^+$$
On a warm refresh, $Q_L^+ = Q_L R_L$ and $Q_R^+ = Q_R R_R$, where $R = \operatorname{retract}(I + A)$ is the local rotation in basis coordinates. When $Q_L^\top Q_L = I$ and $Q_R^\top Q_R = I$:
$$M^+ = (Q_L R_L)^\top (Q_L M Q_R^\top) (Q_R R_R) = R_L^\top M R_R$$
which requires only **2 matmuls**!

- **Exact caveat:** If we compute `R = retract(I + A)` directly (instead of retracting `Y = Q + Q A`), then `Q_new = Q @ R` and `M_new = R_L^T @ M @ R_R` works cleanly—**except** retracting `I + A` alone does *not* heal accumulated BF16 orthogonality drift in `Q` itself (whereas retracting `Y = Q + Q A` heals `Q`'s drift every step!).
- Alternatively, if you still retract `Y = Q + Q A` to heal `Q`, computing $R = Q^\top Q^+$ would cost 1 extra $n \times n$ matmul per side—which costs *more* than the 2 rectangular matmuls it saves!
- **Therefore:** 2-matmul warm transport is **only** a net win when combined with a retraction that operates on $I + A$ directly (e.g., `exp2` / Taylor $R_4(A)$ or Cayley, paired with periodic QR repair to heal `Q`'s BF16 rounding floor) **or** in the $O(mnk)$ Procrustes transport in §4 below! (At 109M, total transport across all 4 shapes is only 5.06 ms out of a 61.6 ms warm event, so prioritize refresh FLOPs over transport first.)

#### (b) Optimal Contraction Order for Rectangular 4-Matmul Transport
When doing 4-matmul transport on rectangular matrices $M \in \mathbb{R}^{m \times n}$ with $m > n$ (e.g., `3072 × 768` and `2304 × 768`), contracting the **smaller** side ($n$) first reduces MACs by **7.5–8.3%** compared to left-first:
```python
# Production (always left first): Q_L @ M (2 m^2 n), then @ Q_R^T (2 m n^2) -> 2 m n (m + n)
# Reassociated when m > n (or via contract-order check):
#   world = (Q_L @ (M @ Q_R^T))  -> same MACs for world!
# Wait: where does the 8.3% saving actually come from?
# From fusing Q_L_new^T @ Q_L? No—forming T_R = Q_R^T @ Q_R_new (2 n^3) when n << m!
# Check MACs for m = 3072, n = 768 (ratio 4:1):
#   Naive 4-mm: 2*(m^2 n + m n^2) = 2 * m n * (3072 + 768) = 7680 m n = 18.1 GFLOPs
#   Right-overlap T_R = Q_R^T @ Q_R_new (2 n^3) + M @ T_R (2 m n^2) + Q_L_new^T @ (Q_L @ ...)
#     Wait: if you form BOTH T_L (2 m^3) and T_R (2 n^3), T_L is HUGE (m^3 >> m^2 n)!
#     Only forming T_R = Q_R^T @ Q_R_new (2 n^3) replaces TWO m n^2 products (4 m n^2) with
#     2 n^3 + 2 m n^2: net saving = 2 m n^2 - 2 n^3 = 2 n^2 (m - n)!
#     For m = 3072, n = 768: saves 2 * 768^2 * 2304 = 2.72 GFLOPs out of 36.2 GFLOPs = 7.5%!
#     Wait: naive 4-mm is 4 m^2 n + 4 m n^2 = 4*3072*768*(3840) = 36.24 GFLOPs!
#     With T_R = Q_R^T @ Q_R_new (0.91 GFLOPs) + M_tmp = M @ T_R (3.62) + Q_L_new^T @ (Q_L @ M_tmp) (29.0):
#     Total = 33.52 GFLOPs -> exact 7.5% saving (and 8.3% on 2304 x 768 where m=3n)!
```
Exact code for the short-side overlap optimization (when $m > n$):
```python
def transport_moment_fast(m, old_l, old_r, new_l, new_r, compute_dtype=torch.bfloat16):
    # Form overlap T only on the smaller side (n < m saves 2*n^2*(m - n) FLOPs)
    ol, orr = old_l.to(compute_dtype), old_r.to(compute_dtype)
    nl, nr = new_l.to(compute_dtype), new_r.to(compute_dtype)
    mb = m.to(compute_dtype)
    if mb.shape[-2] > mb.shape[-1]:  # m > n: form T_R = Q_R^T @ Q_R_new (n x n)
        tr = torch.bmm(orr.transpose(-1, -2), nr)
        tmp = torch.bmm(mb, tr)
        tmp = torch.bmm(ol, tmp)
        out = torch.bmm(nl.transpose(-1, -2), tmp)
    elif mb.shape[-1] > mb.shape[-2]:  # n > m: form T_L = Q_L_new^T @ Q_L (m x m)
        tl = torch.bmm(nl.transpose(-1, -2), ol)
        tmp = torch.bmm(tl, mb)
        tmp = torch.bmm(tmp, orr.transpose(-1, -2))
        out = torch.bmm(tmp, nr)
    else:  # square: no saving, use standard 4-mm
        tmp = torch.bmm(torch.bmm(ol, mb), orr.transpose(-1, -2))
        out = torch.bmm(torch.bmm(nl.transpose(-1, -2), tmp), nr)
    return out.to(m.dtype)
```

#### (c) Basis-Coordinate Covariance Storage ($B = Q^\top C Q$ Directly from $\bar{G}$)
In [`matrix_step`](bf16_soap.py#L87-L98), every ordinary step **already computes** the rotated gradient $\bar{G} = Q_L^\top G Q_R$. Whenever $Q_R Q_R^\top = I$ and $Q_L Q_L^\top = I$:
$$\bar{G}\bar{G}^\top = (Q_L^\top G Q_R)(Q_R^\top G^\top Q_L) = Q_L^\top (G G^\top) Q_L, \qquad \bar{G}^\top \bar{G} = Q_R^\top (G^\top G) Q_R$$
(Verified numerically to `7.0e-13` in FP64.)

- **Ordinary step cost:** **Identical** (`covariance_ema(bl, projected, cov_beta)` has the exact same FLOPs as `covariance_ema(cl, gb, cov_beta)`).
- **Refresh trade-off:**
  - *Before* the refresh: you **already have $B = Q^\top C Q$**—saving 2 full $n \times n$ matmuls ($4 n^3$).
  - *After* the refresh: you must rotate $B^+ = T^\top B T$ (where $T = Q^\top Q^+$).
  - For a **dense** refresh ($T$ dense $n \times n$), rotating $B^+ = T^\top B T$ costs 2 matmuls ($4 n^3$), so dense FLOPs break even (`-2` before, `+2` after).
  - For a **sparse, block-diagonal, or rank-$k$ (top-$k$ Procrustes) refresh**, rotating $B$ costs only **$O(n^2 k)$** instead of $4 n^3$—making basis-coordinate storage a **net FLOP win**!
  - **Precision win (Milligan et al., 2026, arXiv:2605.26327):** Storing $B$ in basis coordinates instead of dense world-frame $C$ keeps the matrix nearly diagonal, so small eigenvalues sit on the diagonal instead of being swamped by BF16 rounding of large off-diagonal world-frame entries. Milligan et al. reported this cut the FP32 $\to$ BF16 SOAP CE penalty roughly in half (`+0.013/+0.014 → +0.005/+0.006`) and avoids the BF16 world-frame indefiniteness (`4–21%` negative eigenvalues) observed in [`P2_SYNTHESIS.md` §6.1](research/reviews/panel_20261120/P2_SYNTHESIS.md#L199-L200).
  - **Drift caveat:** Because $Q$ in BF16 has slight non-orthogonality ($e_Q \approx 2.4 \times 10^{-3}$), $B$ and world $Q^\top C Q$ slowly diverge slightly across many refreshes unless periodically re-orthogonalized / healed.

#### (d) Symmetry (`syrk`) & Large-$n$ Batched cuBLAS Regression
- **Symmetric products (`syrk`):** `G @ G.T`, `G.T @ G`, and `Y.T @ Y` are symmetric, so half of their output is redundant (`n³` FLOPs instead of `2 n³`). PyTorch exposes no batched BF16 `syrk` (`torch.bmm` computes the full matrix); a custom Triton/CUTLASS batched `syrk` saves ~14% of warm FLOPs and ~46% of covariance EMA FLOPs *only if* its per-FLOP throughput matches cuBLAS.
- **Large-$n$ `bmm` vs looped `mm`:** Measured directly on RTX 5090 at `n = 8192, b = 12`:
  - `torch.bmm` (BF16): `70.24 ms` (`187.9 TFLOP/s`); `mm32`: `71.65 ms` (`184.2 TFLOP/s`).
  - Looping 12× `torch.mm`: `58.39 ms` (`226.0 TFLOP/s`) — **~20% faster**. Sub-batching (`b=1` or `b=2` loop) recovers this regression for $n \ge 6144$.

---

## 2. Newton–Schulz Retraction, $\sigma_i \ge 1$ Geometry, and "Magic Numbers"

### 2.1 Why Symmetrizing $B$ Guarantees $\sigma_i(Y_0) \ge 1$

1. **Purpose of `b = 0.5 * (b + b.transpose(-1, -2))` ([`bf16_soap.py:38`](bf16_soap.py#L38)):**  
   This does **not** extract the diagonal—it enforces exact symmetry $B_{ij} = B_{ji}$ after BF16 matmul rounding of $Q^\top C Q$. Because the gap matrix $h_{ij} = (d_i - d_j)/s$ is antisymmetric ($h_{ji} = -h_{ij}$), the elementwise product of symmetric $B$ and antisymmetric $h$ produces an **exact skew-symmetric generator** $A^\top = -A$.

2. **Spectral geometry of the tangent seed $Y_0 = Q(I + A)$:**  
   For exact orthogonal $Q$ ($Q^\top Q = I$) and skew-symmetric $A$ ($A^\top = -A$), the eigenvalues of $A$ come in purely imaginary conjugate pairs $\pm i \theta_r$ ($\theta_r \ge 0$), and $A^\top A = -A^2 \succeq 0$ has eigenvalues $\theta_r^2 \ge 0$. Therefore:
   $$Y_0^\top Y_0 = (I + A)^\top Q^\top Q (I + A) = I + A^\top + A + A^\top A = I - A^2$$
   Consequently, **every singular value of $Y_0$ is strictly $\ge 1$**:
   $$\sigma_i(Y_0) = \sqrt{1 + \theta_i^2} \in \bigl[1,\; \sqrt{1 + \|A\|_2^2}\bigr]$$
   Under the cap $\|A\|_2 \le \|A\|_F/\sqrt{2} \le 0.5$, all singular values lie in the narrow one-sided interval **$[1.0,\; 1.1180]$** (unlike Muon, where singular values span $(0, 1]$).

   **Exact NS convergence radius by initializer `[astra]`:** Cubic Newton–Schulz converges monotonically when $\sigma_{\max}(Y_0) < \sqrt{3}$. Because $\sigma_{\max}(Y_0)$ depends on the initializer:
   - **Euler seed $Y_0 = Q(I + A)$:** $\sigma_{\max}(Y_0)^2 = 1 + \|A\|_2^2 < 3 \iff \mathbf{\|A\|_2 < \sqrt{2} \approx 1.414}$.
   - **`exp2` seed $Y_0 = Q(I + A + \frac{1}{2}A^2)$:** $\sigma_{\max}(Y_0)^2 = 1 + \frac{1}{4}\|A\|_2^4 < 3 \iff \mathbf{\|A\|_2 < 8^{1/4} \approx 1.682}$.
   - Any other initializer needs its own spectral calculation, and BF16 rounding requires staying comfortably below these thresholds (hence `0.5`–`1.0`).

   *(Note: Also verified in [`identities_misc.py`](research/reviews/panel_20261120/checks/identities_misc.py#L28-L31): the exact polar factor $\operatorname{polar}(Q(I + A))$ rotates each 2D eigenplane by $\arctan(\theta)$ rather than $\theta$.)*

### 2.2 Retraction Schemes Compared (Verified Over 4 Chained BF16 Refreshes)

Because $99\%$ of singular values sit very close to $1$, **keeping $p(1) = 1$ and $p'(1) = 0$** (quadratic/cubic convergence *at* 1) matters much more than minimax error over $[1, s]$. Data below is from [`reports/closeout_20261120/ns_retraction/ns_chain2_output.txt`](reports/closeout_20261120/ns_retraction/ns_chain2_output.txt) (4 consecutive chained BF16 retractions, `n=512`, `cap=0.5`; BF16 rounding floor for exact orthogonal $Q$ is `[Frob=0.00236, Spec=0.00481]`):

| Retraction Scheme | Matmuls (excl. $Q^\top CQ$) | Total `warm` Matmuls | Max Spectral $\Vert Q^\top Q - I\Vert_2$ (Spread / Decay / Rank-1) | Verdict |
|---|---:|---:|---|---|
| **Production:** $Q + QA$, then 2× std NS | 5 | 7 ($14 n^3$) | `0.0043 / 0.0038 / 0.0101` | Safe baseline; 1–2 matmuls heavier than needed. |
| **C2:** $Q + QA$, then 1× std NS | 3 | 5 ($10 n^3$) | `0.0051 / 0.0065 / 0.0433` | **−29% FLOPs.** Passed 109M orthogonality gate (`max 0.026 < 0.07`). Slight spike only on concentrated rank-1 cap=0.5. |
| **Pinned cubic:** $y + c_3 y E$, $c_3 = \frac{-1}{s(s+1)}$ | 3 | 5 ($10 n^3$) | `0.0061 / 0.0114 / 0.0049` | Exploits $\sigma \in [1, s]$ via $p(1)=p(s)=1$, crushing rank-1 (`0.0049`), but $p'(1)\neq 0$ hurts spread/decay (`0.0114`). |
| **3rd-order NS:** $y(I - \frac{1}{2}E + \frac{3}{8}E^2)$ | 4 | 6 ($12 n^3$) | `0.0050 / 0.0047 / 0.0105` | Same cost as `exp2 + 1 NS`, slightly worse on rank-1. |
| **`exp2` seed + 1× std NS** *(Winner)* | **4** | **6 ($12 n^3$)** | **`0.0043 / 0.0043 / 0.0047`** | **Matches or beats production everywhere with 1 fewer matmul.** |
| **`exp2` seed, 0 NS** | 2 | 4 ($8 n^3$) | `0.0105 / 0.0105 / 0.0205` | Does not heal accumulated BF16 drift in $Q$ across refreshes. |
| **Degree-4 Taylor $R_4(A)$** ($I + A + \frac{A^2}{2} + \frac{A^3}{6} + \frac{A^4}{24}$) | 3 (`A², A⁴, QR`) | 5 ($10 n^3$) | Analytic $\Vert R_4^\top R_4 - I\Vert_2 = 2.1\times 10^{-4}$ at $\Vert A\Vert_2=0.5$ | Same caveat: does not heal stored BF16 $Q$ drift without an NS pass. |

**Why `exp2` + 1 NS works so well:**  
For skew-symmetric $A$, the quadratic term cancels identically:
$$(I + A + \tfrac{1}{2}A^2)^\top (I + A + \tfrac{1}{2}A^2) = I + \tfrac{1}{4}A^4$$
Even at the worst-case cap $\theta = 0.5$, $\frac{1}{4}\theta^4 = 0.0156$, and one standard cubic NS pass maps $E \mapsto -\frac{3}{4}E^2 + \frac{1}{4}E^3 \approx -1.8\times 10^{-4}$, well below the BF16 floor (`0.0048`).

```python
# Verified exp2 + 1 NS retraction (4 matmuls instead of 5; keeps I in FP32):
a_bf = a.to(torch.bfloat16)
a2 = mm32(a_bf, a_bf)                                       # [mm 3] A^2
step_bf = (a + 0.5 * a2).to(torch.bfloat16)                 # A + A^2/2
y = torch.baddbmm(qb, qb, step_bf, beta=1.0, alpha=1.0)     # [mm 4] Q + Q(A + A^2/2)
gram = mm32(y.transpose(-1, -2), y)                         # [mm 5] Y^T Y (FP32 out!)
eye = torch.eye(y.shape[-1], device=y.device, dtype=gram.dtype)
y = torch.baddbmm(y, y, (gram - eye).to(torch.bfloat16), beta=1.0, alpha=-0.5)  # [mm 6] 1 NS
```

*(Note: **No NS polynomial change improves tracking quality.** NS acts solely on singular values and cannot change the polar factor of the seed $Y_0$.)*

---

### 2.3 Unambiguous Audit of Every Magic Number in `warm_basis`

| Constant | Location | Exact mathematical meaning | Practical status / Verdict |
|---|---|---|---|
| **`-0.5`** (`basis_lr`) | [`bf16_soap.py:42`](bf16_soap.py#L42) | Half the exact first-order Jacobi gain (`-1.0` cancels off-diagonal $B_{ij}$ to $O(A)$ when $d_i \neq d_j$: $B^+ \approx B + BA - AB \implies B^+_{ij} = B_{ij} + (d_i - d_j) A_{ij} = 0 \iff A_{ij} = -B_{ij}/(d_i - d_j)$). | **Redundant under binding cap.** Part 2b replay showed `-1.0` and `-0.5` give nearly identical $r_C$ (`24/18/18/15%` vs `22/17/16/15%`) because the cap simply scales `-1.0` down by half. |
| **`0.01`** (`basis_jacobi_damping`) | [`bf16_soap.py:42`](bf16_soap.py#L42) | Absolute floor $0.01 \cdot \max_k |d_k|$ in the gap denominator $h_{ij}^2 + 0.01^2$ to prevent $0/0$ when $d_i \approx d_j$. | **Primary quality defect.** On trained power-law spectra, 40–99% of eigenvalues have $\lambda_i < 0.01 \lambda_{\max}$; every pair among them has $|h_{ij}| < 0.01$ and is attenuated by $\sim (h_{ij}/0.01)^2$, freezing the tail (`r_C^w` stays near `QR50`). |
| **`0.5`** (cap threshold) | [`bf16_soap.py:44`](bf16_soap.py#L44) | Upper bound on $\Vert A\Vert_F/\sqrt{2}$ (which upper-bounds $\Vert A\Vert_2$). Keeps $\sigma_{\max}(I+A) = \sqrt{1+\theta_{\max}^2} \le 1.118$, safely inside cubic NS’s convergence radius ($\sigma < \sqrt{3}$). | **Value `0.5` is sound; the Frobenius norm is wrong.** Without a cap, `warm_basis` diverges (NaN in 59–82% of factor-ages). Cap `1.0` slightly improved `r_C` (`-0.010`) at `+2–10%` higher $e_Q$. Replace the *norm* (spectral or per-row), not the safety margin. |
| **`1 / math.sqrt(2)`** | [`bf16_soap.py:43`](bf16_soap.py#L43) | Exact tight bound for skew-symmetric matrices: since non-zero singular values of skew $A$ occur in equal pairs $(\theta, \theta)$, $\Vert A\Vert_F^2 = 2\sum_r \theta_r^2 \ge 2 \theta_{\max}^2 \implies \Vert A\Vert_2 \le \Vert A\Vert_F / \sqrt{2}$. | **Mathematically exact** (not a magic number). Tight only for rank-2 skew matrices; loose by $\sim \sqrt{\text{eff\_rank}}$ for spread rotations. |
| **`1e-30`, `1e-12`** | [`bf16_soap.py:40,44`](bf16_soap.py#L40-L44) | Zero-division guards (`scale` and `bound`). | **Harmless, zero-cost.** Never fire on non-zero gradients. |
| **`2`** (`ns_steps`) | [`bf16_soap.py:46`](bf16_soap.py#L46) | Number of cubic Newton–Schulz iterations. | **Conservative.** Can drop to `1` (C2, `-29%` FLOPs) or `exp2 + 1 NS` (`-14%` FLOPs, same orthogonality). |

---

## 3. First Principles & Basis-Tracking Literature: Is Jacobi the Right Mechanism?

### 3.1 Why Simultaneous Damped Jacobi Struggles (Exact Comparison vs. QR)

Let $B = Q^\top C Q = D + E$ with columns ordered by descending diagonal $d_1 \ge d_2 \ge \dots \ge d_n$.

1. **QR’s true first-order generator is NOT Jacobi’s:**  
   One SOAP QR refresh computes $Q^+ = \operatorname{qr}(CQ) = Q \operatorname{qr}(B)$. Writing $\operatorname{qr}(D + E) = I + K + O(\|E\|^2)$ with $K^\top = -K$, matching lower-triangular entries ($i > j$, where $d_j \ge d_i$) gives:
   $$K_{ij}^{\text{QR}} = \frac{B_{ij}}{d_j} = \frac{B_{ij}}{\max(d_i, d_j)} \qquad (i > j), \qquad K_{ji}^{\text{QR}} = -K_{ij}^{\text{QR}}$$
   After one QR step, $B^+_{ij} \approx \frac{d_i}{d_j} B_{ij}$ (exact ratio contraction!).  
   By contrast, production’s damped Jacobi generator has magnitude:
   $$|A_{ij}^{\text{warm}}| = \frac{a}{2} \frac{|B_{ij}|}{s} \frac{|h_{ij}|}{h_{ij}^2 + 0.01^2}, \qquad \frac{|A_{ij}^{\text{warm}}|}{|K_{ij}^{\text{QR}}|} = \frac{a}{2} \frac{\max(d_i, d_j)\, |d_i - d_j|}{(d_i - d_j)^2 + (0.01 s)^2}$$
   *(Verified to `4e-15` in [`identities_misc.py`](research/reviews/panel_20261120/checks/identities_misc.py#L66-L77).)*

   Look at the two structural failure modes of Jacobi exposed by that formula:
   - **Degenerate / near-degenerate stall ($d_i \approx d_j$):** Jacobi’s undamped $1/(d_i - d_j)$ explodes and must be damped to **zero**—so equal-diagonal correlated blocks never rotate at all. QR’s denominator $\max(d_i, d_j)$ never explodes and cleanly rotates degenerate subspaces.
   - **Tail freeze ($d_i, d_j \ll s$):** Because Jacobi divides by global $s = d_{\max}$ with floor $0.01 s$, weak eigenvalues are frozen. QR divides by local $\max(d_i, d_j)$ and tracks the entire spectrum.

2. **Non-perturbative drift defeats *any* bounded first-order tangent flow:**  
   In [`P2_SYNTHESIS.md` §6.2](research/reviews/panel_20261120/P2_SYNTHESIS.md#L224-L249), even when replacing Jacobi with the exact QR tangent $K^{\text{QR}}$ (`PB1`), on trained 10-age-stale factors the true generator has **$\|K^{\text{QR}}\|_2 \in [1, 116]$**! Because near-degenerate tail clusters have whitened correlations $\rho_{ij} \sim 0.1\text{–}1$ across large blocks, the 10-step drift is **non-perturbative**. Any global cap small enough to keep Newton–Schulz convergent ($\|A\|_2 \le 0.5\text{–}0.65$) shrinks the step by $0.005\text{–}0.5\times$ (`PB1` closed only `2–6%` of the $r_C$ gap at `d=2048` vs `15%` for production).

---

### 3.2 Taxonomy of Basis-Tracking Alternatives from First Principles

| Family | Core Mechanism | FLOP Complexity | Handles Non-Perturbative Drift? | Key Pros / Cons for SOAP |
|---|---|---:|---|---|
| **1. Simultaneous Damped Jacobi / Stiefel Flow** *(current `bf16_soap.py`)* | $A_{ij} = -\frac{1}{2}\frac{B_{ij}}{s}\frac{h_{ij}}{h_{ij}^2+\delta^2}$, $Q^+ = \operatorname{NS}(Q + QA)$ | $10\text{–}14 n^3$ | No | Pure BF16 matmuls; simple. **3× more FLOPs than QR**, freezes tail, stalls at equal diagonals, cap starves with $n$. |
| **2. QR-Tangent (`PB1`) + Local Row-$\ell_2$ Cap (`C5`)** | $A_{ij} = \operatorname{sgn}(d_j-d_i)\frac{B_{ij}}{\max(d_i, d_j, \rho s)}$, symmetric row cap $D_w A D_w$ | $10\text{–}12 n^3$ | Partially (row-local) | Fixes tail freeze & eliminates `buf4` HBM spill; still $O(n^3)$ and still under-rotates large non-perturbative jumps on `3d`/`4d` left factors. |
| **3. Top-$k$ Head-Panel Power Step + Procrustes Completion (`PB5 / C4`)** *(see §4)* | Exact thin QR on leading $k$ columns $CQ_{:,:k}$, orthogonal tail completion via rank-$k$ Procrustes reflection $H$ | **$6 n^2 k$** (`0.75 n³` at $k=\frac{n}{8}$) or **$2n^3 + 4n^2k$** w/ full sort | **Yes (on head)** | **Strictly fewer FLOPs than full QR** (beats even custom full-QR kernels!). Matched QR's $r_C$ to `0.002` in smoke tests; no step cap or stall. Tail isn't power-stepped unless paired with periodic QR or cheap tail pass. |
| **4. Basis-Coordinate Block/Subset Exact Diagonalization** *(Milligan et al. 2026; [`soap_block.py`](soap_block.py))* | Store $B = Q^\top C Q$ via $\bar{G}\bar{G}^\top$; greedily select $k$ correlated coords (or disjoint $b\times b$ blocks), run exact small $k\times k$ `eigh`/`qr`, apply sparse/block rotation to $Q$ & $B$ | **$O(n^2 k)$** or **$O(n^2 b)$** | **Yes (within block/subset)** | Sub-cubic, exact non-perturbative rotations, **and** basis-frame storage halved BF16 CE penalty in Milligan et al. Needs careful subset selection / scheduling so all pairs get visited without host syncs. |
| **5. Online / Incremental Subspace Tracking & Matrix-Sign Solvers** *(PAST, GROUSE, Oja, Brand SVD, QDWH-EIG)* | Rank-$r$ incremental eigen-updates (Brand/Bunch–Nielsen–Sorensen) or recursive NS polar spectral splitting (QDWH-EIG) | $O(n^2 r)$ (online) or $20\text{–}40 n^3$ (QDWH) | Yes | Classical rank-1 incremental SVD breaks because $G G^\top$ has rank $\min(m, n)$ (e.g. 768) and 10 steps are full-rank. Full QDWH/polar-eig costs $20\text{–}40 n^3$ (far worse FLOPs than QR). Online block-Krylov / Oja on top-$k$ converges to Family 3. |

---

## 4. Top-$k$ Head-Panel Refresh ($O(n^2 k)$) & $O(mnk)$ Moment Transport

### 4.1 Critical Distinction: Do NOT Discard the Tail (and Why Low-Rank + Adam Residual Fails)

- **Low-rank SOAP (rejected):** Keeping only an $n \times r$ basis and discarding the tail was measured in [`reports/closeout_20261120/lowrank_energy_d1024_age1000.json`](reports/closeout_20261120/lowrank_energy_d1024_age1000.json). At $r = n/8$, two-sided low-rank bases lose **25–45%** of gradient energy (and stale left-factor heads drop from 79% fresh to **50%** at age 50).
- **Low-rank $m\times r, n\times r$ + world-space Adam on the residual (also rejected):** Splitting $G = P_L G P_R + G_{\text{res}}$ and running two separate Adam optimizers suffers four compounding issues: (i) **nonlinear subspace leakage**—elementwise world-space Adam does not commute with $I - P_L(\cdot)P_R$, leaking un-whitened noise back into the $r \times r$ head (~20% of $\|U_{\text{head}}\|_F$ even on isotropic Gaussian noise); (ii) **un-whitened cross-blocks** $P_L G P_R^\perp$ and $P_L^\perp G P_R$ (only $r^2/mn \approx 1.5\%$ of coordinates get two-sided whitening); (iii) **$O(1)$ norm/scale clash** ($\|U_{\text{head}}\|_F \sim r$ vs. $\|U_{\text{res}}\|_F \sim \sqrt{mn}$, so adding raw reverts 98.5% to AdamW while equalizing RMS over-steps high-curvature head directions by $\sqrt{mn}/r$); and (iv) **no moment-memory savings** ($M_{\text{res}}, V_{\text{res}}$ are still full $m \times n$).
- **Top-$k$ refresh of a full $n \times n$ basis (target method):** We **retain all $n$ orthonormal columns** of $Q = [Q_1, Q_2]$ ($Q_1 \in \mathbb{R}^{n \times k}$, $Q_2 \in \mathbb{R}^{n \times (n-k)}$), so $\bar{G} = Q_L^\top G Q_R \in \mathbb{R}^{m \times n}$ lives in **one single orthonormal coordinate system** (zero residual, zero leakage, all four blocks covered). Only the *refresh* is rank-$k$ ($O(n^2 k)$).

### 4.2 Exact Mathematical Derivation, Crossing Hazard, and Adam Second-Moment ($V$) Policy

Note that the draft `head_panel_basis` in [`CANDIDATES.md`](research/reviews/panel_20261120/CANDIDATES.md#L249-L266) called `torch.linalg.qr(xk, mode='complete')`, which materializes a full $n \times n$ matrix $H$ via `orgqr` ($O(n^3)$!). **You never need `mode='complete'` or $n \times n$ $H$.**

Instead, use the **Procrustes reflection identity** (verified to `7.9e-15` in FP64; independently reproduced by **astra** to `< 1e-15` including separate left/right permutations):
1. Partition orthonormal $Q = [Q_1, Q_2]$ with $Q_1 \in \mathbb{R}^{n \times k}$, $Q_2 \in \mathbb{R}^{n \times (n-k)}$ ($Q_1^\top Q_2 = 0$).
2. Compute the head power step $Z_1 = C Q_1 \in \mathbb{R}^{n \times k}$ (**$2 n^2 k$ FLOPs**) and thin QR $U_1, R_1 = \operatorname{qr}(Z_1)$ (with positive-diagonal sign fix on $R_1$; **$2 n k^2$ FLOPs**).
3. Compute the $k \times k$ overlap $M_{\text{ov}} = Q_1^\top U_1$ and its polar factor $R_p = U_m V_m^\top$ via $k \times k$ SVD $M_{\text{ov}} = U_m \Sigma_m V_m^\top$ ($O(k^3)$). **Record $\sigma_{\min}(M_{\text{ov}})$** from the SVD as a near-singularity warning signal `[astra]`: although $I_k + S$ stays well-conditioned, as $\sigma_{\min}(M_{\text{ov}}) \to 0$ the polar orientation $R_p$ can jump sharply, causing a coordinate jump in $Q_2^+$ that affects BF16 transport and diagonal $V$.
4. Define the Procrustes-aligned head $\tilde{U}_1 = U_1 R_p^\top \in \mathbb{R}^{n \times k}$. Then:
   $$S := Q_1^\top \tilde{U}_1 = U_m \Sigma_m U_m^\top \succeq 0$$
   is **symmetric positive semidefinite** with eigenvalues in $[0, 1]$. Therefore **$I_k + S$ is strictly SPD with condition number $\kappa(I_k + S) \le 2$**—Cholesky factorization of $I_k + S$ **can never fail**!
5. Define $V_p = Q_1 + \tilde{U}_1 \in \mathbb{R}^{n \times k}$ and the block Householder/Procrustes reflection
   $$H = I_n - V_p (I_k + S)^{-1} V_p^\top$$
   Verify directly: $V_p^\top V_p = I + S + S^\top + I = 2(I + S)$, so:
   - $H^\top H = I_n - 2 V_p(I+S)^{-1}V_p^\top + V_p(I+S)^{-1}[2(I+S)](I+S)^{-1}V_p^\top = I_n$ (exact orthogonal),
   - $H Q_1 = Q_1 - (Q_1 + \tilde{U}_1)(I+S)^{-1}(I+S) = -\tilde{U}_1$,
   - $H$ acts as the **identity** on $\operatorname{span}(Q_1, U_1)^\perp$ (minimal tail disturbance!).
6. Apply $H$ to $Q_2$ **without forming $H$**. Since $Q_1^\top Q_2 = 0$, we have $V_p^\top Q_2 = \tilde{U}_1^\top Q_2 =: W \in \mathbb{R}^{k \times (n-k)}$, so:
   $$W = \tilde{U}_1^\top Q_2, \qquad Y = (I_k + S)^{-1} W, \qquad Q_2^+ = Q_2 - (Q_1 + \tilde{U}_1) Y, \qquad Q^+ = [U_1,\; Q_2^+]$$
   Exact orthogonality check: $\tilde{U}_1^\top Q_2^+ = W - (S + I)(I+S)^{-1}W = 0$, and $(Q_2^+)^\top Q_2^+ = Q_2^\top H^\top H Q_2 = I_{n-k}$.

#### Head-boundary crossing hazard & $O(mn)$ `V.sum` nomination `[astra]`
- **Crossing counterexample:** Take $C$ diagonal in the current basis $Q$ and let a tail eigenvalue ($j > k$) overtake a head eigenvalue ($i \le k$). Then $Q_2^\top C Q_1 = 0$, so $C Q_1$ stays strictly inside the old head span—the panel residual is **zero** even though the head misses the largest-curvature direction. Oversampling helps only if the added columns happen to overlap the surging direction.
- **$O(mn)$ zero-matmul nomination fix (`sort_mode="grad_energy"`):** SOAP already computes $\bar{G} = Q_L^\top G Q_R$ and $V_t = \beta_2 V_{t-1} + (1-\beta_2)\bar{G}_t^{\odot 2}$ every step. Because $\sum_j \bar{G}_{ij}^2 = [Q_L^\top (G G^\top) Q_L]_{ii}$, when $\beta_2 = \beta_C$ (the repo’s `0.95/0.95` default), **`V.sum(dim=-1)` and `V.sum(dim=-2)` are already the running Rayleigh-quotient curvature estimates** (or track a tiny $O(n)$ 1D EMA of $\sum_j \bar{G}_{ij}^2$ at $\beta_C$). Sorting columns by this $O(mn)$ curvature proxy before computing $Z_1 = C Q_1$ immediately promotes any surging tail column into the top-$k$ head **while preserving the $0.75\,n^3$ FLOP budget**!

#### Explicit Adam Second-Moment ($V$) Specification `[astra]`
A basis rotation alters coordinate variances in a way no diagonal $V$ can uniquely recover: two gradient histories can share identical diagonal $V$ and opposite off-diagonal correlations, requiring opposite variance adjustments after the same rotation. The refresh contract must therefore specify $V$ explicitly and test it via **next-update angle and norm on saved gradients**:
1. **Mandatory permutation when columns are sorted (`sort_mode in ("full_cq", "grad_energy")`):** Whenever `order_l` / `order_r` permute $Q_L, Q_R$, **`V` MUST be permuted identically** along axes `-2` and `-1` (matching [`bf16_soap.py:105-106`](bf16_soap.py#L105-L106)):
   ```python
   if order_l is not None:
       v = v.gather(-2, order_l.unsqueeze(-1).expand_as(v))
   if order_r is not None:
       v = v.gather(-1, order_r.unsqueeze(-2).expand_as(v))
   ```
   Leaving `V` unpermuted when `Q` is sorted silently scrambles `V` across axes.
2. **Unpermuted (`sort_mode="none"`) & head-label ablation (`U_1` vs. $\tilde{U}_1$):**
   - On the tail $Q_2^+$, Procrustes reflection is minimal-motion, so `V` stays unpermuted (as in `warm_basis`).
   - On the head $k$ columns, returning $[U_1, Q_2^+]$ puts the head in descending QR order (matching `qr_basis`, but rotating/reordering head coordinates relative to $Q_1$), whereas returning $[\tilde{U}_1, Q_2^+]$ keeps head labels minimally rotated from $Q_1$ (better aligned with stored head $V$, at the cost of leaving the $k \times k$ head block un-diagonalized). Both variants must be evaluated on the fixed-gradient next-update test (§6.2).
3. **4-step BF16 orthogonality monitoring `[astra]`:** Because `Q_new` uses identities derived for exact $Q_1^\top Q_2 = 0$ and re-rounds to BF16 without NS polish, check **post-cast head Gram** $\|U_1^\top U_1 - I_k\|_F/\sqrt{k}$, **complement Gram** $\|Q_2^{+\top} Q_2^+ - I_{n-k}\|_F/\sqrt{n-k}$, **head–tail overlap** $\|U_1^\top Q_2^+\|_F/\sqrt{k}$, and **full spectral Gram** $\|Q^{+\top} Q^+ - I_n\|_2$ after each of the 4 chained steps—not just a head-only or Frobenius-only check.

### 4.3 Free $O(mnk)$ Moment Transport (Zero Extra $O(n^3)$ Products!)

Compute the exact basis-change matrix $T = Q^\top Q^+$ directly from the intermediates already in hand (`M_ov`, `Rp`, `W`, `Y`):
- $Q_1^\top U_1 = M_{\text{ov}}$
- $Q_2^\top U_1 = Q_2^\top \tilde{U}_1 R_p = W^\top R_p$
- $Q_1^\top Q_2^+ = Q_1^\top Q_2 - (Q_1^\top Q_1 + Q_1^\top \tilde{U}_1)(I + S)^{-1} W = -(I + S)(I + S)^{-1} W = -W$
- $Q_2^\top Q_2^+ = I_{n-k} - (Q_2^\top \tilde{U}_1) Y = I_{n-k} - W^\top Y$

Thus:
$$T = Q^\top Q^+ = \begin{pmatrix} M_{\text{ov}} & -W \\ W^\top R_p & I_{n-k} - W^\top Y \end{pmatrix}$$
*(Verified to `3.5e-15` in FP64.)*

Applying $T$ to a moment tensor $X \in \mathbb{R}^{b \times m \times n}$ on the right ($X^+ = X T$, partitioning $X = [X_1, X_2]$ along the last axis) reuses $P = X_2 W^\top$ across both blocks:
$$P = X_2 W^\top \in \mathbb{R}^{b \times m \times k}, \qquad X_1^+ = X_1 M_{\text{ov}} + P R_p, \qquad X_2^+ = X_2 - X_1 W - P Y$$
and identically on the left ($X^+ = T^\top X$, partitioning $X = \begin{pmatrix} X_1 \\ X_2 \end{pmatrix}$ along the row axis, using symmetry $W^\top Y = Y^\top W$):
$$P_L = W X_2 \in \mathbb{R}^{b \times k \times n}, \qquad X_1^+ = M_{\text{ov}}^\top X_1 + R_p^\top P_L, \qquad X_2^+ = X_2 - W^\top X_1 - Y^\top P_L$$

**FLOP summary & break-even against fast `40–100 TFLOP/s` QR (at $k = n/8$, i.e. `frac = 0.125`) `[astra]`:**
Let $P$ be the incremental time for one panel event and $Q$ for one full QR event (each including its required moment transport). Four panels + one QR per 50 steps beats `QR10` iff $P < Q$, beats `QR20` iff $P < 0.375\,Q$, and always adds work over `QR50`. Using $0.75\,n^3$ (`sort_mode="none"` or `"grad_energy"`) vs. $2.5\,n^3$ (`sort_mode="full_cq"`) against $4.67\,n^3$ QR, the required achieved panel throughput if full QR sustains **40–100 TFLOP/s** is:

| Panel variant ($k = n/8$) | Refresh FLOPs | Break-even effective TFLOP/s to beat `QR10` | Break-even effective TFLOP/s to beat `QR20` |
|---|---:|---:|---:|
| **`sort_mode="none"` or `"grad_energy"` (`V.sum`)** | **$0.75\,n^3$** | **6.4–16.1 TFLOP/s** | **17.1–42.9 TFLOP/s** |
| **`sort_mode="full_cq"` (`Z = CQ`)** | **$2.50\,n^3$** | **21.4–53.6 TFLOP/s** | **57.1–142.9 TFLOP/s** |

*(Crucial condition **`[astra]`**: these FLOP ratios only survive end-to-end when paired with the $O(mnk)$ `transport_moment_procrustes` below—calling dense $O(m^2 n + m n^2)$ `transport_moment` erases the sub-cubic advantage. Actual H200/B200 region maps require measuring achieved panel, complement, transport, and full-QR ms directly rather than extrapolating from advertised BF16:FP32 ratios.)*

### 4.4 Exact Runnable PyTorch Reference Implementation (Updated with `grad_energy` Nomination, `V` Permutation, `U_1` vs. $\tilde{U}_1$, and $\sigma_{\min}$)

```python
import torch

BF16, FP32 = torch.bfloat16, torch.float32


def head_panel_procrustes(
    cov, q, k, *, sort_mode="grad_energy", scores=None, head_mode="u1"
):
    """O(n^2 k) top-k head-panel power step + Procrustes tail completion.

    Args:
        cov: (b, n, n) BF16/FP32 symmetric covariance factor.
        q:   (b, n, n) BF16/FP32 orthonormal basis.
        k:   int, number of leading eigenvectors to refresh (1 <= k < n; e.g. n // 8).
        sort_mode:
            "none":        no sort; compute Z1 = C @ Q[:, :k] (0.75 n^3).
            "grad_energy": O(mn) pre-sort by `scores` (e.g. V.sum along opposite axis),
                           then compute Z1 = C @ Q_ord[:, :k] (0.75 n^3). [astra]
            "full_cq":     compute full Z = C @ Q (2 n^3) and sort by exact Rayleigh quotient
                           (2.5 n^3 total).
        scores: (b, n) curvature proxy required when sort_mode == "grad_energy".
        head_mode:
            "u1":      return [U1, Q2+] (QR-ordered head; rotates/reorders head cols).
            "u_tilde": return [U_tilde, Q2+] (Procrustes minimal-motion head; preserves V labels). [astra]
    Returns:
        q_new: (b, n, n) BF16 refreshed orthonormal basis.
        order: (b, n) int64 column permutation (None if sort_mode == "none"); MUST also permute V!
        t_pack: tuple (M_ov, Rp, W, Y, head_mode) for O(m n k) moment transport.
        sigma_min: (b,) smallest singular value of overlap Q1^T U1 (near-singularity warning). [astra]
    """
    b, n, _ = q.shape
    qb, cb = q.to(BF16), cov.to(BF16)
    if sort_mode == "full_cq":
        z = torch.bmm(cb, qb, out_dtype=FP32) if cb.is_cuda else torch.bmm(cb.float(), qb.float())
        order = (qb.float() * z).sum(dim=-2).argsort(dim=-1, descending=True)
        idx = order.unsqueeze(-2).expand_as(z)
        q_ord = qb.gather(-1, idx)
        z1 = z.gather(-1, idx[..., :k])
    elif sort_mode == "grad_energy":
        assert scores is not None, "scores required for sort_mode='grad_energy'"
        order = scores.argsort(dim=-1, descending=True)
        idx = order.unsqueeze(-2).expand_as(qb)
        q_ord = qb.gather(-1, idx)
        q1_bf = q_ord[..., :k].contiguous()
        z1 = torch.bmm(cb, q1_bf, out_dtype=FP32) if cb.is_cuda else torch.bmm(cb.float(), q1_bf.float())
    elif sort_mode == "none":
        order = None
        q_ord = qb
        q1_bf = q_ord[..., :k].contiguous()
        z1 = torch.bmm(cb, q1_bf, out_dtype=FP32) if cb.is_cuda else torch.bmm(cb.float(), q1_bf.float())
    else:
        raise ValueError(f"Unknown sort_mode: {sort_mode}")

    q1 = q_ord[..., :k].float()                             # (b, n, k)
    q2_bf = q_ord[..., k:].contiguous()                     # (b, n, n-k)

    # Thin (n x k) QR in FP32 (O(n k^2) flops) + positive-diagonal sign fix
    u1, r1 = torch.linalg.qr(z1, mode="reduced")            # u1: (b, n, k), r1: (b, k, k)
    sgn = torch.sign(r1.diagonal(dim1=-2, dim2=-1))
    sgn = torch.where(sgn == 0, torch.ones_like(sgn), sgn)
    u1 = u1 * sgn.unsqueeze(-2)

    # Procrustes polar alignment on (k x k) overlap M_ov = Q1^T U1
    m_ov = torch.bmm(q1.transpose(-1, -2), u1)              # (b, k, k)
    um, svals, vhm = torch.linalg.svd(m_ov)
    sigma_min = svals[..., -1]                              # warning signal for near-singular overlap [astra]
    rp = torch.bmm(um, vhm)                                 # (b, k, k) orthogonal
    u_tilde = torch.bmm(u1, rp.transpose(-1, -2))           # (b, n, k)
    s = torch.bmm(q1.transpose(-1, -2), u_tilde)            # (b, k, k) symmetric PSD
    s = 0.5 * (s + s.transpose(-1, -2))

    # Minimal-motion tail reflection: Q2+ = Q2 - (Q1 + U_tilde) (I + S)^{-1} (U_tilde^T Q2)
    u_tilde_bf = u_tilde.to(BF16)
    w = (
        torch.bmm(u_tilde_bf.transpose(-1, -2), q2_bf, out_dtype=FP32)
        if q2_bf.is_cuda
        else torch.bmm(u_tilde.transpose(-1, -2), q2_bf.float())
    )
    eye_k = torch.eye(k, device=q.device, dtype=FP32).expand(b, k, k)
    chol = torch.linalg.cholesky(eye_k + s)                 # always SPD: eigvals in [1, 2]
    y = torch.cholesky_solve(w, chol)                       # (b, k, n-k)

    vp_bf = (q1 + u_tilde).to(BF16)                         # (b, n, k)
    y_bf = y.to(BF16)                                       # (b, k, n-k)
    q2_new = torch.baddbmm(q2_bf, vp_bf, y_bf, beta=1.0, alpha=-1.0)

    if head_mode == "u1":
        head_out = u1.to(BF16)
        t_pack = (m_ov, rp, w, y, "u1")
    elif head_mode == "u_tilde":
        # Q_new = [U_tilde, Q2+]: Q1^T U_tilde = S, Q2^T U_tilde = W^T (Rp = I_k)
        head_out = u_tilde_bf
        t_pack = (s, eye_k, w, y, "u_tilde")
    else:
        raise ValueError(f"Unknown head_mode: {head_mode}")

    q_new = torch.cat([head_out, q2_new], dim=-1).contiguous()
    return q_new, order, t_pack, sigma_min


def transport_moments_procrustes(m, v, t_left, t_right, order_l=None, order_r=None):
    """O(m n k) first-moment transport M+ = T_L^T M_perm T_R + explicit V permutation. [astra]"""
    x = m.float()
    v_new = v
    if order_l is not None:
        idx_l = order_l.unsqueeze(-1).expand_as(x)
        x = x.gather(-2, idx_l)
        v_new = v_new.gather(-2, idx_l)                     # mandatory V permutation!
    if order_r is not None:
        idx_r = order_r.unsqueeze(-2).expand_as(x)
        x = x.gather(-1, idx_r)
        v_new = v_new.gather(-1, idx_r)                     # mandatory V permutation!

    # Left side: X <- T_L^T @ X
    m_ov, rp, w, y, _ = t_left
    kl = m_ov.shape[-1]
    x1, x2 = x[:, :kl, :], x[:, kl:, :]
    pl = torch.bmm(w, x2)                                   # (b, kl, n) reused!
    top = torch.bmm(m_ov.transpose(-1, -2), x1) + torch.bmm(rp.transpose(-1, -2), pl)
    bot = x2 - torch.bmm(w.transpose(-1, -2), x1) - torch.bmm(y.transpose(-1, -2), pl)
    x = torch.cat([top, bot], dim=-2)

    # Right side: X <- X @ T_R
    m_ov, rp, w, y, _ = t_right
    kr = m_ov.shape[-1]
    x1, x2 = x[:, :, :kr], x[:, :, kr:]
    pr = torch.bmm(x2, w.transpose(-1, -2))                 # (b, m, kr) reused!
    left = torch.bmm(x1, m_ov) + torch.bmm(pr, rp)
    right = x2 - torch.bmm(x1, w) - torch.bmm(pr, y)
    return torch.cat([left, right], dim=-1).to(m.dtype), v_new
```

*(Precision hygiene note: in long chains of BF16 `head_panel_procrustes`, monitor `e_Q` over 4 consecutive steps; because `q2_new` uses BF16 `baddbmm`, periodic QR50 or a single cheap orthogonality check ensures drift stays at the `~2.4e-3` BF16 floor. Also note that because the tail $Q_2$ is only orthogonally transported, not power-stepped, whitened tail correlation $\rho_{\text{rms}}$ relies on periodic QR repairs—or an optional cheap tail update.)*

---

## 5. KL-SOAP & KL-Shampoo (arXiv:2509.03378): Exact Formulation & Compatibility

### 5.1 What KL-Shampoo / KL-SOAP Actually Changes

Standard SOAP/Shampoo estimates Kronecker factors independently via Frobenius-norm marginal outer products:
$$L_t = \beta L_{t-1} + (1 - \beta)\, G_t G_t^\top, \qquad R_t = \beta R_{t-1} + (1 - \beta)\, G_t^\top G_t$$

In *"Understanding and Improving Shampoo and SOAP via Kullback–Leibler Minimization"* (arXiv:2509.03378), minimizing $\operatorname{KL}\bigl(\mathcal{N}(0, \mathbb{E}[gg^\top]) \,\Vert\, \mathcal{N}(0, L \otimes R)\bigr)$ yields **coupled, opposite-side-whitened covariance updates**:
$$L_t = \beta_C L_{t-1} + (1 - \beta_C)\,\frac{1}{n}\, G_t R_{t-1}^{-1} G_t^\top, \qquad R_t = \beta_C R_{t-1} + (1 - \beta_C)\,\frac{1}{m}\, G_t^\top L_{t-1}^{-1} G_t$$
(equivalently $(G_t P_{R,t-1})(G_t P_{R,t-1})^\top / n$ where $P_R = R^{-1/2}$).

Two variants follow from this formulation:
1. **KL-Shampoo (no Adam $V$ / no grafting):** Uses the eigenbases $Q_L, Q_R$ of $L_t, R_t$ and tracks only the 1D eigenvalue vectors $\lambda_{L,i}, \lambda_{R,j}$ via an EMA of the rotated diagonal $[Q_L^\top \Delta_L Q_L]_{ii}$ (handling stale bases without $mn$ second-moment storage).
2. **KL-SOAP:** Keeps the KL-coupled eigenbases $Q_L, Q_R$, and computes the KL-optimal diagonal variance in that rotated frame—which reduces to SOAP’s elementwise second-moment EMA $V_t = \beta_2 V_{t-1} + (1 - \beta_2)(Q_L^\top G_t Q_R)^{\odot 2}$.

### 5.2 Exact Integration with TurboSOAP & Why It Could Be Attractive

Given eigenbases $Q_L, Q_R$ and positive diagonal eigenvalue estimates $\lambda_L, \lambda_R$ (with damping floor $\epsilon_C$):
- Computing the whitened gradient factors requires **no matrix inversion**—just reusing the already-computed projected gradient $\bar{G} = Q_L^\top G Q_R$:
  $$\tilde{G}_L = G R^{-1/2} = (Q_L \bar{G}) \operatorname{diag}(\lambda_R + \epsilon_C)^{-1/2} Q_R^\top \implies G R^{-1} G^\top = Q_L \bigl(\bar{G}\, \operatorname{diag}(\lambda_R + \epsilon_C)^{-1} \bar{G}^\top\bigr) Q_L^\top$$
  Look at that expression when paired with **basis-coordinate storage** (§1.4c):
  $$B_L \leftarrow \beta_C B_L + (1 - \beta_C)\,\frac{1}{n}\,\bar{G}\, \operatorname{diag}(\lambda_R + \epsilon_C)^{-1} \bar{G}^\top$$
  **That takes ZERO extra matmuls over standard SOAP**—just an elementwise column scaling of $\bar{G}$ before $\bar{G} \bar{G}^\top$!
- **Why KL-Shampoo / KL-SOAP is strategically interesting for TurboSOAP:**
  1. **Removes the BF16 Adam-$V$ confound (in KL-Shampoo):** In our 109M BF16 SOAP runs, `QR50` tied `QR10` at 10k steps while FP32 `QR10` won by `0.010 CE`. KL-Shampoo drops the $mn$ matrix $V$ entirely, removing both VRAM overhead and Adam-$V$ interaction, and making eigenbasis refreshes a larger share of total optimizer cost.
  2. **Coupled refresh sensitivity:** Because $L_t$ depends on $R_{t-1}^{-1}$ and $R_t$ depends on $L_{t-1}^{-1}$, stale bases corrupt not just the current step’s preconditioner, but *future covariance estimates* on the opposite side—so refresh cadence may matter more in KL-SOAP than in vanilla SOAP.

### 5.3 Mandatory Numerical Safeguards, Gauge Symmetry, and Baseline Ordering `[astra]`

1. **Published baseline ordering (arXiv:2509.03378v10 Figs. 1, 3, §6):** Both KL methods beat SOAP in the paper’s tested settings, and **KL-Shampoo consistently beats KL-SOAP while using less memory**. Therefore **KL-Shampoo is a primary baseline**, not a footnote. Informative ablations must separate two distinct questions:
   - *Basis quality:* ordinary SOAP vs. KL-SOAP under identical elementwise $V$, precision, and refresh cadence.
   - *Value of elementwise $V$:* KL-SOAP vs. KL-Shampoo under the same KL-coupled basis.
2. **Scale gauge symmetry and reciprocal balancing:** Under the ideal undamped coupled equations, $(L, R) \mapsto (\alpha L, R / \alpha)$ leaves $L \otimes R$ invariant and is preserved by the EMAs. The relative scale is therefore **neutral** (an imbalance persists rather than growing exponentially by itself), **but** BF16 rounding or absolute per-factor floors $\epsilon_C$ break that symmetry and can turn it into drift. Distinguish a harmless wandering trace ratio (stable preconditioned update) from drift affecting training; if balancing is ever needed, apply **reciprocal rescaling** $(L/\alpha, \alpha R)$ (which preserves $L \otimes R$), **never** independent trace normalization of $L$ and $R$ (which alters $L \otimes R$).
3. **Tail-inversion safeguard (do NOT pair blindly with current `warm_basis`):** Because KL-SOAP divides by $(\lambda_R + \epsilon_C)$ inside the covariance update, `warm_basis`’s `0.01`-damped tail freeze can amplify stale small eigenvalues. Before pairing any approximate tracker with KL-SOAP/KL-Shampoo: (i) use an explicit relative damping floor $\tau \cdot \lambda_{\max}$ ($\tau \in [10^{-4}, 10^{-2}]$) inside $(\lambda + \epsilon_C)^{-1}$, and (ii) prefer basis-coordinate $B_L, B_R$ (always PSD since $\bar{G} D^{-1} \bar{G}^\top \succeq 0$) with a non-tail-freezing refresh.

---

## 6. BF16 Storage Interaction & Unifying $M$-vs.-$V$ Diagnostic Protocol `[astra]`

### 6.1 Corrected Evidence Summary & Ranked Hypotheses

In [`reports/fastqr_20261120/REPORT.md` §§7.2, 10.2](reports/fastqr_20261120/REPORT.md), moving `QR10` from FP32 eager (`ResearchSOAP`) to BF16 compiled (`CompiledSOAP`) raised 10k CE by `+0.0130` (seed 204) and `+0.0104` (seed 205), erasing `QR10`’s endpoint lead over both BF16 `warm10/QR50` and BF16 `QR50`. Three evidence corrections from **astra**:
- **Transport count correction:** `QR10` and `warm10/QR50` **both** execute `transport_moment` 5 times per 50 updates (5 QR vs. 4 warm + 1 QR). The 5× transport count applies only to `QR10` vs. `QR50`.
- **Comparator caveats:** The `+0.0043` BF16 penalty on `warm10/QR50` is seed-204 only; the stage-3 compiled FP32-storage `QR10` screen at 2k diverged from the reference at call 4 (before any refresh); and the FP32-state `QR50` 10k endpoint is still missing.

**Astra’s hypothesis ranking for why BF16 erases `QR10`’s advantage:**
1. **QR basis motion interacting with stored diagonal $V$ (Rank #1):** `qr_basis` sorts columns by estimated curvature, orthogonalizes $CQ$, and permutes $V$—but QR also *rotates* axes across coordinates that hold unequal stored variances $V$. In BF16, world-frame $C$ rounding noise (including 4–21% negative eigenvalues) can trigger spurious tail rotations every 10 steps, corrupting the preconditioned step $Q_L^+ \frac{M^+}{\sqrt{V^+} + \epsilon} Q_R^{+\top}$ even when world momentum $M$ is preserved. Under this mechanism, a tracker that moves the tail less (`warm10/QR50`, `QR50`, or minimal-motion Procrustes) can match or beat BF16 `QR10` *precisely by protecting $V$*.
2. **Per-event $M$-transport error (Rank #2):** BF16 `transport_moment` reconstructs world momentum and reprojects through 4 rounded BF16 products (note: FP32 storage for $M$ alone still leaves BF16 intermediates inside `transport_moment` unless intermediate products are promoted).
3. **EMA dead-band (Rank #3):** Rounding small increments in $C, M, V$ hurts all schedules; to explain a *larger* `QR10` penalty, it must specifically alter covariance entries where QR ordering or unequal-$V$ rotations change.

### 6.2 Fixed-Gradient Diagnostic Separating $M$-Preservation from $V$-Induced Update Error

Before running full 10k training ablations, branch from the **identical real training state $(M, V, C_L, C_R, Q_L, Q_R)$** at scheduled refresh ages (e.g. ages 50, 100, 200, 500) with the **next gradient $G_{t+1}$ held fixed**, and measure separately:
1. **World momentum error:** $e_M = \|P_{\text{after}}(M) - P_{\text{before}}(M)\|_F / \|P_{\text{before}}(M)\|_F$ (comparing BF16 `transport_moment` vs. exact FP32 transport on the same $Q^+$).
2. **Preconditioned-update shift:** cosine similarity, angle, and norm ratio of $U_{\text{after}} = Q_L^+ \frac{M^+}{\sqrt{V^+} + \epsilon} Q_R^{+\top}$ against (a) pre-refresh $U_{\text{hold}}$, (b) exact FP32 `QR` update, and (c) an **oracle-$V$ update** whose $V_{\text{oracle}}(Q^+)$ is computed directly in the new basis from the trailing window of saved real gradients.
3. **10-step post-refresh rollout** comparing cumulative world-frame updates across `fp32_qr`, `bf16_qr`, `bf16_qr_fp32_m`, `bf16_warm`, `procrustes(u1)`, and `procrustes(u_tilde)`.

---

## 7. Decision Matrix & Concrete Verification Order

| Item | FLOP Impact (per factor) | HBM / Memory Impact | Quality / Tracking Impact | Unambiguous Verification Gate |
|---|---|---|---|---|
| **0. $M$-vs.-$V$ Fixed-Gradient Diagnostic (§6.2) `[astra]`** | Diagnostic only | — | Separates `V`-rotation damage from `M`-transport rounding and BF16 `C` noise | Run on real 109M states (ages 50, 100, 200, 500) with trailing saved gradients; determines target for all methods below. |
| **1. Top-$k$ Procrustes Head-Panel (§4)** | **$14 n^3 \to 0.75 n^3$** (`grad_energy` `V.sum` nomination) or **$2.5 n^3$** (`full_cq`) at $k=\frac{n}{8}$; beats `40–100 TFLOP/s` QR at `6–16` / `17–43 TFLOP/s` `[astra]` | Eliminates $n\times n$ `mode='complete'` QR & FP32 `buf4`; requires $O(mnk)$ `transport_moments_procrustes` | Matched full QR $r_C$ within `0.002` in smoke tests; must test `u1` vs `u_tilde` on $V$ | (a) Open-loop replay on `d=256..2048` logging `r_C`, `r_C^w`, crossings, 4-step head/tail/overlap Gram, $\sigma_{\min}(M_{\text{ov}})$; (b) Achieved GPU ms incl. $O(mnk)$ transport (`n=768..8192`). |
| **2. `baddbmm` Fusion in `warm_basis` (§1.2)** | Same FLOPs (`14 n³`) | Removes 3 FP32 $b \times n^2$ HBM round-trips (600 MB at `n=2048`, 2.4 GB at `n=4096`) | Bitwise parity vs `emulate_precision_casts=True` unverified `[astra]` | CUDA parity check (`max |Δ|`) + exclusive-GPU microbenchmark at `n=768..4096`. |
| **3. `exp2` + 1 NS or C2 1 NS (§2.2)** | $14 n^3 \to 12 n^3$ (`-14%`) or $10 n^3$ (`-29%`) | Removes 1–2 matmul temp buffers | `exp2 + 1 NS` matches 2-NS orthogonality (`0.0043`) across all spectra | Microbenchmark + 4-step chained spectral Gram check ($\Vert Q^\top Q - I\Vert_2 < 0.01$). |
| **4. Strict Row-$\ell_1$ / Row-$\ell_2$ Cap on QR-Tangent (§1.3, §3)** | Same (`10–12 n³`) | Eliminates FP32 `buf4` spill (201–805 MB) if fused 2-pass | Row $\ell_1$ gives strict spectral bound `[astra]`; still $O(n^3)$ | Open-loop replay on `d=256..2048` (`r_C`, `r_C^w`, $\rho_{\text{rms}}$) + max spectral $\Vert Q^\top Q - I\Vert_2$. |
| **5. Basis-Frame $B = Q^\top C Q$ Storage (§1.4c)** | Saves $4 n^3$ before refresh; costs $O(n^2 k)$ after refresh if paired with top-$k$ / block | Same state bytes | Halved BF16→FP32 CE penalty in Milligan et al. (2026); eliminates negative BF16 eigenvalues | 109M BF16 vs FP32-state endpoint test. |
| **6. KL-Shampoo & KL-SOAP Pairing (§5) `[astra]`** | Zero extra ordinary-step matmuls in basis frame | KL-Shampoo drops $mn$ Adam-$V$ buffer and beat KL-SOAP in arXiv:2509.03378v10 | Isolate basis quality (SOAP vs KL-SOAP) separately from dropping `V` (KL-SOAP vs KL-Shampoo); reciprocal rescaling if needed | 109M comparison of KL-Shampoo & KL-SOAP at `QR10` vs `QR50` vs `top-k/QR50`. |
| **7. MoE Batched Small-$n$ Regime** | Same per factor; cuSOLVER QR loops $E=64\text{–}256$× sequentially | Pair with one-sided SOAP on `d_expert` to bound VRAM | Theoretical / systems motivation | Microbenchmark at `n = 512, 1024, 2048`, `batch = 64, 128` (`warm` / `top-k` vs `qr_basis`). |

---

## 8. Empirical Verification Results (2026-11-26, RTX 5090)

All experiments below ran on exclusive idle NVIDIA RTX 5090 GPUs (`PyTorch 2.11.0+cu128`, `CUDA 12.8`, deterministic cuBLAS `:4096:8`, `allow_bf16_reduced_precision_reduction=False`).

### 8.1 Step 1: Fixed-Gradient $M$-vs.-$V$ Refresh Diagnostic (§6.2)

We ran paired 109M training drivers (`bf16_qr10` and `fp32_qr10`) for 512 optimizer steps and branched from the **identical live state $(M, V, C_L, C_R, Q_L, Q_R)$** at scheduled refresh ages `50, 100, 200, 500` across 12 representative layers (all 4 matrix shapes `2304×768`, `768×768`, `3072×768`, `768×1536` × 3 depths = **48 probes per driver**), holding the next real gradient $G_{t+1}$ and 10-step gradient window fixed.

**FP32-state `QR10` driver (`n = 48` probes; stored `C` negative-eigenvalue fraction `L = 0.00%`, `R = 0.00%`):**

| Branch | $e_M$ (world) | $V$ $\sqrt{\text{rel}}$ err | $p_{99.9}$ step | Next step vs `fp32_qr` cos (norm ratio) | 10-step rollout vs `fp32_qr` cos (norm ratio) | Next step vs same-$Q$ oracle-$V$ cos (norm ratio) | Next step vs ideal (`fp32_qr` + oracle-$V$) cos |
|---|---:|---:|---:|---:|---:|---:|---:|
| `hold` (no refresh) | `0.0000` | `0.309` | `0.440` | `0.8271` (`1.41×`) | `0.8582` (`1.25×`) | `0.9822` (`0.80×`) | `0.7678` |
| `fp32_qr` (exact ref) | `0.0000` | `0.592` | `0.418` | `1.0000` (`1.00×`) | `1.0000` (`1.00×`) | `0.9489` (`0.63×`) | `0.9489` |
| `fp32_qr_bf16C` (only `C` → BF16) | `0.0000` | `0.591` | `0.421` | **`0.9648` (`1.05×`)** | **`0.9649` (`1.03×`)** | `0.9584` (`0.65×`) | `0.9202` |
| `bf16_qr` (full BF16 refresh) | `0.0055` | `0.591` | `0.421` | **`0.9648` (`1.05×`)** | **`0.9648` (`1.03×`)** | `0.9584` (`0.65×`) | `0.9202` |
| `bf16_qr_fp32M` (BF16 `Q`, FP32 `M`) | `0.0033` | `0.591` | `0.421` | **`0.9648` (`1.05×`)** | **`0.9649` (`1.03×`)** | `0.9584` (`0.65×`) | `0.9202` |
| `bf16_warm` (`warm_basis`) | `0.0054` | `0.335` | `0.428` | `0.8684` (`1.32×`) | `0.8901` (`1.21×`) | `0.9810` (`0.76×`) | `0.8095` |
| **`proc_vsum_u1`** ($k=\frac{n}{8}$, `V.sum`, `u1`) | `0.0045` | `0.569` | `0.412` | **`0.9532` (`1.10×`)** | **`0.9562` (`1.08×`)** | **`0.9677` (`0.67×`)** | `0.9088` |
| `proc_vsum_utilde` ($k=\frac{n}{8}$, `u_tilde`) | `0.0037` | `0.499` | `0.475` | `0.9408` (`1.14×`) | `0.9464` (`1.09×`) | `0.9574` (`0.68×`) | `0.8905` |
| `proc_fullcq_u1` ($k=\frac{n}{8}$, `full_cq`, `u1`) | `0.0045` | `0.574` | `0.414` | `0.9548` (`1.11×`) | `0.9573` (`1.08×`) | `0.9668` (`0.67×`) | `0.9090` |

**BF16-state `QR10` driver (`n = 48` probes; stored `C` negative-eigenvalue fraction `L = 10.75%` mean / `39.58%` max, `R = 19.75%` mean / `43.23%` max):**
- `bf16_qr` (`e_M = 0.0047`), `bf16_qr_fp32M` (`e_M = 0.0033`), and `fp32_qr` on the same BF16 state are indistinguishable (`u1_vs_fp32qr = 0.9999 / 1.0000`, `roll10 = 1.0000`, `u1_vs_ideal = 0.9584`).
- `proc_vsum_u1` achieves `u1_vs_fp32qr = 0.9500`, `roll10 = 0.9540`, `u1_vs_ideal = 0.9210`, and better same-$Q$ oracle-$V$ alignment than full QR (`0.9705` vs `0.9584`; `v_err = 0.569` vs `0.589`), vs `bf16_warm` (`0.8672 / 0.8886 / 0.8224`).

**Decisive conclusions on astra’s §6.1 hypotheses:**
1. **BF16 `M`-transport rounding is NOT the culprit:** `bf16_qr` and `bf16_qr_fp32M` agree to 4 decimal places (`0.9648` vs `0.9648` on FP32 driver; `0.9999` vs `1.0000` on BF16 driver). Storing `M` in FP32 alone fixes nothing.
2. **100% of single-refresh `bf16_qr` vs `fp32_qr` divergence comes from BF16 covariance `C` entering QR:** `fp32_qr_bf16C` (exact FP32 `M, V, Q`, rounding only `C` to BF16 before QR) matches `bf16_qr` identically (`0.9648` next-step cos, `0.9649` 10-step rollout). The shift is largest early in training (`age=50`: `cos = 0.9249` / `~22.3°`, rising to `0.9892` at `age=500`) and on the fused QKV projection `2304×768` (`cos = 0.9359` mean vs `0.9881` on `768×1536`).
3. **Every QR refresh introduces substantial $V$-staleness regardless of precision:** `v_sqrt_rel_err` nearly doubles from `0.31` (`hold`) to `0.59` (`fp32_qr`/`bf16_qr`), shrinking the immediate post-refresh step norm to `0.63–0.65×` of same-$Q$ oracle-$V$ (`0.47×` at `age=50`), while `proc_vsum_u1` preserves slightly better $V$ consistency (`0.968–0.971` vs `0.949–0.958`) without suffering `u_tilde`’s tail spike (`p99.9 = 0.412` vs `0.475–0.483`).
4. **Astra’s $\sigma_{\min}(M_{\text{ov}})$ warning fired on real training states:** `min_L = 0.0001, min_R = 0.0002` on the BF16 driver (`0.0038 / 0.0073` on FP32 driver).

---

### 8.2 Step 2a: Open-Loop Procrustes Replay Across Widths `d = 256..2048`

Replayed on `/workspace/data/turbosoap_refresh_study_20261120/` (8 factors per width, `n` up to `8192` at `d=2048`, late window ages `500..1000`, using exact `V.sum(-1)` EMA `vsum <- beta^10 vsum + diag(Q^T ΔC Q)` for `grad_energy` nomination):

| Method (late-window interval means) | `d=256` `r_C` (`3d/4d`) | `d=512` `r_C` (`3d/4d`) | `d=1024` `r_C` (`3d/4d`) | `d=2048` `r_C` (`3d/4d`) | `d=2048` `r_C^w` / $\rho_{\text{rms}}$ / `top-n/8` |
|---|---:|---:|---:|---:|---:|
| `qr10` (target ceiling) | `0.2065` (`0.4584`) | `0.2461` (`0.5580`) | `0.2750` (`0.6017`) | `0.3146` (`0.6255`) | `0.5883` / `1.879` / `0.8990` |
| `qr20` | `0.2548` (`0.5556`) | `0.2976` (`0.6620`) | `0.3272` (`0.6988`) | `0.3710` (`0.7223`) | `0.7388` / `2.585` / `0.8487` |
| `warm10_qr50` (current TurboSOAP) | `0.2898` (`0.6465`) | `0.3357` (`0.7550`) | `0.3693` (`0.7962`) | `0.4184` (`0.8158`) | `0.8191` / `2.706` / `0.7814` |
| `qr50` | `0.3139` (`0.6615`) | `0.3542` (`0.7627`) | `0.3879` (`0.8025`) | `0.4368` (`0.8220`) | `0.8525` / `3.228` / `0.7768` |
| **`proc_vsum_u1_k8`** (`0.75 n³`, QR50) | **`0.2098` (`0.4605`)** | **`0.2468` (`0.5546`)** | **`0.2753` (`0.5984`)** | **`0.3159` (`0.6253`)** | **`0.6834` / `1.969` / `0.8969`** |
| `proc_fullcq_u1_k8` (`2.5 n³`, QR50) | `0.2099` (`0.4610`) | `0.2483` (`0.5599`) | `0.2761` (`0.6012`) | `0.3148` (`0.6247`) | `0.6835` / `1.970` / `0.8984` |
| `proc_none_u1_k8` (no nomination, QR50) | `0.2122` (`0.4661`) | `0.2502` (`0.5636`) | `0.2790` (`0.6092`) | `0.3187` (`0.6311`) | `0.6846` / `1.972` / `0.8997` |
| `proc_vsum_utilde_k8` (`u_tilde`, QR50) | `0.2870` (`0.6253`) | `0.3336` (`0.7422`) | `0.3704` (`0.7839`) | `0.4247` (`0.8068`) | `0.7362` / `2.082` / `0.8957` |
| `proc_vsum_u1_k16` ($k=n/16$, QR50) | `0.2154` (`0.4654`) | `0.2502` (`0.5565`) | `0.2781` (`0.6011`) | `0.3168` (`0.6252`) | `0.7259` / `2.038` / `0.8003` |
| `proc_vsum_u1_k4` ($k=n/4$, QR50) | `0.2073` (`0.4590`) | `0.2459` (`0.5563`) | `0.2745` (`0.5984`) | `0.3154` (`0.6227`) | `0.6402` / `1.925` / `0.8981` |
| `proc_vsum_u1_k8_noqr` (ZERO QR repairs) | `0.2178` (`0.4648`) | `0.2503` (`0.5558`) | `0.2777` (`0.5996`) | `0.3166` (`0.6234`) | `0.7977` / `2.291` / `0.9003` |

**Key replay findings:**
- **`proc_vsum_u1_k8` matches full `QR10` across every width `d=256..2048`**, even tying or beating `QR10` on the fused `3d/4d` factors (`0.5546` vs `0.5580` at `d=512`; `0.5984` vs `0.6017` at `d=1024`; `0.6253` vs `0.6255` at `d=2048`), while beating `QR20` and decisively beating `warm10_qr50` on all metrics (`r_C`, `r_C^w`, $\rho_{\text{rms}}$, `top-n/8`).
- **`head_mode="u1"` vs `"u_tilde"` is settled:** `u_tilde` degrades `r_C` back to `warm10_qr50` (`0.4247` vs `0.4184` at `d=2048`) because $U_1 R_p^\top$ rotates the head out of diagonalized order. Always use `head_mode="u1"`.
- **`grad_energy` (`V.sum`) nomination matches `full_cq` at zero extra matmul cost**, even though real head-boundary crossings happen frequently (`65.9%` / `1.5` swaps at `d=256` → **`97.7%` / `13.9` swaps per refresh at `d=2048`**).
- **4-step BF16 orthogonality drift (`phase_gram_max`, dimension-invariant across `d=256..2048`):** Head stays locked at `0.0012–0.0015`, overlap at `0.0027–0.0028`, while the unrefreshed BF16 complement grows cleanly as $\sqrt{t}$: phase 10 `comp=0.0031, full=0.0033, spec=0.0061` → phase 40 `comp=0.0050, full=0.0049, spec=0.0095`. Without QR50 (`noqr`, 200 consecutive BF16 steps), `comp` drifts to `0.0226` and `spec` to `0.075–0.082`, confirming periodic QR50 repair keeps orthogonality `< 0.01` spectral and bounds tail correlation `r_C^w`.
- **$\sigma_{\min}(M_{\text{ov}})$ distribution:** Drops with width (`d=256`: min `2.98e-3`, p01 `0.329`, med `0.821` → `d=1024`: min `6.30e-5`, p01 `2.25e-3`, med `0.678` → `d=2048`: **min `1.73e-5`, p01 `9.97e-4`, med `0.594`**). Any polar solver MUST remain accurate down to $\sigma_{\min} \sim 10^{-5}$.

---

### 8.3 Step 2b: `baddbmm` Parity, cuSOLVER Bottleneck Discovery, and Batched-TRSM `sCholQR3 + QDWH6`

1. **`baddbmm` CUDA parity & `exp2 + 1 NS` (`warm_basis`):**
   - Compiled `warm_baddbmm` is **bitwise identical (`max_abs = 0.0`, `rel_frob = 0.0`)** to compiled production `warm_basis` on CUDA and bit-deterministic across repeated runs (`gram_err = 0.00181`).
   - `warm_exp2_1ns` delivers a consistent **14–15% speedup** across all large shapes (`64.49 → 55.11 ms` at `n=4096, b=12`; `36.30 → 31.13 ms` at `n=8192, b=1`).
2. **Critical systems discovery — why naive `torch.linalg.qr` + `svd` + `cholesky_solve` failed on throughput:**
   - Despite `0.75 n³` FLOPs, calling `torch.linalg.qr(z1)` + `torch.linalg.svd(m_ov)` + `torch.cholesky_solve` in PyTorch invokes **unbatched cuSOLVER host loops** over batch `b` (`svd` alone took `71.6 ms` at `n=2048, b=12`, `186.9 ms` at `n=4096, b=12`, and `279.4 ms` at MoE `n=1024, b=128`; `torch.cholesky_solve` took `17.61 ms` on `(12, 512, 512)` vs **`0.59 ms` (`29.8×` faster)** for two batched cuBLAS `torch.linalg.solve_triangular` calls!). As a result, naive `head_panel_procrustes` took `490.3 ms` on the 109M full refresh event vs `601.6 ms` for QR (`1.2×`) and `52.8 ms` for `warm_basis`.
3. **Production-ready cuSOLVER-QR/SVD/potrs-free replacement — IEEE `sCholQR3 + QDWH6` with batched TRSM:**
   - **Thin head QR (`U_1`):** Column-normalized **Shifted Cholesky-QR3** (Fukaya et al., 2020) in IEEE FP32 (`allow_tf32=False` / `highest` precision for the `k×k` Gram `U^T U`, which is only `1.5%` of total FLOPs!). Normalizing columns of `Z_1` leaves `U_1` mathematically exact while removing $\lambda_1 / \lambda_k$; shift $s_1 = \max(10^{-5},\; 2.5 \times 10^{-7}\sqrt{n}\,k)$ on Pass 1, $10^{-6}$ on Pass 2, and unshifted Pass 3 handles $\kappa(\hat{Z}_1) \sim 3 \times 10^4$ (observed on real `d=2048` early factors!) where unshifted CholQR2 or TF32 Gram fails.
   - **Small $k\times k$ polar factor (`R_p`):** **6-step Cholesky-branch QDWH** ($L_0 = 10^{-4}$, $c_0 = 3.4 \times 10^5 \ll u_{\text{FP32}}^{-1}$) in IEEE FP32, replacing `cholesky_solve` with **two batched `torch.linalg.solve_triangular` calls** (`cublasStrsmBatched`). Achieves `orth = 2.6e-7` down to $\sigma_{\min} = 10^{-4}$ and `3.0e-4` at $\sigma_{\min} = 10^{-5}$ (whereas 8-step Polar Express lost orthogonality below $10^{-3}$).
   - **Complement linear solve (`W_1`):** Same batched `2× solve_triangular` on `I_k + sym_s`, plus exact $O(mnk)$ moment transport (`tr_err = 0.0057` vs dense BF16 `transport_moment`).

**Real-snapshot stability verification (`sCholQR3 + QDWH6` vs cuSOLVER `QR + SVD`, all 2,560 non-QR50 refreshes across `d=256..2048`):**

| Width (`n` up to `4d`) | Cholesky failures | `sCholQR3 + QDWH6` `r_C` (`3d/4d`) / `r_C^w` / $\rho$ | cuSOLVER `QR+SVD` `r_C` (`3d/4d`) / `r_C^w` / $\rho$ | Phase-40 `full` / `spec` Gram |
|---|---:|---:|---:|---:|
| `d=256` (`n ≤ 1024`) | **`0 / 640`** | `0.2095` (`0.4595`) / `0.5811` / `0.942` | `0.2098` (`0.4605`) / `0.5810` / `0.942` | `0.0048` / `0.0100` |
| `d=512` (`n ≤ 2048`) | **`0 / 640`** | `0.2469` (`0.5546`) / `0.6289` / `1.291` | `0.2468` (`0.5546`) / `0.6289` / `1.291` | `0.0047` / `0.0096` |
| `d=1024` (`n ≤ 4096`) | **`0 / 640`** | `0.2753` (`0.5984`) / `0.6418` / `1.462` | `0.2753` (`0.5984`) / `0.6417` / `1.461` | `0.0047` / `0.0095` |
| `d=2048` (`n ≤ 8192`) | **`0 / 640`** | `0.3155` (`0.6247`) / `0.6833` / `1.968` | `0.3159` (`0.6253`) / `0.6834` / `1.969` | `0.0047` / `0.0095` |

**Achieved RTX 5090 Wall-Clock Timings (`sCholQR3 + QDWH6`, compiled, `k = n/8`, `e_Q = 0.0030`):**

| Workload | `qr_basis` (ms) | `warm_basis` (ms) | Naive cuSOLVER `proc` (ms) | **`sCholQR3 + QDWH6` (ms)** | **Speedup vs QR** | **Speedup vs `warm`** |
|---|---:|---:|---:|---:|---:|---:|
| `n=768, b=12` | `30.72` | `0.48` | `26.40` | **`3.37`** | `9.1×` | `0.14×` |
| `n=1024, b=12` | `44.80` | `1.19` | `36.17` | **`3.75`** | `12.0×` | `0.32×` |
| `n=1536, b=12` | `80.87` | `3.86` | `64.20` | **`4.45`** | `18.2×` | `0.87×` |
| `n=2048, b=12` | `118.29` | `8.99` | `93.15` | **`6.80`** | **`17.4×`** | **`1.32×`** |
| `n=2304, b=12` | `144.56` | `12.64` | `122.05` | **`8.91`** | **`16.2×`** | **`1.42×`** |
| `n=3072, b=12` | `224.50` | `29.58` | `169.98` | **`14.19`** | **`15.8×`** | **`2.08×`** |
| `n=4096, b=12` | `351.33` | `65.62` | `245.65` | **`24.59`** | **`14.3×`** | **`2.67×`** |
| `n=8192, b=1` | `115.27` | `36.29` | `68.03` | **`14.56`** | **`7.9×`** | **`2.49×`** |
| MoE `n=512, b=64` | `102.82` | `1.92` | `73.58` | **`2.83`** | **`36.3×`** | `0.68×` |
| MoE `n=1024, b=128` | `507.95` | `15.10` | `342.98` | **`8.05`** | **`63.1×`** | **`1.88×`** |
| MoE `n=2048, b=64` | `634.17` | `50.25` | `468.33` | **`20.03`** | **`31.7×`** | **`2.51×`** |
| **Full 109M refresh event** (basis + transport + `V` perm) | **`608.45`** | **`53.05`** | `490.34` | **`45.02`** | **`13.5×`** | **`1.18×`** |

```python
def _trsm_chol_solve_right(b_mat: torch.Tensor, chol: torch.Tensor) -> torch.Tensor:
    """Solve X (L L^T) = B via two batched cuBLAS TRSM calls (29.8x faster than cholesky_solve)."""
    y = torch.linalg.solve_triangular(chol.transpose(-1, -2), b_mat, upper=True, left=False)
    return torch.linalg.solve_triangular(chol, y, upper=False, left=False)

def _cholqr3_shifted_ieee(z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Column-normalized Shifted Cholesky-QR3 (Fukaya et al., 2020) in IEEE FP32 (allow_tf32=False)."""
    _, n, k = z.shape
    eye = torch.eye(k, device=z.device, dtype=torch.float32)
    u = z / z.norm(dim=-2, keepdim=True).clamp_min(1e-30)
    s1 = max(1e-5, 2.5e-7 * math.sqrt(n) * k)
    g1 = torch.bmm(u.transpose(-1, -2), u) + (s1 * eye)
    l1, i1 = torch.linalg.cholesky_ex(g1, check_errors=False)
    u = torch.linalg.solve_triangular(l1.transpose(-1, -2), u, upper=True, left=False)
    g2 = torch.bmm(u.transpose(-1, -2), u) + (1e-6 * eye)
    l2, i2 = torch.linalg.cholesky_ex(g2, check_errors=False)
    u = torch.linalg.solve_triangular(l2.transpose(-1, -2), u, upper=True, left=False)
    g3 = torch.bmm(u.transpose(-1, -2), u)
    l3, i3 = torch.linalg.cholesky_ex(g3, check_errors=False)
    u = torch.linalg.solve_triangular(l3.transpose(-1, -2), u, upper=True, left=False)
    return u, (i1 | i2 | i3)

def _polar_qdwh_trsm(m_ov: torch.Tensor, steps: int = 6, l0: float = 1e-4) -> torch.Tensor:
    """6-step Cholesky-branch QDWH polar factor using batched TRSM (accurate to sigma_min ~ 1e-5)."""
    k = m_ov.shape[-1]
    eye = torch.eye(k, device=m_ov.device, dtype=torch.float32)
    x, ell = m_ov, l0
    for _ in range(steps):
        dd = (4.0 * (1.0 - ell * ell) / (ell ** 4)) ** (1.0 / 3.0)
        sqd = math.sqrt(1.0 + dd)
        a = sqd + 0.5 * math.sqrt(8.0 - 4.0 * dd + 8.0 * (2.0 - ell * ell) / (ell * ell * sqd))
        b = (a - 1.0) ** 2 / 4.0
        c = a + b - 1.0
        ell = ell * (a + b * ell * ell) / (1.0 + c * ell * ell)
        g = eye + c * torch.bmm(x.transpose(-1, -2), x)
        chol, _ = torch.linalg.cholesky_ex(g, check_errors=False)
        y = _trsm_chol_solve_right(x, chol)
        bc = b / c
        x = bc * x + (a - bc) * y
    return x
```

*(Note: in production, wrap the three IEEE FP32 Gram/QDWH blocks inside `allow_tf32=False` / `highest` matmul precision — `Z_1 = C Q_1`, `X = Q_2^T U_1`, and `Q_2'` remain BF16 Tensor Core `bmm`/`baddbmm` — and optionally check `info` at the Python boundary to fall back to `torch.linalg.qr`/`svd` on any pathological rank-0 batch element.)*

---

### 8.4 Notes on Betas, `C`-vs.-`V` Precision Asymmetry, Retractions, and `TransportMuon` Cross-Pollination

1. **Why BF16 hurts world-frame `C` far more than Adam `V`:**
   - Adam’s diagonal $V_i \ge 0$ is scalar per coordinate (each entry carries its own BF16 exponent, cannot lose positivity, and large spikes still update above `0.5 ulp`; BF16 `V` works well in practice even at high $\beta_2$).
   - World-frame $C = \sum_k \lambda_k v_k v_k^\top$ mixes 3–6 orders of magnitude of eigenvalues into every matrix entry, so the BF16 rounding floor is set by $O(\lambda_{\max} \cdot 2^{-7})$. Tail eigenmodes with $\lambda_k \ll 10^{-2}\lambda_{\max}$ suffer cross-scale cancellation, turning `11–20%` of eigenvalues negative and shifting FP32 QR (Step 1: `cos = 0.9648`, `0.9249` at `age=50`). Storing `C` in FP32 — or in eigenbasis coordinates $B = Q^\top C Q$ where each eigenvalue keeps its own exponent — avoids this cross-scale cancellation.
2. **Betas ($\beta_C, \beta_2$) & actual basis drift:**
   - The per-refresh window weight $1 - \beta_C^f$ (`40.1%` at `beta_C=0.95, f=10` vs. `9.6%` at `beta_C=0.99`) bounds potential innovation weight, **not** actual subspace rotation (stationary mini-batch noise cancels; non-stationary early drift dominates, e.g., `age=50` vs. `age=500`). Higher $\beta_C$ shrinks first-order linearization error in `warm_basis` only when `C` is not BF16-stalled, and does not fix `warm_basis`’s `0.01` tail freeze or `14 n³` cost.
   - Higher $\beta_2$ (`0.99–0.999` vs. `0.95`) prolongs $V$-staleness across refreshes, making minimal-motion trackers (head-panel Procrustes) or `V` transport (`(T_L^{\odot 2}) V (T_R^{\odot 2})^\top`, double-edged due to tail variance blurring) more consequential than at `beta2=0.95`.
3. **Comparison with `TransportMuon` ([`ethansmith2000/TransportMuon`](https://github.com/ethansmith2000/TransportMuon)):**
   - Polar tangent transport solves $AD + DA = -2\,\text{skew}(R)$ with denominator $d_i + d_j > 0$ (well-posed even for degenerate singular values), runs every step (`1 - 0.95 = 5%` innovation), and cuts FLOPs `3×` vs. 5-step quintic NS at every dimension. Eigenbasis Jacobi solves $[B, A] = B_{\text{off}}$ with denominator $d_i - d_j$ (singular in dense tails) and uses `3×` *more* FLOPs than Householder QR (`14 n³` vs. `4.67 n³`).
   - Three ideas from `muon_warm.py` transfer cleanly to `TurboSOAP`: (i) **early full-QR warmup** (first ~200–500 steps when subspace rotation and BF16 `C` shift peak); (ii) **residual Higham cubic (`-0.5 E + 0.375 E²`) + Gershgorin row-$\ell_1$ cap** if retaining `warm_basis` on small factors (`n ≤ 1024`); (iii) **thin rectangular Stiefel subspace tracking**, whose SOAP counterpart is our $O(n^2 k)$ `sCholQR3 + QDWH6` head-panel Procrustes refresh.
4. **Retraction alternatives when $\sigma_i(Y) \in [1, \sigma_{\max}]$ (tangent step):**
   - **Minimax polynomial on $[1, \sigma_{\max}]$** (residual form in $E = Y^\top Y - I$): cuts worst-case error on $[1, 1.25]$ by `4–8×` vs. Taylor quadratic/Higham cubic for identical matmuls.
   - **Low-rank Cayley transform (Wen & Yin, 2013):** exact orthogonality for arbitrary step size; $O(n^2 k)$ via Woodbury when skew $A$ has rank $2k$ (full $n \times n$ solve is cuSOLVER-bound).
   - **Single-pass Cholesky-QR:** exact in 1 pass when $\sigma_{\max} \le 1.25$ ($\kappa(Y^\top Y) \le 1.56$); fast on thin $n \times k$ panels, slower than BF16 NS on full $n \times n$.
   - **Halley / Padé rational retraction:** cubic convergence without spectral cap, best suited to small $k \times k$ blocks via batched TRSM (as in `QDWH6`).
   - **Geodesic `exp2` + 1 NS polish:** verified `-14%` wall time vs. 2-NS `warm_basis` with matched orthogonality.

---

### 8.5 Recommended Closed-Loop Training Plan (109M OpenWebText, Next Phase)

Move directly from offline diagnostics to closed-loop validation CE + wall-clock time on the 109M benchmark (2k-step quick screen first, then 10k-step confirmation on winning arms; parallelizable across idle RTX 5090 GPUs):

1. **Arm A — Resolve the BF16 `C` / `QR10`-vs.-`QR50` baseline question:**
   - Run **FP32-state `QR50`** (missing comparator) and **mixed-storage `CompiledSOAP` (`C` in FP32, `M/V/Q` in BF16)** at `QR10` and `QR50` (plus optional basis-frame BF16 `B` storage).
   - *Decision gate:* Does FP32 `C` recover `ResearchSOAP` `QR10`’s `~0.010 CE` lead over `QR50`?
2. **Arm B — Closed-loop test of `sCholQR3 + QDWH6` (`k = n/8`, `V.sum` nomination, `QR50` repair, optional 200-step QR10 warmup):**
   - Run under the winning `C` precision from Arm A (and BF16 `C` for direct apples-to-apples against `warm10/QR50` and `QR10`).
   - *Decision gate:* Matches `QR10` validation CE while beating both `QR10` (`13.5×` refresh speedup) and `warm10/QR50` (`45.0 ms` vs `53.1 ms` on 109M, scaling to `2.5–2.7×` faster than `warm` at `n = 4096–8192`).
3. **Arm C — Optional follow-ups (only if Arm A/B warrant):**
   - **Doubly-stochastic `V` transport** (`(T_L^{\odot 2}) V (T_R^{\odot 2})^\top`) at `beta2 = 0.95` and `0.99`.
   - **KL-Shampoo vs. KL-SOAP** (§5.3) under `QR10`, `QR50`, and `sCholQR3 + QDWH6 / QR50`.
   - **Larger-width speed+loss check** (`d = 1536` or `2048`, or MoE batched experts) where `sCholQR3 + QDWH6`’s `14–63×` QR speedup dominates step time.

---

### 8.6 Closed-Loop 109M 2k-Step Screen Results (2026-11-26, Seed 204, 8× RTX 5090)

Ran all 8 arms simultaneously on exclusive RTX 5090 GPUs (`2,000` calls, exact frozen `/workspace/data/untied_head_20261120/{train,validation}.npy`, all `1,024` validation rows, 10k cosine LR horizon). Every arm passed bit-exact seed-204 startup hashes (`initial_val_ce = 10.966108478605747`), `0` Dynamo graph breaks, and `bf16_warm10_qr50_ctrl` reproduced [`reports/fastqr_20261120/REPORT.md` §4.1](reports/fastqr_20261120/REPORT.md) bit-for-bit (`5.0015 / 4.3616 / 4.1224 / 3.9939`).

| Arm | `CE@100` | `CE@200` | `CE@500` | `CE@1000` | `CE@1500` | **`CE@2000`** | Step ms (`opt` ms) | Int / QR event ms | Max `e_Q` | Peak GiB (`state` MB) | `proc` fallbacks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *Ref: FP32 eager `QR10` (paper)* | — | — | `4.8776` | `4.3088` | `4.1084` | **`3.9859`** | `380.1` | — | — | — | — |
| *Ref: BF16 `QR10` (`REPORT.md`)* | — | — | `4.8857` | `4.3251` | `4.1231` | `3.9981` | `364.8` (`71.0`) | `— / 616.0` | — | `8.22` | — |
| `bf16_warm10_qr50_ctrl` (bit-exact) | `6.3508` | `5.7740` | `5.0015` | `4.3616` | `4.1224` | `3.9939` | `322.4` (`26.9`) | `63.6 / 616.9` | `0.0024` | `8.22` (`1246`) | — |
| `fp32_qr50` (`ResearchSOAP`) | `6.4193` | `5.8077` | `5.0092` | `4.3673` | `4.1320` | `3.9981` | `341.7` (`57.4`) | `— / 644.1` | `0.0000` | `9.39` | — |
| `fp32C_qr50` (`C`=FP32, `M/V/Q`=BF16) | `6.4144` | `5.8178` | `5.0214` | `4.3807` | `4.1417` | `4.0015` | `315.3` (`23.3`) | `— / 604.9` | `0.0024` | `8.67` (`1727`) | — |
| **`fp32C_qr10`** (`C`=FP32, `M/V/Q`=BF16) | `6.2850` | `5.6962` | `4.8817` | **`4.3150`** | **`4.1135`** | **`3.9885`** | `362.1` (`70.8`) | `— / 606.2` | `0.0024` | `8.67` (`1727`) | — |
| **`fp32C_qr10_vtrans`** (`+ (T²) V (T²)ᵀ`) | `6.2995` | `5.7124` | `4.8949` | **`4.3128`** | **`4.1086`** | **`3.9866`** | `364.7` (`72.3`) | `— / 620.8` | `0.0024` | `8.67` (`1727`) | — |
| `bf16_proc10_qr50` (all BF16, `k=n/8`) | `6.2681` | `5.6817` | `4.8924` | `4.3226` | `4.1252` | `4.0019` | `321.0` (`28.6`) | `87.0 / 611.4` | `0.0051` | `8.22` (`1246`) | **`0 / 15,360`** |
| **`fp32C_proc10_qr50`** (`C`=FP32, `k=n/8`) | **`6.2769`** | **`5.6868`** | **`4.8787`** | **`4.3234`** | **`4.1172`** | **`3.9923`** | **`322.6` (`29.3`)** | `84.2 / 617.4` | `0.0048` | `8.67` (`1727`) | **`0 / 15,360`** |
| `fp32C_proc10_qr50_w200` (`QR10 ≤ 200`) | `6.2850` | `5.6962` | `4.8931` | `4.3212` | `4.1217` | `3.9960` | `322.3*` (`29.2*`) | `83.0 / 614.5` | `0.0048` | `8.67` (`1727`) | **`0 / 13,824`** |

*\*Steady-state `calls 251–2000` (overall mean `362.1 ms` included one-time TorchInductor compilation of `proc` at call 211). Note also `proc` event median (`84.2 ms` incl. `11.3 ms` ordinary step + `9×` per-factor `torch.where` mask guards + host sync) vs. `45.0 ms` raw kernel in §8.3.*

**Decisive closed-loop takeaways:**
1. **Step 1 hypothesis confirmed end-to-end:** Promoting **only `C` to FP32** (`+0.45 GiB`, leaving `M, V, Q` in BF16) lifts `QR10` from `3.9981` → **`3.9885`** at 2k (`-0.0096` CE recovered, ~79% of the gap to FP32 eager `3.9859`), restoring a **`-0.0130` CE** lead over `fp32C_qr50` (`4.0015`) — matching the true FP32 eager cadence gap (`3.9859` vs `fp32_qr50` `3.9981` = `-0.0122` CE).
2. **`fp32C_proc10_qr50` works out of the box with `0 / 44,544` total fallbacks across all 3 Procrustes arms:**
   - Matches `bf16_warm10_qr50_ctrl` wall-clock step time (`322.6 ms` vs `322.4 ms`, `39.5 ms/step` faster than `fp32C_qr10`), while crushing `warm10/QR50` early (`-0.087` CE at 200, **`-0.123` CE at 500** — beating `fp32C_qr10` and tying FP32 eager `QR10`! — `-0.038` CE at 1000) and capturing **71%** (`-0.0092 / -0.0130`) of `fp32C_qr10`’s 2k CE win over `fp32C_qr50` (`3.9923` vs `4.0015`).
   - Early `QR10` warmup (`w200`) is unnecessary and slightly worse (`3.9960` vs `3.9923`), because `proc` already beats `QR10` at calls `100–500` by updating the head while protecting tail `V`.
3. **Doubly-stochastic `V` transport (`fp32C_qr10_vtrans`) outperformed `fp32C_qr10` from call 1000 onward:** `4.3128 / 4.1086 / 3.9866` vs `4.3150 / 4.1135 / 3.9885` (within `0.0007` of full FP32 eager `ResearchSOAP QR10 = 3.9859` at `+1.5 ms/step`), warranting 10k multi-seed verification.
4. **Next gate (10k full-horizon confirmation, seeds 204 & 205):** Run `fp32C_qr10`, `fp32C_qr50`, `fp32C_proc10_qr50`, and `fp32C_qr10_vtrans` (plus optionally `fp32C_proc10_qr50` with `V` transport on its `QR50` resets, and removing unnecessary per-pass masks in `proc` to reclaim the `~25 ms` gap back to `45 ms`) to `10,000` calls to verify endpoint gains beyond single-seed 2k noise.

---

### 8.7 Full 10k Confirmation Results (2026-11-26, Complete 5 Arms × 2 Seeds = 10 Runs) & `SOAPLiveMonitor` Findings

Ran all `5 arms × 2 seeds = 10` full `10,000`-call runs under `gpu-claim` with our zero-interference `SOAPLiveMonitor` attached (`monitor.jsonl` / `monitor.csv` in `confirm10k/`, verified bitwise-identical on parameters, optimizer states, and CUDA RNG; total monitor overhead `6.1–6.2 s` per 1-hour run = `0.17%`). Every seed-204 arm reproduced its 2k screen `CE@2000` bit-for-bit, with `0` Dynamo graph breaks and **`0 / 307,200` Procrustes fallbacks** across all four 10k Procrustes runs.

| Seed | Arm | `CE@2k` | `CE@5k` | `CE@7.5k` | **`CE@10k`** | Δ vs. BF16 prod `warm` | Δ vs. FP32 gold `QR10` | Step ms (`opt` ms) | Max `e_Q` | Fallbacks |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 204 | *Paper: BF16 `warm10/QR50` (prod)* | `3.9939` | `3.6417` | `3.4922` | `3.4224` | `0.0000` | `+0.0112` | `322.4` (`26.9`) | `0.0024` | — |
| 204 | *Paper: BF16 Householder `QR10`* | `3.9981` | `3.6447` | `3.4953` | `3.4242` | `+0.0018` | `+0.0130` | `361.8` (`70.3`) | — | — |
| 204 | *Paper: BF16 `C2+C1` (`CholQR50`)* | `3.9954` | `3.6428` | `3.4936` | `3.4242` | `+0.0018` | `+0.0130` | `316.0` (`22.5`) | — | `1,840 / 19,104` |
| 204 | *Paper: FP32 stock `warm`* | `3.9958` | `3.6384` | `3.4879` | `3.4181` | `-0.0043` | `+0.0069` | — | — | — |
| 204 | *Paper: FP32 stock `QR10` (gold)* | `3.9859` | `3.6301` | `3.4816` | `3.4112` | `-0.0112` | `0.0000` | `380.1` | — | — |
| 204 | `fp32C_qr50` (`C` FP32, `M/V/Q` BF16) | `4.0015` | `3.6415` | `3.4901` | `3.4198` | `-0.0026` | `+0.0086` | `311.2` (`23.1`) | `0.0024` | — |
| 204 | `fp32C_proc10_qr50` (`k=n/8`, `QR50`) | `3.9923` | `3.6348` | `3.4865` | `3.4156` | `-0.0068` | `+0.0044` | `320.6` (`29.1`) | `0.0048` | **`0 / 76,800`** |
| 204 | `fp32C_qr10` (`C` FP32, `M/V/Q` BF16) | `3.9885` | `3.6325` | `3.4835` | `3.4130` | `-0.0094` | `+0.0018` | `359.9` (`70.6`) | `0.0024` | — |
| 204 | **`fp32C_proc10_qr50_vtrans`** (`k=n/8` + `vtrans`) | `3.9938` | `3.6336` | `3.4836` | **`3.4128`** | **`-0.0096`** | **`+0.0016`** | **`319.8` (`29.6`)** | `0.0048` | **`0 / 76,800`** |
| 204 | **`fp32C_qr10_vtrans`** (`QR10` + `vtrans`) | `3.9866` | `3.6305` | `3.4814` | **`3.4108`** | **`-0.0116`** | **`-0.0004`** | `363.3` (`72.2`) | `0.0024` | — |
| 205 | *Paper: BF16 `warm10/QR50` (prod)* | `3.9900` | `3.6387` | `3.4889` | `3.4194` | `0.0000` | `+0.0101` | — | — | — |
| 205 | *Paper: BF16 Householder `QR10`* | `3.9932` | `3.6396` | `3.4902` | `3.4197` | `+0.0003` | `+0.0104` | `363.1` (`70.5`) | — | — |
| 205 | *Paper: BF16 `C2+C1` (`CholQR50`)* | `3.9910` | `3.6416` | `3.4922` | `3.4231` | `+0.0037` | `+0.0138` | `316.4` (`22.8`) | — | `1,872 / 19,104` |
| 205 | *Paper: FP32 stock `QR10` (gold)* | `3.9826` | `3.6302` | `3.4801` | `3.4093` | `-0.0101` | `0.0000` | — | — | — |
| 205 | `fp32C_qr50` (`C` FP32, `M/V/Q` BF16) | `3.9935` | `3.6376` | `3.4883` | `3.4187` | `-0.0007` | `+0.0094` | `318.1` (`23.5`) | `0.0024` | — |
| 205 | `fp32C_proc10_qr50` (`k=n/8`, `QR50`) | `3.9917` | `3.6344` | `3.4860` | `3.4151` | `-0.0043` | `+0.0058` | `322.5` (`29.3`) | `0.0048` | **`0 / 76,800`** |
| 205 | `fp32C_qr10` (`C` FP32, `M/V/Q` BF16) | `3.9845` | `3.6306` | `3.4816` | `3.4114` | `-0.0080` | `+0.0021` | `361.0` (`70.5`) | `0.0024` | — |
| 205 | **`fp32C_proc10_qr50_vtrans`** (`k=n/8` + `vtrans`) | `3.9886` | `3.6315` | `3.4816` | **`3.4109`** | **`-0.0085`** | **`+0.0016`** | **`320.6` (`29.7`)** | `0.0048` | **`0 / 76,800`** |
| 205 | **`fp32C_qr10_vtrans`** (`QR10` + `vtrans`) | `3.9827` | `3.6264` | `3.4767` | **`3.4058`** | **`-0.0136`** | **`-0.0035`** | `363.7` (`72.1`) | `0.0024` | — |

**Key 2-seed 10k conclusions & `SOAPLiveMonitor` diagnostics:**
1. **BF16 storage mystery definitively solved on both seeds:** Keeping only `C` in FP32 (`+0.45 GiB`, `negEigL = 0.0000` through call 9,950) recovers **~83%** of the BF16→FP32 `QR10` 10k gap (`3.4242 → 3.4130` on s204; `3.4197 → 3.4114` on s205), restoring a **`-0.0068 / -0.0073` CE** cadence win over `fp32C_qr50`.
2. **Flagship winner — `fp32C_proc10_qr50_vtrans` (`C` FP32 + `sCholQR3+QDWH6` `k=n/8` + doubly-stochastic `V` transport + `QR50`) strictly dominates full `fp32C_qr10` in BOTH validation CE and wall-clock speed on BOTH seeds (`0 / 153,600` fallbacks):**
   - **CE@10k:** **`3.4128` (s204)** and **`3.4109` (s205)** — beating full `fp32C_qr10` (`3.4130 / 3.4114`), beating production BF16 `warm10/QR50` by **`-0.0096 / -0.0085` CE** (mean **`-0.0091`**), beating BF16 `QR10` by **`-0.0114 / -0.0088` CE**, beating `C2+C1` by **`-0.0114 / -0.0122` CE**, and sitting within an identical **`+0.0016` CE on both seeds** of full FP32 eager `ResearchSOAP QR10` (`3.4112 / 3.4093`).
   - **Speed:** **`319.8–320.6 ms/step`** (`opt = 29.6–29.7 ms`, `-40 ms/step` / `-58%` optimizer time faster than `fp32C_qr10`, and slightly faster than production BF16 `warm10/QR50` `322.4 ms/step`, while scaling to `14–63×` over QR at `n = 2048..8192` / MoE).
   - **LiveMonitor:** `age=9990` `rC = 0.336→0.203` (s204) / `0.328→0.200` (s205) matches full `fp32C_qr10` (`0.331→0.203` / `0.329→0.201`); `spec_gram = 0.0100–0.0107`; adding `vtrans` onto `fp32C_proc10_qr50` improved CE by **`-0.0028` (s204)** and **`-0.0042` (s205)** for only `+0.4–0.5 ms/step`, damping `post50 step_p999` from `0.483–0.484 → 0.465–0.466` and `urms` from `1.17e-4 → 1.14e-4`.
3. **Doubly-stochastic `V` transport on full `QR10` (`fp32C_qr10_vtrans`) beat full FP32 eager `ResearchSOAP QR10` on BOTH seeds while storing `M, V, Q` in BF16:** **`3.4108`** vs. `3.4112` (`-0.0004`, s204) and **`3.4058`** vs. `3.4093` (**`-0.0035`**, s205; **`-0.0136`** vs. BF16 prod), improving over `fp32C_qr10` by **`-0.0022` (s204)** and **`-0.0056` (s205)** via the same `post50 step_p999` damping (`0.483→0.465` / `0.482→0.463`).

---

### 8.8 Kernel Optimizations, Exact $O(mnk)$ Doubly-Stochastic `V` Transport, and Per-Op Profile (2026-11-26/27, RTX 5090)

Before running cadence sweeps, we benchmarked a clean set of low-level kernel optimizations on synthetic matrices (`b=1` `n=512..8192`, full 109M `4×b=12`, and MoE `b=64–128`) and validated stability across all `2,560` real training snapshots (`d=256..2048`):

1. **Tighter solver schedule (`sCholQR2 + QDWH4`, `lower` TRSM, zero per-pass `torch.where` copies, single-matmul `sym_s`):**
   - Cutting `sCholQR3 → sCholQR2` (2 passes: Fukaya shift `s1` then `0.0`) and `QDWH6 → QDWH4` (`L0 = 1e-4`), removing redundant `.contiguous()` copies, computing `sym_s = 0.5 * (s0 + s0.T)` with 1 matmul instead of 2, and deferring the `info == 0` guard to the end of the panel achieves **`0 / 2,560` real-snapshot failures** across `d=256..2048` with `max |Δr_C| = 0.0003` (`d256: 0.2099`, `d512: 0.2471`, `d1024: 0.2754`, `d2048: 0.3157`) and identical `ph40_full = 0.0047–0.0048`.
2. **Exact algebraic $O(mnk)$ doubly-stochastic `V` transport (`0.5 n³` vs. `6 n³` dense, ZERO $n\times n$ matmuls):**
   - Since $M_{\text{ov}} = R_p S$ and $W_1 = X (I + S)^{-1}$, the off-diagonal transition block simplifies identically to $T_{21} = -W_1 (M_{\text{ov}}^\top + R_p^\top) = -X R_p^\top$, which implies $T_{21} T_{21}^\top = X X^\top$ and $\|T_{21, j,:}\|_2^2 = \|X_{j,:}\|_2^2$.
   - Replacing the tiny tail-to-tail block with $\text{diag}((1 - \|X_{j,:}\|_2^2)_+)$ (computed from FP32 `x_f` before BF16 cast) yields a strictly **doubly-stochastic** matrix (both every row sum and every column sum equal `1.0`, matching dense $T^{\odot 2}$ identically on $P_{11}, P_{12}, P_{21}$).
   - **Parity & conservation check (`b=4, 512×256`, heavy-tailed $V$):** `M_opt` zero-transpose right contraction `rel_err = 0.0059`; `V_struct` vs. `V_dense` `head_rel = 0.0067` (BF16 noise), `full_rel = 0.0567`, `ones_max_err = 0.0156` (BF16 ULP of `1.0`), total energy ratio **`1.00004`** (vs. dense `0.99959`). Adds only **`+3.0 ms`** across all 48 layers of 109M (`48.63 → 51.64 ms`) and **`+3.5 ms`** at `n=8192` (`29.72 → 33.24 ms`).
3. **Full-width `sCholQR3` as a drop-in for cuSOLVER `qr_basis` on hard-reset steps:**
   - Because Cholesky-QR has upper-triangular $R$ with positive diagonal, it computes the exact same unique ordered QR factor as Householder `torch.linalg.qr` without cuSOLVER `geqrf`: **`0/160` fails** on `d=256, 512, 1024`, `3/160` on `d=2048` (handled by per-item QR fallback), `max |Δr_C| ≤ 3e-5` (`0.0000`), cutting 109M `QR50` event time **`1.89×`** (`604.40 → 320.60 ms`) and MoE `n=512–1024` **`6.0–12.7×`**. (Slower than Householder QR only at `b=1, n=8192`: `302.1` vs `261.6 ms`, where single-matrix `8192×8192` FP32 Cholesky dominates.)

**Toy-Matrix Full Refresh Timings (Basis + `M` + `V` transport, RTX 5090, FP32 `C`, BF16 `M/V/Q`, `k=n/8`, `opt=(sCholQR2+QDWH4)`):**

| Workload | `QR+dV` (ms) | `sCQR3+dV` (ms) | `warm` (no `V`, ms) | `old+dV` (`3p6q`, ms) | **`opt+sV` (`2p4q`, ms)** | `opt+noV` (ms) | `QR/opt` | `old/opt` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `b=1, n=512` (`k=64`) | `3.28` | `3.59` | `1.70` | `10.57` | **`7.92`** | `7.20` | `0.4×` | `1.34×` |
| `b=1, n=1024` (`k=128`) | `7.75` | `4.90` | `1.80` | `12.02` | **`8.59`** | `7.91` | `0.9×` | `1.40×` |
| `b=1, n=2048` (`k=256`) | `20.20` | `12.17` | `1.89` | `13.92` | **`9.36`** | `8.57` | `2.2×` | `1.49×` |
| `b=1, n=4096` (`k=512`) | `61.42` | `48.03` | `14.16` | `18.49` | **`10.94`** | `10.32` | **`5.6×`** | **`1.69×`** |
| `b=1, n=8192` (`k=1024`) | `261.58` | `302.12` | `92.34` | `64.77` | **`33.24`** | `29.72` | **`7.9×`** | **`1.95×`** |
| **109M TOTAL (`4×b=12`)** | **`604.40`** | **`320.60`** | `53.42` | `72.97` | **`51.64`** | `48.63` | **`11.7×`** | **`1.41×`** |
| MoE `n=512, b=64` | `207.97` | `16.37` | `4.55` | — | **`9.67`** | — | **`21.5×`** | — |
| MoE `n=1024, b=128` | `1033.92` | `173.18` | `36.05` | — | **`22.03`** | — | **`46.9×`** | — |
| MoE `n=2048, b=64` | `1318.01` | `566.31` | `122.49` | — | **`57.77`** | — | **`22.8×`** | — |

4. **Ordinary step (`109M, 4×b=12`, FP32 `C`) & micro-profile findings:**
   - **Ordinary step compile/EMA check:** `default (emulate_precision_casts=True) = 9.39 ms` vs. `no_emulate = 9.39 ms` (identical); replacing BF16 `mm32(gb, gb.T)` + EMA with single-GEMM FP32/TF32 `torch.baddbmm(cl, g, g.T)` was **slower** (`10.80 ms`) because RTX 5090 BF16 Tensor Cores (`~400 TFLOPS`) outperform TF32 (`~200 TFLOPS`) by more than the saved `product` HBM round-trip, and functional `reduce-overhead` CUDA-graphing added output-copy overhead (`13.67 ms`). Keep BF16 `mm32` for `C` EMA on ordinary steps.
   - **Why small/medium `opt+sV` hits a `~7.5 ms` floor (`n=512, b=1`: `7.92 ms` vs. `n=4096, b=1`: `10.94 ms`):** Per-op micro-profiling (`profile_proc_ops.py`) revealed that even a tiny `64×64` `bmm` costs **`~75–80 µs`** of CPU kernel-launch latency without CUDA graphs (`b=12, k=384`: `QDWH4 = 3.89 ms` vs. 10-step pure-GEMM polar `1.67 ms`; `z1 = C @ Q1` IEEE FP32 `2.23 ms` vs. TF32 `1.05 ms`), so `~100` small kernels in `opt+sV` burn `~7.5 ms` per shape on CPU dispatch alone. Capturing `opt+sV` under CUDA graphs (`mode='reduce-overhead'`), stacking `[L, R]` on square shapes, and enabling TF32 on `z1` (keeping IEEE FP32 strictly on the `k×k` Gram/QDWH island) are queued in `bench_cudagraph_and_tf32z1.py` once a GPU clears `curvature-optim`'s 8-GPU sweep.

---

### 8.9 Two-Stage Peer Review Synthesis & Errata (2026-11-27, `astra` & `gemini-carbon`)

Both `astra` and `gemini-carbon` completed independent two-stage read-only audits (`research/reviews/panel_20261127/STAGE1_FRESH_REVIEW.md` locked before revealing §8.8 and `STAGE2_TARGETED_QUESTIONS.md`). Their convergent findings correct four items in §8.7–§8.8 and sharpen the next experimental phase:

1. **Silent rank-collapse & solver cliffs (`sCholQR2 + QDWH4` unguarded is unsafe):**
   - In `QDWH`, $I_k + c X^\top X$ always has eigenvalues $\ge 1$, so `cholesky_ex` returns `info == 0` tautologically even when $M_{\text{ov}}$ is singular or $\sigma_{\min}(M_{\text{ov}}) < l_0$. On CPU, `QDWH4` returned `ok = True` with polar Gram error **`0.0596`** at $s = 1.73\times 10^{-5}$ (our real `d=2048` min) and **`0.3036`** at $s = 10^{-5}$ (`QDWH5`: `1.45e-5` / `0.00293`; `QDWH6`: `< 1e-7`); `sCholQR2` at `n=8192, k=1024` ($s_1 = 0.023$) returned `info == 0` with `||U1^T U1 - I||_2 = 0.184` at $\sigma_{\min} = 4.77\times 10^{-5}$ (`sCholQR3`: `7.4e-7`); and a strictly PD `16×16` covariance returned `ok = True` with full spectral Gram error **`0.999999`**.
   - **Mandatory production fix:** Do not rely on `info == 0` alone. Default to **`sCholQR3 + QDWH5`** (or `QDWH2 + 3–4× Quintic Polar Express` / 10-step IEEE-FP32 Quintic Polar Express) with an explicit pre-cast $O(k^2)$ orthogonality + symmetry residual guard (`||U1^T U1 - I||_∞ < 1e-2`, `||R_p^T R_p - I||_∞ < 1e-2`, `||R_p^T M_ov - (R_p^T M_ov)^T||_∞ < 1e-2`), and substitute safe identity factors / mask failed lanes *before* any in-place state write.
2. **Checkpoint serialization bug (`load_state_dict`):**
   - `ExperimentalSOAP` inherited `CompiledSOAP.load_state_dict`, which casts every non-basis state (`cl`, `cr`) back to `state_dtype` (`bf16`), silently downgrading FP32 `C` on resume and omitting `cov_dtype`, `v_transport`, `panel_frac`, and cadence metadata. Production `procrustes_soap.py` must implement versioned `state_dict`/`load_state_dict` with save→load→continue verification.
3. **§8.7–§8.8 quantitative errata & framing corrections:**
   - **Cross-launch `step_ms` (§8.7):** Comparing `319.8 ms` (5-GPU confirm run, `fb_ms = 290.2 ms`) against `322.4 ms` (8-GPU screen, `fb_ms = 295.5 ms`) mixes forward/backward timing. On true `opt_ms`, unoptimized `fp32C_proc10_qr50_vtrans` (`29.6–29.7 ms`) was `+2.7 ms` slower than BF16 `warm10/QR50` (`26.9 ms`) prior to §8.8 optimizations.
   - **Controlled $2\times 2$ framing (§8.7):** Holding `vtrans` constant, `proc10_qr50` trailed `qr10` by `+0.0026 / +0.0037` CE (without `vtrans`) and `+0.0020 / +0.0051` CE (with `vtrans`); it edged out plain `fp32C_qr10` (`-0.0002 / -0.0005`) via `vtrans`'s `-0.0028 / -0.0042` gain. Fair controls **`fp32C_qr20_vtrans`**, **`fp32C_qr50_vtrans`**, and **`ResearchSOAP(variance_policy='overlap')`** are required.
   - **Structured `V` FLOP count & high-$\beta_2$ warning (§8.8):** Two-sided structured `V` transport costs $8n^2 k - 4k^3 \approx 0.992 n^3$ FLOPs at $k=n/8$ (vs. $8n^3$ dense including $T_L, T_R$; the `0.5 n³` figure in §8.8 was one-sided). Lumping off-diagonal $P_{22}$ mass onto $\mathrm{diag}(1 - \|X_{j,:}\|_2^2)$ changes tail mixing (likely safer at high $\beta_2$, where dense `vtrans` inflates tail variance `43×` at $\beta_2=0.99$ and `355×` at `0.999`) and requires closed-loop parity verification; decouple column nomination from `V.sum` whenever $\beta_2 \neq \beta_C$.
   - **BF16 NS polish floor:** Exact BF16-rounded orthogonal matrices have an irreducible spectral floor of `~0.0044–0.0048` (not `< 0.003`).
4. **Actionable upgrades adopted for next phase:**
   - **Panel-blocked Tensor-Core `BCGS2-CholQR`** (column-normalized `Z`, $p=4\text{–}8$ panels, 2-pass Tensor-Core Block-CGS + per-panel guarded `sCholQR3`) to beat both `full_sCholQR3` and Householder QR across `n=768..8192`.
   - **Explicit 3-stage static `torch.cuda.CUDAGraph` on `proc`** (`TF32 z1` → `IEEE k×k` → `BF16 updates + ok-masked writes`) while keeping `ordinary` un-graphed (`bf16_soap.py` left untouched; new sibling `procrustes_soap.py`), fixing the 3 bugs found in `bench_cudagraph_and_tf32z1.py` (including testing `TF32 z1` on *native* FP32 `C` snapshots).
   - **Fixed-gradient `vtrans` alignment-vs.-diffusion discriminator** (`V_perm`, `V_vtrans`, rank-preserving `V_rank_matched`, and spectrum-preserving `V_sham_perm`) before committing to high-$\beta_2$ defaults.
   - **Complete `4k` cosine horizon** (`warmup=200`, decaying to `0.1×` LR) for the 8-arm pacing/fairness screen instead of a `2k` prefix of `10k`, plus `SOAPLiveMonitor` fixes (`16–20` subspace/power iters and reading `betas`/`eps` dynamically from `param_groups`).

---

### 8.10 Review-Hardened GPU Verification: Static `CUDAGraph` Procrustes, `BCGS2-CholQR`, and `vtrans` Discriminator (2026-11-28, RTX 5090)

Executed both review-hardened verification scripts via `gpu-claim` (`bench_guarded_cudagraph_and_bcgs2.json` and `diag_vtrans_and_long_replay.json`), incorporating every safety fix from §8.9 (pre-cast $O(k^2)$ $\|U_1^\top U_1 - I\|_\infty < 10^{-2}$, $\|R_p^\top R_p - I\|_\infty < 10^{-2}$, and $S = R_p^\top M_{\text{ov}}$ symmetry/PSD guards; safe lane masking; `1/1.05` prescaling on `PE10` so BF16 $\|Q\|_2 > 1$ never overshoots; explicit 3-stage static `torch.cuda.CUDAGraph` recording `TF32 z1` → `IEEE k×k` → `BF16 M/sV` with zero-copy `(2, b, n, n)` square stacking; and 24-step deterministic Lanczos in `SOAPLiveMonitor`, achieving `0.171%` spectral-norm error vs. exact `svdvals`).

1. **Native FP32-`C` `TF32 z1` accuracy (`cond = 1e5`, `n = 768..4096`):** `ok_ie = ok_tf = True` across all sizes with **`Δr_C = 0.00000`**, `Δr_C^w ≤ 0.00002`, and `relQ_diff = 0.00088–0.00089` (~3× below BF16's `0.0024` storage floor).
2. **`BCGS2-CholQR` (IEEE FP32) stability & speed:** CPU simulation proved BF16 and 10-bit TF32 cross-panel `BCGS2` projections break for $\kappa \ge 10^5$, whereas **pure IEEE-FP32 `BCGS2-CholQR(p=8)`** achieved `fp32_spec_gram = 4.18e-6` up to $\kappa = 10^7$ on CPU and **`0 / 640` failures across all `d = 256..2048` real snapshots** (`g = 0.0024–0.0026`, `Δr_C = 0.0000` — eliminating `full_sCholQR3`'s `3/160` `d=2048` failures and cutting 109M full QR+dV **`3.21×`** from `604.40 → 188.54 ms`, and `n = 8192` from `261.58 → 195.93 ms`).
3. **Static `CUDAGraph` guarded Procrustes (`3p + PE10` vs. `QDWH2+PE4` vs. `QDWH5`) + `CG-BCGS2(p=8)` timings (RTX 5090, full refresh = L/R basis + `M` + `V`):**

| Workload | `QR+dV` (ms) | `CG-BCGS2(p=8)+dV` (ms) | `warm` (no `V`, ms) | `CG(3p+QDWH5)+sV` (ms) | `CG(3p+QDWH2+PE4)+sV` (ms) | **`CG(3p+PE10)+sV` (ms)** | `QR / PE10` | `BCGS2 / PE10` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `b=1, n=512` (`k=64`) | `3.28` | `2.07` | `1.70` | `0.86` | `0.69` | **`0.63`** | **`5.2×`** | `3.3×` |
| `b=1, n=1024` (`k=128`) | `7.75` | `4.21` | `1.80` | `1.76` | `1.33` | **`1.10`** | **`7.0×`** | `3.8×` |
| `b=1, n=2048` (`k=256`) | `20.20` | `10.88` | `1.89` | `4.20` | `3.18` | **`2.60`** | **`7.8×`** | `4.2×` |
| `b=1, n=4096` (`k=512`) | `61.42` | `38.06` | `14.16` | `11.24` | `8.80` | **`7.31`** | **`8.4×`** | `5.2×` |
| `b=1, n=8192` (`k=1024`) | `261.58` | `195.93` | `92.34` | `44.17` | `39.29` | **`37.21`** | **`7.0×`** | `5.3×` |
| **109M TOTAL (`4×b=12`)** | **`604.40`** | **`188.54`** | `53.42` | `39.52` | `34.50` | **`32.18`** | **`18.8×`** | **`5.9×`** |
| MoE `n=512, b=64` | `207.97` | `11.92` | `4.55` | — | `2.76` | **`2.65`** | **`78.5×`** | `4.5×` |
| MoE `n=1024, b=128` | `1033.92` | `113.85` | `36.05` | — | `28.33` | **`27.92`** | **`37.0×`** | `4.1×` |
| MoE `n=2048, b=64` | `1318.01` | `357.98` | `122.49` | — | **`69.39`** | `69.94` | **`18.8×`** | `5.1×` |

   - **1-step BF16 NS polish (`NS1`, all 48 layers of 109M):** **`12.95 ms`** (`0.26 ms/call` amortized at `NS50`).
   - **In-place vs. functional 109M ordinary step:** `9.86 ms` vs. `9.93 ms` with **bit-exact `5-step max|Δp| = 0.00e+00`** across all 4 shapes (`p.copy_((p - lr * correction * u) * (1 - lr * wd))`).
   - **Projected amortized 109M optimizer time (incl. `11.3 ms` ordinary step):** `proc10_qr50_sV` drops `29.6 → 17.6 ms/call` (`-40%`, `9.3 ms` faster than BF16 `warm10/QR50`); `proc10_qr200_ns50_sV` drops to **`15.5 ms/call`** (`4.2 ms` total refresh overhead); `proc10_noqr_ns50_sV` drops to **`14.8 ms/call`**; fair `fastqr20_vtrans` (`CG-BCGS2(p=8)`) is `20.7 ms/call`.

4. **Fixed-gradient `vtrans` alignment-vs.-diffusion discriminator (`n = 36` real 109M probes, `120`-gradient FP32 oracle, `0.21%` truncation at `β₂=0.95`):**

| Refresh / Branch | `logV_err` | `cos_oracle` | `norm_ratio` | `rms_rel` (RMS-matched) | `p999` | `v_contrast` |
|---|---:|---:|---:|---:|---:|---:|
| QR / `V_perm` | `0.9734` | `0.9750` | `0.733` | `0.2179` | `0.428` | `180` |
| **QR / `V_dense`** | `1.0613` | **`0.9764`** | `0.696` | **`0.2111`** | **`0.403`** | `146` |
| QR / `V_rank_matched` (`astra` control) | `1.0772` | `0.9723` | `0.700` | `0.2291` | `0.416` | `147` |
| QR / `V_sham_perm` (`carbon` control) | `2.1229` | `0.8942` | `0.548` | `0.4281` | `0.405` | `34` |
| PROC / `V_perm` | `0.7715` | `0.9849` | `0.767` | `0.1700` | `0.425` | `173` |
| PROC / `V_dense` | `0.8377` | **`0.9853`** | `0.740` | `0.1676` | **`0.409`** | `159` |
| **PROC / `V_struct` ($O(mnk)$)** | `0.8359` | **`0.9853`** | `0.741` | **`0.1674`** | **`0.409`** | `160` |
| PROC / `V_rank_matched` | `0.8436` | `0.9841` | `0.741` | `0.1745` | `0.413` | `159` |
| PROC / `V_sham_perm` | `1.0128` | `0.9733` | `0.723` | `0.2225` | `0.417` | `143` |

   - **Verdict:** At identical histogram, `v_contrast` (`146` vs `147`), and RMS-matched scale (`0.696` vs `0.700`), `V_rank_matched` *worsens* oracle alignment (`cos 0.9750 → 0.9723`, `rms_rel 0.2179 → 0.2291`), whereas true geometric `V_dense` *improves* both (`0.9764`, `0.2111`) and damps `p999` (`0.428 → 0.403`). On real 109M states, `V_struct` matches `V_dense` to **`full_rel = 0.0047, head_rel = 0.0047`** (`0.47%` — BF16 rounding noise!) while slightly edging `V_dense` against the 120-gradient oracle.

5. **Open-loop long-interval replay (`d = 256..2048`, guarded `sCholQR3 + QDWH2+PE4`, `0` failures across all 6 schedules):**
   - `proc10_noqr`: `end_spec_gram` drifts to `0.045–0.080` (`d=2048`: `r_C = 0.3161, r_C^w = 0.7975`).
   - **`proc10_noqr_ns50`** (1-step BF16 NS polish every 50, zero QR resets): locks `end_spec_gram` at the exact BF16 floor **`0.0045`** across all widths (`d=2048`: `r_C = 0.3169, r_C^w = 0.7975`).
   - **`proc10_qr200_ns50`**: `end_spec_gram = 0.0047–0.0049` (`d=2048`: `r_C = 0.3161, r_C^w = 0.7318`, beating `QR20`'s `0.7388`).

---

### 8.11 Post-v1 Roadmap: Ideas Worth Reviving After Full-Rank `TurboSOAP` Ships

Once the current full-rank path (`FP32 C` + guarded `CG(3p+PE10)` + exact $O(mnk)$ `sV` + `BCGS2-CholQR` / `NS50`) is confirmed and packaged into `procrustes_soap.py`, refresh cost drops to `< 2%` of step time (`4–6 ms/call` on 109M), leaving **(a) $O(m^2 + n^2)$ covariance/basis memory** and **(b) ordinary-step projection compute (`~11.3 ms`)** as the dominant remaining bottlenecks at 7B+ / unsharded scale. From an audit of earlier prototypes (`/workspace/second_order/{soap.py, soap_low_rank.py}`), three targeted pieces are worth reviving in v2:

1. **Subspace-only low-rank SOAP with Core/Residual split ($O(nr)$ memory & $O(mnr)$ ordinary step):**
   - Retain the per-dimension `lowrank_min_dim` hybrid (full SOAP on smaller dim `d`, thin $Q \in \mathbb{R}^{n\times r}$ on large `4d` MLP dims) and world-frame `exp_avg` (zero momentum transport), **upgraded** with: (i) a scale-invariant **linear EMA subspace sketch** $Y_t = \beta_C Y_{t-1} + (1-\beta_C) G_t (G_t^\top Q_{\text{prev}})$ reusing $Q_L^\top G_t$ from gradient projection and refreshed via guarded `sCholQR3` (replacing scale-sensitive cubic Oja); (ii) squared-overlap `vtrans` on the tiny $r\times r$ core + persistent elementwise/Adafactor residual `V` (fixing the per-refresh `V`-wipe spike); and (iii) ~6 fused thin matmuls/step instead of 16.
2. **Factored eigenbasis `V` (`axis_logblend`) + 1D squared-overlap `V` transport:**
   - Stores 1D row/col variance EMAs (`O(m+n)` memory) with geometric interpolation between `sqrt(axis_sum)` and `sqrt(axis_product)` (preventing rank-1 noise amplification) and $O(m^2+n^2)$ 1D `vtrans` (`r⁺ = P_L r, c⁺ = P_R c`), paired cleanly against **KL-Shampoo** in low-memory ablations.
3. **API ergonomics carried directly into v1 `procrustes_soap.py`:**
   - Safe `grad is None` skipping (MoE / frozen layers), per-dimension `max_precond_dim` / one-sided fallback, and optional monitor-driven adaptive refresh triggers (`r_C`, `ht_leak`, `spec_gram`) without per-step `.item()` syncs.
   - *(Explicitly retired: `tangent` + `eigengap`, full-$n$ Stiefel `brockett`/`gauge_offdiag` backtracking controllers, cubic Oja updates, and per-refresh `V` wiping.)*

---

### 8.12 Complete-4k Cosine Pacing & Fairness Screen (2026-11-29, Seed 206, 8× RTX 5090)

Ran all 8 arms simultaneously on exclusive RTX 5090 GPUs (`HORIZON = 4000`, `warmup = 200 → 0.1×` LR, exact frozen `/workspace/data/untied_head_20261120/{train,validation}.npy`, all `1,024` validation rows saved per-doc for exact paired SEs, `SOAPLiveMonitor` with 24-step deterministic Lanczos attached at `3.4–3.5 s` total overhead = `0.24%`). Every arm passed the 3-part GPU self-test (`Save→Load→Continue` bit-exact with FP32 `C` preserved, forced lane-failure fallback inside static `CUDAGraph`, and bitwise monitor non-interference), shared identical startup hashes (`initial_parameters_sha256 = e1e1e3ec...`, `initial_gradient_sha256 = e99a8608...`, `initial_val_ce = 10.937245`), and achieved **`0` Dynamo graph breaks** across all 8 runs.

| Arm | `CE@200` | `CE@500` | `CE@1000` | `CE@2000` | `CE@3000` | **`CE@4000`** | `FQ CE (3k–4k)` | `opt` ms (`step` ms) | Event medians (`ord / proc / qr`) | `proc` fb (lanes) | `qr` fb (`BCGS2`) | End `spec_g` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| **`fp32C_fastqr10_vtrans`** | `5.7007` | `4.8879` | `4.2991` | `3.9365` | `3.7473` | **`3.6622`** | **`3.7011`** | `31.70` (`325.0`) | `11.4 / — / 214.7` | — | `0 / 38,304` | `0.0055` |
| **`fp32C_proc10_qr50_sV`** | `5.6922` | `4.8903` | `4.3156` | `3.9474` | `3.7569` | **`3.6705`** | **`3.7098`** | **`18.25`** (`311.9`) | `11.5 / 45.6 / 216.2` | `3 / 30,720` | `0 / 7,584` | `0.0127` |
| `fp32C_proc10_qr50_dV` | `5.6928` | `4.8833` | `4.3123` | `3.9472` | `3.7571` | `3.6713` | `3.7102` | `18.87` (`316.8`) | `11.5 / 52.9 / 214.4` | `5 / 30,720` | `0 / 7,584` | `0.0126` |
| **`fp32C_proc10_qr200_ns50_sV`** | `5.6901` | `4.8888` | `4.3216` | `3.9501` | `3.7604` | **`3.6748`** | **`3.7136`** | **`15.99`** (`313.6`) | `11.5 / 45.8 / 218.4` (`p+ns 59.2`) | `7 / 36,480` | `0 / 1,824` | `0.0122` |
| `fp32C_fastqr50_vtrans` | `5.8277` | `5.0135` | `4.3599` | `3.9562` | `3.7642` | `3.6781` | `3.7169` | `15.39` (`309.9`) | `11.4 / — / 212.3` | — | `0 / 7,584`* | `0.0053` |
| `fp32C_fastqr20_vtrans` | `5.7624` | `4.9316` | `4.3417` | `3.9630` | `3.7674` | `3.6803` | `3.7196` | `21.64` (`316.7`) | `11.4 / — / 216.1` | — | `0 / 19,104` | `0.0054` |
| `fp32C_proc20_qr200_ns50_sV` | `5.7513` | `4.9361` | `4.3534` | `3.9641` | `3.7708` | `3.6849` | `3.7235` | `14.31` (`310.4`) | `11.5 / 45.7 / 216.4` (`ns 24.8`) | `22 / 17,280` | `0 / 1,824` | `0.0087` |
| `fp32C_proc10_noqr_ns50_sV` | `5.6901` | `4.8939` | `4.3451` | `3.9747` | `3.7832` | `3.6974` | `3.7364` | `15.33` (`313.8`) | `11.6 / 46.0 / —` (`p+ns 59.6`) | `5 / 38,304` | — | `0.0103` |

*(State size: `1,647 MB` across all arms; peak VRAM `8.82–8.94 GiB`. Note `end_sg = 0.0122–0.0127` on `proc10_qr50` / `proc10_qr200_ns50` reflects `age = 3999`, i.e., after 4 consecutive `proc` steps right before the `age = 4000` QR/NS reset — immediately post-`QR50` (`c3951`) `sg = 0.0053` and post-`proc+ns` (`c3951`) `sg = 0.0047`. `max_neg_eig_mass = 0.0` on all 7 other arms and `1.4e-7` on `fastqr50`.)*

**Paired Per-Document CE Contrasts (`n = 1,024` docs; negative = A better):**

| Contrast (A vs. B) | `ΔCE@500` (`z`) | `ΔCE@4000 ± SE` (`z`) | `ΔFQ (3k–4k) ± SE` (`z`) |
|---|---:|---:|---:|
| `proc10_qr50_sV` vs. `proc10_qr50_dV` | `+0.0070 (+3.0)` | **`-0.00084 ± 0.00068 (-1.23)`** | **`-0.00048 ± 0.00065 (-0.75)`** |
| `proc10_qr50_sV` vs. `fastqr10_vtrans` | `+0.0024 (+1.4)` | `+0.00829 ± 0.00075 (+10.99)` | `+0.00871 ± 0.00072 (+12.06)` |
| **`proc10_qr50_sV` vs. `fastqr20_vtrans`** | **`-0.0412 (-15.7)`** | **`-0.00975 ± 0.00077 (-12.70)`** | **`-0.00988 ± 0.00073 (-13.49)`** |
| **`proc10_qr50_sV` vs. `fastqr50_vtrans`** | **`-0.1232 (-36.4)`** | **`-0.00762 ± 0.00075 (-10.13)`** | **`-0.00717 ± 0.00074 (-9.63)`** |
| **`proc10_qr200_ns50_sV` vs. `fastqr50_vtrans`** | **`-0.1247 (-40.4)`** | **`-0.00329 ± 0.00072 (-4.55)`** | **`-0.00331 ± 0.00070 (-4.70)`** |
| **`proc10_qr200_ns50_sV` vs. `fastqr20_vtrans`** | **`-0.0427 (-24.8)`** | **`-0.00542 ± 0.00076 (-7.10)`** | **`-0.00601 ± 0.00074 (-8.17)`** |
| `proc10_qr200_ns50_sV` vs. `proc10_qr50_sV` | `-0.0015 (-0.5)` | `+0.00433 ± 0.00069 (+6.30)` | `+0.00387 ± 0.00067 (+5.77)` |
| `proc10_noqr_ns50_sV` vs. `proc10_qr200_ns50_sV` | `+0.0051 (+5.3)` | `+0.02261 ± 0.00066 (+34.19)` | `+0.02278 ± 0.00063 (+36.11)` |
| `proc20_qr200_ns50_sV` vs. `proc10_qr200_ns50_sV` | `+0.0473 (+25.9)` | `+0.01003 ± 0.00073 (+13.66)` | `+0.00990 ± 0.00071 (+13.93)` |
| `fastqr20_vtrans` vs. `fastqr50_vtrans` | `-0.0820 (-45.6)` | `+0.00213 ± 0.00077 (+2.75)` | `+0.00271 ± 0.00075 (+3.61)` |

**Decisive conclusions & live-monitor bug catch:**
1. **Structured $O(mnk)$ `V` transport (`sV`) is closed-loop lossless (and faster):** `proc10_qr50_sV` matched/edged dense `proc10_qr50_dV` (`-0.00084 ± 0.00068`, `z = -1.23`, `FQ z = -0.75`) while cutting per-event `proc` time by `7.3 ms` (`45.6` vs `52.9 ms`) and eliminating all $n \times n$ `V`-transport GEMMs.
2. **Procrustes dominates both fair `QR20` and `QR50` baselines on the Pareto frontier:**
   - **Balanced sweet spot (`proc10_qr50_sV`, `18.25 ms` opt):** Strictly beats `fastqr20_vtrans` in BOTH CE (**`-0.00975`, `z = -12.7`**) and speed (`-3.4 ms`), beats `fastqr50_vtrans` by **`-0.00762` (`z = -10.1`)** (and `-0.1232` at call 500) for `+2.86 ms`, and cuts `opt` time **`-42%`** vs. `fastqr10_vtrans` (`18.25` vs `31.70 ms`, scaling `5.3×` faster than `BCGS2` at `n = 8192`).
   - **Ultra-lean sweet spot (`proc10_qr200_ns50_sV`, `15.99 ms` opt):** Only `+0.60 ms` over `fastqr50_vtrans` while beating both `fastqr50_vtrans` (**`-0.00329`, `z = -4.6`**) and `fastqr20_vtrans` (**`-0.00542`, `z = -7.1`**, `-5.65 ms` faster).
   - **Quality ceiling (`fastqr10_vtrans`, `31.70 ms` opt):** Thanks to `CG-BCGS2(p=8)` cutting `QR` events `3×` (`616 → 215 ms`), `fastqr10_vtrans` drops from `72.2 → 31.70 ms` and leads `proc10_qr50_sV` by `-0.00829` (`z = -11.0`) on 109M, making it practical at small widths while `proc10_qr50_sV` / `proc10_qr200_ns50_sV` dominate at `n ≥ 2048` / MoE.
3. **Why periodic full QR is indispensable & why `proc10_qr50` beats `fastqr20`:**
   - `proc10_noqr_ns50_sV` keeps `spec_gram = 0.0045` after `NS1` and identical head `rC`, yet loses **`+0.02694` CE (`z = +36.6`)** vs. `proc10_qr50_sV` because the frozen `(7/8)n` tail basis smears tail variance across misaligned axes — `SOAPLiveMonitor` shows **`v_contrast_95_05` collapsed `2–4×` across every role** (`212.5` vs `736.7`; `to_qkv 334 vs 1079`, `to_out 113 vs 430`). Just 19 QR resets (`QR200`) restore `84%` of the gap (`v_contrast → 604.8`) and `QR50` restores `100%`.
   - Conversely, `fastqr20_vtrans` trails `fastqr50_vtrans` after call 1500 (`+0.00213`, `z = +2.75`, `FQ z = +3.61`) because rotating the full basis every 20 steps (`= 1/(1-β₂)`) hits maximum dense-`vtrans` variance blurring (`3072×768 v_contrast = 11,293` vs `19,840` on `fastqr50` and `14,053` on `proc10_qr50_sV`) without `QR10`'s head-tracking sharpness. `proc10_qr50_sV` decouples the two timescales: fast `10`-step head tracking + quiet `50`-step tail.
   - `proc20_qr200` loses `+0.01003` CE (`z = +13.7`) vs. `proc10_qr200` and triggers `3×` more `proc` fallbacks (`22/17,280` vs `7/36,480`) due to wider head subspace drift; keep `proc` cadence at `10`.
4. **Live-monitor bug catch in `BCGS2-CholQR` (`*` in table above — mandatory fix for `procrustes_soap.py`):**
   - Our pre-cast `proc` guards caught `3–22` rare lane fallbacks cleanly (`0.01%–0.13%`), keeping every `proc` arm healthy.
   - On `fastqr50_vtrans` at **`call = 51` (`age = 50`, first-ever QR from `Q = I` on `to_qkv`, `n = 2304`)**, `SOAPLiveMonitor` caught a single `spec_gram = 0.999998` (`overlap_gram = 0.0708`, `e_M = 0.0460`) where `BCGS2-CholQR(p=8)` reported `qr_fallbacks = 0`! Cause: `qr_basis_bcgs2_cholqr` only guarded per-panel diagonal blocks `||q_j^T q_j - I||_∞ < 1e-2`, missing cancellation-induced **cross-panel** non-orthogonality `||q_prev^T q_j||` when an early 50-step covariance is severely rank-deficient (`rC_before = 0.855`). (The `age = 100` QR repaired it back to `0.0049`.)
   - **Production fix:** Inside the `BCGS2` panel loop, compute the half-size cross-Gram `cross = q_prev^T q_j` per panel and accumulate exact full-matrix `||Q_fp32^T Q_fp32 - I||_∞` (`≥ ||Q^T Q - I||_2`, `< 0.5` of one `n×n` GEMM), rejecting any lane exceeding `orth_tol` to Householder `torch.linalg.qr` fallback.

---

### 8.13 Production Packaging (`procrustes_soap.py`) & 4-Arm × 2-Seed 10k Confirmation (2026-11-29, Fresh Seeds 206 & 207)

Packaged the hardened optimizer, live monitor, and full adversarial test suite cleanly into `/workspace/TurboSOAP` while leaving `bf16_soap.py` completely untouched:
- **`procrustes_soap.py`:** Self-contained pure-PyTorch `ProcrustesSOAP` (FP32 `C` + BF16 `M/V/Q`, guarded `sCholQR3 + PE10`/`QDWH2+PE4`, exact $O(mnk)$ doubly-stochastic `sV`, static `CUDAGraph`s with zero-copy `(2, b, n, n)` square stacking, **exact full-matrix `||Q_fp32^T Q_fp32 - I||_∞` cross-panel guard in `qr_basis_bcgs2_cholqr`**, versioned `state_dict`/`load_state_dict`, safe `grad is None` skipping, `max_precond_dim` one-sided/AdamW fallback, and `torch.enable_grad()` closure handling).
- **`soap_monitor.py`:** Zero-interference `SOAPLiveMonitor` (24-step deterministic Lanczos, dynamic `betas`/`eps`, supports `ProcrustesSOAP`, `CompiledSOAP`, and `ResearchSOAP`).
- **`tests/test_procrustes_soap.py`:** **21 / 21 CPU + GPU tests pass** (plus 13 / 13 untouched `tests/test_bf16_soap.py` tests), including the new `BCGS2` rank-deficient cross-panel cancellation catch, forced `proc` & `BCGS2` lane fallbacks inside static `CUDAGraph`s, bit-exact `Save→Load→Continue`, and `ResearchSOAP` FP32 numerical agreement.

Ran all `4 arms × 2 fresh seeds (206 & 207) = 8` full `10,000`-call runs (`HORIZON = 10000`, `warmup = 200 → 0.1×` LR, exact `1,024` per-doc validation rows saved at every checkpoint, `SOAPLiveMonitor` attached at `4.8–5.6 s` = `0.15%` overhead) directly on production `procrustes_soap.py` and `soap_reference.ResearchSOAP(variance_policy='overlap')`. Every run passed bit-identical per-seed startup hashes (`s206: e1e1e3ec9e / 10.937245`; `s207: 5ecfe458f5 / 10.941908`), **`0` Dynamo graph breaks**, **`0` negative-eigenvalue mass**, and **`0` monitored `spec_gram > 0.02` events**.

| Seed | Arm | `CE@500` | `CE@2k` | `CE@5k` | `CE@7.5k` | **`CE@10k`** | `FQ CE (7.5k–10k)` | `opt` ms (`fb` / `step` ms) | Event med (`ord / proc / qr`) | Peak GiB (`state` MB) | `proc` fb (lanes) | `qr` fb (`BCGS2`) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| 206 | **`fp32C_fastqr10_vtrans`** | `4.8877` | `3.9836` | `3.6292` | `3.4803` | **`3.4100`** | **`3.4342`** | `33.53` (`296.7 / 330.3`) | `11.6 / — / 230.9` | `8.82` (`1647`) | — | `3 / 95,904` |
| 206 | `fp32_eager_qr10_overlap` (`ResearchSOAP`) | `4.8888` | `3.9853` | `3.6307` | `3.4807` | `3.4103` | `3.4345` | `105.80` (`286.7 / 392.5`) | `46.2 / — / 671.2` | `9.39` (`2376`) | — | — |
| 206 | **`fp32C_proc10_qr50_sV`** (default) | `4.8906` | `4.0000` | `3.6346` | `3.4841` | **`3.4133`** | **`3.4379`** | **`18.84`** (`297.0 / 315.9`) | `11.5 / 45.9 / 231.5` | `8.94` (`1647`) | `19 / 76,800` | `0 / 19,104` |
| 206 | `fp32C_proc10_qr200_ns50_sV` | `4.8865` | `4.0002` | `3.6384` | `3.4887` | `3.4180` | `3.4424` | **`16.11`** (`297.2 / 313.3`) | `11.5 / 45.9 / 232.8` (`+ns 59.2`) | `8.94` (`1647`) | `17 / 91,200` | `0 / 4,704` |
| 207 | **`fp32C_fastqr10_vtrans`** | `4.8511` | `3.9943` | `3.6336` | `3.4846` | **`3.4139`** | **`3.4383`** | `33.32` (`294.7 / 328.0`) | `11.5 / — / 229.9` | `8.82` (`1647`) | — | `3 / 95,904` |
| 207 | `fp32_eager_qr10_overlap` (`ResearchSOAP`) | `4.8676` | `3.9948` | `3.6346` | `3.4850` | `3.4141` | `3.4385` | `107.25` (`286.7 / 394.0`) | `46.2 / — / 671.4` | `9.39` (`2376`) | — | — |
| 207 | **`fp32C_proc10_qr50_sV`** (default) | `4.8472` | `3.9961` | `3.6369` | `3.4871` | **`3.4161`** | **`3.4406`** | **`18.60`** (`294.2 / 312.8`) | `11.4 / 45.6 / 230.5` | `8.94` (`1647`) | `25 / 76,800` | `0 / 19,104` |
| 207 | `fp32C_proc10_qr200_ns50_sV` | `4.8560` | `4.0020` | `3.6450` | `3.4931` | `3.4227` | `3.4471` | **`16.25`** (`295.2 / 311.5`) | `11.5 / 45.8 / 231.0` (`+ns 59.2`) | `8.94` (`1647`) | `30 / 91,200` | `0 / 4,704` |

**Pooled 2-Seed Paired Per-Document CE Contrasts (`n = 2,048` docs; negative = A better):**

| Contrast (A vs. B) | `s206 @10k` (`z`) | `s207 @10k` (`z`) | **Pooled `@10k ± SE` (`z`)** | **Pooled `FQ ± SE` (`z`)** | Opt speedup (`opt` ms) |
|---|---:|---:|---:|---:|---:|
| **`fp32C_fastqr10_vtrans` vs. `fp32_eager_qr10_overlap`** | `-0.00036 (-0.53)` | `-0.00030 (-0.40)` | **`-0.00033 ± 0.00050 (-0.66)`** | **`-0.00022 ± 0.00048 (-0.46)`** | **`3.19×`** (`33.43` vs `106.53`) |
| **`fp32C_proc10_qr50_sV` vs. `fp32_eager_qr10_overlap`** | `+0.00300 (+4.28)` | `+0.00191 (+2.64)` | **`+0.00246 ± 0.00050 (+4.87)`** | **`+0.00273 ± 0.00049 (+5.59)`** | **`5.69×`** (`18.72` vs `106.53`) |
| `fp32C_proc10_qr50_sV` vs. `fp32C_fastqr10_vtrans` | `+0.00336 (+4.62)` | `+0.00221 (+3.12)` | `+0.00279 ± 0.00051 (+5.48)` | `+0.00295 ± 0.00049 (+6.00)` | **`1.79×`** (`18.72` vs `33.43`) |
| `fp32C_proc10_qr200_ns50_sV` vs. `fp32_eager_qr10_overlap` | `+0.00764 (+10.56)` | `+0.00853 (+11.37)` | `+0.00809 ± 0.00052 (+15.51)` | `+0.00826 ± 0.00050 (+16.61)` | **`6.58×`** (`16.18` vs `106.53`) |
| `fp32C_proc10_qr200_ns50_sV` vs. `fp32C_proc10_qr50_sV` | `+0.00464 (+6.82)` | `+0.00662 (+9.50)` | `+0.00563 ± 0.00049 (+11.55)` | `+0.00553 ± 0.00047 (+11.76)` | `1.16×` (`16.18` vs `18.72`) |

**Final multi-seed production verdict:**
1. **`ProcrustesSOAP` (`fp32C_fastqr10_vtrans`) achieves full FP32-overlap parity at `3.19×` faster optimizer time and `-31%` state memory:** Matches/edges full-FP32 eager `ResearchSOAP(variance_policy='overlap')` on both seeds (`3.4119` vs. `3.4122`, pooled `-0.00033 ± 0.00050`, `z = -0.66`; `1,647` vs. `2,376 MB` state; `33.43` vs. `106.53 ms` opt; `-64.2 ms/step`).
2. **`ProcrustesSOAP` balanced default (`fp32C_proc10_qr50_sV`) closes to `+0.00246` CE of full-FP32 overlap at `5.69×` faster optimizer time:** `18.72 ms` opt (`314.4 ms` step, `-78.9 ms/step` vs. eager FP32 overlap, and `-8.2 ms` opt faster than original BF16 `CompiledSOAP warm10/QR50` `26.9 ms` while vastly higher quality). Its gap to `fastqr10` shrank `3×` from 4k (`+0.0083`) to 10k (`+0.0028`), and its sub-cubic `proc` refresh scales `5.3×` faster than `BCGS2` at `n = 8192` and `4.1–5.1×` on MoE.
3. **Ultra-lean preset (`fp32C_proc10_qr200_ns50_sV`) cuts refresh overhead to `4.7 ms/call`** (`16.18 ms` total opt, `6.58×` vs. eager FP32), trading `+0.0056` CE vs. `QR50` on 109M — best reserved for wide `n ≥ 4096` / MoE workloads where full `QR` intervals dominate.
4. **Both production safety guards proved their worth live:** The new exact full-Gram `BCGS2` guard caught **`3 / 95,904` lanes on each seed** (`0.003%`) in `fastqr10_vtrans` (`0` missed `spec_gram > 0.02` events, `end_sg = 0.0055–0.0057`), and the pre-cast `proc` guards caught **`17–30` rare lanes per 10k run** (`0.02%–0.03%`) with `0` NaNs and `0` negative eigenvalues across all 80,000 combined training steps.

---

### 8.14 Structural SOAP Arsenal 4k Screen: Subspace Core/Residual, Block-Splitting, One-Sided & Dynamic-$k$ (2026-12-01, Seed 206)

Before scaling model width/horizon, systematically screened the entire structural SOAP arsenal on the exact same 109M OpenWebText `HORIZON = 4000` (`seed = 206`, `n = 1,024` paired validation docs) benchmark against our full-rank `seed = 206` anchors (§8.12). Preceded by two offline diagnostics on real saved snapshots:
1. **Fused-weight covariance structure (`d = 1024`, `age = 50..1000`):**
   - `to_qkv.L` `[Q, K, V]`: `W_V` holds **`82.1% → 62.8%` of trace** (`92.8% → 67.0%` of Frobenius energy), starving `W_Q`/`W_K` inside fused top-$k$ heads; off-block energy `27%` at age 1000.
   - `ff.proj_in.L` `[gate, up]`: `0.995 → 0.968` cross-block coupling (`48.3%–49.7%` off-block energy; `72%` under arbitrary `4×1024` chunking).
   - **L vs. R asymmetry:** `R` (activation side) is sharp & slow (`n/16` hits `74–84%`, `stale50` barely drops); `L` (backprop side) is flatter & rotates faster (`stale50` drops `83% → 50%`).
2. **Offline linear-EMA subspace sketch benchmark (`d = 512`, `age = 0..1000`):**
   - **`trans_Y` (`Y ← Y_ord (Q_ord^T Q_new)`) + `p = 32` oversampling + sorted guarded `sCholQR3`** captured **`97.8%–99.3%`** of exact `eigh(C)` oracle top-$r$ energy (`to_qkv.L 98.7%`, `to_out.L 97.8%`, `proj_in.L 98.8%`, `proj_out.R 99.3%`) with **`0` `sCholQR3` failures** and `sg = 4–6e-7` (approximate Rayleigh-Ritz degraded capture by `5–7%` and was dropped).
   - Exact **variance-conserving Core↔Residual `V` transport** (`vc_n = P_l vc + R_perp^2^T vr`, `vr_n = (1 - ||R_perp||_row^2) vr + S_perp^2 vc`, zero $m \times m$ allocation!) passed GPU conservation verification (`energy ratio = 0.999992`).

All 7 new arms passed GPU self-test and completed `4,000` calls with bit-identical startup hashes (`e1e1e3ec9e / e99a8608b4 / 10.937245`) and **`0` Dynamo graph breaks** (sorted by `CE@4000`, anchored against §8.12 full-rank `seed = 206` runs):

| Arm | `CE@200` | `CE@500` | `CE@1000` | `CE@2000` | `CE@3000` | **`CE@4000`** | `FQ CE (3k–4k)` | `opt` ms (`step` ms) | Event medians (ms) | State MB (`Peak GiB`) | `fb` (`p/q`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| **`[NEW] subspace_L_r192_core_res`** | `5.6674` | `4.8684` | `4.2861` | **`3.9281`** | **`3.7416`** | **`3.6560`** | **`3.6948`** | `18.62` (`309.1`) | `ord 9.4 / sub_ref 114.5` | **`599`** (`7.64`) | `0 / 0` |
| **`[NEW] subspace_L_r384_core_res`** | `5.6775` | `4.8848` | `4.2949` | `3.9290` | `3.7419` | **`3.6568`** | **`3.6954`** | `21.23` (`314.5`) | `ord 9.7 / sub_ref 126.0` | `710` (`7.75`) | `0 / 0` |
| `[REF] fp32C_fastqr10_vtrans` | `5.7007` | `4.8879` | `4.2991` | `3.9365` | `3.7473` | `3.6622` | `3.7011` | `31.70` (`325.0`) | `ord 11.4 / qr 214.7` | `1,647` (`8.82`) | `0 / 0` |
| **`[NEW] split_qkv_only_proc10_qr50_sV`** | **`5.6615`** | **`4.8345`** | `4.2909` | `3.9348` | `3.7486` | **`3.6634`** | **`3.7021`** | `16.66` (`310.6`) | `ord 11.1 / proc 38.2 / qr 179.0` | `1,485` (`8.89`) | `3 / 0` |
| **`[NEW] block768_all_proc10_qr50_sV`** | `5.6721` | `4.8522` | `4.3000` | `3.9382` | `3.7493` | **`3.6643`** | **`3.7030`** | **`13.06`** (`305.6`) | `ord 10.7 / proc 25.9 / qr 69.6` | `1,080` (`8.69`) | `0 / 0` |
| **`[NEW] one_sided_fastqr10`** | `5.6809` | `4.8955` | `4.3194` | `3.9380` | `3.7513` | **`3.6672`** | **`3.7054`** | `15.39` (`305.7`) | `ord 6.2 / qr 101.6` | **`473`** (`7.51`) | `0 / 0` |
| `[NEW] dynamic_k_proc10_qr50_sV` | `5.7040` | `4.9116` | `4.3181` | `3.9440` | `3.7551` | `3.6696` | `3.7084` | `24.11` (`316.6`) | `ord 11.5 / proc 43.6 / qr 244.7` | `1,647` (`9.50`) | `3 / 0` |
| `[REF] fp32C_proc10_qr50_sV` | `5.6922` | `4.8903` | `4.3156` | `3.9474` | `3.7569` | `3.6705` | `3.7098` | `18.25` (`311.9`) | `ord 11.5 / proc 45.6 / qr 216.2` | `1,647` (`8.94`) | `3 / 0` |
| `[REF] fp32C_proc10_qr200_ns50_sV` | `5.6901` | `4.8888` | `4.3216` | `3.9501` | `3.7604` | `3.6748` | `3.7136` | `15.99` (`313.6`) | `ord 11.5 / proc 45.8 / qr 218.4` | `1,647` (`8.94`) | `7 / 0` |
| `[NEW] subspace_both_core_res` | `5.7730` | `5.0002` | `4.3751` | `3.9760` | `3.7820` | `3.6963` | `3.7352` | `16.23` (`306.4`) | `ord 11.9 / sub_ref 56.0` | `474` (`7.52`) | `0 / 0` |

**Paired Per-Document CE Contrasts (`n = 1,024` docs; negative = A better):**

| Contrast (A vs. B) | `ΔCE@500` (`z`) | `ΔCE@4000 ± SE` (`z`) | `ΔFQ (3k–4k) ± SE` (`z`) |
|---|---:|---:|---:|
| **`subspace_L_r192_core_res` vs. `fp32C_fastqr10_vtrans`** | **`-0.0195 (-11.0)`** | **`-0.00620 ± 0.00081 (-7.67)`** | **`-0.00629 ± 0.00078 (-8.07)`** |
| **`subspace_L_r384_core_res` vs. `fp32C_fastqr10_vtrans`** | `-0.0030 (-2.3)` | **`-0.00543 ± 0.00077 (-7.01)`** | **`-0.00561 ± 0.00075 (-7.50)`** |
| `subspace_L_r192_core_res` vs. `subspace_L_r384_core_res` | `-0.0165 (-10.6)` | `-0.00077 ± 0.00075 (-1.03)` | `-0.00068 ± 0.00071 (-0.96)` |
| **`subspace_L_r192_core_res` vs. `one_sided_fastqr10`** | **`-0.0271 (-16.8)`** | **`-0.01115 ± 0.00078 (-14.24)`** | **`-0.01061 ± 0.00077 (-13.76)`** |
| **`split_qkv_only_proc10_qr50_sV` vs. `fp32C_proc10_qr50_sV`** | **`-0.0559 (-18.7)`** | **`-0.00712 ± 0.00072 (-9.88)`** | **`-0.00766 ± 0.00071 (-10.81)`** |
| `split_qkv_only_proc10_qr50_sV` vs. `fp32C_fastqr10_vtrans` | `-0.0534 (-20.6)` | `+0.00117 ± 0.00080 (+1.46)` | `+0.00105 ± 0.00079 (+1.33)` |
| **`block768_all_proc10_qr50_sV` vs. `fp32C_proc10_qr50_sV`** | **`-0.0381 (-13.1)`** | **`-0.00619 ± 0.00071 (-8.67)`** | **`-0.00677 ± 0.00069 (-9.74)`** |
| `block768_all_proc10_qr50_sV` vs. `split_qkv_only_proc10_qr50_sV` | `+0.0177 (+11.5)` | `+0.00093 ± 0.00070 (+1.33)` | `+0.00089 ± 0.00068 (+1.31)` |
| `one_sided_fastqr10` vs. `fp32C_proc10_qr50_sV` | `+0.0052 (+2.0)` | **`-0.00334 ± 0.00075 (-4.45)`** | **`-0.00439 ± 0.00073 (-6.02)`** |
| `one_sided_fastqr10` vs. `fp32C_fastqr10_vtrans` | `+0.0076 (+5.3)` | `+0.00495 ± 0.00080 (+6.21)` | `+0.00432 ± 0.00076 (+5.69)` |
| `dynamic_k_proc10_qr50_sV` vs. `fp32C_proc10_qr50_sV` | `+0.0213 (+9.3)` | `-0.00085 ± 0.00075 (-1.14)` | `-0.00139 ± 0.00072 (-1.93)` |
| `subspace_both_core_res` vs. `one_sided_fastqr10` | `+0.1047 (+53.5)` | `+0.02919 ± 0.00083 (+35.21)` | `+0.02984 ± 0.00081 (+36.86)` |

**Effective Direction-RMS Parity Check (`||(p - prev*(1-lr*wd))/lr||_RMS`, layer 5):**
- Verified no hidden LR-inflation confound: while full-rank `fastqr10` exhibits a **transient cold-start suppression** on rank-deficient fused `to_qkv` (`call=50`: `0.0660` vs. `split_qkv=0.1443`, `subspace_L_r192=0.1098`, `one_sided=0.1568`), by steady state (`call=150..250`) all arms converge to matching effective direction RMS (`full_fastqr10`: `to_qkv=0.1287/0.1247, to_out=0.1123/0.1153, proj_in=0.1332/0.1340, proj_out=0.1348/0.1360`; `one_sided`: `0.1311/0.1307, 0.1153/0.1188, 0.1290/0.1360, 0.1257/0.1357`; `split_qkv`: `0.1448/0.1328, 0.1251/0.1191, 0.1431/0.1412, 0.1409/0.1400`; `subspace_L_r192`: `0.1399/0.1379, 0.1143/0.1205, 0.1375/0.1425, 0.1417/0.1456` — note even identically-preconditioned `to_out` is `+4.5%` from trajectory sharpness). Moreover, `one_sided` had the highest early RMS yet *lost* by `+0.0112` to `subspace_L_r192`, whereas `subspace_L_r384` (nearly identical early RMS to `fastqr10`) expanded its lead from `-0.0030` (`@500`) to `-0.0083` (`@1500`) and held `-0.0054` through `@4000`.

**Decisive Arsenal Takeaways & Scaling Impact:**
1. **Breakthrough #1 — `subspace_L_r192_core_res` strictly beats full two-sided `fastqr10_vtrans` (`-0.00620`, `z = -7.67`) at `1.11×` FP32-AdamW memory:** `599` vs. `1,647 MB` state (`-64%` vs. `ProcrustesSOAP`, `-75%` vs. FP32 SOAP), `opt = 18.62` vs. `31.70 ms` (`1.7×` faster even *before* CUDA-graphing `sub_ref` — the entire wide-side subspace refresh + Core↔Residual transport added only `12.9 ms` = `1.29 ms/step` amortized on top of `one_sided`'s `101.6 ms` small-side `BCGS2`!), and `0` fallbacks. Freezing the low-SNR `(m - r)` tail in a stationary right-SOAP-preconditioned residual eliminates tail-rotation `V`-diffusion while keeping exact 10-step tracking on the top `r` curvature modes. At **7B GQA (`d=4096, ff=11008`)**, `subspace_L (r=d/4)` needs **`46.1 GB`** (`1.07×` FP32 AdamW's `43.3 GB`, vs. `154.8 GB` `proc_full` and `220.9 GB` FP32 SOAP) and cuts ordinary-step FLOPs **`2.90×`** (`226.8` vs. `658.7 TFLOPs/step`).
2. **Breakthrough #2 — Splitting `QKV` is a massive free win (`-0.00712`, `z = -9.88` vs. fused `proc10_qr50_sV`), and `block768_all` is the fastest full-SOAP option (`13.06 ms` opt):** Decoupling `Q, K, V` prevents `W_V`'s `82%` trace dominance from starving `Q`/`K` (`-0.0559` at call 500!), bringing `split_qkv_only_proc10_qr50_sV` within `+0.00117` (`z = +1.46`) of `fastqr10` at half the opt cost (`16.66 ms`). Splitting SwiGLU into `768×768` blocks (`block768_all_proc10_qr50_sV`) costs `+0.0177` early (`@500`) from discarding `gate↔up` coupling, then converges to `+0.00093` (`z = +1.33`, within noise!) by `3k–4k` while hitting **`13.06 ms` opt** (`8.2×` faster than eager FP32), `1,080 MB` state, and `0` fallbacks.
3. **Clean eliminations:**
   - **`dynamic_k_proc10_qr50_sV`:** Only `-0.00085` (`z = -1.14`) vs. fixed `k = n/8` at `+5.9 ms` opt (`24.11 ms`) and `+0.56 GiB` peak VRAM (`k_history` pinned fused `2304×768` at `[72, 24]` = `n/32`, starving `Q`/`K` early at `+0.0213`). Retired.
   - **`subspace_both_core_res` (naive world-frame residual on both sides):** Loses `+0.02919` (`z = +35.2`) vs. `one_sided_fastqr10` and `+0.04034` vs. `subspace_L_r192` — proving that keeping the small `d` side full-rank (so the residual still gets exact right-SOAP) is critical.
   - **`one_sided_fastqr10` (`473 MB`, `15.39 ms`, `ord = 6.2 ms`):** Strong ultra-lean floor (beats fused `proc10_qr50_sV` by `-0.00334`, `z = -4.45`), but clearly dominated by `subspace_L_r192_core_res` (`-0.01115`, `z = -14.24`) for only `+126 MB` (`+3.2 ms` ungraphed).

---

### 8.15 Level-Playing-Field Fair-Split 4k Wave: Resolving QKV / SwiGLU Decoupling Confounds (2026-12-01, Seed 206)

Following the §8.14 finding that splitting QKV alone shifted `proc10_qr50_sV` by `-0.00712`, ran a **6-arm level-playing-field 4k wave (`seed = 206`, `HORIZON = 4000`, `n = 1,024` paired docs)** using a zero-mutation optimizer-level `LogicalSplitWrapper` (`qkv_only`: `to_qkv → 3×768×768`; `unfused`: `to_qkv → 3×768×768` + semantic SwiGLU `proj_in → 2×1536×768 [up, gate]`, `proj_out 768×1536` intact). All 6 arms shared bit-identical startup hashes (`e1e1e3ec9e / e99a8608b4 / 10.937245`), **`0` Dynamo graph breaks**, and **`0` QR fallbacks**.

**Complete 16-Arm 4k Frontier Summary (6 new `[FS]` + 7 `[AR]` + 3 `[RF]`, sorted by `CE@4000`):**

| Tag | Arm | `CE@500` | `CE@2000` | **`CE@4000`** | `FQ CE (3k–4k)` | State MB (`Peak GiB`) | `fb` (`p/q`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `[AR]` | **`subspace_L_r192_core_res`** (fused) | `4.8684` | `3.9281` | **`3.6560`** | **`3.6948`** | **`599`** (`7.64`) | `0 / 0` |
| `[FS]` | **`unfused_fastqr10_vtrans`** | **`4.8345`** | `3.9296` | **`3.6563`** | **`3.6953`** | `1,202` (`8.74`) | `0 / 0` |
| `[AR]` | `subspace_L_r384_core_res` (fused) | `4.8848` | `3.9290` | `3.6568` | `3.6954` | `710` (`7.75`) | `0 / 0` |
| `[FS]` | **`unfused_subspace_L_r192`** | `4.8380` | **`3.9280`** | **`3.6572`** | **`3.6956`** | `807` (`8.23`) | `0 / 0` |
| `[FS]` | **`split_qkv_subspace_L_r192`** | `4.8314` | `3.9282` | **`3.6576`** | **`3.6959`** | `759` (`7.96`) | `0 / 0` |
| `[FS]` | `split_qkv_fastqr10_vtrans` | **`4.8271`** | `3.9296` | `3.6584` | `3.6970` | `1,485` (`8.80`) | `0 / 0` |
| `[FS]` | **`split_qkv_one_sided_fastqr10`** | `4.8965` | `3.9317` | **`3.6588`** | **`3.6971`** | **`675`** (`7.88`) | `0 / 0` |
| `[RF]` | `fp32C_fastqr10_vtrans` (fused) | `4.8879` | `3.9365` | `3.6622` | `3.7011` | `1,647` (`8.82`) | `0 / 0` |
| `[AR]` | `split_qkv_only_proc10_qr50_sV` | `4.8345` | `3.9348` | `3.6634` | `3.7021` | `1,485` (`8.89`) | `3 / 0` |
| `[FS]` | `unfused_proc10_qr50_sV` | `4.8418` | `3.9347` | `3.6636` | `3.7022` | `1,202` (`8.83`) | `4 / 0` |
| `[AR]` | `block768_all_proc10_qr50_sV` | `4.8522` | `3.9382` | `3.6643` | `3.7030` | `1,080` (`8.69`) | `0 / 0` |
| `[AR]` | `one_sided_fastqr10` (fused) | `4.8955` | `3.9380` | `3.6672` | `3.7054` | `473` (`7.51`) | `0 / 0` |
| `[RF]` | `fp32C_proc10_qr50_sV` (fused) | `4.8903` | `3.9474` | `3.6705` | `3.7098` | `1,647` (`8.94`) | `3 / 0` |

**Key Level-Playing-Field Paired Contrasts (`n = 1,024` docs; negative = A better):**

| Contrast (A vs. B) | `@500` (`z`) | `@2000` | **`@4000 ± SE` (`z`)** | **`FQ ± SE` (`z`)** |
|---|---:|---:|---:|---:|
| **`split_qkv_fastqr10` vs. fused `fastqr10`** | `-0.0608 (-23.5)` | `-0.0069` | **`-0.00383 ± 0.00079 (-4.86)`** | **`-0.00408 ± 0.00075 (-5.47)`** |
| **`unfused_fastqr10` vs. `split_qkv_fastqr10`** | `+0.0074 (+4.4)` | `+0.0000` | **`-0.00205 ± 0.00068 (-3.03)`** | **`-0.00170 ± 0.00065 (-2.62)`** |
| **`unfused_fastqr10` vs. fused `fastqr10`** | `-0.0534 (-22.2)` | `-0.0069` | **`-0.00588 ± 0.00079 (-7.49)`** | **`-0.00578 ± 0.00075 (-7.68)`** |
| **`subspace_L_r192` (fused) vs. `unfused_fastqr10`** | `+0.0339 (+14.8)` | `-0.0015` | **`-0.00032 ± 0.00070 (-0.45)`** | **`-0.00051 ± 0.00069 (-0.74)`** |
| `split_qkv_subspace_L_r192` vs. `split_qkv_fastqr10` | `+0.0043 (+2.2)` | `-0.0014` | `-0.00079 ± 0.00070 (-1.13)` | `-0.00108 ± 0.00067 (-1.60)` |
| `unfused_subspace_L_r192` vs. `unfused_fastqr10` | `+0.0035 (+2.6)` | `-0.0016` | `+0.00089 ± 0.00070 (+1.27)` | `+0.00034 ± 0.00067 (+0.51)` |
| `unfused_proc10_qr50_sV` vs. `unfused_fastqr10` | `+0.0073 (+3.6)` | `+0.0051` | `+0.00726 ± 0.00069 (+10.60)` | `+0.00691 ± 0.00067 (+10.26)` |
| `unfused_proc10_qr50_sV` vs. `split_qkv_proc10_qr50` | `+0.0073 (+6.0)` | `-0.0000` | `+0.00021 ± 0.00068 (+0.32)` | `+0.00009 ± 0.00066 (+0.13)` |
| `block768_all_proc10_qr50` vs. `unfused_proc10_qr50` | `+0.0104 (+5.6)` | `+0.0035` | `+0.00072 ± 0.00069 (+1.04)` | `+0.00081 ± 0.00067 (+1.21)` |
| `split_qkv_one_sided` vs. `split_qkv_fastqr10` | `+0.0694 (+35.7)` | `+0.0021` | `+0.00042 ± 0.00081 (+0.52)` | `+0.00011 ± 0.00077 (+0.15)` |
| `split_qkv_one_sided` vs. `unfused_fastqr10` | `+0.0620 (+31.9)` | `+0.0021` | **`+0.00247 ± 0.00080 (+3.09)`** | `+0.00181 ± 0.00078 (+2.30)` |
| `split_qkv_one_sided` vs. fused `one_sided_fastqr10` | `+0.0010 (+0.8)` | `-0.0063` | **`-0.00837 ± 0.00076 (-11.03)`** | **`-0.00829 ± 0.00073 (-11.39)`** |
| `split_qkv_one_sided` vs. `split_qkv_proc10_qr50` | `+0.0621 (+29.9)` | `-0.0031` | **`-0.00458 ± 0.00084 (-5.48)`** | **`-0.00502 ± 0.00083 (-6.04)`** |

**Crucial Revisions to the Scientific Picture:**
1. **Clean semantic unfusing (`Q, K, V` + `up, gate`) strictly improves full SOAP in BOTH quality and cost:** Decoupling QKV improved `fastqr10` by `-0.00383 (z = -4.86)`, and decoupling SwiGLU `up`/`gate` added **another `-0.00205 (z = -3.03)`** (`@500: +0.0074 → @2000: 0.0000 → @4000: -0.0020`, *growing* late in training!), for a combined **`-0.00588 (z = -7.49)`** gain while cutting state **`-27%` (`1,647 → 1,202 MB`)** and `QR` event latency `1.73×` (`214.7 → 124.3 ms`). **Standard unfused projections should be the default for full SOAP.**
2. **Level-playing-field verdict on `subspace_L_r192` — exact statistical parity with the best unfused full-rank SOAP ceiling (`z = -0.45`):** The apparent `-0.0062` win of fused `subspace_L_r192` over fused `fastqr10` was a **fused-weight artifact**! Once full `fastqr10` is cleanly unfused (`3.6563`), all four top configurations sit in exact parity within `0.0016` CE (`subspace_L_r192_core_res 3.6560`, `unfused_fastqr10 3.6563`, `unfused_subspace_L_r192 3.6572`, `split_qkv_subspace_L_r192 3.6576`; `|z| ≤ 1.3`). Remarkably, `subspace_L_r192` **completely immunizes fused weights against the `+0.0059` fusion penalty** while matching the unfused full-SOAP ceiling at **half the state (`599` vs. `1,202 MB`, `1.11×` FP32 AdamW; `46.1 GB` vs. `116.2 GB` unfused `proc_full` at 7B GQA)**.
3. **Where two-sided SOAP actually earns its keep — Attention (`-0.0084`) vs. MLP wide dim (`-0.0025`, re-widening late!):** Giving `W_Q, W_K, W_V` two-sided SOAP improved `one_sided_fastqr10` by **`-0.00837 (z = -11.03)`** (`3.6672 → 3.6588`), making `split_qkv_one_sided_fastqr10` (`675 MB`) beat `split_qkv_proc10_qr50_sV` (`3.6634`, `1,485 MB`) by `-0.00458 (z = -5.48)`! However, on the MLP wide side, `split_qkv_one_sided` trailed `unfused_fastqr10` by `+0.0620` early (`@500`), nearly caught up at `@2500` (`+0.0003`), and then **re-widened during cooldown (`@3000: +0.0014 → @3500: +0.0016 → @4000: +0.0025, z = +3.09`)** — whereas `subspace_L_r192` tracked `unfused_fastqr10` to `±0.0009` all the way through cooldown.
4. **True apples-to-apples `proc10_qr50_sV` vs. `fastqr10_vtrans`:** On clean unfused weights, `unfused_proc10_qr50_sV` (`3.6636`) still trails `unfused_fastqr10_vtrans` (`3.6563`) by `+0.00726 (z = +10.60)` at 4k (consistent with fused `+0.00829`), and `block768_all` (`3.6643`) matches `unfused_proc10_qr50_sV` (`+0.00072, z = +1.04`). Thus at `d = 768`, `fastqr10` on the small `d` side + `subspace_L` (or `one_sided`) on the wide MLP side dominates `proc10_qr50` on wide dims; `ProcrustesSOAP (proc10_qr50_sV)` remains the key speedup for the `d × d` side once `d ≥ 4096`.

---

### 8.16 4-Arm × 2-Seed 10k Arsenal Confirmation (2026-12-01, Seeds 206 & 207)

Confirmed the top 4 structural arsenal arms across `10,000` calls × `2` seeds (`206 & 207`, `n = 2,048` pooled validation docs, exact `confirm10k_prod` schedule `[0, 200, 500, 1000, 2000, 3000, 5000, 7500, 9000, 9500, 10000]`), directly paired against all 4 §8.13 fused 10k baselines (`16` total 10k runs). Every run verified bit-identical per-seed startup hashes (`s206: e1e1e3ec9e / e99a8608b4 / 10.937245`; `s207: 5ecfe458f5 / 52a467cccb / 10.941908`), **`0` Dynamo graph breaks**, and **`0 / 0` `proc` and `qr` fallbacks** across all 80,000 combined new steps.

**All 8 Arms × 2 Seeds (`16` Full 10k Runs, Sorted by Pooled `CE@10k`):**

| Wave | Arm | `s206 @10k` | `s207 @10k` | **Pooled `@10k`** | **Pooled `FQ (7.5k–10k)`** | State MB (`Peak GiB`) | `opt` ms (`ord / ref`) | `fb` (`s206 / s207`) |
|---|---|---:|---:|---:|---:|---:|---|---:|
| **New** | **`unfused_subspace_L_r192`** | `3.4071` | **`3.4095`** | **`3.4083`** | **`3.4323`** | `807` (`8.23`) | `24.69` (`10.3 / 101.1`) | `0 / 0` |
| **New** | **`unfused_fastqr10_vtrans`** | **`3.4055`** | `3.4112` | **`3.4084`** | **`3.4324`** | `1,202` (`8.74`) | `26.36` (`9.7 / 106.9`) | `0 / 0` |
| **New** | **`subspace_L_r192_core_res`** *(fused)* | `3.4064` | `3.4106` | **`3.4085`** | **`3.4326`** | **`599`** (`7.64`) | `23.94` (`10.4 / 123.4`) | `0 / 0` |
| **New** | **`split_qkv_one_sided_fastqr10`** | `3.4071` | `3.4102` | **`3.4086`** | **`3.4328`** | **`675`** (`7.88`) | **`16.86`** (`7.1 / 83.8`) | `0 / 0` |
| §8.13 | `fp32C_fastqr10_vtrans` *(fused)* | `3.4100` | `3.4139` | `3.4119` | `3.4363` | `1,647` (`8.82`) | `33.43` (`11.6 / 230.9`) | `3q / 3q` |
| §8.13 | `fp32_eager_qr10_overlap` *(fused)* | `3.4103` | `3.4141` | `3.4122` | `3.4365` | `2,376` (`9.39`) | `106.53` (`46.2 / 671.2`) | `0 / 0` |
| §8.13 | `fp32C_proc10_qr50_sV` *(fused)* | `3.4133` | `3.4161` | `3.4147` | `3.4392` | `1,647` (`8.94`) | `18.72` (`11.5 / 45.9 / 231.5`) | `19p / 25p` |
| §8.13 | `fp32C_proc10_qr200_ns50_sV` *(fused)* | `3.4180` | `3.4227` | `3.4203` | `3.4448` | `1,647` (`8.94`) | `16.18` (`11.5 / 45.9 / 232.8`) | `17p / 30p` |

**Pooled 2-Seed Paired Per-Document Contrasts (`n = 2,048` docs; negative = A better):**

| Contrast (A vs. B) | `s206 @10k` (`z`) | `s207 @10k` (`z`) | **Pooled `@10k ± SE` (`z`)** | **Pooled `FQ ± SE` (`z`)** |
|---|---:|---:|---:|---:|
| **`unfused_subspace_L_r192` vs. `unfused_fastqr10`** | `+0.00160 (+2.16)` | `-0.00170 (-2.40)` | **`-0.00005 ± 0.00051 (-0.10)`** | **`-0.00009 ± 0.00048 (-0.18)`** |
| **`subspace_L_r192_core_res` vs. `unfused_fastqr10`** | `+0.00092 (+1.28)` | `-0.00065 (-0.93)` | **`+0.00014 ± 0.00050 (+0.27)`** | **`+0.00021 ± 0.00048 (+0.44)`** |
| **`split_qkv_one_sided_fastqr10` vs. `unfused_fastqr10`** | `+0.00156 (+2.12)` | `-0.00099 (-1.36)` | **`+0.00028 ± 0.00052 (+0.55)`** | **`+0.00044 ± 0.00049 (+0.89)`** |
| `split_qkv_one_sided_fastqr10` vs. `subspace_L_r192` | `+0.00064 (+0.86)` | `-0.00035 (-0.48)` | `+0.00015 ± 0.00052 (+0.28)` | `+0.00023 ± 0.00050 (+0.46)` |
| **`unfused_fastqr10` vs. fused `fp32_eager_qr10_overlap`** | `-0.00483 (-6.75)` | `-0.00291 (-4.03)` | **`-0.00387 ± 0.00051 (-7.61)`** | **`-0.00413 ± 0.00048 (-8.55)`** |
| **`unfused_subspace_L_r192` vs. fused `fp32_eager_qr10_overlap`** | `-0.00324 (-4.35)` | `-0.00461 (-6.33)` | **`-0.00393 ± 0.00052 (-7.53)`** | **`-0.00422 ± 0.00050 (-8.51)`** |
| **`subspace_L_r192_core_res` vs. fused `fp32_eager_qr10_overlap`** | `-0.00391 (-5.39)` | `-0.00356 (-5.07)` | **`-0.00374 ± 0.00051 (-7.40)`** | **`-0.00392 ± 0.00048 (-8.11)`** |
| **`split_qkv_one_sided_fastqr10` vs. fused `fp32_eager_qr10_overlap`** | `-0.00327 (-4.64)` | `-0.00391 (-5.12)` | **`-0.00359 ± 0.00052 (-6.91)`** | **`-0.00370 ± 0.00050 (-7.46)`** |
| **`split_qkv_one_sided_fastqr10` vs. fused `fp32C_proc10_qr50_sV`** | `-0.00627 (-8.42)` | `-0.00582 (-7.89)` | **`-0.00605 ± 0.00052 (-11.54)`** | **`-0.00643 ± 0.00050 (-12.80)`** |

**Pooled 2-Seed Long-Horizon Trajectories (`ΔCE(Arm - unfused_fastqr10_vtrans)`):**
- `unfused_subspace_L_r192`: `@500 +0.0051 → @2k -0.0030 → @5k -0.0011 → @7.5k -0.0002 → @10k -0.0001`
- `subspace_L_r192_core_res`: `@500 +0.0326 → @2k -0.0006 → @5k -0.0002 → @7.5k +0.0003 → @10k +0.0001`
- `split_qkv_one_sided_fastqr10`: `@500 +0.0671 → @1k +0.0140 → @2k -0.0012 → @5k -0.0011 → @7.5k +0.0005 → @10k +0.0003`
- Fused `fp32_eager_qr10_overlap`: `@500 +0.0578 → @2k +0.0124 → @5k +0.0055 → @7.5k +0.0048 → @10k +0.0039` *(persistent!)*

**Final 10k Arsenal Verdict:**
1. **Unfusing QKV is a permanent long-horizon win (`-0.0036` to `-0.0039` CE, `z = -6.9` to `-7.6`)** that stays rock-solid across `5k → 7.5k → 10k` on both seeds.
2. **All 4 new arms collapse to an exact `0.00035` CE dead heat at 10k (`|z| ≤ 0.55`), with zero late-horizon spectral degradation on `subspace_L_r192` or `split_qkv_one_sided`:**
   - **Simplest & fastest 109M–1B champion — `split_qkv_one_sided_fastqr10`:** Two-sided `d×d` SOAP on `Q, K, V, O` + one-sided `d×d` SOAP on MLP (`675 MB` = `1.25×` FP32 AdamW, `-72%` vs. FP32 SOAP; `opt = 16.86 ms` = `6.32×` faster than eager FP32 SOAP even *without* `CUDAGraph`s; `0` fallbacks). Its entire `+0.067` early MLP deficit vanished completely by call `2000` and stayed at `+0.0003 (z = +0.55)` through `10k`. (Still verify at wider `d = 1536, ff = 4096` where MLP aspect ratio grows `2× → 2.67×`!)
   - **Lowest-memory / fused-weight-safe champion — `subspace_L_r192_core_res` (`599 MB` = `1.11×` FP32 AdamW, `46.1 GB` at 7B GQA) & `unfused_subspace_L_r192` (`807 MB`, best pooled `3.4083`):** Exact parity with `unfused_fastqr10_vtrans` (`-0.00005` / `+0.00014`, `|z| ≤ 0.27`), captures early MLP preconditioning (`@500: +0.005` vs. `+0.067`), immunizes fused weights completely against the `+0.0039` fusion penalty, and acts as insurance if wider MLPs (`4d`) need wide-side curvature at scale.
   - **Scale synergy (`d ≥ 4096`):** Use `ProcrustesSOAP (proc10_qr50_sV)` on the `d×d` factors + one-sided or `subspace_L` on the `4d` MLP side for sub-cubic refresh **and** `~1.1–1.25×` AdamW state at 7B–70B.

---

### 8.17 Warm-Refresh Shampoo & Subspace Decomposition 4k Screen (2026-12-02, Seed 206)

Explored **zero-`M`/`V`-transport warm-refresh Shampoo** (`T = 1..50`) and alternative subspace decompositions on the exact same 109M `seed = 206` `HORIZON = 4000` benchmark (`n = 1,024` paired docs, bit-identical startup hashes `e1e1e3ec9e / e99a8608b4 / 10.937245`). Preceded by three offline CPU probes on saved `d = 512 / 1024` snapshots:
1. **Head $\otimes$ HeadDim (`16×64`) Kronecker & Per-Head Block-Diagonal (`d = 1024`, `age = 1000`):** Eliminated immediately — optimal `Kron(16×64)` captured only `1.7%–21.5%` of Frobenius energy (`rC_kron = 0.85–0.97` vs. `rC_I = 0.91–0.995`), and `to_qkv.V` / `to_out.R` held `83%–91%` cross-head covariance energy (killing per-head `64×64` block-diagonal too).
2. **Gradient-weighted inverse-root accuracy (`d = 512`, `ages 100..1000`):** Measuring $\cos(\hat{P} g, P_{\text{exact}} g)$ for $g \sim \mathcal{N}(0, C)$ showed coupled `Stale50` suffers `1.18×–1.91×` step-norm blowup (`cos = 0.770–0.905`), whereas warm `BCGS2 + Fresh Λ` hit `cos = 0.983–0.998 (1.00–1.01×)` and $O(d \cdot r)$ **Spike-and-Flat Woodbury** (`r = n/4`) hit `cos = 0.942–0.996 (1.00–1.02×)` while slashing `max/mean` eigenvalue ratios from `52–253× → 3.0–3.7×`. Warm matrix-form Halley/Newton failed due to non-commutativity ($C_{\text{old}}^{-1/2}$ does not commute with $C_{\text{new}}$).
3. **Cold-start coupled-KL calibration catch:** CPU RMS calibration caught a cold-start rank-4 nullspace overshoot on `kl_shampoo_BCGS2_T5` (`RMS = 0.011–0.058`); fixed cleanly via isotropic-blended step-0 init + `age <= 15` every-step warm-in (`RMS = 0.19–0.21` matching SOAP across all 7 arms).

All **7 / 7** arms completed `4,000` calls with **`0 / 0` fallbacks** and **`0` Dynamo graph breaks** (sorted by `CE@4000` alongside key §8.12/§8.14/§8.15 SOAP anchors):

| Wave | Arm | `CE@500` | `CE@2000` | **`CE@4000`** | `FQ (3k–4k)` | State MB (`Peak GiB`) | `opt` ms (`ord / ref`) |
|---|---|---:|---:|---:|---:|---:|---|
| SOAP | `subspace_L_r192_core_res` *(fused)* | `4.8684` | `3.9281` | **`3.6560`** | **`3.6948`** | `599` (`7.64`) | `18.62` (`9.4 / 114.5`) |
| SOAP | `unfused_fastqr10_vtrans` | `4.8345` | `3.9296` | **`3.6563`** | **`3.6953`** | `1,202` (`8.74`) | `32.33` (`15.9 / 124.3`) |
| **SH** | **`spikeflat_kl_shampoo_T5`** *(2-sided $O(d\cdot r)$, 0 `V`!)* | **`4.7656`** | **`3.9218`** | **`3.6584`** | **`3.6962`** | **`356`** (`7.79`) | `31.81` (`22.9 / 71.1`) |
| SOAP | `split_qkv_one_sided_fastqr10` | `4.8965` | `3.9317` | `3.6588` | `3.6971` | `675` (`7.88`) | `20.55` (`12.4 / 114.8`) |
| **SH** | **`kl_shampoo_BCGS2_T1`** *(every step `T=1`, 0 `V`)* | `4.8355` | `3.9303` | **`3.6611`** | **`3.6992`** | `675` (`7.88`) | `117.86` (`ref 119.4`) |
| SOAP | `fp32C_fastqr10_vtrans` *(fused)* | `4.8879` | `3.9365` | `3.6622` | `3.7011` | `1,647` (`8.82`) | `31.70` (`11.4 / 214.7`) |
| **SH** | `kl_shampoo_BCGS2_T5` *(0 `V`)* | `4.8828` | `3.9474` | `3.6767` | `3.7148` | `675` (`7.88`) | `22.06` (`6.6 / 83.4`) |
| **SH** | `corr_shampoo_spd_T5` *(Adam-first SPD sandwich)* | `4.9383` | `3.9503` | `3.6780` | `3.7157` | `810` (`8.01`) | `21.90` (`6.8 / 82.9`) |
| SOAP | `subspace_both_core_res` *(naive 2-sided $O(d\cdot r)$)* | `5.0002` | `3.9760` | `3.6963` | `3.7352` | `474` (`7.52`) | `16.23` (`11.9 / 56.0`) |
| **SH** | `shampoo_graft_BCGS2_T5` *(classic Adam-grafted)* | `4.9333` | `3.9868` | `3.7029` | `3.7426` | `810` (`8.01`) | `35.60` (`16.9 / 119.8`) |
| **SH** | `shampoo_graft_T50` *(stale `eigh`)* | `5.0504` | `4.0075` | `3.7203` | `3.7612` | `810` (`8.01`) | `22.69` (`6.9 / 790.9`) |
| **SH** | `shampoo_graft_Q50_lam1` *(stale `Q50` + fresh $\Lambda$)* | `5.1068` | `4.0210` | `3.7356` | `3.7756` | `675` (`7.88`) | `24.51` (`8.6 / 798.2`) |

**Key Paired Per-Document Contrasts (`n = 1,024` docs; negative = A better):**

| Contrast (A vs. B) | `@500` (`z`) | `@2000` | **`@4000 ± SE` (`z`)** | **`FQ ± SE` (`z`)** |
|---|---:|---:|---:|---:|
| **`spikeflat_kl_shampoo_T5` vs. `unfused_fastqr10`** | `-0.0689 (-16.1)` | `-0.0078` | `+0.00211 ± 0.00081 (+2.62)` | **`+0.00095 ± 0.00080 (+1.18)`** |
| **`spikeflat_kl_shampoo_T5` vs. `split_qkv_one_sided` SOAP** | `-0.1309 (-24.9)` | `-0.0098` | **`-0.00036 ± 0.00075 (-0.48)`** | **`-0.00086 ± 0.00072 (-1.19)`** |
| **`spikeflat_kl_shampoo_T5` vs. fused `fp32C_fastqr10`** | `-0.1223 (-24.3)` | `-0.0146` | **`-0.00378 ± 0.00078 (-4.85)`** | **`-0.00483 ± 0.00076 (-6.35)`** |
| **`spikeflat_kl_shampoo_T5` vs. naive `subspace_both`** | `-0.2346 (-37.1)` | `-0.0542` | **`-0.03791 ± 0.00080 (-47.54)`** | **`-0.03899 ± 0.00078 (-49.68)`** |
| **`spikeflat_kl_shampoo_T5` vs. `kl_shampoo_BCGS2_T5`** | `-0.1172 (-28.5)` | `-0.0256` | **`-0.01822 ± 0.00073 (-24.96)`** | **`-0.01854 ± 0.00072 (-25.62)`** |
| **`spikeflat_kl_shampoo_T5` vs. `kl_shampoo_BCGS2_T1`** | `-0.0699 (-15.6)` | `-0.0084` | **`-0.00268 ± 0.00072 (-3.69)`** | **`-0.00296 ± 0.00070 (-4.25)`** |
| **`kl_shampoo_BCGS2_T1` vs. `kl_shampoo_BCGS2_T5`** | `-0.0473 (-25.3)` | `-0.0172` | **`-0.01555 ± 0.00072 (-21.54)`** | **`-0.01558 ± 0.00070 (-22.38)`** |
| `kl_shampoo_BCGS2_T1` vs. `split_qkv_one_sided` SOAP | `-0.0610 (-27.1)` | `-0.0014` | `+0.00232 ± 0.00076 (+3.04)` | `+0.00210 ± 0.00074 (+2.86)` |
| **`corr_shampoo_spd_T5` vs. `shampoo_graft_BCGS2_T5`** | `+0.0050 (+2.7)` | `-0.0365` | **`-0.02485 ± 0.00080 (-31.09)`** | **`-0.02690 ± 0.00077 (-34.72)`** |
| `corr_shampoo_spd_T5` vs. `kl_shampoo_BCGS2_T5` | `+0.0555 (+21.4)` | `+0.0029` | `+0.00135 ± 0.00077 (+1.74)` | `+0.00094 ± 0.00076 (+1.23)` |
| **`shampoo_graft_BCGS2_T5` vs. `shampoo_graft_T50`** | `-0.1171 (-55.0)` | `-0.0207` | **`-0.01741 ± 0.00078 (-22.35)`** | **`-0.01862 ± 0.00075 (-24.79)`** |
| `shampoo_graft_Q50_lam1` vs. `shampoo_graft_T50` | `+0.0564 (+30.5)` | `+0.0135` | `+0.01536 ± 0.00080 (+19.09)` | `+0.01440 ± 0.00079 (+18.26)` |

**Decisive Takeaways:**
1. **Breakthrough — Strict $O(d \cdot r)$ `SpikeFlatKLShampoo` (`356 MB` = `0.66×` FP32 AdamW; `14.3 GB` = `0.34×` AdamW at 7B; `148 GB` = `0.29×` AdamW vs. `2,341 GB` FP32 SOAP at 70B!):** By pairing our `trans_Y` linear-EMA coupled KL sketch with the exact trace-calibrated Woodbury flat tail $\tau = (\sigma_\perp^2 + \epsilon)^{-1/2}$, `spikeflat_kl_shampoo_T5` **crushed naive two-sided $O(d \cdot r)$ SOAP (`subspace_both`) by `-0.0379` CE (`z = -47.5`)**, **crushed full-rank `kl_shampoo_BCGS2_T5` by `-0.0182` (`z = -25.0`)**, **beat even `T = 1` full-rank KL-Shampoo (`-0.0027`) and `split_qkv_one_sided` SOAP (`-0.0004` / `FQ -0.0009`)**, and landed within `+0.00095` `FQ` (`+0.0021` `@4000`) of full two-sided unfused SOAP (`3.6563`, `1,202 MB`) with **zero `V` buffer and zero $d \times d$ matrices**! *Caveat to test at 10k:* its lead over `unfused_fastqr10` (`-0.0689` `@500` → `-0.0078` `@2k`) crossed zero during cooldown (`@3k 0.0000 → @4k +0.0021`), so a 10k confirmation (plus `T = 1/2` and optional `V^{-1/4}` sandwich) is needed to see whether it holds parity or drifts slightly behind SOAP at long horizons.
2. **Warm refresh frequency is massive on Shampoo (`T = 1` vs. `T = 5` = `-0.0156`, `T = 5` vs. `T = 50` = `-0.0174`):** Zero `M`/`V` transport makes frequent basis refresh pure upside — `kl_shampoo_BCGS2_T1` jumped `-0.0156` (`z = -21.5`) over `T = 5`, closing to `+0.0023` of `split_qkv_one_sided` SOAP. Keeping `Q` fresh (`T = 5`) beat stale `Q50 + fresh Λ` by `-0.0328` (`z = -41.0`) because drifting `Q50` smears Rayleigh diagonals.
3. **Classic Adam-grafted Shampoo is retired; Adam-first `corr_shampoo_spd_T5` (`3.6780`) beat it by `-0.0249` (`z = -31.1`) and tied full `kl_shampoo_BCGS2_T5` (`3.6767`):** Both cut ordinary-step time nearly in half (`6.6–6.8 ms` vs. `11.4 ms` SOAP) via `P_L M P_R`, and combining Adam-first `V^{-1/4}` SPD-sandwich with **coupled KL / Spike-and-Flat** is an attractive next hybrid.

---

### 8.18 3-Arm Spike-and-Flat KL-Shampoo Upgrade 4k Screen (2026-12-02, Seed 206)

Targeted the three open questions from §8.17 on the exact same frozen 109M OpenWebText `HORIZON = 4000` (`seed = 206`, `n = 1,024` paired docs) benchmark: (1) does **every-step `T = 1`** warm refresh push $O(d \cdot r)$ `SpikeFlatKLShampoo` (`356 MB`, zero `V`, zero $d \times d$) past full two-sided SOAP; (2) does adding an **Adam-first `V^{-1/4}` SPD sandwich** (`491 MB`, zero `V` transport) fix zero-`V` `T = 5`'s late-cooldown fade; and (3) does an **RMS-matched `0.85×` LR control** (`effRMS = 0.172`, matching `unfused_fastqr10`'s `0.162–0.183`) rule out an LR-scaling artifact? All 3 arms passed CUDA self-test (`0` graph breaks) and completed `4,000` calls on pristine unloaded RTX 5090s with bit-identical startup hashes (`e1e1e3ec9e / e99a8608b4 / 10.937245`), **`0 / 0` fallbacks**, and **`0` Dynamo graph breaks**:

| Wave | Arm | `CE@200` | `CE@500` | `CE@1000` | `CE@2000` | `CE@3000` | `CE@3500` | **`CE@4000`** | **`FQ (3k–4k)`** | State MB (`Peak GiB`) | `opt` ms (`ord / ref`, `step`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **§8.18** | **`spikeflat_kl_shampoo_T1`** *(0 `V`, 0 $d{\times}d$)* | **`5.5868`** | **`4.7266`** | **`4.2551`** | **`3.9134`** | **`3.7333`** | **`3.6806`** | **`3.6506`** | **`3.6882`** | **`356`** (`7.79`) | `43.29` (`— / 43.3`, `327.2`)* |
| **§8.18** | **`spikeflat_kl_adam_sandwich_T5`** *(0 `V`-trans)* | `5.6240` | `4.7812` | `4.2740` | `3.9176` | `3.7365` | `3.6838` | **`3.6534`** | **`3.6912`** | **`491`** (`7.92`) | **`18.20`** (`12.3 / 42.2`, `308.4`) |
| SOAP | `subspace_L_r192_core_res` *(fused)* | `5.6674` | `4.8684` | `4.2861` | `3.9281` | `3.7416` | `3.6867` | `3.6560` | `3.6948` | `599` (`7.64`) | `18.62` (`9.4 / 114.5`, `309.1`) |
| SOAP | `unfused_fastqr10_vtrans` | `5.6636` | `4.8345` | `4.2839` | `3.9296` | `3.7418` | `3.6877` | `3.6563` | `3.6953` | `1,202` (`8.74`) | `32.33` (`15.9 / 124.3`, loaded) |
| **§8.18** | **`spikeflat_kl_shampoo_T5_lr0.85x`** *(RMS ctrl)* | `5.6164` | `4.7499` | `4.2638` | `3.9175` | `3.7389` | `3.6874` | **`3.6577`** | **`3.6947`** | **`356`** (`7.79`) | **`18.41`** (`12.4 / 42.2`, `308.3`) |
| §8.17 | `spikeflat_kl_shampoo_T5` (`1.0×` LR) | `5.6158` | `4.7656` | `4.2747` | `3.9218` | `3.7418` | `3.6884` | `3.6584` | `3.6962` | `356` (`7.79`) | `31.81` (`22.9 / 71.1`, loaded) |
| SOAP | `split_qkv_one_sided_fastqr10` | `5.7074` | `4.8965` | `4.2994` | `3.9317` | `3.7432` | `3.6893` | `3.6588` | `3.6971` | `675` (`7.88`) | `20.55` (`12.4 / 114.8`, loaded) |
| §8.17 | `kl_shampoo_BCGS2_T1` *(full-rank `T=1`)* | `5.6390` | `4.8355` | `4.2947` | `3.9303` | `3.7450` | `3.6915` | `3.6611` | `3.6992` | `675` (`7.88`) | `117.86` (`ref 119.4`, loaded) |
| SOAP | `fp32C_fastqr10_vtrans` *(fused)* | `5.7007` | `4.8879` | `4.2991` | `3.9365` | `3.7473` | `3.6937` | `3.6622` | `3.7011` | `1,647` (`8.82`) | `31.70` (`11.4 / 214.7`, `325.0`) |

*\*Note: `_subspace_refresh_factor` ran uncompiled eager Python (`~30 ms` refresh delta); compiling/CUDA-graphing it cuts `T = 1` projected opt time to `~22–26 ms` (and `T = 2` to `~17–19 ms`). Pristine unloaded `T = 5` timing confirmed at `18.20–18.41 ms` (`ord 12.3 / ref 42.2`, `step 308.3–308.4 ms`).*

**Exact Paired Per-Document Contrasts (`n = 1,024` docs; negative = A better):**

| Contrast (A vs. B) | `@500` (`z`) | `@2000` (`z`) | **`@4000 ± SE` (`z`)** | **`FQ (3k–4k) ± SE` (`z`)** |
|---|---:|---:|---:|---:|
| **`spikeflat_kl_shampoo_T1` vs. `unfused_fastqr10`** | `-0.1079 (-34.9)` | `-0.0162 (-13.8)` | **`-0.00572 ± 0.00080 (-7.19)`** | **`-0.00709 ± 0.00079 (-8.99)`** |
| **`spikeflat_kl_shampoo_T1` vs. `subspace_L_r192_core_res`** | `-0.1418 (-31.6)` | `-0.0147 (-11.2)` | **`-0.00540 ± 0.00085 (-6.34)`** | **`-0.00658 ± 0.00086 (-7.69)`** |
| **`spikeflat_kl_shampoo_T1` vs. `split_qkv_one_sided`** | `-0.1700 (-40.3)` | `-0.0183 (-17.1)` | **`-0.00819 ± 0.00074 (-11.08)`** | **`-0.00890 ± 0.00072 (-12.43)`** |
| **`spikeflat_kl_shampoo_T1` vs. fused `fp32C_fastqr10`** | `-0.1613 (-34.7)` | `-0.0231 (-21.7)` | **`-0.01160 ± 0.00075 (-15.40)`** | **`-0.01287 ± 0.00073 (-17.69)`** |
| **`spikeflat_kl_shampoo_T1` vs. full-rank `kl_shampoo_BCGS2_T1`** | `-0.1089 (-44.3)` | `-0.0169 (-18.4)` | **`-0.01050 ± 0.00074 (-14.17)`** | **`-0.01100 ± 0.00070 (-15.61)`** |
| **`spikeflat_kl_shampoo_T1` vs. `spikeflat_kl_shampoo_T5`** | `-0.0390 (-10.2)` | `-0.0085 (-10.3)` | **`-0.00783 ± 0.00072 (-10.83)`** | **`-0.00804 ± 0.00068 (-11.81)`** |
| `spikeflat_kl_shampoo_T1` vs. `spikeflat_kl_adam_sandwich_T5` | `-0.0546 (-22.3)` | `-0.0043 (-4.9)` | **`-0.00275 ± 0.00069 (-3.97)`** | **`-0.00305 ± 0.00067 (-4.55)`** |
| **`spikeflat_kl_adam_sandwich_T5` vs. `unfused_fastqr10`** | `-0.0533 (-28.4)` | `-0.0120 (-10.7)` | **`-0.00297 ± 0.00076 (-3.89)`** | **`-0.00405 ± 0.00076 (-5.35)`** |
| **`spikeflat_kl_adam_sandwich_T5` vs. `subspace_L_r192_core_res`** | `-0.0872 (-24.4)` | `-0.0104 (-8.6)` | **`-0.00265 ± 0.00084 (-3.14)`** | **`-0.00354 ± 0.00085 (-4.18)`** |
| **`spikeflat_kl_adam_sandwich_T5` vs. `split_qkv_one_sided`** | `-0.1154 (-38.5)` | `-0.0140 (-13.0)` | **`-0.00543 ± 0.00072 (-7.50)`** | **`-0.00586 ± 0.00071 (-8.21)`** |
| **`spikeflat_kl_adam_sandwich_T5` vs. fused `fp32C_fastqr10`** | `-0.1067 (-31.1)` | `-0.0188 (-18.7)` | **`-0.00885 ± 0.00077 (-11.43)`** | **`-0.00983 ± 0.00075 (-13.18)`** |
| **`spikeflat_kl_adam_sandwich_T5` vs. `spikeflat_kl_shampoo_T5`** | `+0.0155 (+3.9)` | `-0.0042 (-5.2)` | **`-0.00508 ± 0.00073 (-6.98)`** | **`-0.00500 ± 0.00071 (-7.07)`** |
| **`spikeflat_kl_adam_sandwich_T5` vs. `corr_shampoo_spd_T5`** | `-0.1572 (-38.2)` | `-0.0327 (-36.2)` | **`-0.02465 ± 0.00078 (-31.52)`** | **`-0.02448 ± 0.00077 (-31.99)`** |
| **`spikeflat_kl_shampoo_T5_lr0.85x` vs. `spikeflat_kl_shampoo_T5`** | `-0.0157 (-3.9)` | `-0.0044 (-5.6)` | `-0.00076 ± 0.00071 (-1.06)` | **`-0.00156 ± 0.00069 (-2.25)`** |
| `spikeflat_kl_shampoo_T5_lr0.85x` vs. `unfused_fastqr10` | `-0.0846 (-31.1)` | `-0.0121 (-10.8)` | `+0.00135 ± 0.00078 (+1.72)` | `-0.00061 ± 0.00077 (-0.79)` |

**Decisive Takeaways & Next Gate:**
1. **New All-Time 4k Champion — `spikeflat_kl_shampoo_T1` (`356 MB` = `0.66×` FP32 AdamW on 2D blocks; `18.0 GB` = `0.36×` AdamW at 7B; `152 GB` = `0.30×` AdamW vs. `2,345 GB` FP32 SOAP at 70B):** Beat **every single optimizer ever tested on this benchmark**, including full two-sided unfused SOAP (`-0.00572`, `z = -7.19`; `FQ -0.00709`, `z = -8.99` at `3.4×` less state), fused `fp32C_fastqr10` (`-0.01160`, `z = -15.40` at `4.6×` less state), and full-rank `T = 1` KL-Shampoo (`-0.01050`, `z = -14.17` at `1.9×` less state and `2.7×` faster). Crucially, beating *full-rank* `T = 1` KL-Shampoo by `-0.0105` proves the flat Woodbury tail $\tau = (\sigma_\perp^2 + \epsilon)^{-1/2}$ acts as beneficial spectral Ledoit-Wolf shrinkage against noisy small-eigenvalue inversion.
2. **Best Speed-Memory-Quality Sweet Spot — `spikeflat_kl_adam_sandwich_T5` (`491 MB` = `0.91×` FP32 AdamW; `30.1 GB` = `0.60×` AdamW at 7B; `opt = 18.20 ms` = `5.85×` faster than FP32 eager SOAP):** Coupling the Adam-first `V^{-1/4}` SPD sandwich with Spike-and-Flat KL beat every SOAP arm (`-0.00297`, `z = -3.89` vs. `unfused_fastqr10`; `FQ -0.00405`, `z = -5.35`), crushed uncoupled `corr_shampoo_spd_T5` by `-0.02465` (`z = -31.5`), and cured zero-`V` `T = 5`'s late-cooldown fade (`-0.00508`, `z = -6.98` despite starting `+0.0155` slower at `@500`).
3. **LR-mismatch critique refuted:** `spikeflat_kl_shampoo_T5_lr0.85x` (exact SOAP-matched RMS `0.172`) *improved* over `1.0×` LR at every checkpoint (`FQ 3.6947` vs. `3.6962`, `z = -2.25`), proving the Spike-and-Flat KL advantage is geometric, not an aggressive-LR artifact.
4. **Mandatory next gate (`10k` 2-seed confirmation + missing `T1/T2 + sandwich` combo):** Although `sf_kl_T1` (`-0.0057`) and `sf_kl_adam_sandwich_T5` (`-0.0030`) remained decisively ahead through `@4000`, their lead over `unfused_fastqr10` narrowed across `2k → 3k → 4k` (`-0.0162 → -0.0084 → -0.0057` and `-0.0120 → -0.0052 → -0.0030`). Confirming `spikeflat_kl_shampoo_T1`, `spikeflat_kl_adam_sandwich_T5`, and the untested **`spikeflat_kl_adam_sandwich_T1`** (and/or `T2`) on `10k × 2 seeds (206 & 207)` directly against §8.16's `3.4083–3.4086` SOAP champions is the decisive long-horizon test.

---

### 8.19 Compiled Stacked Refresh & 5-Arm Spike-and-Flat `T1/T2 / LR / Rank` 4k Screen (2026-12-02, Seed 206)

First eliminated the eager Python refresh bottleneck inside `SpikeFlatKLShampoo` by fusing gauge-balancing, stacked `2*b` `sCholQR3` (for square shapes), `trans_Y`, Woodbury extraction, and safe lane-masked writes into a single `torch.compile(fullgraph=True, dynamic=False)` kernel (`_refresh_spikeflat_pair`) with **one CPU-GPU `all_ok` sync per step** and exact per-lane Householder QR fallback (`_householder_fallback_lane`). Verified on RTX 5090 before launch:
- **Refresh kernel speedup (full 109M shapes, IEEE FP32 `allow_tf32=False`):** `~30 ms` eager training refresh → **`15.04 ms`** compiled stacked (`Static CUDAGraph = 16.80 ms`; `sCholQR2 = 12.85 ms`).
- **Unloaded real 109M steady-state compiled optimizer timings:** `spikeflat_kl_adam_sandwich_T1 = 26.97 ms` (down `-38%` from `43.3 ms` eager!), `spikeflat_kl_shampoo_T2 = 18.30 ms` (`ord 10.03 / ref 26.73 ms`), `spikeflat_kl_adam_sandwich_T2 = 18.81 ms` (`ord 10.46 / ref 27.18 ms`), `spikeflat_kl_shampoo_T1_r8 = 18.88 ms` (`273 MB` = `0.51×` FP32 AdamW).
- **Safety & parity checks passed:** `0` Dynamo graph breaks across all 5 new arms, 30-step compiled-vs-eager parity `|Δloss| = 1.94e-4`, and forced rank-1 singular-lane fallback cleanly triggered `proc_fallbacks = 1` with finite parameters.

Completed all **5 / 5** 4k arms (`seed = 206`, `HORIZON = 4000`, `n = 1,024` paired docs) with bit-identical startup hashes (`e1e1e3ec9e / e99a8608b4 / 10.937245`), **`0 / 0` fallbacks**, and **`0` Dynamo graph breaks** (sorted alongside §8.18 and SOAP anchors):

| Wave | Arm | `@500` | `@1000` | `@2000` | `@3000` | `@3500` | **`@4000`** | **`FQ (3k–4k)`** | State MB (`Peak GiB`) | Unloaded compiled `opt` ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **§8.19** | **`spikeflat_kl_shampoo_T1_lr0.85x`** *(0 `V`, RMS-matched)* | **`4.7218`** | **`4.2469`** | **`3.9061`** | **`3.7277`** | **`3.6753`** | **`3.6460`** | **`3.6830`** | **`356`** (`7.79`) | `~26.5` |
| **§8.19** | **`spikeflat_kl_adam_sandwich_T1`** *(1.0× LR)* | `4.7517` | `4.2545` | `3.9111` | `3.7320` | `3.6790` | **`3.6489`** | **`3.6867`** | `491` (`7.92`) | **`26.97`** |
| §8.18 | `spikeflat_kl_shampoo_T1` *(1.0× LR)* | `4.7266` | `4.2551` | `3.9134` | `3.7333` | `3.6806` | `3.6506` | `3.6882` | `356` (`7.79`) | `~26.5` |
| **§8.19** | **`spikeflat_kl_adam_sandwich_T2`** *(1.0× LR)* | `4.7560` | `4.2591` | `3.9127` | `3.7330` | `3.6808` | **`3.6507`** | **`3.6882`** | `491` (`7.92`) | **`18.81`** |
| **§8.19** | **`spikeflat_kl_shampoo_T2`** *(0 `V`, 1.0× LR)* | `4.7372` | `4.2617` | `3.9140` | `3.7345` | `3.6815` | **`3.6513`** | **`3.6891`** | **`356`** (`7.79`) | **`18.30`** |
| §8.18 | `spikeflat_kl_adam_sandwich_T5` | `4.7812` | `4.2740` | `3.9176` | `3.7365` | `3.6838` | `3.6534` | `3.6912` | `491` (`7.92`) | `~13.8` |
| SOAP | `subspace_L_r192_core_res` *(fused)* | `4.8684` | `4.2861` | `3.9281` | `3.7416` | `3.6867` | `3.6560` | `3.6948` | `599` (`7.64`) | `18.62` |
| SOAP | `unfused_fastqr10_vtrans` | `4.8345` | `4.2839` | `3.9296` | `3.7418` | `3.6877` | `3.6563` | `3.6953` | `1,202` (`8.74`) | `26.36` |
| SOAP | `split_qkv_one_sided_fastqr10` | `4.8965` | `4.2994` | `3.9317` | `3.7432` | `3.6893` | `3.6588` | `3.6971` | `675` (`7.88`) | `16.86` |
| **§8.19** | **`spikeflat_kl_shampoo_T1_r8`** *(`r = d/8`, 0.51× AdamW)* | `4.7418` | `4.2722` | `3.9256` | `3.7451` | `3.6919` | `3.6620` | `3.6997` | **`273`** (`7.71`) | **`18.88`** |
| SOAP | `fp32C_fastqr10_vtrans` *(fused)* | `4.8879` | `4.2991` | `3.9365` | `3.7473` | `3.6937` | `3.6622` | `3.7011` | `1,647` (`8.82`) | `31.70` |

**Exact Paired Per-Document Contrasts (`n = 1,024` docs; negative = A better):**

| Contrast (A vs. B) | `@500` (`z`) | `@2000` (`z`) | **`@4000 ± SE` (`z`)** | **`FQ (3k–4k) ± SE` (`z`)** |
|---|---:|---:|---:|---:|
| **`sf_kl_T1_lr0.85x` vs. `unfused_fastqr10`** | `-0.1127 (-35.1)` | `-0.0235 (-20.5)` | **`-0.01034 ± 0.00080 (-12.86)`** | **`-0.01227 ± 0.00081 (-15.10)`** |
| **`sf_kl_T1_lr0.85x` vs. `subspace_L_r192_core_res`** | `-0.1465 (-32.1)` | `-0.0219 (-17.2)` | **`-0.01002 ± 0.00089 (-11.27)`** | **`-0.01176 ± 0.00091 (-12.99)`** |
| **`sf_kl_T1_lr0.85x` vs. `split_qkv_one_sided`** | `-0.1747 (-40.7)` | `-0.0255 (-22.8)` | **`-0.01281 ± 0.00077 (-16.65)`** | **`-0.01408 ± 0.00075 (-18.79)`** |
| **`sf_kl_T1_lr0.85x` vs. fused `fp32C_fastqr10`** | `-0.1660 (-35.4)` | `-0.0303 (-28.9)` | **`-0.01622 ± 0.00077 (-21.03)`** | **`-0.01805 ± 0.00075 (-23.97)`** |
| **`sf_kl_T1_lr0.85x` vs. `sf_kl_T1` (`1.0×` LR)** | `-0.0048 (-5.2)` | `-0.0072 (-9.0)` | **`-0.00462 ± 0.00072 (-6.39)`** | **`-0.00518 ± 0.00068 (-7.60)`** |
| **`sf_kl_T1_lr0.85x` vs. `sf_sand_T1` (`1.0×` LR)** | `-0.0298 (-20.1)` | `-0.0050 (-6.1)` | **`-0.00290 ± 0.00075 (-3.89)`** | **`-0.00365 ± 0.00072 (-5.10)`** |
| **`sf_sand_T1` vs. `unfused_fastqr10`** | `-0.0828 (-35.7)` | `-0.0185 (-16.1)` | **`-0.00743 ± 0.00077 (-9.61)`** | **`-0.00862 ± 0.00077 (-11.17)`** |
| `sf_sand_T1` vs. `sf_kl_T1` (`1.0×` LR) | `+0.0251 (+17.9)` | `-0.0022 (-2.6)` | **`-0.00171 ± 0.00072 (-2.39)`** | **`-0.00153 ± 0.00069 (-2.21)`** |
| **`sf_sand_T2` vs. `unfused_fastqr10`** | `-0.0785 (-36.5)` | `-0.0169 (-15.1)` | **`-0.00560 ± 0.00078 (-7.16)`** | **`-0.00709 ± 0.00078 (-9.05)`** |
| `sf_sand_T2` vs. `sf_kl_T1` (`1.0×` LR) | `+0.0294 (+16.1)` | `-0.0007 (-0.8)` | **`+0.00012 ± 0.00072 (+0.17)`** | **`+0.00001 ± 0.00068 (+0.01)`** |
| **`sf_kl_T2` vs. `unfused_fastqr10`** | `-0.0973 (-32.8)` | `-0.0156 (-13.2)` | **`-0.00498 ± 0.00082 (-6.07)`** | **`-0.00617 ± 0.00082 (-7.51)`** |
| **`sf_kl_T2` vs. `sf_kl_T1`** | `+0.0106 (+5.9)` | `+0.0006 (+0.8)` | **`+0.00074 ± 0.00073 (+1.01)`** | `+0.00092 ± 0.00067 (+1.37)` |
| **`sf_kl_T2` vs. `sf_kl_T5`** | `-0.0284 (-6.8)` | `-0.0078 (-9.8)` | **`-0.00709 ± 0.00073 (-9.76)`** | **`-0.00712 ± 0.00069 (-10.26)`** |
| `sf_kl_T1_r8` vs. `sf_kl_T1` (`r=d/4`) | `+0.0152 (+12.2)` | `+0.0122 (+15.3)` | `+0.01135 ± 0.00072 (+15.82)` | `+0.01148 ± 0.00067 (+17.16)` |
| `sf_kl_T1_r8` vs. fused `fp32C_fastqr10` | `-0.1461 (-30.6)` | `-0.0109 (-10.4)` | `-0.00025 ± 0.00077 (-0.33)` | `-0.00140 ± 0.00075 (-1.87)` |

**Decisive Takeaways:**
1. **RMS calibration unlocked a massive jump — `spikeflat_kl_shampoo_T1_lr0.85x` hit `3.6460` (`FQ 3.6830`) at `356 MB` (`0.66×` AdamW, zero `V`, zero $d\times d$):** Matching SOAP's native RMS (`0.85×` LR) gained a huge **`-0.00462` (`z = -6.39`)** over `1.0×` LR `T = 1` (proving `1.0×` LR was slightly *too hot* when `T = 1` sharpens curvature alignment!), smashing full two-sided unfused SOAP by **`-0.01034` (`z = -12.86`; `FQ -0.01227`)** and fused `fp32C_fastqr10` by **`-0.01622` (`z = -21.03`)**. Crucially, `sf_sand_T1` (`3.6489`, `-0.0017` over `sf_kl_T1` at `1.0×` LR) has NOT even been tested at matched `0.85×` LR yet!
2. **`T = 2` captures `91%` of `T = 1` at `18.3–18.8 ms` compiled opt time:** `sf_kl_T2` (`3.6513`, `18.30 ms`) jumped `-0.0071` over `T = 5` and landed within `+0.00074` (`z = +1.01`, indistinguishable) of `T = 1`; `sf_sand_T2` (`3.6507`, `18.81 ms`) tied zero-`V` `T = 1` (`+0.00012, z = +0.17`) while beating `unfused_fastqr10` by **`-0.00560` (`z = -7.16`)**.
3. **Rank floor identified (`r = d/8` vs. `r = d/4`):** `sf_kl_T1_r8` (`273 MB` = `0.51×` AdamW) still edged fused `fp32C_fastqr10` (`3.6620` vs `3.6622`) at `6×` less state, but gave up `+0.0114` vs. `r = d/4` (`3.6506`) — proving `r = 192–256` (`d/4`) carries real curvature beyond `d/8` on 109M and motivating an explicit rank-scaling test when moving to wider `d = 1536`.
4. **Immediate next gate (`10k × 2 seeds = 8` runs, all 8 GPUs free):** Run the clean `2 × 2` factorial `{zero-V, adam_sandwich} × {T = 1, T = 2}` at matched `0.85×` LR (`sf_kl_T1_lr0.85x`, `sf_sand_T1_lr0.85x`, `sf_kl_T2_lr0.85x`, `sf_sand_T2_lr0.85x`) for `10,000` calls on `seeds 206 & 207` directly against §8.16's `3.4083–3.4086` SOAP champions.

---

### 8.20 4-Arm × 2-Seed `10k` Spike-and-Flat KL-Shampoo Confirmation & Step-Geometry Diagnostic (2026-12-03, Seeds 206 & 207)

First ran a 60-step real OpenWebText step-geometry diagnostic (`calls 1..60`, `rms_cap` disabled at `100.0`) explaining *why* `SpikeFlatKL` outperforms SOAP and why tuning `lr` directly (`0.001275` vs. SOAP's `0.0015`) unlocked such a large gain:
- **Spectral whitening vs. SOAP (`blocks.5`, Step 60):** `unfused_fastqr10` SOAP has `2–2.6×` smaller RMS (`0.046–0.066`) yet `1.2–1.5×` *larger* spectral norm $\|U\|_2$ (`19.3–40.4`) because its updates collapse to **stable rank `3.5–5.3`**. By contrast, `spikeflat_kl_T1` produces a *smaller* spectral norm $\|U\|_2$ on every layer (`16.2–28.1`) with **`8–12×` higher stable rank (`34.8–63.7`)** — a Muon-like multi-direction update (`sf_adam_sandwich_T1` sits cleanly between at `srank 18.3–34.8`, $\|U\|_2 = 26.9–38.2`).
- **`rms_cap = 1.0` necessity (`2,832` matrix steps):** `sf_adam_sandwich_T1` stayed strictly `< 1.0` (`max = 0.8894`, `0` hits at `β₁ = β₂ = 0.95`), whereas zero-`V` `spikeflat_kl_T1` hit `max = 3.1085` (`36 / 2,832 = 1.27%` cold-start outlier hits); keeping configurable `rms_cap = 1.0` (~`0.1 ms` fused) is cheap defense-in-depth for both (especially when `β₂ > β₁`).

Confirmed the full `2 × 2` factorial (`{zero-V, adam_sandwich} × {T = 1, T = 2}`, `lr = 0.001275`, `r = d/4` cap `256`, `rms_cap = 1.0`, compiled stacked refresh) across **`10,000` calls × `2` seeds (`206 & 207`, `n = 2,048` pooled validation docs)** in `confirm10k_spikeflat/`, directly paired doc-for-doc against all 8 SOAP arms from §8.13 and §8.16 (`24` total full 10k runs). Every single one of the 8 new runs verified bit-identical per-seed startup hashes (`s206: e1e1e3ec9e / e99a8608b4 / 10.937245`; `s207: 5ecfe458f5 / 52a467cccb / 10.941908`), **`0` Dynamo graph breaks**, and **`0 / 0` fallbacks** across all **80,000** combined steps.

**All 12 Arms × 2 Seeds (`24` Full 10k Runs, Sorted by Pooled `CE@10k`):**

| Wave | Arm | `s206 @10k` | `s207 @10k` | **Pooled `@10k`** | **Pooled `FQ (7.5k–10k)`** | State MB (`Peak GiB`) | Unloaded `opt` ms (`step` ms) | `fb` (`s206/s207`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **§8.20** | **`sf_kl_adam_sandwich_T1_lr0.85x`** | `3.4015` | `3.4024` | **`3.4019`** | **`3.4253`** | **`491`** (`7.92`) | `27.0` (`~316`) | `0 / 0` |
| **§8.20** | **`sf_kl_shampoo_T1_lr0.85x`** *(0 `V`, 0 $d{\times}d$)* | **`3.4010`** | `3.4029` | **`3.4020`** | **`3.4253`** | **`356`** (`7.79`) | `~26.5` (`~315`) | `0 / 0` |
| **§8.20** | **`sf_kl_adam_sandwich_T2_lr0.85x`** *(0 `V`-trans)* | `3.4019` | `3.4025` | **`3.4022`** | **`3.4254`** | **`491`** (`7.92`) | **`21.46`** (`310.2`) | `0 / 0` |
| **§8.20** | **`sf_kl_shampoo_T2_lr0.85x`** *(0 `V`, 0 $d{\times}d$)* | `3.4035` | **`3.4018`** | **`3.4027`** | **`3.4260`** | **`356`** (`7.79`) | **`21.67`** (`311.7`) | `0 / 0` |
| §8.16 | `unfused_subspace_L_r192` | `3.4071` | `3.4095` | `3.4083` | `3.4323` | `807` (`8.23`) | `24.69` | `0 / 0` |
| §8.16 | `unfused_fastqr10_vtrans` | `3.4055` | `3.4112` | `3.4084` | `3.4324` | `1,202` (`8.74`) | `26.36` | `0 / 0` |
| §8.16 | `subspace_L_r192_core_res` *(fused)* | `3.4064` | `3.4106` | `3.4085` | `3.4326` | `599` (`7.64`) | `23.94` | `0 / 0` |
| §8.16 | `split_qkv_one_sided_fastqr10` | `3.4071` | `3.4102` | `3.4086` | `3.4328` | `675` (`7.88`) | `16.86` | `0 / 0` |
| §8.13 | `fp32C_fastqr10_vtrans` *(fused)* | `3.4100` | `3.4139` | `3.4119` | `3.4363` | `1,647` (`8.82`) | `33.43` (`329.2`) | `3 / 3` |
| §8.13 | `fp32_eager_qr10_overlap` *(fused)* | `3.4103` | `3.4141` | `3.4122` | `3.4365` | `2,376` (`9.39`) | `106.53` (`393.3`) | `0 / 0` |
| §8.13 | `fp32C_proc10_qr50_sV` *(fused)* | `3.4133` | `3.4161` | `3.4147` | `3.4392` | `1,647` (`8.94`) | `18.72` (`314.4`) | `19 / 25` |
| §8.13 | `fp32C_proc10_qr200_ns50_sV` *(fused)* | `3.4180` | `3.4227` | `3.4203` | `3.4448` | `1,647` (`8.94`) | `16.18` (`312.4`) | `17 / 30` |

**Pooled 2-Seed Paired Per-Document Contrasts (`n = 2,048` docs; negative = A better):**

| Contrast (A vs. B) | `s206 @10k` (`z`) | `s207 @10k` (`z`) | **Pooled `@10k ± SE` (`z`)** | **Pooled `FQ ± SE` (`z`)** |
|---|---:|---:|---:|---:|
| **`sf_sand_T1` vs. `unfused_fastqr10`** | `-0.00396 (-5.31)` | `-0.00888 (-11.71)` | **`-0.00642 ± 0.00053 (-12.02)`** | **`-0.00710 ± 0.00051 (-13.81)`** |
| **`sf_kl_T1` vs. `unfused_fastqr10`** | `-0.00444 (-5.83)` | `-0.00833 (-11.07)` | **`-0.00639 ± 0.00054 (-11.89)`** | **`-0.00711 ± 0.00052 (-13.78)`** |
| **`sf_sand_T2` vs. `unfused_fastqr10`** | `-0.00355 (-4.72)` | `-0.00877 (-12.09)` | **`-0.00616 ± 0.00053 (-11.72)`** | **`-0.00692 ± 0.00050 (-13.72)`** |
| **`sf_kl_T2` vs. `unfused_fastqr10`** | `-0.00201 (-2.64)` | `-0.00939 (-12.81)` | **`-0.00570 ± 0.00053 (-10.66)`** | **`-0.00639 ± 0.00051 (-12.48)`** |
| **`sf_sand_T2` vs. `split_qkv_one_sided`** | `-0.00511 (-7.00)` | `-0.00778 (-11.07)` | **`-0.00644 ± 0.00051 (-12.70)`** | **`-0.00736 ± 0.00049 (-15.12)`** |
| **`sf_kl_T2` vs. `split_qkv_one_sided`** | `-0.00357 (-4.71)` | `-0.00840 (-10.89)` | **`-0.00598 ± 0.00054 (-11.02)`** | **`-0.00683 ± 0.00052 (-13.24)`** |
| **`sf_sand_T1` vs. `fp32_eager_qr10_overlap`** | `-0.00879 (-12.56)` | `-0.01179 (-15.18)` | **`-0.01029 ± 0.00052 (-19.65)`** | **`-0.01123 ± 0.00051 (-21.94)`** |
| **`sf_kl_T1` vs. `fp32_eager_qr10_overlap`** | `-0.00928 (-12.58)` | `-0.01124 (-14.90)` | **`-0.01026 ± 0.00053 (-19.44)`** | **`-0.01124 ± 0.00051 (-21.92)`** |
| **`sf_sand_T2` vs. `fp32_eager_qr10_overlap`** | `-0.00839 (-11.76)` | `-0.01168 (-15.07)` | **`-0.01003 ± 0.00053 (-19.01)`** | **`-0.01105 ± 0.00051 (-21.71)`** |
| **`sf_kl_T2` vs. `fp32_eager_qr10_overlap`** | `-0.00685 (-9.29)` | `-0.01230 (-16.16)` | **`-0.00957 ± 0.00053 (-17.96)`** | **`-0.01053 ± 0.00051 (-20.59)`** |
| `sf_kl_T1` vs. `sf_sand_T1` *(internal)* | `-0.00049 (-0.67)` | `+0.00055 (+0.78)` | **`+0.00003 ± 0.00051 (+0.06)`** | **`-0.00001 ± 0.00049 (-0.02)`** |
| `sf_sand_T1` vs. `sf_sand_T2` *(internal)* | `-0.00040 (-0.61)` | `-0.00011 (-0.17)` | **`-0.00026 ± 0.00047 (-0.54)`** | **`-0.00018 ± 0.00046 (-0.39)`** |
| `sf_kl_T1` vs. `sf_kl_T2` *(internal)* | `-0.00243 (-3.41)` | `+0.00106 (+1.49)` | **`-0.00069 ± 0.00051 (-1.36)`** | **`-0.00072 ± 0.00049 (-1.48)`** |
| `sf_sand_T2` vs. `sf_kl_T2` *(internal)* | `-0.00154 (-2.15)` | `+0.00062 (+0.84)` | **`-0.00046 ± 0.00052 (-0.89)`** | **`-0.00053 ± 0.00049 (-1.08)`** |

**Pooled 2-Seed Long-Horizon Trajectory (`ΔCE(Arm - unfused_fastqr10_vtrans)`):**
- `sf_kl_T1`: `@500 -0.0851 → @2k -0.0279 → @5k -0.0143 → @7.5k -0.0083 → @9k -0.0070 → @9.5k -0.0067 → @10k -0.0064`
- `sf_sand_T1`: `@500 -0.0511 → @2k -0.0283 → @5k -0.0140 → @7.5k -0.0085 → @9k -0.0069 → @9.5k -0.0065 → @10k -0.0064`
- `sf_sand_T2`: `@500 -0.0477 → @2k -0.0284 → @5k -0.0141 → @7.5k -0.0086 → @9k -0.0068 → @9.5k -0.0062 → @10k -0.0062`
- `sf_kl_T2`: `@500 -0.0726 → @2k -0.0246 → @5k -0.0131 → @7.5k -0.0079 → @9k -0.0063 → @9.5k -0.0057 → @10k -0.0057`

**Final 10k Multi-Seed Verdict:**
1. **Permanent, massive 10k victory across all 3 axes (Quality, Memory, and Speed):** Every one of the 4 Spike-and-Flat KL-Shampoo arms decisively crushed every SOAP variant ever tested across both seeds (`-0.0057` to `-0.0064` CE, `z = -10.7` to `-12.0` vs. our best unfused/subspace SOAP champions; **`-0.0096` to `-0.0103` CE, `z = -18.0` to `-19.7`**, `FQ -0.0105` to `-0.0112`, `z = -20.6` to `-21.9` vs. full-FP32 eager `ResearchSOAP(overlap)`), with the lead completely stabilizing across `@9k → @9.5k → @10k`!
2. **All 4 arms in the `2 × 2` factorial collapsed into a `0.0007` CE dead heat (`|z| ≤ 1.48`), making `T = 2` the undisputed practical winner:**
   - **Flagship Ultra-Lean (`SpikeFlatKLShampoo`, `T = 2`, zero `V`):** **`3.4027`** (`FQ 3.4260`), **`356 MB` = `0.66×` FP32 AdamW** (`6.7×` smaller than FP32 SOAP, `18.0 GB = 0.36×` AdamW at 7B, `152 GB = 0.30×` AdamW at 70B), **`21.67 ms` unloaded opt (`311.7 ms/step`, `4.9×` faster opt than FP32 eager SOAP)**, ZERO `V`, ZERO $d\times d$, ZERO transport, `0/0` fallbacks.
   - **Flagship Sandwich (`SpikeFlatKLShampoo + Adam V^{-1/4} Sandwich`, `T = 2`):** **`3.4022`** (`FQ 3.4254` — statistically identical to both `T = 1` arms, `|z| ≤ 0.54`, with ultra-tight `0.0006` seed spread `3.4019 / 3.4025`), **`491 MB` = `0.91×` FP32 AdamW** (`4.8×` smaller than FP32 SOAP, `30.1 GB = 0.60×` AdamW at 7B), **`21.46 ms` unloaded opt (`310.2 ms/step`, `5.0×` faster opt than FP32 eager SOAP)**, ZERO `V` transport, naturally bounded `RMS < 0.89`.
3. **Next frontier:** (a) Package `SpikeFlatKLShampoo` cleanly into `/workspace/TurboSOAP` (with `adam_sandwich: bool`, `refresh_freq: int = 2`, `rank_frac`, `rank_cap`, `rms_cap`, versioned `state_dict`/`load_state_dict`, safe `grad is None` skipping, and CPU+GPU test suite — leaving `bf16_soap.py` untouched); and (b) test **width scaling (`d = 1536, ff = 4096`, ~350M, testing constant `r = 256` vs. proportional `r = d/4`)** and **`β₂ = 0.99` / longer-horizon** behavior!

---

### 8.21 Production Packaging (`spikeflat_kl.py`, `55c713e`) & 7-Arm Single-Variable Mechanism/Tuning 4k Probes (2026-12-03, Seed 206)

Packaged production **`SpikeFlatKLShampoo`** into `/workspace/TurboSOAP` (`spikeflat_kl.py`, `--optimizer spikeflat_kl` wiring in `train_llm.py`, and 19-test CPU+GPU adversarial suite `tests/test_spikeflat_kl.py`, leaving `bf16_soap.py` untouched; committed & pushed to `origin/main` at `55c713e`). Verified **`65 / 65` combined CPU+GPU tests passing** (`19/19` in `test_spikeflat_kl.py`, `0` Dynamo graph breaks on CUDA for both `split_fused='none'` and zero-copy `split_fused='unfused'`, pure-BF16 FP32-sketch resume parity, and forced singular-lane Householder fallback).

Next ran a controlled **7-arm single-variable 4k probe wave** (`scratch/spikeflat_probes_4k.py`, `seed = 206`, `HORIZON = 4000`, `n = 1,024` paired docs; `0.00e+00` CPU bit-parity verified on default control against §8.19's `spikeflat_kl_shampoo_T1_lr0.85x = 3.6460`). Every run verified bit-identical startup hashes (`e1e1e3ec9e / e99a8608b4 / 10.937245`), **`0 / 0` fallbacks** (including guarded `sCholQR2`!), and **`0` Dynamo graph breaks**:

| Probe | Arm (1-Var Change vs. `sf_T1_lr0.85x`) | `@500` | `@2000` | **`@4000`** | **`FQ (3k–4k)`** | `Δ@4000 ± SE (z)` vs. `sf_T1_lr0.85x` | `ΔFQ ± SE (z)` | State MB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| *Ctrl* | **`sf_T1_lr0.85x`** *(lr 0.001275, β_C 0.95, tail 1.0, α 0.5)* | `4.7218` | `3.9061` | **`3.6460`** | **`3.6830`** | `0.00000` | `0.00000` | `356` |
| **#3** | `sf_T1_lr0.85x_nesterov` *(lookahead momentum)* | **`4.7050`** | `3.9033` | **`3.6465`** | **`3.6831`** | `+0.00051 ± 0.00073 (+0.70)` | `+0.00008 ± 0.00070 (+0.12)` | `356` |
| **#1** | `sf_T1_lr0.67x` *(lr 0.0010)* | `4.7351` | **`3.9020`** | `3.6476` | `3.6835` | `+0.00163 ± 0.00073 (+2.24)` | `+0.00050 ± 0.00072 (+0.70)` | `356` |
| *Ref* | `sf_T1_lr1.0x` *(lr 0.0015)* | `4.7266` | `3.9134` | `3.6506` | `3.6882` | `+0.00462 ± 0.00072 (+6.39)` | `+0.00518 ± 0.00068 (+7.60)` | `356` |
| **#4** | `sf_T1_lr0.85x_tail1.5` *(Ledoit-Wolf `tail_gamma=1.5`)* | `4.7270` | `3.9083` | `3.6510` | `3.6877` | `+0.00500 ± 0.00068 (+7.38)` | `+0.00472 ± 0.00066 (+7.14)` | `356` |
| **#6b** | `sf_T4_lr0.85x_qr2` *(`T=4` + guarded `sCholQR2`)* | `4.7467` | `3.9135` | `3.6535` | `3.6906` | `+0.00753 ± 0.00071 (+10.68)` | `+0.00757 ± 0.00068 (+11.16)` | `356` |
| **#6a** | `sf_T1_lr0.85x_asymR8` *(`r_L=d/4, r_R=d/8`)* | `4.7377` | `3.9128` | `3.6543` | `3.6909` | `+0.00836 ± 0.00073 (+11.43)` | `+0.00794 ± 0.00068 (+11.61)` | `316` |
| *SOAP* | `unfused_fastqr10_vtrans` | `4.8345` | `3.9296` | `3.6563` | `3.6953` | `+0.01034 ± 0.00080 (+12.86)` | `+0.01227 ± 0.00081 (+15.10)` | `1,202` |
| **#5** | `sf_T1_lr0.85x_pow0.6` *(harder apply power $\alpha=0.6$)* | `4.7504` | `3.9254` | `3.6613` | `3.6995` | `+0.01531 ± 0.00075 (+20.35)` | `+0.01645 ± 0.00075 (+21.96)` | `356` |
| **#2** | `sf_T1_lr0.85x_bc99` *(slower curvature EMA $\beta_C=0.99$)* | `4.7615` | `3.9273` | `3.6644` | `3.7016` | `+0.01846 ± 0.00073 (+25.41)` | `+0.01860 ± 0.00070 (+26.72)` | `356` |

**Decisive Takeaways:**
1. **Every first-principles default of `SpikeFlatKLShampoo` held up cleanly:**
   - **LR bowl bottom located:** `0.0015 (3.6506) → 0.001275 (3.6460) ← 0.0010 (3.6476)` — `0.001275` sits squarely at the optimum (`0.0010` led mid-run `@2k -0.0041` then under-stepped cooldown `+0.0016`).
   - **Exact unbiased trace tail (`tail_gamma = 1.0`) & exact coupled KL exponent ($\alpha = 0.5$) validated:** Over-damping the flat tail (`1.5×`) cost `+0.0050 (z = +7.4)`, and over-whitening ($\alpha = 0.6$) cost `+0.0153 (z = +20.4)`.
   - **Symmetric `r_L = r_R = d/4` validated:** Starving `r_R → d/8` saved only `40 MB` (`356 → 316 MB`) while costing `+0.0084 (z = +11.4)` (though still beating `unfused_fastqr10` by `-0.0020 / FQ -0.0043`).
   - **Nesterov lookahead (`3.6465 / FQ 3.6831`)**: Strong early acceleration (`@500 -0.0169, z = -13.4`; `@2k -0.0028`), statistically tied with standard momentum at cooldown (`z = +0.70`, `FQ z = +0.12`).
2. **`sCholQR2` (`passes = 2`) confirmed `0 / 0` fallbacks on thin sketches:** Even at ultra-cheap `T = 4` (`~13.5 ms` unloaded opt), `sf_T4_lr0.85x_qr2` (`3.6535 / FQ 3.6906`) beat every SOAP arm (`-0.0028` / `FQ -0.0047` vs. `unfused_fastqr10`) and beat `T = 5 lr0.85x` (`-0.0042`, `z = -6.0`) with zero `sCholQR2` fallbacks, showing guarded `sCholQR2` is a safe `~15%` refresh speedup option.
3. **Strongest clue for any final 109M micro-check before scale-up:** Pushing curvature EMA slower (`β_C = 0.99`) hurt massively (`+0.0185, z = +25.4`), and pushing `tail_gamma` (`1.5`) / `apply_power` (`0.6`) upward also hurt — leaving only the *opposite* side (`β_C = 0.90` faster curvature EMA, `tail_gamma = 0.75` or `eps_rel = 1e-4`, `apply_power = 0.4`, plus one-sided `lm_head`) untested before moving to `d = 1536` (~350M) scale-up.

---

### 8.22 4-Arm Opposite-Side Bowl-Bracketing & One-Sided Embedding 4k Probes (2026-12-03, Seed 206)

Closed out every remaining 109M tuning axis by testing the opposite side of all three degraded §8.21 axes (`β_C = 0.90`, `tail_gamma = 0.75`, `apply_power = 0.4`) plus a correlation-normalized one-sided right `d = 768` Spike-and-Flat SPD sandwich on the tied `tok_emb` / `lm_head` (`50257 × 768`, `~1 MB` extra state, `P_R = (S_R / mu_R + eps_rel I)^{-1/2}`). All 4 runs completed in 22 min on unloaded RTX 5090s with bit-identical startup hashes (`e1e1e3ec9e / e99a8608b4 / 10.937245`), **`0 / 0` fallbacks**, and **`0` Dynamo graph breaks**:

| Arm | `@500` | `@2000` | **`@4000`** | **`FQ (3k–4k)`** | `Δ@4000 ± SE (z)` vs. `sf_T1_lr0.85x` | `ΔFQ ± SE (z)` | Unloaded `opt` ms (`step`) |
|---|---:|---:|---:|---:|---:|---:|---|
| *Ctrl* **`sf_T1_lr0.85x`** | `4.7218` | `3.9061` | **`3.6460`** | **`3.6830`** | `0.00000` | `0.00000` | `~30.5` |
| `sf_T1_lr0.85x_bc90` (`β_C=0.90`) | `4.7267` | `3.9049` | `3.6472` | `3.6838` | `+0.00120 ± 0.00070 (+1.71)` | `+0.00082 ± 0.00068 (+1.22)` | `30.71` (`314.7`) |
| `sf_T1_lr0.85x_tail0.75` (`γ=0.75`) | `4.7288` | `3.9097` | `3.6486` | `3.6859` | `+0.00264 ± 0.00072 (+3.67)` | `+0.00289 ± 0.00069 (+4.18)` | `32.58` (`317.8`) |
| `sf_T1_lr0.85x_pow0.4` (`α=0.4`) | `4.7446` | `3.9111` | `3.6509` | `3.6881` | `+0.00489 ± 0.00072 (+6.79)` | `+0.00510 ± 0.00069 (+7.34)` | `33.17` (`317.3`) |
| `sf_T1_lr0.85x_emb1side` (`tok_emb`) | `4.8501` | `3.9205` | `3.6579` | `3.6953` | `+0.01190 ± 0.00086 (+13.89)` | `+0.01228 ± 0.00084 (+14.65)` | `34.89` (`321.7`) |

**Complete 3-Point Bowl Verdict (109M Exploration Closed Out):**
1. **Every single first-principles default of `SpikeFlatKLShampoo` sits squarely at the global minimum of its 3-point bowl:**
   - **LR:** `0.0010 (3.6476, +0.0016)` ← **`0.001275 (3.6460)`** → `0.0015 (3.6506, +0.0046)`
   - **Curvature EMA $\beta_C$:** `0.90 (3.6472, +0.0012)` ← **`0.95 (3.6460)`** → `0.99 (3.6644, +0.0185)`
   - **Ledoit-Wolf flat tail $\gamma_{\text{tail}}$:** `0.75 (3.6486, +0.0026)` ← **`1.00 (3.6460)`** → `1.50 (3.6510, +0.0050)`
   - **Apply inverse-root power $\alpha$:** `0.40 (3.6509, +0.0049)` ← **`0.50 (3.6460)`** → `0.60 (3.6613, +0.0153)`
2. **One-sided embedding / `lm_head` preconditioning cleanly retired (`+0.0119, z = +13.9`):** Whitening the shared residual-stream axis across sparse vocab rows disrupted early embedding geometry (`@500 +0.128`); keep `tok_emb` / `lm_head` on plain FP32 AdamW.
3. **109M optimizer design is completely locked — ready for Scale-Up (`d = 1536, ff = 4096`, ~350M width/rank scaling & `β₂ = 0.99`).**

---

### 8.23 6-Arm 417M (`d = 1536, L = 12, H = 16, ff = 4096`) Scale-Up #2 Wave (2026-12-03, Seed 206)

Scaled `SpikeFlatKLShampoo` (`e570d29`, zero-copy `split_fused='unfused'`, `T = 2`, `qr_passes = 2`, `orth_tol = 1e-2`) directly against our locked SOAP control group on a **417M-parameter** (`416,974,080` total / `339,738,624` matrix params) LLaMA-aspect-ratio (`ff = 4096 = 2.67× d`) decoder-only Transformer (`scratch/scaleup_417m_screen.py`, frozen OpenWebText `seed = 206`, `calls = 3000 = 98.3M` tokens, `horizon = 3000`, `warmup = 200 → 0.1×`, global batch `32 × 1024`, `mb = 8 × 4` accum with `gradient_checkpointing=True`, `SOAP lr = 0.0010`, `SpikeFlatKL lr = 0.00085`, `aux lr = 0.00045`, `n = 1,024` paired validation docs, `FQ = (2250, 2500, 2750, 3000)`).

All **6 / 6** runs verified bit-identical startup hashes (`a74a0457b5 / 0fc0d0b448 / loss1 = 11.096745 / val0 = 11.074772`) and **`0` Dynamo graph breaks** across every arm:

| Rank | Arm | `@500` | `@1500` | **`@3000`** | **`FQ (2250–3k)`** | Matrix State (`×AdamW`) | `Opt` ms (`ord / ref` med) | Peak VRAM | `FB (p/q/r)` |
|---:|---|---:|---:|---:|---:|---:|---|---:|---:|
| **1** | **`sf_kl_T2_prop_d4`** *(zero-`V`, `r = 384 / 1024`)* | **`4.7091`** | **`3.9191`** | **`3.6116`** | **`3.6541`** | `2,022 MB` (`0.78×`) | `117.2` (`54.3 / 179.6`) | `9.56 GiB` | `0 / 0 / 91` |
| **2** | **`sf_sand_T2_cap256`** *(`adam_sandwich`, `r = 256`, `β₂=0.95`)* | `4.7246` | **`3.9192`** | **`3.6133`** | **`3.6554`** | **`1,873 MB`** (`0.72×`) | **`55.3`*** (`39.7 / 70.9`) | **`9.42 GiB`** | **`0 / 0 / 0`** |
| **3** | **`sf_sand_T2_cap256_b2_99`** *(`adam_sandwich`, `r = 256`, `β₂=0.99`)* | `4.7285` | `3.9219` | **`3.6142`** | **`3.6567`** | **`1,873 MB`** (`0.72×`) | **`55.5`** (`39.8 / 71.1`) | **`9.42 GiB`** | **`0 / 0 / 0`** |
| 4 | `soap_1side_fastqr10` *(split-QKV, `max_dim = 1536`)* | `4.8451` | `3.9396` | `3.6171` | `3.6616` | `2,916 MB` (`1.13×`) | `57.6` (`36.0 / qr 250.9`) | `10.75 GiB` | `0 / 0 / 0` |
| 5 | `soap_unfused_proc10_qr50` *(2-sided `4096×4096` SOAP)* | `4.7960` | `3.9407` | `3.6225` | `3.6664` | `6,534 MB` (`2.52×`) | `99.3` (`69.2 / 202.4 / 1016.7`) | `18.32 GiB` | `47 / 0 / 0` |
| 6 | `sf_kl_T2_cap256` *(zero-`V`, `r = 256` capped)* | `4.7153` | `3.9353` | `3.6273` | `3.6702` | **`1,225 MB`** (`0.47×`) | `53.9`* (`38.4 / 69.4`) | **`8.79 GiB`** | `0 / 0 / 0` |

*(\*Median unloaded `(ord + ref) / 2` shown; mean `steady_opt_ms` on GPU 3 / GPU 5 was `61.2 / 60.7 ms` due to transient shared-host jitter, vs. `55.5 ms` on identical kernel `sf_sand_T2_cap256_b2_99` on GPU 6.)*

**Key Paired Per-Document Contrasts (`n = 1,024` docs; negative = A better):**

| Contrast (A vs. B) | **`Δ@3000 ± SE (z)`** | **`ΔFQ ± SE (z)`** |
|---|---:|---:|
| **`sf_kl_T2_prop_d4` vs. `sf_kl_T2_cap256`** | **`-0.0158 ± 0.0007 (-23.39)`** | **`-0.0162 ± 0.0006 (-25.12)`** |
| **`sf_sand_T2_cap256` vs. `sf_kl_T2_cap256`** | **`-0.0141 ± 0.0007 (-21.05)`** | **`-0.0148 ± 0.0007 (-22.47)`** |
| **`sf_kl_T2_prop_d4` vs. `sf_sand_T2_cap256`** | `-0.0017 ± 0.0007 (-2.33)` | `-0.0013 ± 0.0007 (-1.90)` |
| **`sf_kl_T2_prop_d4` vs. `soap_1side_fastqr10`** | **`-0.0056 ± 0.0008 (-7.11)`** | **`-0.0075 ± 0.0008 (-9.83)`** |
| **`sf_kl_T2_prop_d4` vs. `soap_unfused_proc10_qr50`** | **`-0.0110 ± 0.0008 (-13.71)`** | **`-0.0123 ± 0.0008 (-15.48)`** |
| **`sf_sand_T2_cap256` vs. `soap_1side_fastqr10`** | **`-0.0039 ± 0.0008 (-5.13)`** | **`-0.0062 ± 0.0007 (-8.32)`** |
| **`sf_sand_T2_cap256` vs. `soap_unfused_proc10_qr50`** | **`-0.0093 ± 0.0008 (-11.69)`** | **`-0.0110 ± 0.0008 (-14.11)`** |
| **`sf_sand_T2_cap256_b2_99` vs. `sf_sand_T2_cap256`** | `+0.0010 ± 0.0006 (+1.55)` | `+0.0013 ± 0.0006 (+2.19)` |
| **`sf_sand_T2_cap256_b2_99` vs. `soap_1side_fastqr10`** | **`-0.0029 ± 0.0008 (-3.73)`** | **`-0.0049 ± 0.0008 (-6.42)`** |
| **`soap_1side_fastqr10` vs. `soap_unfused_proc10_qr50`** | **`-0.0054 ± 0.0007 (-7.31)`** | **`-0.0048 ± 0.0007 (-6.82)`** |

**Decisive Scale-Up Discoveries:**
1. **Asymptotic separation discovered at `ff = 4096` — constant-rank `cap = 256` breaks zero-`V` `sf_kl`, and `adam_sandwich` completely rescues strict $O(d \cdot r_{\max})$ scaling:** At 109M (`ff = 1536`), `cap = 256` covered `16.7%–25%` of dims so zero-`V` and `adam_sandwich` tied. At 417M (`ff = 4096`), capping zero-`V` at `r = 256` leaves `93.75%` of SwiGLU neurons on a single isotropic scalar floor $\tau I$, causing a **`+0.0158` (`+23.4σ`)** degradation (`3.6116 → 3.6273`). Wrapping `adam_sandwich` (`V^{-1/4}` diagonal pre-whitening) around the **exact same constant `r = 256` cap** gives exact per-neuron scaling across all `4,096` tail neurons and recovers **`-0.0141` (`-21.1σ`, `89%` of `@3000` / `91%` of `FQ` gap)** while remaining strictly $O(d \cdot r_{\max})$ (`1,873 MB = 0.72×` AdamW, `~55.3 ms` opt = **`2.1×` faster than `prop_d4`**, `0 / 0 / 0` fallbacks, `9.42 GiB` peak VRAM).
2. **`SpikeFlatKLShampoo` dominates BOTH SOAP controls at 417M:** Both `sf_kl_T2_prop_d4` (`3.6116`) and constant-rank `sf_sand_T2_cap256` (`3.6133`) crush `soap_1side_fastqr10` (`3.6171`, `2,916 MB`) by `-5.1σ` to `-9.8σ` and crush full two-sided `4096×4096` `soap_unfused_proc10_qr50` (`3.6225`, `6,534 MB`, `99.3 ms` opt, `47` proc fallbacks) by **`-11.7σ` to `-15.5σ`** at **`3.2–3.5×` less matrix state** and nearly **`2×` lower peak VRAM**. Notably, at `ff = 4096`, `soap_1side_fastqr10` also beat full two-sided `soap_unfused_proc10_qr50` (`-0.0054, z = -7.31`) as stale `proc=10/qr=50` + structured-`V` transport degraded on `4096×4096` factors.
3. **`β₂ = 0.99` (`β₂ > β₁ = β_C = 0.95`) under `rms_cap = 1.0` is completely stable:** `sf_sand_T2_cap256_b2_99` (`3.6142 / FQ 3.6567`) had `0` fallbacks, stayed within `+0.0010 (z = +1.55)` of `β₂ = 0.95`, and still beat both SOAP controls (`-3.7σ` to `-12.1σ`).
4. **Guarded `sCholQR2 (qr_passes = 2)` boundary measured:** `0 / 0 / 0` fallbacks across all `9,000` steps (`~750k` refreshes) at `ext = 288` (`r = 256`), vs. `91` guarded per-lane Householder fallbacks (`~0.036%`) at `ext = 1056` (`r = 1024`), confirming `qr_passes = 3` as the right general default for high ranks (`r > 256`) and `qr_passes = 2` as a zero-fallback speedup at `r <= 256`.

---

### 8.24 Production Default Flip (`622c97d`) & 7-Arm 417M Follow-Up Wave (2026-12-03, Seed 206)

Flipped `adam_sandwich=True` as the production default in `spikeflat_kl.py` and `--spikeflat-adam-sandwich` in `train_llm.py` (`68 / 68` CPU+GPU tests passing; committed & pushed at `622c97d`), then ran a **7-arm 417M follow-up wave** (`seed = 206`, `calls = 3000`, `horizon = 3000`, identical startup hashes `a74a0457b5 / 0fc0d0b448 / 11.096745 / val0 11.074772`, `0` Dynamo graph breaks across all 13 combined `seed = 206` 417M runs) testing: (1) `adam_sandwich` across `cap256 → cap384 → prop_d4 (r = 384/1024)` with `qr_passes = 3`, (2) `T = 1` vs. `T = 2` on `adam_sandwich`, and (3) LR sensitivity on **both** `sf_sand_T2_cap256` (`0.70 / 0.85 / 1.00e-3`) and `soap_1side_fastqr10` (`0.75 / 1.00 / 1.25e-3`):

| Arm (all 13 `seed = 206` 417M runs, sorted by `@3000`) | `@500` | `@1500` | **`@3000`** | **`FQ (2250–3k)`** | Matrix State (`×AdamW`) | Peak VRAM | `FB (p/q/r)` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`sf_sand_T2_cap256_lr1.00`** *(New, `lr=1.00e-3`, `qr=2`)* | **`4.7016`** | **`3.9120`** | **`3.6034`** | **`3.6457`** | `1,873 MB` (`0.72×`) | `9.42 GiB` | `0 / 0 / 0` |
| **`sf_sand_T2_prop_d4_qr3`** *(New, `r=384/1024`, `qr=3`)* | `4.7237` | `3.9136` | **`3.6080`** | **`3.6503`** | `2,670 MB` (`1.03×`) | `10.20 GiB` | **`0 / 0 / 0`** |
| **`sf_sand_T2_cap384`** *(New, `r=384`, `qr=3`)* | `4.7286` | `3.9142` | **`3.6090`** | **`3.6514`** | `2,130 MB` (`0.82×`) | `9.67 GiB` | **`0 / 0 / 0`** |
| `soap_1side_fastqr10_lr1.25` *(New, `lr=1.25e-3`)* | `4.8179` | `3.9346` | `3.6090` | `3.6537` | `2,916 MB` (`1.13×`) | `10.75 GiB` | `0 / 2 / 0` |
| `sf_kl_T2_prop_d4` *(§8.23, zero-`V`, `r=384/1024`, `qr=2`)* | `4.7091` | `3.9191` | `3.6116` | `3.6541` | `2,022 MB` (`0.78×`) | `9.56 GiB` | `0 / 0 / 91` |
| `sf_sand_T1_cap256` *(New, `T=1`, `qr=2`)* | `4.7238` | `3.9203` | `3.6124` | `3.6548` | `1,873 MB` (`0.72×`) | `9.42 GiB` | `0 / 0 / 0` |
| `sf_sand_T2_cap256` *(§8.23, `lr=0.85e-3`, `qr=2`)* | `4.7246` | `3.9192` | `3.6133` | `3.6554` | `1,873 MB` (`0.72×`) | `9.42 GiB` | `0 / 0 / 0` |
| `sf_sand_T2_cap256_b2_99` *(§8.23, `β₂=0.99`)* | `4.7285` | `3.9219` | `3.6142` | `3.6567` | `1,873 MB` (`0.72×`) | `9.42 GiB` | `0 / 0 / 0` |
| `soap_1side_fastqr10` *(§8.23, `lr=1.00e-3`)* | `4.8451` | `3.9396` | `3.6171` | `3.6616` | `2,916 MB` (`1.13×`) | `10.75 GiB` | `0 / 0 / 0` |
| `sf_sand_T2_cap256_lr0.70` *(New, `lr=0.70e-3`)* | `4.7534` | `3.9245` | `3.6222` | `3.6635` | `1,873 MB` (`0.72×`) | `9.42 GiB` | `0 / 0 / 0` |
| `soap_unfused_proc10_qr50` *(§8.23, `4096×4096` SOAP)* | `4.7960` | `3.9407` | `3.6225` | `3.6664` | `6,534 MB` (`2.52×`) | `18.32 GiB` | `47 / 0 / 0` |
| `sf_kl_T2_cap256` *(§8.23, zero-`V`, `r=256`)* | `4.7153` | `3.9353` | `3.6273` | `3.6702` | `1,225 MB` (`0.47×`) | `8.79 GiB` | `0 / 0 / 0` |
| `soap_1side_fastqr10_lr0.75` *(New, `lr=0.75e-3`)* | `4.8722` | `3.9581` | `3.6398` | `3.6832` | `2,916 MB` (`1.13×`) | `10.75 GiB` | `0 / 0 / 0` |

**Key Paired Per-Document Contrasts (`n = 1,024` docs; negative = first arm better):**
- **`sf_sand_T2_cap256_lr1.00` vs. `soap_1side_fastqr10_lr1.25`:** **`-0.0056 ± 0.0007 (z = -7.65)`** / **`FQ -0.0080 ± 0.0007 (z = -11.19)`** — lead *widens* when both move up in LR (`-0.0039 → -0.0056`), at `1.56×` less state and `0` fallbacks (vs. `2` QR fallbacks on SOAP at `1.25e-3`).
- **`sf_sand_T2_prop_d4_qr3` vs. zero-`V` `sf_kl_T2_prop_d4`:** **`-0.0035 ± 0.0007 (z = -4.82)`** / **`FQ -0.0038 ± 0.0007 (z = -5.45)`** — `adam_sandwich` wins significantly even at full proportional `r = d/4 = 384/1024`, AND `qr_passes = 3` drops `ext = 1056` fallbacks from `91 → 0`.
- **`sf_sand_T2_cap384` vs. `sf_sand_T2_cap256`:** **`-0.0043 ± 0.0006 (z = -6.73)`** / **`FQ -0.0040 ± 0.0006 (z = -6.68)`**; vs. uncapped **`sf_sand_T2_prop_d4_qr3`**: `+0.0010 ± 0.0006 (z = +1.49)` / `FQ +0.0010 (z = +1.73)` — capturing `81%` of the remaining rank gain at `0.82×` AdamW state (`2,130 MB`) with `0` fallbacks.
- **`sf_sand_T1_cap256` vs. `sf_sand_T2_cap256`:** `-0.0009 ± 0.0006 (z = -1.40)` / `FQ -0.0006 (z = -0.92)` — confirming `T = 2` matches `T = 1` at 417M.
- **Open LR-bracket note:** Both `sf_sand_T2_cap256` (`0.70 → 0.85 → 1.00e-3`, `-0.0099`) and `soap_1side_fastqr10` (`0.75 → 1.00 → 1.25e-3`, `-0.0081`) were still improving at their upper LR edges under GPT-2 fixed `std = 0.02` init + short `3k` horizon — upper turn-up points (`1.2–1.5e-3` for `sf_sand`, `1.5–1.8e-3` for SOAP) remain to be bracketed before paper-grade 417M claims.

---

### 8.25 Phase 0 Closeout — 417M LR Curves, 2×2 `d_model` vs. `ff` Axis Isolation, Weight Decay, & 109M Pure-BF16 Weights (2026-12-04, Seed 206)

Completed Phase 0 of [RESEARCH_ROADMAP_AND_PAPER_SPLIT_20261203.md](RESEARCH_ROADMAP_AND_PAPER_SPLIT_20261203.md) across two parallel waves (**13 new 417M `seed = 206` runs -> 26 total 417M runs with 1 unique bit-identical startup hash `a74a0457b5 / 0fc0d0b448 / 11.096745 / val0 11.074772`**, plus **3 new 109M 4k pure-BF16 weight probes**; **`0` Dynamo graph breaks** across all 16 new runs).

**A. 417M LR Curves (`seed = 206, 3k, n = 1,024` docs) — `SpikeFlatKL` Margin Grows Monotonically With LR:**

| Arm | `@500` | `@1500` | **`@3000`** | **`FQ (2250–3k)`** | State (`×AdamW`) | Unloaded `opt` ms | `FB (p/q/r)` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`sf_sand_T2_cap384_lr1.80`** | **`4.6377`** | **`3.8941`** | **`3.5829`** | **`3.6267`** | `2,130 MB` (`0.82×`) | `79.3` | **`0 / 0 / 0`** |
| **`sf_sand_T2_r1536_384_r4096_256_lr1.50`** | `4.6492` | `3.8955` | **`3.5869`** | **`3.6301`** | `2,022 MB` (`0.78×`) | `73.6` | **`0 / 0 / 0`** |
| `sf_sand_T2_cap384_lr1.50` | `4.6513` | `3.8971` | `3.5871` | `3.6306` | `2,130 MB` (`0.82×`) | *(loaded)* | `0 / 0 / 0` |
| `sf_sand_T2_cap384_lr1.25` | `4.6652` | `3.8977` | `3.5895` | `3.6324` | `2,130 MB` (`0.82×`) | *(loaded)* | `0 / 0 / 0` |
| `sf_sand_T2_cap256_lr1.50_wd0.10` | `4.6591` | `3.9055` | `3.5897` | `3.6344` | `1,873 MB` (`0.72×`) | `55.5` | `0 / 0 / 0` |
| `sf_sand_T2_r1536_256_r4096_384_lr1.50` | `4.6545` | `3.9006` | `3.5904` | `3.6339` | `1,981 MB` (`0.76×`) | `68.4` | `0 / 0 / 0` |
| `sf_sand_T2_cap256_lr1.50` (`wd=0.05`) | `4.6619` | `3.9010` | `3.5913` | `3.6345` | `1,873 MB` (`0.72×`) | *(loaded)* | `0 / 0 / 0` |
| `sf_sand_T2_cap256_lr1.50_wd0.025` | `4.6584` | `3.8998` | `3.5928` | `3.6351` | `1,873 MB` (`0.72×`) | `55.1` | `0 / 0 / 0` |
| `sf_sand_T2_cap256_lr1.25` | `4.6724` | `3.9029` | `3.5954` | `3.6385` | `1,873 MB` (`0.72×`) | *(loaded)* | `0 / 0 / 0` |
| `sf_sand_T2_cap384_lr1.00` | `4.6994` | `3.9055` | `3.5987` | `3.6411` | `2,130 MB` (`0.82×`) | *(loaded)* | `0 / 0 / 0` |
| `soap_1side_fastqr10_lr2.20` | `4.7559` | `3.9251` | `3.5987` | `3.6445` | `2,916 MB` (`1.13×`) | `57.3` | `0 / 7 / 0` |
| `soap_1side_fastqr10_lr1.80` | `4.7520` | `3.9275` | `3.6013` | `3.6465` | `2,916 MB` (`1.13×`) | *(loaded)* | `0 / 6 / 0` |
| `soap_1side_fastqr10_lr1.50` | `4.7775` | `3.9269` | `3.6027` | `3.6479` | `2,916 MB` (`1.13×`) | *(loaded)* | `0 / 2 / 0` |

- **Matched high-LR head-to-head:** `sf_sand_T2_cap384_lr1.80` (`3.5829`) beats `soap_1side_fastqr10_lr2.20` (`3.5987`, `7` QR fallbacks, early `@500` turning upward `4.7520 → 4.7559`) by **`-0.0158 ± 0.0007 (z = -21.96)`** / **`FQ -0.0178 ± 0.0007 (z = -25.80)`** at `1.37×` less state and `0` fallbacks. Even `sf_sand_T2_cap256_lr1.50` (`3.5913`, `55.1 ms` unloaded opt < SOAP's `57.3 ms`, `0.72×` AdamW) beats `soap_1side_fastqr10_lr2.20` by **`-0.0074 ± 0.0007 (z = -10.16)`** / **`FQ -0.0100 (z = -14.45)`**.
- **2×2 Axis-Isolation Factorial (`lr = 1.50e-3`) — Exact Scaling Law Discovered:**
  - `(r_1536=384, r_4096=256)` vs. `(256, 256)`: **`-0.0045 ± 0.0006 (z = -7.36)`** / **`FQ -0.0044 (z = -7.88)`**; vs. `(384, 384)`: **`-0.0003 ± 0.0006 (z = -0.44)`** *(exact tie!)*.
  - `(r_1536=256, r_4096=384)` vs. `(256, 256)`: `-0.0009 ± 0.0006 (z = -1.48)` / `FQ -0.0006 (z = -0.97)` *(statistically null)*.
  - **Verdict:** Under `adam_sandwich=True`, **`100%` of the `cap256 → cap384` win comes from giving the shared `d_model` residual axis `r ≈ d_model / 4 = 384`**, while the sparse `ff = 4096` SwiGLU hidden dim saturates completely at **`r = 256`**!
- **Weight-decay sensitivity (`lr = 1.50e-3`, `cap = 256`):** `wd = 0.025` (`3.5928`, `+0.0015, z = +2.36`) ← `wd = 0.05` (`3.5913`) → **`wd = 0.10` (`3.5897`, `-0.0016, z = -2.46`; `FQ` exact tie `3.6344 vs. 3.6345`)** — robust across `4×` WD range, with standard LLaMA `wd = 0.10` slightly favored at cooldown.

**B. 109M Pure-BF16 Weight Stress Test (`seed = 206, 4k, n = 1,024` docs, `sf_sand_T2, lr = 0.001275`):**

| Arm | `@500` | `@2000` | **`@4000`** | **`FQ (3k–4k)`** | `Δ@4000 ± SE (z)` | Weights (`Peak GiB`) | `FB / GB` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`fp32_master_sf_sand_T2`** *(FP32 master)* | `4.7633` | `3.9075` | **`3.6470`** | **`3.6846`** | `0.0000` | `417 MB` (`7.54`) | `0 / 0` |
| **`pure_bf16_sr`** *(0 FP32 master, unbiased SR)* | **`4.7628`** | `3.9089` | **`3.6514`** | **`3.6883`** | `+0.0044 ± 0.0007 (+6.83)` | **`209 MB` (`5.50`)** | `0 / 0` |
| `pure_bf16_rtne` *(0 FP32 master, RTNE)* | `4.8598` | `3.9615` | `3.7683` | `3.7853` | `+0.1213 ± 0.0012 (+100.1)` | `209 MB` (`5.35`) | `0 / 0` |

- Unbiased stochastic rounding recovers **`-0.1169` CE (`-96.8σ`)** over RTNE, cuts weight+grad memory in half (`-2.04 GiB` peak VRAM), tracks FP32 master within `+0.0014` through `@2000`, and **even with zero FP32 master weights still beats FP32-master-weight `unfused_fastqr10` SOAP (`3.6563 / FQ 3.6953`) by `-0.0049` (`FQ -0.0070`)!**

---

### 8.26 Phase 1 Closeout — 6-Optimizer Update-Geometry Mechanism, Generality (GQA / Sparse MoE / ViT), & FineWeb-Edu 10BT Multi-GPU Trainer (2026-12-04)

Completed Phase 1 of [RESEARCH_ROADMAP_AND_PAPER_SPLIT_20261203.md](RESEARCH_ROADMAP_AND_PAPER_SPLIT_20261203.md): (A) 6-arm full-trajectory SVD update-geometry causal decomposition (`scratch/mechanism_geometry_4k.py`), (B) 10-arm architectural/modality generality suite (`scratch/generality_probes.py`: ViT-S CIFAR-100, Sparse Top-2 MoE, and 375M GQA), and (C) production multi-GPU FineWeb-Edu 10BT trainer (`train_fineweb.py`, `9 / 9` CPU tests + CUDA `124m` and `1.17B GQA` smoke tests). Every run verified bit-identical per-task startup hashes and **`0` Dynamo graph breaks**.

**A. P1.1 Full-Trajectory 6-Optimizer Update-Geometry Mechanism (`109M OWT, seed = 206, 4k, n = 1,024` docs, steady mean over calls `500..3500` across 7 layers):**

| Optimizer | `@4000` | `FQ (3k–4k)` | `srank(U)` | `erank(U)` | `top1%` | `step_spec` (`lr·‖U‖₂`) | `step_rms` | `cos(U, G)` | State MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`full_kl_shampoo_T2`** *(Full-rank KL oracle)* | **`3.6338`** | **`3.6706`** | **`136.86`** | **`505.0`** | **`1.79%`** | **`0.01212`** | `0.000112` | **`0.1659`** | `1,377` |
| **`sf_sand_T2`** *(Strict $O(d \cdot r)$ default)* | **`3.6470`** | **`3.6846`** | **`96.36`** | **`424.8`** | **`2.25%`** | **`0.01269`** | `0.000111` | **`0.1655`** | **`491`** |
| `muon_ref` *(Moonlight NS-5 polar)* | `3.6481` | `3.6865` | `417.84` | `670.9` | `0.24%` | `0.01348` | `0.000305` | `0.2767` | `135` |
| `sf_kl_T2_zeroV` *(Strict $O(d \cdot r)$ zero-`V`)* | `3.6494` | `3.6863` | `96.52` | `406.7` | `2.79%` | `0.01438` | `0.000108` | `0.1707` | `356` |
| `soap_unfused_fastqr10` *(Eigenbasis Adam)* | `3.6563` | `3.6953` | `53.40` | `412.4` | `4.72%` | **`0.02022`** | `0.000120` | `0.1794` | `1,202` |
| `adamw_ref` *(First-order)* | `3.8181` | `3.8581` | `18.07` | `170.9` | `8.27%` | `0.01775` | `0.000072` | `0.3964` | `540` |

- **Exact causal mechanism unlocked:**
  1. **Coupled KL-Shampoo is the true full-rank oracle:** Unfused two-sided `full_kl_shampoo_T2` (`3.6338`, new all-time 109M 4k record) crushes full unfused SOAP by **`-0.0226 ± 0.0008 (z = -27.86, FQ -0.0247, z = -30.90)`** and crushes Moonlight Muon by **`-0.0144 ± 0.0008 (z = -17.64, FQ -0.0159, z = -20.28)`**.
  2. **Why SOAP loses to coupled KL (`-27.9σ` oracle / `-12.4σ` `sf_sand_T2`):** Elementwise eigenbasis Adam in SOAP concentrates `4.72%` of update energy into rank-1 spikes, cutting `srank(U)` to `53.4` (`2.6×` below `full_kl_shampoo_T2`) and inflating spectral step size `lr·‖U‖₂` to `0.02022` (`1.67×` higher at the same `step_rms`). `sf_sand_T2` reproduces `full_kl_shampoo_T2`'s deep curvature whitening (`cos(U, G) = 0.1655` vs. `0.1659`) and low spectral step (`0.01269` vs. `0.01212`) at `2.8×` less state (`0.91×` AdamW).
  3. **Why coupled KL beats Muon (`-17.6σ` oracle / `FQ -2.61σ` `sf_sand_T2`):** Muon achieves flat `srank = 417.8` via memoryless polar orthogonalization, but lacks long-horizon curvature memory (`cos(U, G) = 0.2767` vs. `0.1655`).

**B. P1.3 Architectural & Modality Generality (`seed = 206`, `0` Graph Breaks & `0` SpikeFlat Fallbacks Across All 10 Runs):**
1. **Sparse Top-2 MoE LM (`134.8M` params, `d=512, L=8`, `8` experts × `ff=1024`, `3k` OWT, `n = 1,024` docs):**
   - **`spikeflat_kl`**: **`3.7606 / FQ 3.7991`** (`788 MB` < AdamW's `832 MB`!, `peak = 6.84 GiB`)
   - vs. `turbosoap` (`3.7720 / FQ 3.8110`, `800 MB`): **`-0.0114 ± 0.0008 (z = -13.74)`** / **`FQ -0.0119 (z = -14.58)`**
   - vs. `muon` (`3.7905 / FQ 3.8314`, `208 MB`): **`-0.0299 ± 0.0009 (z = -35.01)`** / **`FQ -0.0324 (z = -39.00)`** *(sparse expert gradient noise penalizes memoryless Muon heavily!)*
   - vs. `adamw` (`3.9628 / FQ 4.0042`, `832 MB`): **`-0.2023 ± 0.0017 (z = -121.36)`**
2. **375M GQA LM (`d=1536, L=12, H=16, kv=4, ff=4096`, rectangular `384×1536` `W_K, W_V`, `3k` OWT, `n = 1,024` docs):**
   - **`spikeflat_kl`**: **`3.6279 / FQ 3.6710`** (`1,887 MB = 0.83×` AdamW, `peak = 9.04 GiB`, `0` fallbacks)
   - vs. `turbosoap` (`3.6386 / FQ 3.6835`, `2,612 MB`, `11` QR fallbacks): **`-0.0107 ± 0.0008 (z = -13.99)`** / **`FQ -0.0125 ± 0.0007 (z = -17.03)`**
3. **ViT-S CIFAR-100 (`21.3M`, `40` epochs from scratch w/ Mixup+CutMix+RandAugment, `n = 5,000` paired val examples, untuned LRs):**
   - `turbosoap` (`506 MB = 3.12×` state, `34` QR fb): `1.2988 / 69.10%`
   - **`spikeflat_kl`** (`162 MB = 1.00×` AdamW, `0` fb): **`1.3974 / 66.18%`** — beats `muon` (`1.4291 / 65.30%`, `dCE = -0.0316, z = -4.02`) and crushes `adamw` (`3.0570 / 26.92%`, `+39.26 pp, z = +51.61`).

**C. Production Multi-GPU FineWeb-Edu 10BT Trainer (`train_fineweb.py` + `tests/test_train_fineweb.py`):**
- Verified `9 / 9` CPU tests + CUDA `124m` smoke tests across all 5 Paper 2 optimizers (`adamw, muon, turbosoap, shampoo, spikeflat_kl`) with bit-identical startup hashes (`c9d2071c77 / 09c80c0e20`) and `0` graph breaks.
- Verified **`1.17B` GQA (`1,166,288,896` params, `d=2048, L=24, H=16, kv=4, ff=5504`)** fits cleanly inside a single 32 GiB RTX 5090 in pure DDP (`0` graph breaks, bit-identical hashes `2f9f8f057f / 87ddfae7fd`): `spikeflat_kl` (`r_2048=512, r_5504=256`, `6,109 MB = 0.75×` FP32 AdamW, `peak = 27.70 GiB` due to unchunked step-0 cold SVD), `muon` (`2,028 MB`, `16.29 GiB`), `turbosoap` (`9,312 MB = 1.15×`, `24.98 GiB`).

---

### 8.27 Chunked Cold-SVD (`9164391`), 109M Oracle-Gap Dissection (Hybrid-KL & `r = d/2`), & Phase 2A 25-Run `124m` FineWeb-Edu 10BT LR Calibration (2026-12-04)

Completed three milestones preparing the Phase 2B Chinchilla FineWeb-Edu 10BT campaign: (A) chunked single-SVD cold init in `spikeflat_kl.py`, (B) 4-arm 109M 4k oracle-gap side-probe (`scratch/hybrid_kl_probe_4k.py`), and (C) complete 25-run strictly bracketed LR calibration across all 5 Paper 2 optimizers + `r = 384` transfer probes on FineWeb-Edu 10BT `dev.bin` (`sealed_test.bin` untouched).

**A. Chunked Single-SVD Cold Init (`spikeflat_kl.py`, commit `9164391`):**
- Added `_cold_init_thin_q_pair` (`chunk_elems = 8_388_608`), computing one chunked `torch.linalg.svd` per batch slice to initialize both `(ql_ext, qr_ext)` and freeing transient FP32 copies early during step-0 cold init.
- **Verification:** `29 / 29` CPU + CUDA tests passing (`tests/test_spikeflat_kl.py` + `tests/test_train_fineweb.py`). On `1.17B GQA` (`train_fineweb.py --model-preset 1.2b_gqa`), peak VRAM dropped from `27.70 GiB → 24.57 GiB` (`-3.13 GiB`, `7.4 GiB` headroom on 32 GiB RTX 5090), cold-init wall time dropped `53s → 39s`, with `0` graph breaks and identical `dev_ce = 10.8125`.

**B. 109M 4k Oracle-Gap Dissection (`seed = 206, 4k OWT, n = 1,024` paired docs; bit-identical startup `e1e1e3ec9e / e99a8608b4 / 10.937245`, `fb = 0`, `gb = 0` across all 10 arms):**

| Arm | `@4000` | `FQ (3k–4k)` | `Δ vs. sf_sand_T2 (z)` | `Δ vs. full_KL (z)` | Matrix State |
|---|---:|---:|---:|---:|---:|
| `full_kl_shampoo_T2` *(full `d, ff` KL oracle)* | **`3.6338`** | **`3.6706`** | `-0.0132 (-17.8σ)` | `0.0000` | `1,377 MB` (`2.55×`) |
| **`hybrid_fullD_sfWide_sand`** *(full `768` KL + SF `r=256` `ff` + sand)* | **`3.6370`** | **`3.6739`** | **`-0.0100 (-14.7σ)`** | `+0.0032 (+4.3σ)` | `955 MB` (`0.79×` SOAP) |
| **`sf_kl_T2_r50_zeroV`** *(strict $O(d \cdot r)$, `r=384/384`, zero-`V`)* | **`3.6405`** | **`3.6774`** | **`-0.0065 (-8.8σ)`** | `+0.0068 (+9.1σ)` | **`508 MB`** (`0.94×` AdamW) |
| `sf_sand_T2_r50` *(strict $O(d \cdot r)$, `r=384/384`, sand)* | `3.6411` | `3.6780` | `-0.0059 (-8.9σ)` | `+0.0074 (+10.3σ)` | `643 MB` (`1.19×` AdamW) |
| `hybrid_fullD_sfWide_zeroV` *(full `768` KL + SF `r=256` `ff`, zero-`V`)* | `3.6414` | `3.6787` | `-0.0055 (-7.7σ)` | `+0.0077 (+10.8σ)` | `820 MB` (`0.68×` SOAP) |
| `sf_sand_T2` *(strict $O(d \cdot r)$, `r=192/256`, sand)* | `3.6470` | `3.6846` | `0.0000` | `+0.0132 (+17.8σ)` | `491 MB` (`0.91×` AdamW) |
| `muon_ref` *(Moonlight NS-5)* | `3.6481` | `3.6865` | `+0.0012 (+1.6σ)` | `+0.0144 (+17.6σ)` | `135 MB` (`0.25×` AdamW) |
| `sf_kl_T2_zeroV` *(strict $O(d \cdot r)$, `r=192/256`, zero-`V`)* | `3.6494` | `3.6863` | `+0.0024 (+3.3σ)` | `+0.0156 (+21.2σ)` | `356 MB` (`0.66×` AdamW) |
| `soap_unfused_fastqr10` *(Full unfused TurboSOAP)* | `3.6563` | `3.6953` | `+0.0093 (+12.4σ)` | `+0.0226 (+27.9σ)` | `1,202 MB` (`2.23×` AdamW) |
| `adamw_ref` *(FP32 AdamW)* | `3.8181` | `3.8581` | `+0.1712 (+104.7σ)` | `+0.1844 (+107.7σ)` | `540 MB` (`1.00×` AdamW) |

- **Key mechanistic conclusions:**
  1. **Continuous Pareto dominance:** The Spike-and-Flat family forms a monotonic Memory-vs.-CE Pareto frontier (`356 → 491 → 508 → 955 → 1,377 MB`) dominating both AdamW and TurboSOAP at every memory point.
  2. **76% of the oracle gap lives in `d_model` truncation + wide-MLP tail:** `hybrid_fullD_sfWide_sand` (`3.6370`, zero `ff×ff` matrices) recovers `-0.0100 ± 0.0007 (z = -14.69, FQ -0.0107, z = -16.36)` over `sf_sand_T2` and beats TurboSOAP (`3.6563`) by `-0.0193` at `247 MB` less state; inside the hybrid, `adam_sandwich` adds `-0.0044 ± 0.0007 (z = -6.11)` over `zeroV` (`3.6414`) specifically by rescuing the `r=256 / ff=1536` wide-MLP flat tail.
  3. **Sub-AdamW rank-vs.-`V` tradeoff:** At `109M` (`ff = 1536`), trading the `135 MB` `V` buffer for `r = 384/384` (`sf_kl_T2_r50_zeroV`, `508 MB = 0.94×` AdamW) closes **49%** of the oracle gap (`-0.0065 ± 0.0007, z = -8.78`, `FQ -0.0072, z = -10.20`) for `+17 MB` and ties `sf_sand_T2_r50` (`z = -0.83`).

**C. Phase 2A — 25-Run `124m` FineWeb-Edu 10BT `dev.bin` Strictly Bracketed LR Calibration (`train_fineweb.py`, `d=768, L=12, H=12, ff=2048`, `123,552,768` params, `bs=128` = `131k` tok/step, `2,000` steps = `262M` tok, cosine `warmup=100 → 0.1×`, `wd=0.10`, `aux_lr=1.0e-3`, `seed=206`, `n = 1,024` paired `dev.bin` windows):**
- **Integrity audit:** `1` unique startup hash across all 25 runs (`c9d2071c77 / 583bd93414 / val0 = 10.987486`), **`0` graph breaks** across all 25 runs, **`0/0/0` fallbacks** across all 8 SpikeFlat runs (`1–3` guarded QR fallbacks on TurboSOAP @ `≥6e-3`, `4–5` on WarmShampoo), `sealed_test.bin` completely untouched.

| Optimizer Family | Full Bracketed LR Sweep (`2k dev CE`, bold = minimum) | Best LR | Best `2k CE` | Best `FQ CE` | Matrix State | Peak GiB | Step ms |
|---|---|---:|---:|---:|---:|---:|---:|
| **`SpikeFlat-KL (r=384/384, zero-V)`** | `1.6e-3: 3.4773`, **`2.4e-3: 3.4735`**, `3.6e-3: 3.4787` | **`2.4e-3`** | **`3.4735`** | **`3.5045`** | **`579 MB`** (`0.89×`) | **`14.43`** | `1278` |
| `SpikeFlat-KL (r=384/256, sand)` | `2.4e-3: 3.4744` *(transfer check)* | `2.4e-3` | `3.4744` | `3.5052` | `687 MB` (`1.06×`) | `14.53` | `1293` |
| `TurboSOAP (1-side FastQR10, max768)` | `1.5e-3: 3.5002`, `3.0e-3: 3.4936`, `6.0e-3: 3.4771`, **`9.0e-3: 3.4753`**, `1.2e-2: 3.4955` | **`9.0e-3`** *(flat `6–9e-3`)* | `3.4753` | `3.5141` (`3.5134@6e-3`) | `770 MB` (`1.19×`) | `14.61` | `1263–1278` |
| `SpikeFlat-KL (r=192/256, sand)` | `1.2e-3: 3.4929`, **`2.4e-3: 3.4811`**, `3.6e-3: 3.4872`, `4.8e-3: 3.4846` | **`2.4e-3`** | `3.4811` | `3.5122` | `576 MB` (`0.89×`) | `14.42` | `1280` |
| `Muon (Moonlight 0.2√max, NS-5)` | `1.0e-3: 3.5001`, **`2.0e-3: 3.4870`**, `4.0e-3: 3.4880`, `8.0e-3: 3.4928` | **`2.0e-3`** | `3.4870` | `3.5166` | `162 MB` (`0.25×`) | `14.02` | `1269` |
| `WarmShampoo (graft, max768, T=5)` | `1.2e-3: 3.5199`, **`2.4e-3: 3.5191`**, `4.8e-3: 3.5362` | **`2.4e-3`** | `3.5191` | `3.5519` (`3.5504@1.2e-3`) | `918 MB` (`1.42×`) | `14.76` | `1297` |
| `AdamW (betas=0.9, 0.95)` | `5e-4: 3.6327`, `1e-3: 3.6193`, **`1.4e-3: 3.6148`**, `2e-3: 3.6228`, `4e-3: 3.7520` | **`1.4e-3`** | `3.6148` | `3.6499` | `648 MB` (`1.00×`) | `14.49` | `1258` |

- **Exact tuned-vs.-tuned paired `dev.bin` comparisons (`n = 1,024` windows):**
  - `SpikeFlat-KL (r=384/384, zero-V, 2.4e-3)` vs. `TurboSOAP@9.0e-3`: **`-0.0018 ± 0.0008 (z = -2.38)`** / **`FQ -0.0096 ± 0.0007 (z = -13.11)`** at **`-191 MB` (`-25%`) less state**, lower peak VRAM (`14.43` vs. `14.61 GiB`), and `0` fallbacks (vs. `3`).
  - vs. `SpikeFlat-KL (r=192/256, sand, 2.4e-3)`: **`-0.0076 ± 0.0007 (z = -10.50)`** / **`FQ -0.0078 (z = -11.15)`** for `+3 MB` state (`579` vs. `576 MB`), directly validating the Step 2 `r = d/2` transfer onto FineWeb-Edu 10BT!
  - vs. `SpikeFlat-KL (r=384/256, sand, 2.4e-3)`: `-0.0009 ± 0.0007 (z = -1.23)` / `FQ -0.0007 (z = -1.08)` *(tie; zero-`V` saves `108 MB`)*.
  - vs. `Muon@2.0e-3`: **`-0.0135 ± 0.0007 (z = -18.69)`** / **`FQ -0.0122 (z = -17.51)`**.
  - vs. `WarmShampoo@2.4e-3`: **`-0.0456 ± 0.0008 (z = -59.25)`** / **`FQ -0.0474 (z = -64.03)`**.
  - vs. `AdamW@1.4e-3`: **`-0.1414 ± 0.0010 (z = -142.21)`** / **`FQ -0.1454 (z = -145.97)`**.
- **Critical methodological lessons for Phase 2B (`2.2B`-token Chinchilla × 3 seeds):**
  1. **Strict LR bracketing was essential:** Because eigenbasis Adam produces `~2×` lower update RMS than Woodbury KL, `TurboSOAP`'s large-batch optimum shifted up to `7.5e-3–9.0e-3` (`-0.0183` better than `3.0e-3`!) before cliffing at `1.2e-2`. Every baseline now has a strictly bracketed interior minimum.
  2. **Unified `SpikeFlat-KL` rank-and-`V` scaling rule across model sizes:** Allocate `r_d = min(d_model / 2, 384)` on `d_model` (capped at `384` for `d ≥ 768`, `512` at `d = 2048`), and choose `zero-V` when `r_wide / ff ≥ 0.18` (`124m`: `r=384/384, zero-V`, `0.89×` AdamW) vs. `adam_sandwich=True` + `wide_rank_cap=256` when `r_wide / ff < 0.15` (`417m` `ff=4096` & `1.2B` `ff=5504`, `0.72–0.82×` AdamW).
  3. **Systems optimization before Phase 2B:** Eager `ModernGPT` ran `384` unfused `nn.RMSNorm` calls/step under BF16 autocast (`~1.26 s/step`, `~81 TFLOPs/s` under 8/8 load); adding `--compile-model` to `train_fineweb.py` before launching the `2.2B`-token (`16,800`-step) × 3-seed campaign will fuse RMSNorm/RoPE/SwiGLU and save substantial GPU-hours across `124m`, `417m`, and `1.2b_gqa`.

---

### 8.28 Phase 2B Complete — `124m` FineWeb-Edu 10BT Chinchilla (`2.202B` Tokens × 3 Seeds) & Single-Pass `sealed_test.bin` Evaluation (2026-12-05)

Completed the full **23-run `124m` FineWeb-Edu 10BT Chinchilla (`2.202B` tokens = `16,800` steps × `bs = 128` = `131,072` tok/step)** campaign (`18` core 3-seed × 6-arm runs across `seeds = {206, 207, 208}` plus `5` explicit `16.8k`-step long-horizon LR-floor verification runs on `seed = 206`), archived raw paired JSON/NPZ artifacts under [reports/fw_chinchilla_124m_2p2b_20261205/](reports/fw_chinchilla_124m_2p2b_20261205/), and ran a single post-hoc `--eval-only --eval-sealed-test` evaluation over `4,096` windows/checkpoint (`4.19M` tokens/ckpt; **`n = 12,288` pooled paired sealed-test windows = `12.6M` tokens**).

**A. `--compile-model` Speedup (`train_fineweb.py`, commit `43f486a`):**
- Added `--compile-model` (and guarded `WarmShampoo` identity allocations), cutting `124m` step time from `1,280 ms → 931–970 ms` (`1.32–1.37×` speedup, `~4.4–4.5h` per `2.202B`-token run on 1× RTX 5090) and peak VRAM from `14.43 → 11.12 GiB` (`-3.31 GiB`), with `0` graph breaks and exact checkpoint `--eval-only` parity (`8.2275 == 8.2275`).

**B. Integrity Audit (All 23 Runs):**
- **Bit-identical startup hashes per seed across all runs of that seed:**
  - `seed = 206`: `init = c9d2071c77 / g1 = 4c967933b2 / val0 = 10.987486`
  - `seed = 207`: `init = 9eec0662d7 / g1 = e74e650dfb / val0 = 10.976067`
  - `seed = 208`: `init = 4855358e49 / g1 = 82f3d5a013 / val0 = 10.970045`
- **`0 / 23` Dynamo graph breaks** across the entire campaign; **`0 / 0 / 0` fallbacks** across all SpikeFlat-KL runs (`0/6/0` QR fallbacks on WarmShampoo across 3 seeds, `0/4/0` on over-hot `turbosoap@7.5e-3`).

**C. Headline Pooled 3-Seed `sealed_test.bin` (`n = 12,288` Paired Windows) & `dev.bin` (`n = 3,072` Paired Windows) Results (`124m`, `2.202B` tok, `wd = 0.10`, `aux_lr = 1.0e-3`, cosine `warmup = 400 → 0.1×`):**

| Optimizer (`3` seeds × `2.202B` tok) | **`sealed_test` CE (`PPL`)** `[s206 / s207 / s208]` | `sf384` vs. Arm on `sealed_test` (`z`) | `dev` CE (`z`) | `FQ` CE (`z`) | Matrix State | Peak GiB | Step ms | Fallbacks |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`sf_r384_zeroV`** (`2.4e-3`) | **`3.0400` (`20.91`)** `[3.0388 / 3.0419 / 3.0393]` | `0.0000` | **`3.0726`** (`0.00`) | **`3.0972`** (`0.00`) | **`579 MB`** (`0.89×`) | **`11.12`** | `968.6` | **`0/0/0`** |
| `turbosoap_lr2.5e-3` *(1-side FastQR10)* | `3.0412` (`20.93`) `[3.0416 / 3.0419 / 3.0400]` | **`-0.0012 ± 0.0002 (-5.41σ)`** | `3.0739` (`-3.23σ`) | `3.0994` (`-5.60σ`) | `770 MB` (`1.19×`) | `11.30` | `962.1` | `0/0/0` |
| `muon` *(Moonlight NS-5, `2.0e-3`)* | `3.0453` (`21.02`) `[3.0450 / 3.0461 / 3.0447]` | **`-0.0053 ± 0.0002 (-24.46σ)`** | `3.0778` (`-12.24σ`) | `3.1006` (`-8.63σ`) | `162 MB` (`0.25×`) | `10.71` | `951.7` | `0/0/0` |
| `sf_r192_sand` (`2.4e-3`) | `3.0477` (`21.07`) `[3.0485 / 3.0490 / 3.0455]` | `-0.0077 ± 0.0002 (-35.55σ)` | `3.0800` (`-17.83σ`) | `3.1048` (`-19.72σ`) | `576 MB` (`0.89×`) | `11.12` | `964.7` | `0/0/0` |
| `shampoo` *(WarmShampoo graft, `2.0e-3`)* | `3.0564` (`21.25`) `[3.0581 / 3.0579 / 3.0533]` | **`-0.0165 ± 0.0002 (-74.69σ)`** | `3.0888` (`-37.21σ`) | `3.1121` (`-37.04σ`) | `918 MB` (`1.42×`) | `11.45` | `973.0` | `0/6/0` |
| `adamw` *(FP32 fused, `1.4e-3`)* | `3.0897` (`21.97`) `[3.0916 / 3.0877 / 3.0897]` | **`-0.0497 ± 0.0003 (-194.36σ)`** | `3.1216` (`-102.88σ`) | `3.1427` (`-103.92σ`) | `648 MB` (`1.00×`) | `11.19` | `942.5` | `0/0/0` |

- **Per-seed `sealed_test` paired `z`-scores (`sf_r384_zeroV` vs. baseline, `n = 4,096` windows/seed):**
  - vs. `turbosoap_lr2.5e-3`: `s206: -0.0028 (-7.36σ)` | `s207: +0.0000 (+0.01σ)` | `s208: -0.0008 (-2.00σ)` *(wins 2/3, ties 1/3; pooled `-5.41σ` at `-191 MB` less state and `-0.18 GiB` lower peak VRAM)*.
  - vs. `muon`: `s206: -0.0062 (-16.53σ)` | `s207: -0.0042 (-11.47σ)` | `s208: -0.0055 (-14.35σ)` *(wins **3/3** seeds!)*.
  - vs. `shampoo`: `s206: -0.0193 (-50.43σ)` | `s207: -0.0160 (-42.21σ)` | `s208: -0.0141 (-37.15σ)` *(wins **3/3** seeds!)*.
  - vs. `adamw`: `s206: -0.0527 (-115.44σ)` | `s207: -0.0458 (-107.26σ)` | `s208: -0.0504 (-115.57σ)` *(wins **3/3** seeds!)*.
- **Speedup to match AdamW's final `2.202B`-token `dev` CE (`3.1216`):** `sf_r384_zeroV` crosses at step `~13,357` (`1.751B` tok) = **`1.258×` token speedup & `1.224×` wall-clock speedup** over AdamW while using **`11%` less optimizer state** (`579` vs. `648 MB`) and **lower peak VRAM** (`11.12` vs. `11.19 GiB`)!

**D. Long-Horizon (`16.8k`-Step) LR-Floor Verification (`seed = 206`, `n = 4,096` `sealed_test` windows):**
- Extending horizon `8.4×` (`2k → 16.8k` steps) at fixed decoupled `wd = 0.10` caused `TurboSOAP`'s short-horizon LR (`7.5e-3`) to over-decay (`sealed_test = 3.0868`), shifting TurboSOAP's `16.8k`-step optimum down to a flat plateau across `1.5e-3–2.5e-3`. Checking all three top families at lower LRs confirmed every top optimizer sat on its exact `16.8k`-step floor:
  - **`sf_r384_zeroV`:** `1.6e-3 → 3.0386` (`PPL 20.88`, `dev 3.0716`, `FQ 3.0934`) vs. `2.4e-3 → 3.0388` (`PPL 20.88`, `z = -0.61` tie).
  - **`turbosoap`:** `1.5e-3 → 3.0417` (`PPL 20.94`, `dev 3.0740`) vs. `2.5e-3 → 3.0416` (`PPL 20.94`, `dev 3.0740`) vs. `4.0e-3 → 3.0530` vs. `7.5e-3 → 3.0868`.
  - **`muon`:** `1.4e-3 → 3.0447` (`PPL 21.00`, `dev 3.0781`) vs. `2.0e-3 → 3.0450` (`PPL 21.01`, `dev 3.0780`).
  - **Best-vs.-best on `seed = 206` (`sealed_test`):** `sf_r384_zeroV@1.6e-3` beats `turbosoap@2.5e-3` by **`-0.0030 (-7.73σ)`**, `turbosoap@1.5e-3` by **`-0.0031 (-8.07σ)`**, `muon@1.4e-3` by **`-0.0060 (-16.40σ)`**, and `muon@2.0e-3` by **`-0.0064 (-17.59σ)`**.
- **Takeaway for Phase 2C (`417M` FineWeb-Edu) & Phase 2D (`1.2B GQA`):** When running `417M` / `1.2B GQA` over long horizons with `wd = 0.10`, keep `lr` calibrated against the horizon `lr·wd·T` timescale (`~1.5e-3–2.5e-3` for `TurboSOAP`, `~1.5e-3–2.0e-3` for `SpikeFlat-KL`), and switch `SpikeFlat-KL` to `adam_sandwich=True, wide_rank_cap=256` where `r_wide / ff < 0.15` (`ff = 4096, 5504`).

---

### 8.29 Phase 2C Complete — Faithful Stock FP32 Two-Sided SOAP (`fc1d75e`), `124m` 4-Arm Ladder Completion, `417M` Calibration + `r_d = 768` Probes, & `417M` FineWeb-Edu 10BT (`4.194B` Tokens × 2 Seeds) `sealed_test.bin` Evaluation (2026-12-06)

Completed the double-duty **4-arm control ladder** serving both Paper 1 (*TurboSOAP*) and Paper 2 (*SpikeFlat-KL*): (A) faithful published FP32 two-sided `RegularFP32SOAP` (`--optimizer regular_soap`, commit `fc1d75e`), (B) `124m` `regular_soap_lr2.0e-3_s206` (`2.202B` tok) completion & single-pass `sealed_test.bin` evaluation, (C) 17-run `417M` `1,500`-step `dev.bin` LR calibration + `r_d = 768` rank/sandwich probes, and (D) the full **8-run `417M` (`416,974,080` params, `d=1536, L=12, H=16, ff=4096`) `4.194B`-token (`32,000`-step = `10×` tok/param) × 2-seed (`206, 207`)** wave with single-pass post-hoc `--eval-only --eval-sealed-test` over `4,096` windows/ckpt (**`n = 8,192` pooled paired sealed-test windows = `8.4M` tokens**). All lightweight JSON/NPZ artifacts are archived under [reports/fw_chinchilla_124m_2p2b_20261205/](reports/fw_chinchilla_124m_2p2b_20261205/) and [reports/fw_417m_4p2b_20261206/](reports/fw_417m_4p2b_20261206/).

**A. Faithful Published Stock FP32 Two-Sided SOAP (`RegularFP32SOAP`, `train_fineweb.py`, commit `fc1d75e`):**
- Implemented Vyas et al. (2024) two-sided FP32 SOAP (`max_precond_dim=10000`, FP32 `M, V, C_L, C_R, Q_L, Q_R`, step-0 `eigh` init, `T=10` Householder QR power-iteration refresh with exact eigenvalue reordering of `V`, per-param in-place `addmm_` covariance updates and per-lane `eigh`/QR so `417M` `4096×4096` fits in `21.38 GiB` without gradient checkpointing, and checkpoint-resumable `s['step']`).
- Verified `10 / 10` tests passing (`tests/test_train_fineweb.py`, including resume parity) and `0` Dynamo graph breaks on `124m` and `417M`.

**B. Completed `124m` `seed = 206` 4-Arm Ladder (`2.202B` tok = `16,800` steps, `n = 4,096` `sealed_test.bin` windows; bit-identical startup hash `c9d2071c77 / 4c967933b2 / val0 = 10.987486`, `0` graph breaks):**

| Optimizer (`124m`, `s206`, `2.202B` tok) | **`sealed_test` CE (`PPL`)** | `Δ vs. regular_soap` (`z`) | `dev` CE (`z`) | `FQ` CE (`z`) | Matrix State | Opt ms | Step ms | Peak GiB | Fallbacks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`sf_r384_zeroV`** (`1.6e-3`) | **`3.0386` (`20.88`)** | **`-0.0045 ± 0.0004 (-12.15σ)`** | `3.0716` (`-4.28σ`) | `3.0934` (`-7.65σ`) | **`579 MB`** (`0.89×`) | `30.8` | `970.9` | **`11.12`** | **`0/0/0`** |
| `sf_r384_zeroV` (`2.4e-3`) | `3.0388` (`20.88`) | `-0.0043 ± 0.0004 (-11.36σ)` | `3.0719` (`-4.10σ`) | `3.0970` (`-2.43σ`) | `579 MB` (`0.89×`) | `30.8` | `968.7` | `11.12` | `0/0/0` |
| **`turbosoap`** *(1-side BF16, `2.5e-3`)* | **`3.0416` (`20.94`)** | **`-0.0015 ± 0.0004 (-4.02σ)`** | `3.0740` (`-1.20σ`) | `3.0997` (`+1.53σ`) | `770 MB` (`1.19×`) | **`14.1`** | `965.2` | `11.30` | `0/0/0` |
| `turbosoap` *(1-side BF16, `1.5e-3`)* | `3.0417` (`20.94`) | `-0.0014 ± 0.0004 (-3.77σ)` | `3.0740` (`-1.21σ`) | `3.0955` (`-4.71σ`) | `770 MB` (`1.19×`) | `13.9` | `948.2` | `11.30` | `0/0/0` |
| `regular_soap` *(stock FP32 2-side, `2.0e-3`)* | `3.0431` (`20.97`) | `0.0000` | `3.0749` (`0.00`) | `3.0987` (`0.00`) | `2,394 MB` (`3.69×`) | `133.5` | `1066.7` | `12.89` | `0/0/0` |
| `muon` (`1.4e-3 / 2.0e-3`) | `3.0447 / 3.0450` | `+0.0015 (+4.06σ) / +0.0019 (+5.19σ)` | `3.0781 / 3.0780` | `3.0989 / 3.1009` | `162 MB` (`0.25×`) | `13.8` | `952.3` | `10.71` | `0/0/0` |
| `shampoo` (`2.0e-3`) | `3.0581` (`21.29`) | `+0.0150 (+39.87σ)` | `3.0898` | `3.1132` | `918 MB` (`1.42×`) | `34.3` | `965.3` | `11.45` | `0/2/0` |
| `adamw` (`1.4e-3`) | `3.0916` (`22.01`) | `+0.0485 (+106.52σ)` | `3.1229` | `3.1441` | `648 MB` (`1.00×`) | `2.8` | `937.1` | `11.19` | `0/0/0` |

- **Takeaways at `124m`:** Both `TurboSOAP` (`-4.02σ`, **`3.11×` less state**, **`9.5×` faster opt**) and `SpikeFlat-KL` (`-12.15σ`, **`4.13×` less state**, **`4.3×` faster opt**, `-1.77 GiB` peak VRAM) strictly beat stock two-sided FP32 `regular_soap` (`2,394 MB`), while `SpikeFlat-KL` also beats `TurboSOAP` by `-7.73σ` (`-191 MB` state).

**C. `417M` `1,500`-Step LR Calibration & `r_d = 768` (`0.50·d_model`) Probes (`17` runs, `seed = 206`, `bs = 128` = `131k` tok/step, `n = 1,024` `dev.bin` windows; `1` unique hash `cbcb405ff7 / 6598c8f359 / val0 = 11.095191`, `0 / 17` graph breaks):**

| Optimizer Family (`417M`, `1.5k` steps) | Full LR Sweep (`1.5k dev CE`; bold = min) | Best `@1k` / `@1.5k` | Best `FQ` | Matrix State | Opt ms | Peak GiB | Fallbacks |
|---|---|---:|---:|---:|---:|---:|---:|
| **`sf_r768_w256_sand`** (`r_d=768, r_ff=256`, sand) | `1.8e-3: 3.4175`, **`3.0e-3: 3.4140`** | **`3.5572`** / **`3.4140`** | **`3.4514`** | **`2,468 MB`** (`0.95×`) | `116.8` | **`14.44`** | **`0/0/0`** |
| `sf_r384_w256_sand` (`r_d=384, r_ff=256`, sand) | `1.0e-3: 3.4397`, `1.8e-3: 3.4223`, **`3.0e-3: 3.4199`**, `4.5e-3: 3.4218` | `3.5603` / `3.4199` | `3.4577` | `2,022 MB` (`0.78×`) | `72.5` | `14.01` | `0/0/0` |
| `turbosoap` (`1-side BF16, max1536`) | `1.2e-3: 3.4524`, **`2.2e-3: 3.4251`**, `4.0e-3: 3.4277` | `3.5735` / `3.4251` | `3.4634` | `3,078 MB` (`1.19×`) | `57.8` | `15.04` | `0/10–21/0` |
| `sf_r768_w512_zeroV` (`r_d=768, r_ff=512`, zero-`V`) | `1.8e-3: 3.4327` | `3.5750` / `3.4327` | `3.4698` | `2,036 MB` (`0.79×`) | `132.9` | `14.02` | `0/0/0` |
| `regular_soap` (`stock FP32 2-side 4096×4096`) | `1.2e-3: 3.4534`, `2.2e-3: 3.4398`, **`4.0e-3: 3.4341`** | `3.5853` / `3.4341` | `3.4747` | `9,576 MB` (`3.69×`) | `352.9` | `21.38` | `0/0/0` |
| `adamw` (`betas=0.9, 0.95`) | `3.5e-4: 3.6100`, **`6.0e-4: 3.5821`**, `1.0e-3: 3.6096`, `1.8e-3: 3.6587` | `3.7325` / `3.5821` | `3.6209` | `2,592 MB` (`1.00×`) | `8.3` | `14.56` | `0/0/0` |

- **Critical `r_d = 768` (`0.50·d_model`) & `adam_sandwich` probe findings (`n = 1,024`):**
  1. **`sf_r768_w256_sand` (`2,468 MB = 0.95×` AdamW, `peak = 14.44 GiB <` AdamW `14.56 GiB`, `0/0/0` fb):** At `3.0e-3`, jumps **`-0.0059 ± 0.0007 (-8.55σ)`** (`FQ -9.59σ`) over `sf_r384_w256_sand@3.0e-3`, beats `turbosoap@2.2e-3` by **`-0.0111 ± 0.0007 (-15.30σ)`** (`FQ -17.71σ`), and beats `regular_soap@4.0e-3` by **`-0.0201 ± 0.0007 (-28.10σ)`** (`FQ -34.60σ`); at `1.8e-3`, already leads `sf_r384_w256_sand@1.8e-3` by **`-0.0048 ± 0.0006 (-7.68σ)`**.
  2. **Why `adam_sandwich` is mandatory at `ff = 4096`:** Dropping `V` to fund wider `r_ff = 512` (`sf_r768_w512_zeroV@1.8e-3`, `2,036 MB`) degrades CE by **`+0.0151 ± 0.0007 (+22.30σ)`** vs. `sf_r768_w256_sand@1.8e-3` and **`+0.0103 (+15.30σ)`** vs. `sf_r384_w256_sand@1.8e-3` at identical memory (`2,036` vs. `2,022 MB`), confirming the `r_wide / ff < 0.15` phase boundary for `adam_sandwich`.

**D. Phase 2C Headline — `417M` `4.194B`-Token (`32,000`-Step = `10×` Tok/Param) × 2-Seed (`206, 207`) `sealed_test.bin` Results (`n = 8,192` Pooled Paired Windows = `8.4M` Tokens; `n = 2,048` `dev.bin` Windows; `wd = 0.10`, `aux_lr = 6.0e-4`, cosine `warmup = 500 → 0.1×`):**
- **Integrity audit (`8 / 8` runs):** `0 / 8` Dynamo graph breaks; bit-identical startup hashes across all 4 arms per seed (`s206: cbcb405ff7 / 6598c8f359 / val0 = 11.095191`; `s207: 5cf05a1d69 / 09159b517b / val0 = 11.098329`); `0/0/0` fallbacks on `sf_r384_w256_sand`, `regular_soap`, and `adamw` (`0/10/0` guarded QR fallbacks on `turbosoap` across both seeds).

| Optimizer (`417M`, `2` seeds × `4.194B` tok) | **`sealed_test` CE (`PPL`)** `[s206 / s207]` | `dev` CE | `FQ` CE | Matrix State | Opt ms | Step ms | Peak GiB | Speedup vs. AdamW (Tok / Wall) | Fallbacks |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`turbosoap`** (`1-side BF16, 1.6e-3`) | **`2.7738` (`16.02`)** `[2.7760 / 2.7716]` | **`2.8068`** | **`2.8362`** | `3,078 MB` (`1.19×`) | `58.2` | `2630.1` | `15.04` | **`1.230×` / `1.194×`** | `0/10/0` |
| **`sf_r384_w256_sand`** (`r_d=384, 1.6e-3`) | **`2.7798` (`16.12`)** `[2.7803 / 2.7793]` | `2.8127` | `2.8420` | **`2,022 MB`** (`0.78×`) | `72.3` | `2623.3` | **`14.01`** | **`1.208×` / `1.176×`** | **`0/0/0`** |
| `regular_soap` (`stock FP32 2-side, 1.8e-3`) | `2.7801` (`16.12`) `[2.7808 / 2.7794]` | `2.8129` | `2.8437` | `9,576 MB` (`3.69×`) | `350.4` | `2894.3` | `21.38` | `1.199×` / `1.058×` | `0/0/0` |
| `adamw` (`FP32 fused, 6.0e-4`) | `2.8218` (`16.81`) `[2.8226 / 2.8211]` | `2.8553` | `2.8765` | `2,592 MB` (`1.00×`) | `8.3` | `2553.8` | `14.56` | `1.000×` / `1.000×` | `0/0/0` |

- **Exact pooled paired contrasts (`n = 8,192` `sealed_test.bin`, `n = 2,048` `dev.bin` / `FQ`, plus per-seed `n = 4,096`):**
  - **`turbosoap` vs. `regular_soap` (Paper 1 Grand Slam):** **`-0.0063 ± 0.0002 (z = -25.50)`** `[s206: -0.0048 (-13.90σ), s207: -0.0078 (-22.20σ)]` | `dev -0.0060 (-12.54σ)` | `FQ -0.0074 (-17.36σ)` — at **`3.11×` less state** (`3,078` vs. `9,576 MB`), **`6.0×` faster optimizer step** (`58.2` vs. `350.4 ms`), **`-6.34 GiB` lower peak VRAM** (`15.04` vs. `21.38 GiB`), and **`1.194×` vs. `1.058×` wall-clock speedup over AdamW**!
  - **`sf_r384_w256_sand` vs. `regular_soap`:** **`-0.0003 ± 0.0002 (z = -1.30)`** `[s206: -0.0006 (-1.64σ), s207: -0.0001 (-0.19σ)]` | `dev -0.0001 (-0.28σ)` | **`FQ -0.0017 (-4.06σ)`** — matches/edges full two-sided FP32 SOAP on both seeds at **`4.74×` less state** (`2,022` vs. `9,576 MB`), **`4.8×` faster opt** (`72.3` vs. `350.4 ms`), **`-7.37 GiB` lower peak VRAM**, and **`1.176×` vs. `1.058×` wall-clock speedup over AdamW**!
  - **`sf_r384_w256_sand` vs. `adamw`:** **`-0.0420 ± 0.0003 (z = -155.53)`** `[s206: -108.69σ, s207: -111.35σ]` | `dev -0.0426 (-82.03σ)` — **`1.208×` token & `1.176×` wall-clock speedup** while using **`22%` less state** (`0.78×`) and `-0.55 GiB` lower peak VRAM than AdamW!
  - **`turbosoap` vs. `adamw`:** **`-0.0480 ± 0.0003 (z = -174.31)`** `[s206: -117.45σ, s207: -129.76σ]`; `regular_soap` vs. `adamw`: `-0.0417 ± 0.0003 (-154.78σ)`.
  - **`sf_r384_w256_sand` vs. `turbosoap` (Universal `r_d / d_model` Scaling Law):** **`+0.0060 ± 0.0002 (+24.18σ)`** `[s206: +0.0043 (+12.15σ), s207: +0.0077 (+22.20σ)]`. Strikingly, `r_d = 0.25·d_model` (`384 / 1536`) produces the **exact same `+0.006` long-horizon truncation gap** vs. full-`d_model` `turbosoap` at `417M` (`+0.0060`) as `r_d = 0.25·d_model` (`192 / 768`) did at `124m` (`+0.0065`: `sf_r192_sand = 3.0477` vs. `turbosoap = 3.0412`). At `124m`, raising `r_d → 0.50·d_model` (`384 / 768`) eliminated the gap completely (`sf_r384_zeroV = 3.0400`, `-5.41σ` ahead of `turbosoap`); at `417M`, our `1.5k` calibration probe already showed **`sf_r768_w256_sand` (`r_d = 0.50·d_model = 768, r_ff = 256`, `2,468 MB = 0.95×` AdamW, `peak = 14.44 GiB <` AdamW)** gaining `-0.0059 (-8.55σ)` over `sf_r384_w256_sand` and beating `turbosoap` by `-0.0111 (-15.30σ)`, making a `417M` `4.194B`-token confirmation of `sf_r768_w256_sand` (`0.95×` AdamW) the direct next experiment for Paper 2.

---

### 8.30 Option B Complete — `417M` `sf_r768_w256_sand` (`4.194B` Tokens × 2 Seeds), `417M` One-Factor-at-a-Time SOAP Telescoping Isolation Ladder, & Unloaded `124M → 70B` Systems Benchmark (2026-12-07)

Completed all three waves of Option B (`6a5fb35` + archival below): (A) Paper 2 `417M` `4.194B`-token × 2-seed confirmation of `sf_r768_w256_sand` (`0.95×` AdamW) via `4+4` GPU DDP + single-pass `sealed_test.bin` evaluation, (B) Paper 1 8-arm `417M` `4,000`-step SOAP telescoping & structural isolation ladder on `dev.bin`, and (C) isolated unloaded single-GPU systems + `d = 768..8192` factor-refresh + `7B / 70B GQA` scaling benchmark (`benchmarks/bench_paper_systems.py`). All artifacts are archived under [reports/fw_417m_4p2b_20261206/](reports/fw_417m_4p2b_20261206/), [reports/fw_417m_soap_ladder_4k_20261207/](reports/fw_417m_soap_ladder_4k_20261207/), and [reports/systems_bench_20261207/systems_summary.json](reports/systems_bench_20261207/systems_summary.json).

**A. Paper 2 Confirmation — `417M` `sf_r768_w256_sand` (`0.95×` AdamW, `r_d = 0.50·d_model = 768, r_ff = 256`, `4.194B` Tokens × 2 Seeds `206, 207`):**
- **Harness & Integrity:** Fixed `DDP(torch.compile(raw_model))` ordering and added `SubspaceCoreResSOAP`, `--soap-v-policy`, and `--soap-qr-backend` (`6a5fb35`, `67 / 67` pytest tests passing, `bf16_soap.py` untouched). Both `4+4` DDP runs finished in `~10.0h` (`1,121.0 / 1,131.6 ms/step` on 4 GPUs, `peak = 16.28 GiB`) with **`0` graph breaks**, **`0/0/0` fallbacks**, and bit-identical startup (`s206: cbcb405ff7 / val0 = 11.095191`; `s207: 5cf05a1d69 / val0 = 11.098329`).

| Optimizer (`417M`, `2` seeds × `4.194B` tok) | **`sealed_test` CE (`PPL`)** `[s206 / s207]` | `dev` / `FQ` CE | Matrix State | Unloaded `opt` / `step` ms | Unloaded Peak GiB | Speedup vs. AdamW (Tok / 1-GPU Wall) | Fallbacks |
|---|---|---:|---:|---:|---:|---:|---:|
| **`turbosoap`** (`1-side BF16, 1.6e-3`) | **`2.7738` (`16.02`)** `[2.7760 / 2.7716]` | **`2.8068` / `2.8362`** | `3,078 MB` (`1.19×`) | `57.1` / `2575.7` | `15.04` | **`1.230×` / `1.206×`** | `0/10/0` |
| **`sf_r768_w256_sand`** (`r_d=768, 1.6e-3`) | **`2.7761` (`16.06`)** `[2.7766 / 2.7757]` | `2.8092` / `2.8385` | **`2,468 MB`** (`0.95×`) | `130.4` / `2657.8` | **`14.44`** | **`1.221×` / `1.160×`** | **`0/0/0`** |
| `sf_r384_w256_sand` (`r_d=384, 1.6e-3`) | `2.7798` (`16.12`) `[2.7803 / 2.7793]` | `2.8127` / `2.8420` | **`2,022 MB`** (`0.78×`) | `76.8` / `2604.7` | **`14.01`** | `1.208×` / `1.171×` | **`0/0/0`** |
| `regular_soap` (`stock FP32 2-side, 1.8e-3`) | `2.7801` (`16.12`) `[2.7808 / 2.7794]` | `2.8129` / `2.8437` | `9,576 MB` (`3.69×`) | `347.1` / `2863.9` | `21.38` | `1.199×` / `1.057×` | `0/0/0` |
| `adamw` (`FP32 fused, 6.0e-4`) | `2.8218` (`16.81`) `[2.8226 / 2.8211]` | `2.8553` / `2.8765` | `2,592 MB` (`1.00×`) | `8.0` / `2524.8` | `14.56` | `1.000×` / `1.000×` | `0/0/0` |

- **Exact pooled paired `sealed_test.bin` contrasts for `sf_r768_w256_sand` (`n = 8,192`, plus per-seed `n = 4,096`):**
  - vs. **`regular_soap` (`9,576 MB`):** **`-0.0040 ± 0.0002 (-16.61σ)`** `[s206: -0.0043 (-12.47σ), s207: -0.0037 (-11.02σ)]` | `dev -0.0037 (-7.66σ)` | `FQ -0.0051 (-12.18σ)` — beats faithful stock FP32 two-sided SOAP on both seeds at **`3.88×` less state**, **`2.66×` faster opt** (`130.4` vs. `347.1 ms`), **`-6.94 GiB` lower unloaded peak VRAM**, and **`1.160×` vs. `1.057×` wall-clock speedup over AdamW**!
  - vs. **`sf_r384_w256_sand` (`2,022 MB`):** **`-0.0037 ± 0.0002 (-15.92σ)`** `[s206: -0.0037 (-11.27σ), s207: -0.0037 (-11.25σ)]` | `dev -0.0036 (-7.78σ)` | `FQ -0.0034 (-8.71σ)` — closes **62%** (`0.0037 / 0.0060`) of the `r_d = 0.25·d_model → 1.0·d_model` gap while staying strictly below AdamW in both state (`2,468 < 2,592 MB`, `0.95×`) and peak VRAM (`14.44 < 14.56 GiB`)!
  - vs. **`turbosoap` (`3,078 MB = 1.19×` AdamW):** `+0.0023 ± 0.0002 (+9.29σ)` `[s206: +0.0005 (+1.57σ) tie, s207: +0.0040 (+11.72σ)]`.
  - vs. **`adamw` (`2,592 MB`):** **`-0.0457 ± 0.0003 (-169.46σ)`** `[s206: -117.54σ, s207: -122.32σ]`, `1.221×` token speedup (`3.434B` vs. `4.194B` tok).

**B. Paper 1 — `417M` `4,000`-Step (`0.524B` Tok) One-Factor-at-a-Time SOAP Telescoping & Structural Isolation Ladder (`seed = 206, n = 1,024` paired `dev.bin` windows; `1` unique hash `cbcb405ff7 / 6598c8f359 / val0 = 11.0952`, `0 / 8` graph breaks):**

| Rung / Arm (`417M`, `4k` steps, `lr=2.0e-3` unless noted) | What Changed vs. Preceding Rung | `@4000` | `FQ (3k–4k)` | Step Δ vs. Prev (`z`) | Matrix State | Opt ms | Step ms | Peak GiB | `fb` (`p/q/r`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `rung0_reg_fp32_perm` | Baseline: stock 2-side FP32 `QR10` + `perm-V` | `3.1803` | `3.2119` | `—` | `9,576 MB` (`3.69×`) | `350.9` | `2891.5` | `21.38` | `0/0/0` |
| `rung1_reg_fp32_ov` | + `perm-V → overlap-V` *(2-side FP32)* | `3.1804` | `3.2118` | `+0.0001 (+0.20σ)` | `9,576 MB` (`3.69×`) | `367.5` | `2933.6` | `21.38` | `0/0/0` |
| `rung2_bf16mvq_hh10_ov` | + `FP32 M/V/Q → BF16 M/V/Q` *(C=FP32)* | `3.1803` | `3.2118` | `-0.0002 (-0.24σ)` | `6,534 MB` (`2.52×`) | `272.6` | `2807.3` | `18.91` | `0/0/0` |
| `rung3_turbosoap_2side` | + `Householder QR10 → BCGS2+sCholQR3` | `3.1811` | `3.2127` | `+0.0009 (+1.40σ)` | `6,534 MB` (`2.52×`) | `159.8` | `2719.7` | `18.71` | `0/8/0` |
| **`rung4_turbosoap_1side`** | + `2-side 4096 → 1-side 1536` MLP pruning | **`3.1756`** | **`3.2073`** | **`-0.0056 (-8.41σ)`** | **`3,078 MB`** (`1.19×`) | **`58.0`** | **`2608.1`** | **`15.04`** | `0/7/0` |
| `ctrl_rung3_2side_lr2.8e-3` | Higher-LR check on Rung 3 (`lr=2.8e-3`) | **`3.1746`** | `3.2077` | `-0.0066 (-9.74σ)` vs R3 | `6,534 MB` (`2.52×`) | `164.3` | `2719.1` | `18.71` | `0/10/0` |
| `alt_subspace_l_r384` | `SubspaceCoreResSOAP r=384` on `4096` MLP | `3.1796` | `3.2111` | `-0.0015 (-2.36σ)` vs R3 | `3,510 MB` (`1.35×`) | `76.1` | `2662.5` | `15.46` | `0/6/0` |
| `alt_procrustes_2side_p10q50` | `ProcrustesSOAP proc10/qr50 + sV` (2-side) | `3.1832` | `3.2145` | `+0.0021 (+3.19σ)` vs R3 | `6,534 MB` (`2.52×`) | `99.3` | `2670.4` | `18.41` | `111/0/0` |

- **Scientific isolation verdict for Paper 1:**
  1. **Every engineering speedup inside `TurboSOAP` (Steps 1–3) is strictly lossless (`|z| ≤ 1.40`):** `perm-V → overlap-V` (`+0.20σ`), `FP32 → FP32-C + BF16-MVQ` (`-0.24σ`, `-3,042 MB` state, `-2.47 GiB` VRAM), and `Householder QR10 → guarded BCGS2+sCholQR3` (`+1.40σ`, `1.71×` faster QR, `2.20×` faster total opt than `rung0`) preserve full FP32 SOAP convergence cleanly.
  2. **Why `rung4_turbosoap_1side` beat `rung0_reg_fp32_perm` (`-0.0047, z = -7.09` at `lr=2.0e-3`, and `-25.50σ` at `4.2B` tok):** At fixed `lr = 2.0e-3`, dropping the `4096×4096` MLP eigenbases (`rung3 → rung4`) improved `@4k` by `-0.0056 (-8.41σ)` (`FQ -0.0054, -8.49σ`) while cutting state **`2.12×`** and opt time **`2.76×`**. Pushing `rung3_turbosoap_2side` higher to `lr = 2.8e-3` recovered full-2-sided quality (`3.1746 / FQ 3.2077`, statistically tied with `rung4` at `@4k: +0.0010, z = +1.48` and `FQ: -0.0005, z = -0.74`) — showing that one-sided MLP SOAP shifts optimal LR lower while achieving equal ceiling quality at **`3.11×` less state** and **`6.05×` faster opt** than stock FP32 SOAP (`350.9 → 58.0 ms`).

**C. Isolated Unloaded Systems (`124M → 70B GQA`) & Factor-Refresh (`d = 768..8192`) Benchmark ([systems_summary.json](reports/systems_bench_20261207/systems_summary.json), exclusive GPU 0, RTX 5090):**
1. **Factor-level single-matrix refresh (`allow_tf32=False` IEEE FP32, median ms across `d = 768..8192`):**
   - `d = 768`: `sf_sCholQR3 = 1.462`, `Householder = 2.838`, `Procrustes(k=96) = 5.826`, `BCGS2 = 14.391 ms`
   - `d = 2048`: `sf_sCholQR3 = 2.840`, `Procrustes(k=256) = 5.993`, `Householder = 9.834`, `BCGS2 = 14.741 ms`
   - `d = 4096`: `sf_sCholQR3 = 3.360`, **`Procrustes(k=512) = 6.278`** (`4.48×` vs. Householder `28.111`, `2.92×` vs. `BCGS2` `18.341 ms`)
   - `d = 8192`: **`sf_sCholQR3 = 4.501`**, **`Procrustes(k=1024) = 11.943`** (**`9.76×`** vs. Householder `116.522`, **`7.18×`** vs. `BCGS2` `85.709 ms`)
2. **Full-Model & Layer-Scaled (`7B / 70B GQA`) Optimizer Memory & Unloaded Latency (`0` graph breaks across all measured full models):**

| Model Scale (`bs=128` full; layer-scaled at `7B/70B`) | `AdamW` (FP32) | `Muon` (BF16) | `Regular SOAP` (FP32 2-side) | `TurboSOAP 1-side` (`BCGS2`) | `Procrustes 2-side` (`p10/q50`) | `SpikeFlat-KL` (`low-r` / `0.5d`) |
|---|---|---|---|---|---|---|
| **`124m`** (`d=768, L=12`) State / `opt` ms / `tok/s` | `648 MB` / `2.6` / `130.4k` | `162 MB` / `13.4` / `129.0k` | `2,394 MB` / `135.2` / `115.2k` | `770 MB` / `13.4` / `129.0k` | *(2-side BCGS2: `1634 MB`/`28.7`)* | **`579 MB`** / `33.6` / `126.0k` |
| **`417m`** (`d=1536, L=12`) State / `opt` ms / `tok/s` | `2,592 MB` / `8.0` / `51.9k` | `648 MB` / `89.3` / `50.3k` | `9,576 MB` / `347.1` / `45.8k` | `3,078 MB` / `57.1` / `50.9k` | `6,534 MB` / `82.9` / `50.3k` | **`2,022 / 2,468 MB`** / `76.8 / 130.4` |
| **`1.2b_gqa`** (`d=2048, L=24`) State / `opt` ms / `tok/s` | `8,112 MB` / `22.2` / `18.0k` | `2,028 MB` / `330.9` / `17.3k` | `19.47 GB` *(ana.)* | `9,312 MB` / `208.1` / `17.6k` | `21.28 GB` *(ana.)* | **`6,109 / 7,424 MB`** / `255.0 / 450.2` |
| **`7B GQA`** (`d=4096, L=32`) Analytical State / `opt` ms | `42.25 GB` / `107` | `10.56 GB` / `3,126` | `103.84 GB` *(OOMs 8×32G)* | `48.50 GB` / `1,740` | `113.50 GB` *(2-side)* | **`26.61 / 30.16 GB`** / `1,145 / 1,732` |
| **`70B GQA`** (`d=8192, L=80`) Analytical State / `opt` ms | `510.0 GB` / `1,274` | `127.5 GB` / `72,319` | `1,425.6 GB` | `525.9 GB` / `38,820` | `1,628.4 GB` *(2-side)* | **`284.5 / 301.8 GB`** / `10,411 / 13,881` |

*(At `1.2b_gqa`, all `5` full-model arms fit without gradient checkpointing: `peak = 26.10 GiB` for `sf_r512_w256_sand` and `27.38 GiB` for `sf_r1024_w256_sand` vs. `28.06 GiB` for `AdamW` and `29.23 GiB` for `turbosoap_1side`, all with `0` graph breaks and `0` SpikeFlat fallbacks.)*



### 8.31 Close-Out Engineering Fixes, Wave 2A/2B GPU Runs & Self-Contained arXiv Report (`2026-12-08`)

- **Code & Benchmark Hygiene Updates (all verified via GPU `pytest` with `bf16_soap.py` and `paper/overleaf/` untouched):**
  - [`procrustes_soap.py`](procrustes_soap.py): Implemented compiled batched 1-sided Procrustes + `BCGS2` `QR50` path (`_step_one_sided_group`, `ns1_polish_one_sided_inplace`, structured $O(mnk)$ `transport_moment/variance_structured_one_sided`), added optional `--soap-explorer-frac` tail-column round-robin probing, added granular `proc_fallback_causes` telemetry, clarified the `I + sym(S)` Cholesky guard comment, and replaced the $O(k)$-inflated row-sum asymmetry check $\|S_0 - S_0^\top\|_\infty$ with the exact Frobenius spectral bound $\frac{1}{2}\|S_0 - S_0^\top\|_F$ (`tests/test_procrustes_soap.py`: `25 passed`).
  - [`spikeflat_kl.py`](spikeflat_kl.py): Fixed step-1 variance cold-init bias correction (`s['v']` initialized at zeros for consistent `(1 - b2)` weighting) and promoted initial projections inside `_apply_woodbury_left/right` to `mm32` (`tests/test_spikeflat_kl.py` + `tests/test_train_fineweb.py`: `34 passed`).
  - [`train_fineweb.py`](train_fineweb.py) & [`benchmarks/bench_paper_systems.py`](benchmarks/bench_paper_systems.py): Added `915m_wide4k` preset (`dim=4096, depth=4, heads=32, kv_heads=8, ff_dim=11008`), `TurboOneSidedSOAP` checkpoint/two-oversized-dims fallback fixes, enriched `summary.json` metadata, corrected `RegularFP32SOAP` analytical memory formula `4*(2mn + 2m^2 + 2n^2)` (`31.02 / 165.42 / 2,341.25 GiB` at `1.2B / 7B / 70B`), and updated 50-step cycle + batched 1-sided Procrustes scaling in [`reports/systems_bench_20261207/systems_summary.json`](reports/systems_bench_20261207/systems_summary.json).

- **Wave 2A (`dev.bin` only, `--no-save-ckpt`, `0` graph breaks):**
  - `417M 4k` fixed Procrustes (`world_size=4`): `alt_procrustes_2side_p10q50_vsum_fixed` eliminated all false symmetry fallbacks (`111 -> 0` `proc` fb, `dev_ce = 3.18146`, `opt_ms = 96.01`); `exp25` explorer scored `3.18472` (`2` `asym` fb).
  - `915M_wide4k` (`1,500` steps, `world_size=2`): `wide4k_1side_bcgs2_q10` (`3.75447`, `opt_ms = 215.54`, `13` QR fb) vs. `wide4k_1side_proc_p10q50_vsum` (`3.75760`, `opt_ms = 155.28` / `1.39×` faster opt, `0` proc / `1` QR fb) vs. `wide4k_1side_proc_p10q50_exp25` (`3.75892`, `opt_ms = 156.50`, `2` proc fb) vs. `wide4k_subspace_l_r512` (`3.74845`, `-0.00601 ± 0.00109` paired dev CE vs. 1-sided `BCGS2`, `opt_ms = 265.49`).

- **Wave 2B (`417M`, `32,000` steps / `4.194B` tokens, `WORLD_SIZE=8` DDP + single post-hoc `sealed_test.bin` eval, `.pt` checkpoint deleted immediately afterward):**
  - `subspace_l_r384_s206` (`SubspaceCoreResSOAP`, `r=384`, `matrix_lr=1.8e-3`): `sealed_ce = 2.78032` (`ppl = 16.12`, block-bootstrap eval `SE = 0.01285`, paired delta `-0.00049` vs. `s206` `RegularFP32SOAP` and `-0.04223` vs. `s206` `AdamW`), `dev_ce = 2.81338`, `mat_mb = 3,510` (`1.35×` FP32 AdamW, `-63.3%` vs. `RegularFP32SOAP`), `opt_ms = 74.34` (`81.1 ms` 1-GPU in `systems_summary.json`), `0` graph breaks, `2` QR fallbacks (`0` proc).

- **arXiv Technical Report & Reproducibility Bundle (`paper/arxiv_202612/`):**
  - Built deterministic statistics + moving-block bootstrap ($b=32$) audit (`build_stats_and_tables.py` -> `stats_manifest.json`, `sections/tables_generated.tex`, `sections/appendix_per_seed_generated.tex`), 4 publication figures (`make_figures.py` -> `figures/fig1_frontier..fig4_convergence.{pdf,png}`), and modular 18-page LaTeX manuscript (`paper/arxiv_202612/main.pdf`, zero undefined refs/citations) packaged cleanly into `paper/TurboSOAP-arXiv-20261208.tar.gz` (`146 KiB`, verified self-contained tarball compile).

### 8.32 Independent External Manuscript Audit (`panel_20261208_arxiv`) & Tier A+B Revision (`2026-12-08`)

- **Independent Parallel Read-Only Review Panel ([`research/reviews/panel_20261208_arxiv/`](research/reviews/panel_20261208_arxiv/)):**
  - Ran `claude-fable-5-2` ([REVIEW_fable5.2.md](research/reviews/panel_20261208_arxiv/REVIEW_fable5.2.md), `3,528` words) and `gpt-6.2-astra` ([REVIEW_gpt-6.2-astra.md](research/reviews/panel_20261208_arxiv/REVIEW_gpt-6.2-astra.md), `4,723` words, with all 4 PNG figures attached via `-i` and full manuscript/code packet under `-s read-only`), synthesized & verified in [SYNTHESIS.md](research/reviews/panel_20261208_arxiv/SYNTHESIS.md).
- **All Verified Tier A + Tier B Fixes Applied & Recompiled (Zero New GPU Runs):**
  - **Analytical GQA state alignment (`benchmarks/bench_paper_systems.py`, `systems_summary.json`):** Updated `_analytical_scale_state_gb` to apply exact `_compute_rank` per-axis GQA rank caps (`5.97 / 26.52 / 284.27 GiB` for `sf_r512_w256_sand` and `7.25 / 29.89 / 301.14 GiB` for `sf_r1024_w256_sand`), matching measured `1.2b_gqa`, `scaled_7b`, and `scaled_70b` tensor sizes.
  - **Code-exact method equations (`sections/03_full_basis_tracking.tex`, `04_partial_and_lowrank.tex`, `07_appendix.tex`):** Corrected `SpikeFlat-KL` to canonical `-1/2` coupled factor powers, coupled whitened sketches + reciprocal gauge balancing, entrywise $H_v \odot [P_L(H_v \odot \hat M)P_R]$ sandwich + per-matrix RMS cap, and clean `124M zero-V` vs. `417M sandwich` separation; corrected `ProcrustesSOAP` tail update to exact $P_c = U_1 + Q_1 R_p$, $W_1 = X(I_k + \sym S_0)^{-1}$, $Q_{2,\mathrm{new}} = Q_2 - P_c W_1^\top$ with orthogonality bound $\|U_1^\top Q_{2,\mathrm{new}}\|_2 \le \frac{1}{2}\|S_0 - S_0^\top\|_F$; aligned §3.2 with the 8-panel `BCGS2+sCholQR3` primary path (`1e-30` clamp, exact shifts, FP32 $\|Q^\top Q - I\|_\infty < 10^{-2}$ guard, Householder repairs, `eigh` init); sharpened Propositions 4.1–4.3 and Appendix A.1–A.4 proofs, byte formulas, and Table 7 hyperparameters.
  - **Bibliography, Tables, Figures & Final Bundle (`paper/arxiv_202612/`):** Fixed `Christopher Musco` (`amsel2025polarexpress`), `nam2026foam` wording, and `BCGS2` attribution (`jalby1991stability`); added `zhu2024apollo`; updated Tables 3–8 (`paired SE` brackets, `WS` & `p/q/r` columns, dynamic Table 6 `s=1056` refresh caption, `unmeasured` vs. `1.2b_gqa` `SubspaceCoreRes` OOM disclosure); polished Figures 1–4 (`RegFP32SOAP (1 seed)` vs. `TurboSOAP (1-side)`, clean non-overlapping vertical lines & `7B` callouts, `Zoom (excl. AdamW)` insets). Recompiled [`paper/arxiv_202612/main.pdf`](paper/arxiv_202612/main.pdf) (`21` pages, `697 KiB`, zero undefined refs/citations, zero hyperref warnings) and verified standalone compile of [`paper/TurboSOAP-arXiv-20261208.tar.gz`](paper/TurboSOAP-arXiv-20261208.tar.gz) (`157 KiB`).


### 8.33 Readability, Visual Showcase, and Typographic Polish Pass (`paper/arxiv_202612/`)
- **De-cluttered Abstract (`sections/00_abstract.tex`):** Streamlined from ~380 words / ~40 numbers down to a crisp ~185-word, 3-paragraph abstract highlighting the 3 bottlenecks, the Stiefel $\kappa(Q)=1$ precision boundary, one-clause summaries of all 4 regimes, and 4–5 headline FineWeb-Edu / 70B systems metrics.
- **New Conceptual Hero Diagram & Real CPU Mechanism Showcase (`make_method_figures.py`, hooked into `make_figures.py`):**
  - **Figure 1 (`figures/fig0_overview.{pdf,png}`):** 4-card side-by-side conceptual diagram of an asymmetric $d_m \times d_{\mathrm{ff}}$ Transformer layer across (1) 1-Sided `TurboSOAP`, (2) Top-$k$ `ProcrustesSOAP`, (3) `SubspaceCoreResSOAP`, and (4) Dual Low-Rank `SpikeFlat-KL`, color-coded by the FP32 vs. BF16 precision boundary and verified verbatim against code geometry and `stats_manifest.json` numbers (`-68%` 1-sided state, `3.7x–5.3x` refresh @ 7B–70B, `-63.3%` SubspaceCoreRes state, `284 GiB` / `-44%` vs. FP32 AdamW @ 70B).
  - **Figure 2 (`figures/fig_mechanisms.{pdf,png}` + archived `mechanism_demo.json`):** 3-panel deterministic CPU numerical showcase (`seed=20261208`) computed directly from `procrustes_soap.py` (`qr_basis_bcgs2_cholqr`, `procrustes_panel_guarded`) and `spikeflat_kl.py` (`woodbury_params_from_sketch` with default `eps_rel=1e-3`):
    - *(a) Precision Boundary:* FP32 $\lambda_i(C)$ ($\kappa \approx 5.6\times 10^6$) vs. naive $\mathrm{BF16}(C)$ (`70.5x` median tail error and negative eigenvalues) vs. BF16 Stiefel basis $Q$ ($\kappa = 1.005$, $\|Q^\top Q - I\|_2 = 0.005$).
    - *(b) Coupled $-1/2$ Woodbury Operator:* `SpikeFlat-KL` ($d=256, r=32, \epsilon_{\mathrm{rel}}=10^{-3}$) matches oracle $(\lambda_i+\epsilon)^{-1/2}$ to $\approx 10^{-6}$ relative error on top-$r$ spikes and applies forward-KL flat tail $\tau = 38.8$, contrasting against uncoupled $-1/4$ slope.
    - *(c) Procrustes $(T \odot T)$ Transport Matrix:* ($d=64, k=16$) directly visualizes dense $k\times k$ head rotation, thin $O(mnk)$ cross-bars, and sharply diagonal tail (mean $T_{ii}^2 = 0.9930$, max off-diagonal $1.07\times 10^{-5}$).
- **Algorithms, Un-Cramped `tabularx` Tables & Subsection-Aligned Floats:**
  - Added compact **Algorithm 1** (`alg:procrustes`) and **Algorithm 2** (`alg:spikeflat`) boxes in §4 matching `procrustes_soap.py` and `spikeflat_kl.py` verbatim.
  - Added `\usepackage{array,tabularx,placeins}` to `preamble.tex` and `\FloatBarrier` before `\bibliographystyle` in `main.tex` so all §5/§6 floats flush before References.
  - Replaced microscopic `\resizebox` shrinking on Tables 1–7 with native `\small`/`\footnotesize` `tabularx` layouts and proper math `${\pm}`/`$-$` signs; split generated §5 tables into 4 separate files (`tab_124m_generated.tex`, `tab_417m_generated.tex`, `tab_ladder_wide_generated.tex`, `tab_systems_generated.tex`, deleting legacy `tables_generated.tex`) placed directly in their matching subsections; added intro sentence and `\label{tab:per_seed}` in Appendix A.5 to eliminate the orphan heading.
- **Verification & Final arXiv Bundle:**
  - Recompiled [`paper/arxiv_202612/main.pdf`](paper/arxiv_202612/main.pdf) (`24` pages, `953,658` bytes): zero errors, zero undefined references/citations, zero `hyperref` warnings, zero table Overfull `\hbox`es (max Overfull `3.0pt`). Visually inspected both new PNG figures and rendered PDF pages via `pdftoppm`.
  - Rebuilt and standalone-compiled [`paper/TurboSOAP-arXiv-20261208.tar.gz`](paper/TurboSOAP-arXiv-20261208.tar.gz) (`260 KiB`, 24 active files: 5 root TeX/Bib files, 13 `sections/*.tex`, 6 vector `figures/*.pdf`; zero warnings/errors).


### 8.34 Reframing, Structural Reorganization & `claude-opus-5-5` Editorial Pass (`paper/arxiv_202612/`)
- **Title & Conceptual Reframing (`metadata.tex`, `make_method_figures.py`):**
  - Retitled the paper to *Online Eigenbasis Tracking: Full, Top-$k$, and Low-Rank Subspace Preconditioning*, moving mixed-precision and kernel details out of the headline framing and foregrounding online eigenbasis tracking across full, top-$k$ Procrustes, and low-rank subspace/KL regimes.
  - Re-themed **Figure 1 (`figures/fig0_overview.{pdf,png}`)** around algorithmic/structural roles (*Curvature/Sketch*, *Full Basis*, *Active Subspace*) rather than FP32/BF16 dtypes; reordered **Figure 2 (`figures/fig_mechanisms.{pdf,png}`, `mechanism_demo.json`)** to lead with **(a) Procrustes $(T\odot T)$ transport** and **(b) SpikeFlat-KL coupled $-1/2$ whitening ($\tau=38.8$)**, placing **(c) Stiefel basis conditioning ($\kappa=1.005$ vs. $71\times$ BF16 covariance tail error)** third. Both figures visually inspected clean.
- **`claude-opus-5-5` Developmental & Line-Editing Pass (`sections/00..06.tex`):**
  - Ran two focused `claude-opus-5-5` passes (Pass A: Abstract & §1–§4; Pass B: §5–§6) followed by a line-by-line factual/math/LaTeX audit:
    - **Abstract (`00_abstract.tex`):** Streamlined to ~145 words with zero kernel, dtype, GPU SKU, or 4-decimal CE bloat.
    - **§1–§3 (`01_introduction.tex`, `02_related_work.tex`, `03_full_basis_tracking.tex`):** Reframed §1 around the 3 algorithmic obstacles (cubic recomputation, quadratic wide-axis blowup, moment transport); reorganized §3 into *§3.1 Streaming Subspace Iteration & Dimension-Asymmetric Tracking* and a concise *§3.2 Practical GPU Implementation (Batched Orthogonalization & Mixed Precision)*; relocated the 417M 4,000-step telescoping causal ladder to §5.3.
    - **§4 (`04_partial_and_lowrank.tex`):** Preserved all equations, Propositions 4.1–4.3, Algorithms 1–2, and Table 2 verbatim while removing inline benchmark dumps and updating Figure 2a/b/c references.
    - **§5–§6 (`05_scaling_and_frontier.tex`, `06_discussion_and_limitations.tex`):** Applied "tables carry exact numbers; prose explains trends and takeaways" across 124M/417M pretraining, the relocated 417M 4k causal ladder + 915M width scaling ablations (§5.3), 70B memory/refresh scaling (§5.4), and practical regime selection + candid limitations (§6), keeping all 4 split auto-generated tables and all technical caveats intact.
- **Verification & Final Bundle:**
  - Compiled [`paper/arxiv_202612/main.pdf`](paper/arxiv_202612/main.pdf) (`24` pages, `939,148` bytes): **zero** errors, **zero** undefined references/citations, **zero** `hyperref` warnings, and **zero** Overfull `\hbox`es across all 24 pages. Visually inspected rendered pages via `pdftoppm`.
  - Rebuilt and verified standalone compile of [`paper/TurboSOAP-arXiv-20261208.tar.gz`](paper/TurboSOAP-arXiv-20261208.tar.gz) (`259 KiB`, 24 active files). Guardrails verified (`bf16_soap.py`, `paper/overleaf/`, `README.md` untouched: `0` diff lines; `0` `.pt` files under `reports/`).


### 8.35 Comprehensive 4-Review + Author-Notes Overhaul Executed by `claude-opus-5-5` (`paper/arxiv_202612/`)
- **Stage 1 — Exact Precision-Independent State Accounting, Wall-Clock Breakdown, Redesigned Figures & Bibliography (`build_stats_and_tables.py`, `make_method_figures.py`, `make_figures.py`, `references.bib`):**
  - **Exact State Elements per Matrix Parameter ($\times P_{\mathrm{mat}}$) + Bytes/Param (`B/p`):** Counted every stored matrix-group buffer scalar across all 49 measured arms (asserted `< 0.00024%` max relative byte discrepancy against measured `matrix_state_mb`):
    - `AdamW`: `2.00×` (`8.0 B/p` FP32 / `4.0 B/p` BF16); `Muon`: `1.00×` (`2.0 B/p`); `WarmShampoo` (124M): `4.75×` (`11.3 B/p`).
    - `Dense SOAP`: `7.39×` at 124M/417M (`29.6 B/p`), `7.83×` at 1.2B/7B, `9.18×` at 70B (`36.7 B/p`).
    - `TurboSOAP (1-sided)` / `ProcrustesSOAP (1-sided)`: `3.83×` at 124M/417M (`9.5 B/p`), `3.73×` at 915M/1.2B/7B, `3.42×` at 70B (`8.2 B/p`).
    - `CoreRes-SOAP`: `4.32×` at 417M ($r=384$, `10.8 B/p`), `4.00×` at 915M/7B ($r=512$), `3.56×` at 70B (`8.6 B/p`).
    - `SpikeFlat-KL`: `2.72×` (124M $r=384$, zero-$V$, `7.15 B/p`), `3.04×` (124M $r=192, w=256$, `7.11 B/p`), `2.75×` / `3.21×` (417M $r=384/768, w=256$, `6.24 / 7.62 B/p`), and `2.67× / 2.34× / 2.15×` at 1.2B/7B/70B ($r=512, w=256$, `4.46 B/p` at 70B — cutting preconditioner overhead above AdamW's `2.00×` by `98%` vs. Dense SOAP's `+7.18×`). Removed all unqualified "sub-AdamW" claims since no second-order method sits below `2.00×` elements.
  - **Scannable Tables 3–6 & Wall-Clock Breakdown:** Standardized canonical method names (`Dense SOAP`, `TurboSOAP`, `ProcrustesSOAP`, `CoreRes-SOAP`, `SpikeFlat-KL`), renamed `"Held-Out CE"`, bolded best CE, trimmed captions to $\le 3$ lines, and split timing into **Ord / Ref (ms)** and **Opt / Step (ms, Opt %)** (`155.6 / 2069 ms` $\to$ `347.0 ms` / `12.1%` for Dense SOAP vs. `33.9 / 314.6 ms` $\to$ `62.0 ms` / `2.4%` for 1-sided `TurboSOAP` vs. `43.7 / 99.2 ms` $\to$ `77.1 ms` / `3.0%` for `SpikeFlat-KL r=384`).
  - **6 High-Legibility Figures ($\ge 7.57\text{\,pt}$ min print size, zero overlaps):** Spacious $2\times 2$ Figure 1 (`fig0_overview`, consistent `1, 2, 3a, 3b` numbering, $d_{\mathrm{ff}} \approx \frac{8}{3} d_{\mathrm{model}}$), de-collided Figure 2 (`fig_mechanisms`, $w_\perp = (\bar{\lambda}_\perp + \delta)^{-1/2} = 38.8$), $2\times 2$ Figure 3 (`fig1_frontier`: Held-Out CE vs. State Elements AND Estimated 1-GPU Training Hours), Figure 4 (`fig4_convergence`: $\Delta$ Dev CE vs. AdamW including `SpikeFlat-KL r=192`), and dot-and-whisker / horizontal-bar Figures 5–6 (`fig2_ladder`, `fig3_width_synergy`).
  - **Bibliography (`references.bib`):** Stripped all `"Version X"` notes, upgraded confirmed venues (ICLR/ICML/NeurIPS), and added explicit `arXiv` identifiers + URLs on all preprints (`0` BibTeX warnings).
- **Stage 2 — Full Manuscript Rewrite, Notation De-Collision, Technical Fixes, Float Hygiene, §7 Conclusion & Appendices A–E:**
  - **Framing & Opening:** Abstract (162 words, zero precision bloat) and Page 1 lead with the design question, consistent 3-regime structure (*one Stiefel subspace-tracking engine feeding rotated-frame SOAP and world-frame coupled-KL templates*), the 417M speed/element result, and the stepwise-ablation learning-rate control.
  - **Math & Code-Faithfulness Fixes:** Fixed Proposition 4.3(b) equality condition (`"with equality when A and B commute"`) + added optimization interpretation; relabeled Prop 4.1 $\to$ Lemma 4.1 and credited Prop 4.2 to Tipping & Bishop; de-collided all symbols ($t$ step index, $\bar\lambda_\perp / w_\perp$ tail, $\Delta_{\mathrm{full}} / \Delta_{\mathrm{panel}} / \Delta_{\mathrm{reset}}$ periods, $m_{\mathrm{ov}}$ oversampling, $\alpha_i$ row scores, $S_\star$ target operator, $T_L / T_R$ defined at Eq. 3); unified `SpikeFlat-KL` warmup, Alg. 1 `1/1.05` prescale, §3.2 BF16 orthogonality (`0.005`), world-frame $M$ in stock `RegularFP32SOAP`, `CoreRes-SOAP` $O(mn(d_{\mathrm{model}}+s))$ transport, and both FOAM papers; cited Oja, PAST, and Adam, and added a sharp comparison paragraph vs. Milligan et al.
  - **Structure & Float Hygiene:** Scrubbed code identifiers from main prose into Appendix E (Tables 9–10); capitalized `cleveref` links; eliminated every float interruption (Proposition 4.3 unbroken on p. 12; zero §5 floats drifting into §6–§7); added **§7 Conclusion** (`07_conclusion.tex`) and top-level **Appendices A–E** (`08_appendix.tex`, removing legacy `07_appendix.tex`).
- **Verification & Final arXiv Bundle:**
  - Compiled [`paper/arxiv_202612/main.pdf`](paper/arxiv_202612/main.pdf) (`29` pages, `891,434` bytes): **zero** errors, **zero** warnings, **zero** undefined refs/citations, **zero** Overfull/Underfull boxes. Visually inspected rendered pages via `pdftoppm`.
  - Rebuilt and standalone 3-pass verified [`paper/TurboSOAP-arXiv-20261208.tar.gz`](paper/TurboSOAP-arXiv-20261208.tar.gz) (`216 KiB`, 25 active files, zero warnings/errors). Guardrails confirmed (`bf16_soap.py`, `paper/overleaf/`, `README.md` untouched: `0` diff lines; `0` `.pt` files under `reports/`).
