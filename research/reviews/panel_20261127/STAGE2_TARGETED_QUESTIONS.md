# Stage 2: Targeted Technical Audit & Questions on §8.8 Optimizations and Next Phase

> **Prerequisite:** Only read this document **after** locking in your unanchored Stage 1 review from [`STAGE1_FRESH_REVIEW.md`](STAGE1_FRESH_REVIEW.md). Do not retroactively revise Stage 1 — instead, explicitly compare your Stage 1 conclusions against what is revealed below.

---

## New Material Revealed for Stage 2

Please now read:
1. [`OPTIMIZATION_AND_TRACKING_AUDIT_20261125.md`](../../../OPTIMIZATION_AND_TRACKING_AUDIT_20261125.md) **`### 8.8`** (lines 844–end).
2. [`snapshots/bench_optimized_proc.py`](snapshots/bench_optimized_proc.py) and its raw output [`snapshots/bench_optimized_proc.json`](snapshots/bench_optimized_proc.json).
3. [`snapshots/profile_proc_ops.py`](snapshots/profile_proc_ops.py) (per-op micro-profile revealing the `~75–80 µs/kernel` CPU launch-latency floor without CUDA graphs).
4. [`snapshots/bench_cudagraph_and_tf32z1.py`](snapshots/bench_cudagraph_and_tf32z1.py) (queued follow-up script, not yet run due to shared GPU cluster occupancy).

### Summary of §8.8 Implementations & Measurements (RTX 5090, FP32 `C`, BF16 `M/V/Q`, `k = n/8`)

- **Solver tightening (`sCholQR2 + QDWH4`):** Dropped from `sCholQR3 + QDWH6` to 2-pass shifted CholQR (`s1 = max(1e-5, 2.5e-7*sqrt(n)*k)`, then `0.0`) + 4-step Cholesky-QDWH (`L0 = 1e-4`), using `upper=False` Cholesky + batched `2× solve_triangular`, single-matmul `sym_s = 0.5*(s0 + s0.T)`, zero redundant `.contiguous()` copies, and deferred `info == 0` guard at the end of the panel. Passed **`0 / 2,560`** real-snapshot refreshes (`d = 256..2048`), `max |Δr_C| = 0.0003`, `ph40_full = 0.0047–0.0048`.
- **Exact $O(mnk)$ doubly-stochastic `V` transport (`transport_v_structured_opt`, `0.5 n³` vs. `6 n³` dense):**
  - Uses the algebraic identity $T_{21} = -W_1(M_{\text{ov}}^\top + R_p^\top) = -X R_p^\top \implies \|T_{21, j,:}\|_2^2 = \|X_{j,:}\|_2^2$.
  - Sets $P_{11} = (M_{\text{ov}}^\top)^{\odot 2}$, $P_{12} = (X^\top)^{\odot 2}$, $P_{21} = (X R_p^\top)^{\odot 2}$, and tail diagonal $\tilde{P}_{22} = \mathrm{diag}((1 - \|X_{j,:}\|_2^2)_+)$ (computed from FP32 `x_f`). Both row sums and column sums equal `1.0`.
  - Parity on synthetic heavy-tailed $V$ (`b=4, 512×256`, mild `0.15/sqrt(n)` drift): `head_rel = 0.0067`, `full_rel = 0.0567`, `ones_max_err = 0.0156`, energy ratio `1.00004×` (vs. dense `0.99959×`). Adds only `+3.0 ms` across all 48 layers of 109M (`48.63 → 51.64 ms`) and `+3.5 ms` at `n = 8192` (`29.72 → 33.24 ms`).
- **Full-width `sCholQR3` drop-in for `qr_basis`:** Passed `0/160` on `d = 256, 512, 1024`, `3/160` on `d = 2048` (`max |Δr_C| ≤ 3e-5`). Cut 109M `QR50` event from `604.40 → 320.60 ms` (`1.89×`) and MoE `n = 512–1024` by `6.0–12.7×`, but was slower than Householder QR at `b = 1, n = 8192` (`302.1` vs `261.6 ms`).
- **Key timings (full refresh event = L/R basis + `M` + `V`):**
  - `b=1, n=512..8192`: `opt+sV` = `7.92 / 8.59 / 9.36 / 10.94 / 33.24 ms` vs `old+dV` `10.57 / 12.02 / 13.92 / 18.49 / 64.77 ms` vs `QR+dV` `3.28 / 7.75 / 20.20 / 61.42 / 261.58 ms` vs `warm` (no `V`) `1.70 / 1.80 / 1.89 / 14.16 / 92.34 ms`.
  - **109M TOTAL (`4×b=12`):** `QR+dV = 604.40 ms`, `sCQR3+dV = 320.60 ms`, `warm = 53.42 ms`, `old+dV = 72.97 ms`, **`opt+sV = 51.64 ms`** (`opt+noV = 48.63 ms`).
  - **MoE:** `n=512 b=64`: `9.67 ms` (`21.5×` vs QR); `n=1024 b=128`: `22.03 ms` (`46.9×` vs QR, `1.64×` vs `warm`); `n=2048 b=64`: `57.77 ms` (`22.8×` vs QR, `2.12×` vs `warm`).
- **Ordinary step & micro-profile surprises:**
  - On 109M ordinary steps, `emulate_precision_casts=True` vs `False` tied (`9.39 ms` vs `9.39 ms`). Replacing BF16 `mm32(gb, gb.T)` + separate EMA with single-GEMM FP32/TF32 `baddbmm(cl, g, g.T)` was **slower** (`10.80 ms` vs `9.39 ms`) because RTX 5090 BF16 Tensor Cores (`~400 TFLOPS`) beat TF32 (`~200 TFLOPS`) by more than the saved HBM round-trip.
  - Per-op profiling (`profile_proc_ops.py`) showed a `~75–80 µs/kernel` CPU launch floor without CUDA graphs (explaining the `~7.5 ms` floor at `b=1, n=512`), `QDWH4 = 3.89 ms` vs 10-step pure-GEMM polar `1.67 ms` at `b=12, k=384`, and `z1 = C @ Q1` IEEE FP32 `2.23 ms` vs TF32 `1.05 ms`.

---

## Targeted Questions for Stage 2

Please answer the following directly and adversarially (skip model-width / batch-size scaling predictions — we will measure those empirically later).

### 0. Reconciliation with Stage 1
- Which of your Stage 1 ideas beat, complement, or contradict our §8.8 designs?
- Did anything in §8.8 or `snapshots/bench_optimized_proc.py` change your Stage 1 view?

### 1. Exact $O(mnk)$ Doubly-Stochastic `V` Transport & Why `vtrans` Beat FP32 Gold
- **Code & math audit:** Check [`transport_v_structured_opt`](snapshots/bench_optimized_proc.py#L175-L211) and the $T_{21} = -X R_p^\top$ derivation. Is the identity exact, and how does lumping off-diagonal $P_{22} = (I - W_1 X^\top)^{\odot 2}$ mass onto $\mathrm{diag}((1 - \|X_{j,:}\|_2^2)_+)$ behave under **real training head/tail boundary crossings** (where up to `14` columns swap across the head boundary per refresh at `d = 2048`)? Could keeping tail variance *less* blurred actually differ systematically from dense `V` transport (better or worse)?
- **Alignment vs. variance diffusion:** In `§8.7`, `fp32C_qr10_vtrans` beat full FP32 eager `ResearchSOAP QR10` on both seeds, and `SOAPLiveMonitor` showed both lower post-refresh `step_p999` (`0.483 → 0.465`) and lower `v_contrast` (`5388 → 4412` s204; `4376 → 3395` s205). How should we cleanly separate:
  - (a) true variance alignment across basis rotations, vs.
  - (b) implicit variance smoothing / diffusion that might over-flatten $V$ at higher $\beta_2$ (`0.99`, `0.999`) or longer runs?
  Name the sharpest, cheapest control or fixed-gradient diagnostic to distinguish (a) from (b).

### 2. Numerical Safety Boundaries & Solver Tradeoffs (`sCholQR2 + QDWH4`, Deferred Guards, `full_sCholQR3`)
- **`sCholQR2` vs. `sCholQR3` & `QDWH4` vs. `QDWH5/6`:** Fukaya et al. (2020) require 3 passes for unconditional $O(u)$ orthogonality when $\kappa \in (u^{-1/2}, u^{-1})$. At `n = 8192, k = 1024`, our pass-1 shift is $s_1 = 0.023$, so pass 2 sits close to the FP32 Cholesky cliff if $\sigma_{\min}(\hat{Z}_1) \lesssim 2\times 10^{-5}$ (rank-deficient early steps, noisy small batches, etc.). Should production default to `sCholQR2 + QDWH4` (relying on per-item fallback), `sCholQR3 + QDWH5`, or an adaptive guard?
- **Deferred `info == 0` guard:** In `cholqr_shifted_opt` and `polar_qdwh_opt`, we removed per-pass `torch.where(ok, l_mat, eye)` masks to save kernels/copies and check `(i_qr | i_p | i_b) == 0` + `isfinite` once at the end. When one batch element fails `cholesky_ex` on pass 1, cuSOLVER can leave NaNs/garbage in that slice of `l_mat` passed to `solve_triangular`. Is that strictly isolated to the failed batch item inside `torch.compile` and CUDA graphs, or are there hidden cuBLAS/subnormal/determinism hazards?
- **Cholesky-free polar vs. CUDA-graphed `QDWH4`:** At `b=12, k=384`, `QDWH4` took `3.89 ms` vs `1.67 ms` for 10-step pure-GEMM polar (no CUDA graphs). Is there a clean Cholesky-free IEEE-FP32 polar iteration (e.g., tuned degree-5 Polar Express / Zolotarev or Halley hybrid) that stays accurate down to $\sigma_{\min} = 10^{-5}$ and beats `QDWH4`, or does CUDA-graphing `QDWH4` already make it negligible?
- **`full_sCholQR3` as a `qr_basis` drop-in:** Given `3/160` fails at `d = 2048` and slower speed than Householder QR at `b = 1, n = 8192`, what `(n, b)` dispatch threshold and shift schedule do you recommend — or is there a better way to accelerate the periodic hard reset?

### 3. Near-Term Pacing & Fairness Sweep Design (Before Burning GPU Hours)
We plan a near-term 109M closed-loop sweep covering:
- `proc` cadence (including wider intervals: `5, 10, 20, 40/50`) × `QR` hard-reset interval (`50, 200, 500, noQR`),
- fair `QR + vtrans` controls (`qr20_vtrans`, `qr50_vtrans` alongside `qr10_vtrans`), and
- closed-loop parity of structured `O(mnk)` `vtrans` vs. dense `vtrans`.

Please critique and sharpen this plan on two specific points:
1. **Avoiding `2k` false negatives (and false positives):** In `§8.7`, `fp32C_proc10_qr50_vtrans` trailed `fp32C_proc10_qr50` at `CE@2000` (`3.9938` vs `3.9923`, still near peak LR of the 10k cosine schedule) before decisively winning by `5k–10k` (`3.4128` vs `3.4156`). Conversely, `noQR` / `QR500` can look fine at `2k` before BF16 complement orthogonality drift accumulates by `10k`. What is the highest-signal, minimum-GPU-cost screening design (e.g., shorter *complete* cosine horizon like 3k–4k vs. 2k prefix, which `SOAPLiveMonitor` signals reliably triage arms, and what exact pruned 6–8 arm matrix would you run)?
2. **Decoupling orthogonality repair from tail eigenbasis refresh:** Should we include an arm that replaces `QR50` with a **1-step BF16 Newton–Schulz polish** on $Q$ every ~50 steps (`~8 ms` across all 48 layers of 109M vs `604 ms` QR50 / `320 ms` `sCQR3`) while pushing full `QR` to `200 / 500 / never`? Does 1-step NS polish on $Q$ hold $\|Q^\top Q - I\|_2 < 0.003$ cleanly without subtly rotating or corrupting tail `V`?

### 4. Production Repo & `torch.compile` Architecture (Before Editing `/workspace/TurboSOAP/`)
- **Code organization for `torch.compile`:** Should we keep `bf16_soap.py` bit-exact/untouched for paper reproducibility and put the new method in a clean sibling module (e.g., `procrustes_soap.py`), or unify via options on `CompiledSOAP`? For optional features (`v_transport ∈ {none, structured, dense}`, `cov_dtype ∈ {fp32, bf16}`, `k_frac`, `qr_backend`), is it cleaner for `torch.compile` to specialize separate compiled functions per event (`ordinary`, `proc`, `qr`) or separate optimizer classes?
- **Launch latency (`~75 µs/kernel`) + mixed precision islands:** Audit [`snapshots/bench_cudagraph_and_tf32z1.py`](snapshots/bench_cudagraph_and_tf32z1.py). What is the cleanest production pattern to capture `opt+sV` under CUDA graphs (`mode='reduce-overhead'` or explicit static graphs) while running `z1 = C @ Q1` in TF32 and the `k×k` Gram/QDWH island in IEEE FP32, without Dynamo recompile traps, memory-copy penalties (as seen on functional `ordinary` CUDA-graphing: `13.67 ms` vs `9.39 ms`), or breaking `SOAPLiveMonitor` hooks?
- **State memory (`FP32 C` vs. basis-frame `BF16 B = Q^\top C Q`):** Keeping `C` in FP32 adds `+0.45 GiB` on 109M (`+38%` optimizer state, $O(n^2)$ at large widths). Should basis-frame `BF16 B` still be on our near-term roadmap to reclaim BF16 memory without cross-scale cancellation, or is `FP32 C` the right production default (and what breaks if you combine basis-frame `B` with `proc` + `vtrans`)?
