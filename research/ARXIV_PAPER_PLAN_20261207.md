# arXiv Technical Report & Close-Out Plan (2026-12-07)

**Status:** Agreed research roadmap & paper blueprint (planning artifact only; no code modified or GPUs launched yet).  
**Target Format:** Self-contained arXiv technical report & reproducibility package (`paper/arxiv_202612/`), preserving the archived Overleaf draft in `paper/overleaf/` untouched.  
**Hardware:** `8× NVIDIA RTX 5090 32 GB` (`/venv/main/bin/python`, managed via `/usr/local/bin/gpu-claim`).

---

## 1. Paper Identity & Unifying Thesis

- **Working Title:** *Tracking Eigenbases on Tensor Cores: Fast Full, Top-$k$, and Low-Rank Preconditioning for Large-Scale Transformers*
- **Central Question:** How can second-order Kronecker preconditioners (`SOAP`, `Shampoo`, `KL-Shampoo`) eliminate slow `cuSOLVER` (`eigh` / Householder `geqrf`) bottlenecks, keep mixed-precision training stable in BF16, and scale across matrix aspect ratios and model widths?
- **Core Unifying Principle — Stiefel Basis Tracking ($\kappa(Q) = 1$):**
  - Unlike covariance matrices $C$ or direct whitening factors $W \approx C^{-1/4}$ (e.g. PSGD on $GL(d)$, whose condition number scales with the curvature spectrum and lacks an eigenbasis for inner coordinate-wise Adam $V$), an orthonormal eigenbasis $Q$ on the Stiefel manifold ($Q^\top Q = I$) always has **unit condition number** ($\kappa(Q) = 1$, entries bounded in $[-1, 1]$).
  - Separating **ill-conditioned state** (`C` or linear-EMA sketch `Y`, plus scalar eigenvalues / second moment `V` accumulators in FP32) from the **well-conditioned basis & momenta** (`Q`, `M`, `V` storage in BF16) preserves stock FP32 SOAP loss while removing `100%` of steady-state `cuSOLVER` calls via guarded IEEE FP32 shifted Cholesky-QR (`sCholQR3`) on Tensor Cores.

### The Three Basis-Tracking Regimes

| Regime | Module / Class | State Stored per $m \times n$ Layer | Refresh Primitive | Measured Strength & Role |
| :--- | :--- | :--- | :--- | :--- |
| **1. Full-Basis Tracking (`TurboSOAP`)** | [`procrustes_soap.py`](../procrustes_soap.py) (`ProcrustesSOAP`, `TurboOneSidedSOAP`) | Full $d \times d$ FP32 `C` + BF16 `Q`, BF16 `M, V` | Batched `BCGS2 + sCholQR3` | Lossless vs. stock FP32 `SOAP` (`3.1811` vs `3.1803` on `417M 4k`; `2.7738` vs `2.7801` on `417M 4.2B`), `2.2×` faster 2-sided refresh, `-32%` matrix state (`-68%` 1-sided). |
| **2. Top-$k$ Partial-Basis Tracking (`ProcrustesSOAP`)** | [`procrustes_soap.py`](../procrustes_soap.py) (`ProcrustesSOAP`) | Full $d \times d$ FP32 `C` + BF16 `Q`, BF16 `M, V` | Top-$k$ `sCholQR3 + PE10` polar Procrustes ($O(d^2 k)$) + periodic `QR50` | Pure compute win at wide retained axes (`d ≥ 4096`): `4.5×–9.8×` faster refresh than Householder and `2.9×–7.2×` faster than `BCGS2` at `d = 4096..8192`. |
| **3a. Low-Rank Core/Residual SOAP (`SubspaceCoreResSOAP`)** | [`train_fineweb.py`](../train_fineweb.py) (`SubspaceCoreResSOAP`) | Full `BCGS2` on `d_model`; thin $O(d \cdot r)$ `Y_ext, Q_ext` on wide `ff` | Thin `sCholQR3` (`3.4–4.5 ms` at `d=4096..8192`) + `trans_Y` | Drops $ff \times ff$ covariance entirely (`-63%` memory vs. FP32 SOAP), preserves Core↔Residual `V` mass, immunizes fused weights (`3.1796` on `417M 4k`). |
| **3b. Transport-Free Low-Rank KL (`SpikeFlat-KL`)** | [`spikeflat_kl.py`](../spikeflat_kl.py) (`WideCapSpikeFlatKL`) | Thin $O(d \cdot r)$ dual-axis sketches `Y_L, Y_R` & `Q_L, Q_R` + BF16 `M, V` | Dual-axis `trans_Y + sCholQR3` + trace-calibrated tail $\tau$ | Compresses *both* axes via SPD $V^{-1/4}$ Adam sandwich: `3.0400` at `124M` (`0.89×` FP32 AdamW state) and `2.7761` at `417M` (`0.95×` FP32 AdamW state, beating `RegularFP32SOAP` on both seeds). |

### Key Technical Mechanisms & Insights to Highlight

1. **Scale Synergy Between Top-$k$ and Low-Rank (`7B–70B` Geometry, $d_{\text{model}}=4096..8192, d_{\text{ff}}=11008..28672$):**
   - Dropping or low-rank-sketching the MLP `ff` axis removes the $d_{\text{ff}} \times d_{\text{ff}}$ covariance, **but even one-sided SOAP still pays full `d_model × d_model` QR refreshes** (`18.3 / 85.7 ms` per factor with `BCGS2` and `28.1 / 116.5 ms` with Householder at `d = 4096 / 8192`).
   - Pairing **top-$k$ `Procrustes` on `d_model`** (`6.28 / 11.94 ms`) with **1-sided or low-rank `SubspaceCoreResSOAP` on `ff`** (`3.36 / 4.50 ms`) addresses both axes simultaneously.

2. **Why `V.sum` Approximates Rayleigh Scoring & Where Its Blind Spot Lies (`ProcrustesSOAP`):**
   - Computing $Q_{\text{old}}^\top C_t Q_{\text{old}}$ across all $n$ columns costs $O(n^3)$, defeating $O(n^2 k)$ top-$k$ refresh.
   - Instead, in the rotated SOAP coordinates $G' = Q_L^\top G Q_R$, orthogonality of $Q_R$ ($Q_R Q_R^\top = I$) gives the algebraic identity:
     $$\sum_{j=1}^n (G'_{ij})^2 = \| q_{L,i}^\top G Q_R \|_2^2 = q_{L,i}^\top (G G^\top) q_{L,i}$$
     making `V.sum(-1)` an $O(mn)$-free running EMA of Rayleigh energy along $q_{L,i}$.
   - **Blind spot:** Columns trapped in the tail $Q_2$ only rotate passively to remain orthogonal to the updated head $U_1$ (`q2_new = q2 - p_c w1^T`) and never directly sample $C_t$ until crossing rank $k$ or hitting the `QR50` reset. Adding a cycling tail-explorer slice (`75%` top `V.sum` + `25%` round-robin tail columns) closes that blind spot without raising $k$.

3. **Honest State-Transport Matrix ("When Does Transport Help?"):**
   - *Full-basis `QR10` SOAP (`overlap` vs. `perm` `V`):* Neutral (`3.1804` vs. `3.1803` on `417M 4k`) because post-warmup bases move slowly over 10 steps ($T = Q_{\text{new}}^\top Q_{\text{old}}$ is already near a permutation).
   - *Top-$k$ `ProcrustesSOAP` (structured $O(mnk)$ doubly-stochastic `V` transport via $T_{21} = -X R_p^\top$):* Essential for speed — avoids $O(mn^2)$ dense `(T ⊙ T) V` multiplication while conserving exact `V` mass.
   - *Low-rank `SubspaceCoreResSOAP` (`trans_Y` + Core↔Residual `V` conservation):* Essential for quality — keeps the matrix-free sketch aligned (`Y_new = Y_ord (Q_ord^T Q_new)`) and avoids variance leakage across the rank-$r$ cut.
   - *KL-Shampoo + $V^{-1/4}$ Adam Sandwich (`SpikeFlat-KL`):* Eliminates `M/V` transport altogether by applying $P_L, P_R$ as world-coordinate Woodbury operators; only the thin sketches `Y_L, Y_R` require `trans_Y`.

4. **Causal Decomposition of 1-Sided vs. 2-Sided SOAP (`417M 4k` Ladder):**
   - At matched nominal `lr = 2.0e-3`, 1-sided SOAP beats 2-sided SOAP (`3.1756` vs. `3.1811`, `-0.0055`), **but** scaling 2-sided LR by $\sqrt{2}\times$ (`2.8e-3`) matches 1-sided (`3.1746`). Thus one-sided preconditioning on wide MLPs acts primarily through an implicit step-size multiplier paired with `2.8×` faster optimizer steps and `2.1×` lower matrix state.

5. **Scope & Related-Work Positioning (arXiv Standard):**
   - Generously cite and contrast concurrent and adjacent methods in §2 Related Work (`FOAM`, `Pro-KLShampoo`, `COSMOS`, `Sketchy`, `KL-Shampoo`, `PSGD`, `Dion`, `Scion`, `4-bit Shampoo`, `ASGO`) rather than expanding into a 12-baseline comparison matrix; keep empirical tables anchored to clean internal causal ablations plus standard `AdamW`, `Muon`, `WarmShampoo`, and `RegularFP32SOAP` baselines.

---

## 2. Section-by-Section Paper Outline & Core Deliverables

- **§1 Introduction:** Stiefel basis tracking as the unifying lens; why precision, orthogonalization, partial updates, and state transport separate cleanly; summary of the three regimes and headline `FineWeb-Edu` (`124M`, `417M`) + systems (`124M → 70B`) results.
- **§2 Background & Related Work:** `SOAP`, `Shampoo` / `KL-Shampoo` (incl. `Pro-KLShampoo`), `FOAM` / one-sided preconditioning, low-rank subspace methods (`Sketchy`, `COSMOS`), and Lie-group `PSGD` (contrasting $\kappa(W)$ vs. $\kappa(Q)=1$).
- **§3 Basis Tracking & Precision Separation (`TurboSOAP`):** Exact FP32/BF16 boundary rules; guarded `BCGS2 + sCholQR3`; zero `cuSOLVER` execution (`0` graph breaks); the 8-arm `417M` telescoping causal ladder (`rung0..rung4` + `lr 2.8e-3` control).
- **§4 Partial & Low-Rank Basis Tracking:**
  - *§4.1 Top-$k$ Polar Procrustes (`ProcrustesSOAP`):* $O(n^2 k)$ head-panel update (`sCholQR3 + Polar Express PE10`), structured $O(mnk)$ doubly-stochastic `V` transport, `V.sum` vs. Rayleigh identity, and head+explorer column selection.
  - *§4.2 Actual Low-Rank Subspace Tracking (`SubspaceCoreResSOAP` & `SpikeFlat-KL`):* Linear-EMA `trans_Y` + thin `sCholQR3`, Core↔Residual `V` conservation, and dual-axis Woodbury KL-Shampoo with the $V^{-1/4}$ Adam sandwich.
- **§5 Empirical Study (`FineWeb-Edu 10BT`):**
  - *`124M` (`2.202B` tokens, 3 seeds):* `SpikeFlat-KL` (`3.0400`), `TurboSOAP 1-side` (`3.0412`), `RegularFP32SOAP` (`3.0431` on `s206`), `Muon` (`3.0453`), `WarmShampoo`, `AdamW` (`3.0897`).
  - *`417M` (`4.194B` tokens, 2 seeds):* `TurboSOAP 1-side` (`2.7738`), `SpikeFlat-KL r768/w256` (`2.7761`), `SubspaceCoreResSOAP` (added in Phase 2B), `RegularFP32SOAP` (`2.7801`), `SpikeFlat-KL r384/w256` (`2.7798`), `AdamW` (`2.8218`).
  - *Causal Ablations & Width Scaling (`417M 4k` ladder + `d_model = 4096` wide-shallow validation):* Dissecting precision, `BCGS2`, `overlap` vs. `perm` `V`, 1-sided LR scaling, and `Procrustes` speed/quality where `d_model = 4096` bottlenecks 1-sided SOAP.
- **§6 Systems & Scaling Analysis (`124M → 70B`):** End-to-end training throughput (`tok/s`), isolated factor-refresh scaling (`d = 768..8192`), corrected analytical + empirical layer-scaled state memory (`7B`, `70B`), and fallback telemetry.
- **§7 Limitations & Conclusion:** Scope of widths/horizons tested, fallback edge cases, and open directions.
- **Planned Core Visuals (4 Figures, 4 Tables):**
  - *Fig 1:* Unified architecture / precision-memory flow of Full `BCGS2`, Top-$k$ `Procrustes`, Low-Rank `SubspaceCoreRes`, and `SpikeFlat-KL`.
  - *Fig 2:* `417M 4k` 8-arm telescoping ladder (isolating precision, QR, `V` transport, 1-sided vs. $\sqrt{2}\times$ LR).
  - *Fig 3:* `FineWeb-Edu` `124M` & `417M` Pareto frontier (sealed-test CE vs. matrix state MB vs. step time ms) + `d_model = 4096` wide-shallow speed/loss curve.
  - *Fig 4:* Factor-refresh (`d = 768..8192`) and analytical/layer-scaled memory (`124M → 70B`).
  - *Tables 1–4:* `124M` 3-seed endpoints; `417M` 2-seed endpoints; `417M 4k` + `d=4096` ablations; `124M → 70B` systems & memory summary (reporting seed mean ± SD, per-seed paired deltas, and block-bootstrap eval SEs).

---

## 3. Step-by-Step Execution Plan (`8× RTX 5090`)

### Phase 1 — Code, Hygiene & Benchmark Bug Fixes (`~45 min`, CPU + 1 GPU `10 min`)
1. **Fix analytical FP32 SOAP memory formula** in [`benchmarks/bench_paper_systems.py#L181`](../benchmarks/bench_paper_systems.py#L181): change `4 * (2 * m * n + m * m + n * n)` to `4 * (2 * m * n + 2 * m * m + 2 * n * n)` so `Q_L, Q_R` FP32 bases are included (`31.02 / 165.42 / 2,341.25 GiB` at `1.2B / 7B / 70B`).
2. **Batch & compile 1-sided `Procrustes` + fix cycle timing:**
   - Replace the eager per-tensor `for i in active:` loop in `ProcrustesSOAP._step_one_sided_group` ([`procrustes_soap.py#L1046-L1112`](../procrustes_soap.py#L1046-L1112)) with a compiled batched 1-sided path supporting structured $O(mnk)$ `M/V` transport and `BCGS2` `QR50` resets, AND add optional **cycling tail-explorer** selection (e.g. `75%` top `V.sum` + `25%` round-robin tail columns) behind an explicit flag.
   - Update [`benchmarks/bench_paper_systems.py`](../benchmarks/bench_paper_systems.py) so `Procrustes` times a full `50`-step cycle (`1× qr=50 + 4× proc=10 + 45× ordinary`) and tests `7B`/`70B` MLPs cleanly in batched 1-sided/2-sided mode.
3. **Fix `SpikeFlat-KL` step-1 variance bias & test Woodbury precision:**
   - Fix `spikeflat_kl.py` cold-init vs. step-1 `s['v']` accumulation so step-1 `bc2` matches actual sample count (`1 - b2` weight at `age=1`, not `1 - b2^2` divided by `1 - b2`).
   - Add a `pytest` unit test checking relative precision of `_apply_woodbury_left/right` on high-spike matrices (`κ = 10^6`) and fix FP32 accumulation if needed.
4. **Telemetry, checkpoint resume & metadata hygiene:**
   - Log `Procrustes` fallback causes explicitly (`proc_qr_fail`, `proc_polar_fail`, `proc_psd_fail`) in [`procrustes_soap.py`](../procrustes_soap.py) and clarify the `cholesky_ex(I + sym_s)` guard comment (`procrustes_soap.py:290`).
   - Fix `TurboOneSidedSOAP` checkpoint resume (`self.call` serialization) and two-oversized-dims fallback (`'adamw'`); add `betas, warmup, min_lr_ratio, global_batch, tf32_matmul, v_policy, git_sha` to `train_fineweb.py` `summary.json` logs.
5. **Verify:** Run full `pytest` suite (`67+` tests) and re-run [`benchmarks/bench_paper_systems.py`](../benchmarks/bench_paper_systems.py) on 1 GPU (`~10 min`).

### Phase 2 — Targeted GPU Experiments (`~2–2.5 hours` wall-clock on `8× RTX 5090`, modular)
- **Exp 2A — Validating Top-$k$ `Procrustes` at `d_model = 4096` + Tail Explorer Check (`~35–45 min`, `dev.bin` only):**
  - Wide-shallow `d_model = 4096` model (`L = 6`, `d_model = 4096`, `ff = 11008`, `~3k–4k` steps on `dev.bin`) comparing:
    1. Batched `1-sided BCGS2 (QR10)`
    2. Batched `1-sided Procrustes (p10/q50, pure V.sum)`
    3. Batched `1-sided Procrustes (p10/q50, 75% V.sum + 25% cycling tail explorer)`
  - Plus a quick `417M 4k` `dev.bin` check of the explorer fix to see whether probing tail columns removes the `+0.002` gap and `0.41%` fallbacks seen on `alt_procrustes_2side_p10q50`.
- **Exp 2B — Full-Horizon `417M` (`4.194B` tok) `SubspaceCoreResSOAP` (`r=384`) (`~2.0 hours` on 4 GPUs, can run concurrently with `Muon` on the other 4 GPUs if desired):**
  - Run `SubspaceCoreResSOAP (r=384)` with matched `world_size = 4` DDP on `417M` (`s206`, `4.194B` tok) + single post-hoc `sealed_test.bin` evaluation so both low-rank regimes (`SubspaceCoreResSOAP` and `SpikeFlat-KL`) sit on the main `417M` full-horizon table alongside `TurboSOAP 1-side` and `RegularFP32SOAP`.

### Phase 3 — Statistical Audit, Plots & Tables (`~30 min`, CPU only)
- Compute seed-level mean ± SD, paired per-seed deltas, and block-bootstrap evaluation SEs across all `124M` and `417M` runs (never using window-pooled `z`-scores as cross-run optimizer significance).
- Archive clean JSON/NPZ plot data and build Figure 1–4 + Table 1–4 scripts from committed artifacts.

### Phase 4 — Author & Compile arXiv Package (`paper/arxiv_202612/`)
- Draft modular `.tex` sections + `references.bib`, run `pdflatex` / `bibtex` compilation and visual page/layout inspection, and build a clean arXiv upload `.tar.gz` bundle containing no checkpoints or unused assets.

---

## 4. Standing Research & Repo Guardrails

1. **Never modify `bf16_soap.py`.**
2. **Never commit `.pt` checkpoints** to git; archive lightweight JSON/NPZ summaries under `reports/` only.
3. **Never touch `sealed_test.bin` during development/ablations:** all `dev` sweeps use `dev.bin`; run `--eval-only --eval-sealed-test` at most once post-hoc on frozen final models (note: untouched trailing `~44k` windows remain reserved if needed for pristine holdout verification).
4. **Always launch GPU workloads through `gpu-claim`** (`gpu-claim run --wait ... --owner turbosoap --job <name> -- PYTHONDONTWRITEBYTECODE=1 ...`).
