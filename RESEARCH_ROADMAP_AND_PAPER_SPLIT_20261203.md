# TurboSOAP & SpikeFlatKL Research Roadmap, Multi-Paper Split, and Execution Plan

**Date:** 2026-12-03  
**Repository Commit Pin:** `c8567f0` (`origin/main`)  
**Hardware:** 8× NVIDIA RTX 5090 (32 GB each), PyTorch `2.11.0+cu128`  
**Local Datasets Ready on Disk:**
- `/workspace/data/untied_head_20261120/` — Pinned OpenWebText (`328M` train tokens, `1,024` paired validation docs; used across §8.1–§8.24).
- `/workspace/data/tokenized/fineweb_edu_10bt_gpt2_u16_v1/` — Deduped **FineWeb-Edu 10BT** (`9.83B` train tokens, `48.8M` `dev` tokens, `49.2M` `sealed_test` tokens, plus `512`-doc long-context `val_long_{dev,sealed_test}` splits, GPT-2 `uint16`).
- `/workspace/data/cifar10/` & `/workspace/data/cifar100/` — Vision benchmarks for non-LM generality checks.

---

## 1. Current Asset & Discovery Inventory

### 1.1 Production Code & Tests (`68 / 68` CPU + GPU Passing)
- [bf16_soap.py](bf16_soap.py) *(frozen for Nov 20 draft)* — Compiled dense BF16-state SOAP with warm tracking & periodic QR repair (`paper/DRAFT.md`, `paper/CLAIMS.md`).
- [procrustes_soap.py](procrustes_soap.py) — Precision-separated (`FP32 C`, `BF16 M/V/Q`) `ProcrustesSOAP`: guarded `BCGS2 + sCholQR3`, guarded polar Procrustes (`QDWH`/`PE` with exact PD-killer & indefinite-collapse rejection), doubly-stochastic structured-`V` transport, static `CUDAGraph`s with lane-isolated Householder fallback, and `soap_monitor.py`.
- [spikeflat_kl.py](spikeflat_kl.py) — Production strict $O(d \cdot r)$ `SpikeFlatKLShampoo` (`adam_sandwich=True` default, zero-`V` optional, compiled stacked `2b` guarded `sCholQR(2/3)` + single-sync `all_ok` + per-lane Householder fallback, zero-copy `split_fused='none'|'qkv_only'|'unfused'`, automatic FP32 AdamW fallback, versioned `state_dict`/`load_state_dict`, partial `grad is None` lane skipping, `rms_cap=1.0`).
- [train_llm.py](train_llm.py) — End-to-end CLI wiring (`--optimizer procrustes_soap`, `--optimizer spikeflat_kl`) with exact checkpoint resume parity.

### 1.2 Major Proven Findings (§8.1–§8.24)
1. **Precision separation in SOAP:** Storing `M, V, Q` in BF16 while keeping `C` in FP32 preserves full-FP32 SOAP quality while halving state; BF16 `C` fails on wide dims / long horizons.
2. **Semantic unfusing (`Q, K, V` + SwiGLU `up, gate`) strictly improves SOAP in quality, memory, and speed:** Permanent **`-0.0039` to `-0.0059` CE (`7.5σ`)** improvement at 109M 10k across 2 seeds while cutting state `-27%` and QR latency `1.73×`.
3. **Wide-MLP structural factoring (`split_qkv_one_sided_fastqr10` & `subspace_L_r192_core_res`):** Both match full two-sided unfused SOAP to `|z| ≤ 0.55` at 109M 10k (`1.11–1.25×` AdamW state, `6.3×` faster opt than eager FP32 SOAP, `0` fallbacks); `subspace_L` also immunizes fused weights against the fusion penalty. At 417M (`ff = 4096`), `soap_1side_fastqr10` beats full `4096×4096` `soap_unfused_proc10_qr50` by `-0.0054 (z = -7.31)` at `2.2×` less state.
4. **Breakthrough — `SpikeFlatKLShampoo` beats every SOAP variant at `< 1×` AdamW memory:**
   - **109M 10k × 2 seeds (§8.20, `n = 2,048` pooled docs, `0/0` fallbacks):** `3.4019–3.4027` (`FQ 3.4253–3.4260`) vs. best unfused SOAP (`3.4083`, **`-10.7σ` to `-12.0σ`**) and full-FP32 eager SOAP (`3.4122`, **`-18.0σ` to `-21.9σ`**) at `0.66–0.91×` AdamW state (`356–491 MB`) and `~5×` faster opt (`~21.5 ms` vs. `106.5 ms`).
   - **Complete 3-point 109M tuning bowls locked (§8.21–§8.22):** Every first-principles default (`lr = 0.001275`, `β_C = 0.95`, `tail_gamma = 1.0`, `apply_power = 0.5`, symmetric `r = d/4`) sits at its exact global minimum.
   - **Mechanistic insight (§8.20):** Eigenbasis coordinate-wise Adam in SOAP collapses update **stable rank (`3.5–5.3`)** with *higher* spectral norm $\|U\|_2$ (`19–40`) despite `2–2.6×` lower RMS; `SpikeFlatKL` maintains **`8–12×` higher stable rank (`18–64`)** and *lower* spectral norm on every layer (`16–28`).
   - **417M (`d = 1536, ff = 4096`, `2.67×` SwiGLU) scaling discovery (§8.23–§8.24):** Capping zero-`V` `SpikeFlatKL` at `r = 256` leaves `93.75%` of `4096` SwiGLU neurons on a scalar isotropic floor (`+0.0158, +23.4σ` cliff). Wrapping the **Adam-first `V^{-1/4}` sandwich** around constant `r = 256` recovers **`89%` (`-0.0141, -21.1σ`)** at strict $O(d \cdot r_{\max})$ (`0.72×` AdamW, `0` fallbacks), beats `soap_1side_fastqr10` by `-0.0056 (z = -7.65, FQ -0.0080, z = -11.19)` at matched higher LR, and even beats zero-`V` at uncapped `r = d/4 = 384/1024` (`-0.0035, -4.82σ`). Constant `cap = 384` recovers `81%` of the remaining `cap256 → prop_d4` gap (`+0.0010, z = +1.49` from uncapped `r = 1024`).

### 1.3 Explicitly Retired Approaches (Do Not Re-Explore)
- Factored-`V` / Adafactor inside SOAP basis; dynamic trace-energy `k`; Head $\otimes$ HeadDim Kronecker & per-head block-diagonal; naive two-sided world-residual `subspace_both`; classic Adam-grafted Shampoo; warm matrix-form Newton-Schulz/Halley; one-sided embedding/`lm_head` preconditioning; `tail_gamma ≠ 1.0`; `apply_power ≠ 0.5`; `β_C = 0.99`; asymmetric `r_R = d/8` at 109M; `qr_passes = 2` on `r > 256` (`91` fallbacks at `ext = 1056` vs. `0` with `qr_passes = 3`).

---

## 2. Pre-Paper Explorations Remaining

Goal: close every technical unknown or potential failure mode **before** committing GPU-days to full multi-seed paper campaigns.

| Priority | Exploration | Specific Experiment | Decision / Go-No-Go Question | Est. Cost (8× 5090) |
|---|---|---|---|---|
| **P0.1** | **Close 417M LR bowls (both families)** | `sf_sand_T2_cap256` @ `{1.25e-3, 1.50e-3}`, `sf_sand_T2_cap384` @ `{1.00e-3, 1.25e-3}`, `soap_1side_fastqr10` @ `{1.50e-3, 1.80e-3}` (`seed=206, 3k`) | Locate true tuned-vs.-tuned minima at 417M; measure width-LR transfer slope (`d=768 → 1536`) | **1 wave (~1.2h)** on 6 GPUs |
| **P0.2** | **Isolate `cap384` axis (`d_model` vs. `ff`)** | On 417M at peak LR: `(r_1536=384, r_4096=256)` vs. `(r_1536=256, r_4096=384)` vs. `(384, 384)` | Determines exact scaling law for `rank_cap` at `d = 2048–8192` (e.g., `r_cap = d_model/4` vs. fixed `384`) | **0.5 wave (~1h)** on 3 GPUs |
| **P0.3** | **Weight decay & Pure-BF16 weight stress test** | 417M `wd ∈ {0.025, 0.05, 0.10}` + 109M 4k pure-BF16 weights (w/ & w/o stochastic rounding) vs. FP32 master weights | Confirms whether `wd` shifts optimal comparison and whether `SpikeFlatKL` works natively without FP32 master weights (crucial for 7B+ memory story) | **1 wave (~1h)** on 5 GPUs |
| **P1.1** | **Full-trajectory mechanism & equal-rank ablation** | 109M 4k logging `srank(U)`, `‖U‖₂`, `RMS(U)`, layer-wise spectra, and directional curvature $u^\top H u / \|u\|^2$ every 250 steps across: `SOAP (full)`, `SpikeFlatKL (zero-V)`, `SpikeFlatKL (adam_sandwich)`, and an **equal-rank ablation** (*top-r eigenbasis Adam* vs. *top-r Woodbury KL + world Adam sandwich*) | Turns the §8.20 60-step geometry finding into an airtight causal explanation of *why* `SpikeFlatKL` beats SOAP | **1 wave (~30m)** on 4 GPUs |
| **P1.2** | **Long-horizon Chinchilla (`20×` tok/param) + large-batch + WSD check** | On **FineWeb-Edu 10BT**: `109M` (`2.2B` tokens, `bs=128` = `131k` tok/step, `~16.8k` steps) comparing `SpikeFlatKL` vs. `unfused/1side SOAP` vs. `AdamW`, plus a WSD (warmup-stable-decay) vs. cosine check | Proves the win does **not** fade at compute-optimal Chinchilla token ratios or production batch sizes (`131k–524k` tok/step) | **1 wave (~4–5h)** on 4–6 GPUs |
| **P1.3** | **Architectural & modality generality probes** | (a) `417M` with **GQA (`kv_heads=4`)** + **deep-narrow** (`d=1024, L=24`); (b) compact **~150M MoE** (`8` experts, top-2 routing, exercising `grad is None` lane skipping); (c) **ViT on CIFAR-100** (on disk) | Confirms `SpikeFlatKL` transfers beyond dense MHA GPTs to GQA, sparse MoE, and vision | **1 wave (~1–2h)** on 6 GPUs |
| **P2.1** | **Isolated unloaded systems + FSDP2/ZeRO-1 readiness** | Unloaded single-GPU (`109M, 417M`) and 8-GPU DDP/FSDP2 (`417M, 1.3B`) throughput/VRAM profiler + synthetic `7B / 70B` optimizer-step microbenchmark | Eliminates shared-host timing noise; validates sharded `SpikeFlatKLShampoo` and `ProcrustesSOAP` kernels at 1B+ scale | **~2h** on 1→8 GPUs |

**Total Pre-Paper Exploration Budget:** ~**1.5–2 calendar days** on our 8× RTX 5090 box.

---

## 3. Multi-Paper Split Strategy

Trying to pack both the **fast/sub-cubic SOAP engineering arc** and the **Spike-and-Flat Woodbury KL-Shampoo breakthrough** into one paper creates a self-defeating narrative (reviewers will ask why half the paper optimizes SOAP if `SpikeFlatKL` beats it by `12σ` at `3.5×` less memory). Splitting into **two sharply focused papers** makes both dramatically stronger and creates a clean citation hand-off.

### Disposition of the Existing Nov 20 `paper/` Draft (`bf16_soap.py`)
- **Recommended — Clean 2-Paper Program (No Salami Slicing), Paper 2 First:**
  - The Nov 20 `bf16_soap` draft (`paper/`) and our Nov 25–Dec 1 work (`procrustes_soap.py`, `BCGS2+sCholQR3`, structured-`V`, semantic unfusing, `subspace_L_core_res`) are **v1 and v2 of the same topic** (*making SOAP fast, low-memory, and numerically exact*), whereas `SpikeFlatKLShampoo` (`spikeflat_kl.py`) is a **genuinely distinct second topic** (different algorithm family, strict $O(d \cdot r_{\max})$ complexity, zero `V`-transport, spiked-covariance KL completion + Adam-first SPD sandwich, distinct update-geometry mechanism).
  - **Paper 2 (Execute First — Flagship):** Standalone conference paper on **`SpikeFlatKLShampoo`**, citing our fast unfused TurboSOAP as the strong SOAP comparator.
  - **Paper 1 (Execute Second):** Unified **TurboSOAP / ProcrustesSOAP** systems & numerical-linear-algebra paper combining the precision-separation story (`bf16_soap` → `FP32 C + BF16 M/V/Q`), guarded `BCGS2+sCholQR3` / polar `ProcrustesSOAP` + structured-`V`, semantic unfusing, and wide-MLP factoring (`one-sided` & `subspace_L_core_res`), closing every limitation in `paper/CLAIMS.md` and reusing Paper 2's `AdamW` + `TurboSOAP` FineWeb-Edu runs. *(Optional: Nov 20 `paper/` can remain frozen as an internal v1 milestone or brief arXiv tech note if desired.)*

---

### Paper 1: *TurboSOAP: Precision-Separated, Sub-Cubic, and Structurally Factored SOAP*
- **Target Venues:** ICML / NeurIPS / MLSys.
- **Core Claims:**
  1. **Precision separation:** Keeping only covariance `C` in FP32 while storing `M, V, Q` in BF16 preserves full-FP32 SOAP quality while halving state; BF16 `C` degrades on wide dims/long horizons.
  2. **Guarded fast basis refresh & sub-cubic Procrustes tracking:** Compiled `BCGS2 + sCholQR3` (with cross-panel rank-deficiency guard) gives `5–6×` faster exact QR refresh at `0` graph breaks; guarded polar `ProcrustesSOAP` (`QDWH/PE` + doubly-stochastic structured-`V` transport + lane-isolated Householder fallback inside static `CUDAGraph`s) provides $O(d^2 k)$ sub-cubic refresh scaling at `d ≥ 4096`.
  3. **Semantic unfusing & wide-MLP factoring:** Decoupling fused `QKV` and SwiGLU `up/gate` permanently improves SOAP (`-0.0039` to `-0.0059` CE, `7.5σ`) while reducing state `-27%` and QR cost `1.73×`. Combining unfused `d×d` attention SOAP with either one-sided MLP SOAP (`split_qkv_one_sided_fastqr10`) or linear-EMA variance-conserving Core↔Residual SOAP (`subspace_L_core_res`) matches full two-sided unfused SOAP (`|z| ≤ 0.55`) at `1.11–1.25×` AdamW state (`-72%` vs. FP32 SOAP) and `6.3×` faster optimizer steps.
- **Paper-Grade Experimental Matrix for Paper 1:**
  1. **Precision-separation & numerical stability suite:** Synthetic ill-conditioned spectra ($\kappa = 10^2 \dots 10^8$) verifying `sCholQR3` vs. `sCholQR2`, `BCGS2` cross-panel guard, `QDWH/PE` PD-killer rejection, and doubly-stochastic structured-`V` energy conservation + real `109M` precision ablations.
  2. **Isolated unloaded scaling microbenchmarks (`d = 768, 1536, 4096, 8192`):** `eigh` vs. Householder QR vs. guarded `BCGS2+sCholQR3` vs. `ProcrustesSOAP (proc10_qr50)` vs. `subspace_L` — reporting exact `opt_ms`, peak VRAM, and fallback counts.
  3. **End-to-end training quality & wall-clock-to-CE:**
     - `109M` OWT (`10k` × **3 seeds** — add `seed = 208` to existing `206 & 207`).
     - `417M` FineWeb-Edu (`10k` × **2 seeds**, `2.67×` SwiGLU aspect ratio, tuned LRs) comparing `stock FP32 SOAP`, `unfused FastQR10`, `split_qkv_one_sided_fastqr10`, `subspace_L_core_res`, `unfused ProcrustesSOAP`, and `AdamW` reference.
     - `1.1B–1.3B` (`d = 2048, ff = 5504`, 1 seed on 8× GPU) verifying wall-clock speedup and memory savings at `d = 2048+`.

---

### Paper 2 (Flagship): *Spike-and-Flat Woodbury KL-Shampoo: Strict $O(d \cdot r)$ Two-Sided Second-Order Preconditioning Without Variance Transport*
- **Target Venues:** ICLR / NeurIPS / ICML (strong oral/spotlight candidate).
- **Core Claims:**
  1. **Algorithmic breakthrough:** Strict $O(d \cdot r_{\max})$ two-sided Kronecker preconditioning requiring **zero $d \times d$ covariance/basis matrices** and **zero `M`/`V` basis transport** — combining (a) coupled linear-EMA sketches `Y_L, Y_R` with `trans_Y` transport and guarded stacked `sCholQR(2/3)`, (b) exact trace-calibrated Ledoit-Wolf flat-tail Woodbury completion $P = \tau I + Q \operatorname{diag}(d) Q^\top$, and (c) an unconditionally SPD **Adam-first $V^{-1/4}$ diagonal sandwich** $U = V^{-1/4} P_L (V^{-1/4} M) P_R$.
  2. **Sub-AdamW memory with super-SOAP quality:** Outperforms full two-sided SOAP (both FP32 eager and Paper 1's unfused TurboSOAP) across scales (`109M`, `417M`, `1.3B`) while using **`0.60–0.82×` FP32 AdamW state** (*less optimizer state than standard AdamW!*) and `~5×` faster optimizer steps than FP32 SOAP.
  3. **Asymptotic constant-rank scaling mechanism:** Why pure low-rank Woodbury KL degrades on wide MLPs (`ff = 4096`) when $r/ff \ll 1$ (isotropic flat-tail bottleneck across tail neurons), and how the Adam-first $V^{-1/4}$ sandwich eliminates `~90%` of that gap at fixed $r_{\max}$ (`-21σ`) while keeping strict $O(d \cdot r_{\max})$ complexity.
  4. **Mechanistic explanation of why `SpikeFlatKL` beats SOAP:** Eigenbasis coordinate-wise Adam in SOAP suffers severe update **stable-rank collapse (`3.5–5.3`)** and elevated spectral norm $\|U\|_2$, whereas `SpikeFlatKL`'s smooth Woodbury spectral damping + world-coordinate Adam sandwich maintains `8–12×` higher stable rank and lower $\|U\|_2$.
- **Short Theoretical Results to Include (3 Crisp Propositions):**
  - *Prop 1 (Unconditional SPD Preconditioning):* For any SPD $P_L, P_R$ and positive diagonal $V$, the linear map $M \mapsto V^{-1/4} P_L (V^{-1/4} M) P_R$ is symmetric positive definite under the Frobenius inner product, guaranteeing a valid descent direction without grafting.
  - *Prop 2 (Optimal Trace-Calibrated Flat Tail):* Given exact top-$r$ Rayleigh spectrum $(\lambda_1, \dots, \lambda_r)$ and exact trace $\operatorname{tr}(C)$, the flat tail $\sigma_\perp^2 = (\operatorname{tr}(C) - \sum_{i=1}^r \lambda_i)/(d - r)$ is the unique minimum-KL-divergence / maximum-entropy isotropic completion on $Q_\perp$, giving exact closed-form $O(d \cdot r)$ inverse-root application via Woodbury.
  - *Prop 3 (Guarded Sketch Orthogonality & Transport Error):* Exact orthogonality bound $\|U^\top U - I\|_2 \le \text{orth\_tol}$ via single-sync `all_ok` + Householder fallback, and `trans_Y` subspace tracking error bound under slow basis drift.
- **Paper-Grade Experimental Matrix for Paper 2 (Reviewer-Proof):**
  1. **Multi-Scale FineWeb-Edu 10BT Main Benchmark (Every Baseline Gets Its Own Bracketed LR Sweep!):**
     - *Focused on-topic baselines (4 comparators):*
       1. **`AdamW`** (FP32 state + BF16-state reference — standard first-order anchor),
       2. **`TurboSOAP`** (our strongest unfused / one-sided FastQR10 SOAP — strongest SOAP comparator),
       3. **`Muon`** (dominant recent matrix-orthogonalization baseline on 2D LLM weights + AdamW on embed/norms — also covers the sub-AdamW `~0.5×` memory comparator!),
       4. **`Shampoo`** (warm `BCGS2` / grafted baseline — isolates the Spike-and-Flat + zero-transport leap).
     - *Scales & Token Budgets (FineWeb-Edu 10BT `dev` for tuning, **`sealed_test`** for final reported PPL!):*
       - **`109M` (`d=768, L=12, ff=2048`):** Chinchilla `2.2B` tokens (`20×` tok/param) × **3 seeds** (`206, 207, 208`).
       - **`417M` (`d=1536, L=12, ff=4096`):** `4.2B–8.3B` tokens (`10–20×` tok/param) × **2 seeds** (`206, 207`).
       - **`~1.1B–1.3B` (`d=2048, L=24, ff=5504`, GQA `8` KV heads):** `8B–10B` tokens (`1` seed on 8× RTX 5090 via FSDP2/DDP) — headline scale curve + wall-clock time-to-target-CE!
     - *Evaluation:* Sealed-test token CE/PPL (exact paired per-doc SEs), long-context `val_long_sealed_test` PPL, **AND downstream zero-shot accuracy** on `417M` and `1.3B` checkpoints via `lm-eval` (`HellaSwag, PIQA, ARC-Easy, LAMBADA, WinoGrande`).
  2. **Comprehensive Ablation & Sensitivity Section (already ~80% done!):**
     - Zero-`V` vs. `adam_sandwich` × `{109M, 417M}` × `{cap256, cap384, prop_d4}` (flagship scaling table).
     - Complete 3-point bowls (`lr`, `β_C`, `tail_gamma`, `apply_power`, `β₂ = 0.99`, `T = 1/2/4/5`, `qr_passes = 2 vs 3`, `rms_cap`, `tok_emb` exclusion).
     - Update-geometry figure: full-trajectory `stable rank`, `‖U‖₂`, `RMS`, and directional curvature contrasting `SOAP`, `Muon`, `AdamW`, and `SpikeFlatKL`.
  3. **Generality & Systems Section:**
     - Compact MoE (sparse routing `grad is None`) + ViT CIFAR-100 generality table.
     - Isolated unloaded wall-clock **time-to-CE**, peak VRAM (`109M, 417M, 1.3B`), and analytical + microbenchmarked `7B / 70B` optimizer memory & step latency table.

---

## 4. Phased Execution Plan (Optimized for 8× RTX 5090s)

> **Execution Discipline:** Keep exploratory sweeps in scratch scripts (`OWT` or `FineWeb-Edu dev.bin`); **never touch `sealed_test.bin`** until final frozen paper models are evaluated once. Enforce bit-identical startup hashes, `0` graph breaks, isolated unloaded nodes for all published timings, and automated `evidence.json` generation (`build_artifacts.py --check`).

### Phase 0 — Close 417M Pre-Paper Loose Ends (~0.5 day, ~3–4 hrs wall clock)
1. **Wave 0A (6 GPUs, ~1.1h):** Close both 417M LR bowls (`sf_sand_T2_cap256` @ `1.25e-3, 1.50e-3`; `sf_sand_T2_cap384` @ `1.00e-3, 1.25e-3`; `soap_1side_fastqr10` @ `1.50e-3, 1.80e-3`).
2. **Wave 0B (6 GPUs, ~1.1h):** Isolate `cap384` axis (`(384, 256)` vs. `(256, 384)`), `wd ∈ {0.025, 0.10}`, and 109M pure-BF16 weight test.
- *Gate:* Lock the exact `SpikeFlatKL` default scaling rule (`rank_cap`, `lr(d)`, `wd`, BF16-weight compatibility).

### Phase 1 — Mechanism, Generality & FineWeb-Edu 10BT Harness (~1 day)
1. Build clean, deterministic **FineWeb-Edu 10BT + FSDP2/DDP training & `sealed_test` eval harness** (supporting `AdamW`, `Muon`, `TurboSOAP`, `ProcrustesSOAP`, `SpikeFlatKLShampoo`, and `Shampoo` with bit-identical init hashes and `lm-eval` export).
2. Run **P1.1 full-trajectory update-geometry + equal-rank SOAP-vs-SpikeFlatKL ablation** (`~30m`, 4 GPUs).
3. Run **P1.3 generality probes**: GQA 417M check, compact MoE (`~150M`, 8 experts top-2), and ViT CIFAR-100 (`~1.5h` parallel).
- *Gate:* Confirm clean mechanism plots, zero regressions on GQA/MoE/ViT, and validated FineWeb-Edu 10BT multi-GPU throughput.

### Phase 2 — Paper 2 Flagship FineWeb-Edu 10BT Campaign (~3–4 days)
1. **LR Calibration Pass on FineWeb-Edu `dev.bin`:** Short 3-point LR sweeps for each baseline (`AdamW`, `Muon`, `TurboSOAP`, `Shampoo`, `SpikeFlatKL`) at `109M` and `417M` (using `109M → 417M` measured transfer law to pick tight 2-point bracket at `1.3B`).
2. **`109M` Chinchilla (`2.2B` tok) × 3 seeds** across all 5 optimizers (parallelized across 8 GPUs; `~6–8h` per batch).
3. **`417M` (`4.2B–8.3B` tok) × 2 seeds** across `AdamW`, `Muon`, `TurboSOAP`, `SpikeFlatKL` (8× GPU DDP/FSDP2 per run or 4× GPU × 2 runs; `~12–18h` per run) + `lm-eval` zero-shot evals + single-pass `sealed_test` eval.
4. **`1.1B–1.3B` GQA (`8B–10B` tok) × 1 seed** on 8× RTX 5090 (`AdamW` vs. `Muon` vs. `TurboSOAP` vs. `SpikeFlatKL`) + `lm-eval` + `sealed_test` eval.
5. **Isolated unloaded systems & `7B / 70B` microbenchmark table** (`~2h`).

### Phase 3 — Paper 1 Completion & Systems Polish (~1–2 days)
*(Many `417M` / `1.3B` `AdamW` & `TurboSOAP` runs from Phase 2 are directly shared!)*
1. Add `seed = 208` to 109M 10k arsenal confirmation (`3` seeds total).
2. Complete isolated unloaded `d = 768 → 8192` QR/Procrustes/subspace_L timing & numerical stability matrix.
3. Run 417M 2-seed structural factoring matrix (`fused SOAP`, `unfused FastQR10`, `split_qkv_one_sided`, `subspace_L_core_res`, `unfused ProcrustesSOAP`) on FineWeb-Edu.

### Phase 4 — Proofs, Reproducible Artifacts, Drafting & Panel Review (~2–3 days per paper)
1. Write crisp formal proofs for Propositions 1–3 (Paper 2) and precision/structured-`V` bounds (Paper 1).
2. Freeze raw JSON/NPZ outputs under `reports/`, generate `evidence.json`, deterministic matplotlib figures, and LaTeX tables via `build_artifacts.py --check`.
3. Draft Paper 2 first (highest impact), run adversarial multi-reviewer panel audit (`research/reviews/`), tighten any weak claim, then finalize Paper 1.
