# Panel Synthesis — `TurboSOAP` & `SpikeFlat-KL` Research Program Audit (2026-12-07)

**Independent Reviewers (read-only, web-enabled, `xhigh` effort):**
- **`claude-fable-5-2` (`fable5.2`):** [`REVIEW_fable5.2.md`](REVIEW_fable5.2.md) — `1,242.2s`, `55` turns, `3,010` words (`0` server `web_search_requests` logged in JSON telemetry; verified 16 arXiv links in text).
- **`gpt-6.2-astra`:** [`REVIEW_gpt-6.2-astra.md`](REVIEW_gpt-6.2-astra.md) — `64` web searches, `44` file/MCP reads, `5,292` words, independently verified archived loss arrays & JSONs from commit `5c3d8be`.
- **Brief:** [`BRIEF.md`](BRIEF.md) — zero repo code or report files were modified by either reviewer.

---

## 1. Overall Panel Verdict

Both reviewers converged independently on a **clear, sharp verdict**: **do not submit `SpikeFlat-KL` right now as an "oral-candidate SOAP-beater with sub-AdamW memory"** — `gpt-6.2-astra` scores it **Weak Reject** as currently proposed and **TurboSOAP** **Major Revision**, and `fable5.2` independently agrees that the flagship framing currently overclaims against its actual statistical and systems evidence. At the same time, **every major gap they found is specific and repairable** before drafting.

---

## 2. High-Confidence Consensus Findings (Verified Against Repo Code & Data)

### 2.1 Statistical Unit-of-Analysis Bug ("σ Inflation")
Both reviewers caught the exact same statistical flaw and independently recomputed the seed-level numbers (verified directly against our archived JSONs/NPZs):
- Our `z`-scores (`-5.41σ` at 124M, `-9.29σ` at 417M) divide paired differences by **per-window evaluation SE** over fixed contiguous `sealed_test.bin` windows (`n = 4,096` shared across seeds), treating correlated window evaluations as independent training draws.
- Evaluated at the **seed level** (the actual unit of stochastic training optimization):
  - `124M sf_r384_zeroV − turbosoap`: per-seed `ΔCE = [-0.0028, 0.0000, -0.0008]` → mean `-0.0012`, **seed SD = `0.0014`**, $t = -1.42$ ($\text{df}=2$, $p \approx 0.29$) → **statistically a tie**.
  - `417M turbosoap − sf_r768_w256_sand`: per-seed `ΔCE = [-0.00055, -0.00402]` → mean `-0.0023`, **seed SD = `0.0025`**, $t = -1.32$ ($\text{df}=1$, $p \approx 0.42$) → **also within run-to-run seed variance** (meaning **Puzzle A's "reversal" is mostly seed noise + transient early lead**, confirmed by `s206` tying at `12k–32k` while `s207` diverged by `8k` and stayed flat).
  - `417M sf_r768_w256_sand − regular_soap`: per-seed `ΔCE = [-0.00426, -0.00373]` → mean `-0.0040`, **seed SD = `0.00038`**, $t = -15.08$ ($\text{df}=1$, $p \approx 0.04$) → **highly reproducible improvement over stock FP32 SOAP**.
  - `417M sf_r768_w256_sand − sf_r384_w256_sand`: per-seed `ΔCE = [-0.00370, -0.00367]` → **rock-solid rank effect across both seeds**.
  - `124M sf_r384_zeroV − muon`: per-seed `[-0.0062, -0.0042, -0.0055]` → $t = -9.05$ ($\text{df}=2$, $p \approx 0.01$) → **real advantage at 124M**.
- **Actionable fix:** Never report window-pooled `z`-scores as optimizer-vs.-optimizer significance. Report **per-seed deltas**, **seed mean ± SD** (add more seeds where $n=2$ or $3$ sits on a tight margin), and separate **eval block-bootstrap SE** (over contiguous blocks of windows since consecutive windows are unshuffled).

### 2.2 Critical Prior Work Missing From Our Framing
Both reviewers flagged major 2024–2026 papers that directly overlap our two projects:
1. **`Pro-KLShampoo` ([Sun & Wei, 2026, `arXiv:2605.06316v1`](https://arxiv.org/html/2605.06316v1)) — discovered by `gpt-6.2-astra`:** Explicitly identifies spike-and-flat spectra in KL-Shampoo, derives restricted KL, tracks a subspace + scalar complement up to 450M params, keeps dense small-side factors while compressing the large side + orthogonalizing the complement, and compares scalar complements & COSMOS in the appendix! **Without citing and running a common-harness comparison against `Pro-KLShampoo`, a Paper 2 reviewer will ask what two-sided sketching + world `V^{-1/4}` sandwich adds.**
2. **`FOAM` ([Yu et al., NeurIPS 2026, `arXiv:2611.16905`](https://arxiv.org/abs/2611.16905)) — flagged by both reviewers:** Input-side-only SOAP with factored second moments, scaling `124M–760M` with half the state and Muon-class speed. Directly overlaps `TurboSOAP`'s one-sided path and contradicts our early `109M` factored-`V` retirement — must be tested head-to-head in Paper 1. *(Also disambiguate from the other two `FOAM` papers: state-folding `2512.07112` and Shampoo damping `2606.02365`.)*
3. **`COSMOS` ([Liu et al., ICLR 2026, `arXiv:2502.17410`](https://arxiv.org/abs/2502.17410)) & `Sketchy` ([Feinberg et al., NeurIPS 2023, `arXiv:2302.03764`](https://arxiv.org/abs/2302.03764)) — flagged by both reviewers:** `COSMOS` tracks leading eigenspace with adaptive moments + Muon on the complement; `Sketchy` sketches two-sided Shampoo factors via Frequent Directions + scaled identity tail. Both must be cited and compared cleanly at `124m` (and `KL-Shampoo` `arXiv:2509.03378` included at full `16.8k` horizon, not just `4k` OWT).
4. **Protocol rigor benchmarks ([Wen et al. ICLR 2026 `arXiv:2509.02046`](https://arxiv.org/abs/2509.02046); [Hyperball `arXiv:2606.16899`](https://arxiv.org/abs/2606.16899); [Wang & Aitchison `arXiv:2405.13698`](https://arxiv.org/abs/2405.13698)):** Highlight that AdamW tuning + `lr × wd` timescale interactions regularly erase apparent `1.3–1.4×` optimizer gains if left asymmetric.

### 2.3 Real Methodology, Formula & Implementation Bugs Caught and Verified
We checked every item below directly in our codebase — **100% confirmed**:
1. **Analytical SOAP state bug (`benchmarks/bench_paper_systems.py#L177`):** Script used `4*(2mn + m^2 + n^2)` instead of `4*(2mn + 2m^2 + 2n^2)` (forgetting `Q_L, Q_R`), undercounting hypothetical full FP32 SOAP at `1.2B / 7B / 70B`: true matrix-only values are **`31.02 / 165.42 / 2,341.25 GiB`** (not `19.47 / 103.84 / 1,425.62 GiB`).
2. **`ProcrustesSOAP` benchmark misconfiguration (`bench_paper_systems.py#L108, L405, L418`):**
   - On `417M`, `warmup=12, timed=20` timed steps `13..32`, **skipping the scheduled `qr_freq=50` reset** — so `82.9 ms` is NOT the amortized `proc10/qr50` latency!
   - On `7B/70B`, passing `--soap-max-precond-dim 4096/8192` put `up/gate/out` into `ProcrustesSOAP._step_one_sided_group` (an **uncompiled eager per-parameter loop** using Householder QR), giving `48.50 / 525.94 GiB` (one-sided, not `113.5 / 1,628.4 GiB` 2-sided!) and `95.0 s` slow runtime at 70B!
3. **417M `sf_r768` vs. controls `world_size` mismatch (`train_fineweb.py`):** `sf_r768` ran on `4-GPU DDP` (`g1` hash `7e67c76101` / `21f4753f43`) while all other 417M arms ran on `1 GPU` (`6598c8f359` / `09159b517b`). So the "bit-identical gradient hash" parity did **not** hold across the `417M` `sf_r768` comparison!
4. **"Sub-AdamW memory" & "`O(d·r)`" precision/asymptotic caveats:**
   - Calling `SpikeFlat-KL` (`2,468 MB` at `417M`, storing BF16 `M, V` + BF16 `Q` + FP32 `Y`) "0.95× AdamW" compares BF16 moments against **FP32** AdamW (`2,592 MB`), saving only **`0.12 GiB` peak VRAM (`14.44` vs `14.56 GiB`)**. Against **BF16-state AdamW** (`1,296 MB`), `sf_r768` is **`1.90×`**, `turbosoap_1side` is **`2.37×`**, and `Muon` is **`0.50×`** (`12.66 GiB` peak VRAM)!
   - Best-quality `SpikeFlat-KL` uses **`r = d/2`** (`O(d²)` on `d×d` attention, albeit with smaller constant factor), whereas constant-rank `r = 512..1024` (`7B/70B` table) extrapolates to `r/d = 3–12%` with **zero quality validation** below `r/d = 0.25`.
5. **Omitting `417M Muon` & asymmetric baseline LR/WD tuning:**
   - Omitting `Muon` (`0.25×` FP32 AdamW state, lower peak VRAM than every arm) at `417M` is a **weak-reject magnet** for Paper 2.
   - `AdamW` was tuned only at `1.5k–2k` steps (`1` LR at full horizon); `regular_soap` at `417M` `1.5k` was best at its top boundary (`4.0e-3`) yet ran at `1.8e-3` at `32k`; and fixed `wd = 0.10` gave `3×` weaker cumulative shrinkage `∏(1 - η_t λ)` on `AdamW` (`0.348` at `6e-4`) vs `SpikeFlat/TurboSOAP` (`0.060` at `1.6e-3`) and `regular_soap` (`0.042` at `1.8e-3`)!
6. **Code issues verified (`spikeflat_kl.py`, `train_fineweb.py`, `procrustes_soap.py`):**
   - `spikeflat_kl.py:752, 128`: Cold-init seeds `V = (1 - β₂)g₀²` and `M = 0` and skips update, so at `age=1`, `V` has 2 samples (`β₂(1-β₂)g₀² + (1-β₂)g₁²`, total weight `1 - β₂²`) divided by `1 - β₂¹` (`1.95×` over-estimate early!).
   - `spikeflat_kl.py:48-73`: Woodbury `Q^T x` is cast to `BF16` (`_apply_woodbury_*`) and added to FP32 `τ x`, risking relative error `~2⁻⁸ τ / w_i` along spikes when condition ratio is large.
   - `train_fineweb.py:1419`: `set_float32_matmul_precision('high')` makes "FP32 SOAP" run non-QR matmuls in **TF32**, not IEEE FP32 (so Paper 1's ladder compared BF16 vs TF32 on ordinary steps!).
   - **Ladder Rung 1→2 attribution:** `RegularFP32SOAP` keeps `M` in **world frame** (`v_policy` JSON field also still recorded default `'perm'` on `turbosoap`!), whereas `TurboOneSidedSOAP` stores `M` in **eigenbasis frame** and adds batching/`torch.compile` — so Rung 1→2 bundled frame + compilation + precision.
   - **Minor `train_fineweb.py` traps:** `TurboOneSidedSOAP` inherits base `state_dict` so `self.call` resets on resume (`age=0`); `WideCapSpikeFlatKL` doesn't serialize `wide_rank_cap`; `TurboOneSidedSOAP` fallback when `both dims > max_precond_dim` preconditions `right` instead of falling back to `AdamW`.
   - `procrustes_soap.py:290`: Guard comment claims `S = R_p^T M_ov` PSD check via `cholesky_ex(I + S)` — actually `I + S ≻ 0` only certifies eigenvalues of `S` are `> -1`, not `≥ 0`.

### 2.4 Theory Strengthening (Agreed by Both Reviewers)
- **Prop 1 (SPD Sandwich):** State explicitly on `vec` space with parentheses: `H = D (P_R ⊗ P_L) D` is congruent to `P_R ⊗ P_L` (self-adjoint & SPD for exact SPD factors), giving ⟨`M, H M`⟩ > 0 (not descent for raw `G` under momentum/clipping/WD). **Upgrade suggested by `fable5.2`:** Using Araki's log-majorization (`S = B^{1/2} A B^{1/2} ≺_log (B A² B)^{1/2}`), prove the sandwich preserves exact determinant while strictly compressing spectral condition number! Also state the BF16 orthogonality guard threshold `||Q^T Q - I||` vs FP32 guard.
- **Prop 2 (Flat Tail):** Name **Forward KL** `D_KL(N(0, C) || N(0, C_hat))` explicitly and cite **Tipping & Bishop (1999)** (Probabilistic PCA), noting it is **conditional** (fixed orthonormal `Q`, fixed head eigenvalues, per factor) — drop `"Ledoit-Wolf"` (which shrinks the whole spectrum) and avoid calling the Woodbury spectral formula "Woodbury".
- **Prop 3 (`trans_Y` & Guard):** Bound transport residual `||Y Q^T U - C U||_2 <= ||E||_2 + ||C||_2 sin θ_max` explicitly through the EMA, distinguishing **computed FP32 Gram error** from **stored BF16 orthogonality**.
- **Paper 1 structured `V`:** Clarify it is a **mean-field** approximation (tail off-diagonal mass is lumped onto the tail diagonal, preserving total trace only in exact arithmetic; `ProcrustesSOAP` tests allow 2% mass error), and analyze BF16 `C` EMA dead-zone (`1 - β_C`) vs `U_LP` stalling.

---

## 3. Where `fable5.2` and `gpt-6.2-astra` Disagree

1. **Merge vs. Keep 2 Papers:**
   - **`fable5.2` leans Merge into 1 strong frontier paper** (or if split, publish **`TurboSOAP` Systems FIRST** and `SpikeFlat-KL` second as a *"rank study: how much curvature rank does LLM pretraining need?"*), arguing `SpikeFlat-KL` has no clear Pareto dominance over `TurboSOAP` + `Muon` yet and `FOAM` occupies the 1-sided SOAP niche.
   - **`gpt-6.2-astra` favors Keeping the 2-Paper Split** *provided* each paper gets its decisive missing experiment (**`Pro-KLShampoo` + `417M Muon` + `KL-Shampoo`** for Paper 2, reframing Paper 2 as *"How much two-sided KL preconditioning can a fixed state budget buy?"*; and **`FOAM` + matched-backend batched FP32 + `d ≥ 4096` `Procrustes` test** for Paper 1), falling back to **1 unified frontier paper** only if those experiments are infeasible.
2. **Urgency of Replicating `124M` Full Horizon vs. `417M` Compute:**
   - **`fable5.2`** prescribes **`~260 GPU-hours` mostly at `124m`** first (seeds `209–210`, `AdamW` BF16-state + full LR×WD grid, `KL-Shampoo`, `COSMOS`, `FOAM`, FP32 `SpikeFlat`, `sf_r384_sand` + `sf_r192_zeroV` 2×2 factorial) *before* deciding split vs merge.
   - **`gpt-6.2-astra`** prioritizes **`417M Muon` (32k × 2 seeds) + `sf_r768` 1-GPU parity replay + `Pro-KLShampoo` comparison** first because `417M` is where the paper's flagship scale claims sit, alongside auditing `Procrustes` at `d ≥ 4096`.
3. **Value of `ProcrustesSOAP` in Paper 1:**
   - **`fable5.2`** says send `Procrustes` to the appendix unless a shallow `d_model = 4096` run beats `QR` on time-to-CE.
   - **`gpt-6.2-astra`** agrees `1-sided FastQR10` (with 2-sided attention + 1-sided MLP) is the main Paper 1 takeaway, keeping `Procrustes` as a conditional wide-factor solver **if** fixed timing & real `d ≥ 4096` runs show net end-to-end gain.

---

## 4. Clean Prioritized Next-Steps Decision Menu (No Further Work Done Without User Approval)

### Tier A — Critical Credibility Repairs (Must Do Before Locking Claims / Drafting)
1. **Statistical & table cleanup (0 GPU hours):**
   - Replace per-window `z`-scores with **per-seed deltas + seed mean ± SD + block-bootstrap eval SEs** across every table.
   - Fix `regular_soap` analytical byte formula (`4*(2mn + 2m^2 + 2n^2)` → `31.02 / 165.42 / 2,341.25 GiB`), label MiB/GiB vs GB accurately, **add BF16-state AdamW memory row** (`1,296 MB` at `417M`, `21.1 GB` at `7B`), stop claiming `"strict O(d·r)"` for `r = d/2` runs, and log full `summary.json` hyperparams + git SHA + effective `v_policy`.
   - Fix `spikeflat_kl.py` cold-init `V` `bc2` (`age=1` mismatch) & `train_fineweb.py` resume (`TurboOneSidedSOAP.call`, `WideCap` metadata) + fallback when both dims `> max_precond_dim`.
2. **`417M` Flagship Frontier Completion (~30 GPU hours single-run or `4+4` DDP):**
   - Run **`417M Muon` (`32k` × 2 seeds `206, 207`)** with calibrated LR/aux on `dev.bin` → `sealed_test.bin`.
   - Run **matched-layout parity check** (`sf_r768` on 1-GPU `s206` OR `turbosoap` on 4-GPU `s206` with cross-rank hash assert) to eliminate the `world_size = 4` vs `1` confound.
3. **Prior-Work Disambiguation Runs (`124m` `16.8k` +/or `417M` `4k`):**
   - **`Pro-KLShampoo` (`arXiv:2605.06316`)** vs. **`COSMOS`** vs. **full `KL-Shampoo` (`arXiv:2509.03378`)** vs. **`SpikeFlat-KL`** (`124m` `2.2B` tok at matched state/rank; also unconfound `sf_r384_sand` vs `sf_r384_zeroV` + `sf_r192_zeroV`).
   - **`FOAM` (`arXiv:2611.16905`)** vs. **`TurboSOAP`** (`124m` / `417M`) + **true IEEE-FP32 (TF32=off) batched rung** in the Paper 1 telescoping ladder.
4. **LR × `wd` Sensitivity Audit:** Test `AdamW` at full `16.8k` (`124m`) / `32k` (`417M`, second LR) + `lr·wd`-matched pairs on `SpikeFlat`/`TurboSOAP` so gains aren't confounded by `3×` effective shrinkage differences.
5. **Re-benchmark `ProcrustesSOAP` cleanly (Paper 1):** Time full 50-step `p10/q50` cycles with `use_cudagraphs=True` (fixing the `warmup=12, timed=20` bug and 70B `max_precond_dim` bug), log cause/layer per fallback in the 111-fallback arm, and test one real `d_model = 4096` shallow model (`2k–4k` steps) to adjudicate whether `Procrustes` stays headline or appendix.

### Tier B — High-ROI Polish (After Tier A)
- Evaluate existing frozen `417M` checkpoints on `val_long_sealed_test` + fixed downstream zero-shot tasks.
- Add seeds `209–210` at `124m` for `turbosoap`, `sf_r384`, `muon` if planning to keep any fine `124m` ranking claim.
- Run a `124m` / `417M` 1-seed **MLP-only `adam_sandwich`** dev pilot (removes `216 MiB` of dense attention `V` buffers!).
- Only run **`1.2b_gqa` FineWeb-Edu** once the `417M` frontier (incl. `Muon` + `Pro-KLShampoo`) is settled, paired with a matched competitor.

### Tier C — Skip This Cycle
- BF16 master weights; speculative `7B/70B` latency/quality claims without scale-appropriate `r/d` validation; chasing `+0.0023` CE via repeated `1.5k–4k` tuning on `417M`; broad `WSD` or `WarmShampoo` grids; short `3k–4k` OWT MoE/GQA/ViT probes presented as full-horizon generality claims (either run full horizon or scope strictly as stability/early-training smoke tests).
