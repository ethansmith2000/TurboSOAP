# Independent Review Synthesis — arXiv Technical Report (`2026-12-08`)

**Manuscript Reviewed:** [`paper/arxiv_202612/`](../../../paper/arxiv_202612/) (*Tracking Eigenbases on Tensor Cores: Fast Full, Top-$k$, and Low-Rank Preconditioning for Large-Scale Transformers*, 18 pages).  
**Reviewers (independent, parallel, read-only):**
- **Claude `fable5.2`** ([REVIEW_fable5.2.md](REVIEW_fable5.2.md), 3,528 words, 78 turns, `is_error=False`)
- **Codex `gpt-6.2-astra`** ([REVIEW_gpt-6.2-astra.md](REVIEW_gpt-6.2-astra.md), 4,723 words, 19 web searches + 4 PNG figures inspected)

**Guardrail Check:** Neither reviewer modified any repository file (`bf16_soap.py`, `paper/overleaf/`, and `paper/arxiv_202612/` untouched). Every Tier-A claim below has been independently verified against [`procrustes_soap.py`](../../../procrustes_soap.py), [`spikeflat_kl.py`](../../../spikeflat_kl.py), [`train_fineweb.py`](../../../train_fineweb.py), [`benchmarks/bench_paper_systems.py`](../../../benchmarks/bench_paper_systems.py), [`stats_manifest.json`](../../../paper/arxiv_202612/stats_manifest.json), and web search.

---

## 1. Strong Consensus: What Survived Unscathed

Both reviewers independently confirmed:
1. **All core numbers in Tables 3, 4, 5, 6, and 8 reproduce `stats_manifest.json` and the archived JSONs** (including the 417M paired deltas `-0.0063` for 1-sided TurboSOAP, `-0.0040` for SpikeFlat-KL `r=768`, `-0.0005` for `s206` SubspaceCoreRes, the 31.8% / 67.9% / 63.3% matrix-state reductions, and the isolated `4.72× / 9.77×` Procrustes speedups vs. Householder at `d = 4096 / 8192`).
2. **All three analytical propositions (Props. 4.1, 4.2, and 4.3) are mathematically valid** in their ideal statements (with small sharpenings and clearer code-departure disclosures recommended).
3. **The arXiv report stands cleanly on the existing runs** — zero new GPU experiments are required to fix every publication-critical issue.

---

## 2. Tier A — Verified Must-Fix Code-vs-Paper, Math & Number Errors

Every item below was independently flagged by **both** reviewers (unless noted) and **verified directly in source code**:

1. **SpikeFlat-KL equations & 124M `zero-V` vs. 417M `sandwich` attribution (`[VERIFIED]` — `spikeflat_kl.py:125-181`, `sections/04_partial_and_lowrank.tex`, `sections/05_scaling_and_frontier.tex`, `sections/00_abstract.tex`):**
   - **Wrong exponent:** Draft §4.2 writes $-1/4$ powers, whereas `spikeflat_kl.py:179–180` applies **inverse square roots (`-1/2`)** to the coupled covariance eigenvalues: $w_t = (t + \delta)^{-1/2}$ and $w_i = (\max(\ell_i, t) + \delta)^{-1/2}$. Also use distinct symbols for covariance tail eigenvalue $t$ vs. inverse-root tail weight $w_t$.
   - **Wrong sandwich notation:** Draft §4.2 writes $D^{1/2} (P_L M_t P_R) D^{1/2}$ (wrong matrix dimensions for $mn \times mn$ diagonal $D$ and says "both outer sides"). Actual code (`spikeflat_kl.py:129–140`) forms $H_v = (\sqrt{\hat V} + \epsilon)^{-1/2}$ entrywise and applies $U = H_v \odot [P_L (H_v \odot \hat M) P_R]$ (one factor *before* $P_L \cdot P_R$, one *after*), followed by per-matrix RMS capping (`rms_cap = 1.0`).
   - **Undisclosed coupled sketch & gauge balancing:** `spikeflat_kl.py:145–154, 215–221` sketches the coupled whitened statistic $(H P_R)(H P_R)^\top Q_L / n$ and $(P_L H)^\top (P_L H) Q_R / m$ (where $H = G/(\sqrt{\hat V} + \epsilon)$ in sandwich mode, or raw $G$ in zero-$V$ mode), tracks their coupled trace EMAs, and applies reciprocal gauge rebalancing—not an EMA of raw $G G^\top Q$ and $\|G\|_F^2$.
   - **Conflated 124M variant:** The 124M headline `3.0400` (`sf_r384_zeroV`) is the **zero-$V$** variant (`adam_sandwich=False`, `579 MiB` = BF16 $M$ + thin sketches, no $V$ tensor and no Adam sandwich), whereas `sf_r192_sand` (`3.0477`) and both 417M arms (`2.7798`, `2.7761`) use the sandwich (`adam_sandwich=True`). Fix abstract, §5.2 (`05:17`), Prop. 4.3 scope, and Appendix A.2 accordingly.

2. **ProcrustesSOAP tail-update equations (`[VERIFIED]` — `procrustes_soap.py:293-336`, `sections/04_partial_and_lowrank.tex`):**
   - Draft §4.1 prints $P_c = (I - Q_1 Q_1^\top) U_1$ and claims Step 1 projects out $Q_1$ before `sCholQR3`. That formula would keep $Q_{2,\mathrm{new}}$ inside $\operatorname{span}(Q_2)$ (losing orthogonality to $U_1$) and contradicts $T_{21} = -X R_p^\top$.
   - Replace with the exact implemented equations:
     $$Z_1 = C_t Q_1,\quad U_1 = \operatorname{sCholQR3}(Z_1),\quad M_o = Q_1^\top U_1,\quad R_p = \operatorname{polar}(M_o),\quad S_0 = R_p^\top M_o,$$
     $$X = Q_2^\top U_1,\quad W_1 = X (I + \operatorname{sym} S_0)^{-1},\quad P_c = U_1 + Q_1 R_p,\quad Q_{2,\mathrm{new}} = Q_2 - P_c W_1^\top.$$
   - Note what the Frobenius guard bounds: $\|U_1^\top Q_{2,\mathrm{new}}\|_2 \le \frac{1}{2}\|S_0 - S_0^\top\|_F$ when $\sym(S_0) \succeq 0$ (an upper bound, not "exact"), and drop the "O(k)-inflated" explanation since both row-sum and Frobenius sit within $\sqrt{k}$ of spectral norm. Also clarify `s_dmin >= -orth_tol` and `tf32_z1=True`.

3. **Full-basis QR pipeline, shifts, guard & `cuSOLVER` scope (`[VERIFIED]` — `procrustes_soap.py:143-165, 380-435`, `sections/03_full_basis_tracking.tex`):**
   - `BCGS2` (8-panel blocked classical Gram–Schmidt with 2 projection passes and per-panel `sCholQR3`) is the **primary** full-refresh algorithm, not a fallback.
   - Actual column-norm clamp is `1e-30` (not `1e-12`); shifts are `max(1e-5, 2.5e-7 * sqrt(n) * k), 1e-6, 0` (not `max(1e-6*max A_ii, eps*||Z||_F^2)` + two unshifted); acceptance guard is $\|Q^\top Q - I\|_\infty < 10^{-2}$ in FP32 (not normalized Frobenius `< 1e-3`); full-refresh sort key is Rayleigh quotients $\diag(Q^\top C Q)$ (`V.sum` is used only to select the Procrustes head panel).
   - Cold init uses `torch.linalg.eigh` and failed QR lanes fall back to **Householder QR** (`torch.linalg.qr`), so scope "eliminating `cuSOLVER`" strictly to the **steady-state non-fallback refresh path**. Also clarify BF16 `C` loses *mantissa precision*, not exponent dynamic range, and distinguish strict-FP32 (`allow_tf32=False`) orthogonalization from BF16 Tensor-Core GEMMs.

4. **Specific Factual / Numeric / Table Errors (`[VERIFIED]`):**
   - **Abstract (`00_abstract.tex`):** Remove untraceable `"3.4× at 1.2B–417M 1-sided"` (actual 1-GPU optimizer speedups vs. RegularFP32SOAP are `9.5×` at 124M and `5.6×` at 417M, corresponding to `1.11×` whole-step speedup).
   - **Introduction (`01_introduction.tex`):** `"make five contributions"` precedes only **4** bullets; `"3.69×–4.59×"` for 7B/70B should be `3.92×–4.59×` (`3.69×` is 124M/417M).
   - **124M Muon claim (`05_scaling_and_frontier.tex:17`):** Drop `"all basis-tracking methods outperform Muon"` — `sf_r192_sand` (`3.0477`) trails Muon (`3.0453`).
   - **70B SpikeFlat-KL ratio (`06_discussion_and_limitations.tex:10`):** `0.63×–0.95×` should be **`0.56×–0.95×`** (`284.5 / 510 = 0.56×` at 70B).
   - **Thin `sCholQR3` rank (`tables_generated.tex` Table 6 caption & `04_partial_and_lowrank.tex:56`):** The `3.35 / 4.50 ms` benchmark uses `s = min(1024, d/2) + 32 = 1056` columns (`bench_paper_systems.py:320`), NOT `r = 512`, and times standalone thin `sCholQR3` rather than `SubspaceCoreRes` (whose full step is `2,146 ms` vs. `1,751 ms` for 1-sided TurboSOAP at 7B).
   - **Table 6 `"OOM"` label (`build_stats_and_tables.py:444`):** `RegularFP32SOAP` at 7B/70B was **unmeasured** (not OOM-tested in `bench_paper_systems.py`), while `subspace_l_r512` at `1.2b_gqa` *did* OOM (`status: "oom"`) and should be disclosed.
   - **Appendix A.2 byte formulas & GQA analytical counts (`07_appendix.tex:48-50`, `bench_paper_systems.py:201-206`):**
     - `SubspaceCoreRes`: actual state is $4mn + 6d_{\mathrm{model}}^2 + 4d_{\mathrm{model}}r + 6d_{\mathrm{ff}}(r+32)$ (matching `3,510 MiB` at 417M; omitted $4d_{\mathrm{model}}r$ and oversampling $+32$).
     - `TurboSOAP 1-sided`: clarify that attention matrices stay 2-sided and only axes exceeding `max_precond_dim` are pruned (reproducing `3,078 MiB`).
     - `SpikeFlat-KL`: separate zero-$V$ (`2mn + ...`) from sandwich (`4mn + ...`), and note `bench_paper_systems.py:201-206` slightly overcounts narrower GQA K/V axes (`6.01 → 5.97 GiB` at 1.2B, `26.61 → 26.52 GiB` at 7B, `284.5 → 284.27 GiB` at 70B).
   - **Ladder R1→R2 attribution (`03_full_basis_tracking.tex:35`):** Disclose that R1→R2 switches from eager per-parameter `RegularFP32SOAP` (world-coordinate FP32 momentum) to batched compiled `TurboSOAP` (rotated BF16 momentum), so the `1.35×` speedup bundles batching/compilation with BF16 storage.
   - **915M routing & fallback counts (`05:30`, `07:72`):** Clarify that the 915M arms use `soap_mode=two_sided` + `max_precond_dim=4096` (attention 2-sided, MLP 1-sided). Say "zero **Procrustes panel** fallbacks on pure-score runs" (not "eliminated all fallbacks", since 1–13 QR fallbacks still occur), and withdraw causal attribution of the `3.1832 → 3.1815` CE shift to the guard alone (world size also changed `1 → 4`).
   - **Bibliography (`references.bib` & `02_related_work.tex`):**
     - Fix **`Cameron Musco → Christopher Musco`** in `amsel2025polarexpress` (verified via arXiv `2505.16932`).
     - Fix `nam2026foam` text in §2: it is frequency/operator-error adaptive damping for stale Shampoo, **not** "state-folding".
     - Fix `BCGS2` naming in §2/§3: panel-blocked classical Gram–Schmidt with reorthogonalization (not "Björck–Golub").
     - Add missing `APOLLO` citation (`arXiv:2412.05270`) and fix KL-Shampoo's `-1/2` power summary in §2.

---

## 3. Tier B — High-Value Exposition, Math Sharpening, Table & Figure Polish (Zero GPU Runs)

1. **Math sharpenings & scoping (Props. 4.1–4.3 & §4.1):**
   - Prop. 4.1: sharpen $\|C\|_2 \to \|C(I - Q Q^\top)\|_2$ (free tightening via idempotency) and note it is a one-step ideal bound.
   - Prop. 4.2: note Rayleigh quotients are jointly optimal for the diagonal head given fixed $Q$; change "$\tau^\star$ is recovered" to "the residual trace mean is estimated".
   - Prop. 4.3: simplify the Appendix Araki citation directly to $(B^{1/2} A B^{1/2})^2 \preclog B A^2 B$, change "strictly more concentrated" → "weakly more concentrated (equality iff $A$ and $B$ commute)", identify $T = H^{-1/2}$ for $H = B^{-1} A^{-2} B^{-1}$, and clarify positive inner product is with momentum $M$ (not gradient descent on $G$).
   - `V.sum` Rayleigh identity: state it holds per step in both 2-sided and 1-sided SOAP, and becomes an approximation across refreshes/when $\beta_2 \neq \text{shampoo\_beta}$ (change `"we prove equals"` → `"instantaneous identity; cheap tracking score across refreshes"`).
   - Overclaim sweep: tone down `"prove loss-invariant"` / `"fully reproduces"` (1-seed 4k LR control), `"essential for quality/speed"` in Table 2 (no ablation removing transport), `"two-axis synergy"` (separate arms; call it `"two-axis complementarity / speed–quality tradeoff"`), and `"open realization"` (since no repo link is included yet).
2. **Tables, Statistical Clarity & Reproducibility:**
   - Show paired eval SEs clearly alongside seed SDs (distinguishing within-seed window SE from cross-seed SD), note `n=1` explicitly for 124M RegularFP32SOAP and 417M SubspaceCoreRes, remove signed `-0.0000` in Table 5 and `0.0000` SD rounding in Table 4, disclose the off-grid 417M LR choice and that extra 124M sweep arms also have sealed evals on disk, and record world sizes (`1/2/4/8`).
   - Complete Table 7 (grad clip `1.0`, warmup `120–500`, cosine min ratio `0.1`, aux AdamW `(0.9, 0.999)` without weight decay, matrix AdamW CLI default `(0.95, 0.95)` note, Muon/WarmShampoo definitions), add `refresh` fallback column to Table 8, and cite Table 2 + Appendix A.2–A.4 from main text.
   - Disclose benchmark provenance cleanly: single-matrix synthetic Wishart-plus-ridge refresh (noting Householder wins for $d \le 2048$ and amortized `p10/q50` gain is `2.2× / 3.2×`), frozen synthetic gradients at 7B/70B, and end-to-end whole-step throughput (`1.11×`) next to optimizer-only speedups.
   - Define every shorthand on first use (`s206` → seed 206, `zero-V`, `sand`, `w=256`, `trans_Y`, `PE10`, `QR10`/`QR50`, `FQ Dev CE`, `wide4k` vs. `417M 4k`) and unify method typography (roman for method names, monospace for literal flags).
3. **Figures 1–4 visual fixes (`make_figures.py`):**
   - **Fig. 1:** Rename `RegFP32SOAP (1s)` → `RegFP32SOAP (1 seed)` (eliminating `1s` = `one-sided` confusion!), move `BF16 AdamW` labels clear of the dashed `FP32 AdamW` line, label both reference lines cleanly, and retitle "Loss–State Comparison" (or draw nondominated frontier).
   - **Fig. 2:** Separate R0/R3 callouts cleanly in (a); change (b) y-label to `Single-Matrix Refresh Time (ms, log scale)` with categorical-spacing note and disclose Householder winning for $d \le 2048$.
   - **Fig. 3:** Separate Procrustes/SubspaceCoreRes boxes cleanly in (a) with `Δ` / `±` (labeled as 1 paired eval SE, seed 206); in (b) place each `7B` label cleanly on its own bar without crossing the `1.0×` line, using the corrected GQA SpikeFlat-KL analytical values.
   - **Fig. 4:** Match inset titles to actual ranges (`13.5k–16.8k`, `26.5k–32k`, or expand to true final quarters `12.6k` / `24k` with 124M y-max `3.128` so AdamW isn't clipped), and note single-seed curves.

---

## 4. Tier C — Optional Future Experiments (Non-Blocking for arXiv Close-Out)

Neither reviewer considers these required to post a solid, honest arXiv technical report, though they list them as natural next research items:
- Combined `Procrustes + SubspaceCoreRes` arm on `915m_wide4k` (~25 min on 2 GPUs).
- Matched `zero-V` vs. `sandwich` ablation at equal rank (124M/417M).
- Multi-seed (`n=3`) full-horizon LR sweep for RegularFP32SOAP (including `sqrt(2)×` LR) + 417M Muon/WarmShampoo.
- Direct diagnostic measurements of post-BF16 $\|Q^\top Q - I\|_F/\sqrt{d}$, principal angles, and no-transport ablations.
