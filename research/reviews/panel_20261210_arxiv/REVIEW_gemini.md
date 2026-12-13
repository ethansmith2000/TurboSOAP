<!-- PROVENANCE HEADER
Reviewer: gemini-research-subagent (independent read-only subagent inspecting LaTeX, code, manifest, figures, and all 33 rendered PDF pages)
Subagent ID: c81c6b52-441b-4eed-af3c-70a3eab48f23
Completed: 2026-12-10T22:00:53Z
Status: completed (read-only, anti-anchored)
-->

# Independent Content & Presentation Review — *Online Eigenbasis Tracking: Full, Top-$k$, and Low-Rank Subspace Preconditioning* (33 pp., `arxiv_202612`)

---

## 1. Executive Verdict (Content + Presentation)

- **Technical / Scientific Verdict — Strong, Honest Contribution with Fixable Code-to-Paper & Protocol Bugs (Minor-to-Moderate Revision before arXiv Posting):**
  The paper asks a sharp, timely architectural question (*how much of each Kronecker curvature eigenbasis must be tracked online, and in which coordinate frame should moments live?*) and backs it with genuinely valuable engineering and controlled empirical work. Three strengths stand out: (i) the clean two-family unification (rotated-frame SOAP vs. world-frame coupled KL-Shampoo sharing one warm-started Stiefel tracking engine), (ii) intellectual honesty on TurboSOAP (the 4,000-step ladder and full-horizon 32,000-step `lr=2.5e-3` control show one-sided tracking buys speed and memory rather than a strictly superior preconditioner), and (iii) the structural contrast showing why dual-axis low-rank CoreRes-SOAP collapses (`+0.085` nats) whereas dual-axis world-frame Factored-$V$ SpikeFlat-KL breaks strictly below AdamW's $2.00\times$ element budget (`1.86x` beating Dense SOAP on both 417M seeds; `1.59x` and fewer bytes than BF16 AdamW within `+0.0023` nats; `1.20x` at 70B widths).
  However, a line-by-line audit of the LaTeX, `stats_manifest.json`, archived JSON summaries, and Python code uncovered **several concrete Tier-A factual/code-to-paper errors that must be fixed before posting**: wrong 417M ablation LRs, wrong 124M warmup steps, and omitted AdamW $\beta_1=0.9$ in Table 7; a **major 124M microbatch confound** (`mb=16` Wave-1 vs. `mb=8` Wave-2) distorting Table 3 and Figure 3c step times; an **undisclosed 1,303-fallback failure** in the `TurboSOAP (perm. V)` row of Table 5 Part B; an **inverted update-vs-refresh order** in Algorithm 1 relative to `spikeflat_kl.py`; four wrong symbol/constant pointers in Table 10; and an under-analyzed `+0.010–0.014` nat gap between Dense KL-Shampoo and SpikeFlat-KL.

- **Presentation / Length Verdict — Too Long and Repetitive at 33 Pages; Target ~23–25 Pages:**
  Direct inspection of all 33 rendered PDF pages (`/tmp/panel_20261210_pages/page-01.png`–`page-33.png`) and all 6 figures confirms the author's instinct: **33 pages feels bloated for the actual content density.** The bloat comes from four avoidable causes: (1) **5× repetition** of the same 4-regime taxonomy and headline 417M/70B numbers across Abstract, Intro, Table 1, §5, §6, and §7; (2) **overlapping tables** (Tables 1 & 2) and dense prose reciting table rows verbatim in §5.2–5.3; (3) **poor float alignment and `\FloatBarrier` whitespace waste** (50%-blank p. 20, float-only p. 21, 80%-blank p. 26 from 4 trailing refs, and 25–45%-blank pp. 29, 30, 32, 33); and (4) **visually overcrowded legends with duplicate identical markers** in Figures 3 & 4, plus 60% empty vertical space in Figure 5b. Cutting redundancy and fixing float/bibliography layout trims the manuscript cleanly to **~23–25 pages total** (**~16–17 pp. main body + ~2 pp. refs + ~5 pp. appendix**) with zero loss of technical substance.

---

## 2. Pillar 1 — Technical, Mathematical & Code-to-Paper Findings

### 2.1 Critical Factual, Hyperparameter, and Benchmarking Mismatches (Code/Artifacts vs. Paper)

1. **Table 7 misreports 417M algorithmic-ablation learning rates (`sections/08_appendix.tex:125`):**
   - Table 7 states: `Stepwise ladder & algorithmic ablations: 2.0e-3 (ladder LR control 2.8e-3; SpikeFlat-KL arms 1.6e-3; Dense/Grafted Shampoo 1.8e-3)`.
   - **Ground truth** in `reports/fw_417m_algo_explore_4k_20261209/*_summary.json` and `reports/fw_417m_pruned_verify_4k_20261209/*_summary.json`: **all six of those arms actually ran at `matrix_lr = 2.0e-3`** (`sf_denseV_r256`, `sf_factored_r256`, `sf_factored_r384`, `sf_zeroV_r256`, `shampoo_2side_kl`, `shampoo_2side_graft` all log `"matrix_lr": 0.002`). Table 7 copied the 32,000-step LRs into the 4,000-step ablation row.

2. **Table 7 misreports 124M warmup steps and omits AdamW's $\beta_1 = 0.9$ (`sections/08_appendix.tex:106,112`):**
   - Line 112 lists `Warmup = 200` for 124M. **Ground truth:** every Wave-2 124M summary (`regular_soap_lr2.0e-3_s207/s208`, `sf_factored_r192_s206..s208`, `shampoo_kl_2side_s206..s208`) explicitly logs `"warmup_steps": 400`, and `OPTIMIZATION_AND_TRACKING_AUDIT_20261125.md:1674` confirms Wave-1 124M also ran `warmup = 400`. Meanwhile, the 417M 4,000-step ablations ran `warmup_steps = 200`, which is missing from Table 7's top subtable.
   - Line 106 states: `Matrix groups use \beta_1 = \beta_2 = \beta_shampoo = 0.95.` **Ground truth:** AdamW used `betas = (0.9, 0.95)` (see `benchmarks/bench_paper_systems.py:430,447,468,494,508` and `OPTIMIZATION_AND_TRACKING_AUDIT_20261125.md:1734`), not `(0.95, 0.95)`.

3. **124M step-time confound in Table 3 and Figure 3c (`sections/tab_124m_generated.tex:15-23`, `build_stats_and_tables.py:639-643`, `figures/fig1_frontier.png`):**
   - At 124M, Wave-1 training runs (`adamw`, `muon`, `shampoo`, `turbosoap`, `sf_r192_sand`, `sf_r384_zeroV`, `regular_soap_s206`) ran with `microbatch = 16` (`peak ≈ 11.1–12.9 GiB`, `fb_ms ≈ 940 ms`), whereas Wave-2 runs (`regular_soap_s207/s208`, `sf_factored_r192`, `shampoo_kl_2side`) ran with `microbatch = 8` (`peak ≈ 6.4–8.4 GiB`, `fb_ms ≈ 1015 ms`, **`+75 ms/step` slower forward+backward**).
   - Because Table 3 and Figure 3c report *training-run* `step_ms` at 124M (unlike Table 4 / Figure 3d at 417M, which properly use the matched unloaded 1-GPU benchmark), two distortions occur:
     - `SpikeFlat-KL (Factored-V, r=192)` (`opt = 19.2 ms`, `step = 1034 ms`, `4.83 h`) looks **0.31–0.33 h slower** than `Dense-V r=192` (`965 ms`) and `Zero-V r=384` (`969 ms`), even though on matched unloaded 1-GPU runs (`systems_summary.json:153-191`) `Factored-V r=192` is **faster** (`1024.5 ms` vs. `1035.4 ms`).
     - `Dense SOAP` mixes one `mb=16` seed (`1066.7 ms`) with two `mb=8` seeds (`1160.2, 1157.2 ms`), inflating `TurboSOAP`'s reported 124M whole-step speedup from `1.12x` (matched unloaded: `1139.1 / 1016.8`) to `1.17x` (`1128 / 962`, `sections/05_scaling_and_frontier.tex:27`).
   - **Fix:** Use matched unloaded 1-GPU benchmark `step_ms` at 124M (or recompute `step_ms = matched_fb_ms + opt_ms` consistently across all 9 rows, noting `mb=8` vs `mb=16`).

4. **Undisclosed 1,303 QR fallbacks in `TurboSOAP (1-sided, perm. V)` (`sections/tab_ladder_wide_generated.tex:37`, `sections/05_scaling_and_frontier.tex:63`):**
   - `reports/fw_417m_pruned_verify_4k_20261209/turbo_1side_perm_pruned_summary.json` records **`"qr": 1303` fallbacks in 4,000 steps** (i.e., ~3.26 fallback layers per refresh, triggered by the TF32 BCGS2 power-step bug that §3.2 line 47 itself describes!).
   - Including this run in Table 5 Part B (`3.1775`, `56.7 ms`) and §5.3 line 63 without disclosing its 1,303 Householder fallbacks confounds the `perm` vs. `overlap` comparison (`+0.0019` nats vs. R4's `3.1756`, which had only 7 fallbacks). Either disclose this explicitly as confounded or drop/re-label the row.

5. **Algorithm 1 (`sections/04_partial_and_lowrank.tex:144-172`) diverges from `spikeflat_kl.py` in three concrete ways:**
   - **Update-vs-refresh ordering (major):** Algorithm 1 accumulates sketches (Lines 10–12), runs the refresh and recomputes $(P_L, P_R)$ (Lines 13–20), and *then* applies the weight update $U_t$ using the freshly refreshed $(P_L, P_R)$ (Line 21). In `spikeflat_kl.py` (`_ord_spikeflat_kl*` lines 90–109, 129–151, 178–201, and `step()` lines 912–964), the optimizer **first** computes $U_t$ and updates $W_t$ using the *previous* $(P_L, P_R)$, **second** accumulates $Y_L, Y_R, \widehat{\tr}_L, \widehat{\tr}_R$, and **third** refreshes $(Q, Y, P)$ for the *next* step. Algorithm 1 implies zero-lag same-step preconditioning on refresh steps, which does not match the code.
   - **Factored-$V$ bias correction undefined:** Algorithm 1 Line 3 updates raw $(v_{\mathrm{row}}, v_{\mathrm{col}})$ and Line 4 immediately uses $(\hat v_{\mathrm{row}}, \hat v_{\mathrm{col}})$ without defining $\hat v_{\mathrm{row}} = v_{\mathrm{row}}/(1-\beta_2^t)$, $\hat v_{\mathrm{col}} = v_{\mathrm{col}}/(1-\beta_2^t)$, or the `clamp_min(1e-30)` stabilization on $\operatorname{mean}(\hat v_{\mathrm{row}})$ (`spikeflat_kl.py:170-175`).
   - **Minor implementation details:** (a) Cold start (`age=0`, `spikeflat_kl.py:818-902`, `train_fineweb.py:568-585,742-757`) initializes state with a 50/50 identity-shrinkage blend on $Y_L, Y_R$ and takes *no* parameter update on call 1 (so $M, V$ bias-correction uses `age = call - 1` while $b_C$ uses `1 - \beta_C^{age+1}`); (b) `_apply_param_update` (`procrustes_soap.py:625`) computes `(W - \eta \tilde U)(1 - \eta \lambda_{\mathrm{wd}})` rather than `(1 - \eta \lambda_{\mathrm{wd}})W - \eta \tilde U` ($O(\eta^2 \lambda_{\mathrm{wd}})$ difference).

6. **Four wrong code pointers/constants in Table 10 (`sections/08_appendix.tex:206-216`):**
   - Line 209: `TurboOneSidedSOAP with refresh_mode='tangent_ns1'` $\to$ **wrong attribute name**; actual parameter is `qr_backend='tangent_ns1'` (`train_fineweb.py:414`).
   - Line 212: `polar_pe10_guarded ("PE10", 10 steps) and polar_pe8_guarded ("PE8", 8 steps), input prescale 1/1.05` $\to$ **wrong for PE8**; `polar_pe8_guarded` uses `_PE8_PRESCALE = 1.01` (`procrustes_soap.py:115,264`), while only PE10 uses `1.05` (Appendix B line 46 also says "Line 4 of Algorithm 2 divides $M_o$ by 1.05" without clarifying that PE8 changes this to `1.01`).
   - Line 206: `thin refresh _subspace_refresh_factor` $\to$ **dead code**; `SubspaceCoreResSOAP._refresh_thin` (`train_fineweb.py:1372,1380`) actually invokes `_refresh_factor_graphable` imported from `spikeflat_kl.py`.
   - Line 210 & 216: `trans_Y` is a docstring label, not a Python function; `dev.bin` uses 1,024 windows (512 at 915M) while `sealed_test.bin` uses 4,096 (line 216 conflates both under `4,096`).

7. **Numerical rounding, ambiguity, and self-contradictions in prose:**
   - **91% vs. 92% recovery** (`sections/00_abstract.tex:2`, `01_introduction.tex:12`, `05_scaling_and_frontier.tex:30`): On seed 206 at 417M, `(2.780815 - 2.776395) / (2.780815 - 2.776003) = 91.85%` (and `0.0044/0.0048 = 91.67%` from rounded numbers) $\to$ rounds to **92%**, not 91%.
   - **`3.7–5.3x` vs. `3.8–5.4x`** (`sections/06_discussion_and_limitations.tex:9`): 7B refresh speedup is `8368.6 / 2220.1 = 3.77x` (`3.8x`) and 70B is `195700.4 / 36340.2 = 5.39x` (`5.4x`, as correctly stated in §5.4 line 91 and §7 line 6).
   - **False "eliminates fallbacks" claim** (`sections/06_discussion_and_limitations.tex:17`): *"Guarded IEEE-FP32 Cholesky-QR eliminates fallbacks during full-horizon training"* contradicts Table 8 (`tab:per_seed`), where 417M full-horizon TurboSOAP had 4–6 QR repairs, Dense KL-Shampoo had 2–8, CoreRes-SOAP had 2–8, and 124M WarmShampoo had 1–3. Only **SpikeFlat-KL** had zero fallbacks (`0/0/0`) across all full-horizon runs.
   - **Byte vs. element ratio ambiguity** (`sections/05_scaling_and_frontier.tex:32`): *"($1.86\times$ elements, $4.58$\,B/p, $6.5\times$ less state than Dense SOAP)"* — `6.5x` is the **byte** ratio (`29.56 / 4.58 = 6.46x`), whereas the **element** ratio is `4.0x` (`7.39 / 1.86 = 3.97x`). Specify `"6.5x fewer bytes, 4.0x fewer elements"`.
   - **Missing formula in Appendix C (`sections/08_appendix.tex:80`):** Appendix C gives the state formula for hybrid CoreRes-SOAP but omits the *uniform dual-axis* (`sub_both`) formula (`N = 2mn + 2 r_L r_R + 2(m s_L + n s_R)`), even though Tables 5 & 6 report it (`2.93x` at 417M; `2.96/2.48/2.21x` and `295 GiB` at 1.2B–70B).
   - **Symbol reuse:** $W$ is simultaneously the $m \times n$ weight matrix (§3.1 Eq. 1), the PSGD whitening factor (§2, p. 5), and the un-retracted basis $W = Q_{\mathrm{old}}(I+A)$ (§3.1, p. 6). Rename the latter two (e.g., $P_{\mathrm{psgd}}$ and $\tilde Q$).

### 2.2 Mathematical & Statistical Rigor Audit

- **Lemma 4.1 (`04_partial_and_lowrank.tex:75-81`, `08_appendix.tex:4-13`):** Correct and clean. The one-step/ideal-arithmetic caveats are appropriately stated.
- **Proposition 4.2 (`04_partial_and_lowrank.tex:107-114`, `08_appendix.tex:15-23`):** Correct; properly credits Tipping & Bishop (1999) and candidly lists the practical departures (clamping, head floor $\max(\ell_i, \bar\lambda_\perp)$, ridge $\delta$, gauge balancing).
- **Proposition 4.3 (`04_partial_and_lowrank.tex:136-142`, `08_appendix.tex:25-37`):** Both (a) SPD congruence and (b) Araki exponent-2 log-majorization $(B^{1/2} A B^{1/2})^2 \preclog B A^2 B \implies S \preclog S_\star$, $\det(S)=\det(S_\star)$, $\kappa(S)\le \kappa(S_\star)$ are **mathematically sound** and hold identically for Adafactor Factored-$V$ (since `vr_hat, vc_hat >= 0`, `v_mean >= 1e-30`, and $\epsilon > 0$ guarantee $B \succ 0$ unconditionally even for zero rows/columns). The sufficient-not-necessary commutativity note in Appendix A line 36 is exemplary.
- **Procrustes completion, doubly-stochastic transport, and Frobenius guard (`04_partial_and_lowrank.tex:12-26,35-44`, `08_appendix.tex:40-66`):**
  - The algebraic identities $Q_{2,\mathrm{new}}^\top Q_{2,\mathrm{new}} = I_{d-k}$, $T_{21} = -X R_p^\top$, and exact doubly-stochastic row/column sums of $P$ all verify cleanly in exact arithmetic.
  - **Gap 1 (Missing derivation & guard vs. theorem mismatch):** §4.1 line 26 claims $\|U_1^\top Q_{2,\mathrm{new}}\|_2 \le \frac{1}{2}\|S_0 - S_0^\top\|_2 \le \frac{1}{2}\|S_0 - S_0^\top\|_F$ *"when $\sym(S_0) \succeq 0$ (Appendix B)"*. The algebra $U_1^\top Q_{2,\mathrm{new}} = \frac{1}{2}(S_0 - S_0^\top)(I_k + \sym(S_0))^{-1} X^\top$ indeed gives this bound whenever $\sym(S_0) \succeq 0$ (so $\|(I_k + \sym(S_0))^{-1}\|_2 \le 1$). **However:** (i) Appendix B never writes out this 2-line proof despite being cited for it; and (ii) the runtime guard (`procrustes_soap.py:326-334`, Alg. 2 Line 6) only checks $\min_i (S_0)_{ii} \ge -\tau_{\mathrm{orth}}$ and Cholesky of $I_k + \sym(S_0)$, which certifies $\lambda_{\min}(\sym S_0) > -1$, **not** $\sym(S_0) \succeq 0$ (if an eigenvalue sat in $(-1, 0)$, the factor $(1 + \lambda_{\min})^{-1}$ would exceed 1). State this exact distinction and add the 2-line derivation to Appendix B.
  - **Gap 2 (Rayleigh `V.sum` identity, §4.1 Eq. 6):** The identity $\sum_j (G'_{t,ij})^2 = q_{L,i}^\top (G_t G_t^\top) q_{L,i}$ is exact *instantaneously*; for the EMA $V'_t$ to track the Rayleigh quotient of $C_L$, note explicitly that $\beta_2 = \beta_{\mathrm{shampoo}} = 0.95$ matches the EMA timescales (up to basis drift between refreshes).
- **Tensor-Core vs. strict IEEE-FP32 boundary (§3.2, p. 7–8):** Well-motivated by $\kappa(Q) = 1.005$ vs. $\kappa(C) \approx 5.6\times 10^6$, and backed by Fig. 2c. Note that `train_fineweb.py:514,968,1402` disables TF32 for the *entire* `qr_basis_bcgs2_cholqr` call (including both $C_t Q_{\mathrm{old}}$ and BCGS2 orthogonalization passes, plus sCholQR3), whereas `procrustes_soap.py:303-337` keeps $Z_1 = C_t Q_1$ in TF32 (`tf32_z1=True`) and disables TF32 inside Stage 2 (`sCholQR3` + Polar Express). Clarifying that ProcrustesSOAP's Stage-2 Polar Express also runs in strict IEEE FP32 will tighten code-to-prose fidelity.
- **Statistical reporting:** Reporting both cross-seed SDs and within-run moving-block bootstrap paired SEs, with an explicit caveat about low power at $n=2$, is good practice. Still, be careful not to over-interpret `0.0003–0.0013` nat differences at 417M ($n=2$, cross-seed SD `0.0006–0.0031`), e.g. `Factored-V r=384` (`2.7788 ± 0.0011`) vs. `Dense SOAP` (`2.7801 ± 0.0010`) or `Dense-V r=384, w=256` (`2.7798 ± 0.0007`) — framed as "matching or slightly edging" rather than decisively "beating" is more defensible statistically.

### 2.3 Framing, Baselines & Citations Audit

- **Two-family architecture & honest TurboSOAP framing:** Strong, coherent framing. Separating rotated-frame SOAP from world-frame coupled KL-Shampoo makes the dual-axis CoreRes-SOAP failure (`+0.0847` nats) vs. SpikeFlat-KL success an illuminating scientific result rather than an arbitrary catalog of optimizers.
- **Under-discussed scientific gap — Dense KL-Shampoo (`2.7686`) vs. SpikeFlat-KL (`2.7788`/`2.7824`):**
  The manuscript emphasizes that Factored-$V$ SpikeFlat-KL (`2.7788` at $r=384$) matches/edges *Dense SOAP* (`2.7801`), while glossing over the fact that it trails its **own dense parent, Dense KL-Shampoo (`2.7686`), by `+0.0102` nats (`+0.0138` at $r=256$, and still `+0.0075` even for high-rank Dense-$V$ $r=768, w=256$ at `2.7761`)**. That compression gap is nearly **$2\times$ larger** than the entire Dense SOAP vs. TurboSOAP gap! Furthermore, Dense KL-Shampoo has *no* $V$ sandwich (`WarmShampoo(variant='kl')` uses pure BF16 $M$ + RMS cap), making it the dense parent of Zero-$V$ SpikeFlat-KL rather than Factored-$V$ SpikeFlat-KL. Adding a brief, candid diagnostic paragraph in §5.2 or §6 quantifying this `+0.010` nat low-rank compression cost relative to Dense KL-Shampoo (and explaining that $9.08\times \to 1.86\times$ state compression — a $4.9\times$ element / $5.2\times$ byte cut — buys sub-AdamW memory at the cost of ~0.010 nats vs. intractable dense coupled KL) will preempt the single most obvious reviewer objection.
- **417M Dense SOAP `lr=2.5e-3` control:** Well executed and commendably honest (even on $n=1$ seed 206, recovering 92% of the gap at full 32,000-step horizon convincingly backs the 4k ladder). Note in §5.1/§6 that 124M `Dense KL-Shampoo` and 417M `Dense KL-Shampoo` were evaluated at `2.0e-3` / `1.8e-3` without a similarly high LR control, and `Muon` was not run at 417M (already noted in §5.1).
- **Citations & Related Work (`references.bib`, §2):**
  - All 2025–2026 citations (`lin2025klshampoo`, `milligan2026reparametrizing`, `sun2026proklshampoo`, `yu2026foam`, `nam2026foam`, `zhang2026okls`, `eschenhagen2025purifying`, `amsel2025polarexpress`) were **verified via web search** for authors, years, titles, and arXiv IDs.
  - Minor bib fixes: (i) add URL `https://blog.tilderesearch.com/blog/online-kl-shampoo` to `zhang2026okls` (`references.bib:433-438`); (ii) in §2 line 6, OKLS's CANS stands for *Coupled* Newton–Schulz with Chebyshev-optimized coefficients (minor precision tweak from "Chebyshev-accelerated Newton–Schulz"); (iii) 15 unused entries sit in `references.bib` (harmless, clean out for release).

---

## 3. Pillar 2 — Presentation, 33-Page Length, Visual & Layout Findings

### 3.1 Diagnosing the 33-Page Bloat (Page-by-Page Audit)

Current page breakdown from the rendered PDF:
- **pp. 1–4 (`3.4` pp.):** Title, Abstract, §1 Intro (incl. Fig. 1 on p. 3, Table 1 on p. 4)
- **pp. 4–6 (`1.9` pp.):** §2 Background & Related Work
- **pp. 6–8 (`2.2` pp.):** §3 Full-Axis Tracking (TurboSOAP)
- **pp. 8–13 (`5.2` pp.):** §4 Top-$k$ & Low-Rank Tracking (incl. Fig. 2 on p. 9, Table 2 on p. 10, Alg. 1 on p. 13)
- **pp. 13–21 (`8.1` pp.):** §5 Empirical Study (Tables 3–4 on p. 15, Fig. 3 on p. 17, Fig. 4 on p. 18, Table 5 on p. 19, Table 6 on **half-blank p. 20**, Figs. 5–6 dumped on **float-only p. 21**)
- **pp. 22–23 (`1.75` pp.):** §6 Discussion & Limitations + §7 Conclusion
- **pp. 23–26 (`2.6` pp. content, spilling 4 refs onto 80%-blank p. 26):** References
- **pp. 27–33 (`7.0` pp.):** Appendices A–F (with **45%-blank p. 29**, **25%-blank p. 30**, **30%-blank p. 32**, **25%-blank p. 33**)

**Four specific structural defects causing bloat and fatigue:**
1. **5× Repetition of the Same Numbers and Taxonomy:**
   - The Abstract (p. 1, 20 lines) and §1 *"What the experiments show"* (p. 2, 22 lines) recite the **exact same numbers** almost verbatim (`7.39x -> 3.83x`, `6.2x`, `361 -> 58 ms`, `91%`, `+0.085 nats`, `2-6%`, `1.86x`, `1.59x`, `1.20x`, `166.7 vs 255.0 GiB`). Then *"One tracking engine, two preconditioning families"* (p. 2), Figure 1 (p. 3), Table 1 (p. 4), and *"Contributions"* (pp. 3–4) re-explain the 4 regimes **four more times before Section 2 even begins**. Then §6 *"Practical regime selection"* (p. 22) and §7 *"Conclusion"* (p. 23) recite the same 4 regimes and exact same numbers a **fifth and sixth time**.
2. **Duplicate Tables & Prose-Reciting-Tables:**
   - **Table 1 (p. 4)** and **Table 2 (p. 10)** have identical rows and heavily overlapping columns (`Refresh primitive` vs. `Refresh cost`, `Moment frame` vs. `M/V transport`).
   - **§5.2 (pp. 14–16)** reads out nearly every cell of Tables 3–4 in 50 lines of dense prose.
   - **§5.3 (pp. 16–17)** has a 5-bullet list repeating every number in **Table 5 Part B (p. 19)**.
   - **Table 5 (p. 19)** packs 24 rows across 3 separate studies into one 65%-of-page block, while **Table 5 Part C + Fig. 6a** duplicate the same 4 preliminary 1,500-step 915M numbers in both a table and a plot.
3. **Broken Float Placement & `\FloatBarrier` Whitespace:**
   - **p. 13:** Algorithm 1 floats right between `"retains the exact same structural guarantees in both modes:"` (bottom of p. 12) and `Proposition 4.3` (p. 13).
   - **pp. 17–21:** Figures 3–4 (belonging to §5.2, pp. 14–16) drift 2 pages late into §5.3; Table 5 (belonging to §5.3) drifts into §5.4 (p. 19); `\FloatBarrier` at top of §6 (`sections/06_discussion_and_limitations.tex:1`) leaves **50% of p. 20 blank** and pushes Figs. 5–6 onto a float-only p. 21 *after* all §5 text ends.
   - **p. 26:** Four references spill onto p. 26, leaving **80% blank** before `\clearpage`.
   - **pp. 29–33:** Four `\FloatBarrier` calls in `08_appendix.tex` leave half-empty pages on pp. 29, 30, 32, and 33.
4. **Title & Abstract Critique:**
   - The title (*Online Eigenbasis Tracking: Full, Top-$k$, and Low-Rank Subspace Preconditioning*) is clean and memorable, though it slightly obscures the paper's sharpest punchline (the **rotated-frame SOAP vs. world-frame coupled-KL divide** that breaks below AdamW's $2.00\times$ state footprint). A subtitle tweak like *Full, Top-$k$, and Sub-AdamW Low-Rank Preconditioning* is optional but punchier.
   - The Abstract (p. 1) is technically thorough but dense (20 lines, ~290 words); tightening by ~50 words (removing parenthetical `124M/417M` seed counts and secondary ratios) will sharpen the hook.

### 3.2 Figure-by-Figure & Table-by-Table Visual Critique

- **Figure 1 (`fig0_overview.png`, p. 3):** Crisp, high-clarity schematic. Minor polish: in panel (3a), placing $Q_L$ on the *left* of $W$ (instead of the right) would match $Q_L^\top W Q_R$ left-to-right intuition.
- **Figure 2 (`fig_mechanisms.png`, p. 9):** Excellent diagnostic figure. Minor polish: in panel (c), annotate the sharp downward cusp near $i \approx 155$ as *"sign flip ($\lambda_i < 0$)"* so readers immediately understand why $|\lambda_i(\mathrm{BF16}(C))|$ plunges then rises.
- **Figure 3 (`fig1_frontier.png`, p. 17) — NEEDS REDESIGN:**
  1. **Duplicate identical legend entry:** Both `SpikeFlat-KL (Factored-V, r=192)` and `SpikeFlat-KL (Factored-V, r=384)` use the **exact same dark-green star (`★`)** in the shared 13-entry legend, and 5 entries use shades of green/teal.
  2. **Zero direct point labels:** Readers must bounce between 4 panels and a 13-entry legend. Add compact direct callouts for key frontier points (`Dense KL`, `TurboSOAP`, `SF-KL Fact-V`, `Dense SOAP`, `AdamW`, `Muon`) and split or simplify the legend by family (encoding rank via marker size or direct `r=256`/`r=384` text labels instead of separate legend entries!).
  3. **Panel (c) 124M time confound:** Shows `Factored-V r=192` at `4.83 h` (far right of `Zero-V r=384` at `4.52 h`) purely due to the Wave-2 `mb=8` vs. Wave-1 `mb=16` artifact. Must switch panel (c) to matched 1-GPU benchmark times (like panel d).
- **Figure 4 (`fig4_convergence.png`, p. 18) — CANDIDATE FOR APPENDIX OR SIMPLIFICATION:**
  1. Same **11-entry legend with duplicate identical green stars** as Figure 3.
  2. In panel (b) (417M), 6 curves pile on top of each other between `-0.035` and `-0.045` at 32k steps, making them visually indistinguishable. Either **move Figure 4 to the Appendix** (saving 0.65 pp. in main body) or plot only the 5 key trajectories (`Dense KL-Shampoo`, `TurboSOAP`, `Dense SOAP`, `SF-KL Fact-V r=384`, `SF-KL Fact-V r=256`) with direct right-margin end labels and a zoomed inset for steps 24k–32k.
- **Figure 5 (`fig2_ladder.png`, p. 21):**
  - **Panel (b) wastes the top 60% of the y-axis:** y-limits span `1` to `30,000 ms` even though the maximum data point is `116.8 ms`, squashing all four curves into the bottom 40% solely to fit the legend + green callout box inside the axes! Cap y-axis at `~300 ms`, put the legend compactly at top-left or above the panel, and let the scaling curves breathe.
  - **Panel (a):** Mark the two WS=4 Procrustes rows with `‡` directly next to `96` and `97` inside the `opt ms` column (not just in the caption).
- **Figure 6 (`fig3_width_synergy.png`, p. 21):** Clean and readable. Fix two small blemishes: (i) in panel (b), shift the `1.20×` text label slightly right or add a white background box so it does not collide with the vertical `AdamW (2.00×)` dashed line; (ii) label `CoreRes-SOAP (r=512)` as `hybrid` to distinguish from Table 6's `uniform` row.
- **Tables 3 & 4 (p. 15):** Two rows (`SpikeFlat-KL (Dense-V, r=192, w=256)` and `r=384, w=256`) wrap onto 2 lines awkwardly while all other rows are 1 line. Abbreviating `SpikeFlat-KL` $\to$ `SF-KL` (defined in caption) makes every row single-line and saves vertical height.
- **Table 9 (p. 32):** Missing `\vspace` / caption separation (`Table 9: Mathematical notation.` sits directly touching `\toprule`); adding `\usepackage{caption}` or `captionsetup{skip=4pt}` fixes spacing across all tables uniformly.

### 3.3 Concrete Target Page Budget & Section-by-Section Trimming Plan

**Target:** **23–25 pages total** (**16–17 pp. main body + ~2 pp. refs + ~5 pp. appendix**), saving **8–10 pages** with *zero* loss of results:

| Cut / Merge / Layout Action | Where | Est. Pages Saved |
|---|---|---:|
| 1. Remove duplicate *"What the experiments show"* prose block in §1 (keep 1 tight summary sentence + Contributions) and tighten Abstract by ~50 words | pp. 1–4 (§0, §1) | **0.8–1.0 pp.** |
| 2. Merge **Table 1** (p. 4) and **Table 2** (p. 10) into one unified Regime, Refresh & Transport table | pp. 4, 10 (§1, §4) | **0.5 pp.** |
| 3. Tighten §2 Related Work (condense FOAM & 5-point Milligan list) | pp. 4–6 (§2) | **0.3–0.4 pp.** |
| 4. Move **Figure 4** (`fig4_convergence.png`, overlapping 11-curve plot) to Appendix E (or shrink height + trim to 5 curves) | p. 18 (§5.2) | **0.65 pp.** |
| 5. Tighten §5.2–5.3 prose to highlight contrasts & takeaways instead of reciting every cell of Tables 3–5; collapse §5.3's 5-bullet list that duplicates Table 5 Part B | pp. 14–18 (§5.2–5.3) | **0.8–1.0 pp.** |
| 6. Split **Table 5**: keep crisp 9-row Stepwise Ladder + key 5–6 algorithmic contrasts in main body; move secondary rows (`PE8`, `perm. V`, and 4-row preliminary 915M Part C, which is already plotted in Fig. 6a!) to Appendix | p. 19 (§5.3) | **0.4–0.5 pp.** |
| 7. Remove `\FloatBarrier` before §6 (fixes 50%-blank p. 20 + float-dump p. 21) and merge §6 *"Practical regime selection"* into a concise 6-line takeaway + tighten §7 Conclusion to 1 paragraph (eliminating 5th/6th repetition of headline numbers) | pp. 20–23 (§5–7) | **1.5–1.8 pp.** |
| 8. Format bibliography with `\small` + `\setlength{\bibsep}{2pt}` (eliminates 80%-blank p. 26) | pp. 23–26 (Refs) | **1.0–1.2 pp.** |
| 9. Remove excess `\FloatBarrier` calls in `08_appendix.tex` (fixes half-blank pp. 29, 30, 32, 33) and compact Table 9 (2-column notation) + Table 10 | pp. 27–33 (App.) | **1.8–2.2 pp.** |
| **Total Estimated Reduction** | **33 pp. $\to$ ~23–25 pp.** | **~7.8–9.6 pp.** |

---

## 4. Prioritized Action Plan

### Tier A — Must-Fix Factual, Mathematical, and Code-vs-Paper Errors (Blocking before arXiv)

1. **Fix Table 7 (`sections/08_appendix.tex:106,112,125`):**
   - Change 124M `Warmup` from `200` to `400`, and add `200` warmup explicitly for the 417M 4,000-step ablations.
   - Change 417M ablation LRs from `(SpikeFlat-KL 1.6e-3; Dense/Grafted Shampoo 1.8e-3)` to **`2.0e-3` across all 417M algorithmic ablations** (matching the archived JSONs).
   - Clarify in the caption that AdamW used $\beta = (0.9, 0.95)$ while SOAP/Shampoo/SpikeFlat-KL/Muon used $\beta_1 = \beta_2 = \beta_{\mathrm{shampoo}} = 0.95$.
2. **Fix the 124M `step_ms` Wave-1 (`mb=16`) vs. Wave-2 (`mb=8`) confound (`build_stats_and_tables.py:635-645`, `sections/tab_124m_generated.tex`, `figures/fig1_frontier.png`c, `sections/05_scaling_and_frontier.tex:27`):**
   - Use matched unloaded 1-GPU benchmark step times (or matched `fb_ms + opt_ms`) at 124M so `Factored-V r=192` and `Dense KL-Shampoo` are not penalized by `+75 ms/step`, and update the 124M `TurboSOAP` whole-step speedup (`1.12x` matched vs. `1.17x` mixed-microbatch).
3. **Reconcile Algorithm 1 (`sections/04_partial_and_lowrank.tex:144-172`) with `spikeflat_kl.py`:**
   - Move the weight-update step (Line 21) **before** sketch accumulation and refresh (matching `spikeflat_kl.py:90-202,912-964`), define bias-corrected $\hat v_{\mathrm{row}}, \hat v_{\mathrm{col}}$ and the `1e-30` mean floor on Line 4, and briefly note step-1 cold init (no weight step, 50/50 identity blend).
4. **Address the 1,303-fallback `TurboSOAP (perm. V)` ablation (`sections/tab_ladder_wide_generated.tex:37`, `sections/05_scaling_and_frontier.tex:63`):**
   - Explicitly flag that `turbo_1side_perm_pruned` incurred 1,303 QR fallbacks (prior to the strict-FP32 BCGS2 power-step fix) so it is not presented as a clean permutation-transport ablation—or drop/footnote it clearly.
5. **Fix Table 10 (`sections/08_appendix.tex:206-216`) and Appendix B/C (`08_appendix.tex:46,80`):**
   - Fix `refresh_mode='tangent_ns1'` $\to$ `qr_backend='tangent_ns1'`.
   - Fix `polar_pe8_guarded` prescale `1/1.05` $\to$ `1/1.01` (keep `1/1.05` for PE10; clarify in Appendix B line 46 too).
   - Fix `_subspace_refresh_factor` $\to$ `_refresh_factor_graphable` (`spikeflat_kl.py`), clarify `trans_Y` is an operation name (not a symbol), and separate `dev.bin` (1,024/512 windows) from `sealed_test.bin` (4,096 windows).
   - Add the uniform dual-axis CoreRes-SOAP (`sub_both`) state formula to Appendix C.
6. **Fix prose accuracy & math-guard precision:**
   - Round `91%` $\to$ `92%` (`00_abstract.tex:2`, `01_introduction.tex:12`, `05_scaling_and_frontier.tex:30`).
   - Fix `3.7--5.3\times` $\to$ `3.8--5.4\times` (`06_discussion_and_limitations.tex:9`).
   - Fix `"eliminates fallbacks during full-horizon training"` (`06_discussion_and_limitations.tex:17`) to specify **SpikeFlat-KL** (`0/0/0`) vs. 2–8 BCGS2 repairs on full-basis methods at 417M.
   - Clarify `"6.5x fewer bytes (4.0x fewer elements)"` (`05_scaling_and_frontier.tex:32`).
   - Add the 2-line derivation of $\|U_1^\top Q_{2,\mathrm{new}}\|_2 \le \frac{1}{2}\|S_0 - S_0^\top\|_F$ to Appendix B and note explicitly that the runtime guard checks $\min_i (S_0)_{ii} \ge -\tau_{\mathrm{orth}}$ and $\lambda_{\min}(\sym S_0) > -1$ (rather than certifying $\sym(S_0) \succeq 0$ directly).
   - Add a candid 3–4 sentence discussion of the **`+0.010–0.014` nat compression gap** between Dense KL-Shampoo (`2.7686`) and Factored-$V$ SpikeFlat-KL (`2.7788`/`2.7824`), and resolve the symbol collision on $W$ (§2, §3.1).
   - Add URL to `zhang2026okls` in `references.bib` and fix `"Coupled Newton–Schulz"` wording in §2.

### Tier B — High-Impact Presentation, Page-Budget Trimming, Table & Figure Improvements

1. **Execute the 33 pp. $\to$ ~23–25 pp. trim plan (§3.3 above):**
   - Cut §1's duplicate *"What the experiments show"* wall of numbers (**-0.9 pp.**).
   - Merge Tables 1 & 2 (**-0.5 pp.**).
   - Trim §5.2–5.3 table-recitation prose and deduplicate §6–7 (**-2.5 pp.**).
   - Remove unnecessary `\FloatBarrier` calls in §6 and Appendix (**-2.0 pp.**) and compact bibliography with `\small` + tight `\bibsep` (**-1.0 pp.**).
   - Move Figure 4 (or simplify it) and Table 5's redundant 915M Part C to Appendix (**-1.0 pp.**).
2. **Fix Figure visual issues:**
   - **Figs. 3 & 4:** Eliminate the duplicate identical dark-green star (`★`) in the legend; add direct labels on key frontier points in Fig. 3; de-clutter Fig. 4b (or move to Appendix).
   - **Fig. 5b:** Lower y-axis ceiling from `30,000` to `~300 ms` so curves occupy >75% of the plot height instead of 40%; add `‡` markers next to `96`/`97` in Fig. 5a.
   - **Fig. 6b:** Offset `1.20×` label off the dashed `AdamW (2.00×)` line and mark `CoreRes-SOAP (r=512, hybrid)`.
   - **Tables 3, 4 & 9:** Abbreviate `SpikeFlat-KL` $\to$ `SF-KL` in Tables 3–4 to prevent 2-line row wraps; add `caption` skip padding above Table 9.

### Tier C — Optional Future Experiments / Extensions (Non-Blocking for arXiv)

1. **Clean re-run of `TurboSOAP (1-sided, perm. V)`** with strict-FP32 BCGS2 power step (`0`–`10` fallbacks instead of `1,303`) to verify the `perm` vs. `overlap` delta cleanly.
2. **417M 32,000-step diagnostic separating low-rank truncation vs. $V$-sandwich vs. Zero-$V$ relative to Dense KL-Shampoo** (e.g., `Dense KL-Shampoo + Factored-V` or `SpikeFlat-KL Factored-V r=512/768` uniform) to pin down how much of the `+0.010` nat gap to `2.7686` is rank truncation vs. the $V^{-1/4}$ sandwich.
3. **Full-horizon 417M Muon baseline and a 3rd seed at 417M** to increase paired-test power on `0.001–0.006` nat differences.
4. **Combined `Procrustes (d_model) + CoreRes (d_ff)`** rotated-frame optimizer at 915M+ widths and FSDP/ZeRO sharding benchmarks for SpikeFlat-KL at multi-node scale.
