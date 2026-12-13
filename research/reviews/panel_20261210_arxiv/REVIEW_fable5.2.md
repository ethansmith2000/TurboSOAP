<!-- PROVENANCE HEADER
Reviewer: claude-fable-5-2 (resolved modelUsage keys: ['claude-fable-5-2', 'claude-haiku-5-5'])
CLI: /root/.local/bin/claude -p --model fable --effort xhigh --no-session-persistence --add-dir /workspace/TurboSOAP --add-dir /tmp/panel_20261210_pages --tools "Read,Glob,Grep,WebSearch,WebFetch" --allowedTools "Read,Glob,Grep,WebSearch,WebFetch" --output-format json
Session ID: 03d7d6d5-7a3c-44af-b776-7aad69e8ad21
Duration: 1414.4s (109 turns) | Cost: $33.8343
Tokens: input=104, cache_read=29333834, cache_create=802738, output=83857
Word count (verbatim body): 2886
Status: is_error=False, stop_reason=end_turn
-->

# Independent review: *Online Eigenbasis Tracking* (33-page arXiv draft)

**Verdict.** The core math and the state accounting hold up, and the SpikeFlat-KL result is interesting. Three things need fixing before posting:

1. The headline "beats Dense SOAP" claims do not survive the paper's own learning-rate control.
2. Several tables carry reporting errors: Dense KL-Shampoo timing, Table 7 hyperparameters, and one ablation row with 1,303 QR repairs.
3. Thirty-three pages is too long for what is established. About 25 is right, with roughly 14 pages of main text.

Manuscript paths below are relative to `/workspace/TurboSOAP/paper/arxiv_202612/`; code and report paths are relative to `/workspace/TurboSOAP/`. I did not open `research/reviews/`, wrote no files, and ran nothing.

## Checked and found correct

- **State accounting.** Appendix C formulas, the ×P_mat and B/p values, and the Table 3/4 means and SDs all reconcile with `stats_manifest.json` and Table 8.
- **Proofs.** Lemma 4.1, Prop. 4.2, and Prop. 4.3 are correct as stated: Araki at exponent 2, determinant equality, κ ordering, and commutativity as sufficient only.
- **Procrustes algebra.** Tail orthonormality, the head–tail residual ½(S₀−S₀ᵀ)(I+sym S₀)⁻¹Xᵀ, T₂₁ = −XR_pᵀ, and double stochasticity of the diagonal-tail transport all check out.
- **Factored-V.** The code matches Alg. 1: reconstruction, a single net bias correction, and sketches fed H_v²⊙G (`spikeflat_kl.py:166-176,192`).
- **Dense SOAP baseline.** `RegularFP32SOAP` is a faithful SOAP (`train_fineweb.py:692-826`).
- **CoreRes coverage.** Hybrid "100% rotated on one axis" and dual-axis "2–6%" both match the code (`train_fineweb.py:1137-1208`).
- **Systems ratios.** 5.4×, 1.46×, 3.2× at 70B, and 10.6× / 7.9× / 55× at d=8192, match `systems_summary.json`.
- **915M Part C.** All four rows match, including "one vs. thirteen" repairs.
- **Integrity.** The near-identical CoreRes and Dense SOAP rows in Table 8 are distinct runs, not a collation bug.
- **Citations.** arXiv IDs, titles and authors verified for Milligan et al., Nam & Ahn, Sun & Wei, Yu et al., and Lin et al.
- **Build.** `main.log` has one 5.4pt overfull hbox and no undefined references.

## Pillar 1: content assessment

**Two-family framing.** It conflates two independent axes: moment frame (rotated vs. world) and factor statistics (uncoupled vs. coupled KL). Dense KL-Shampoo's −0.0115 over Dense SOAP could come from either. The missing cell is KL-SOAP, which Milligan et al. evaluate. Without it, "structural divide between the two families" is not established.

**TurboSOAP as substrate.** This framing is honest and consistent throughout. The ladder (R0–R4) is the most convincing experiment in the paper.

**Learning-rate control.** The 2.7764 vs. 2.7760 result is real and well handled for TurboSOAP. It also shows that the Dense SOAP reference in Table 4 is about 0.0044 nats better at a higher learning rate, which is larger than every sub-0.005 margin the paper celebrates (see A1).

**Dense parent vs. low-rank child.** SpikeFlat-KL gives back 0.010–0.014 nats to Dense KL-Shampoo at 417M (2.7788 and 2.7824 vs. 2.7686). That is essentially the whole KL-over-SOAP margin, and the arms ran at different learning rates (1.6e-3 vs. 1.8e-3). The paper never states this gap as a number; "compressing our strongest full-rank baseline" reads as if little is lost. At 4k steps with matched learning rate, r=384 keeps 43% of the margin (0.0063 of 0.0147).

**Fig. 4b.** At 417M, Dense SOAP and CoreRes are no better than AdamW at step 16k; the entire final advantage appears during learning-rate decay. The paper does not discuss this, and it bears on the tuning question.

**Statistics.** The bracketed [0.0003] in Table 4 is evaluation-window noise only. TurboSOAP's per-seed deltas are −0.0048 and −0.0078, and Appendix E.1 itself treats a 0.0017 difference across GPU counts as observational. Differences under about 0.002 are not resolved.

**Math gaps (wording, not errors).**
- Lemma 4.1 remark (`sections/04_partial_and_lowrank.tex:82`): the coefficient is λ_{s+1}, not λ_{r+1}, and only for an exactly invariant Q. Otherwise a λ₁·sin θ term returns.
- The ½‖S₀−S₀ᵀ‖ bound assumes sym(S₀) ⪰ 0, but the guard certifies only λ_min > −1 and min-diag ≥ −τ. The rigorous bound carries a factor 1/(1+λ_min(sym S₀)).
- The row-sum score equals a Rayleigh quotient of C only because β₂ = β_shampoo.
- "σᵢ(Q)=1, so bases tolerate BF16" is the wrong argument. What matters is leakage: δ≈5e-3 pollutes directions whose relative eigenvalue is below δ²≈2.5e-5. The empirical R1→R2 result is the real evidence.
- Prop. 4.3 holds for any SPD A and B. Calling it a "guarantee" of the method oversells it.

## Pillar 2: presentation assessment

**Length.** Main text can drop from 22.5 to about 14.5 pages, references from 3.2 to 2.5, and the appendix grows from 7 to about 8, for a total near 25. The same six headline numbers recur six to nine times each. For example, "7.39×→3.83×" appears in the abstract, §1, §3.2, §5.2, §5.3, §6 and §7. §5.2 restates Tables 3–4 cell by cell, and the §5.3 bullets restate Table 5 Part B.

**Title and abstract.** The title is a taxonomy and omits the headline result (low-rank coupled-KL preconditioning below AdamW state). The abstract runs about 300 words with roughly 25 numbers and six method names, and it names ProcrustesSOAP without giving it a result.

**Leftover jargon and name shifts.**
- "WarmShampoo (grafted)" vs. "Grafted Shampoo".
- "hybrid", "uniform", and "dual-axis" CoreRes.
- "pruned" means both axis pruning and compiled kernels.
- "ladder" survives in Table 7 and labels.
- "explorer", "PE8/PE10", "sandwich", "WS", "FQ", and the `w` cap.
- "Chinchilla-scale" is uncited.

**Float placement.**
- Table 1 splits the Contributions list (p. 4).
- Fig. 3 lands on p. 17, inside the §5.3 bullets and three pages after its reference.
- Figs. 5–6 sit on a float page (p. 21), after their discussion on pp. 16–18.
- Page 20 is about 55% blank because of the `\FloatBarrier` before §6.

**Figures.**
- Fig. 3: AdamW compresses every second-order method into the bottom 20% of each panel. Panels c–d span only about 3% in time among non-dense methods. The 13-entry legend reuses the same dark-green star for Factored-V r=192 and r=384.
- Fig. 4: the same marker clash, and ±1 SD bands at n=2 carry little meaning.
- Fig. 5b: two empty decades on the y-axis exist only to hold the legend.
- Fig. 6: (a) is a four-point restatement of Table 5C, and (b) restates Table 6.

## Tier A: must fix (factual, mathematical, or code-vs-paper)

**A1. "Beats Dense SOAP" does not survive the paper's own control.**
- No chosen 417M second-order learning rate is a calibration grid point; `sections/05_scaling_and_frontier.tex:11` says they were "chosen from" the grids.
- Dense SOAP's grid was unbracketed: 1.2e-3 → 3.4534, 2.2e-3 → 3.4398, 4.0e-3 → 3.4341 (`reports/fw_417m_4p2b_20261206/cal_1500/regular_soap_lr*_summary.json`). It then ran at 1.8e-3.
- Only Dense SOAP received a full-horizon control. On seed 206 it reaches 2.7764 (`regular_soap_lr2.5e-3_s206_summary.json`), which ties or beats every arm except Dense KL-Shampoo:

| Seed 206 held-out CE | Value |
|---|---|
| Dense KL-Shampoo | 2.7705 |
| TurboSOAP (1-sided) | 2.7760 |
| **Dense SOAP, LR 2.5e-3 control** | **2.7764** |
| SpikeFlat Dense-V r=768 | 2.7766 |
| SpikeFlat Factored-V r=384 | 2.7796 |
| CoreRes-SOAP, SpikeFlat Dense-V r=384 | 2.7803 |
| SpikeFlat Factored-V r=256 | 2.7835 |

- Change "beating Dense SOAP on both seeds" to "matching" at `sections/00_abstract.tex:2`, `01_introduction.tex:12`, `05_scaling_and_frontier.tex:32`, `06_discussion_and_limitations.tex:11`, and `07_conclusion.tex:6`.
- "91%" is the seed-206 ratio (0.0044/0.0048). `01_introduction.tex:12` attaches it to the two-seed gap of 0.0063, which would give 70%.

**A2. Dense KL-Shampoo timing is overstated by about 1.55×.**
- Table 4 reports 412.8 ms and 14.1% (`sections/tab_417m_generated.tex:17`; prose at `05_scaling_and_frontier.tex:30`).
- The same row's Ord/Ref (66.9 / 1056) at refresh period 5 gives 265 ms.
- The 32k-step training runs measured 266.6 and 268.9 ms, about 9.5% of the step (`shampoo_kl_2side_s20{6,7}_summary.json`).
- Cause: the benchmark times steps 13–32, which overlap the every-step warm-refresh phase (`train_fineweb.py:986`; `benchmarks/bench_paper_systems.py:54,93,116-129`).
- Table 5 lists 353.2 ms for the same optimizer, though a compiled 4k run at 253.5 ms exists.
- Fig. 3d places KL-Shampoo to the right of Dense SOAP (about 26.1 h); it belongs near 24.7 h, to the left.
- The same window inflates the SpikeFlat rows by about 7% (64.3, 87.0, 74.5 ms vs. steady-state 60.4, 80.6, 69.0).

**A3. Table 7 is wrong or incomplete.**
- `sections/08_appendix.tex:125` says the SpikeFlat ablation arms ran at 1.6e-3 and the Shampoo arms at 1.8e-3. Every 4k summary JSON in `reports/fw_417m_algo_explore_4k_20261209/` and `fw_417m_pruned_verify_4k_20261209/` records 2.0e-3.
- The 4k ablations used warmup 200, which the table does not list.
- `08_appendix.tex:112` gives 124M warmup as 200. Eight of the 27 Table 3 runs record 400: Factored-V ×3, Dense KL-Shampoo ×3, and Dense SOAP seeds 207 and 208. The earlier runs record nothing. Either the table is wrong or the arms are mixed, including within Dense SOAP's own three seeds.
- Matrix betas: the caption (`08_appendix.tex:106`) says 0.95/0.95 for all matrix groups, but the benchmark passes β₁=0.9 for AdamW (`bench_paper_systems.py:430,447`). `[unverified which the training runs used]`

**A4. One ablation row hides 1,303 Householder repairs.**
- "TurboSOAP (1-sided, perm. V) 3.1775" (`sections/tab_ladder_wide_generated.tex:37`) comes from `fw_417m_pruned_verify_4k_20261209/turbo_1side_perm_pruned_summary.json`, with 1,303 QR fallbacks. R4 had 7.
- This confounds the permutation-vs-overlap comparison, so "< 0.002 nats" at `sections/03_full_basis_tracking.tex:35` rests only on R0→R1.
- Is this the run behind "over a thousand Gram-residual fallbacks" at `03_full_basis_tracking.tex:47`? If so, say so and replace the row. The docstring at `procrustes_soap.py:396` calls the power step "TF32-safe", which contradicts the text.
- Grafted Shampoo (2-sided) had 180 repairs. Add a repairs column to Table 5.

**A5. 124M comparisons mix run waves and ranks.**
- Step times in Table 3 and Fig. 3c come from two waves. Dense SOAP is 1067 ms on seed 206 and about 1160 ms on seeds 207–208. Factored-V shows a slower step than Dense-V (1034 vs. 965 ms) despite a faster optimizer.
- "1.17× faster" (`05_scaling_and_frontier.tex:27`) becomes 1.12× on the unloaded benchmark (1139/1017).
- "Isolates the second-moment buffer at matched rank" (same line) is not matched: Dense-V uses rank 256 on d_ff and Factored-V 192, hence the 1.11× rather than 1.00× element gap. Warmup also differs.
- The clean matched comparison is Table 5 Part B at uniform r=256 (3.1782 vs. 3.1775). The 417M "Factored-V beats Dense-V" has the same rank mismatch (384 vs. 256 on d_ff).

**A6. "Structural barrier" (+0.085) is over-read.**
- It rests on one seed, 4k steps, the dev split, and one untuned learning rate (2.0e-3).
- AdamW's own penalty for 1.8e-3 vs. 6e-4 at 1,500 steps is +0.077 (`cal_1500/adamw_lr*.json`). The text itself says "world-frame AdamW at SOAP's high learning rate" (`04_partial_and_lowrank.tex:87`).
- It tests one design, which leaves the core×residual cross blocks unrotated (`train_fineweb.py:1187-1208`).
- Reword in the abstract, §1, §4.2, §5.3, §6 and §7 to "our dual-axis core/residual variant degraded by 0.085 nats in a single short run".

**A7. Tangent-vs-subspace-iteration claim is over-generalised.**
- The control is one configuration (`train_fineweb.py:351-367`): a half step, damping 1e-4 relative to λ_max (which freezes rotations among tail pairs), a Frobenius cap of 0.30, and TF32 arithmetic.
- `03_full_basis_tracking.tex:19,27` and `07_conclusion.tex:4` extend the conclusion to Oja and PAST, which were not run.

**A8. Baseline description and prior-work positioning.**
- "Faithful … KL-Shampoo" (`05_scaling_and_frontier.tex:14`) is too strong. Against Lin et al., `WarmShampoo(variant='kl')` adds γ trace balancing, takes Rayleigh eigenvalues at refresh instead of a per-step eigenvalue EMA, and adds an RMS cap, a fixed relative ridge, an identity-mixed cold start, and T=5 (`train_fineweb.py:831-856,986-1073`). Call it "our KL-Shampoo variant".
- Pro-KLShampoo (May 2026) already has a tracked subspace plus one shared tail eigenvalue from the coupled residual trace, updated by one subspace-iteration step. That is Prop. 4.2's formula on one axis. Cite it next to PPCA at `04_partial_and_lowrank.tex:105`, and state the differences: both axes, diagonal head, scalar tail gain, factored V.
- "Concurrent" and "independently" for May 2026 papers in a December 2026 preprint will be challenged (`02_related_work.tex:12,18`).
- The SOAP paper already evaluates a factorized variant (Adafactor in the eigenbasis, §7.2.1) alongside one-sided. `02_related_work.tex:12,15` mention only the latter.
- EKFAC is SOAP's direct ancestor; it is in `references.bib` but uncited. Fifteen bib entries are uncited in total.
- RoPE, SwiGLU, QK-norm, GQA, RMSNorm and Chinchilla are used without citation.
- Is Li 2018 the right reference for "Lie-group PSGD" rather than Li's 2019 Lie-group paper, and Jalby–Philippe rather than Barlow–Smoktunowicz for BCGS2? `[unverified, from recall]`
- The OKLS entry has no URL, and I could not locate it. `[unverified]`

**A9. 70B and systems claims need scoping.**
- "1.20× elements at 70B" is accounting at r/d_model = 1/16. Nothing below 1/6 was trained, and 1/4 → 1/6 already costs +0.0036 at 417M. No SpikeFlat run exists at 915M.
- "BF16 AdamW" is a reference that was never trained; say so.
- Procrustes "Ref" in Table 6 is the median of four panel refreshes and one full reset. The 196 s reset still occurs every 50 steps, so "cuts refresh spikes" (`06_discussion_and_limitations.tex:9`) is misleading.
- The same line says "3.7–5.3×"; the data give 3.8× and 5.4×, and §5.4 and §7 say 5.4×.
- "Zero panel fallbacks" (same line) is paired with PE8 timings, but the PE8 4k run logged 5 and the 417M benchmark 3.
- The 7B/70B benchmark uses one frozen Gaussian gradient per matrix. State this.

**A10. Smaller code-vs-paper mismatches.**
- Alg. 1 applies the update after the refresh (line 21). The code applies it before the sketch update and refresh, using the previous gains (`spikeflat_kl.py:92-98,180-187,934`).
- PE8 prescale is 1/1.01 in code (`procrustes_soap.py:115`); Table 10 and Alg. 2 line 4 say 1/1.05 (`08_appendix.tex:58,212`).
- The rank rule in §4.2 (`04_partial_and_lowrank.tex:90`) omits the `d−1` and `max(1,·)` terms given in Appendix C and the code.
- "Uniform zero-fallback default across every mode" (`04_partial_and_lowrank.tex:96`) holds only for SpikeFlat; CoreRes, TurboSOAP and KL-Shampoo log 2–8 repairs per run.
- Prose and table deltas use different bases: +0.0346, +0.0500, +0.0847 in text vs. +0.0299, +0.0453, +0.0840 in Table 5.

**A11. Quantitative assertions with no archived artifact that I could find.**
- "95–98% of optimizer FLOPs" (`03_full_basis_tracking.tex:47`).
- The principal-angle statistics (`04_partial_and_lowrank.tex:26`).
- The κ(Y) ≲ 10⁶ claims (`04_partial_and_lowrank.tex:96`).
- "72 arms within 0.0003%" (`08_appendix.tex:93`).
- PE10 for the ladder Procrustes rows: the JSONs do not record the polar mode.
- Every run reports git SHA `5c3d8be` across four days of code changes, so the SHA does not pin a version.

## Tier B: presentation and page budget

| Cut | Pages saved |
|---|---|
| §1: reduce "What the experiments show" to four numbers; merge Tables 1 and 2; fold the "one engine" paragraph into Contributions | 1.0 |
| §2: drop the Kronecker tutorial repeated in §3–4; compress the "five respects" list | 0.7 |
| §3: move precision-boundary constants and fallback anecdotes to the appendix; state the tangent result once | 0.5 |
| §4: move Lemma 4.1 and Prop. 4.3 to the appendix as remarks; move the Polar Express rationale to App. B; trim the three-mode bullets | 1.5 |
| §5.2: stop restating Tables 3–4 | 0.5 |
| §5.3: replace the bullets with two sentences pointing at Table 5 Part B | 0.5 |
| Move the 915M study (Table 5 Part C, Fig. 6a) to the appendix | 0.6 |
| Drop Fig. 6; drop Fig. 3 panels c–d; move Fig. 4 to the appendix or keep 417M only | 1.1 |
| Remove the `\FloatBarrier` before §6 and the float page (pp. 20–21) | 0.6 |
| Trim §5.4 and the "not run" rows in Table 6 | 0.2 |
| Merge §6 and §7 into one 0.7-page section; the regime list and conclusion repeat the abstract | 0.9 |
| References: drop the URL line where an arXiv ID is printed | 0.7 |

- **Title.** Name the result, for example "Low-Rank Coupled-KL Preconditioning Below AdamW State, with a Study of Online Eigenbasis Tracking".
- **Abstract.** At most 170 words and six numbers. State the gap to Dense KL-Shampoo and say "matches Dense SOAP".
- **Structure.** Lead with SpikeFlat-KL. Treat TurboSOAP as the baseline substrate and ProcrustesSOAP and CoreRes as secondary. Both secondary methods rest on single-seed effects of 0.003–0.006.
- **Tables 3 and 4.** Use the same Δ reference row. Print per-seed deltas or the cross-seed SD of Δ instead of the eval-only SE; the manifest already computes it.
- **Fig. 3.** Plot Δ vs. Dense SOAP or break the axis so AdamW does not flatten everything. Give Factored-V r=192 and r=384 distinct markers.
- **Fig. 5b.** Move the legend outside and crop the y-axis to the data.
- **Table 9.** Halve the notation table; most symbols are defined where used.

## Tier C: optional experiments (non-blocking for arXiv)

1. One higher-LR full-horizon run on seed 206 for Dense KL-Shampoo, TurboSOAP and Factored-V r=384, so every headline arm has the control Dense SOAP got.
2. KL-SOAP at 4k steps, to separate frame from coupling.
3. Dual-axis CoreRes with a three-point learning-rate sweep, a variant that rotates the cross blocks, and an AdamW 4k-step reference.
4. A SpikeFlat rank-fraction sweep down to r/d = 1/16, and one SpikeFlat run at 915M.
5. A third 417M seed and one same-seed replicate to measure run-to-run noise.
6. A Pro-KLShampoo comparison at 124M.
7. An actual BF16 AdamW run, plus measured peak memory. At 417M the benchmark shows 13.2–13.5 GiB for SpikeFlat vs. 14.6 for FP32 AdamW.
8. A systems benchmark with changing gradients.

Sources:
- [Milligan et al., arXiv:2605.26327](https://arxiv.org/abs/2605.26327)
- [Nam & Ahn, arXiv:2606.02365](https://arxiv.org/abs/2606.02365)
- [Sun & Wei, Pro-KLShampoo, arXiv:2605.06316](https://arxiv.org/abs/2605.06316)
- [Yu et al., arXiv:2611.16905](https://arxiv.org/abs/2611.16905)
- [Lin et al., KL-Shampoo, arXiv:2509.03378](https://arxiv.org/abs/2509.03378)
- [Vyas et al., SOAP, arXiv:2409.11321](https://arxiv.org/html/2409.11321)