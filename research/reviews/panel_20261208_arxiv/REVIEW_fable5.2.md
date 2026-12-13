<!-- PROVENANCE HEADER
Reviewer: claude-fable-5-2 (resolved modelUsage keys: ['claude-fable-5-2'])
CLI: /root/.local/bin/claude -p --model fable --effort xhigh --no-session-persistence --add-dir /workspace/TurboSOAP --tools "Read,Glob,Grep,WebSearch,WebFetch" --output-format json
Session ID: 6686f331-d215-40d5-a27a-181b196c8229
Duration: 1574.9s (78 turns) | Cost: $33.1920
Tokens: input=70, cache_read=20729275, cache_create=797294, output=124914
Word count (verbatim body): 3528
Status: is_error=False, stop_reason=end_turn
-->

# Independent review: *Tracking Eigenbases on Tensor Cores* (arXiv report, 2026-12-08)

## Verdict

The generated tables match `stats_manifest.json` and most quoted ratios reproduce. The method sections do not match the code in several places, and the most serious case is SpikeFlat-KL. The three propositions are mathematically correct but narrower than the prose claims. Several headline empirical claims rest on single-seed short pilots, n=2, or synthetic benchmarks.

**How this was checked.** I read the LaTeX, manifest, generator scripts, four PNGs, `main.log`, the optimizer code and report JSONs. I did not execute code, recompute bootstrap SEs, or open the `.npz` files or `main.pdf`. I did not read `research/reviews/`.

**Bibliography is entirely `[unverified]`.** WebSearch, WebFetch, the reference-lookup tool and the paper-database tools were all denied by this session's permissions, and the hosted lookup server failed to connect. Citation remarks below are from memory or internal consistency only.

Tags: `[code]` seen at file:line, `[archive]` seen in a report JSON, `[arith]` recomputed from the manifest, `[derived]` my own derivation, `[inferred]` my estimate.

---

## 1. Number, table, figure and code consistency

### 1A. Paper versus code

**C1. SpikeFlat-KL is described differently from what runs.**
- **Exponent.** `04_partial_and_lowrank.tex:60–63` defines P with powers of −1/4. The code uses −1/2: `tau = (tail_mean + eps).pow(-0.5)` and `diff_w = (lam_eff + eps).pow(-0.5) - tau` (`spikeflat_kl.py:179–180`). `[code]`
- **Sketch statistic.** The paper's sketch is an EMA of G Gᵀ Q, with tr(C) from an EMA of ‖G‖²_F (`04:41–43, 73`). The code accumulates the coupled statistic (G̃P_R)(G̃P_R)ᵀQ_L / n and its trace (`spikeflat_kl.py:146–154`). In sandwich mode G̃ is the Adam-whitened gradient G/(√v̂+ε) (`:145`). A gauge rebalancing between left and right factors (`:215–221`) is also undisclosed. `[code]`
- **The 124M "zero-V" arm has no V and no sandwich.** The docstring defines `adam_sandwich=False` as "zero V buffer, pure Woodbury P_L M P_R" (`spikeflat_kl.py:19–21`), and V is allocated only in sandwich mode (`:749–751`). `[code]`
  - The state size confirms it: 579.06 MiB = 162 (BF16 M only) + 416.8 (rank 384+32 on every axis) + scalars. `[arith]`
  - The 124M JSONs do not record the mode flag, so the link from label to mode is `[inferred]` from the label, the byte count and the code.
  - `05_scaling_and_frontier.tex:17` calls this arm "zero-V / world-coordinate V^{-1/4} sandwich". The abstract's 3.0400 therefore comes from a different algorithm than its 2.7761, and Prop. 4.3 and the A.2 formula do not apply to it.
- **Update clipping.** A per-matrix RMS cap is applied to the update (`spikeflat_kl.py:137–140`); the 417M configs record `"rms_cap": 1.0` `[archive]`. It is not in the paper.
- **Sandwich wording.** `04:81` says D^{1/2} acts "on both outer sides". The code applies one factor to M before P_L·P_R and one after (`spikeflat_kl.py:134–136`), which is what Prop. 4.3 assumes.
- **`r` and `w` are undefined.** `w` is the rank cap on d_ff axes and `r` the cap on d_model axes (`train_fineweb.py:310–312`). At 417M `rank_frac=0.5` `[archive]`, so r=768 is half of d_model.

**C2. The Procrustes equations in §4.1 are not what the code computes, and cannot be right as written.**
- Step 1 says the head component is projected out (`04:11`). The code runs sCholQR3 directly on Z₁ = C Q₁ (`procrustes_soap.py:293`).
- The paper sets P_c = (I − Q₁Q₁ᵀ)U₁ (`04:12–15`). The code sets `p_c = u1 + q1·r_p` (`:321`) and W₁ = X(I + sym S₀)⁻¹ with X = Q₂ᵀU₁ (`:333–335`). `[code]`
- With the paper's P_c the new tail stays inside span(Q₂), so it cannot be orthogonal to U₁, and T₂₁ would be zero. That contradicts the paper's own T₂₁ = −X R_pᵀ, which is correct for the code's formula. `[derived]`
- Correct form: Q₂,new = Q₂ − (U₁ + Q₁R_p)(I + S₀)⁻¹Xᵀ, with S₀ = R_pᵀQ₁ᵀU₁.
- W₁ is used for two different objects; Z_c, R_p and X are never defined. The code also checks diag(S₀) ≥ −tol (`:311–314`) and computes Z₁ with TF32 by default (`tf32_z1=True`, `:710, 1053`).

**C3. The §3.2 pipeline, shift, guard and sort key differ from the code.**

| Item | Paper (`03_full_basis_tracking.tex`) | Code |
|---|---|---|
| Structure | sCholQR3, then BCGS2 fallback, then keep Q_sort; "avoiding cuSOLVER entirely" (`:29–30`) | 8-panel block CGS2 with per-panel sCholQR3 is the primary path (`procrustes_soap.py:380–435`); failed lanes go to `torch.linalg.qr` (`train_fineweb.py:438–442`, `procrustes_soap.py:1197–1227`) |
| Cold init | not stated | `torch.linalg.eigh` (`train_fineweb.py:488–495`) |
| Shift | max(1e-6·max A_ii, ε‖Z‖²_F), then two unshifted passes | max(1e-5, 2.5e-7·√n·k), then 1e-6, then 0 (`procrustes_soap.py:158–159`); about 8e-3 for a 4096×512 panel |
| Norm clamp | 1e-12 | 1e-30 (`:156`) |
| Guard | ‖QᵀQ−I‖_F/√d > 1e-3 | max row-sum ‖QᵀQ−I‖_∞ < 1e-2 (`:143–146, 429–430`; `train_fineweb.py:428`) |
| Sort key | row sums of V′, attributed to Vyas et al. (`:25`) | Rayleigh quotients diag(QᵀCQ) (`procrustes_soap.py:374, 394`; `train_fineweb.py:689`) |

- "Eliminating cuSOLVER calls" holds only on the steady-state path. Cold init and every fallback use cuSOLVER, so the "QR fallbacks" column in Table 8 counts Householder repairs.
- The guard norms are different, not ordered. It is the same row-sum norm that §4.1 calls "O(k)-inflated".
- V.sum is used only to pick the Procrustes panel (`procrustes_soap.py:1047, 1314`). Upstream SOAP's sort key is `[unverified]`; my recollection is that it also uses the Rayleigh estimate.

**C4. The ladder does not change "exactly one factor per rung" (`03:35`).**
- Rung 1 is `regular_soap`: an eager per-parameter loop with no `torch.compile` (`train_fineweb.py:609–708`). Rung 2 is `turbosoap`: batched, compiled kernels with rotated-frame momentum (`:360–535`). `[archive]`
- The 1.35× of R1→R2 therefore bundles batching, compilation and precision. The same holds for every "versus stock SOAP" speedup.
- TF32 is enabled globally (`train_fineweb.py:1494`) and the baseline disables it only during init and refresh (`:630–639, 685–708`). Its "FP32" covariance products on ordinary steps are TF32.

**C5. Appendix A.2 byte formulas.**
- **"1-sided".** Only matrices with a dimension above the cap are one-sided; attention matrices stay two-sided (`train_fineweb.py:381–383`). With that rule 3,078 MiB reproduces exactly `[arith]`. The text at `07_appendix.tex:48` does not say this.
- **SubspaceCoreRes.** `07:49` gives 3,402 MiB at 417M; measured is 3,510. The state also holds core moments and 32 oversample columns (`train_fineweb.py:1092–1101`). The correct count, 4mn + 6d_m² + 4d_m·r + 6d_ff(r+32), gives 3,510 `[arith]`. The bench's own function (`bench_paper_systems.py:196–200`) is right, so the tables are right and the text formula is wrong.
- **SpikeFlat-KL.** `07:50` is right for sandwich arms (2,022 and 2,468 reproduce) and wrong for zero-V.

**C6. Undocumented settings.**
- Global gradient clipping at 1.0 (`train_fineweb.py:1572`), BF16 autocast, warmup of 120–500 steps, cosine floor 0.1, and the auxiliary AdamW settings are not in Table 7.
- WarmShampoo is never defined (`train_fineweb.py:714–719`).
- `07:58` gives AdamW betas (0.9, 0.95), but the CLI defaults 0.95/0.95 are passed straight through (`:1305, 1433–1434`). The JSONs do not record betas, so the archives cannot confirm either value.

**C7. "Zero graph breaks" does not discriminate between arms.**
- Kernels are compiled with `fullgraph=True` (`train_fineweb.py:401`), so a break would raise.
- `step()` itself is uncompiled Python with a host sync per refresh (`:438`; `spikeflat_kl.py:851`).
- The uncompiled Householder baseline also records 0, as Table 5's caption says. The claim that `torch.linalg.qr` "stalls `torch.compile`" (`03:25`) has no supporting measurement.

### 1B. Text versus numbers

| ID | Location | Claim | What the archive shows |
|---|---|---|---|
| N1 | `00_abstract.tex:2` | "3.4× at 1.2B–417M 1-sided" | Untraceable. Available ratios: 5.6 (347.0/62.0), 6.05 (350.9/58.0), 4.2 (260.6/62.0), 2.76 (159.8/58.0). No RegularFP32SOAP run exists at 1.2B. |
| N2 | `05:17` | All basis-tracking methods beat Muon (3.0453) | SpikeFlat-KL r=192 is 3.0477. Muon also has less state (162 vs 576 MiB) and a faster step (13.8 vs 21.5 ms). |
| N3 | `06:10` | SpikeFlat-KL is 0.63–0.95× at 417M–70B | 70B is 0.56× (284.5/510). |
| N4 | `01:8` | 3.69–4.59× with 7B and 70B figures | 7B is 3.92×; 3.69× is the 124M/417M value. §5.3 says 3.92–4.59. |
| N5 | `tables_generated.tex:81`; `04:56` | Thin sCholQR3 "(r=512)": 3.4 / 4.5 ms | Bench uses min(1024, d/2)+32 = 1056 columns (`bench_paper_systems.py:320`). §4.2 attributes these timings to SubspaceCoreRes, whose measured step is slower than 1-sided TurboSOAP (2,146 vs 1,751 ms at 7B). |
| N6 | `tables_generated.tex:90` | RegularFP32SOAP "(OOM)" at 7B/70B | Hard-coded string (`build_stats_and_tables.py:444`); no such arm was run. A real OOM is omitted: SubspaceCoreRes r=512 at 1.2B has `status: "oom"`. |
| N7 | `03:30`; abstract | QR fallbacks "4–6 per 32k run"; "zero Procrustes fallbacks" | True for the cited runs. Elsewhere: 7–10 QR in the 4k ladder runs, 13 in 915M BCGS2, and 125 / 58+4 proc / 147 / 76+7 proc in 32-step bench arms. Causes not diagnosed. |
| N8 | `07:72` | Guard fix improved CE 3.1832 → 3.1815 | 111 → 0 is solid. The two runs also differ in world size (1 vs 4) `[archive]`, so the CE attribution is confounded. The 1.06e-2 → 2.0e-3 asymmetry figures appear in no artifact I read. |
| N9 | Table 5 Part A | Common timing axis | The two Procrustes rows are 4-GPU runs; the others are 1-GPU. The bench gives 260.6 ms for 2-sided TurboSOAP (1.33× over baseline), against 159.8 ms in the ladder. |
| N10 | abstract; Fig. 2b | Refresh 4.7–9.8× faster | One matrix, synthetic Wishart-plus-ridge covariance, exact-eigenvector start (`bench_paper_systems.py:315–318`); transport and the q=50 resets excluded. Amortized over p=10/q=50 the gain is 2.2× at 4096 and 3.2× at 8192 `[arith]`. Householder beats BCGS2 for d ≤ 2048 (2.8 vs 13.6 ms at 768). |
| N11 | `05:43`; Table 6 | 7B/70B latencies | Frozen i.i.d. Gaussian "gradients" on 1–2 layers, scaled by depth (`bench_paper_systems.py:230, 215, 270`). At 70B the step is 39.5 s against AdamW's 1.27 s, and non-refresh steps alone are 22.1 s. |
| N12 | abstract | Optimizer-only speedups | At 417M the optimizer is 12% of the step; 5.6× on the optimizer is 1.11× throughput. Tok/s values are extrapolated from the bench, not measured. |
| N13 | abstract; Fig. 1a | "Match or improve upon RegularFP32SOAP (3.0431)" | That is one seed at one LR. Same-seed gap is −0.0015; paired Δ vs AdamW is −0.0485 for both. |
| N14 | Table 2 | Transport "essential for speed / quality" | No no-transport ablation exists for Procrustes or SubspaceCoreRes. The table is never referenced. |
| N15 | `05:28–30`; `01:39` | "Two-axis synergy" | No arm combines the two. Procrustes is +0.0031 CE and faster; SubspaceCoreRes is −0.0060 CE and 23% slower. Single seed, 1,500 steps. |
| N16 | `03:13`; `01:7` | BF16 C "destroys dynamic range" | BF16 has FP32's exponent range; the loss is precision. No experiment in the report stores C in BF16. |

**Verified consistent.**
- Every value in Tables 3–6 and 8 against the manifest.
- Token counts and Table 7 presets against `MODEL_PRESETS`.
- The 31.8%, 67.9% and 63.3% savings.
- The 9.5×, 5.6×, 4.3×, 6.05×, 2.20×, 1.39× and 5.33× ratios.
- Global batches are identical at any world size (`train_fineweb.py:1559`), so cross-world-size CE pairing is valid.
- The sealed-test guard exists (`:1478–1479`).
- The build is 18 pages with no undefined references, one 3 pt overfull box and one float-specifier warning.

---

## 2. Mathematical and statistical rigor

**M1. Prop. 4.1 (transport residual).** The proof is correct `[derived]`, and the transport matches `trans_Y` (`spikeflat_kl.py:200–201`; `train_fineweb.py:875–876`).
- A free sharpening: since I − QQᵀ is idempotent, ‖C‖ can be replaced by ‖C(I − QQᵀ)‖₂, roughly λ_{r+1} when Q is near the dominant subspace. The stated bound says little about eigenvalues far below λ₁.
- It is a one-step bound; errors accumulate through E. "Explains precisely" overstates it.
- In code Q is BF16-stored, U = orth(Y) depends on E, and for SpikeFlat-KL "C" is the coupled, whitened statistic (C1).

**M2. Prop. 4.2 (forward-KL tail).** The derivation and uniqueness are correct `[derived]`, and the code's τ uses d − r (`spikeflat_kl.py:176`).
- Clamp, head floor and ridge are disclosed.
- Not disclosed: the −1/2 power, the coupled and whitened statistic, the trace EMA actually used, and that the floor is applied after τ is computed.
- Free strengthening: Rayleigh quotients are the jointly optimal diagonal head for fixed Q.

**M3. Prop. 4.3 (congruence and Araki).**
- (a) is correct but trivial. It gives ⟨M, S(M)⟩ > 0 for the momentum, not descent against the current gradient.
- (b) The final display is correct. The parenthetical "p=2, q=1/2" (`07:34`) yields an instance with S on the majorizing side, then repairs it by substitution; cite the r=2 case directly.
- det(S) = det(T) and κ(S) ≤ κ(T) both hold `[derived]`. "Strictly more concentrated" (`04:87`) should be "weakly", with equality iff A and B commute.
- T is called the "exact inverse root" without naming the curvature model. It is H^{-1/2} for H = B⁻¹A⁻²B⁻¹, and no argument is given that this is the right target.
- Log-majorization bounds neither ‖S − T‖ nor eigenvector alignment. The proposition does not cover the zero-V arm or the RMS cap.

**M4. Rayleigh V.sum identity.**
- The per-step identity holds in two-sided mode (it needs Q_RQ_Rᵀ = I) and trivially in one-sided mode.
- The EMA-level claim needs β₂ = `shampoo_beta` (both 0.95 by default, `train_fineweb.py:1433–1435`) and a fixed basis.
- After each refresh, (T∘T) transport drops the cross terms of QᵀCQ, so row sums are approximate. "We prove equals" (`01:37`) should be weakened.
- The explorer result does not support "strictly outperforms": at 915M the gap is 0.0013 with eval SE about 0.0011. The principal-angle explanation is not measured.

**M5. Structured variance transport.** With the code's formula, T₂₁ = −X R_pᵀ and T₁₂ = Xᵀ, so the block matrix with diagonal tail 1 − ‖X_j‖² is exactly doubly stochastic `[derived]` (`procrustes_soap.py:483–511`). Mass conservation and O(mnk) hold. The dropped tail–tail terms are fourth order in the rotation angle, which is worth stating.

**M6. Frobenius symmetry guard.**
- It bounds head–tail orthogonality: ‖U₁ᵀQ₂,new‖₂ ≤ ½‖S₀ − S₀ᵀ‖_F when sym(S₀) ⪰ 0 `[derived]`. The paper never says this.
- It is an upper bound, not "exact". For a k×k matrix both the row-sum and Frobenius norms sit within √k of the spectral norm, so "O(k)-inflated" does not explain the improvement.
- The chol(I + sym S₀) remark is correct.

**M7. Precision lens `[inferred]`.** Rounding an orthonormal Q to BF16 should give ‖QᵀQ − I‖_F/√d of about 2e-3. That is above the paper's stated 1e-3 acceptance level, so "κ(Q)=1 identically" holds only to about 1e-3 for stored bases. Measure and report it.

**M8. sCholQR3 at κ ≥ 10⁸.** FP32 theory covers κ up to roughly 10⁷. The method works because column-normalized C·Q_sort is nearly orthogonal; otherwise it falls back to Householder.

**M9. The √2 learning-rate claim.**
- "We prove" (`01:36`) rests on one control point, one seed, 4k steps, with no derivation. It shows sufficiency, not mechanism.
- The 1,500-step calibration runs at 417M `[archive]` do not fit a clean √2 rule:

| LR | 2-sided RegularFP32SOAP | 1-sided TurboSOAP |
|---|---|---|
| 1.2e-3 | 3.4534 | 3.4524 |
| 2.2e-3 | 3.4398 | 3.4251 |
| 4.0e-3 | 3.4341 | 3.4277 |

- One-sided at 2.2e-3 beats two-sided at every tested LR by at least 0.009. Caveat: different implementation classes, single seed.
- `[inferred]` The full-horizon −0.0063 against RegularFP32SOAP is therefore not isolated from learning rate. The baseline ran at one LR per scale (1.8e-3 against a √2-equivalent of 2.26e-3), and the effect matches the ladder's own LR effect (−0.0057).

**M10. Statistical reporting.**
- The moving-block bootstrap is implemented correctly (`build_stats_and_tables.py:24–37`).
- Tables 3–4 print unpaired eval SE (about 0.012–0.013), far larger than the deltas. The paired SEs (0.00025–0.0007) are in the manifest but not shown.
- With n=2 the paired tests are weak `[arith, inferred]`:
  - 1-sided vs RegularFP32SOAP: t = −4.3, df=1, p ≈ 0.15.
  - SpikeFlat-KL r=768: 95% CI about ±0.0034 around −0.0040.
  - The 124M comparison against AdamW (n=3, t ≈ −36) is solid.
- Ladder and 915M SEs are eval-only on one seed. Full-horizon seed SD is 0.0006–0.0031, so differences of 0.001–0.003 are not established, including "loss-invariant" and the Procrustes cost.
- 417M learning rates came from 1,500-step grids and were then set off-grid (1.8e-3, 1.6e-3). "Matched grid tuning" (`06:19`) does not describe that.
- Sealed-test scores also exist for non-selected sweep arms. The chosen LRs coincide with dev ties, so I see no evidence of test selection, but it should be disclosed.

---

## 3. Exposition, citations and visuals

**E1. Undefined shorthand.**
- Labels: `s206`, `zero-V`, `sand`, `w=256`, `trans_Y`, `PE10`, `QR10`/`QR50`, `FQ Dev CE`, WarmShampoo, "Chinchilla", "hyperball scaling".
- "1s" means one seed in Fig. 1a and one-sided everywhere else.
- Names drift: RegularFP32SOAP / RegFP32SOAP / RegSOAP / "stock SOAP"; one-sided / 1-sided / `one_sided`; roman versus `\texttt` method names.
- Symbols are overloaded: p, q, τ, s, T, D, S and W₁.

**E2. Structure.**
- Tables 5 and 6 are cited two sections before they appear.
- Table 2 and Appendix A.2–A.4 are never cited from the main text.
- The algorithm packages are loaded but there is no algorithm box.
- The abstract is one paragraph with about forty numbers.
- "Open, compiled PyTorch realization" (`02:11`) should be reworded while no code is linked.

**E3. Figures.**
- **Fig. 1.** The "BF16 AdamW" labels are crossed by the unlabeled FP32 dashed line in both panels. AdamW compresses the region of interest into the bottom fifth of panel (b).
- **Fig. 2a.** The R0 and R3 callouts overlap. There are no error bars, and the Procrustes point comes from a 4-GPU run.
- **Fig. 2b.** The y-label says "Batch" but the batch is one matrix. The x-axis is categorical, not log. The caption omits that Householder wins below d=4096.
- **Fig. 3a.** The Procrustes and SubspaceCoreRes callouts touch. Text reads "delta" and "+/-".
- **Fig. 3b.** The "0.63x (7B)" label is struck through by the 1.0× line.
- **Fig. 4.** Inset titles say "Final Quarter" but show the last 17–20%. Three 417M curves are indistinguishable. RegularFP32SOAP is silently absent from panel (a).

**E4. Citations (all `[unverified]` externally).**
- **FOAM.** `02:8` calls Nam and Ahn a "state-folding method", while the bib title is "Frequency and Operator Error-Based Adaptive Damping". One of the two is wrong.
- **BCGS2.** `02:14` and `03:30` expand it as "Björck–Golub"; the code calls it panel-blocked classical Gram–Schmidt (`procrustes_soap.py:382`). It has no citation.
- **KL-Shampoo.** The summary at `02:5` ("inverse fourth roots") looks inaccurate from memory. It matters because the code follows the −1/2 convention.
- **Milligan et al.** It overlaps the central thesis and gets one clause.
- **APOLLO** is uncited. The "ICLR 2026" and "NeurIPS 2026" notes and the four 2026 arXiv IDs could not be checked.

---

## 4. Prioritized action plan

### Tier A — must fix (no new runs)
1. **SpikeFlat-KL (C1).** Rewrite §4.2 to match the code: −1/2 powers, coupled and whitened sketch, gauge balancing, RMS cap, sandwich order. State that the 124M r=384 arm is the no-V, no-sandwich variant and fix the abstract, `05:17`, A.2 and the scope of Prop. 4.3.
2. **Procrustes equations (C2).** Replace P_c and W₁ with the code's formulas and remove the projection step.
3. **§3.2 (C3).** Describe the real pipeline, shift, guard and sort key. Scope "cuSOLVER-free" to the steady-state path and say fallbacks are Householder.
4. **Ladder (C4).** Drop "exactly one factor" for R1→R2, or state that it also switches to batched compiled kernels.
5. **Numbers (N1–N6).** Correct the 3.4×, the Muon sentence, 0.63× → 0.56×, the 3.69× range and the "r=512" caption. Replace the hard-coded "(OOM)" with "not run" and report the real 1.2B OOM.
6. **Overclaims.** Replace "we prove" for empirical results (M4, M9), "essential" (N14), "synergy" (N15) and "strictly" (M3, M4). Reword the BF16 "dynamic range" sentence (N16).
7. **Appendix (C5, M3).** Fix the SubspaceCoreRes and one-sided byte formulas, and simplify the Araki step.
8. **FOAM (E4).** Resolve the text-versus-bib inconsistency.

### Tier B — high-value polish (no new runs)
1. Disclose benchmark provenance (N9–N12): synthetic gradients, single-matrix refresh, world sizes, amortized speedups, and end-to-end throughput next to optimizer-only factors.
2. Show paired eval SEs in Tables 3–4, state the n=2 caveat, and document the LR protocol (M10).
3. Complete Table 7 (C6) and define the Table 8 fallback columns.
4. Add the free sharpenings to Props. 4.1 and 4.2, and say what the symmetry guard bounds (M1, M2, M6).
5. Define every label in E1, add an algorithm box and a notation table, and cite Table 2 and the appendix (E2).
6. Fix the figure issues in E3.
7. Reword "open realization", expand the Milligan et al. comparison, and cite BCGS2 and APOLLO (E2, E4).
8. Qualify the fallback claims and the 3.1832 → 3.1815 attribution (N7, N8).

### Tier C — optional experiments (non-blocking)
1. A full-horizon LR sweep for RegularFP32SOAP, including √2× the one-sided LR, with at least three seeds at 417M.
2. Ladder and 915M arms on 3 seeds and a longer horizon; a combined Procrustes + SubspaceCoreRes arm.
3. A matched SpikeFlat-KL ablation: sandwich versus zero-V at equal rank, with and without the RMS cap, at both scales.
4. A BF16-covariance arm, and measured ‖QᵀQ − I‖ for stored bases (M7).
5. No-transport ablations for Procrustes and SubspaceCoreRes.
6. Muon and Shampoo at 417M.
7. Refresh benchmarks on real covariances with batched factors, and a same-class Householder-versus-BCGS2 timing.
