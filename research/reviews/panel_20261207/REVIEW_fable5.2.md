<!-- PROVENANCE HEADER
Reviewer: claude-fable-5-2 (resolved modelUsage keys: ['claude-fable-5-2', 'claude-haiku-5-5'])
CLI: /root/.local/bin/claude -p --model fable --effort xhigh --no-session-persistence --tools "Read,Glob,Grep,WebSearch,WebFetch" --output-format json
Session ID: 62182845-ef58-49b2-8f0e-b5cb7845d544
Duration: 1242.2s (55 turns) | Cost: $15.7961
Tokens: input=34, cache_read=8503049, cache_create=661659, output=83246
Server tool use: web_search_requests=0, web_fetch_requests=0
Word count (verbatim body): 3010
Status: is_error=False, stop_reason=end_turn
-->

# Independent adversarial review: `TurboSOAP` and `SpikeFlat-KL` (2026-12-07)

## Bottom line

- **The headline σ's are not what they appear to be.** They are per-window evaluation errors, not run-to-run errors. At the seed level, no SOAP-family vs SpikeFlat comparison is established, including the "reversal" in Puzzle A.
- **SpikeFlat-KL is not yet a flagship.** At r = d/2 it is indistinguishable from one-sided TurboSOAP at both scales, with 20–25% fewer state bytes and a 2.3× slower optimizer step at 417M. At r = d/4 it is about 0.006 CE worse at 417M; the matching 124M figure confounds rank with the sandwich.
- **"Sub-AdamW memory" for the sandwich variant is a storage-precision artifact.** It stores M and V plus sketches, so it holds more numbers than Adam; it is smaller only because M/V are BF16 while the AdamW baseline is FP32.
- **Baseline tuning is asymmetric.** AdamW and stock SOAP were not LR-tuned at the training horizon, and LR is entangled with weight decay there.
- **Closest prior work is missing from the plan.** FOAM (one-sided SOAP, NeurIPS 2026), COSMOS (ICLR 2026), Sketchy (NeurIPS 2023) and KL-Shampoo (ICLR 2026) bracket both papers.

One tool was blocked: the citation-verification connector was denied in this session, so I verified references by web search instead. Items I could not confirm are marked `[unverified]`. The advisor consult also timed out, so this review is mine alone.

## Cross-cutting finding: the statistics

The "σ" values divide a paired difference by the per-window standard error of one fixed evaluation set. Pooling windows across seeds treats 12,288 windows as independent draws, but the unit that varies is the training run. Recomputed with seed as the unit, from the per-seed sealed-test values in the audit log:

| Contrast | Per-seed Δ CE | Mean | Seed SD | t (df) | Two-sided p |
|---|---|---:|---:|---:|---:|
| 124M `sf_r384_zeroV` − `turbosoap` | −0.0028, 0.0000, −0.0008 | −0.0012 | 0.0014 | −1.4 (2) | ≈ 0.29 |
| 124M `sf_r384_zeroV` − `muon` | −0.0062, −0.0042, −0.0055 | −0.0053 | 0.0010 | −9.0 (2) | ≈ 0.01 |
| 417M `turbosoap` − `sf_r768` | −0.0005, −0.0040 | −0.0023 | 0.0025 | −1.3 (1) | ≈ 0.42 |
| 417M `turbosoap` − `regular_soap` | −0.0048, −0.0078 | −0.0063 | 0.0021 | −4.2 (1) | ≈ 0.15 |
| 417M `sf_r768` − `regular_soap` | −0.0043, −0.0037 | −0.0040 | 0.0004 | −13 (1) | ≈ 0.05 |

Cross-family paired differences vary by 0.0015–0.0025 CE between seeds, which is the size of the effects being claimed. The gaps to AdamW (≈ 0.045) survive; that is the only SOAP/SpikeFlat-family claim that does. The same pattern is in the 109M 10k data (−0.004 vs −0.009 across two seeds).

## 1. Paper organisation and framing

**Recommendation: merge into one paper, or flip the order and rescope.** The current plan (SpikeFlat flagship first, "oral/spotlight candidate") rests on short-horizon results that did not hold at 32k steps.

Why one paper is stronger:
- Each method is the other's main comparator, and SpikeFlat's only selling point (bytes) only reads on a shared frontier plot.
- FOAM already occupies "one-sided SOAP, half the state, Muon-class wall-clock, 124M–760M". A standalone TurboSOAP paper loses its sharpest claim.
- The robust findings are a set: the engineering ladder is lossless, rank must scale with d, and short-horizon rankings do not persist.

If you keep two papers, give each the same shared table (same runs, seeds, sealed test) with both methods in it, and state the 417M result in both abstracts.

- **TurboSOAP, first, systems framing.** Claim equal quality to stock SOAP at 3.1× less state and 6× faster step. Do not claim it beats stock SOAP on CE (see §3). Procrustes goes to an appendix.
- **SpikeFlat, second, as a rank study.** "How much curvature rank does LLM pretraining need?" The r/d law, the flat-tail completion and the sandwich for wide layers are the content. Position it as the memory-lean end of the frontier.

The Pareto identity for SpikeFlat is not secure yet. At 124M, Muon recovers 89% of SpikeFlat's gain over AdamW at 28% of its bytes. Until Muon and a BF16-state AdamW are on the 417M plot, the low-memory corner belongs to Muon.

Three framing changes regardless of split:
- Report state at matched precision. At 417M, `sf_r768` is 1.90× a BF16-state AdamW; `turbosoap` is 2.37×; Muon is 0.5×.
- Drop "strict O(d·r)" from the title. Every configuration that matches SOAP uses r = d/2 (sketch width 52–54% of d).
- Keep the 7B/70B table as analytical memory only. It assumes r/d of 3–12%, where there is no quality evidence and the trend runs against it.

## 2. Prior work and novelty

| Work | Overlap | What you must show |
|---|---|---|
| KL-Shampoo / KL-SOAP — Lin, Lowe, Dangel, Eschenhagen, Xu, Grosse (2025; ICLR 2026), arXiv:2509.03378 | SpikeFlat is a low-rank approximation of this. Your `full_kl_shampoo_T2` "oracle" is essentially a reimplementation. | Full-rank KL-Shampoo at the full horizon, ideally with the official code. Otherwise the gain is attributed to prior work. |
| Sketchy — Feinberg, Chen, Sun, Anil, Hazan (NeurIPS 2023), arXiv:2302.03764 | Low-rank sketch of each Kronecker factor plus a scaled-identity term for the tail (my recollection of the method; the search confirmed the paper but not this detail). | EMA sketch + trace-calibrated tail vs Frequent Directions + escaped mass, as an ablation. |
| COSMOS — Liu, Xu et al. (2025; ICLR 2026), arXiv:2502.17410 | SOAP on the leading eigensubspace, Muon on the remainder. Closest published competitor in the same niche. | Head-to-head at 124M. Distinguish two-sided coupled vs their construction, and flat tail vs normalised remainder. |
| FOAM — Yu, Heo, Yun, Han (NeurIPS 2026), arXiv:2611.16905 | Input-side-only SOAP with a factored second moment. Directly overlaps TurboSOAP one-sided. Note you retired factored-V; they report it works. | Head-to-head; explain the factored-V discrepancy. |
| One-sided Shampoo — Xie, Wang, Reddi, Kumar, Li (ICML 2025), arXiv:2503.10537; ASGO — An et al. (2025), arXiv:2503.20762 | Theory and experiments for one-sided preconditioning. | Cite for the one-sided claim. The SOAP paper itself also has a one-sided variant (from memory). |
| 4-bit Shampoo — Wang, Zhou, Li, Huang (NeurIPS 2024), arXiv:2405.18144 | Low-precision eigenvector storage. | Cite for precision separation. |
| Wen, Hall, Ma, Liang (2025; ICLR 2026), arXiv:2509.02046, and part II "Hyperball" (2026), arXiv:2606.16899 | Matrix-optimizer speedups shrink from 1.4× to 1.1× with scale; AdamW is commonly under-tuned; gains depend on weight-decay handling. | Your protocol must meet this bar. It currently does not. |
| Semenov, Pagliardini, Jaggi (2025), arXiv:2509.01440 | Benchmark protocol for LLM-pretraining optimizers. | Cite; align protocol. |
| Muon at scale — Liu, Su et al. (2025), arXiv:2502.16982; Dion — Ahn, Xu, Abreu, Langford (2025), arXiv:2504.05295; Polar Express — Amsel, Persson, Musco, Gower (2025; ICLR 2026), arXiv:2505.16932; ARO — Gong et al. (2026), arXiv:2602.09006 | Baselines and the polar-iteration source for Procrustes. | Cite; Muon is a required baseline. |

Also cite Tipping & Bishop (1999) probabilistic PCA for the flat tail (see §5; from memory). SPlus (Frans et al., arXiv:2506.07254), Purifying Shampoo (Eschenhagen et al., arXiv:2506.03595), LDAdam, Fira, APOLLO and Scion are `[unverified]` here: IDs are from memory. Two different papers are named FOAM; the other is arXiv:2512.07112 (state folding).

## 3. Methodology, baselines and code audit

**Muon at 417M.** Omitting it is a weak-reject magnet for either paper. It is the 0.25× memory point and the dominant baseline in this literature.

**1.2B and downstream evals.** A 1.2B run is not required for acceptance, but without it the scaling claims must be cut back. Downstream and long-context evals are cheap on existing checkpoints; a 0.002 CE gap will not show up, so they only confirm no pathology.

**Weight decay is a confound.** Decay per step is lr·wd, so at fixed wd = 0.10 the arms differ by up to 3× (417M: AdamW 6e-5, SOAP/SpikeFlat 1.6–1.8e-4). Your own log shows the long-horizon LR optimum is set by over-decay (`turbosoap@7.5e-3` → 3.0868). The only wd check ran for 3k steps, where decay has barely acted.

**Baseline tuning at horizon.**
- AdamW ran one LR at full horizon at both scales, chosen from 1.5k–2k-step screens. TurboSOAP's optimum moved from 9e-3 to about 2e-3 between those horizons.
- `regular_soap` at 417M was never bracketed (best at the top of its sweep, 4.0e-3) and then ran at 1.8e-3. Your ladder shows two-sided SOAP gains 0.0066 from a higher LR and then ties one-sided. "Beats stock SOAP" is therefore an LR artifact until shown otherwise.
- The "Shampoo" baseline is the Adam-grafted, uncoupled, one-sided-on-MLP variant with a one-step warm eigenbasis from identity (`train_fineweb.py:641-691`). Your roadmap retired that design as weak. The full-rank KL oracle was not run at horizon.
- Muon shares the aux AdamW settings (lr 6e-4 or 1e-3, betas 0.9/0.999) with no aux sweep.

**Pipeline confound.** Both `sf_r768_w256_sand` runs used 4-GPU DDP (`world_size: 4` in the summary JSONs); every other 417M arm used one GPU. The data and math are equivalent, but the runs are not numerically paired. There is also no cross-rank parameter check, so silent replica drift cannot be excluded.

**Code findings.**

| Location | Issue | Severity |
|---|---|---|
| `spikeflat_kl.py:48-73` | The Woodbury projection Qᵀx is rounded to BF16, then subtracted from an FP32 τ·x. Along a spike the relative error is about 2⁻⁸·τ/wᵢ: 3% at eigenvalue ratio 100, 30% at 10⁴, sign-indefinite beyond ~10⁵. | Medium; untested |
| `spikeflat_kl.py:128, 752` | V is seeded with g₀² at cold start but bias-corrected as if it had one fewer sample. v̂ is 1.95× too large at step 1, decaying within ~30 steps. | Low |
| `spikeflat_kl.py:178, 199` | Spikes are clamped up to the tail mean, and no Rayleigh–Ritz step is taken, so Q's columns are not eigenvectors. Contradicts "exact". | Theory wording |
| `train_fineweb.py:1419` | `set_float32_matmul_precision('high')` enables TF32. "Stock FP32 SOAP" rotates and accumulates in TF32, so the precision ladder compares BF16 against TF32, not IEEE FP32. | Medium for Paper 1 |
| `train_fineweb.py:1305-1334` | Evaluation reads the first 4,096 contiguous windows (8.5% of sealed test) and treats adjacent windows as independent. | Low |
| `train_fineweb.py:1585-1636` | Summary JSON omits betas, warmup, LR floor, batch, clip, Shampoo variant and git SHA. | Reproducibility |
| Ladder rung 1→2 | Moves momentum into the eigenbasis as well as changing precision. Not one factor. | Low |

`RegularFP32SOAP` matched the published algorithm on every point I checked, apart from TF32.

**Other overclaims.**
- The 124M "r_d/d scaling law" compares `sf_r192_sand` with `sf_r384_zeroV`, which differ in both rank and sandwich.
- The ViT probe shows TurboSOAP beating SpikeFlat by 3 points (69.1% vs 66.2%) with a broken AdamW (26.9%). The summary reports only the win over Muon.
- The MoE and GQA wins are 3k-step, single-seed results.
- Sealed-test results on r = 384 motivated the r = 768 runs, so the seal is broken at program level. About 44k sealed-test windows are still unread; designate them as the final test set.

## 4. The two puzzles

**Puzzle A is mostly not a late-training effect, and may not be an effect at all.** The dev trajectories show the crossover happens between 4k and 12k steps, then the gap is flat:

| Step | 4k | 8k | 12k | 20k | 28k | 32k |
|---|---:|---:|---:|---:|---:|---:|
| `sf_r768` − `turbosoap`, seed 206 | −0.0085 | −0.0020 | +0.0004 | +0.0007 | +0.0007 | +0.0011 |
| `sf_r768` − `turbosoap`, seed 207 | −0.0022 | +0.0035 | +0.0035 | +0.0046 | +0.0041 | +0.0035 |

- A gap fixed by 8k–12k and constant through annealing rules out the LR floor, the RMS cap and late-phase sandwich effects as the main cause. Your own diagnostic also shows the sandwich never reaches the cap.
- The early lead is transient. The 109M 10k log shows the same decay: −0.085 at 500 steps, −0.014 at 5k, −0.006 at 10k.
- The final gap is one tie and one +0.004, with the SpikeFlat arm on a different numerical pipeline. That is within seed noise.

Pursuing the selective sandwich to recover 0.0023 is premature. It would also be tuning on the sealed test. First measure the noise floor, then test the hybrid at 124M on dev with at least three seeds.

**Puzzle B: the 111 fallbacks.** This is inference from the code, not from logs. The rate is about 0.2% of lane-refreshes (111 of roughly 54k). Likely causes, in order:
- The polar iteration is only valid when the overlap matrix has σ_min above about 1e-5. Your replay shows head-boundary crossings in 97.7% of refreshes at d = 2048, so a nominated head column with little support in C makes the overlap near-singular. The chance grows with panel width k = d/8.
- Early rank-deficient covariance on the 4096-dimensional factors breaks the Cholesky QR of C·Q₁.
- The guards use an ∞-norm bound that loosens as k grows.

Log a cause code, lane and step per fallback to settle it.

On scope: Procrustes is worse on CE at both scales (+0.0028 at 109M, +0.0021 at 417M). Its speed advantage appears only at d ≥ 4096, and the one-sided configuration removes exactly those factors. Run one real test at d_model = 4096 (a shallow model, 2–4k steps, d_model-side factors only). If it does not match CE with a real time saving, it is an appendix result.

## 5. Theory

**Proposition 1 (SPD sandwich) is true but one line.** It is a congruence of an SPD operator by a positive diagonal on vec(M). Problems with the statement:
- Self-adjointness is on vec space under Frobenius; the map is not of the form P_L M P_R once V varies entrywise.
- It guarantees descent for the current gradient, not for the momentum actually used.
- "Unconditional" fails in finite precision. P = τI + Q diag(w − τ) Qᵀ is SPD only if ‖QᵀQ − I‖ < w_min/(τ − w_min). The guard admits 1e-2 before the BF16 cast.
- The sandwich is not the inverse root of any covariance model: statistics come from V^{-1/2}⊙G but V^{-1/4} is applied on each side.

A stronger replacement, which you should verify: with A = P_R⊗P_L and B = diag(V^{-1/2}), the sandwich is S = B^{1/2}AB^{1/2}, and the exact inverse root of the implied model is T = (BA²B)^{1/2}. Araki's log-majorisation gives S ≺_log T. So the sandwich has the same determinant as the exact inverse root and a provably narrower spectrum. That is a real statement about why it is stable.

**Proposition 2 (flat tail) is the probabilistic-PCA maximum-likelihood result.** Cite it rather than claim it. Fix the following:
- State the KL direction; the reverse direction gives harmonic means.
- "Ledoit–Wolf" is the wrong name; that is shrinkage of the whole spectrum.
- It is optimal only within the family diagonal in Q, for fixed Q, per factor. Joint optimality of the coupled pair is not shown.
- The implemented estimator is not "exact": Rayleigh quotients come from the transported sketch, with a clamp, a ridge and BF16 Q.
- The application is a spectral formula for orthonormal Q, not the Woodbury identity.

**Proposition 3 (orthogonality and transport).** The bound must be on the stored BF16 basis, and the guard checks an ∞-norm on the FP32 one. The transport bound ‖C‖·sin θ is trivial. The useful result is the bias: mass outside span(Q) is booked to the tail, so emerging spikes are underestimated for about 1/(1 − β) steps.

**Paper 1.**
- Precision separation needs a dead-zone argument for low-precision EMAs. It also needs a true IEEE-FP32 control because of TF32.
- T∘T is doubly stochastic only for exactly orthogonal T; with 1e-2 guards and a clamp, "strictly" and "exact" overclaim. It is a mean-field transport that ignores cross-covariances; say so.
- "Lossless" is one seed at 4k steps. Use an equivalence test with a pre-declared margin.

## 6. Prioritised action plan

**(A) Must run before drafting** (roughly 260 GPU-hours, mostly at 124M):
1. Redo all statistics with seed as the unit; report eval SE and seed SD separately. No GPU.
2. Add seeds 209–210 at 124M for `turbosoap`, `sf_r384_zeroV` and Muon.
3. Muon at 417M, two seeds, plus BF16-state AdamW at 124M.
4. LR × wd audit at the 16.8k horizon on 124M: AdamW at three or four LRs and two wd values; TurboSOAP and SpikeFlat at lr·wd-matched pairs. One second AdamW LR at 417M.
5. Full-rank KL-Shampoo and COSMOS at 124M full horizon.
6. Noise floor: rerun `turbosoap` seed 206 under 4-GPU DDP, with a cross-rank hash check.
7. FP32-state SpikeFlat at 124M, plus a unit test of Woodbury error on captured state.
8. Unconfound rank and sandwich at 124M: `sf_r384_sand` and `sf_r192_zeroV`.

**(B) High-ROI polish or appendix:**
- Downstream and long-context evals on existing checkpoints.
- FOAM head-to-head at 124M.
- Hybrid sandwich on MLP only, at 124M on dev, after item 6.
- One WSD check; β_C = 0.99 and Rayleigh–Ritz at full horizon.
- Budget-matched speedup runs (SpikeFlat at 0.8× tokens with its own schedule).
- Procrustes cause logging and the d_model = 4096 test.
- 1.2B GQA, one seed, four arms, if compute allows.
- Complete the summary-JSON metadata.

**(C) Skip:**
- BF16 master weights (+0.0044 at 4k; a different paper).
- 7B/70B latency claims.
- Further 1.5k–4k-step screens for design choices.
- The ViT/MoE/GQA short probes as generality evidence, unless rerun at a real horizon.
- Procrustes below d = 4096.
- Rerunning `regular_soap` at higher LR, if you drop the "beats stock SOAP" claim.

Drafting order: items 1–8, then decide merge vs split from the resulting frontier plot, then write.

Sources:
- [KL-Shampoo, arXiv:2509.03378](https://arxiv.org/abs/2509.03378)
- [Sketchy, arXiv:2302.03764](https://arxiv.org/abs/2302.03764)
- [COSMOS, arXiv:2502.17410](https://arxiv.org/abs/2502.17410)
- [FOAM, arXiv:2611.16905](https://arxiv.org/pdf/2611.16905) and [NeurIPS 2026 listing](https://neurips.cc/virtual/2026/poster/149122)
- [FOAM (state folding), arXiv:2512.07112](https://arxiv.org/html/2512.07112)
- [Structured Preconditioners, arXiv:2503.10537](https://arxiv.org/pdf/2503.10537)
- [ASGO, arXiv:2503.20762](https://www.arxiv.org/pdf/2503.20762v2)
- [4-bit Shampoo, arXiv:2405.18144](https://arxiv.org/pdf/2405.18144)
- [Fantastic Pretraining Optimizers, arXiv:2509.02046](https://arxiv.org/abs/2509.02046)
- [Hyperball Optimization, arXiv:2606.16899](https://arxiv.org/abs/2606.16899)
- [Benchmarking Optimizers for LLM Pretraining, arXiv:2509.01440](https://arxiv.org/abs/2509.01440)
- [Muon is Scalable for LLM Training, arXiv:2502.16982](https://arxiv.org/abs/2502.16982v1)
- [Dion, arXiv:2504.05295](https://arxiv.org/html/2504.05295v3)
- [The Polar Express, arXiv:2505.16932](https://arxiv.org/abs/2505.16932)
- [ARO, arXiv:2602.09006](https://arxiv.org/abs/2602.09006)
- [SOAP, arXiv:2409.11321](https://arxiv.org/html/2409.11321v2)
