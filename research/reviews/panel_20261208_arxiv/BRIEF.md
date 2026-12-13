# Independent Final Manuscript Review Brief — arXiv Technical Report (2026-12-08)

## Reviewer Mandate & Rules
- **Role:** Independent, candid, non-sycophantic senior peer reviewer (ML optimization + numerical linear algebra specialist). Actively hunt for factual mismatches, mathematical gaps or proof bugs, code-to-paper discrepancies, unclear notation, overstatements, figure/table flaws, and citation errors.
- **Target Venue & Scope:** This is a **self-contained 18-page arXiv technical report** (`/workspace/TurboSOAP/paper/arxiv_202612/`), titled *Tracking Eigenbases on Tensor Cores: Fast Full, Top-$k$, and Low-Rank Preconditioning for Large-Scale Transformers*. It is **not** a 9-page double-blind conference submission, and public code release will happen in a separate clean repository later (so absence of a GitHub URL and leaving the root `README.md` untouched are intentional).
- **Read-Only Discipline:** Do **not** create, edit, or delete any files and do **not** run any GPU jobs.
- **Anti-Anchoring Rule:** Do **not** read `/workspace/TurboSOAP/research/reviews/` (neither prior panels nor any peer output in `panel_20261208_arxiv/`). Evaluate the finished manuscript directly from the LaTeX sources, figures, stats manifest, archived report JSONs, and optimizer implementations.
- **Web Search Allowed:** You may verify bibliography details (authors, years, titles, arXiv IDs, DOIs) and related-work characterizations via web search. Clearly mark anything unverified as `[unverified]`.

---

## Files to Inspect Directly

### 1. Manuscript & Bibliography (`/workspace/TurboSOAP/paper/arxiv_202612/`)
- `main.tex`, `preamble.tex`, `metadata.tex`, `references.bib`
- `sections/00_abstract.tex`
- `sections/01_introduction.tex`
- `sections/02_related_work.tex`
- `sections/03_full_basis_tracking.tex`
- `sections/04_partial_and_lowrank.tex`
- `sections/05_scaling_and_frontier.tex`
- `sections/06_discussion_and_limitations.tex`
- `sections/07_appendix.tex`
- `sections/tables_generated.tex`
- `sections/appendix_per_seed_generated.tex`

### 2. Stats Pipeline, Figures & Visuals (`/workspace/TurboSOAP/paper/arxiv_202612/`)
- `build_stats_and_tables.py`
- `make_figures.py`
- `stats_manifest.json`
- Rendered PNG figures: `figures/fig1_frontier.png`, `figures/fig2_ladder.png`, `figures/fig3_width_synergy.png`, `figures/fig4_convergence.png` (and `main.pdf` if you wish to inspect layout)

### 3. Underlying Implementations & Archived Reports (`/workspace/TurboSOAP/`)
- `procrustes_soap.py` (`ProcrustesSOAP`, batched `BCGS2+sCholQR3`, 1-sided/2-sided Polar Procrustes, Frobenius symmetry guard, structured $O(mnk)$ `V` transport, cycling tail explorer)
- `spikeflat_kl.py` (`SpikeFlatKLShampoo`, dual-axis linear-EMA sketches, `trans_Y`, `sCholQR3`, trace-calibrated tail $\tau$, world-coordinate $V^{-1/4}$ Adam sandwich)
- `train_fineweb.py` (`ModernGPT`, `RegularFP32SOAP`, `TurboOneSidedSOAP`, `SubspaceCoreResSOAP`, `WideCapSpikeFlatKL`, `BatchedMoonlightMuon`, `WarmShampoo`, `915m_wide4k` preset)
- `benchmarks/bench_paper_systems.py` and `reports/systems_bench_20261207/systems_summary.json`
- Archived experiment summaries in `reports/{fw_chinchilla_124m_2p2b_20261205,fw_417m_4p2b_20261206,fw_417m_soap_ladder_4k_20261207,fw_wide4k_proc_20261207}`

---

## Specific Audit Tasks

Please organize your independent review around these four areas:

1. **Number, Table, Figure & Code Consistency Audit**
   - Cross-check numbers, speedups, memory ratios (vs. both FP32 AdamW and BF16 AdamW), sample sizes ($n$), fallback counts, analytical byte formulas (Appendix A.2), and hyperparameter descriptions across the abstract, prose, Tables 1–8, Figures 1–4, `stats_manifest.json`, and the Python code (`procrustes_soap.py`, `spikeflat_kl.py`, `train_fineweb.py`, `benchmarks/bench_paper_systems.py`).
   - Flag every mismatch, misquoted ratio, subtle code-vs-prose discrepancy (e.g., exact guard formulas, `sCholQR3` shift, `V.sum` vs. eigenvalue sorting, `SubspaceCoreRes` vs. `SpikeFlat-KL` details, `1-sided` vs. `2-sided` routing on `915m_wide4k`), or overclaim with exact section/file/line pointers.

2. **Mathematical & Statistical Rigor**
   - Audit **Propositions 4.1, 4.2, and 4.3** and their Appendix A.1 proofs:
     - *Proposition 4.1 (Subspace sketch transport residual):* Is the proof exact and are the assumptions (`Q, U \in St(d, s)`, `Y = CQ + E`) stated accurately vs. what `trans_Y` does in code?
     - *Proposition 4.2 (Forward-KL / PPCA isotropic tail $\tau^\star$):* Is the derivation correct, and are the departures between exact $\tau^\star$ and the practical implementation (approximate Rayleigh scores, clamping, head-floor lifting, ridge) disclosed clearly?
     - *Proposition 4.3 (SPD congruence + Araki log-majorization of $B^{1/2} A B^{1/2}$):* Verify the exact invocation of Araki's inequality (exponents, $p$, $q$, $\preclog$ direction, $\kappa(S) \le \kappa(T)$ conclusion, and what it does vs. does not imply about descent of the actual optimizer step).
   - Audit the **Rayleigh `V.sum` identity** (§4.1) — does it hold in both 2-sided and 1-sided SOAP (`Q_R = I` or `Q_L = I`), and does the `V` EMA vs. `C` EMA (`beta2` vs. `shampoo_beta`) caveat deserve mention?
   - Audit the **structured $O(mnk)$ variance transport** and the **Frobenius spectral bound** $\frac{1}{2}\|S_0 - S_0^\top\|_F$ + $\operatorname{chol}(I + \sym(S_0))$ discussion.
   - Audit **statistical reporting**: seed mean ± SD vs. contiguous moving-block bootstrap eval SE ($b=32$) and paired deltas in Tables 3–5 and Figures 1–3.

3. **Exposition, Clarity, Citations & Visual Polish for First-Time Readers**
   - Spot internal shorthand or jargon that may confuse a first-time arXiv reader (e.g., `s206`, `zero-V` vs. `sand` across 124M and 417M, `w=256`, `trans_Y`, `PE10`, `FQ Dev CE`, `1-sided` vs. `two-sided` naming, inconsistent `\texttt{...}` vs. roman method names).
   - Inspect Figures 1–4 (`figures/fig1_frontier.png`..`fig4_convergence.png`) for visual clarity, label overlap, axis scaling, or caption mismatches.
   - Check `references.bib` and §2 Related Work for any inaccurate author lists, titles, years, arXiv IDs, or unfair characterizations of concurrent work (`Pro-KLShampoo`, `FOAM`, `COSMOS`, `Sketchy`, `KL-Shampoo`, `PSGD`, `Polar Express`, `sCholQR3`, etc.).

4. **Prioritized Action Plan**
   - Group your concrete recommendations into three tiers:
     - **Tier A — Must-Fix Factual, Math, or Code-vs-Paper Errors**
     - **Tier B — High-Value Text, Notation, Table, Figure & Citation Polish** (edits requiring zero new GPU runs)
     - **Tier C — Optional Future Experiments / Extensions** (clearly separated as non-blocking for an arXiv technical report)
