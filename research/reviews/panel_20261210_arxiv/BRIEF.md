# Independent Content & Presentation Review Brief — arXiv Manuscript (2026-12-10)

## Reviewer Mandate & Rules
- **Role:** Independent, candid, non-sycophantic senior peer reviewer and developmental editor (ML optimization + numerical linear algebra + clear scientific exposition). Actively hunt for factual mismatches, mathematical gaps or proof bugs, code-to-paper discrepancies, overclaims, citation errors, AND presentation/length/layout bloat.
- **Target Venue & Scope:** This is a **33-page arXiv preprint** (`/workspace/TurboSOAP/paper/arxiv_202612/`), titled *Online Eigenbasis Tracking: Full, Top-$k$, and Low-Rank Subspace Preconditioning*. It is **not** a double-blind conference submission, and public code release will happen in a separate clean repository later (so absence of a GitHub URL and leaving the root `README.md` untouched are intentional). However, the author specifically wonders whether **33 pages feels too long** (`~22.5` pp. main text + `3.2` pp. references + `7.0` pp. appendices) and wants concrete guidance on both **technical/scientific content** and **how we present it (structure, length, figures, tables, flow)**.
- **Read-Only Discipline:** Do **not** create, edit, or delete any files and do **not** run any GPU jobs.
- **Anti-Anchoring Rule:** Do **not** read `/workspace/TurboSOAP/research/reviews/` (neither prior panels nor any peer output in `panel_20261210_arxiv/`). Evaluate the finished manuscript directly from the LaTeX sources, figures, rendered PDF pages, stats manifest, archived report JSONs, and optimizer implementations.
- **Web Search Allowed:** You may verify bibliography details (authors, years, titles, arXiv IDs, DOIs) and related-work characterizations via web search. Clearly mark anything unverified as `[unverified]`.

---

## Files to Inspect Directly

### 1. Manuscript, Tables & Bibliography (`/workspace/TurboSOAP/paper/arxiv_202612/`)
- `main.tex`, `preamble.tex`, `metadata.tex`, `references.bib`
- `sections/00_abstract.tex`
- `sections/01_introduction.tex`
- `sections/02_related_work.tex`
- `sections/03_full_basis_tracking.tex`
- `sections/04_partial_and_lowrank.tex`
- `sections/05_scaling_and_frontier.tex`
- `sections/06_discussion_and_limitations.tex`
- `sections/07_conclusion.tex`
- `sections/08_appendix.tex`
- Generated tables: `sections/tab_124m_generated.tex`, `sections/tab_417m_generated.tex`, `sections/tab_ladder_wide_generated.tex`, `sections/tab_systems_generated.tex`, `sections/appendix_per_seed_generated.tex`

### 2. Stats Pipeline, Figures & Visuals
- `/workspace/TurboSOAP/paper/arxiv_202612/`: `build_stats_and_tables.py`, `make_method_figures.py`, `make_figures.py`, `mechanism_demo.json`, `stats_manifest.json`
- Rendered PNG figures: `figures/fig0_overview.png`, `figures/fig_mechanisms.png`, `figures/fig1_frontier.png`, `figures/fig2_ladder.png`, `figures/fig3_width_synergy.png`, `figures/fig4_convergence.png`
- Rendered PDF pages (for visual layout/pagination inspection if accessible): `/tmp/panel_20261210_pages/page-01.png` .. `page-33.png`

### 3. Underlying Implementations & Archived Reports (`/workspace/TurboSOAP/`)
- `spikeflat_kl.py` (`SpikeFlatKLShampoo`, `Factored-V` / `Dense-V` / `Zero-V`, uniform rank cap, coupled KL sketches, `trans_Y`, IEEE-FP32 `sCholQR3`, trace-calibrated tail, world-coordinate $V^{-1/4}$ sandwich)
- `procrustes_soap.py` (`ProcrustesSOAP`, single-graph IEEE-FP32 `BCGS2+sCholQR3`, `polar_pe10_guarded` / `polar_pe8_guarded`, Frobenius symmetry guard, structured $O(mnk)$ `V` transport)
- `train_fineweb.py` (`ModernGPT`, `RegularFP32SOAP`, `TurboOneSidedSOAP` including `tangent_ns1`, `SubspaceCoreResSOAP` including hybrid vs. uniform `sub_both`, `WideCapSpikeFlatKL`, `BatchedMoonlightMuon`, `WarmShampoo` including `variant='kl'` with $\gamma$ gauge balance and `variant='graft'`)
- `benchmarks/bench_paper_systems.py` and `reports/systems_bench_pruned_20261209/systems_summary.json`
- Archived experiment summaries in `reports/{fw_chinchilla_124m_2p2b_20261205,fw_417m_4p2b_20261206,fw_417m_soap_ladder_4k_20261207,fw_417m_algo_explore_4k_20261209,fw_417m_pruned_verify_4k_20261209,fw_wide4k_proc_20261207}`

---

## Specific Audit Tasks (Two Equal Pillars)

### Pillar 1 — Technical Content, Math, Code-to-Paper Fidelity & Experimental Fairness
1. **Number, Table, Figure & Code Consistency Audit:**
   - Cross-check headline numbers, speedups, state element multipliers ($\times P_{\mathrm{mat}}$) and bytes/param (B/p vs. both FP32 AdamW and BF16 AdamW), sample sizes ($n=3$ at 124M, $n=2$ at 417M, $n=1$ ablations), fallback counts, analytical state formulas (Appendix C), and hyperparameters (Table 7) across prose, Tables 1–10, Figures 1–6, `stats_manifest.json`, and Python code.
   - Flag every mismatch, misquoted ratio, subtle code-vs-prose discrepancy (e.g., Factored-$V$ reconstruction/bias correction in `spikeflat_kl.py` vs. Algorithm 1, `PE10` vs. `PE8` attribution across ablations vs. pruned systems benchmarks, `WarmShampoo` KL gauge balancing, `SubspaceCoreResSOAP` hybrid vs. `sub_both`, `tangent_ns1`, `124M` warmup steps `200` vs. `400` in Wave 1), or overclaim with exact file/section/line pointers.
2. **Mathematical & Statistical Rigor:**
   - Audit **Lemma 4.1**, **Proposition 4.2** (PPCA isotropic tail + practical departures), and **Proposition 4.3** (SPD congruence & Araki log-majorization for both Dense-$V$ and Adafactor Factored-$V$ diagonal $B \succ 0$ — check whether equality conditions and scope are exact).
   - Audit the **Procrustes** tail completion, principal-angle explanation for FP32 shrinking-ripple `PE8`/`PE10`, Frobenius guard, Rayleigh `V.sum` identity, and structured $O(mnk)$ variance transport.
   - Audit the **Tensor-Core vs. strict IEEE-FP32 boundary** (§3.2) and statistical reporting (seed SDs, paired bootstrap SEs, small-$n$ caveats).
3. **Framing, Baselines & Citations:**
   - Evaluate the two-family architecture (rotated-frame SOAP vs. world-frame coupled KL-Shampoo sharing one Stiefel subspace-tracking engine), honest framing of `TurboSOAP` as batched substrate, the full-horizon 417M Dense SOAP `lr=2.5e-3` fairness control (`2.7764` vs. `2.7760`), the gap between Dense KL-Shampoo (`2.7686`) and low-rank `SpikeFlat-KL Factored-V` (`2.7788` / `2.7824`), the dual-axis `CoreRes-SOAP` structural barrier (`+0.0847` nats), and the `tangent_ns1` negative control.
   - Audit `references.bib` and §2 Related Work (including Tilde Research OKLS 2026, Adafactor 2018, Milligan et al. 2026, Lin et al. KL-Shampoo, Pro-KLShampoo, FOAM, PAST/Oja, Polar Express, sCholQR3).

### Pillar 2 — Presentation, 33-Page Length, Structure, Figures & Tables
1. **Length, Redundancy & Pacing (33 pages: ~22.5p main body + 3.2p refs + 7p appendix):**
   - Identify specifically where the manuscript repeats itself, feels dense or lab-notebook-like, or buries its sharpest results.
   - Give a concrete **target page budget** and **section-by-section cut / merge / move-to-appendix plan** (e.g., merging Tables 1 & 2, tightening Intro/Related Work/§5.3/§6–7, whether secondary methods/tables like 915M or Table 5 Part B belong in the body or Appendix, fixing `\FloatBarrier` whitespace gaps).
2. **Title, Abstract & Narrative Flow:**
   - Does the title and abstract hook cleanly and reflect the actual headline findings (including sub-BF16-AdamW `Factored-V SpikeFlat-KL` and the two-family synthesis)? Are there any confusing method-name shifts or leftover jargon?
3. **Figures & Tables Visual/Editorial Critique:**
   - Inspect all 6 figures (`fig0_overview`, `fig_mechanisms`, `fig1_frontier`, `fig2_ladder`, `fig3_width_synergy`, `fig4_convergence`) and Tables 1–10 for legibility, visual clutter, legend crowding (e.g., 11-entry legends in Figs 3–4), caption length, and float placement across pages.

---

## Required Output Structure
Please conclude with a prioritized action plan in three tiers:
- **Tier A — Must-Fix Factual, Mathematical, or Code-vs-Paper Errors** (with exact file/line pointers)
- **Tier B — High-Impact Presentation, Page-Budget Trimming, Table & Figure Improvements** (with estimated pages saved per cut)
- **Tier C — Optional Future Experiments / Extensions** (clearly marked non-blocking for arXiv)
