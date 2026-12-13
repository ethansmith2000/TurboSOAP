# Independent Adversarial Review Brief — `TurboSOAP` & `SpikeFlat-KL` (2026-12-07)

## Reviewer Mandate & Rules
- **Role:** Independent, adversarial, candid senior peer reviewer (think ICLR / NeurIPS / ICML area chair + numerical linear algebra specialist). Be non-sycophantic: actively hunt for bugs, methodological flaws, confounders, overclaims, missing baselines, weak theory, and positioning risks.
- **Read-only inspection:** You have read-only access to `/workspace/TurboSOAP`. Inspect whatever source files, tests, audit logs, and report JSONs you need directly—do **not** rely on our summary alone where code details matter, and do **not** modify files or launch GPU jobs.
- **Web search is allowed & encouraged:** Check 2024–2026 literature carefully. For every external claim or citation, give title, authors/year, and URL/arXiv ID, and clearly note if a claim was inferred or `[unverified]`.
- **Independence:** Produce your own complete, self-contained evaluation without assuming any other reviewer agrees with you.

---

## Context: Repository Map & Program Status

We are organizing a large body of work in `/workspace/TurboSOAP` on second-order preconditioned optimization for Transformer pretraining (`8× NVIDIA RTX 5090 32 GB`, PyTorch `2.11.0+cu128`, FineWeb-Edu 10BT + OpenWebText):

### Key Source Files to Inspect
- [`spikeflat_kl.py`](file:///workspace/TurboSOAP/spikeflat_kl.py) — `SpikeFlatKLShampoo`: strict $O(d \cdot r)$ two-sided coupled KL-Shampoo with linear-EMA subspace sketches `Y_L, Y_R`, `trans_Y` sketch transport, guarded `sCholQR(2/3)` with per-lane Householder fallback, trace-calibrated flat tail $\tau I$ + Woodbury application, optional **Adam-first $V^{-1/4}$ sandwich** (`adam_sandwich=True`, zero `V` transport) or `zero-V`.
- [`procrustes_soap.py`](file:///workspace/TurboSOAP/procrustes_soap.py) — `ProcrustesSOAP`: precision-separated SOAP (`FP32 C` + `BF16 M, V, Q`), guarded `BCGS2+sCholQR3`, guarded polar Procrustes (`PE10` / `QDWH2+PE4`) on top-$k$ head panel + $O(mnk)$ doubly-stochastic structured-`V` transport, static CUDA graphs.
- [`train_fineweb.py`](file:///workspace/TurboSOAP/train_fineweb.py) — Production FineWeb-Edu 10BT deterministic trainer implementing `ModernGPT` (LLaMA-style RoPE, QK-RMSNorm, unfused `Q,K,V,O` & SwiGLU `up,gate,out`), `AdamW`, `BatchedMoonlightMuon`, `RegularFP32SOAP` (faithful published Vyas et al. 2024 FP32 two-sided SOAP with `eigh` cold init + Householder `QR10` + eigenvalue `argsort` `V`-reordering), `TurboOneSidedSOAP` (`FastQR10`, `max_precond_dim` split), `SubspaceCoreResSOAP`, `ProcrustesSOAP`, `WarmShampoo`, and `WideCapSpikeFlatKL`.
- [`benchmarks/bench_paper_systems.py`](file:///workspace/TurboSOAP/benchmarks/bench_paper_systems.py) — Isolated unloaded single-GPU benchmark (`124m`, `417m`, `1.2b_gqa`, factor-level `d=768..8192`, layer-scaled `7B / 70B GQA`).
- [`bf16_soap.py`](file:///workspace/TurboSOAP/bf16_soap.py) + [`paper/DRAFT.md`](file:///workspace/TurboSOAP/paper/DRAFT.md) + [`paper/CLAIMS.md`](file:///workspace/TurboSOAP/paper/CLAIMS.md) — Frozen Nov 20 v1 draft (`bf16_soap.py` warm Jacobi + dense BF16 `C`).
- Planning & complete empirical audit trail:
  - [`RESEARCH_ROADMAP_AND_PAPER_SPLIT_20261203.md`](file:///workspace/TurboSOAP/RESEARCH_ROADMAP_AND_PAPER_SPLIT_20261203.md)
  - [`OPTIMIZATION_AND_TRACKING_AUDIT_20261125.md`](file:///workspace/TurboSOAP/OPTIMIZATION_AND_TRACKING_AUDIT_20261125.md) (especially `§8.13–§8.30`)
  - Raw reports under `reports/{fw_chinchilla_124m_2p2b_20261205,fw_417m_4p2b_20261206,fw_417m_soap_ladder_4k_20261207,systems_bench_20261207}`.

---

## Face-Up Summary of Empirical Results (Including Tensions & Warts)

All FineWeb-Edu 10BT runs enforce bit-identical initial parameters/gradients per seed, `0` Dynamo graph breaks, tuning exclusively on `dev.bin`, and **single-pass post-hoc `sealed_test.bin` evaluation (`4,096` windows = `4.19M` tokens per checkpoint)** on frozen final checkpoints only.

### 1. `124m` FineWeb-Edu 10BT Chinchilla (`2.202B` tokens = `16,800` steps × `bs=128`, `d=768, L=12, ff=2048`)
- **3-seed pooled (`206, 207, 208`, `n = 12,288` `sealed_test.bin` windows):**
  - **`sf_r384_zeroV` (`2.4e-3`, `r=384/384, zero-V`, `579 MB = 0.89×` AdamW, `0/0/0` fb):** **`3.0400` (`PPL 20.91`)** `[3.0388 / 3.0419 / 3.0393]` — beats `turbosoap_lr2.5e-3` by **`-0.0012 (-5.41σ)`**, `muon` (`3.0453`, `162 MB`) by **`-0.0053 (-24.46σ)`**, `shampoo` (`3.0564`, `918 MB`) by `-74.69σ`, and `adamw` (`3.0897`, `648 MB`) by `-194.36σ` (`1.258×` token / `1.224×` wall-clock speedup over AdamW).
  - *Single-seed (`s206`, `n = 4,096` `sealed_test`):* `sf_r384_zeroV@1.6e-3` (`3.0386`) vs `turbosoap@2.5e-3` (`3.0416`, `-7.73σ`) vs stock FP32 2-sided `regular_soap@2.0e-3` (`3.0431`, **`2,394 MB = 3.69×`**, `133.5 ms` opt — beaten by `sf_r384_zeroV` by `-12.15σ` and by `turbosoap` by `-4.02σ` at `9.5×` faster opt!). Note `sf_r192_sand` (`r_d=192=0.25d`) trailed `turbosoap` by `+0.0065` (`3.0477` across 3 seeds).
- **109M 4k OWT Mechanism & Generality (§8.20, §8.26, §8.27):**
  - Unfused full-rank `full_kl_shampoo_T2` (`3.6338`) beats unfused SOAP (`3.6563`, `-27.9σ`) and Muon (`3.6481`, `-17.6σ`) by preventing eigenbasis Adam's stable-rank collapse (`srank = 53.4` vs `138–140`, spectral step `1.67×` higher at equal `step_rms`).
  - `SpikeFlat-KL` beats `TurboSOAP` & `Muon` on `134.8M` Top-2 MoE (`-13.7σ` / `-35.0σ`) and `375M` GQA (`-14.0σ` vs `TurboSOAP`), and beats `Muon` on ViT-S CIFAR-100 (`-4.02σ`).

### 2. `417M` FineWeb-Edu 10BT (`4.194B` tokens = `32,000` steps = `10×` tok/param, `d=1536, L=12, H=16, ff=4096`)
- **Pooled 2-seed (`206, 207`, `n = 8,192` `sealed_test.bin` windows):**

| Optimizer (`417M`, `4.194B` tok × 2 seeds) | `sealed_test` CE (`PPL`) `[s206 / s207]` | `dev` / `FQ` CE | Matrix State | Unloaded `opt` / `step` ms | Peak GiB (1-GPU) | Speedup vs. AdamW (Tok / 1-GPU Wall) |
|---|---|---:|---:|---:|---:|---:|
| **`turbosoap`** (`1-side BF16 max1536, 1.6e-3`) | **`2.7738` (`16.02`)** `[2.7760 / 2.7716]` | `2.8068 / 2.8362` | `3,078 MB` (`1.19×`) | `57.1` / `2575.7` | `15.04` | `1.230×` / `1.206×` |
| **`sf_r768_w256_sand`** (`r_d=768, r_ff=256, 1.6e-3`) | **`2.7761` (`16.06`)** `[2.7766 / 2.7757]` | `2.8092 / 2.8385` | **`2,468 MB`** (`0.95×`) | `130.4` / `2657.8` | **`14.44`** | `1.221×` / `1.160×` |
| `sf_r384_w256_sand` (`r_d=384, r_ff=256, 1.6e-3`) | `2.7798` (`16.12`) `[2.7803 / 2.7793]` | `2.8127 / 2.8420` | **`2,022 MB`** (`0.78×`) | `76.8` / `2604.7` | **`14.01`** | `1.208×` / `1.171×` |
| `regular_soap` (`stock FP32 2-side 4096, 1.8e-3`) | `2.7801` (`16.12`) `[2.7808 / 2.7794]` | `2.8129 / 2.8437` | `9,576 MB` (`3.69×`) | `347.1` / `2863.9` | `21.38` | `1.199×` / `1.057×` |
| `adamw` (`FP32 fused, 6.0e-4`) | `2.8218` (`16.81`) `[2.8226 / 2.8211]` | `2.8553 / 2.8765` | `2,592 MB` (`1.00×`) | `8.0` / `2524.8` | `14.56` | `1.000×` / `1.000×` |

- **Exact pooled paired `sealed_test` contrasts (`n = 8,192`) & key empirical tension:**
  - `sf_r768_w256_sand` beats `regular_soap` by **`-0.0040 (-16.61σ)`** `[s206: -12.47σ, s207: -11.02σ]` at `3.88×` less state and `-6.94 GiB` peak VRAM, and beats `sf_r384_w256_sand` by **`-0.0037 (-15.92σ)`** — closing `62%` of the `r_d = 0.25·d_model` truncation gap (`0.78×` AdamW) while staying `< 1×` AdamW memory and peak VRAM (`0.95×`).
  - **HOWEVER:** While `sf_r768_w256_sand` crushed `turbosoap_1side` at `1,500` calibration steps on `417M` (`-0.0111, z = -15.30σ`), by `32,000` steps (`4.194B` tok) **`turbosoap_1side` pulls ahead of `sf_r768_w256_sand` by `-0.0023 ± 0.0002 (-9.29σ)`** `[s206: -0.0005 (-1.57σ) tie, s207: -0.0040 (-11.72σ)]`!
  - Also note: **`Muon` and `WarmShampoo` were omitted at `417M` `4.2B` tok** (only run at `124m` `2.2B` tok, MoE, and ViT).

### 3. `417M` `4,000`-Step One-Factor-at-a-Time SOAP Telescoping Ladder (`dev.bin`, `n = 1,024`, `lr = 2.0e-3` unless noted)
- `rung0_reg_fp32_perm` (`9,576 MB`, `350.9 ms` opt): `3.1803 / FQ 3.2119`
- `rung1_reg_fp32_ov` (`+ overlap-V`, `9,576 MB`, `367.5 ms`): `3.1804 / FQ 3.2118` (`+0.20σ` — lossless)
- `rung2_bf16mvq_hh10_ov` (`+ FP32 C / BF16 MVQ`, `6,534 MB`, `272.6 ms`): `3.1803 / FQ 3.2118` (`-0.24σ` — lossless, `-3,042 MB`)
- `rung3_turbosoap_2side` (`+ BCGS2+sCholQR3`, `6,534 MB`, `159.8 ms`): `3.1811 / FQ 3.2127` (`+1.40σ` — lossless, `2.20×` faster opt than Rung 0)
- **`rung4_turbosoap_1side`** (`+ 1-side 1536 MLP pruning`, `3,078 MB`, `58.0 ms`): **`3.1756 / FQ 3.2073`** (`-8.41σ` vs Rung 3 at `lr=2.0e-3`)
- `ctrl_rung3_2side_lr2.8e-3` (higher-LR check on Rung 3): **`3.1746 / FQ 3.2077`** (ties Rung 4 at `FQ z = -0.74`, `@4k +1.48σ`!)
- `alt_subspace_l_r384`: `3.1796 / FQ 3.2111` (`3,510 MB`, `76.1 ms`)
- `alt_procrustes_2side_p10q50` (`ProcrustesSOAP proc10/qr50 + sV`): `3.1832 / FQ 3.2145` (`6,534 MB`, `99.3 ms`, **`111` guarded `proc` fallbacks**)

### 4. Unloaded `124M → 70B GQA` Systems & Factor-Refresh Scaling (`systems_summary.json`)
- Factor refresh (`d = 4096`): `sf_sCholQR3 = 3.36 ms`, `Procrustes(k=512) = 6.28 ms`, `BCGS2 = 18.34 ms`, `Householder = 28.11 ms`. At `d = 8192`: `sf_sCholQR3 = 4.50 ms` (`25.9×` vs Householder `116.52 ms`), `Procrustes(k=1024) = 11.94 ms` (`9.76×` vs Householder, `7.18×` vs `BCGS2` `85.71 ms`).
- `1.2b_gqa` (`24L, d=2048, ff=5504`) fits on 1× 32 GB GPU without grad ckpt (`SpikeFlat-KL` `6.11–7.42 GB` matrix state vs `8.11 GB` AdamW, `9.31 GB` `turbosoap_1side`, `19.47 GB` analytical `regular_soap`).
- Layer-scaled `70B GQA` (`80L, d=8192, ff=28672`): `SpikeFlat-KL` = **`284.5–301.8 GB` (`0.56–0.59×` AdamW's `510.0 GB`) & `10.4–13.9 s`** vs `525.9 GB / 38.8 s` `turbosoap_1side`, `127.5 GB / 72.3 s` `muon`, `1,425.6 GB` `regular_soap`.

---

## Six Focused Questions We Want Your Adversarial Feedback On

1. **Paper Organization, Splitting & Framing:**
   Audit the proposed 2-paper split in `RESEARCH_ROADMAP_AND_PAPER_SPLIT_20261203.md` (*Paper 2 flagship first: `SpikeFlat-KL`*; *Paper 1 second: unified `TurboSOAP` / `ProcrustesSOAP`*, retiring Nov 20 `paper/`) vs. 1 unified paper vs. a different boundary.
   Specifically: at `417M` `4.2B` tok, `turbosoap_1side` (`1.19×` AdamW) beats `sf_r768_w256_sand` (`0.95×` AdamW) by `-0.0023 (-9.3σ)` while `SpikeFlat-KL` beats stock FP32 SOAP (`-16.6σ` at `417M`, `-12.2σ` at `124m`), beats `turbosoap_1side` at `124m` (`-5.4σ`), MoE (`-13.7σ`), and GQA (`-14.0σ`), and scales to half AdamW memory at `7B/70B`. How should we organize and frame **both** papers so reviewers never feel either paper hides the other or lacks a crisp Pareto identity?
2. **Prior Work & Novelty (Web Search):**
   Search 2024–2026 optimizer literature (SOAP, KL-Shampoo / Morwani et al., SPlus, Dion, Scion, Cosmos, Fira, Apollo, FOAM, LDAdam / LoRA-Shampoo / sketch-based or one-sided second-order methods). What existing methods overlap most closely with `SpikeFlat-KL` or `TurboSOAP`, what exact distinctions must we prove/ablate, and what references are mandatory?
3. **Methodology, Baselines & Code Audit:**
   - Is omitting `Muon` (`0.25×` AdamW state!) at `417M` `4.2B` tok acceptable for Paper 2, or a likely desk-reject / weak-reject magnet at ICLR/NeurIPS/ICML? What about `1.2b_gqa` FineWeb-Edu and zero-shot downstream / long-context evals?
   - Does fixed decoupled `wd = 0.10` (so effective decay `lr · wd` differs between LRs and optimizers) create a confound anywhere?
   - Inspect `spikeflat_kl.py`, `procrustes_soap.py`, and `train_fineweb.py` for any subtle bugs, hidden state/precision issues, or unfair baseline choices (`WarmShampoo`, `RegularFP32SOAP`, `BatchedMoonlightMuon`, `TurboOneSidedSOAP`).
4. **Diagnosis of Two Open Empirical Puzzles:**
   - **Puzzle A (`417M` `1.5k` vs. `32k` reversal):** Why did `sf_r768_w256_sand` lead `turbosoap_1side` by `-0.0111 (-15.3σ)` at `1.5k` steps yet finish `+0.0023` behind at `32k` steps? Could wrapping the `$V^{-1/4}$` sandwich around attention (`1536×1536`, where `r=768` already covers `50%` of dims) or `r_ff=256/4096` MLP bottleneck or `rms_cap=1.0` / `T=2` / LR floor explain the late crossover? Would selective `adam_sandwich` (wide `max(m,n) > d_model` MLP layers only, `zero-V` on `d×d` attention!) or another simple change recover `-0.0023`, or is pursuing it premature?
   - **Puzzle B (`ProcrustesSOAP` in Paper 1):** Why did `alt_procrustes_2side_p10q50` trigger `111` guarded `proc` fallbacks at `417M` `4k`, and given that `1-sided FastQR10` wins cleanly below `d = 4096`, what is the right scope and experimental validation for `ProcrustesSOAP` in Paper 1?
5. **Theory & Propositions Audit:**
   Examine Paper 2's planned Propositions 1–3 (unconditional SPD of $M \mapsto V^{-1/4} P_L (V^{-1/4} M) P_R$, minimum-KL trace-calibrated flat tail, guarded `sCholQR` + `trans_Y` error) and Paper 1's analytical claims (precision separation, doubly-stochastic structured-`V` energy conservation). Flag any imprecise hypotheses (e.g., matrix-operator vs Frobenius-operator self-adjointness when $V$ varies entrywise, non-commutativity, or triviality) and recommend how to strengthen or clean up the theory.
6. **Prioritized Next-Steps Action Plan:**
   Given finite compute, sort remaining candidate work (`417M Muon`, `1.2b_gqa` FineWeb-Edu 10BT, `val_long_sealed_test` + downstream evals, `wd` check, hybrid `adam_sandwich` on MLP-only, `WSD`, BF16 weights, Paper 1 `d ≥ 4096` Procrustes test, drafting order) into:
   - **(A) Must-Run Before Drafting**
   - **(B) High-ROI Polish / Appendix**
   - **(C) Explicitly Skip**
