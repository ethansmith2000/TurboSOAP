# Stage 1: Fresh Independent Review, Code Audit & Open-Ended Brainstorming

> **How this 2-stage review works:**
> You are doing a **two-stage** read-only technical review of `/workspace/TurboSOAP`.
> 1. **Stage 1 (this document):** Take a completely fresh, unanchored look at the repository, code, experiments, and claims **up through the 10k multi-seed results (§8.7)** — *before* seeing our latest kernel optimizations (§8.8) or our specific questions.
> 2. **Stage 2 (`STAGE2_TARGETED_QUESTIONS.md`):** Only **after** you finish and lock in Stage 1, open Stage 2 to audit our latest kernel/math proposals and answer our focused questions.
>
> **Anti-anchoring rule:** Do **not** read `OPTIMIZATION_AND_TRACKING_AUDIT_20261125.md` past line 842 (i.e., stop before `### 8.8`), and do **not** read `STAGE2_TARGETED_QUESTIONS.md` or `snapshots/bench_optimized_proc.*` / `snapshots/profile_proc_ops.py` / `snapshots/bench_cudagraph_and_tf32z1.py` until Stage 1 is complete.

---

## Prompt

Can you take a look at the **`TurboSOAP`** repository (`/workspace/TurboSOAP`)? I'd like you to review the work done here — the code, documents, experimental methodology, claims, and open mysteries.

- **Web search is allowed and encouraged** (cite sources with title, authors/year, and link, noting whether you opened the source or saw search snippets only; mark unverified claims `[unverified]`).
- **Read-only review:** Do not edit files or launch GPU training runs. (Tiny CPU sanity scripts or numerical derivations are welcome if helpful, or show explicit derivations/FLOP counts where you claim algebraic identities.)
- **Be adversarial and candid:** Actively look for bugs, subtle numerical or statistical flaws, experimental confounders, unjustified claims, blind spots, and missed ideas.

---

## Where to Look (Stage 1 Scope)

1. **Core production code & prior reports (repo root `/workspace/TurboSOAP`):**
   - [`bf16_soap.py`](../../../bf16_soap.py) — compiled BF16 `CompiledSOAP` (`warm10/QR50` baseline).
   - [`soap_reference.py`](../../../soap_reference.py) — FP32 eager `ResearchSOAP` gold reference.
   - [`CLOSEOUT_20261120.md`](../../../CLOSEOUT_20261120.md) and [`reports/fastqr_20261120/REPORT.md`](../../../reports/fastqr_20261120/REPORT.md) — baseline 109M OpenWebText benchmark results & prior ablations.
   - [`research/reviews/panel_20261120/P2_SYNTHESIS.md`](../panel_20261120/P2_SYNTHESIS.md) — prior multi-reviewer synthesis (for context on what was already explored).
2. **Recent audit & empirical trail (READ LINES 1–842 ONLY — STOP BEFORE `### 8.8`):**
   - [`OPTIMIZATION_AND_TRACKING_AUDIT_20261125.md`](../../../OPTIMIZATION_AND_TRACKING_AUDIT_20261125.md) lines `1–842`:
     - `§1–§7`: code/Inductor audit, retraction geometry, top-$k$ Procrustes head-panel spec, KL-SOAP/KL-Shampoo notes, and BF16 storage puzzle (incorporating an earlier read-only review by `astra`).
     - `§8.1`: Fixed-gradient $M$-vs.-$V$ refresh diagnostic on real 109M states.
     - `§8.2–§8.3`: Open-loop `d = 256..2048` Procrustes replay, cuSOLVER `qr`/`svd`/`cholesky_solve` bottleneck discovery, and batched-TRSM IEEE-FP32 `sCholQR3 + QDWH6` replacement.
     - `§8.6–§8.7`: Closed-loop 109M 2k screen (seed 204) and **complete 5-arm × 2-seed 10k confirmation (seeds 204 & 205)** with `SOAPLiveMonitor`.
3. **Exact experimental code that produced `§8.6–§8.7` (bundled here for audit):**
   - [`snapshots/closed_loop_2k_screen.py`](snapshots/closed_loop_2k_screen.py) — exact training harness, `procrustes_panel_basis`, `transport_left/right_procrustes`, `transport_variance_doubly_stochastic`, and 10k confirmation runner.
   - [`snapshots/soap_live_monitor.py`](snapshots/soap_live_monitor.py) — lightweight zero-interference live monitor attached during the 10k runs.

### Brief Snapshot of Current State (through §8.7, 109M OpenWebText, RTX 5090)

- **Headline 10k validation CE (Seeds `204 / 205`, 10k calls):**
  - Production BF16 `warm10/QR50`: `3.4224 / 3.4194` (`322.4 ms/step`, `opt 26.9 ms`)
  - Production BF16 `QR10`: `3.4242 / 3.4197` (`361.8–363.1 ms/step`, `opt 70.4 ms`)
  - FP32 eager `ResearchSOAP QR10` (gold): `3.4112 / 3.4093` (`380.1 ms/step`)
  - `fp32C_qr50` (`C` FP32, `M/V/Q` BF16): `3.4198 / 3.4187` (`311.2–318.1 ms/step`, `opt 23.1–23.5 ms`)
  - `fp32C_proc10_qr50` (`sCholQR3+QDWH6`, `k = n/8`, `QR50`): `3.4156 / 3.4151` (`320.6–322.5 ms/step`, `opt 29.1–29.3 ms`, `0 / 153,600` fallbacks)
  - `fp32C_qr10` (`C` FP32, `M/V/Q` BF16): `3.4130 / 3.4114` (`359.9–361.0 ms/step`, `opt 70.5–70.6 ms`)
  - **`fp32C_proc10_qr50_vtrans`** (`k = n/8` + doubly-stochastic `V` transport `(T_L^2) V (T_R^2)^T`): **`3.4128 / 3.4109`** (`319.8–320.6 ms/step`, `opt 29.6–29.7 ms`, `0 / 153,600` fallbacks)
  - **`fp32C_qr10_vtrans`** (`QR10` + doubly-stochastic `V` transport): **`3.4108 / 3.4058`** (`363.3–363.7 ms/step`, `opt 72.1–72.2 ms`)
- **Amortized optimizer time on `fp32C_proc10_qr50_vtrans` (`29.6 ms/call`):**
  - `11.3 ms` ordinary step + `6.3 ms` (`4 × 78.6 / 50`) Procrustes + **`12.0 ms` (`1 × 600.7 / 50`) `QR50` hard reset**.

---

## What to Cover in Stage 1

Organize your Stage 1 response however is clearest, making sure to cover:

1. **Code & Methodology Audit:**
   - Are there any bugs, silent precision bugs, unintended biases, or measurement confounders in `bf16_soap.py`, `soap_reference.py`, `snapshots/closed_loop_2k_screen.py`, or `snapshots/soap_live_monitor.py`?
   - Check the algebra, edge cases, fallback logic, and experimental comparisons in `§8.1–§8.7`.
2. **Adversarial Review of Claims & Empirical Surprises:**
   - What conclusions in `§8.1–§8.7` are well-supported vs. over-claimed or potentially confounded?
   - In particular: what is your independent explanation for why `FP32 C` recovered `~83%` of the BF16→FP32 gap, why `fp32C_proc10_qr50_vtrans` beat `fp32C_qr10`, and why `fp32C_qr10_vtrans` beat full FP32 eager `ResearchSOAP QR10` on both seeds? What could go wrong with `vtrans` or `proc` outside this 109M setup?
3. **Open-Ended Brainstorming & First-Principles Next Steps:**
   - Step back from our current framing: if this were your project, what are the highest-leverage mathematical, algorithmic, systems/kernel, or experimental ideas you would explore next?
   - Feel free to include unconventional or contrarian takes (e.g., different ways to update/track preconditioners, handle $V$/$M$, cut the `QR50` or ordinary-step bottlenecks, structure refresh cadences, or rethink mixed-precision storage).

---

## STOP — Routing Gate to Stage 2

**Do not open Stage 2 until your Stage 1 review above is written out and locked in.**
(If you are responding in a single turn, write the full `## Part 1: Stage 1 Fresh Review` section first without peeking at Stage 2, and do not retroactively edit Part 1 after reading Stage 2. If you are responding in two turns, deliver Stage 1 now and wait — or proceed immediately to Stage 2 in a clearly separated `## Part 2: Stage 2 Targeted Audit` section.)

Once Stage 1 is locked in, open and complete:
- **[`STAGE2_TARGETED_QUESTIONS.md`](STAGE2_TARGETED_QUESTIONS.md)**
