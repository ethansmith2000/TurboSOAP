# Panel-overlap singular-value probe (2026-12-12)

New measurement backing the paper's statement about the singular values of the ProcrustesSOAP
panel overlap M_o = Q_1^T U_1 (Section 3.4, Appendix C). No earlier artifact for that statement exists.

- Script: `benchmarks/probe_panel_overlap_sv.py` (wraps `train_fineweb.py`; reads optimizer state right
  before each panel refresh; no optimizer or trainer code edited).
- Configuration: 124M preset, one GPU, seed 206, ProcrustesSOAP (panel every 10, reset every 50,
  8 polar steps), matrix LR 2.5e-3 (borrowed from 124M one-sided SOAP), 16,800-step cosine horizon,
  200 warmup steps. d = 768, k = 96. **Not a paper table row.**
- `panel_overlap_sv_summary.json`, `panel_overlap_sv_raw.npz`: 1,000-step run, 10,560 panel refreshes.
  Produced by the script *before* the attribution block was added; the fields it reports are unchanged
  by that edit.
- `attribution_244/`: 244-step rerun with the attribution block. Its as-run statistics are identical to
  the `steps_1_244` block of the 1,000-step run.

## Readings

- All singular values: median 0.995, 87.6% in [0.93, 1] (first 244 steps: 0.987, 74.9%).
- Smallest singular value per refresh: median 0.74; below 0.1 in 0.96% of refreshes (101 of 10,560;
  median 6 values below 0.1 when it happens); below 0.01 in 0.4%; minimum 3.5e-4.
- FP64 recomputation from the same stored C and BF16 Q: minimum 0.134, never below 0.1.
- Attribution (first 244 steps, 2,640 refreshes): sigma_min < 0.1 in 1.78% of refreshes as run
  (TF32-allowed product Z_1 = C Q_1); 0% with a strict IEEE FP32 product and the same FP32
  shifted Cholesky-QR. The near-zero singular values come from the TF32 panel product.
  This covers 47 of the 101 refreshes with sigma_min < 0.1 in the 1,000-step run; for the other 54
  (steps 400-1000) only the FP64 reference exists, which does not separate the TF32 product from
  FP32 rounding elsewhere in the refresh.
- `panel_overlap_sv_per_factor.json`: the same statistics per factor (group, axis, layer).
- Not tested: training with `tf32_z1=False`; other widths.

Cost: two runs, about 27 GPU-minutes on one RTX 5090.
