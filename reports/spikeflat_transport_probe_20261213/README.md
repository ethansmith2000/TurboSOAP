# Production-Cadence Coupled SpikeFlat-KL Sketch-Transport Probe (2026-12-13)

Live 124M FineWeb-Edu training (300 steps, seed 206, `refresh_freq=2`, `rank_cap=192`, `Factored-V`),
tracking exact FP32 shadow coupled covariances on `blocks.0.{attn.to_q, ff.up_proj, ff.proj_out}` (6 factors).

| Variant | Mean rel. sketch err | Non-SPD | Mean Hadamard KL | Mean Woodbury KL excess | Train loss (step 300) |
|---|---:|---:|---:|---:|---:|
| `proj` | 16.607% | 62/840 | 1.3235 | 123.0461 | 4.4586 |
| `proj_ritz` | 15.196% | 0/840 | 0.9071 | 123.5148 | 4.4581 |
| `nystrom` | 3.075% | 0/840 | 0.9761 | 118.0751 | 4.4612 |
| `nystrom_ritz` | 3.127% | 0/840 | 0.0495 | 117.0145 | 4.4569 |
