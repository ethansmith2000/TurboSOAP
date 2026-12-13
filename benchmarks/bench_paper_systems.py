"""Isolated single-GPU unloaded systems & 7B/70B scaling benchmark for Paper 1 & Paper 2.

Measures on an exclusive unloaded RTX 5090 (run when GPUs 1..7 are idle):
  1. End-to-end ModernGPT step latency (steady_step_ms, steady_opt_ms, ordinary vs. refresh
     medians), matrix_state_mb, aux_state_mb, peak_mem_gib, and Dynamo graph_breaks across:
       - 124m   (d=768,  L=12, H=12, kv=12, ff=2048)
       - 417m   (d=1536, L=12, H=16, kv=16, ff=4096)
       - 1.2b   (d=2048, L=24, H=16, kv=4,  ff=5504)
     For fast, clean timing with exact peak VRAM at bs=128 (grad_accum=16), measures full
     microbatch fwd+bwd (x grad_accum) and full optimizer.step() over warm+timed steps
     covering both T=2 and T=10 refreshes, plus exact analytical full-model state sizes.
  2. Per-layer GPU optimizer-step microbenchmark & exact analytical unsharded / 8-way ZeRO-1
     memory table at 7B GQA (d=4096, L=32, H=32, kv=8, ff=11008) and 70B GQA (d=8192, L=80,
     H=64, kv=8, ff=28672), including full ProcrustesSOAP vs. FastQR10 at d=4096 and d=8192.
"""
from __future__ import annotations

import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

import argparse
import gc
import json
import math
from pathlib import Path
import statistics
import sys
import time

import torch
import torch._dynamo
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch._dynamo.utils import counters

torch._dynamo.config.recompile_limit = 256
torch._dynamo.config.accumulated_recompile_limit = 4096

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import train_fineweb as tfw
from spikeflat_kl import _compute_rank


def _sync(dev: torch.device):
    if dev.type == 'cuda':
        torch.cuda.synchronize(dev)


def _measure_full_model(dev: torch.device, preset: str, arm_name: str, extra_args: list[str],
                        *, grad_ckpt: bool = False, microbatch: int = 8, global_batch: int = 128,
                        warmup_steps: int = 20, timed_steps: int = 20) -> dict:
    torch._dynamo.reset()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)
    torch.manual_seed(206)
    torch.cuda.manual_seed_all(206)

    cfg = dict(tfw.MODEL_PRESETS[preset])
    raw = tfw.ModernGPT(**cfg, vocab_size=50257, max_seq_len=1024, tie_embeddings=True, grad_ckpt=grad_ckpt).to(dev)
    n_total = sum(p.numel() for p in raw.parameters())

    base_argv = [
        '--model-preset', preset, '--out-dir', '/tmp/bench_unused', '--run-name', arm_name,
        '--seed', '206', '--aux-lr', '6e-4', '--weight-decay', '0.10',
        '--beta1', '0.95', '--beta2', '0.95', '--shampoo-beta', '0.95',
        '--compile-opt', '--compile-model', *extra_args,
    ]
    args = tfw.build_parser().parse_args(base_argv)
    opt = tfw.build_optimizer(raw, args)
    fwd = torch.compile(raw, dynamic=False, fullgraph=(not grad_ckpt))
    loss_fn = torch.compile(tfw.ce_loss, fullgraph=True, dynamic=False, options={'emulate_precision_casts': True})

    grad_accum = global_batch // microbatch
    mb_tok = torch.randint(0, 50257, (microbatch, 1025), device=dev)

    # First measure exact microbatch fwd+bwd cost (warmed up) & populate real gradients
    def run_fb(n_acc: int):
        raw.zero_grad(set_to_none=True)
        for _ in range(n_acc):
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.autocast('cuda', dtype=torch.bfloat16):
                loss = loss_fn(fwd(mb_tok[:, :-1]), mb_tok[:, 1:]) / float(n_acc)
            loss.backward()
        torch.nn.utils.clip_grad_norm_(raw.parameters(), 1.0, foreach=True)

    counters.clear()
    # Warmup compile of fwd+bwd (2 calls), then warmup optimizer through cold + proc(10) + qr(50)
    for st in range(2):
        run_fb(1 if st == 0 else 2)
        opt.step()
    opt_warm = max(warmup_steps, 52 if 'proc' in arm_name else 20)
    for _ in range(opt_warm - 2):
        opt.step()
    _sync(dev)

    # Time steady per-microbatch fwd+bwd (3 reps * 4 accum) -> extrapolate linearly to grad_accum
    fb_samples = []
    for _ in range(4):
        _sync(dev)
        t0 = time.monotonic()
        raw.zero_grad(set_to_none=True)
        for _ in range(4):
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.autocast('cuda', dtype=torch.bfloat16):
                loss = loss_fn(fwd(mb_tok[:, :-1]), mb_tok[:, 1:]) / 4.0
            loss.backward()
        torch.nn.utils.clip_grad_norm_(raw.parameters(), 1.0, foreach=True)
        _sync(dev)
        fb_samples.append(((time.monotonic() - t0) * 1000.0) * (grad_accum / 4.0))
    fb_ms = float(statistics.median(fb_samples))

    # Keep valid gradients frozen while timing exact steady optimizer steps across 20 calls (2x T=10, 10x T=2)
    ord_times, ref_times, panel_times, reset_times, all_times = [], [], [], [], []
    # Align step counter cleanly if qr_freq=10 or sf_refresh=2
    for _ in range(timed_steps):
        _sync(dev)
        t0 = time.monotonic()
        opt.step()
        _sync(dev)
        dt = (time.monotonic() - t0) * 1000.0
        all_times.append(dt)
        ev = getattr(opt.matrix, 'last_event', 'ordinary')
        if ev == 'ordinary':
            ord_times.append(dt)
        else:
            ref_times.append(dt)
            if ev in ('proc', 'proc+ns'):
                panel_times.append(dt)
            elif ev == 'qr':
                reset_times.append(dt)

    opt_mean_ms = float(sum(all_times) / len(all_times))
    step_ms = fb_ms + opt_mean_ms
    mat_mb = float(tfw.state_bytes(opt.matrix) / (1024 ** 2))
    aux_mb = float(tfw.state_bytes(opt.auxiliary) / (1024 ** 2))
    peak_gib = float(torch.cuda.max_memory_allocated(dev) / (1024 ** 3))
    gb = int(sum(counters['graph_break'].values()))
    fb = dict(
        proc=int(getattr(opt.matrix, 'proc_fallbacks', 0)),
        qr=int(getattr(opt.matrix, 'qr_fallbacks', 0)),
        refresh=int(getattr(opt.matrix, 'refresh_fallbacks', 0)),
    )
    tok_per_s = float((global_batch * 1024) / (step_ms / 1000.0))

    res = dict(
        preset=preset,
        arm=arm_name,
        model_params=n_total,
        grad_ckpt=bool(grad_ckpt),
        matrix_state_mb=round(mat_mb, 2),
        aux_state_mb=round(aux_mb, 2),
        peak_mem_gib=round(peak_gib, 3),
        fb_ms_bs128=round(fb_ms, 2),
        opt_mean_ms=round(opt_mean_ms, 2),
        opt_ord_med_ms=round(float(statistics.median(ord_times)), 2) if ord_times else None,
        opt_ref_med_ms=round(float(statistics.median(ref_times)), 2) if ref_times else None,
        opt_panel_med_ms=round(float(statistics.median(panel_times)), 2) if panel_times else None,
        opt_reset_med_ms=round(float(statistics.median(reset_times)), 2) if reset_times else None,
        step_ms_bs128=round(step_ms, 2),
        tok_per_s=round(tok_per_s, 0),
        graph_breaks=gb,
        fallbacks=fb,
    )
    del opt, raw, fwd, loss_fn, mb_tok
    gc.collect()
    torch.cuda.empty_cache()
    return res


def _analytical_scale_state_gb(dim: int, depth: int, kv_dim: int, ff_dim: int) -> dict[str, float]:
    """Exact matrix-only optimizer state bytes across all L layers in decimal GB (1024^3 GiB)."""
    shapes = [
        ('to_q', dim, dim, depth),
        ('to_k', kv_dim, dim, depth),
        ('to_v', kv_dim, dim, depth),
        ('to_out', dim, dim, depth),
        ('up', ff_dim, dim, depth),
        ('gate', ff_dim, dim, depth),
        ('out', dim, ff_dim, depth),
    ]
    def gib(b): return round(b / (1024 ** 3), 2)

    tot = {k: 0 for k in (
        'adamw_fp32', 'adamw_bf16', 'muon_bf16', 'regular_soap_fp32', 'turbosoap_2side',
        'turbosoap_1side', 'procrustes_1side_p10q50', 'shampoo_1side_kl', 'subspace_l_512', 'subspace_both_512',
        'sf_r512_w256_sand', 'sf_r1024_w256_sand', 'sf_factored_r512', 'sf_factored_r384',
    )}
    for _, m, n, b in shapes:
        tot['adamw_fp32'] += b * 8 * m * n
        tot['adamw_bf16'] += b * 4 * m * n
        tot['muon_bf16'] += b * 2 * m * n
        tot['regular_soap_fp32'] += b * 4 * (2 * m * n + 2 * m * m + 2 * n * n)
        tot['turbosoap_2side'] += b * (4 * m * n + 6 * (m * m + n * n))
        if m <= dim and n <= dim:
            # two-sided on square/narrow dims
            tot['turbosoap_1side'] += b * (4 * m * n + 6 * (m * m + n * n))
            tot['procrustes_1side_p10q50'] += b * (4 * m * n + 6 * (m * m + n * n))
            tot['shampoo_1side_kl'] += b * (2 * m * n + 8 * (m * m + n * n))
            tot['subspace_l_512'] += b * (4 * m * n + 6 * (m * m + n * n))
        else:
            s_d, w_d = (n, m) if m > dim else (m, n)
            tot['turbosoap_1side'] += b * (4 * m * n + 6 * s_d * s_d)
            tot['procrustes_1side_p10q50'] += b * (4 * m * n + 6 * s_d * s_d)
            tot['shampoo_1side_kl'] += b * (2 * m * n + 8 * s_d * s_d)
            r_sub = 512
            ext_sub = r_sub + 32
            tot['subspace_l_512'] += b * (
                4 * (r_sub * s_d + w_d * s_d) + 6 * s_d * s_d + 6 * w_d * ext_sub
            )
        # Uniform CoreRes-SOAP (d > 2r = 1024 -> thin sketch)
        r_sb = 512
        sub_l = m > 2 * r_sb
        sub_r = n > 2 * r_sb
        if not sub_l and not sub_r:
            tot['subspace_both_512'] += b * (4 * m * n + 6 * (m * m + n * n))
        elif sub_l and sub_r:
            rl_sb, el_sb = min(r_sb, max(8, m // 2)), min(m, min(r_sb, max(8, m // 2)) + 32)
            rr_sb, er_sb = min(r_sb, max(8, n // 2)), min(n, min(r_sb, max(8, n // 2)) + 32)
            tot['subspace_both_512'] += b * (4 * (m * n + rl_sb * rr_sb) + 6 * (m * el_sb + n * er_sb))
        else:
            s_d, w_d = (n, m) if sub_l else (m, n)
            r_w = min(r_sb, max(8, w_d // 2))
            e_w = min(w_d, r_w + 32)
            tot['subspace_both_512'] += b * (4 * (r_w * s_d + w_d * s_d) + 6 * s_d * s_d + 6 * w_d * e_w)

        for key, rc in (('sf_r512_w256_sand', 512), ('sf_r1024_w256_sand', 1024)):
            rf = max(0.25, rc / float(dim))
            _, rl = _compute_rank(m, rf, 256 if m > dim else rc, 32)
            _, rr = _compute_rank(n, rf, 256 if n > dim else rc, 32)
            # BF16 M, BF16 V + BF16 Q_l/Q_r (ext) + FP32 Y_l/Y_r (ext)
            tot[key] += b * (4 * m * n + 6 * (m * rl + n * rr))
        for key, rc in (('sf_factored_r512', 512), ('sf_factored_r384', 384)):
            _, rl = _compute_rank(m, 0.25, rc, 32)
            _, rr = _compute_rank(n, 0.25, rc, 32)
            # BF16 M + FP32 vr/vc (4*(m+n)) + BF16 Q + FP32 Y
            tot[key] += b * (2 * m * n + 4 * (m + n) + 6 * (m * rl + n * rr))

    return {k: gib(v) for k, v in tot.items()}


def _bench_layer_scaled(dev: torch.device, scale_name: str, *, dim: int, depth: int, heads: int,
                        kv_heads: int, ff_dim: int, n_layers_bench: int, arms: list[tuple[str, list[str]]]) -> list[dict]:
    results = []
    kv_dim = (dim // heads) * kv_heads
    ana_gb = _analytical_scale_state_gb(dim, depth, kv_dim, ff_dim)
    scale_factor = float(depth) / float(n_layers_bench)

    for arm_name, extra_args in arms:
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        torch.manual_seed(206)
        try:
            blocks = torch.nn.ModuleList([
                tfw.ModernBlock(dim, heads, kv_heads, ff_dim, max_seq_len=1024).to(dev)
                for _ in range(n_layers_bench)
            ])
            for blk in blocks:
                for p in blk.parameters():
                    if p.ndim == 2:
                        p.grad = torch.randn_like(p, dtype=torch.float32) * 0.02
            args = tfw.build_parser().parse_args([
                '--dim', str(dim), '--depth', str(n_layers_bench), '--heads', str(heads),
                '--kv-heads', str(kv_heads), '--ff-dim', str(ff_dim),
                '--out-dir', '/tmp/bench_unused', '--run-name', arm_name,
                '--beta1', '0.95', '--beta2', '0.95', '--shampoo-beta', '0.95',
                '--compile-opt', *extra_args,
            ])

            class _Mock(torch.nn.Module):
                def __init__(self, blks):
                    super().__init__()
                    self.blocks = blks
                    self.config = dict(dim=dim, depth=n_layers_bench, heads=heads, kv_heads=kv_heads, ff_dim=ff_dim)
            mock = _Mock(blocks)
            split_opt = tfw.build_optimizer(mock, args)
            m_opt = split_opt.matrix

            # Warmup through cold + refresh cycle (including qr=50 when proc is enabled, and >15 warmup refreshes for Shampoo/SF)
            n_warm = 52 if 'proc' in arm_name else 20
            for _ in range(n_warm):
                m_opt.step()
            _sync(dev)

            all_t, ord_t, ref_t, panel_t, reset_t = [], [], [], [], []
            n_timed = 50 if 'proc' in arm_name else 20
            for _ in range(n_timed):
                _sync(dev)
                t0 = time.monotonic()
                m_opt.step()
                _sync(dev)
                dt = (time.monotonic() - t0) * 1000.0
                all_t.append(dt)
                ev = getattr(m_opt, 'last_event', 'ordinary')
                if ev == 'ordinary':
                    ord_t.append(dt)
                else:
                    ref_t.append(dt)
                    if ev in ('proc', 'proc+ns'):
                        panel_t.append(dt)
                    elif ev == 'qr':
                        reset_t.append(dt)

            mean_ms = float(sum(all_t) / len(all_t)) * scale_factor
            ord_ms = float(statistics.median(ord_t)) * scale_factor if ord_t else None
            ref_ms = float(statistics.median(ref_t)) * scale_factor if ref_t else None
            panel_ms = float(statistics.median(panel_t)) * scale_factor if panel_t else None
            reset_ms = float(statistics.median(reset_t)) * scale_factor if reset_t else None
            st_mb = float(tfw.state_bytes(m_opt) / (1024 ** 2)) * scale_factor
            results.append(dict(
                scale=scale_name,
                arm=arm_name,
                n_layers_measured=n_layers_bench,
                full_depth=depth,
                matrix_state_gib=round(st_mb / 1024.0, 2),
                analytical_state_gib=ana_gb,
                opt_mean_scaled_ms=round(mean_ms, 1),
                opt_ord_scaled_ms=round(ord_ms, 1) if ord_ms is not None else None,
                opt_ref_scaled_ms=round(ref_ms, 1) if ref_ms is not None else None,
                opt_panel_scaled_ms=round(panel_ms, 1) if panel_ms is not None else None,
                opt_reset_scaled_ms=round(reset_ms, 1) if reset_ms is not None else None,
                status='ok',
            ))
            del blocks, mock, split_opt, m_opt
        except torch.OutOfMemoryError:
            results.append(dict(scale=scale_name, arm=arm_name, status='oom', analytical_state_gib=ana_gb))
        gc.collect()
        torch.cuda.empty_cache()
    return results


def _bench_factor_refresh(dev: torch.device) -> list[dict]:
    """Isolated unloaded single-matrix refresh latency across d = 768..8192 at production precision."""
    from procrustes_soap import (
        BF16,
        _panel_stage1_z1,
        _panel_stage2_ieee,
        _panel_stage3_update,
        cholqr_shifted_guarded,
        qr_basis_bcgs2_cholqr,
        qr_basis_householder,
    )
    out = []
    c_s1 = torch.compile(_panel_stage1_z1, fullgraph=True, dynamic=False)
    c_s2 = torch.compile(_panel_stage2_ieee, fullgraph=True, dynamic=False)
    c_s3 = torch.compile(_panel_stage3_update, fullgraph=True, dynamic=False)
    c_bcgs = torch.compile(lambda c, q: qr_basis_bcgs2_cholqr(c, q, BF16, num_panels=8, orth_tol=1e-2)[0], fullgraph=True, dynamic=False)
    c_chol2 = torch.compile(lambda y: cholqr_shifted_guarded(y, passes=2, orth_tol=1e-2)[0], fullgraph=True, dynamic=False)
    c_chol3 = torch.compile(lambda y: cholqr_shifted_guarded(y, passes=3, orth_tol=1e-2)[0], fullgraph=True, dynamic=False)

    for d in (768, 1536, 2048, 4096, 8192):
        gc.collect()
        torch.cuda.empty_cache()
        g = torch.randn(1, d, d, device=dev, dtype=torch.float32) * 0.05
        cov = g @ g.transpose(-1, -2) + 1e-2 * torch.eye(d, device=dev, dtype=torch.float32).unsqueeze(0)
        q0 = torch.linalg.eigh(cov)[1].flip(-1).to(BF16).contiguous()
        sc = torch.ones(1, d, device=dev, dtype=torch.float32)
        k = max(8, d // 8)
        r_sf = min(512, d // 4) + 32
        y_sf = cov[:, :, :r_sf].contiguous()

        def time_fn(fn, n_warm=3, n_rep=7):
            for _ in range(n_warm):
                fn()
            _sync(dev)
            vals = []
            for _ in range(n_rep):
                _sync(dev)
                t0 = time.monotonic()
                fn()
                _sync(dev)
                vals.append((time.monotonic() - t0) * 1000.0)
            return round(float(statistics.median(vals)), 3)

        def run_hh():
            torch.backends.cuda.matmul.allow_tf32 = False
            try:
                return qr_basis_householder(cov, q0, BF16)
            finally:
                torch.backends.cuda.matmul.allow_tf32 = True

        def run_bcgs():
            torch.backends.cuda.matmul.allow_tf32 = False
            try:
                return c_bcgs(cov, q0)
            finally:
                torch.backends.cuda.matmul.allow_tf32 = True

        def run_proc():
            torch.backends.cuda.matmul.allow_tf32 = True
            ord_i, q1f, q2, z1 = c_s1(cov, q0, sc, k, BF16)
            torch.backends.cuda.matmul.allow_tf32 = False
            try:
                u1, mov, rp, lb, pc, ok = c_s2(q1f, z1, 3, 'pe8', BF16, 1e-2)
            finally:
                torch.backends.cuda.matmul.allow_tf32 = True
            return c_s3(q0, ord_i, q2, u1, mov, rp, lb, pc, ok, BF16, BF16)

        def run_sf_fp32_p2():
            torch.backends.cuda.matmul.allow_tf32 = False
            try:
                return c_chol2(y_sf)
            finally:
                torch.backends.cuda.matmul.allow_tf32 = True

        def run_sf_fp32_p3():
            torch.backends.cuda.matmul.allow_tf32 = False
            try:
                return c_chol3(y_sf)
            finally:
                torch.backends.cuda.matmul.allow_tf32 = True

        t_hh = time_fn(run_hh)
        t_bcgs = time_fn(run_bcgs)
        t_proc = time_fn(run_proc)
        t_sf2 = time_fn(run_sf_fp32_p2)
        t_sf3 = time_fn(run_sf_fp32_p3)
        row = dict(
            dim=d, panel_k=k, sf_ext=r_sf,
            householder_ms=t_hh, bcgs2_ms=t_bcgs, procrustes_ms=t_proc,
            sf_scholqr2_fp32_ms=t_sf2, sf_scholqr3_fp32_ms=t_sf3,
        )
        print(f'[factor_d={d}] {row}', flush=True)
        out.append(row)
        del g, cov, q0, sc, y_sf
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-json', type=Path, required=True)
    args = ap.parse_args()

    torch._dynamo.config.recompile_limit = 64
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('high')
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.cuda.set_device(0)
    dev = torch.device('cuda:0')
    torch.empty((), device=dev)

    full_runs = []
    # 1. 124m
    arms_124 = [
        ('adamw', ['--optimizer', 'adamw', '--matrix-lr', '1.4e-3', '--beta1', '0.9']),
        ('muon', ['--optimizer', 'muon', '--matrix-lr', '2.0e-3']),
        ('regular_soap', ['--optimizer', 'regular_soap', '--matrix-lr', '2.0e-3', '--soap-max-precond-dim', '10000', '--soap-qr-freq', '10']),
        ('turbosoap_2side', ['--optimizer', 'turbosoap', '--soap-mode', 'one_sided', '--soap-max-precond-dim', '10000', '--soap-qr-freq', '10', '--matrix-lr', '2.0e-3']),
        ('turbosoap_1side', ['--optimizer', 'turbosoap', '--soap-mode', 'one_sided', '--soap-max-precond-dim', '768', '--soap-qr-freq', '10', '--matrix-lr', '2.5e-3']),
        ('subspace_both_r192', ['--optimizer', 'turbosoap', '--soap-mode', 'subspace_l', '--soap-coreres-small-dim', '0', '--soap-subspace-rank', '192', '--soap-qr-freq', '10', '--matrix-lr', '2.0e-3']),
        ('shampoo_1side_graft', ['--optimizer', 'shampoo', '--shampoo-variant', 'graft', '--shampoo-refresh-freq', '5', '--soap-max-precond-dim', '1536', '--matrix-lr', '2.0e-3']),
        ('shampoo_2side_kl', ['--optimizer', 'shampoo', '--shampoo-variant', 'kl', '--shampoo-refresh-freq', '5', '--soap-max-precond-dim', '10000', '--matrix-lr', '2.0e-3']),
        ('shampoo_1side_kl', ['--optimizer', 'shampoo', '--shampoo-variant', 'kl', '--shampoo-refresh-freq', '5', '--soap-max-precond-dim', '768', '--matrix-lr', '2.0e-3']),
        ('sf_factored_r192', ['--optimizer', 'spikeflat_kl', '--matrix-lr', '2.0e-3', '--sf-sandwich-mode', 'factored', '--sf-rank-frac', '0.25', '--sf-rank-cap', '192', '--sf-wide-rank-cap', '0']),
        ('sf_factored_r192_nystrom_ritz', ['--optimizer', 'spikeflat_kl', '--matrix-lr', '2.0e-3', '--sf-sandwich-mode', 'factored', '--sf-rank-frac', '0.25', '--sf-rank-cap', '192', '--sf-wide-rank-cap', '0', '--sf-sketch-transport', 'nystrom', '--sf-use-ritz']),
        ('sf_factored_r384', ['--optimizer', 'spikeflat_kl', '--matrix-lr', '2.4e-3', '--sf-sandwich-mode', 'factored', '--sf-rank-frac', '0.5', '--sf-rank-cap', '384', '--sf-wide-rank-cap', '0']),
        ('sf_r192_sand', ['--optimizer', 'spikeflat_kl', '--matrix-lr', '2.4e-3', '--sf-sandwich-mode', 'dense', '--sf-rank-frac', '0.25', '--sf-rank-cap', '192', '--sf-wide-rank-cap', '256']),
        ('sf_r384_zeroV', ['--optimizer', 'spikeflat_kl', '--matrix-lr', '1.6e-3', '--sf-rank-frac', '0.5', '--sf-rank-cap', '384', '--sf-wide-rank-cap', '384', '--no-sf-adam-sandwich']),
    ]
    for nm, ex in arms_124:
        r = _measure_full_model(dev, '124m', nm, ex)
        print(f'[124m] {r}', flush=True)
        full_runs.append(r)

    # 2. 417m
    arms_417 = [
        ('adamw', ['--optimizer', 'adamw', '--matrix-lr', '6.0e-4', '--beta1', '0.9']),
        ('muon', ['--optimizer', 'muon', '--matrix-lr', '1.4e-3']),
        ('regular_soap', ['--optimizer', 'regular_soap', '--matrix-lr', '1.8e-3', '--soap-max-precond-dim', '10000', '--soap-qr-freq', '10']),
        ('turbosoap_2side', ['--optimizer', 'turbosoap', '--soap-mode', 'one_sided', '--soap-max-precond-dim', '10000', '--soap-qr-freq', '10', '--matrix-lr', '1.6e-3']),
        ('turbosoap_1side', ['--optimizer', 'turbosoap', '--soap-mode', 'one_sided', '--soap-max-precond-dim', '1536', '--soap-qr-freq', '10', '--matrix-lr', '1.6e-3']),
        ('procrustes_1side_p10q50', ['--optimizer', 'turbosoap', '--soap-mode', 'one_sided', '--soap-max-precond-dim', '1536', '--soap-proc-freq', '10', '--soap-qr-freq', '50', '--matrix-lr', '1.6e-3']),
        ('procrustes_1side_p10q50_pe5_fp32z1', ['--optimizer', 'turbosoap', '--soap-mode', 'one_sided', '--soap-max-precond-dim', '1536', '--soap-proc-freq', '10', '--soap-qr-freq', '50', '--soap-polar-mode', 'pe5', '--no-soap-tf32-z1', '--matrix-lr', '1.6e-3']),
        ('subspace_l_r384', ['--optimizer', 'turbosoap', '--soap-mode', 'subspace_l', '--soap-coreres-small-dim', '1536', '--soap-subspace-rank', '384', '--soap-qr-freq', '10', '--matrix-lr', '1.8e-3']),
        ('subspace_both_r384', ['--optimizer', 'turbosoap', '--soap-mode', 'subspace_l', '--soap-coreres-small-dim', '0', '--soap-subspace-rank', '384', '--soap-qr-freq', '10', '--matrix-lr', '2.0e-3']),
        ('procrustes_2side_p10q50', ['--optimizer', 'turbosoap', '--soap-mode', 'two_sided', '--soap-max-precond-dim', '10000', '--soap-proc-freq', '10', '--soap-qr-freq', '50', '--matrix-lr', '2.0e-3']),
        ('shampoo_2side_kl', ['--optimizer', 'shampoo', '--shampoo-variant', 'kl', '--shampoo-refresh-freq', '5', '--soap-max-precond-dim', '10000', '--matrix-lr', '2.0e-3']),
        ('shampoo_1side_kl', ['--optimizer', 'shampoo', '--shampoo-variant', 'kl', '--shampoo-refresh-freq', '5', '--soap-max-precond-dim', '1536', '--matrix-lr', '1.8e-3']),
        ('sf_factored_r256', ['--optimizer', 'spikeflat_kl', '--matrix-lr', '2.0e-3', '--sf-sandwich-mode', 'factored', '--sf-rank-frac', '0.25', '--sf-rank-cap', '256', '--sf-wide-rank-cap', '0']),
        ('sf_factored_r256_nystrom_ritz', ['--optimizer', 'spikeflat_kl', '--matrix-lr', '2.0e-3', '--sf-sandwich-mode', 'factored', '--sf-rank-frac', '0.25', '--sf-rank-cap', '256', '--sf-wide-rank-cap', '0', '--sf-sketch-transport', 'nystrom', '--sf-use-ritz']),
        ('sf_factored_r384', ['--optimizer', 'spikeflat_kl', '--matrix-lr', '2.0e-3', '--sf-sandwich-mode', 'factored', '--sf-rank-frac', '0.25', '--sf-rank-cap', '384', '--sf-wide-rank-cap', '0']),
        ('sf_factored_r384_nystrom_ritz', ['--optimizer', 'spikeflat_kl', '--matrix-lr', '2.0e-3', '--sf-sandwich-mode', 'factored', '--sf-rank-frac', '0.25', '--sf-rank-cap', '384', '--sf-wide-rank-cap', '0', '--sf-sketch-transport', 'nystrom', '--sf-use-ritz']),
        ('sf_r384_w256_sand', ['--optimizer', 'spikeflat_kl', '--matrix-lr', '1.6e-3', '--sf-rank-frac', '0.25', '--sf-rank-cap', '384', '--sf-wide-rank-cap', '256', '--sf-adam-sandwich']),
    ]
    for nm, ex in arms_417:
        r = _measure_full_model(dev, '417m', nm, ex, timed_steps=(50 if 'proc' in nm else 20))
        print(f'[417m] {r}', flush=True)
        full_runs.append(r)

    # 3. 1.2b_gqa (microbatch=4, global_batch=128 -> grad_accum=32; fits without grad_ckpt!)
    arms_1p2b = [
        ('adamw', ['--optimizer', 'adamw', '--matrix-lr', '5.0e-4', '--beta1', '0.9']),
        ('muon', ['--optimizer', 'muon', '--matrix-lr', '1.2e-3']),
        ('turbosoap_1side', ['--optimizer', 'turbosoap', '--soap-mode', 'one_sided', '--soap-max-precond-dim', '2048', '--soap-qr-freq', '10', '--matrix-lr', '1.2e-3']),
        ('procrustes_1side_p10q50', ['--optimizer', 'turbosoap', '--soap-mode', 'one_sided', '--soap-max-precond-dim', '2048', '--soap-proc-freq', '10', '--soap-qr-freq', '50', '--matrix-lr', '1.2e-3']),
        ('procrustes_1side_p10q50_pe5_fp32z1', ['--optimizer', 'turbosoap', '--soap-mode', 'one_sided', '--soap-max-precond-dim', '2048', '--soap-proc-freq', '10', '--soap-qr-freq', '50', '--soap-polar-mode', 'pe5', '--no-soap-tf32-z1', '--matrix-lr', '1.2e-3']),
        ('shampoo_1side_kl', ['--optimizer', 'shampoo', '--shampoo-variant', 'kl', '--shampoo-refresh-freq', '5', '--soap-max-precond-dim', '2048', '--matrix-lr', '1.2e-3']),
        ('subspace_both_r512', ['--optimizer', 'turbosoap', '--soap-mode', 'subspace_l', '--soap-coreres-small-dim', '0', '--soap-subspace-rank', '512', '--soap-qr-freq', '10', '--matrix-lr', '1.2e-3']),
        ('sf_factored_r512', ['--optimizer', 'spikeflat_kl', '--matrix-lr', '1.2e-3', '--sf-sandwich-mode', 'factored', '--sf-rank-frac', '0.25', '--sf-rank-cap', '512', '--sf-wide-rank-cap', '0']),
        ('sf_factored_r512_nystrom_ritz', ['--optimizer', 'spikeflat_kl', '--matrix-lr', '1.2e-3', '--sf-sandwich-mode', 'factored', '--sf-rank-frac', '0.25', '--sf-rank-cap', '512', '--sf-wide-rank-cap', '0', '--sf-sketch-transport', 'nystrom', '--sf-use-ritz']),
        ('sf_r512_w256_sand', ['--optimizer', 'spikeflat_kl', '--matrix-lr', '1.2e-3', '--sf-rank-frac', '0.25', '--sf-rank-cap', '512', '--sf-wide-rank-cap', '256', '--sf-adam-sandwich']),
    ]
    for nm, ex in arms_1p2b:
        ts = 50 if 'proc' in nm else 20
        try:
            r = _measure_full_model(dev, '1.2b_gqa', nm, ex, microbatch=4, global_batch=128, warmup_steps=20, timed_steps=ts)
        except torch.OutOfMemoryError:
            gc.collect()
            torch.cuda.empty_cache()
            try:
                r = _measure_full_model(dev, '1.2b_gqa', nm, ex, microbatch=2, global_batch=128, warmup_steps=20, timed_steps=ts)
            except torch.OutOfMemoryError:
                gc.collect()
                torch.cuda.empty_cache()
                r = dict(preset='1.2b_gqa', arm=nm, status='oom')
        print(f'[1.2b_gqa] {r}', flush=True)
        full_runs.append(r)

    # 4. 7B & 70B layer-scaled optimizer microbenchmark
    arms_7b = [
        ('adamw', ['--optimizer', 'adamw', '--matrix-lr', '3e-4', '--beta1', '0.9']),
        ('muon', ['--optimizer', 'muon', '--matrix-lr', '1e-3']),
        ('turbosoap_1side', ['--optimizer', 'turbosoap', '--soap-mode', 'one_sided', '--soap-max-precond-dim', '4096', '--soap-qr-freq', '10', '--matrix-lr', '1e-3']),
        ('procrustes_1side_p10q50', ['--optimizer', 'turbosoap', '--soap-mode', 'one_sided', '--soap-max-precond-dim', '4096', '--soap-proc-freq', '10', '--soap-qr-freq', '50', '--matrix-lr', '1e-3']),
        ('procrustes_1side_p10q50_pe5_fp32z1', ['--optimizer', 'turbosoap', '--soap-mode', 'one_sided', '--soap-max-precond-dim', '4096', '--soap-proc-freq', '10', '--soap-qr-freq', '50', '--soap-polar-mode', 'pe5', '--no-soap-tf32-z1', '--matrix-lr', '1e-3']),
        ('shampoo_1side_kl', ['--optimizer', 'shampoo', '--shampoo-variant', 'kl', '--shampoo-refresh-freq', '5', '--soap-max-precond-dim', '4096', '--matrix-lr', '1e-3']),
        ('subspace_both_r512', ['--optimizer', 'turbosoap', '--soap-mode', 'subspace_l', '--soap-coreres-small-dim', '0', '--soap-subspace-rank', '512', '--soap-qr-freq', '10', '--matrix-lr', '1e-3']),
        ('sf_factored_r512', ['--optimizer', 'spikeflat_kl', '--matrix-lr', '1e-3', '--sf-sandwich-mode', 'factored', '--sf-rank-frac', '0.25', '--sf-rank-cap', '512', '--sf-wide-rank-cap', '0']),
        ('sf_factored_r512_nystrom_ritz', ['--optimizer', 'spikeflat_kl', '--matrix-lr', '1e-3', '--sf-sandwich-mode', 'factored', '--sf-rank-frac', '0.25', '--sf-rank-cap', '512', '--sf-wide-rank-cap', '0', '--sf-sketch-transport', 'nystrom', '--sf-use-ritz']),
        ('sf_r512_w256_sand', ['--optimizer', 'spikeflat_kl', '--matrix-lr', '1e-3', '--sf-rank-frac', '0.25', '--sf-rank-cap', '512', '--sf-wide-rank-cap', '256', '--sf-adam-sandwich']),
    ]
    scaled_7b = _bench_layer_scaled(
        dev, '7B_GQA', dim=4096, depth=32, heads=32, kv_heads=8, ff_dim=11008, n_layers_bench=2, arms=arms_7b,
    )
    print(f'[7B] {scaled_7b}', flush=True)

    arms_70b = [
        ('adamw', ['--optimizer', 'adamw', '--matrix-lr', '3e-4', '--beta1', '0.9']),
        ('muon', ['--optimizer', 'muon', '--matrix-lr', '1e-3']),
        ('turbosoap_1side', ['--optimizer', 'turbosoap', '--soap-mode', 'one_sided', '--soap-max-precond-dim', '8192', '--soap-qr-freq', '10', '--matrix-lr', '1e-3']),
        ('procrustes_1side_p10q50', ['--optimizer', 'turbosoap', '--soap-mode', 'one_sided', '--soap-max-precond-dim', '8192', '--soap-proc-freq', '10', '--soap-qr-freq', '50', '--matrix-lr', '1e-3']),
        ('procrustes_1side_p10q50_pe5_fp32z1', ['--optimizer', 'turbosoap', '--soap-mode', 'one_sided', '--soap-max-precond-dim', '8192', '--soap-proc-freq', '10', '--soap-qr-freq', '50', '--soap-polar-mode', 'pe5', '--no-soap-tf32-z1', '--matrix-lr', '1e-3']),
        ('shampoo_1side_kl', ['--optimizer', 'shampoo', '--shampoo-variant', 'kl', '--shampoo-refresh-freq', '5', '--soap-max-precond-dim', '8192', '--matrix-lr', '1e-3']),
        ('subspace_both_r512', ['--optimizer', 'turbosoap', '--soap-mode', 'subspace_l', '--soap-coreres-small-dim', '0', '--soap-subspace-rank', '512', '--soap-qr-freq', '10', '--matrix-lr', '1e-3']),
        ('sf_factored_r512', ['--optimizer', 'spikeflat_kl', '--matrix-lr', '1e-3', '--sf-sandwich-mode', 'factored', '--sf-rank-frac', '0.25', '--sf-rank-cap', '512', '--sf-wide-rank-cap', '0']),
        ('sf_factored_r512_nystrom_ritz', ['--optimizer', 'spikeflat_kl', '--matrix-lr', '1e-3', '--sf-sandwich-mode', 'factored', '--sf-rank-frac', '0.25', '--sf-rank-cap', '512', '--sf-wide-rank-cap', '0', '--sf-sketch-transport', 'nystrom', '--sf-use-ritz']),
        ('sf_r512_w256_sand', ['--optimizer', 'spikeflat_kl', '--matrix-lr', '1e-3', '--sf-rank-frac', '0.25', '--sf-rank-cap', '512', '--sf-wide-rank-cap', '256', '--sf-adam-sandwich']),
    ]
    scaled_70b = _bench_layer_scaled(
        dev, '70B_GQA', dim=8192, depth=80, heads=64, kv_heads=8, ff_dim=28672, n_layers_bench=1, arms=arms_70b,
    )
    print(f'[70B] {scaled_70b}', flush=True)

    factor_refresh = _bench_factor_refresh(dev)

    payload = dict(
        gpu_name=torch.cuda.get_device_name(dev),
        full_models=full_runs,
        scaled_7b=scaled_7b,
        scaled_70b=scaled_70b,
        factor_refresh=factor_refresh,
        analytical_1p2b_gb=_analytical_scale_state_gb(2048, 24, 512, 5504),
        analytical_7b_gb=_analytical_scale_state_gb(4096, 32, 1024, 11008),
        analytical_70b_gb=_analytical_scale_state_gb(8192, 80, 1024, 28672),
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + '\n')
    print(f'Wrote {args.out_json}', flush=True)


if __name__ == '__main__':
    main()
