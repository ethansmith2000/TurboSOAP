"""Production-cadence (refresh_freq=2) coupled SpikeFlat-KL sketch-transport & Ritz diagnostic probe.

Tracks exact FP32 shadow coupled covariances (C_L, C_R) alongside live 124M FineWeb-Edu
training (300 steps, seed 206, Factored-V, rank_cap=192) on representative attention and
MLP layers, comparing:
  - proj       (current Y (Q^T U) transport, diagonal readout)
  - proj+ritz  (current transport + full-subspace Rayleigh-Ritz rotation)
  - nystrom    (Cholesky-Nystrom SPD sketch transport, diagonal readout)
  - nystrom+ritz (Cholesky-Nystrom SPD sketch transport + full-subspace Rayleigh-Ritz)

Writes summary.json and README.md into --out-dir (zero .pt checkpoints).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import train_fineweb as tfw
from spikeflat_kl import (
    BF16,
    FP32,
    SpikeFlatKLShampoo,
    _apply_woodbury_left,
    _apply_woodbury_right,
)

TARGET_NAMES = (
    'blocks.0.attn.to_q.weight',
    'blocks.0.ff.up_proj.weight',
    'blocks.0.ff.proj_out.weight',
)


def _locate_targets(m_opt: SpikeFlatKLShampoo) -> dict[str, tuple[dict, int]]:
    out = {}
    for g in m_opt.param_groups:
        if g.get('precond_mode') != 'spikeflat':
            continue
        for idx, nm in enumerate(g.get('param_names', [])):
            if nm in TARGET_NAMES:
                out[nm] = (g, idx)
    missing = [n for n in TARGET_NAMES if n not in out]
    if missing:
        raise RuntimeError(f'Missing target parameters: {missing}')
    return out


def _score_factor(q_ext: torch.Tensor, y_ext: torch.Tensor, c_true: torch.Tensor, r: int, eps_rel: float) -> dict[str, float]:
    """Compute exact FP64 sketch error, non-SPD flag, Hadamard KL gap, and Woodbury KL fit."""
    d = c_true.shape[0]
    q_r, r_u = torch.linalg.qr(q_ext[:, :r].double(), mode='reduced')
    y_r = torch.linalg.solve_triangular(r_u, y_ext[:, :r].double(), upper=True, left=False)
    c64 = c_true.double()
    exact = c64 @ q_r
    b_true = q_r.T @ exact
    b_true = 0.5 * (b_true + b_true.T)
    b_est = q_r.T @ y_r
    b_est = 0.5 * (b_est + b_est.T)

    rel_err = float((y_r - exact).norm() / exact.norm().clamp_min(1e-30))
    min_eig_est = float(torch.linalg.eigvalsh(b_est)[0])
    non_spd = 1.0 if min_eig_est <= 0.0 else 0.0

    # Hadamard within-subspace misalignment penalty on true projected covariance B_true:
    # 0.5 * (sum log B_true_ii - log det B_true) >= 0 (regularized gently by relative ridge for strict PD).
    trace = float(c64.diagonal().sum().clamp_min(1e-30))
    ridge = eps_rel * trace / float(d) + 1e-12
    b_reg = b_true + ridge * torch.eye(r, device=b_true.device, dtype=torch.float64)
    sign_det, logdet = torch.linalg.slogdet(b_reg)
    hadamard_kl = float(0.5 * (b_reg.diagonal().clamp_min(1e-30).log().sum() - logdet)) if sign_det > 0 else float('nan')

    # Forward Gaussian KL (up to constant common to all fits of the same C_true) using SpikeFlat's diagonal readout
    diag_est = b_est.diagonal().clamp_min(0.0)
    tail_dim = max(1, d - r)
    tail = max(0.0, (trace - float(diag_est.sum())) / float(tail_dim))
    spikes = torch.maximum(diag_est, torch.full_like(diag_est, tail)) + ridge
    in_basis = b_true.diagonal()
    outside = max(0.0, trace - float(in_basis.sum()))
    kl_fit = float(
        0.5 * (
            (in_basis / spikes + spikes.log()).sum()
            + outside / (tail + ridge)
            + tail_dim * math.log(tail + ridge)
        )
    )
    # Exact optimal full-rank ridge-regularized reference KL (so KL_excess >= 0 is directly interpretable!)
    c_eigs = torch.linalg.eigvalsh(0.5 * (c64 + c64.T)).clamp_min(0.0) + ridge
    kl_opt_dense = float(0.5 * (d + c_eigs.log().sum()))
    return dict(
        rel_sketch_err=rel_err,
        non_spd=non_spd,
        hadamard_kl=hadamard_kl,
        woodbury_kl_excess=kl_fit - kl_opt_dense,
    )


def run_variant(dev: torch.device, sketch_transport: str, use_ritz: bool, steps: int = 300) -> dict:
    t0 = time.monotonic()
    torch._dynamo.reset()
    torch._dynamo.config.recompile_limit = 64
    torch.manual_seed(206)
    torch.cuda.manual_seed_all(206)
    cfg = dict(tfw.MODEL_PRESETS['124m'])
    raw = tfw.ModernGPT(**cfg, vocab_size=50257, max_seq_len=1024, tie_embeddings=True).to(dev)

    argv = [
        '--model-preset', '124m', '--out-dir', '/tmp/probe_unused', '--run-name', 'probe',
        '--seed', '206', '--optimizer', 'spikeflat_kl', '--matrix-lr', '2.4e-3', '--aux-lr', '1.0e-3',
        '--weight-decay', '0.10', '--beta1', '0.95', '--beta2', '0.95', '--shampoo-beta', '0.95',
        '--sf-sandwich-mode', 'factored', '--sf-rank-frac', '0.25', '--sf-rank-cap', '192',
        '--sf-wide-rank-cap', '0', '--sf-oversample', '32', '--sf-refresh-freq', '2',
        '--sf-sketch-transport', sketch_transport,
        ('--sf-use-ritz' if use_ritz else '--no-sf-use-ritz'),
        '--compile-opt', '--compile-model', '--no-save-ckpt',
    ]
    args = tfw.build_parser().parse_args(argv)
    opt = tfw.build_optimizer(raw, args)
    m_opt: SpikeFlatKLShampoo = opt.matrix
    fwd = torch.compile(raw, dynamic=False, fullgraph=True)
    loss_fn = torch.compile(tfw.ce_loss, fullgraph=True, dynamic=False, options={'emulate_precision_casts': True})

    train_ds = tfw.FineWebMemmap(tfw.DEFAULT_DATA_DIR / 'train.bin', 1024, shuffle_seed=206 * 1009 + 7)
    targets = _locate_targets(m_opt)
    shadow: dict[str, dict[str, torch.Tensor]] = {}

    global_batch, microbatch = 128, 16
    grad_accum = global_batch // microbatch
    cb = 0.95
    beta2 = 0.95
    eps = 1e-8
    eps_rel = 1e-3

    metrics_by_factor: dict[str, list[dict[str, float]]] = {}
    final_loss = 0.0

    for step in range(1, steps + 1):
        mult = tfw.lr_multiplier(step, horizon=16800, warmup=200, schedule='cosine', min_ratio=0.1, decay_frac=0.15)
        for g in opt.param_groups:
            g['lr'] = g['peak_lr'] * mult

        raw.zero_grad(set_to_none=True)
        g_start = (step - 1) * global_batch
        tokens = torch.from_numpy(train_ds.get_batch(g_start, global_batch)).to(dev, non_blocking=True)
        loss_acc = 0.0
        for mb in tokens.split(microbatch):
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.autocast('cuda', dtype=BF16):
                loss = loss_fn(fwd(mb[:, :-1]), mb[:, 1:]) / float(grad_accum)
            loss.backward()
            loss_acc += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(raw.parameters(), 1.0, foreach=True)
        final_loss = loss_acc

        # Pre-step: compute exact shadow coupled covariance update matching SpikeFlatKLShampoo
        age = step - 1
        do_ref = (age > 0) and ((age % m_opt.refresh_freq == 0) or (age <= m_opt.warmup_refresh_steps))
        with torch.no_grad():
            for nm, (grp, idx) in targets.items():
                p = grp['params'][idx]
                p0 = grp['params'][0]
                gf = p.grad.float()
                m_d, n_d = gf.shape
                if age == 0:
                    bc2_0 = 1.0 - cb
                    gf_sq = gf.square()
                    vr0 = gf_sq.mean(dim=-1, keepdim=True)
                    vc0 = gf_sq.mean(dim=-2, keepdim=True)
                    v_hat0 = (vr0 * vc0) / vr0.mean(dim=-2, keepdim=True).clamp_min(1e-30)
                    gt = (gf / (v_hat0.sqrt().add_(eps))).to(BF16)
                    cl = bc2_0 * (0.5 * torch.eye(m_d, device=dev, dtype=FP32) + 0.5 * (gt.float() @ gt.float().T) / float(n_d))
                    cr = bc2_0 * (0.5 * torch.eye(n_d, device=dev, dtype=FP32) + 0.5 * (gt.float().T @ gt.float()) / float(m_d))
                    shadow[nm] = dict(cl=cl, cr=cr)
                else:
                    s = m_opt.state[p0]
                    r_l, _ = m_opt._rank(m_d)
                    r_r, _ = m_opt._rank(n_d)
                    gf_sq = gf.square()
                    vrf = beta2 * s['vr'][idx] + (1.0 - beta2) * gf_sq.mean(dim=-1)
                    vcf = beta2 * s['vc'][idx] + (1.0 - beta2) * gf_sq.mean(dim=-2)
                    bc2_inv = 1.0 / (1.0 - beta2 ** age)
                    vr_hat = vrf * bc2_inv
                    vc_hat = vcf * bc2_inv
                    v_mean = vr_hat.mean().clamp_min(1e-30)
                    sr = (vr_hat / v_mean).sqrt().unsqueeze(-1)
                    sc = vc_hat.sqrt().unsqueeze(-2)
                    v_inv = (sr * sc + eps).reciprocal()
                    gt = (gf * v_inv).to(BF16).unsqueeze(0)
                    ql = s['ql_ext'][idx:idx + 1, :, :r_l].contiguous()
                    qr = s['qr_ext'][idx:idx + 1, :, :r_r].contiguous()
                    gpr = _apply_woodbury_right(gt, qr, s['d_r'][idx:idx + 1], s['tau_r'][idx:idx + 1], BF16)[0].float()
                    plg = _apply_woodbury_left(gt, ql, s['d_l'][idx:idx + 1], s['tau_l'][idx:idx + 1], BF16)[0].float()
                    shadow[nm]['cl'].mul_(cb).add_(gpr @ gpr.T, alpha=(1.0 - cb) / float(n_d))
                    shadow[nm]['cr'].mul_(cb).add_(plg.T @ plg, alpha=(1.0 - cb) / float(m_d))
                    if do_ref:
                        # Apply identical gamma gauge balance using post-ordinary scalar trace
                        tr_l_now = cb * s['tr_l'][idx] + ((1.0 - cb) / float(n_d)) * gpr.square().sum()
                        tr_r_now = cb * s['tr_r'][idx] + ((1.0 - cb) / float(m_d)) * plg.square().sum()
                        gamma = ((tr_l_now / float(m_d)).clamp_min(1e-24) / (tr_r_now / float(n_d)).clamp_min(1e-24)).sqrt()
                        shadow[nm]['cl'].div_(gamma)
                        shadow[nm]['cr'].mul_(gamma)

        opt.step()

        if do_ref and step >= 20:
            with torch.no_grad():
                for nm, (grp, idx) in targets.items():
                    p0 = grp['params'][0]
                    s = m_opt.state[p0]
                    m_d, n_d = grp['chunk_shape']
                    r_l, _ = m_opt._rank(m_d)
                    r_r, _ = m_opt._rank(n_d)
                    for side, qk, yk, ck, r_s in (
                        ('L', 'ql_ext', 'yl', 'cl', r_l),
                        ('R', 'qr_ext', 'yr', 'cr', r_r),
                    ):
                        fkey = f'{nm}:{side}'
                        res = _score_factor(s[qk][idx], s[yk][idx], shadow[nm][ck], r=r_s, eps_rel=eps_rel)
                        metrics_by_factor.setdefault(fkey, []).append(res)

    all_rows = [row for rows in metrics_by_factor.values() for row in rows]
    n_obs = len(all_rows)
    agg = dict(
        sketch_transport=sketch_transport,
        use_ritz=use_ritz,
        steps=steps,
        n_factor_snapshots=n_obs,
        final_train_loss=round(final_loss, 4),
        refresh_fallbacks=int(m_opt.refresh_fallbacks),
        mean_rel_sketch_err=round(sum(r['rel_sketch_err'] for r in all_rows) / n_obs, 6),
        non_spd_count=int(sum(r['non_spd'] for r in all_rows)),
        mean_hadamard_kl=round(sum(r['hadamard_kl'] for r in all_rows) / n_obs, 4),
        mean_woodbury_kl_excess=round(sum(r['woodbury_kl_excess'] for r in all_rows) / n_obs, 4),
        per_factor={
            fk: dict(
                n=len(rows),
                mean_rel_sketch_err=round(sum(r['rel_sketch_err'] for r in rows) / len(rows), 6),
                non_spd_count=int(sum(r['non_spd'] for r in rows)),
                mean_hadamard_kl=round(sum(r['hadamard_kl'] for r in rows) / len(rows), 4),
                mean_woodbury_kl_excess=round(sum(r['woodbury_kl_excess'] for r in rows) / len(rows), 4),
            )
            for fk, rows in metrics_by_factor.items()
        },
        wall_s=round(time.monotonic() - t0, 1),
    )
    del raw, fwd, opt, m_opt, shadow
    torch.cuda.empty_cache()
    return agg


def _write_merged(out_dir: Path, results: dict, steps: int):
    variants = ['proj', 'proj_ritz', 'nystrom', 'nystrom_ritz']
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'summary.json').write_text(json.dumps(results, indent=2) + '\n')

    lines = [
        '# Production-Cadence Coupled SpikeFlat-KL Sketch-Transport Probe (2026-12-13)',
        '',
        f'Live 124M FineWeb-Edu training ({steps} steps, seed 206, `refresh_freq=2`, `rank_cap=192`, `Factored-V`),',
        'tracking exact FP32 shadow coupled covariances on `blocks.0.{attn.to_q, ff.up_proj, ff.proj_out}` (6 factors).',
        '',
        '| Variant | Mean rel. sketch err | Non-SPD | Mean Hadamard KL | Mean Woodbury KL excess | Train loss (step 300) |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for key in variants:
        r = results[key]
        lines.append(
            f'| `{key}` | {r["mean_rel_sketch_err"]:.3%} | {r["non_spd_count"]}/{r["n_factor_snapshots"]} '
            f'| {r["mean_hadamard_kl"]:.4f} | {r["mean_woodbury_kl_excess"]:.4f} | {r["final_train_loss"]:.4f} |'
        )
    (out_dir / 'README.md').write_text('\n'.join(lines) + '\n')
    print(f'Wrote {out_dir / "summary.json"} and README.md', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--steps', type=int, default=300)
    ap.add_argument('--only-variant', choices=('all', 'proj', 'proj_ritz', 'nystrom', 'nystrom_ritz'), default='all')
    ap.add_argument('--merge-only', action='store_true')
    args = ap.parse_args()

    variants = [
        ('proj', 'proj', False),
        ('proj_ritz', 'proj', True),
        ('nystrom', 'nystrom', False),
        ('nystrom_ritz', 'nystrom', True),
    ]
    if args.merge_only:
        results = {}
        for key, _, _ in variants:
            p = args.out_dir / f'part_{key}.json'
            results[key] = json.loads(p.read_text())
        _write_merged(args.out_dir, results, args.steps)
        for key, _, _ in variants:
            (args.out_dir / f'part_{key}.json').unlink(missing_ok=True)
        return

    torch._dynamo.config.recompile_limit = 64
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('high')
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    dev = torch.device('cuda:0')
    torch.cuda.set_device(dev)

    if args.only_variant != 'all':
        key, tr_mode, ritz = next(v for v in variants if v[0] == args.only_variant)
        res = run_variant(dev, tr_mode, ritz, steps=args.steps)
        print(
            f'[{key:12s}] err={res["mean_rel_sketch_err"]:.4%} nonSPD={res["non_spd_count"]:3d}/{res["n_factor_snapshots"]} '
            f'hadamard_kl={res["mean_hadamard_kl"]:.4f} woodbury_kl_excess={res["mean_woodbury_kl_excess"]:.4f} '
            f'loss={res["final_train_loss"]:.4f} wall={res["wall_s"]:.1f}s',
            flush=True,
        )
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / f'part_{key}.json').write_text(json.dumps(res, indent=2) + '\n')
        return

    results = {}
    for key, tr_mode, ritz in variants:
        res = run_variant(dev, tr_mode, ritz, steps=args.steps)
        results[key] = res
        print(
            f'[{key:12s}] err={res["mean_rel_sketch_err"]:.4%} nonSPD={res["non_spd_count"]:3d}/{res["n_factor_snapshots"]} '
            f'hadamard_kl={res["mean_hadamard_kl"]:.4f} woodbury_kl_excess={res["mean_woodbury_kl_excess"]:.4f} '
            f'loss={res["final_train_loss"]:.4f} wall={res["wall_s"]:.1f}s',
            flush=True,
        )
    _write_merged(args.out_dir, results, args.steps)


if __name__ == '__main__':
    main()
