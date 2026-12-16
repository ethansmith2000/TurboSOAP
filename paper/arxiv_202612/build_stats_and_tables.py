#!/usr/bin/env python3
"""Deterministic statistical audit, optimizer-state accounting, and LaTeX table generator.

Every number written to ``stats_manifest.json`` and ``sections/*_generated.tex`` is derived
from archived report artifacts under ``/workspace/TurboSOAP/reports``:

* Held-out / dev cross-entropies and moving-block bootstrap SEs from per-window ``*_docs.npz``.
* Unloaded 1-GPU timings and 1.2B/7B/70B scaled timings from
  ``systems_bench_steady_20261212/systems_summary.json``.
* Optimizer-state element counts (precision-independent, ``x P_mat``) and bytes per matrix
  parameter (``B/p``) from exact per-buffer allocation rules of each optimizer class, evaluated
  on the 2D weight shapes of ``train_fineweb.MODEL_PRESETS``. Every analytical byte total is
  hard-asserted against the measured ``matrix_state_mb`` (training runs and systems benchmark)
  and the benchmark's own analytical GiB tables (tolerance 0.5%).
"""

from __future__ import annotations

import ast
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path('/workspace/TurboSOAP')
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spikeflat_kl import _compute_rank  # noqa: E402  (pure-Python rank rule, CPU only)

REPORTS = ROOT / 'reports'
OUT_DIR = ROOT / 'paper' / 'arxiv_202612'
MANIFEST_PATH = OUT_DIR / 'stats_manifest.json'
SEC_DIR = OUT_DIR / 'sections'
LEGACY_TABLES_TEX_PATH = SEC_DIR / 'tables_generated.tex'

MIB = 1024.0 ** 2
GIB = 1024.0 ** 3
REL_TOL = 5e-3  # 0.5% analytical-vs-measured agreement required

STEPS_124M = 16_800
STEPS_417M = 32_000


# =============================================================================
# 1. Statistics helpers
# =============================================================================
def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def mbb_se(arr: np.ndarray, block_size: int = 32, n_boot: int = 2000, seed: int = 20261208) -> float:
    """Moving-block bootstrap standard error of the sample mean."""
    x = np.asarray(arr, dtype=np.float64)
    n = x.shape[0]
    b = min(block_size, n)
    n_starts = max(1, n - b + 1)
    k_blocks = math.ceil(n / b)
    rng = np.random.default_rng(seed)
    windows = np.lib.stride_tricks.sliding_window_view(x, b)
    starts = rng.integers(0, n_starts, size=(n_boot, k_blocks))
    sampled = windows[starts].reshape(n_boot, k_blocks * b)[:, :n]
    means = sampled.mean(axis=1)
    return float(np.std(means, ddof=1))


def load_run_sealed(run_dir: Path, run_name: str) -> dict[str, Any]:
    s_path = run_dir / f'{run_name}_summary.json'
    e_path = run_dir / f'{run_name}_sealed_test_eval.json'
    d_path = run_dir / f'{run_name}_sealed_test_docs.npz'
    if not (s_path.exists() and e_path.exists() and d_path.exists()):
        return {'missing': True, 'run_name': run_name}
    s = load_json(s_path)
    e = load_json(e_path)
    docs = np.load(d_path)['ce'].astype(np.float64)
    assert len(docs) == int(e['n_windows']), f'Window mismatch in {run_name}'
    return {
        'missing': False,
        'run_name': run_name,
        'seed': int(s['seed']),
        'lr': float(s['matrix_lr']),
        'aux_lr': float(s['aux_lr']),
        'warmup_steps': int(s.get('warmup_steps', 0)),
        'steps': int(s['steps']),
        'tokens_total': int(s['tokens_total']),
        'world_size': int(s.get('world_size', 1)),
        'final_dev_ce': float(s['final_dev_ce']),
        'fq_dev_ce': float(s['final_quarter_dev_ce']),
        'sealed_ce': float(e['ce']),
        'sealed_ppl': float(e['ppl']),
        'sealed_se': mbb_se(docs),
        'opt_ms': float(s['steady_opt_ms']),
        'step_ms': float(s['steady_step_ms']),
        'mat_mb': float(s['matrix_state_mb']),
        'aux_mb': float(s['aux_state_mb']),
        'peak_mem_gib': float(s['peak_mem_gib']),
        'graph_breaks': int(s['graph_breaks']),
        'fallbacks': s['fallbacks'],
        'validations': s['validations'],
        'docs': docs,
    }


def load_run_dev(run_dir: Path, run_name: str) -> dict[str, Any]:
    s = load_json(run_dir / f'{run_name}_summary.json')
    z = np.load(run_dir / f'{run_name}_dev_docs.npz')
    docs = z[str(s['steps'])].astype(np.float64)
    return {
        'run_name': run_name,
        'seed': int(s['seed']),
        'lr': float(s['matrix_lr']),
        'steps': int(s['steps']),
        'world_size': int(s.get('world_size', 1)),
        'final_dev_ce': float(s['final_dev_ce']),
        'fq_dev_ce': float(s['final_quarter_dev_ce']),
        'dev_se': mbb_se(docs),
        'opt_ms': float(s['steady_opt_ms']),
        'step_ms': float(s['steady_step_ms']),
        'mat_mb': float(s['matrix_state_mb']),
        'peak_mem_gib': float(s['peak_mem_gib']),
        'graph_breaks': int(s['graph_breaks']),
        'fallbacks': s['fallbacks'],
        'validations': s['validations'],
        'docs': docs,
    }


def steps_to_target(validations: list[dict[str, Any]], target: float) -> tuple[float | None, list[int] | None]:
    """First training step at which dev CE <= target, linearly interpolated on the evaluation grid."""
    st = [float(v['step']) for v in validations]
    ce = [float(v['ce']) for v in validations]
    for i in range(1, len(st)):
        if ce[i] <= target < ce[i - 1]:
            f = (ce[i - 1] - target) / (ce[i - 1] - ce[i])
            return st[i - 1] + f * (st[i] - st[i - 1]), [int(st[i - 1]), int(st[i])]
    return None, None


def reach_adamw(runs: list[dict[str, Any]], adamw_by_seed: dict[int, dict[str, Any]], total_steps: int) -> dict[str, Any]:
    """Per-seed step at which an arm's dev curve first reaches the same seed's final AdamW dev CE."""
    steps, brackets = [], []
    for r in runs:
        target = float(adamw_by_seed[r['seed']]['validations'][-1]['ce'])
        x, br = steps_to_target(r['validations'], target)
        assert x is not None, f"{r['run_name']} never reaches AdamW final dev CE"
        steps.append(x)
        brackets.append(br)
    return {
        'definition': 'first step at which dev CE <= same-seed AdamW final dev CE (linear interpolation on the eval grid)',
        'steps_by_seed': steps,
        'eval_brackets_by_seed': brackets,
        'frac_steps_mean': float(np.mean(steps)) / total_steps,
    }


def aggregate_seeds(runs: list[dict[str, Any]], ref_by_seed: dict[int, dict[str, Any]] | None = None) -> dict[str, Any]:
    valid = [r for r in runs if not r.get('missing', False)]
    if not valid:
        return {'pending': True, 'n_seeds': 0}
    sealed = np.array([r['sealed_ce'] for r in valid], dtype=np.float64)
    dev = np.array([r['final_dev_ce'] for r in valid], dtype=np.float64)
    fq = np.array([r['fq_dev_ce'] for r in valid], dtype=np.float64)
    opt_ms = np.array([r['opt_ms'] for r in valid], dtype=np.float64)
    step_ms = np.array([r['step_ms'] for r in valid], dtype=np.float64)
    docs_mean = np.stack([r['docs'] for r in valid], axis=0).mean(axis=0)
    out: dict[str, Any] = {
        'pending': False,
        'n_seeds': len(valid),
        'seeds': [r['seed'] for r in valid],
        'lr': valid[0]['lr'],
        'world_sizes': sorted({r['world_size'] for r in valid}),
        'sealed_mean': float(sealed.mean()),
        'sealed_sd': float(sealed.std(ddof=1)) if len(valid) > 1 else None,
        'sealed_eval_se': mbb_se(docs_mean),
        'sealed_ppl': math.exp(float(sealed.mean())),
        'dev_mean': float(dev.mean()),
        'dev_sd': float(dev.std(ddof=1)) if len(valid) > 1 else None,
        'fq_mean': float(fq.mean()),
        'fq_sd': float(fq.std(ddof=1)) if len(valid) > 1 else None,
        'opt_ms_mean': float(opt_ms.mean()),
        'step_ms_mean': float(step_ms.mean()),
        'mat_mb': float(valid[0]['mat_mb']),
        'aux_mb': float(valid[0]['aux_mb']),
        'peak_mem_gib': float(max(r['peak_mem_gib'] for r in valid)),
        'fb_qr_total': int(sum(r['fallbacks'].get('qr', 0) for r in valid)),
        'fb_proc_total': int(sum(r['fallbacks'].get('proc', 0) for r in valid)),
        'fb_ref_total': int(sum(r['fallbacks'].get('refresh', 0) for r in valid)),
        'graph_breaks_total': int(sum(r['graph_breaks'] for r in valid)),
        'per_seed': [{k: v for k, v in r.items() if k not in ('docs', 'validations')} for r in valid],
    }
    if ref_by_seed is not None:
        matched = [r for r in valid if r['seed'] in ref_by_seed and not ref_by_seed[r['seed']].get('missing', False)]
        if matched:
            deltas = np.array([r['sealed_ce'] - ref_by_seed[r['seed']]['sealed_ce'] for r in matched], dtype=np.float64)
            delta_docs = np.stack([r['docs'] - ref_by_seed[r['seed']]['docs'] for r in matched], axis=0).mean(axis=0)
            out['paired_delta'] = {
                'n_pairs': len(matched),
                'mean': float(deltas.mean()),
                'sd': float(deltas.std(ddof=1)) if len(matched) > 1 else None,
                'eval_se': mbb_se(delta_docs),
            }
    return out


# =============================================================================
# 2. Exact optimizer-state accounting (elements and bytes per matrix parameter)
# =============================================================================
def _load_model_presets() -> dict[str, dict[str, int]]:
    """Parse ``MODEL_PRESETS`` from train_fineweb.py without importing the trainer."""
    src = (ROOT / 'train_fineweb.py').read_text()
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, 'id', None) == 'MODEL_PRESETS' for t in node.targets):
            out = {}
            for k_node, v_node in zip(node.value.keys, node.value.values):
                assert isinstance(v_node, ast.Call) and v_node.func.id == 'dict'
                out[ast.literal_eval(k_node)] = {kw.arg: ast.literal_eval(kw.value) for kw in v_node.keywords}
            return out
    raise RuntimeError('MODEL_PRESETS not found in train_fineweb.py')


_PRESETS = _load_model_presets()
ARCH: dict[str, dict[str, int]] = {
    '124m': _PRESETS['124m'],
    '417m': _PRESETS['417m'],
    '1.2b_gqa': _PRESETS['1.2b_gqa'],
    '915m_wide4k': _PRESETS['915m_wide4k'],
    # 7B / 70B GQA layer shapes exactly as passed to _bench_layer_scaled in bench_paper_systems.py
    '7b_gqa': dict(dim=4096, depth=32, heads=32, kv_heads=8, ff_dim=11008),
    '70b_gqa': dict(dim=8192, depth=80, heads=64, kv_heads=8, ff_dim=28672),
}
assert ARCH['915m_wide4k'] == dict(dim=4096, depth=4, heads=32, kv_heads=8, ff_dim=11008)


def layer_shapes(arch: dict[str, int]) -> list[tuple[str, int, int]]:
    """2D weight shapes (out, in) of one ModernBlock: unfused GQA attention + SwiGLU MLP."""
    d, f = arch['dim'], arch['ff_dim']
    kv = (d // arch['heads']) * arch['kv_heads']
    return [
        ('to_q', d, d), ('to_k', kv, d), ('to_v', kv, d), ('to_out', d, d),
        ('up', f, d), ('gate', f, d), ('down', d, f),
    ]


def p_mat(arch: dict[str, int]) -> int:
    return arch['depth'] * sum(m * n for _, m, n in layer_shapes(arch))


def _matrix_state(kind: str, m: int, n: int, d_model: int, cfg: dict[str, Any]) -> tuple[int, int]:
    """Return (elements, bytes) of the matrix-optimizer state for one (m, n) weight."""
    mn = m * n
    if kind == 'adamw':
        return 2 * mn, 8 * mn
    if kind == 'adamw_bf16':
        return 2 * mn, 4 * mn
    if kind == 'muon':
        return mn, 2 * mn
    if kind == 'factored_v_id':
        return mn + (m + n), 2 * mn + 4 * (m + n)
    if kind == 'dense_soap':
        e = 2 * mn + 2 * m * m + 2 * n * n
        return e, 4 * e
    if kind in ('turbo', 'proc', 'shampoo', 'shampoo_kl', 'shampoo_kl_factored'):
        cap = cfg['cap']
        sq = (m * m if m <= cap else 0) + (n * n if n <= cap else 0)
        assert sq > 0, 'every benchmarked shape keeps at least one preconditioned side'
        if kind == 'shampoo':
            return 2 * mn + 3 * sq, 4 * mn + 8 * sq
        if kind == 'shampoo_kl':
            return mn + 3 * sq, 2 * mn + 8 * sq
        if kind == 'shampoo_kl_factored':
            return mn + (m + n) + 3 * sq, 2 * mn + 4 * (m + n) + 8 * sq
        return 2 * mn + 2 * sq, 4 * mn + 6 * sq
    if kind == 'coreres':
        cap, r_large = cfg['cap'], cfg['r']
        if m <= cap and n <= cap:
            sq = m * m + n * n
            return 2 * mn + 2 * sq, 4 * mn + 6 * sq
        w, s = (m, n) if m > cap else (n, m)
        r = min(r_large, max(8, w // 2))
        ext = min(w, r + 32)
        e = 2 * w * s + 2 * r * s + 2 * s * s + 2 * w * ext
        b = 4 * w * s + 4 * r * s + 6 * s * s + 6 * w * ext
        return e, b
    if kind == 'coreres_both':
        r_large = cfg['r']
        eff_small = (2 * r_large) if cfg.get('small_dim', 0) <= 0 else cfg['small_dim']
        sl_b = m > eff_small
        sr_b = n > eff_small
        if not sl_b and not sr_b:
            sq = m * m + n * n
            return 2 * mn + 2 * sq, 4 * mn + 6 * sq
        if sl_b and sr_b:
            rl = min(r_large, max(8, m // 2))
            rr = min(r_large, max(8, n // 2))
            el = min(m, rl + 32)
            er = min(n, rr + 32)
            e = 2 * mn + 2 * rl * rr + 2 * (m * el + n * er)
            b = 4 * mn + 4 * rl * rr + 6 * (m * el + n * er)
            return e, b
        w, s = (m, n) if sl_b else (n, m)
        rw = min(r_large, max(8, w // 2))
        ew = min(w, rw + 32)
        e = 2 * w * s + 2 * rw * s + 2 * s * s + 2 * w * ew
        b = 4 * w * s + 4 * rw * s + 6 * s * s + 6 * w * ew
        return e, b
    if kind == 'sf':
        mode = cfg.get('mode', 'dense' if cfg.get('sandwich') else 'none')
        rf, rc, wc = cfg['rank_frac'], cfg['rank_cap'], cfg['wide_cap']

        def rank(dim: int) -> tuple[int, int]:
            cap = wc if (wc > 0 and dim > d_model) else rc
            return _compute_rank(dim, rf, cap, 32)

        r_l, s_l = rank(m)
        r_r, s_r = rank(n)
        sk_e = 2 * (m * s_l + n * s_r) + (r_l + r_r + 4)
        sk_b = 6 * (m * s_l + n * s_r) + 4 * (r_l + r_r + 4)
        if mode == 'dense':
            return 2 * mn + sk_e, 4 * mn + sk_b
        if mode == 'factored':
            return mn + (m + n) + sk_e, 2 * mn + 4 * (m + n) + sk_b
        if mode == 'none':
            return mn + sk_e, 2 * mn + sk_b
        raise ValueError(mode)
    raise ValueError(kind)


def state_accounting(arch_key: str, spec: tuple[str, dict[str, Any]]) -> dict[str, Any]:
    kind, cfg = spec
    arch = ARCH[arch_key]
    elems = bytes_ = 0
    for _, m, n in layer_shapes(arch):
        e, b = _matrix_state(kind, m, n, arch['dim'], cfg)
        elems += e
        bytes_ += b
    elems *= arch['depth']
    bytes_ *= arch['depth']
    pm = p_mat(arch)
    return {
        'kind': kind,
        'config': cfg,
        'p_mat': pm,
        'state_elems': int(elems),
        'state_bytes': int(bytes_),
        'state_elem_ratio': elems / pm,
        'bytes_per_param': bytes_ / pm,
        'mib_analytic': bytes_ / MIB,
        'gib_analytic': bytes_ / GIB,
    }


def check_measured(acc: dict[str, Any], measured_mib: float, where: str) -> dict[str, Any]:
    rel = (acc['mib_analytic'] - measured_mib) / measured_mib
    assert abs(rel) < REL_TOL, f'{where}: analytic {acc["mib_analytic"]:.3f} MiB vs measured {measured_mib:.3f} MiB ({100 * rel:+.3f}%)'
    out = dict(acc)
    out['mib_measured'] = float(measured_mib)
    out['rel_err_vs_measured'] = float(rel)
    return out


# State specifications per arm (configs mirror the training/benchmark CLI flags).
S_ADAMW = ('adamw', {})
S_ADAMW_BF16 = ('adamw_bf16', {})
S_MUON = ('muon', {})
S_FACTORED_V_ID = ('factored_v_id', {})
S_DENSE = ('dense_soap', {})
S_SHAMPOO_KL = ('shampoo_kl', {'cap': 10_000})
S_SHAMPOO_KL_1S = ('shampoo_kl', {'cap': 1536})
S_SHAMPOO_KL_FV = ('shampoo_kl_factored', {'cap': 10_000})


def S_TURBO(cap: int) -> tuple[str, dict[str, Any]]:
    return ('turbo', {'cap': cap})


def S_PROC(cap: int) -> tuple[str, dict[str, Any]]:
    return ('proc', {'cap': cap})


def S_CORERES(cap: int, r: int) -> tuple[str, dict[str, Any]]:
    return ('coreres', {'cap': cap, 'r': r})


def S_CORERES_BOTH(r: int, small_dim: int = 0) -> tuple[str, dict[str, Any]]:
    return ('coreres_both', {'r': r, 'small_dim': small_dim})


def S_SF(rank_frac: float, rank_cap: int, wide_cap: int, mode: str | bool) -> tuple[str, dict[str, Any]]:
    if isinstance(mode, bool):
        mode = 'dense' if mode else 'none'
    return ('sf', {'rank_frac': rank_frac, 'rank_cap': rank_cap, 'wide_cap': wide_cap, 'mode': mode})


# Main 124M table arms (all uniform warmup=200, uniform single-cap SpikeFlat-KL)
STATE_124M = {
    'adamw': S_ADAMW,
    'muon': S_MUON,
    'regular_soap': S_DENSE,
    'turbosoap_1side': S_TURBO(768),
    'shampoo': ('shampoo', {'cap': 1536}),
    'shampoo_kl': S_SHAMPOO_KL,
    'shampoo_kl_1side': ('shampoo_kl', {'cap': 768}),
    'sf_factored_r384': S_SF(0.5, 384, 0, 'factored'),
    'sf_factored_r192': S_SF(0.25, 192, 0, 'factored'),
}
# Archived / historical 124M arms (appendix ledger only: w=256, Zero-V, or warmup=400)
STATE_124M_ARCHIVED = {
    'sf_r192_sand': S_SF(0.25, 192, 256, 'dense'),
    'sf_r384_zeroV': S_SF(0.5, 384, 384, 'none'),
    'shampoo_kl_w400': S_SHAMPOO_KL,
    'sf_factored_r192_w400': S_SF(0.25, 192, 0, 'factored'),
}
# Main 417M table arms (all warmup=500, n=2 seeds, uniform single-cap SpikeFlat-KL)
STATE_417M = {
    'adamw': S_ADAMW,
    'regular_soap': S_DENSE,
    'regular_soap_lr2.5e-3': S_DENSE,
    'turbosoap_1side': S_TURBO(1536),
    'procrustes_1side_pe8': S_PROC(1536),
    'subspace_l_r384': S_CORERES(1536, 384),
    'shampoo_kl_lr0.9e-3': S_SHAMPOO_KL,
    'shampoo_kl_lr1.3e-3': S_SHAMPOO_KL,
    'shampoo_kl': S_SHAMPOO_KL,
    'shampoo_kl_lr2.5e-3': S_SHAMPOO_KL,
    'shampoo_kl_1side_lr1.3e-3': S_SHAMPOO_KL_1S,
    'shampoo_kl_1side': S_SHAMPOO_KL_1S,
    'shampoo_kl_1side_lr2.5e-3': S_SHAMPOO_KL_1S,
    'sf_factored_r384': S_SF(0.25, 384, 0, 'factored'),
    'sf_factored_r256': S_SF(0.25, 256, 0, 'factored'),
}
# Archived / historical 417M arms (appendix ledger only: dual-cap w=256 Dense-V)
STATE_417M_ARCHIVED = {
    'sf_r384_w256_sand': S_SF(0.25, 384, 256, 'dense'),
    'sf_r768_w256_sand': S_SF(0.5, 768, 256, 'dense'),
}
STATE_LADDER = {
    'rung0_reg_fp32_perm': S_DENSE,
    'rung1_reg_fp32_ov': S_DENSE,
    'rung2_bf16mvq_hh10_ov': S_TURBO(10_000),
    'rung3_turbosoap_2side': S_TURBO(10_000),
    'rung4_turbosoap_1side': S_TURBO(1536),
    'ctrl_rung3_2side_lr2.8e-3': S_TURBO(10_000),
    'alt_subspace_l_r384': S_CORERES(1536, 384),
    'alt_procrustes_2side_p10q50_vsum_fixed': S_PROC(10_000),
    'alt_procrustes_2side_p10q50_exp25': S_PROC(10_000),
}
STATE_ALGO_4K = {
    'shampoo_2side_kl': S_SHAMPOO_KL,
    'shampoo_2side_kl_factoredV_lr2.0e-3': S_SHAMPOO_KL_FV,
    'shampoo_1side_kl_lr1.6e-3': S_SHAMPOO_KL_1S,
    'shampoo_1side_kl_lr2.0e-3': S_SHAMPOO_KL_1S,
    'shampoo_1side_kl_lr2.5e-3': S_SHAMPOO_KL_1S,
    'shampoo_2side_graft': ('shampoo', {'cap': 10_000}),
    'turbo_1side_tangent_ns1_f2': S_TURBO(1536),
    'turbo_1side_tangent_ns1_f10': S_TURBO(1536),
    'sf_factored_r384': S_SF(0.25, 384, 0, 'factored'),
    'sf_denseV_r256': S_SF(0.25, 256, 0, 'dense'),
    'sf_factored_r256': S_SF(0.25, 256, 0, 'factored'),
    'sf_zeroV_r256': S_SF(0.25, 256, 0, 'none'),
    'factored_v_id_lr4.5e-4': S_FACTORED_V_ID,
    'factored_v_id_lr8e-4': S_FACTORED_V_ID,
    'factored_v_id_lr1.4e-3': S_FACTORED_V_ID,
    'factored_v_id_lr2.0e-3': S_FACTORED_V_ID,
    'coreres_uniform_r384_lr8e-4': S_CORERES_BOTH(384, 0),
    'coreres_uniform_r384_lr1.2e-3': S_CORERES_BOTH(384, 0),
    'coreres_uniform_r384': S_CORERES_BOTH(384, 0),
    'coreres_uniform_r384_lr2.8e-3': S_CORERES_BOTH(384, 0),
    'coreres_uniform_r384_lr4.2e-3': S_CORERES_BOTH(384, 0),
    'procrustes_2side_pe8_p3': S_PROC(10_000),
    'procrustes_2side_pe8_fp32z1': S_PROC(10_000),
    'procrustes_2side_pe5_fp32z1': S_PROC(10_000),
    'sf_factored_r256_ritz': S_SF(0.25, 256, 0, 'factored'),
    'sf_factored_r256_nystrom': S_SF(0.25, 256, 0, 'factored'),
    'sf_factored_r256_nystrom_ritz': S_SF(0.25, 256, 0, 'factored'),
}
STATE_WIDE = {
    'wide4k_1side_bcgs2_q10': S_TURBO(4096),
    'wide4k_1side_proc_p10q50_vsum': S_PROC(4096),
    'wide4k_1side_proc_p10q50_exp25': S_PROC(4096),
    'wide4k_subspace_l_r512': S_CORERES(4096, 512),
}
# Systems benchmark arms (systems_bench_steady_20261212/systems_summary.json)
STATE_SYS_FULL = {
    '124m': {
        'adamw': S_ADAMW, 'muon': S_MUON, 'regular_soap': S_DENSE,
        'turbosoap_2side': S_TURBO(10_000), 'turbosoap_1side': S_TURBO(768),
        'subspace_both_r192': S_CORERES_BOTH(192, 0),
        'shampoo_1side_graft': ('shampoo', {'cap': 1536}), 'shampoo_2side_kl': S_SHAMPOO_KL,
        'shampoo_1side_kl': ('shampoo_kl', {'cap': 768}),
        'sf_factored_r192': S_SF(0.25, 192, 0, 'factored'),
        'sf_factored_r384': S_SF(0.5, 384, 0, 'factored'),
        'sf_r192_sand': S_SF(0.25, 192, 256, 'dense'),
        'sf_r384_zeroV': S_SF(0.5, 384, 384, 'none'),
    },
    '417m': {
        'adamw': S_ADAMW, 'muon': S_MUON, 'regular_soap': S_DENSE,
        'turbosoap_2side': S_TURBO(10_000), 'turbosoap_1side': S_TURBO(1536),
        'procrustes_1side_p10q50': S_PROC(1536), 'subspace_l_r384': S_CORERES(1536, 384),
        'subspace_both_r384': S_CORERES_BOTH(384, 0), 'procrustes_2side_p10q50': S_PROC(10_000),
        'shampoo_2side_kl': S_SHAMPOO_KL, 'shampoo_1side_kl': S_SHAMPOO_KL_1S,
        'sf_factored_r256': S_SF(0.25, 256, 0, 'factored'), 'sf_factored_r384': S_SF(0.25, 384, 0, 'factored'),
        'sf_r384_w256_sand': S_SF(0.25, 384, 256, 'dense'),
    },
    '1.2b_gqa': {
        'adamw': S_ADAMW, 'muon': S_MUON, 'turbosoap_1side': S_TURBO(2048),
        'procrustes_1side_p10q50': S_PROC(2048), 'subspace_both_r512': S_CORERES_BOTH(512, 0),
        'shampoo_1side_kl': ('shampoo_kl', {'cap': 2048}),
        'sf_factored_r512': S_SF(0.25, 512, 0, 'factored'),
        'sf_r512_w256_sand': S_SF(0.25, 512, 256, 'dense'),
    },
}


def scale_specs(arch_key: str) -> dict[str, tuple[str, dict[str, Any]]]:
    """Specs matching bench_paper_systems._analytical_scale_state_gb."""
    d = ARCH[arch_key]['dim']
    return {
        'adamw_fp32': S_ADAMW,
        'adamw_bf16': S_ADAMW_BF16,
        'muon_bf16': S_MUON,
        'regular_soap_fp32': S_DENSE,
        'turbosoap_2side': S_TURBO(10 ** 9),
        'turbosoap_1side': S_TURBO(d),
        'procrustes_1side_p10q50': S_PROC(d),
        'shampoo_1side_kl': ('shampoo_kl', {'cap': d}),
        'subspace_l_512': S_CORERES(d, 512),
        'subspace_both_512': S_CORERES_BOTH(512, 0),
        'sf_r512_w256_sand': S_SF(max(0.25, 512 / d), 512, 256, 'dense'),
        'sf_r1024_w256_sand': S_SF(max(0.25, 1024 / d), 1024, 256, 'dense'),
        'sf_factored_r512': S_SF(0.25, 512, 0, 'factored'),
        'sf_factored_r384': S_SF(0.25, 384, 0, 'factored'),
    }


SCALE_KEYS = {'1.2b': ('1.2b_gqa', 'analytical_1p2b_gb'), '7b': ('7b_gqa', 'analytical_7b_gb'), '70b': ('70b_gqa', 'analytical_70b_gb')}
SCALED_ARM_TO_KEY = {
    'adamw': 'adamw_fp32', 'muon': 'muon_bf16', 'turbosoap_1side': 'turbosoap_1side',
    'procrustes_1side_p10q50': 'procrustes_1side_p10q50', 'subspace_both_r512': 'subspace_both_512',
    'sf_factored_r512': 'sf_factored_r512', 'sf_r512_w256_sand': 'sf_r512_w256_sand',
    'shampoo_1side_kl': 'shampoo_1side_kl',
}


def build_memory_accounting(sys_d: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        'definition': (
            'state_elem_ratio = (# stored matrix-optimizer state scalars, any dtype) / P_mat; '
            'bytes_per_param = matrix-optimizer state bytes / P_mat; P_mat = # 2D (hidden) weight entries.'
        ),
        'p_mat': {k: p_mat(a) for k, a in ARCH.items()},
        'bf16_adamw_reference': {'state_elem_ratio': 2.0, 'bytes_per_param': 4.0},
        'systems_full_models': {},
        'scale': {},
    }
    for r in sys_d['full_models']:
        if r.get('status') == 'oom':
            continue
        acc = state_accounting(r['preset'], STATE_SYS_FULL[r['preset']][r['arm']])
        out['systems_full_models'][f"{r['preset']}/{r['arm']}"] = check_measured(
            acc, r['matrix_state_mb'], f"systems {r['preset']}/{r['arm']}")
        if r['arm'] == 'adamw':
            assert abs(r['matrix_state_mb'] * MIB / 8.0 - acc['p_mat']) < 1.0
    for scale, (arch_key, ana_key) in SCALE_KEYS.items():
        entries = {}
        for key, spec in scale_specs(arch_key).items():
            acc = state_accounting(arch_key, spec)
            ref_gib = sys_d[ana_key][key]
            rel = (acc['gib_analytic'] - ref_gib) / ref_gib
            assert abs(rel) < REL_TOL, f'{scale}/{key}: {acc["gib_analytic"]:.3f} vs bench analytical {ref_gib} GiB'
            acc['gib_bench_analytical'] = ref_gib
            entries[key] = acc
        out['scale'][scale] = entries
    for scale, lst in (('7b', sys_d['scaled_7b']), ('70b', sys_d['scaled_70b'])):
        for r in lst:
            if r.get('status') != 'ok':
                continue
            acc = out['scale'][scale][SCALED_ARM_TO_KEY[r['arm']]]
            rel = (acc['gib_analytic'] - r['matrix_state_gib']) / r['matrix_state_gib']
            assert abs(rel) < REL_TOL, f'{scale}/{r["arm"]}: {acc["gib_analytic"]:.3f} vs scaled {r["matrix_state_gib"]}'
    return out


# =============================================================================
# 3. Canonical unbranded method names (Symmetric Two-Track Nomenclature)
# =============================================================================
LABELS_124M = {
    'adamw': 'AdamW (FP32)',
    'muon': 'Muon',
    'regular_soap': '2-sided SOAP (FP32)',
    'turbosoap_1side': '1-sided SOAP',
    'shampoo': 'Grafted Shampoo (1-sided)',
    'shampoo_kl': 'Dense Coupled KL-Shampoo',
    'shampoo_kl_1side': '1-sided Coupled KL-Shampoo',
    'sf_factored_r384': r'SpikeFlat-KL (Fact.-$V, r=384$)',
    'sf_factored_r192': r'SpikeFlat-KL (Fact.-$V, r=192$)',
}
LABELS_124M_ARCHIVED = {
    'sf_r192_sand': r'SpikeFlat-KL (Dense-$V, r=192, w=256$)',
    'sf_r384_zeroV': r'SpikeFlat-KL (Zero-$V, r=384$)',
    'shampoo_kl_w400': r'Dense Coupled KL-Shampoo (warmup 400)',
    'sf_factored_r192_w400': r'SpikeFlat-KL (Fact.-$V, r=192$, warmup 400)',
}
LABELS_417M = {
    'adamw': 'AdamW (FP32)',
    'regular_soap': r'2-sided SOAP (FP32, $1.8\mathrm{e}{-3}$)',
    'regular_soap_lr2.5e-3': r'2-sided SOAP (FP32, $2.5\mathrm{e}{-3}$)',
    'turbosoap_1side': '1-sided SOAP',
    'procrustes_1side_pe8': '1-sided ProcrustesSOAP',
    'subspace_l_r384': r'CoreRes-SOAP (hybrid, $r=384$)',
    'shampoo_kl_lr0.9e-3': r'Dense Coupled KL-Shampoo ($0.9\mathrm{e}{-3}$)',
    'shampoo_kl_lr1.3e-3': r'Dense Coupled KL-Shampoo ($1.3\mathrm{e}{-3}$)',
    'shampoo_kl': r'Dense Coupled KL-Shampoo ($1.8\mathrm{e}{-3}$)',
    'shampoo_kl_lr2.5e-3': r'Dense Coupled KL-Shampoo ($2.5\mathrm{e}{-3}$)',
    'shampoo_kl_1side_lr1.3e-3': r'1-sided Coupled KL-Shampoo ($1.3\mathrm{e}{-3}$)',
    'shampoo_kl_1side': '1-sided Coupled KL-Shampoo',
    'shampoo_kl_1side_lr2.5e-3': r'1-sided Coupled KL-Shampoo ($2.5\mathrm{e}{-3}$)',
    'sf_factored_r384': r'SpikeFlat-KL (Fact.-$V, r=384$)',
    'sf_factored_r256': r'SpikeFlat-KL (Fact.-$V, r=256$)',
}
LABELS_417M_ARCHIVED = {
    'sf_r384_w256_sand': r'SpikeFlat-KL (Dense-$V, r=384, w=256$)',
    'sf_r768_w256_sand': r'SpikeFlat-KL (Dense-$V, r=768, w=256$)',
}
LABELS_LADDER = {
    'rung0_reg_fp32_perm': r'R0: 2-sided SOAP (FP32, perm.\ $V$)',
    'rung1_reg_fp32_ov': r'R1: + overlap $V$ transport',
    'rung2_bf16mvq_hh10_ov': r'R2: + BF16 $(M, V, Q)$, FP32 $C$',
    'rung3_turbosoap_2side': r'R3: + batched block orthogonalization',
    'rung4_turbosoap_1side': r'R4: + drop MLP-axis factor (1-sided SOAP)',
    'ctrl_rung3_2side_lr2.8e-3': r'Control: R3 at $1.4\times$ LR ($2.8\mathrm{e}{-3}$)',
    'alt_subspace_l_r384': r'CoreRes-SOAP (hybrid, $r=384$)',
    'alt_procrustes_2side_p10q50_vsum_fixed': r'2-sided ProcrustesSOAP (10 polar steps)$^\ddagger$',
    'alt_procrustes_2side_p10q50_exp25': r'2-sided ProcrustesSOAP + 25\% tail rot.$^\ddagger$',
}
LABELS_ALGO_4K = {
    'shampoo_2side_kl': r'Dense Coupled KL-Shampoo (2-sided)',
    'shampoo_2side_kl_factoredV_lr2.0e-3': r'Dense Coupled KL-Shampoo + Fact.-$V$',
    'shampoo_1side_kl_lr1.6e-3': r'1-sided Coupled KL-Shampoo (LR $1.6\mathrm{e}{-3}$)',
    'shampoo_1side_kl_lr2.0e-3': r'1-sided Coupled KL-Shampoo (LR $2.0\mathrm{e}{-3}$)',
    'shampoo_1side_kl_lr2.5e-3': r'1-sided Coupled KL-Shampoo (LR $2.5\mathrm{e}{-3}$)',
    'shampoo_2side_graft': r'Grafted Shampoo (2-sided, uncoupled)',
    'turbo_1side_tangent_ns1_f2': r'1-sided SOAP, tangent update every 2 steps',
    'turbo_1side_tangent_ns1_f10': r'1-sided SOAP, tangent update every 10 steps',
    'sf_factored_r384': r'SpikeFlat-KL (Fact.-$V, r=384$)',
    'sf_denseV_r256': r'SpikeFlat-KL (Dense-$V, r=256$)',
    'sf_factored_r256': r'SpikeFlat-KL (Fact.-$V, r=256$)',
    'sf_zeroV_r256': r'SpikeFlat-KL (Zero-$V, r=256$)',
    'factored_v_id_lr4.5e-4': r'Factored-$V$ only ($P_L{=}P_R{=}I$, LR $4.5\mathrm{e}{-4}$)',
    'factored_v_id_lr8e-4': r'Factored-$V$ only ($P_L{=}P_R{=}I$, LR $8\mathrm{e}{-4}$)',
    'factored_v_id_lr1.4e-3': r'Factored-$V$ only ($P_L{=}P_R{=}I$, LR $1.4\mathrm{e}{-3}$)',
    'factored_v_id_lr2.0e-3': r'Factored-$V$ only ($P_L{=}P_R{=}I$, LR $2.0\mathrm{e}{-3}$)',
    'coreres_uniform_r384_lr8e-4': r'CoreRes-SOAP (dual-axis, LR $8\mathrm{e}{-4}$)',
    'coreres_uniform_r384_lr1.2e-3': r'CoreRes-SOAP (dual-axis, LR $1.2\mathrm{e}{-3}$)',
    'coreres_uniform_r384': r'CoreRes-SOAP (dual-axis, LR $2.0\mathrm{e}{-3}$)',
    'coreres_uniform_r384_lr2.8e-3': r'CoreRes-SOAP (dual-axis, LR $2.8\mathrm{e}{-3}$)',
    'coreres_uniform_r384_lr4.2e-3': r'CoreRes-SOAP (dual-axis, LR $4.2\mathrm{e}{-3}$)',
    'procrustes_2side_pe8_p3': r'2-sided ProcrustesSOAP (8 polar steps)',
    'procrustes_2side_pe8_fp32z1': r'\quad with strict-FP32 $Z_1$ (8 polar steps)',
    'procrustes_2side_pe5_fp32z1': r'\quad with strict-FP32 $Z_1$ (5 polar steps)',
    'sf_factored_r256_ritz': r'\quad + Rayleigh--Ritz rotation',
    'sf_factored_r256_nystrom': r'\quad + Nystr\"om sketch transport',
    'sf_factored_r256_nystrom_ritz': r'\quad + Nystr\"om transport and Rayleigh--Ritz',
}
LABELS_WIDE = {
    'wide4k_1side_bcgs2_q10': r'1-sided SOAP',
    'wide4k_1side_proc_p10q50_vsum': r'1-sided ProcrustesSOAP',
    'wide4k_1side_proc_p10q50_exp25': r'1-sided ProcrustesSOAP + 25\% tail rot.',
    'wide4k_subspace_l_r512': r'CoreRes-SOAP (hybrid, $r=512$)',
}
NEW_SYS_ARM = 'shampoo_1side_kl'
SYS_ARM_124M = {
    'adamw': 'adamw', 'muon': 'muon', 'regular_soap': 'regular_soap',
    'turbosoap_1side': 'turbosoap_1side', 'shampoo': 'shampoo_1side_graft',
    'shampoo_kl': 'shampoo_2side_kl', 'shampoo_kl_1side': 'shampoo_1side_kl', 'sf_factored_r384': 'sf_factored_r384',
    'sf_factored_r192': 'sf_factored_r192',
}
SYS_ARM_417M = {
    'adamw': 'adamw', 'regular_soap': 'regular_soap', 'regular_soap_lr2.5e-3': 'regular_soap',
    'turbosoap_1side': 'turbosoap_1side', 'procrustes_1side_pe8': 'procrustes_1side_p10q50',
    'subspace_l_r384': 'subspace_l_r384', 'shampoo_kl': 'shampoo_2side_kl', 'shampoo_kl_1side': 'shampoo_1side_kl',
    'shampoo_kl_lr0.9e-3': 'shampoo_2side_kl', 'shampoo_kl_lr1.3e-3': 'shampoo_2side_kl', 'shampoo_kl_lr2.5e-3': 'shampoo_2side_kl',
    'shampoo_kl_1side_lr1.3e-3': 'shampoo_1side_kl', 'shampoo_kl_1side_lr2.5e-3': 'shampoo_1side_kl',
    'sf_factored_r384': 'sf_factored_r384', 'sf_factored_r256': 'sf_factored_r256',
}
# 417M Track II reference: Dense Coupled KL-Shampoo at the best of its four full-horizon learning rates (by dev CE).
KL_REF_417M = 'shampoo_kl_lr0.9e-3'
# Full-horizon learning-rate control (2026-12-14, dense 0.9e-3 added 2026-12-16): method -> rows in increasing learning rate.
KL_GRID_KEY_417M = {'Dense Coupled KL-Shampoo': 'shampoo_kl', '1-sided Coupled KL-Shampoo': 'shampoo_kl_1side'}   # 1.8e-3 rows
KL_LR_CONTROL_417M = {
    'Dense Coupled KL-Shampoo': ['shampoo_kl_lr0.9e-3', 'shampoo_kl_lr1.3e-3', 'shampoo_kl', 'shampoo_kl_lr2.5e-3'],
    '1-sided Coupled KL-Shampoo': ['shampoo_kl_1side_lr1.3e-3', 'shampoo_kl_1side', 'shampoo_kl_1side_lr2.5e-3'],
}


# =============================================================================
# 4. Build manifest
# =============================================================================
def _add_derived(summary: dict[str, Any], raw: dict[str, list[dict[str, Any]]],
                 adamw_by_seed: dict[int, dict[str, Any]], total_steps: int, kl_ref_key: str = 'shampoo_kl') -> None:
    """Derived comparisons quoted in the prose: time to AdamW's final loss, share of Dense KL's gain, reductions."""
    kl_gain = summary[kl_ref_key]['paired_delta']['mean']
    adamw_step = summary['adamw']['timing']['step_ms']
    for key, agg in summary.items():
        if key == 'adamw':
            agg['reach_adamw'] = {'frac_steps_mean': 1.0, 'frac_time_vs_adamw': 1.0}
            continue
        ra = reach_adamw(raw[key], adamw_by_seed, total_steps)
        ra['frac_time_vs_adamw'] = ra['frac_steps_mean'] * agg['timing']['step_ms'] / adamw_step
        agg['reach_adamw'] = ra
        agg['gain_frac_of_dense_kl'] = agg['paired_delta']['mean'] / kl_gain


def build_all() -> dict[str, Any]:
    sys_data = load_json(REPORTS / 'systems_bench_steady_20261212' / 'systems_summary.json')
    # Preset forward+backward medians come from the 2026-12-12 benchmark only, so existing rows do not move.
    fb_med_124 = float(np.median([r['fb_ms_bs128'] for r in sys_data['full_models'] if r['preset'] == '124m']))
    fb_med_417 = float(np.median([r['fb_ms_bs128'] for r in sys_data['full_models'] if r['preset'] == '417m']))
    # One-sided coupled KL-Shampoo was benchmarked in the 2026-12-13 rerun of the same script on the same GPU model;
    # only that arm is taken from the rerun (shared arms' optimizer means agree within 0.5% at 417M, 5% / 2.3 ms at 124M).
    sys_new = load_json(REPORTS / 'systems_bench_steady_20261213' / 'systems_summary.json')
    assert sys_new['gpu_name'] == sys_data['gpu_name']
    for sect in ('full_models', 'scaled_7b', 'scaled_70b'):
        added = [dict(r, bench_source='systems_bench_steady_20261213') for r in sys_new[sect] if r['arm'] == NEW_SYS_ARM]
        assert added, sect
        sys_data[sect] = sys_data[sect] + added
    for ana_key in ('analytical_1p2b_gb', 'analytical_7b_gb', 'analytical_70b_gb'):
        sys_data[ana_key][NEW_SYS_ARM] = sys_new[ana_key][NEW_SYS_ARM]
    sys_full = {(r['preset'], r['arm']): r for r in sys_data['full_models']}
    mem = build_memory_accounting(sys_data)

    # ---- 124M (2.202B tokens, 16,800 steps, all uniform warmup=200) ----
    d124 = REPORTS / 'fw_chinchilla_124m_2p2b_20261205'
    dstage2 = REPORTS / 'fw_full_horizon_stage2_20261213'
    run_dir_override = {'shampoo_kl_1side': dstage2}
    runs_124 = {
        'adamw': ['adamw_s206', 'adamw_s207', 'adamw_s208'],
        'muon': ['muon_s206', 'muon_s207', 'muon_s208'],
        'regular_soap': ['regular_soap_lr2.0e-3_s206', 'regular_soap_lr2.0e-3_s207', 'regular_soap_lr2.0e-3_s208'],
        'turbosoap_1side': ['turbosoap_lr2.5e-3_s206', 'turbosoap_lr2.5e-3_s207', 'turbosoap_lr2.5e-3_s208'],
        'shampoo': ['shampoo_s206', 'shampoo_s207', 'shampoo_s208'],
        'shampoo_kl': ['shampoo_kl_2side_w200_s206', 'shampoo_kl_2side_w200_s207', 'shampoo_kl_2side_w200_s208'],
        'shampoo_kl_1side': ['shampoo_kl_1side_w200_s206', 'shampoo_kl_1side_w200_s207', 'shampoo_kl_1side_w200_s208'],
        'sf_factored_r384': ['sf_factored_r384_w200_s206', 'sf_factored_r384_w200_s207', 'sf_factored_r384_w200_s208'],
        'sf_factored_r192': ['sf_factored_r192_w200_s206', 'sf_factored_r192_w200_s207', 'sf_factored_r192_w200_s208'],
    }
    raw_124 = {k: [load_run_sealed(run_dir_override.get(k, d124), r) for r in v] for k, v in runs_124.items()}
    adamw_124_by_seed = {r['seed']: r for r in raw_124['adamw']}
    soap_124_by_seed = {r['seed']: r for r in raw_124['regular_soap']}
    kl_124_by_seed = {r['seed']: r for r in raw_124['shampoo_kl']}
    summary_124: dict[str, Any] = {}
    for key in runs_124:
        agg = aggregate_seeds(raw_124[key], ref_by_seed=adamw_124_by_seed)
        agg['paired_delta_soap'] = aggregate_seeds(raw_124[key], ref_by_seed=soap_124_by_seed)['paired_delta']
        agg['paired_delta_kl'] = aggregate_seeds(raw_124[key], ref_by_seed=kl_124_by_seed)['paired_delta']
        agg['label'] = LABELS_124M[key]
        agg['state'] = check_measured(state_accounting('124m', STATE_124M[key]), agg['mat_mb'], f'124m/{key}')
        agg['state_elem_ratio'] = agg['state']['state_elem_ratio']
        agg['bytes_per_param'] = agg['state']['bytes_per_param']
        sr = sys_full[('124m', SYS_ARM_124M[key])]
        assert abs(sr['matrix_state_mb'] - agg['mat_mb']) / agg['mat_mb'] < REL_TOL, f'124m sys/train state mismatch {key}'
        est_step = fb_med_124 + sr['opt_mean_ms']
        agg['timing'] = {
            'source': sr.get('bench_source', 'systems_bench_steady_20261212') + ' full_models[124m] (unloaded 1-GPU, bs=128, 20261212 preset median fb + opt)',
            'fb_med_ms': fb_med_124,
            'opt_ord_ms': sr['opt_ord_med_ms'],
            'opt_ref_ms': sr['opt_ref_med_ms'],
            'opt_mean_ms': sr['opt_mean_ms'],
            'step_ms': est_step,
            'opt_pct': 100.0 * sr['opt_mean_ms'] / est_step,
            'est_1gpu_hours': STEPS_124M * est_step / 3.6e6,
            'train_opt_ms': agg['opt_ms_mean'],
            'train_step_ms': agg['step_ms_mean'],
        }
        assert agg['world_sizes'] == [1]
        summary_124[key] = agg
    _add_derived(summary_124, raw_124, adamw_124_by_seed, STEPS_124M)

    # Archived 124M runs (for Appendix Table 8 provenance)
    runs_124_arch = {
        'sf_r192_sand': ['sf_r192_sand_s206', 'sf_r192_sand_s207', 'sf_r192_sand_s208'],
        'sf_r384_zeroV': ['sf_r384_zeroV_s206', 'sf_r384_zeroV_s207', 'sf_r384_zeroV_s208'],
        'shampoo_kl_w400': ['shampoo_kl_2side_s206', 'shampoo_kl_2side_s207', 'shampoo_kl_2side_s208'],
        'sf_factored_r192_w400': ['sf_factored_r192_s206', 'sf_factored_r192_s207', 'sf_factored_r192_s208'],
    }
    summary_124_archived: dict[str, Any] = {}
    for key, rlist in runs_124_arch.items():
        raw = [load_run_sealed(d124, r) for r in rlist]
        agg = aggregate_seeds(raw, ref_by_seed=adamw_124_by_seed)
        agg['label'] = LABELS_124M_ARCHIVED[key]
        agg['state'] = check_measured(state_accounting('124m', STATE_124M_ARCHIVED[key]), agg['mat_mb'], f'124m_arch/{key}')
        agg['state_elem_ratio'] = agg['state']['state_elem_ratio']
        agg['bytes_per_param'] = agg['state']['bytes_per_param']
        summary_124_archived[key] = agg

    # ---- 417M (4.194B tokens, 32,000 steps, warmup=500, n=2 seeds each) ----
    d417 = REPORTS / 'fw_417m_4p2b_20261206'
    runs_417 = {
        'adamw': ['adamw_s206', 'adamw_s207'],
        'regular_soap': ['regular_soap_s206', 'regular_soap_s207'],
        'regular_soap_lr2.5e-3': ['regular_soap_lr2.5e-3_s206', 'regular_soap_lr2.5e-3_s207'],
        'turbosoap_1side': ['turbosoap_s206', 'turbosoap_s207'],
        'procrustes_1side_pe8': ['procrustes_1side_pe8_s206', 'procrustes_1side_pe8_s207'],
        'subspace_l_r384': ['subspace_l_r384_s206', 'subspace_l_r384_s207'],
        'shampoo_kl_lr0.9e-3': ['shampoo_kl_2side_lr0.9e-3_s206', 'shampoo_kl_2side_lr0.9e-3_s207'],
        'shampoo_kl_lr1.3e-3': ['shampoo_kl_2side_lr1.3e-3_s206', 'shampoo_kl_2side_lr1.3e-3_s207'],
        'shampoo_kl': ['shampoo_kl_2side_s206', 'shampoo_kl_2side_s207'],
        'shampoo_kl_lr2.5e-3': ['shampoo_kl_2side_lr2.5e-3_s206', 'shampoo_kl_2side_lr2.5e-3_s207'],
        'shampoo_kl_1side_lr1.3e-3': ['shampoo_kl_1side_lr1.3e-3_s206', 'shampoo_kl_1side_lr1.3e-3_s207'],
        'shampoo_kl_1side': ['shampoo_kl_1side_s206', 'shampoo_kl_1side_s207'],
        'shampoo_kl_1side_lr2.5e-3': ['shampoo_kl_1side_lr2.5e-3_s206', 'shampoo_kl_1side_lr2.5e-3_s207'],
        'sf_factored_r384': ['sf_factored_r384_s206', 'sf_factored_r384_s207'],
        'sf_factored_r256': ['sf_factored_r256_s206', 'sf_factored_r256_s207'],
    }
    # Full-horizon learning-rate control for both coupled KL-Shampoo methods (same trainer, seeds and schedule; the
    # 4,000-step reproduction checks in that folder match the archived 1.8e-3 runs bit for bit).
    dlr = REPORTS / 'fw_417m_kl_lr_control_20261214'
    run_dir_417 = dict(run_dir_override)
    run_dir_417.update({k: dlr for k in runs_417 if '_lr0.9e-3' in k or '_lr1.3e-3' in k or (k.startswith('shampoo_kl') and '_lr2.5e-3' in k)})
    raw_417 = {k: [load_run_sealed(run_dir_417.get(k, d417), r) for r in v] for k, v in runs_417.items()}
    adamw_417_by_seed = {r['seed']: r for r in raw_417['adamw']}
    reg_417_by_seed = {r['seed']: r for r in raw_417['regular_soap']}
    reg25_417_by_seed = {r['seed']: r for r in raw_417['regular_soap_lr2.5e-3']}
    kl_417_by_seed = {r['seed']: r for r in raw_417[KL_REF_417M]}
    kl_grid_by_seed = {m_: {r['seed']: r for r in raw_417[KL_GRID_KEY_417M[m_]]} for m_ in KL_LR_CONTROL_417M}
    summary_417: dict[str, Any] = {}
    for key in runs_417:
        agg = aggregate_seeds(raw_417[key], ref_by_seed=adamw_417_by_seed)
        agg['paired_delta_adamw'] = agg['paired_delta']
        agg['paired_delta_soap_nom'] = aggregate_seeds(raw_417[key], ref_by_seed=reg_417_by_seed)['paired_delta']
        agg['paired_delta_soap_tuned'] = aggregate_seeds(raw_417[key], ref_by_seed=reg25_417_by_seed)['paired_delta']
        agg['paired_delta_kl'] = aggregate_seeds(raw_417[key], ref_by_seed=kl_417_by_seed)['paired_delta']
        for m_, ks in KL_LR_CONTROL_417M.items():
            if key in ks:   # paired difference to the same method at the 1.8e-3 grid rate
                agg['paired_delta_same_method_grid'] = aggregate_seeds(raw_417[key], ref_by_seed=kl_grid_by_seed[m_])['paired_delta']
        agg['label'] = LABELS_417M[key]
        agg['state'] = check_measured(state_accounting('417m', STATE_417M[key]), agg['mat_mb'], f'417m/{key}')
        agg['state_elem_ratio'] = agg['state']['state_elem_ratio']
        agg['bytes_per_param'] = agg['state']['bytes_per_param']
        sr = sys_full[('417m', SYS_ARM_417M[key])]
        assert abs(sr['matrix_state_mb'] - agg['mat_mb']) / agg['mat_mb'] < REL_TOL, f'417m sys/train state mismatch {key}'
        est_step = fb_med_417 + sr['opt_mean_ms']
        agg['timing'] = {
            'source': sr.get('bench_source', 'systems_bench_steady_20261212') + ' full_models[417m] (unloaded 1-GPU, bs=128, 20261212 preset median fb + opt)',
            'fb_med_ms': fb_med_417,
            'opt_ord_ms': sr['opt_ord_med_ms'],
            'opt_ref_ms': sr['opt_ref_med_ms'],
            'opt_mean_ms': sr['opt_mean_ms'],
            'step_ms': est_step,
            'opt_pct': 100.0 * sr['opt_mean_ms'] / est_step,
            'est_1gpu_hours': STEPS_417M * est_step / 3.6e6,
        }
        summary_417[key] = agg
    _add_derived(summary_417, raw_417, adamw_417_by_seed, STEPS_417M, kl_ref_key=KL_REF_417M)

    # Archived 417M dual-cap w=256 runs (appendix ledger only)
    runs_417_arch = {
        'sf_r384_w256_sand': ['sf_r384_w256_sand_s206', 'sf_r384_w256_sand_s207'],
        'sf_r768_w256_sand': ['sf_r768_w256_sand_s206', 'sf_r768_w256_sand_s207'],
    }
    summary_417_archived: dict[str, Any] = {}
    for key, rlist in runs_417_arch.items():
        raw = [load_run_sealed(d417, r) for r in rlist]
        agg = aggregate_seeds(raw, ref_by_seed=adamw_417_by_seed)
        agg['label'] = LABELS_417M_ARCHIVED[key]
        agg['state'] = check_measured(state_accounting('417m', STATE_417M_ARCHIVED[key]), agg['mat_mb'], f'417m_arch/{key}')
        agg['state_elem_ratio'] = agg['state']['state_elem_ratio']
        agg['bytes_per_param'] = agg['state']['bytes_per_param']
        summary_417_archived[key] = agg

    # ---- 417M 4k ladder (dev.bin, 4,000 steps) ----
    dladder = REPORTS / 'fw_417m_soap_ladder_4k_20261207'
    rung0_docs = load_run_dev(dladder, 'rung0_reg_fp32_perm')['docs']
    rung3_docs = load_run_dev(dladder, 'rung3_turbosoap_2side')['docs']
    rung4_docs = load_run_dev(dladder, 'rung4_turbosoap_1side')['docs']
    hybrid_cr_docs = load_run_dev(dladder, 'alt_subspace_l_r384')['docs']
    ladder: dict[str, Any] = {}
    for rname, label in LABELS_LADDER.items():
        rec = load_run_dev(dladder, rname)
        rec['label'] = label
        diff_r0 = rec['docs'] - rung0_docs
        diff_r3 = rec['docs'] - rung3_docs
        rec['delta_vs_r0'] = float(diff_r0.mean())
        rec['delta_vs_r0_se'] = mbb_se(diff_r0)
        rec['delta_vs_r3'] = float(diff_r3.mean())
        rec['delta_vs_r3_se'] = mbb_se(diff_r3)
        rec['state'] = check_measured(state_accounting('417m', STATE_LADDER[rname]), rec['mat_mb'], f'ladder/{rname}')
        rec['state_elem_ratio'] = rec['state']['state_elem_ratio']
        rec['bytes_per_param'] = rec['state']['bytes_per_param']
        del rec['docs'], rec['validations']
        ladder[rname] = rec

    # ---- 417M 4k algorithmic & structural ablations + Wave 1 diagnostic controls ----
    dalgo = REPORTS / 'fw_417m_algo_explore_4k_20261209'
    dverify = REPORTS / 'fw_417m_pruned_verify_4k_20261209'
    dctrl = REPORTS / 'fw_417m_controls_4k_20261211'
    dstage1 = REPORTS / 'fw_417m_stage1_4k_20261213'
    algo_dirs = {
        'shampoo_2side_kl': dalgo,
        'shampoo_2side_kl_factoredV_lr2.0e-3': dctrl,
        'shampoo_1side_kl_lr2.0e-3': dctrl,
        'shampoo_2side_graft': dalgo,
        'turbo_1side_tangent_ns1_f2': dalgo,
        'turbo_1side_tangent_ns1_f10': dalgo,
        'sf_factored_r384': dalgo,
        'sf_denseV_r256': dalgo,
        'sf_factored_r256': dalgo,
        'sf_zeroV_r256': dalgo,
        'factored_v_id_lr8e-4': dctrl,
        'factored_v_id_lr1.4e-3': dctrl,
        'factored_v_id_lr2.0e-3': dctrl,
        'coreres_uniform_r384_lr8e-4': dctrl,
        'coreres_uniform_r384_lr1.2e-3': dctrl,
        'coreres_uniform_r384': dverify,
        'coreres_uniform_r384_lr2.8e-3': dctrl,
        'procrustes_2side_pe8_p3': dverify,
        'shampoo_1side_kl_lr1.6e-3': dstage1, 'shampoo_1side_kl_lr2.5e-3': dstage1,
        'factored_v_id_lr4.5e-4': dstage1, 'coreres_uniform_r384_lr4.2e-3': dstage1,
        'procrustes_2side_pe8_fp32z1': dstage1, 'procrustes_2side_pe5_fp32z1': dstage1,
        'sf_factored_r256_ritz': dstage1, 'sf_factored_r256_nystrom': dstage1, 'sf_factored_r256_nystrom_ritz': dstage1,
    }
    kl_4k_docs = load_run_dev(dalgo, 'shampoo_2side_kl')['docs']
    sfdense256_docs = load_run_dev(dalgo, 'sf_denseV_r256')['docs']
    sffact256_docs = load_run_dev(dalgo, 'sf_factored_r256')['docs']
    sffact384_docs = load_run_dev(dalgo, 'sf_factored_r384')['docs']

    local_ref_docs = {
        'turbo_1side_tangent_ns1_f2': ('r4', rung4_docs),
        'turbo_1side_tangent_ns1_f10': ('r4', rung4_docs),
        'coreres_uniform_r384_lr8e-4': ('hybrid_cr', hybrid_cr_docs),
        'coreres_uniform_r384_lr1.2e-3': ('hybrid_cr', hybrid_cr_docs),
        'coreres_uniform_r384': ('hybrid_cr', hybrid_cr_docs),
        'coreres_uniform_r384_lr2.8e-3': ('hybrid_cr', hybrid_cr_docs),
        'shampoo_2side_kl': ('kl_2s', kl_4k_docs),
        'shampoo_2side_kl_factoredV_lr2.0e-3': ('kl_2s', kl_4k_docs),
        'shampoo_1side_kl_lr2.0e-3': ('kl_2s', kl_4k_docs),
        'shampoo_2side_graft': ('kl_2s', kl_4k_docs),
        'sf_factored_r384': ('kl_2s', kl_4k_docs),
        'sf_denseV_r256': ('sf_dense256', sfdense256_docs),
        'sf_factored_r256': ('sf_dense256', sfdense256_docs),
        'sf_zeroV_r256': ('sf_dense256', sfdense256_docs),
        'factored_v_id_lr8e-4': ('sf_dense256', sfdense256_docs),
        'factored_v_id_lr1.4e-3': ('sf_dense256', sfdense256_docs),
        'factored_v_id_lr2.0e-3': ('sf_dense256', sfdense256_docs),
        'procrustes_2side_pe8_p3': ('r0', rung0_docs),
        'shampoo_1side_kl_lr1.6e-3': ('kl_2s', kl_4k_docs), 'shampoo_1side_kl_lr2.5e-3': ('kl_2s', kl_4k_docs),
        'factored_v_id_lr4.5e-4': ('sf_dense256', sfdense256_docs),
        'coreres_uniform_r384_lr4.2e-3': ('hybrid_cr', hybrid_cr_docs),
        'procrustes_2side_pe8_fp32z1': ('r0', rung0_docs), 'procrustes_2side_pe5_fp32z1': ('r0', rung0_docs),
        'sf_factored_r256_ritz': ('sf_fact256', sffact256_docs), 'sf_factored_r256_nystrom': ('sf_fact256', sffact256_docs),
        'sf_factored_r256_nystrom_ritz': ('sf_fact256', sffact256_docs),
    }

    algo_4k: dict[str, Any] = {}
    for rname, label in LABELS_ALGO_4K.items():
        rec = load_run_dev(algo_dirs[rname], rname)
        rec['label'] = label
        diff_r0 = rec['docs'] - rung0_docs
        rec['delta_vs_r0'] = float(diff_r0.mean())
        rec['delta_vs_r0_se'] = mbb_se(diff_r0)
        ref_tag, ref_d = local_ref_docs[rname]
        diff_loc = rec['docs'] - ref_d
        rec['local_ref'] = ref_tag
        rec['delta_vs_local'] = float(diff_loc.mean())
        rec['delta_vs_local_se'] = mbb_se(diff_loc)
        if rname.startswith('factored_v_id') or rname == 'sf_factored_r256':
            diff_fv = rec['docs'] - sffact256_docs
            rec['delta_vs_sf_fact256'] = float(diff_fv.mean())
            rec['delta_vs_sf_fact256_se'] = mbb_se(diff_fv)
        if rname.startswith('coreres_uniform') or rname.startswith('shampoo_1side_kl'):
            diff_sf = rec['docs'] - sffact384_docs
            rec['delta_vs_sf_fact384'] = float(diff_sf.mean())
            rec['delta_vs_sf_fact384_se'] = mbb_se(diff_sf)
            diff_r4 = rec['docs'] - rung4_docs
            rec['delta_vs_r4'] = float(diff_r4.mean())
            rec['delta_vs_r4_se'] = mbb_se(diff_r4)
        rec['state'] = check_measured(state_accounting('417m', STATE_ALGO_4K[rname]), rec['mat_mb'], f'algo4k/{rname}')
        rec['state_elem_ratio'] = rec['state']['state_elem_ratio']
        rec['bytes_per_param'] = rec['state']['bytes_per_param']
        del rec['docs'], rec['validations']
        algo_4k[rname] = rec

    # ---- 915M wide-4K (d_model=4096, d_ff=11008, 1,500 steps, dev.bin, WS=2) ----
    dwide = REPORTS / 'fw_wide4k_proc_20261207'
    base_wide_docs = load_run_dev(dwide, 'wide4k_1side_bcgs2_q10')['docs']
    wide4k: dict[str, Any] = {}
    for rname, label in LABELS_WIDE.items():
        rec = load_run_dev(dwide, rname)
        rec['label'] = label
        diff_w = rec['docs'] - base_wide_docs
        rec['delta_vs_bcgs2'] = float(diff_w.mean())
        rec['delta_vs_bcgs2_se'] = mbb_se(diff_w)
        rec['state'] = check_measured(state_accounting('915m_wide4k', STATE_WIDE[rname]), rec['mat_mb'], f'wide4k/{rname}')
        rec['state_elem_ratio'] = rec['state']['state_elem_ratio']
        rec['bytes_per_param'] = rec['state']['bytes_per_param']
        del rec['docs'], rec['validations']
        wide4k[rname] = rec

    return {
        'exp_124m': summary_124,
        'exp_124m_archived': summary_124_archived,
        'exp_417m': summary_417,
        'exp_417m_archived': summary_417_archived,
        'exp_417m_ladder': ladder,
        'exp_417m_algo_4k': algo_4k,
        'exp_wide4k': wide4k,
        'memory_accounting': mem,
        'systems': sys_data,
    }


# =============================================================================
# 5. LaTeX rendering
# =============================================================================
HEADER = [
    '% Auto-generated by build_stats_and_tables.py from verified report artifacts.',
    '% Do not hand-edit numbers in this file.',
    '',
]


def fmt_signed(val: float, nd: int = 4) -> str:
    if abs(val) < 0.5 * 10 ** (-nd):
        return f'{0.0:.{nd}f}'
    return f'${val:+.{nd}f}$'


def fmt_ce(agg: dict[str, Any], best: float) -> str:
    mean = agg['sealed_mean']
    core = f'{mean:.4f}'
    if abs(mean - best) < 5e-9:
        core = rf'\textbf{{{core}}}'
    if agg['sealed_sd'] is None:
        return core + r'$^{\dagger}$'
    return core + rf'\,{{\scriptsize$\pm${agg["sealed_sd"]:.4f}}}'


def fmt_delta(d: dict[str, Any] | None, is_ref: bool) -> str:
    if is_ref or not d:
        return '---'
    return f"{fmt_signed(d['mean'])}\\,{{\\scriptsize[{d['eval_se']:.4f}]}}"


def fmt_state(ratio: float, bpp: float) -> str:
    return rf'{ratio:.2f}$\times$\,{{\scriptsize({bpp:.1f})}}'


def fmt_ms(v: float | None) -> str:
    if v is None:
        return '---'
    return f'{v:.0f}' if v >= 1000 else f'{v:.1f}'


def fmt_sec(ms: float | None) -> str:
    if ms is None:
        return '---'
    s = ms / 1000.0
    if s < 10:
        return f'{s:.2f}'
    if s < 100:
        return f'{s:.1f}'
    return f'{s:.0f}'


def _table_open(colsep: str, stretch: str, caption: str, label: str, colspec: str, placement: str = 't') -> list[str]:
    return [
        rf'\begin{{table}}[{placement}]',
        r'\centering',
        r'\footnotesize',
        rf'\setlength{{\tabcolsep}}{{{colsep}}}',
        rf'\renewcommand{{\arraystretch}}{{{stretch}}}',
        caption,
        rf'\label{{{label}}}',
        rf'\begin{{tabularx}}{{\linewidth}}{{{colspec}}}',
        r'\toprule',
    ]


def _table_close() -> list[str]:
    return [r'\bottomrule', r'\end{tabularx}', r'\end{table}', '']


def _eval_se_summary(d: dict[str, Any], order: list[str]) -> str:
    ses = {f"{d[k]['sealed_eval_se']:.3f}" for k in order}
    assert len(ses) == 1, ses
    return ses.pop()


def _fmt_fb(fb: dict[str, Any]) -> str:
    return f"{fb.get('proc', 0)}/{fb.get('qr', 0)}/{fb.get('refresh', 0)}"


MAIN_HEAD = (
    r'Optimizer & \shortstack{Held-out\\CE $\downarrow$} & \shortstack{$\Delta$ vs.\\track ref.} & '
    r'\shortstack{Elements\\($\times P_{\mathrm{mat}}$)} & \shortstack{Bytes\\(B/p)} & '
    r'\shortstack{Opt\\(ms)} & \shortstack{Est.\ step\\(ms, \% opt)} & \shortstack{Time to\\AdamW loss} \\'
)
MAIN_COLSPEC = r'@{}>{\raggedright\arraybackslash}Xccccccc@{}'
MAIN_READ = (
    r'$\Delta$: matched-seed difference to the full-rank reference of the same track (ref.); brackets give the evaluation SE of that paired difference, '
    r'which excludes seed-to-seed variation ($\pm$ SD in the CE column). AdamW is listed only as a common reference point. '
    r'State (elements, bytes), optimizer time (Opt), estimated step time (with the optimizer\textquotesingle s share), and time to AdamW loss '
    r'are defined in \cref{sec:setup}; ordinary and refresh-step timings are in \Cref{tab:timing_app}.'
)


def _main_row(r: dict[str, Any], best: float, is_ref: bool, delta_field: str | None = None) -> str:
    # delta_field: manifest field holding the paired difference to this row's track reference;
    # None marks the track reference itself. The AdamW-paired deltas stay in the manifest (paired_delta_adamw / paired_delta).
    t = r['timing']
    if is_ref:
        delta_s = '---'
    elif delta_field is None:
        delta_s = 'ref.'
    else:
        delta_s = fmt_delta(r[delta_field], False)
    step_s = rf"{t['step_ms']:.0f}\,{{\scriptsize({t['opt_pct']:.1f}\%)}}"
    reach = '---' if is_ref else rf"{r['reach_adamw']['frac_time_vs_adamw']:.2f}$\times$"
    return (
        f"{r['label']} & {fmt_ce(r, best)} & {delta_s} & "
        f"{r['state_elem_ratio']:.2f}$\\times$ & {r['bytes_per_param']:.1f} & "
        f"{t['opt_mean_ms']:.1f} & {step_s} & {reach} \\\\"
    )


def _render_main(d: dict[str, Any], groups: list[tuple[str, list[str]]], cap: str, label: str,
                 delta_ref: dict[str, str | None]) -> str:
    order = [k for _, ks in groups for k in ks]
    best = min(d[k]['sealed_mean'] for k in order)
    # Table 2 sits at the foot of the page where Section 5 opens; Table 3 at the head of the next page.
    lines = HEADER + _table_open('3.0pt', '1.18', cap, label, MAIN_COLSPEC, placement=('b' if label == 'tab:124m' else 't'))
    lines.append(MAIN_HEAD)
    for g_title, keys in groups:
        lines.append(r'\midrule')
        lines.append(rf'\multicolumn{{8}}{{@{{}}l}}{{\textit{{{g_title}}}}} \\')
        for k in keys:
            lines.append(_main_row(d[k], best, k == 'adamw', delta_ref.get(k)))
    return '\n'.join(lines + _table_close())


# Muon runs stay in the manifest (exp_124m['muon']) but are not shown: the paper compares each track with its own
# full-rank reference, and AdamW is kept only as a common reference point.
GROUPS_124M = [
    ('Common reference point', ['adamw']),
    ('Track I: SOAP (moments in the rotated basis)', ['regular_soap', 'turbosoap_1side']),
    (r'Track II: coupled KL-Shampoo, with grafted Shampoo as a baseline (moments in parameter coordinates)',
     ['shampoo_kl', 'shampoo_kl_1side', 'shampoo', 'sf_factored_r384', 'sf_factored_r192']),
]
GROUPS_417M = [
    ('Common reference point', ['adamw']),
    ('Track I: SOAP (moments in the rotated basis)', [
        'regular_soap_lr2.5e-3', 'regular_soap', 'turbosoap_1side', 'procrustes_1side_pe8', 'subspace_l_r384',
    ]),
    ('Track II: coupled KL-Shampoo (moments in parameter coordinates)',
     ['shampoo_kl_lr0.9e-3', 'shampoo_kl', 'shampoo_kl_1side', 'sf_factored_r384', 'sf_factored_r256']),
]
# Row -> manifest field with the paired difference to its track reference (None: the reference row itself).
DELTA_REF_124M = {
    'regular_soap': None, 'turbosoap_1side': 'paired_delta_soap',
    'shampoo_kl': None, 'shampoo_kl_1side': 'paired_delta_kl', 'shampoo': 'paired_delta_kl', 'sf_factored_r384': 'paired_delta_kl', 'sf_factored_r192': 'paired_delta_kl',
}
DELTA_REF_417M = {
    'regular_soap_lr2.5e-3': None, 'regular_soap': 'paired_delta_soap_tuned', 'turbosoap_1side': 'paired_delta_soap_tuned',
    'procrustes_1side_pe8': 'paired_delta_soap_tuned', 'subspace_l_r384': 'paired_delta_soap_tuned',
    'shampoo_kl_lr0.9e-3': None, 'shampoo_kl_lr1.3e-3': 'paired_delta_kl', 'shampoo_kl': 'paired_delta_kl', 'shampoo_kl_1side': 'paired_delta_kl',
    'sf_factored_r384': 'paired_delta_kl', 'sf_factored_r256': 'paired_delta_kl',
}


def render_tab_124m(m: dict[str, Any]) -> str:
    d = m['exp_124m']
    se = _eval_se_summary(d, [k for _, ks in GROUPS_124M for k in ks])
    cap = (
        r'\caption{\textbf{124M FineWeb-Edu, full horizon (2.20B tokens, 16{,}800 steps, 1 GPU, $n=3$ seeds).} '
        rf'Held-out test CE as seed mean $\pm$ SD (evaluation SE $\approx${se}). ' + MAIN_READ + r'}'
    )
    return _render_main(d, GROUPS_124M, cap, 'tab:124m', DELTA_REF_124M)


def render_tab_417m(m: dict[str, Any]) -> str:
    d = m['exp_417m']
    se = _eval_se_summary(d, [k for _, ks in GROUPS_417M for k in ks])
    cap = (
        r'\caption{\textbf{417M FineWeb-Edu, full horizon (4.19B tokens, 32{,}000 steps, $n=2$ seeds).} '
        rf'Columns as in \Cref{{tab:124m}} (evaluation SE $\approx${se}; per-seed values in \Cref{{tab:per_seed_417m}}). '
        r'The Track~I reference is two-sided SOAP at the better of its two learning rates ($2.5\mathrm{e}{-3}$), which also uses overlap $V$ transport; '
        r'the $1.8\mathrm{e}{-3}$ row is the rate chosen on the 1,500-step grid. '
        r'The Track~II reference is Dense Coupled KL-Shampoo at the best of its four full-horizon learning rates ($0.9\mathrm{e}{-3}$, the lowest tested; \Cref{tab:kl_lr_control}); '
        r'its $1.8\mathrm{e}{-3}$ row and the 1-sided row use the short-run choice, which for the 1-sided method is also its best full-horizon rate.}'
    )
    return _render_main(d, GROUPS_417M, cap, 'tab:417m', DELTA_REF_417M)


def render_tab_timing_appendix(m: dict[str, Any]) -> str:
    cap = (
        r'\caption{\textbf{Optimizer timing detail behind \Cref{tab:124m,tab:417m}} (unloaded 1-GPU steady state, batch 128, after 20 warmup steps). '
        r'Ordinary: median optimizer time on steps without a basis refresh; Refresh: median on refresh steps (for ProcrustesSOAP four of every five are panel refreshes, so this is a panel refresh; the full reset is counted in the mean); '
        r'Mean: average over a full refresh cycle; Fwd+bwd: preset median forward+backward time; Est.\ step $=$ Fwd+bwd $+$ Mean. '
        r'The 1-sided Coupled KL-Shampoo rows come from a rerun of the benchmark one day later on the same GPU model; optimizer means of rows measured in both runs agree within $0.5\%$ at 417M and within $5\%$ (at most $2.3$\,ms) at 124M.}'
    )
    lines = HEADER + _table_open('4.0pt', '1.12', cap, 'tab:timing_app', r'@{}>{\raggedright\arraybackslash}Xccccc@{}', placement='t')
    lines.append(r'Optimizer & \shortstack{Ordinary\\(ms)} & \shortstack{Refresh\\(ms)} & \shortstack{Mean\\(ms)} & '
                 r'\shortstack{Fwd+bwd\\(ms)} & \shortstack{Est.\ step\\(ms)} \\')
    for title, key, groups in (('124M', 'exp_124m', GROUPS_124M), ('417M', 'exp_417m', GROUPS_417M)):
        lines.append(r'\midrule')
        lines.append(rf'\multicolumn{{6}}{{@{{}}l}}{{\textit{{{title}}}}} \\')
        seen: set[tuple[float, float]] = set()
        for _, keys in groups:
            for k in keys:
                r = m[key][k]
                t = r['timing']
                sig = (t['opt_ord_ms'], t['opt_mean_ms'])
                if sig in seen:          # the two 2-sided SOAP learning rates share one timing row
                    continue
                seen.add(sig)
                lab = r['label'].replace(r', $1.8\mathrm{e}{-3}$', '').replace(r', $2.5\mathrm{e}{-3}$', '')
                lab = lab.replace(r' ($0.9\mathrm{e}{-3}$)', '').replace(r' ($1.3\mathrm{e}{-3}$)', '').replace(r' ($1.8\mathrm{e}{-3}$)', '')
                lines.append(
                    f"{lab} & {fmt_ms(t['opt_ord_ms'])} & {fmt_ms(t['opt_ref_ms'])} & {t['opt_mean_ms']:.1f} & "
                    f"{t['fb_med_ms']:.0f} & {t['step_ms']:.0f} \\\\"
                )
    return '\n'.join(lines + _table_close())


ABL_HEAD = (
    r'Configuration & \shortstack{Dev\\CE $\downarrow$} & \shortstack{$\Delta$ vs.\ block\\reference (SE)} & '
    r'\shortstack{Elements\\($\times P_{\mathrm{mat}}$)} & \shortstack{Bytes\\(B/p)} & \shortstack{Opt\\(ms)} & Repairs \\'
)
ABL_COLSPEC = r'@{}>{\raggedright\arraybackslash}Xcccccc@{}'
ABL_READ = (
    r'417M, 4{,}000 steps, development split, seed 206, matrix learning rate $2.0\mathrm{e}{-3}$ unless a row states otherwise. '
    r'Each block reports the paired per-window difference to its own reference row (block-bootstrap SE over 1{,}024 windows). '
    r'Repairs: rejected panel updates / Householder QR fallbacks / sketch fallbacks.'
)


def _abl_row(r: dict[str, Any], is_ref: bool, delta_key: str = 'delta_vs_local', se_key: str = 'delta_vs_local_se') -> str:
    d_str = 'ref.' if is_ref else f"{fmt_signed(r[delta_key])} ({r[se_key]:.4f})"
    return (
        f"{r['label']} & {r['final_dev_ce']:.4f} & {d_str} & {r['state_elem_ratio']:.2f}$\\times$ & "
        f"{r['bytes_per_param']:.1f} & {r['opt_ms']:.1f} & {_fmt_fb(r['fallbacks'])} \\\\"
    )


def render_tab_abl_tracking(m: dict[str, Any]) -> str:
    """Appendix: SOAP implementation and tracking ablations (Parts A and B)."""
    lad = m['exp_417m_ladder']
    alg = m['exp_417m_algo_4k']
    cap = (
        r'\caption{\textbf{SOAP implementation and tracking ablations (Parts A and B).} ' + ABL_READ +
        r' One GPU except $^\ddagger$4 GPUs with the same global batch. The two strict-FP32 $Z_1$ rows were run four days after the row above them, from a later revision of the optimizer code.}'
    )
    lines = HEADER + _table_open('3.2pt', '1.12', cap, 'tab:abl_tracking', ABL_COLSPEC, placement='t')
    lines.append(ABL_HEAD)
    lines += [r'\midrule', r'\multicolumn{7}{@{}l}{\textit{Part A: stepwise SOAP implementation and panel-refresh checks (reference: R0)}} \\']
    for rname in [
        'rung0_reg_fp32_perm', 'rung1_reg_fp32_ov', 'rung2_bf16mvq_hh10_ov',
        'rung3_turbosoap_2side', 'rung4_turbosoap_1side', 'ctrl_rung3_2side_lr2.8e-3',
        'alt_procrustes_2side_p10q50_vsum_fixed', 'alt_procrustes_2side_p10q50_exp25',
    ]:
        lines.append(_abl_row(lad[rname], rname == 'rung0_reg_fp32_perm', 'delta_vs_r0', 'delta_vs_r0_se'))
    for rname in ['procrustes_2side_pe8_p3', 'procrustes_2side_pe8_fp32z1', 'procrustes_2side_pe5_fp32z1']:
        lines.append(_abl_row(alg[rname], False, 'delta_vs_r0', 'delta_vs_r0_se'))
    lines += [r'\midrule', r'\multicolumn{7}{@{}l}{\textit{Part B: warm-started subspace iteration vs.\ a clamped tangent update (reference: R4)}} \\']
    lines.append(_abl_row(lad['rung4_turbosoap_1side'], True))
    for rname in ['turbo_1side_tangent_ns1_f2', 'turbo_1side_tangent_ns1_f10']:
        lines.append(_abl_row(alg[rname], False))
    return '\n'.join(lines + _table_close())


def render_tab_abl_lowrank(m: dict[str, Any]) -> str:
    """Main text: low-rank compression and coupled-whitening controls (Parts C, D and E)."""
    lad = m['exp_417m_ladder']
    alg = m['exp_417m_algo_4k']
    cap = (
        r'\caption{\textbf{Low-rank compression and coupled-whitening controls (Parts C--E).} '
        r'417M, 4{,}000 steps, seed 206, development split; matrix learning rate $2.0\mathrm{e}{-3}$ unless stated. '
        r'$\Delta$: paired per-window difference to the block reference (block-bootstrap SE). '
        r'Repairs: rejected panel updates / Householder QR fallbacks / sketch fallbacks. Parts A--B are in \Cref{tab:abl_tracking}.}'
    )
    lines = HEADER + _table_open('3.2pt', '1.12', cap, 'tab:abl_lowrank', ABL_COLSPEC, placement='t')
    lines.append(ABL_HEAD)
    lines += [r'\midrule', r'\multicolumn{7}{@{}l}{\textit{Part C: CoreRes-SOAP ($r=384$), one compressed axis vs.\ both (reference: hybrid)}} \\']
    lines.append(_abl_row(lad['alt_subspace_l_r384'], True))
    for rname in ['coreres_uniform_r384_lr8e-4', 'coreres_uniform_r384_lr1.2e-3',
                  'coreres_uniform_r384', 'coreres_uniform_r384_lr2.8e-3', 'coreres_uniform_r384_lr4.2e-3']:
        lines.append(_abl_row(alg[rname], False))
    lines += [r'\midrule', r'\multicolumn{7}{@{}l}{\textit{Part D: coupled KL-Shampoo controls (reference: Dense Coupled KL-Shampoo)}} \\']
    for rname in ['shampoo_2side_kl', 'shampoo_2side_kl_factoredV_lr2.0e-3',
                  'shampoo_1side_kl_lr1.6e-3', 'shampoo_1side_kl_lr2.0e-3', 'shampoo_1side_kl_lr2.5e-3',
                  'shampoo_2side_graft', 'sf_factored_r384']:
        lines.append(_abl_row(alg[rname], rname == 'shampoo_2side_kl'))
    lines += [r'\midrule', r'\multicolumn{7}{@{}l}{\textit{Part E: SpikeFlat-KL ($r=256$) second-moment mode and the $P_L{=}P_R{=}I$ control (reference: Dense-$V$)}} \\']
    for rname in ['sf_denseV_r256', 'sf_factored_r256', 'sf_zeroV_r256',
                  'factored_v_id_lr4.5e-4', 'factored_v_id_lr8e-4', 'factored_v_id_lr1.4e-3', 'factored_v_id_lr2.0e-3']:
        lines.append(_abl_row(alg[rname], rname == 'sf_denseV_r256'))
    return '\n'.join(lines + _table_close())


def render_tab_transport_appendix(m: dict[str, Any]) -> str:
    """Appendix: SpikeFlat-KL sketch-transport and Rayleigh--Ritz variants (417M, 4,000 steps)."""
    alg = m['exp_417m_algo_4k']
    cap = (
        r'\caption{\textbf{SpikeFlat-KL sketch-transport variants (417M, 4{,}000 steps, seed 206, rank 256, factored $V$).} '
        r'$\Delta$: paired per-window difference to the SpikeFlat-KL row of \Cref{tab:abl_lowrank} (block-bootstrap SE). '
        r'Columns as in \Cref{tab:abl_tracking}.}'
    )
    lines = HEADER + _table_open('3.2pt', '1.12', cap, 'tab:transport_app', ABL_COLSPEC, placement='ht')
    lines += [
        r'Configuration & \shortstack{Dev\\CE $\downarrow$} & \shortstack{$\Delta$ vs.\ first\\row (SE)} & '
        r'\shortstack{Elements\\($\times P_{\mathrm{mat}}$)} & \shortstack{Bytes\\(B/p)} & \shortstack{Opt\\(ms)} & Repairs \\',
        r'\midrule',
    ]
    lines.append(_abl_row(alg['sf_factored_r256'], True))
    for rname in ['sf_factored_r256_ritz', 'sf_factored_r256_nystrom', 'sf_factored_r256_nystrom_ritz']:
        lines.append(_abl_row(alg[rname], False))
    return '\n'.join(lines + _table_close())


def render_tab_wide_appendix(m: dict[str, Any]) -> str:
    cap = (
        r'\caption{\textbf{915M wide-model preliminary ablation ($d_{\mathrm{model}}=4096$, $d_{\mathrm{ff}}=11008$, 1{,}500 steps, 2 GPUs, seed 206).} '
        r'$\Delta$: paired per-window difference to 1-sided SOAP (block-bootstrap SE over 512 development windows); Repairs: rejected panel updates / Householder QR fallbacks / sketch fallbacks.}'
    )
    lines = HEADER + _table_open(
        '3.2pt', '1.14', cap, 'tab:wide_app', ABL_COLSPEC, placement='ht')
    lines += [
        r'Configuration & \shortstack{Dev\\CE $\downarrow$} & \shortstack{$\Delta$ vs.\ 1-sided\\SOAP (SE)} & '
        r'\shortstack{Elements\\($\times P_{\mathrm{mat}}$)} & \shortstack{Bytes\\(B/p)} & \shortstack{Opt\\(ms)} & Repairs \\',
        r'\midrule',
    ]
    for rname in LABELS_WIDE:
        r = m['exp_wide4k'][rname]
        d_str = 'ref.' if rname == 'wide4k_1side_bcgs2_q10' else f"{fmt_signed(r['delta_vs_bcgs2'])} ({r['delta_vs_bcgs2_se']:.4f})"
        lines.append(
            f"{r['label']} & {r['final_dev_ce']:.4f} & {d_str} & {r['state_elem_ratio']:.2f}$\\times$ & "
            f"{r['bytes_per_param']:.1f} & {r['opt_ms']:.1f} & {_fmt_fb(r['fallbacks'])} \\\\"
        )
    return '\n'.join(lines + _table_close())


def render_tab_systems(m: dict[str, Any]) -> str:
    sys_d = m['systems']
    sc = m['memory_accounting']['scale']
    s7 = {r['arm']: r for r in sys_d['scaled_7b']}
    s70 = {r['arm']: r for r in sys_d['scaled_70b']}
    rows = [
        ('adamw_fp32', 'adamw', 'AdamW (FP32)'),
        ('adamw_bf16', None, 'AdamW (BF16 reference)'),
        ('regular_soap_fp32', None, '2-sided SOAP (FP32)'),
        ('turbosoap_2side', None, '2-sided SOAP (BF16)'),
        ('turbosoap_1side', 'turbosoap_1side', '1-sided SOAP'),
        ('procrustes_1side_p10q50', 'procrustes_1side_p10q50', '1-sided ProcrustesSOAP'),
        ('shampoo_1side_kl', 'shampoo_1side_kl', '1-sided Coupled KL-Shampoo'),
        ('subspace_l_512', None, r'CoreRes-SOAP (hybrid)'),
        ('subspace_both_512', 'subspace_both_r512', r'CoreRes-SOAP (dual-axis)'),
        ('sf_factored_r512', 'sf_factored_r512', r'SpikeFlat-KL (Fact.-$V$)'),
    ]

    def trio(d: dict[str, Any], arm: str | None) -> str:
        if arm is None or arm not in d or d[arm].get('status') != 'ok':
            return '---'
        r = d[arm]
        return f"{fmt_sec(r['opt_ord_scaled_ms'])} / {fmt_sec(r['opt_ref_scaled_ms'])} / {fmt_sec(r['opt_mean_scaled_ms'])}"

    cap = (
        r'\caption{\textbf{Analytical state and extrapolated 1-GPU optimizer time at 1.2B, 7B and 70B parameters.} '
        r'Low-rank methods use rank 512. State elements per matrix parameter are exact (\cref{app:mem_formulas}); GiB is total matrix-optimizer state at 70B. '
        r'Times (s) are ordinary step / refresh step / cycle mean, extrapolated from 2 measured blocks (7B) or 1 block (70B) on one GPU, '
        r'synthetic gradients, no sharding; ---: not benchmarked. For ProcrustesSOAP the refresh entry is a panel refresh; its full reset every 50 steps is counted in the mean. '
        r'The 1-sided Coupled KL-Shampoo row is from a rerun of the benchmark (\cref{tab:timing_app}).}'
    )
    lines = HEADER + _table_open(
        '3.2pt', '1.16', cap, 'tab:systems_mem', r'@{}>{\raggedright\arraybackslash}Xcccc@{}', placement='t')
    lines += [
        r'Method & \shortstack{Elements ($\times P_{\mathrm{mat}}$)\\1.2B / 7B / 70B} & \shortstack{70B state\\(GiB)} & '
        r'\shortstack{7B optimizer time (s)\\ordinary / refresh / mean} & \shortstack{70B optimizer time (s)\\ordinary / refresh / mean} \\',
        r'\midrule',
    ]
    for key, arm, label in rows:
        ratios = ' / '.join(f"{sc[s][key]['state_elem_ratio']:.2f}" for s in ('1.2b', '7b', '70b'))
        lines.append(
            f"{label} & {ratios} & {sc['70b'][key]['gib_analytic']:.0f} & {trio(s7, arm)} & {trio(s70, arm)} \\\\"
        )
    return '\n'.join(lines + _table_close())


def render_tab_kl_lr_control(m: dict[str, Any]) -> str:
    d = m['exp_417m']
    cap = (
        r'\caption{\textbf{Full-horizon learning-rate control for coupled KL-Shampoo at 417M} (32{,}000 steps, seeds 206 and 207). '
        r'Dev and held-out CE are seed means ($\pm$ SD); $\Delta$: paired held-out difference to the same method at $1.8\mathrm{e}{-3}$, the rate chosen on short runs (evaluation SE in brackets). '
        r'The 1-sided method is best at $1.8\mathrm{e}{-3}$ on both seeds and was not run at $0.9\mathrm{e}{-3}$. The dense method is best at $0.9\mathrm{e}{-3}$ on both seeds, the lowest rate tested, so its optimum is not bracketed from below; '
        r'its held-out gain per step down in rate shrinks from $0.004$ to $0.003$ to $0.001$. Per-seed values are in \Cref{tab:per_seed_417m}.}'
    )
    lines = HEADER + _table_open('5.0pt', '1.12', cap, 'tab:kl_lr_control', r'@{}>{\raggedright\arraybackslash}Xcccc@{}', placement='t')
    lines.append(r'Method & \shortstack{Matrix\\learning rate} & Dev CE & Held-out CE & \shortstack{$\Delta$ vs.\\$1.8\mathrm{e}{-3}$} \\')
    for method, keys in KL_LR_CONTROL_417M.items():
        lines.append(r'\midrule')
        best_dev = min(d[k]['dev_mean'] for k in keys)
        for i, k in enumerate(keys):
            r = d[k]
            mant = f"{r['lr'] * 1e3:.1f}"
            dev_s = f"{r['dev_mean']:.4f}"
            if abs(r['dev_mean'] - best_dev) < 5e-9:
                dev_s = rf'\textbf{{{dev_s}}}'
            delta_s = 'ref.' if k == KL_GRID_KEY_417M[method] else fmt_delta(r['paired_delta_same_method_grid'], False)
            lines.append(
                f"{method if i == 0 else ''} & ${mant}\\mathrm{{e}}{{-3}}$ & {dev_s}\\,{{\\scriptsize$\\pm${r['dev_sd']:.4f}}} & "
                f"{r['sealed_mean']:.4f}\\,{{\\scriptsize$\\pm${r['sealed_sd']:.4f}}} & {delta_s} \\\\"
            )
    return '\n'.join(lines + _table_close())


def render_per_seed_appendix(m: dict[str, Any]) -> str:
    def _one_scale(scale_lbl: str, main_key: str, arch_key: str, label: str, extra_note: str) -> list[str]:
        out: list[str] = [
            r'\begin{table}[t]',
            r'\centering',
            r'\scriptsize',
            r'\setlength{\tabcolsep}{2.6pt}',
            r'\renewcommand{\arraystretch}{1.08}',
            rf'\caption{{\textbf{{Per-seed results, {scale_lbl} FineWeb-Edu (including archived variants).}} '
            r'FQ Dev CE: mean dev CE over the final training quarter; WS: number of GPUs; Repairs: rejected panel updates / Householder QR fallbacks / sketch fallbacks. '
            rf'Every run recorded zero compiler graph breaks. {extra_note}}}',
            rf'\label{{{label}}}',
            r'\begin{tabularx}{\linewidth}{@{}>{\raggedright\arraybackslash}Xccccccc@{}}',
            r'\toprule',
            r'Optimizer & Seed & WS & \shortstack{Dev\\CE} & \shortstack{FQ Dev\\CE} & '
            r'\shortstack{Held-Out CE\\(eval SE)} & \shortstack{State\\$\times P_{\mathrm{mat}}$ / MiB} & '
            r'Repairs \\',
            r'\midrule',
        ]
        for key, agg in m[main_key].items():
            if key == 'muon':  # kept in the manifest, not shown in the paper
                continue
            for ps in agg['per_seed']:
                fb = ps['fallbacks']
                fb_s = f"{fb.get('proc', 0)}/{fb.get('qr', 0)}/{fb.get('refresh', 0)}"
                out.append(
                    f"{agg['label']} & {ps['seed']} & {ps['world_size']} & {ps['final_dev_ce']:.4f} & "
                    f"{ps['fq_dev_ce']:.4f} & {ps['sealed_ce']:.4f} ({ps['sealed_se']:.4f}) & "
                    f"{agg['state_elem_ratio']:.2f}$\\times$ / {ps['mat_mb']:.0f} & {fb_s} \\\\"
                )
        out.append(r'\midrule')
        for agg in m[arch_key].values():
            for ps in agg['per_seed']:
                fb = ps['fallbacks']
                fb_s = f"{fb.get('proc', 0)}/{fb.get('qr', 0)}/{fb.get('refresh', 0)}"
                out.append(
                    f"{agg['label']}$^*$ & {ps['seed']} & {ps['world_size']} & {ps['final_dev_ce']:.4f} & "
                    f"{ps['fq_dev_ce']:.4f} & {ps['sealed_ce']:.4f} ({ps['sealed_se']:.4f}) & "
                    f"{agg['state_elem_ratio']:.2f}$\\times$ / {ps['mat_mb']:.0f} & {fb_s} \\\\"
                )
        out += [r'\bottomrule', r'\end{tabularx}', r'\end{table}', '']
        return out

    lines = ['% Auto-generated per-seed appendix tables (placed inside Appendix E by the main text).']
    lines += _one_scale(
        '124M', 'exp_124m', 'exp_124m_archived', 'tab:per_seed',
        r'Archived rows ($^*$) record earlier dual-cap ($w=256$), Zero-$V$, and 400-step warmup runs omitted from \Cref{tab:124m}.',
    )
    lines += _one_scale(
        '417M', 'exp_417m', 'exp_417m_archived', 'tab:per_seed_417m',
        r'Archived rows ($^*$) record earlier dual-cap ($w=256$) Dense-$V$ runs omitted from \Cref{tab:417m}.',
    )
    return '\n'.join(lines)


# =============================================================================
# 6. Main
# =============================================================================
def _json_default(o: Any) -> Any:
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    raise TypeError(type(o))


def print_summary(m: dict[str, Any]) -> None:
    ma = m['memory_accounting']
    print('P_mat:', {k: f'{v / 1e6:.3f}M' for k, v in ma['p_mat'].items()})
    for exp in ('exp_124m', 'exp_417m'):
        print(f'--- {exp} ---')
        for k, r in m[exp].items():
            t = r['timing']
            print(f"  {r['label']:40s} CE={r['sealed_mean']:.4f} elem={r['state_elem_ratio']:.2f}x B/p={r['bytes_per_param']:.2f} "
                  f"err={100 * r['state']['rel_err_vs_measured']:+.4f}% ord/ref={t['opt_ord_ms']}/{t['opt_ref_ms']} "
                  f"opt/step={t['opt_mean_ms']:.1f}/{t['step_ms']:.0f} ({t['opt_pct']:.1f}%) hours={t['est_1gpu_hours']:.2f}")
    for exp in ('exp_124m', 'exp_417m'):
        print(f'--- {exp}: derived ---')
        for k, r in m[exp].items():
            if k == 'adamw':
                continue
            ra = r['reach_adamw']
            print(f"  {k:24s} reach AdamW final dev CE at {100 * ra['frac_steps_mean']:.1f}% of steps "
                  f"({ra['frac_time_vs_adamw']:.3f}x AdamW run time; brackets {ra['eval_brackets_by_seed'][0]}); "
                  f"share of Dense KL gain {100 * r['gain_frac_of_dense_kl']:.1f}%")
    for exp in ('exp_417m_ladder', 'exp_417m_algo_4k', 'exp_wide4k'):
        print(f'--- {exp} ---')
        for k, r in m[exp].items():
            print(f"  {k:42s} dev={r['final_dev_ce']:.4f} elem={r['state_elem_ratio']:.2f}x B/p={r['bytes_per_param']:.2f} err={100 * r['state']['rel_err_vs_measured']:+.4f}%")
    print('--- scale (elem x P_mat / B/p / GiB) ---')
    for key in ma['scale']['70b']:
        print('  ' + f'{key:26s}' + '  '.join(
            f"{s}: {ma['scale'][s][key]['state_elem_ratio']:.2f}x/{ma['scale'][s][key]['bytes_per_param']:.2f}/{ma['scale'][s][key]['gib_analytic']:.2f}"
            for s in ('1.2b', '7b', '70b')))
    all_exps = ('exp_124m', 'exp_124m_archived', 'exp_417m', 'exp_417m_archived', 'exp_417m_ladder', 'exp_417m_algo_4k', 'exp_wide4k')
    n_checked = len(ma['systems_full_models']) + sum(len(m[e]) for e in all_exps)
    worst = max(
        [abs(v['rel_err_vs_measured']) for v in ma['systems_full_models'].values()]
        + [abs(r['state']['rel_err_vs_measured']) for e in all_exps for r in m[e].values()]
    )
    print(f'State cross-check: {n_checked} measured arms, worst |rel err| = {100 * worst:.5f}% (< {100 * REL_TOL:.1f}% asserted)')


def main() -> None:
    manifest = build_all()
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, default=_json_default) + '\n')
    SEC_DIR.mkdir(parents=True, exist_ok=True)
    outputs = {
        'tab_124m_generated.tex': render_tab_124m(manifest),
        'tab_417m_generated.tex': render_tab_417m(manifest),
        'tab_abl_tracking_generated.tex': render_tab_abl_tracking(manifest),
        'tab_abl_lowrank_generated.tex': render_tab_abl_lowrank(manifest),
        'tab_timing_appendix_generated.tex': render_tab_timing_appendix(manifest),
        'tab_wide_appendix_generated.tex': render_tab_wide_appendix(manifest),
        'tab_transport_appendix_generated.tex': render_tab_transport_appendix(manifest),
        'tab_systems_generated.tex': render_tab_systems(manifest),
        'appendix_per_seed_generated.tex': render_per_seed_appendix(manifest),
        'tab_kl_lr_control_generated.tex': render_tab_kl_lr_control(manifest),
    }
    for fname, content in outputs.items():
        (SEC_DIR / fname).write_text(content)
    for stale in (LEGACY_TABLES_TEX_PATH, SEC_DIR / 'tab_ladder_wide_generated.tex'):
        if stale.exists():
            stale.unlink()
    print_summary(manifest)
    print(f'Wrote {MANIFEST_PATH} and {len(outputs)} generated table files in {SEC_DIR}')


if __name__ == '__main__':
    main()
