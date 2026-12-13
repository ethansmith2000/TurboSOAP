"""Singular values of the ProcrustesSOAP panel overlap M_o = Q_1^T U_1 during a short 124M run.

New measurement (2026-12-12). It backs the statement in the paper (Section 3.4,
Appendix C) about how the overlap's singular values are distributed. Nothing in
procrustes_soap.py or train_fineweb.py is edited: this wrapper patches the two
"get or build panel runner" methods so that, right before each panel refresh, it
recomputes M_o from the optimizer state the refresh is about to use (read-only),
exactly as the refresh does (TF32-allowed Z_1 = C Q_1, strict-FP32 shifted
Cholesky-QR), and stores svdvals(M_o). An FP64 reference (FP64 product, Householder
QR) is stored next to it to separate real subspace change from FP32 rounding.

Usage (one GPU):
    python -B benchmarks/probe_panel_overlap_sv.py --probe-out <dir> -- <train_fineweb.py args>
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# Paper launch environment; must be set before torch loads.
for _k, _v in (
    ('CUBLAS_WORKSPACE_CONFIG', ':4096:8'), ('OMP_NUM_THREADS', '4'), ('MKL_NUM_THREADS', '4'),
    ('OPENBLAS_NUM_THREADS', '1'), ('TORCHINDUCTOR_COMPILE_THREADS', '2'),
):
    os.environ.setdefault(_k, _v)

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import procrustes_soap as ps  # noqa: E402

RECORDS: list[dict] = []
SVALS: list[np.ndarray] = []
SVALS64: list[np.ndarray] = []


@torch.no_grad()
def _measure(opt, gi: int, axis: str, cov: torch.Tensor, q: torch.Tensor, scores: torch.Tensor,
             compute_dt, step: int) -> None:
    k = ps._panel_width(q.shape[-1], opt.panel_frac)
    if k == 0:
        return
    assert ps._explorer_k_head(k, opt.explorer_frac) == 0, 'probe assumes explorer_frac = 0'
    prev = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = opt.tf32_z1
        order, q1_f, _, z1 = ps._panel_stage1_z1(cov, q, scores, k, compute_dt)
        torch.backends.cuda.matmul.allow_tf32 = False
        u1, ok_qr, _ = ps.cholqr_shifted_guarded(z1, passes=opt.qr_passes, orth_tol=opt.orth_tol)
        m_ov = torch.bmm(q1_f.transpose(-1, -2), u1)
        # Left singular vectors live in old-panel coordinates (columns sorted by score, best first).
        a, sv, _ = torch.linalg.svd(m_ov.double().cpu())
        # FP64 reference from the same stored (C, Q): exact product, Householder QR.
        q1_64 = q1_f.double()
        u64 = torch.linalg.qr(torch.bmm(cov.double(), q1_64)).Q
        sv64 = torch.linalg.svdvals(torch.bmm(q1_64.transpose(-1, -2), u64).cpu())
        # Attribution of small sigma (added after the first 1,000-step run; does not change the measurements above):
        # (a) strict-IEEE FP32 product + the same FP32 Cholesky-QR; (b) FP64 product + the same FP32 Cholesky-QR.
        z_ieee = torch.bmm(cov.float(), q1_f)  # allow_tf32 is False here
        u_a, _, _ = ps.cholqr_shifted_guarded(z_ieee, passes=opt.qr_passes, orth_tol=opt.orth_tol)
        smin_a = torch.linalg.svdvals(torch.bmm(q1_f.transpose(-1, -2), u_a).double().cpu())[:, -1]
        u_b, _, _ = ps.cholqr_shifted_guarded(torch.bmm(cov.double(), q1_64).float(), passes=opt.qr_passes,
                                              orth_tol=opt.orth_tol)
        smin_b = torch.linalg.svdvals(torch.bmm(q1_f.transpose(-1, -2), u_b).double().cpu())[:, -1]
        col = z1.norm(dim=-2)
        col_ratio = (col.amin(-1) / col.amax(-1)).cpu()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev
    tail = max(1, k // 8)  # last eighth of the panel = lowest-scored kept columns
    mass_tail = (a[..., -tail:, -1] ** 2).sum(-1)  # weight of the sigma_min direction on those columns
    RECORDS.append(dict(
        step=int(step), group=int(gi), axis=axis, lanes=int(q.shape[0]), dim=int(q.shape[-1]), k=int(k),
        ok_qr=[bool(x) for x in ok_qr.cpu()], sigma_min_tail_mass=[float(x) for x in mass_tail],
        sigma_min_ieee_fp32_product=[float(x) for x in smin_a],
        sigma_min_fp64_product_fp32_cholqr=[float(x) for x in smin_b],
        z1_min_over_max_column_norm=[float(x) for x in col_ratio],
    ))
    SVALS.append(sv.numpy().astype(np.float64))
    SVALS64.append(sv64.numpy().astype(np.float64))


_orig_1s = ps.ProcrustesSOAP._get_or_build_one_sided_proc_runner
_orig_2s = ps.ProcrustesSOAP._get_or_build_proc_runner


def _hook_1s(self, gi, group, s):
    side = group['precond_mode']
    scores = s['v'].float().sum(-1 if side == 'left' else -2)
    _measure(self, gi, side, s['c'], s['q'], scores, group['compute_dtype'], int(s['age'].item()))
    return _orig_1s(self, gi, group, s)


def _hook_2s(self, gi, group, s):
    m_s, v_s, cl_s, cr_s, ql_s, qr_s = (s[k] for k in ps.STATE_KEYS)
    step = int(s['age'].item()) if 'age' in s else -1
    _measure(self, gi, 'left', cl_s, ql_s, v_s.float().sum(-1), group['compute_dtype'], step)
    _measure(self, gi, 'right', cr_s, qr_s, v_s.float().sum(-2), group['compute_dtype'], step)
    return _orig_2s(self, gi, group, s)


def _q(x: np.ndarray, ps_=(0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0)) -> dict:
    return {f'p{int(round(100 * p)):02d}' if p < 1 else 'max': float(np.quantile(x, p)) for p in ps_} | {'min': float(x.min())}


def _summarize(sel: list[int]) -> dict:
    if not sel:
        return {}
    allv = np.concatenate([SVALS[i].ravel() for i in sel])
    all64 = np.concatenate([SVALS64[i].ravel() for i in sel])
    smin = np.concatenate([SVALS[i][:, -1] for i in sel])
    smin64 = np.concatenate([SVALS64[i][:, -1] for i in sel])
    per_refresh = {f'n_below_{t:g}': np.concatenate([(SVALS[i] < t).sum(-1) for i in sel]) for t in (0.5, 0.1, 1e-2, 1e-3)}
    per_refresh64 = {f'n_below_{t:g}': np.concatenate([(SVALS64[i] < t).sum(-1) for i in sel]) for t in (0.5, 0.1, 1e-2, 1e-3)}
    tail_mass = np.concatenate([np.asarray(RECORDS[i]['sigma_min_tail_mass']) for i in sel])
    ks = sorted({RECORDS[i]['k'] for i in sel})

    def counts(d):
        return {name: dict(mean=float(c.mean()), median=float(np.median(c)), p95=float(np.quantile(c, 0.95)),
                           max=int(c.max()), frac_refreshes_with_any=float((c > 0).mean())) for name, c in d.items()}

    attribution = {}
    if all('sigma_min_ieee_fp32_product' in RECORDS[i] for i in sel):
        sa = np.concatenate([np.asarray(RECORDS[i]['sigma_min_ieee_fp32_product']) for i in sel])
        sb = np.concatenate([np.asarray(RECORDS[i]['sigma_min_fp64_product_fp32_cholqr']) for i in sel])
        cr = np.concatenate([np.asarray(RECORDS[i]['z1_min_over_max_column_norm']) for i in sel])
        attribution = dict(
            frac_refreshes_sigma_min_below_0p1=dict(
                as_run_tf32_product=float((smin < 0.1).mean()), ieee_fp32_product=float((sa < 0.1).mean()),
                fp64_product_fp32_cholqr=float((sb < 0.1).mean()), fp64_reference=float((smin64 < 0.1).mean())),
            sigma_min_quantiles=dict(ieee_fp32_product=_q(sa), fp64_product_fp32_cholqr=_q(sb)),
            z1_min_over_max_column_norm=_q(cr),
            z1_column_ratio_when_sigma_min_below_0p1=_q(cr[smin < 0.1]) if (smin < 0.1).any() else None,
        )
    return dict(
        attribution_of_small_sigma=attribution,
        n_panel_refreshes=int(smin.size), n_singular_values=int(allv.size), panel_widths=ks,
        all_sigma=dict(quantiles=_q(allv), frac_in_0p93_1=float((allv >= 0.93).mean()),
                       frac_above_0p99=float((allv >= 0.99).mean()), frac_below_0p5=float((allv < 0.5).mean()),
                       frac_below_0p1=float((allv < 0.1).mean())),
        all_sigma_fp64_reference=dict(quantiles=_q(all64), frac_in_0p93_1=float((all64 >= 0.93).mean())),
        sigma_min_per_refresh=_q(smin), sigma_min_per_refresh_fp64_reference=_q(smin64),
        small_sigma_count_per_refresh=counts(per_refresh),
        small_sigma_count_per_refresh_fp64_reference=counts(per_refresh64),
        sigma_min_direction_mass_on_last_eighth_of_panel=dict(
            mean=float(tail_mass.mean()), median=float(np.median(tail_mass)),
            note='uniform would be about 0.125; left singular vector of sigma_min in old-panel coordinates, '
                 'columns sorted by score (best first)'),
        frac_cholqr_ok=float(np.mean([x for i in sel for x in RECORDS[i]['ok_qr']])),
    )


def main() -> None:
    argv = sys.argv[1:]
    assert argv[:1] == ['--probe-out'] and argv[2:3] == ['--'], __doc__
    out = Path(argv[1])
    out.mkdir(parents=True, exist_ok=True)
    train_args = argv[3:]

    ps.ProcrustesSOAP._get_or_build_one_sided_proc_runner = _hook_1s
    ps.ProcrustesSOAP._get_or_build_proc_runner = _hook_2s
    import train_fineweb as tf  # binds the patched class

    try:
        tf.main(train_args)
    finally:
        steps = np.array([r['step'] for r in RECORDS])
        idx_all = list(range(len(RECORDS)))
        result = dict(
            what='singular values of the ProcrustesSOAP panel overlap M_o = Q_1^T U_1, measured right before each panel refresh',
            measured_on='2026-12-12', script='benchmarks/probe_panel_overlap_sv.py',
            train_args=train_args, launch_env={k: os.environ.get(k) for k in (
                'CUBLAS_WORKSPACE_CONFIG', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                'TORCHINDUCTOR_COMPILE_THREADS')},
            torch=torch.__version__, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            method='FP32 as in the refresh (TF32-allowed C Q_1, strict-FP32 shifted Cholesky-QR, 3 passes); '
                   'FP64 reference = FP64 product + Householder QR from the same stored C and BF16 Q',
            steps_covered=[int(steps.min()), int(steps.max())] if len(steps) else None,
            overall=_summarize(idx_all),
            by_axis_dim={f"{a}_d{d}": _summarize([i for i in idx_all if RECORDS[i]['axis'] == a and RECORDS[i]['dim'] == d])
                         for a, d in sorted({(r['axis'], r['dim']) for r in RECORDS})},
            by_phase={name: _summarize([i for i in idx_all if lo <= RECORDS[i]['step'] < hi])
                      for name, lo, hi in (('steps_1_244', 0, 245), ('warmup_1_200', 0, 201),
                                           ('steps_201_1000', 201, 1001), ('steps_1001_plus', 1001, 10 ** 9))},
        )
        (out / 'panel_overlap_sv_summary.json').write_text(json.dumps(result, indent=1))
        np.savez_compressed(
            out / 'panel_overlap_sv_raw.npz',
            **{f'sv_{i:05d}': SVALS[i].astype(np.float32) for i in idx_all},
            **{f'sv64_{i:05d}': SVALS64[i].astype(np.float32) for i in idx_all},
            meta=np.array(json.dumps(RECORDS)),
        )
        print(f'PROBE wrote {out}/panel_overlap_sv_summary.json ({len(RECORDS)} batched refresh records)')


if __name__ == '__main__':
    main()
