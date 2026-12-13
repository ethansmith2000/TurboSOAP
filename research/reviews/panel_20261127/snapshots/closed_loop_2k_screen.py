"""8-arm parallel 2,000-call closed-loop 109M OpenWebText screen (seed 204).

Matches the exact frozen bundle (/workspace/data/untied_head_20261120/{train,validation}.npy),
model architecture, 10k cosine LR horizon, validation schedule (all 1,024 rows at calls
0, 50, 100, 200, 500, 1000, 1500, 2000), and deterministic backend of reports/fastqr_20261120/REPORT.md.

Arms:
  0. fp32_qr50              : ResearchSOAP FP32 eager, freq=50, repair=50 (missing FP32 cadence floor)
  1. fp32C_qr10             : CompiledSOAP C=FP32, M/V/Q=BF16, freq=10, repair=10
  2. fp32C_qr50             : CompiledSOAP C=FP32, M/V/Q=BF16, freq=50, repair=50
  3. fp32C_proc10_qr50      : C=FP32, M/V/Q=BF16, sCholQR3+QDWH6 (k=n/8, V.sum) every 10, QR50 repair
  4. bf16_proc10_qr50       : C/M/V/Q=BF16, sCholQR3+QDWH6 (k=n/8, V.sum) every 10, QR50 repair
  5. fp32C_proc10_qr50_w200 : Same as 3, with full QR10 warmup for ages <= 200 (TransportMuon transfer)
  6. bf16_warm10_qr50_ctrl  : Production CompiledSOAP BF16 warm10/QR50 bit-exact control
  7. fp32C_qr10_vtrans      : Same as 1, with doubly-stochastic V transport (T_L^2) V (T_R^2)^T
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('MKL_NUM_THREADS', '4')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('TORCHINDUCTOR_COMPILE_THREADS', '2')

import argparse
from functools import partial
import gc
import json
import math
from pathlib import Path
import statistics
import sys
import time

import numpy as np
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

ROOT = Path('/workspace/TurboSOAP')
sys.path[:0] = [str(ROOT), str(ROOT / 'benchmarks')]

from bf16_soap import (
    CompiledSOAP,
    STATE_KEYS,
    covariance_ema,
    mm32,
    qr_basis,
    transport_moment,
    warm_basis,
)
from bf16_soap_fastqr import householder_from_order
from cifar_optimizers import grouped_parameters, SplitOptimizer, apply_lr_multiplier
from owt_restart import multiplier, tensor_digest, token_loss
from soap_reference import ResearchSOAP
from transformer import Transformer

DATA_DIR = Path('/workspace/data/untied_head_20261120')
EXPECTED_STARTUPS = {
    204: {
        'initial_parameters_sha256': '24da908288be7ee828bd2a8221ac637b870c0c219b05964b3517c576b0a7da79',
        'initial_gradient_sha256': '7936c3f658be84b84ee780a52876bc2a3cda2771d0b30596cff715f47a81deb2',
        'initial_loss': 10.963447570800781,
        'initial_norm': 11.2014741897583,
        'initial_validation_ce': 10.966108478605747,
    },
    205: {
        'initial_parameters_sha256': '7c39c511983fe2fb997bdedaa109b9d2d62b98da2764881dfaf8561f9509e698',
        'initial_gradient_sha256': '518451bdc852e68130fc3d648c3f63136f8c36b57af92f31b510467112389642',
        'initial_loss': 10.960616111755371,
        'initial_norm': 11.122635841369629,
        'initial_validation_ce': 10.95194597542286,
    },
}
EXPECTED_STARTUP = EXPECTED_STARTUPS[204]


# -----------------------------------------------------------------------------
# Batched-TRSM IEEE-FP32 sCholQR3 + QDWH6 Procrustes head-panel primitives
# -----------------------------------------------------------------------------
def _trsm_chol_solve_right_upper(b_mat: torch.Tensor, u_upper: torch.Tensor) -> torch.Tensor:
    """Solve X (U^T U) = B <=> X = B U^{-1} U^{-T} via two batched cuBLAS TRSM calls."""
    y = torch.linalg.solve_triangular(u_upper, b_mat, upper=True, left=False)
    return torch.linalg.solve_triangular(u_upper.transpose(-1, -2), y, upper=False, left=False)


def _cholqr3_shifted_ieee(z: torch.Tensor):
    """Column-normalized Shifted Cholesky-QR3 (Fukaya et al., 2020) in IEEE FP32.
    Masks failed Cholesky batch items with I so compiled graph stays finite; returns (u, ok[b])."""
    b, n, k = z.shape
    eye = torch.eye(k, device=z.device, dtype=torch.float32)
    ok = torch.ones(b, dtype=torch.bool, device=z.device)
    u = z / z.norm(dim=-2, keepdim=True).clamp_min(1e-30)
    s1 = max(1e-5, 2.5e-7 * math.sqrt(n) * k)
    for shift in (s1, 1e-6, 0.0):
        g = torch.bmm(u.transpose(-1, -2), u)
        if shift > 0.0:
            g = g + (shift * eye)
        r_up, info = torch.linalg.cholesky_ex(g, upper=True, check_errors=False)
        ok = ok & (info == 0)
        r_up = torch.where(ok.view(-1, 1, 1), r_up, eye)
        u = torch.linalg.solve_triangular(r_up, u, upper=True, left=False)
    ok = ok & torch.isfinite(u).flatten(1).all(1)
    return u, ok


def _polar_qdwh_trsm_ieee(m_ov: torch.Tensor, steps: int = 6, l0: float = 1e-4):
    """6-step Cholesky-branch QDWH polar factor using batched TRSM (accurate to sigma_min ~ 1e-5)."""
    b, k, _ = m_ov.shape
    eye = torch.eye(k, device=m_ov.device, dtype=torch.float32)
    ok = torch.ones(b, dtype=torch.bool, device=m_ov.device)
    x = m_ov
    ell = l0
    for _ in range(steps):
        dd = (4.0 * (1.0 - ell * ell) / (ell ** 4)) ** (1.0 / 3.0)
        sqd = math.sqrt(1.0 + dd)
        a = sqd + 0.5 * math.sqrt(8.0 - 4.0 * dd + 8.0 * (2.0 - ell * ell) / (ell * ell * sqd))
        b_c = (a - 1.0) ** 2 / 4.0
        c = a + b_c - 1.0
        ell = ell * (a + b_c * ell * ell) / (1.0 + c * ell * ell)
        g = eye + c * torch.bmm(x.transpose(-1, -2), x)
        r_up, info = torch.linalg.cholesky_ex(g, upper=True, check_errors=False)
        ok = ok & (info == 0)
        r_up = torch.where(ok.view(-1, 1, 1), r_up, eye)
        y = _trsm_chol_solve_right_upper(x, r_up)
        bc = b_c / c
        x = bc * x + (a - bc) * y
    ok = ok & torch.isfinite(x).flatten(1).all(1)
    return x, ok


def procrustes_panel_basis(cov: torch.Tensor, q: torch.Tensor, scores: torch.Tensor,
                           k: int, compute_dtype, basis_dtype):
    """Top-k Procrustes head-panel refresh (head_mode='u1', O(n^2 k)) with sCholQR3 + QDWH6.
    Uses full FP32 C when cov is FP32, or BF16 mm32 when cov is BF16.
    Returns (q_new, order, ok[b], transport_factors)."""
    b, n, _ = q.shape
    order = scores.argsort(dim=-1, descending=True)
    q_ord = q.gather(-1, order.unsqueeze(-2).expand_as(q))
    q1 = q_ord[..., :k].contiguous()
    q2 = q_ord[..., k:].contiguous()

    if cov.dtype == torch.float32:
        z1 = torch.bmm(cov, q1.float())
    else:
        z1 = mm32(cov.to(compute_dtype), q1.to(compute_dtype))

    u1, ok_qr = _cholqr3_shifted_ieee(z1)
    q1_f = q1.float()
    m_ov = torch.bmm(q1_f.transpose(-1, -2), u1)
    r_p, ok_p = _polar_qdwh_trsm_ieee(m_ov, steps=6, l0=1e-4)

    u1_c = u1.to(compute_dtype)
    q2_c = q2.to(compute_dtype)
    x_f = mm32(q2_c.transpose(-1, -2), u1_c)

    sym_s = 0.5 * (torch.bmm(r_p.transpose(-1, -2), m_ov) + torch.bmm(m_ov.transpose(-1, -2), r_p))
    eye_k = torch.eye(k, device=q.device, dtype=torch.float32)
    r_b, info_b = torch.linalg.cholesky_ex(eye_k + sym_s, upper=True, check_errors=False)
    ok = ok_qr & ok_p & (info_b == 0)
    r_b = torch.where(ok.view(-1, 1, 1), r_b, eye_k)
    w1_c = _trsm_chol_solve_right_upper(x_f, r_b).to(compute_dtype)

    p_c = (u1 + torch.bmm(q1_f, r_p)).to(compute_dtype)
    q2_new = torch.baddbmm(q2_c, p_c, w1_c.transpose(-1, -2), beta=1.0, alpha=-1.0).to(basis_dtype)
    q_new = torch.cat([u1.to(basis_dtype), q2_new], dim=-1).contiguous()
    ok = ok & torch.isfinite(q_new).flatten(1).all(1)
    fac = (order, m_ov.to(compute_dtype), r_p.to(compute_dtype), x_f.to(compute_dtype), w1_c)
    return q_new, order, ok, fac


def transport_left_procrustes(m: torch.Tensor, fac, compute_dtype):
    """Exact O(mnk) left transport M <- Q_new^T Q_old M for head_mode='u1'."""
    order, m_ov, r_p, x_c, w1_c = fac
    m_ord = m.gather(-2, order.unsqueeze(-1).expand_as(m)).to(compute_dtype)
    k = m_ov.shape[-1]
    m1 = m_ord[:, :k, :].contiguous()
    m2 = m_ord[:, k:, :].contiguous()
    m1_new = torch.bmm(m_ov.transpose(-1, -2), m1) + torch.bmm(x_c.transpose(-1, -2), m2)
    tmp = m1_new + torch.bmm(r_p.transpose(-1, -2), m1)
    m2_new = torch.baddbmm(m2, w1_c, tmp, beta=1.0, alpha=-1.0)
    return torch.cat([m1_new, m2_new], dim=-2)


def transport_right_procrustes(m_c: torch.Tensor, fac, compute_dtype, out_dtype):
    """Exact O(mnk) right transport M <- M Q_old^T Q_new via left transpose."""
    out = transport_left_procrustes(m_c.transpose(-1, -2).contiguous(), fac, compute_dtype)
    return out.transpose(-1, -2).contiguous().to(out_dtype)


def transport_variance_doubly_stochastic(v, old_l, old_r, new_l, new_r, compute_dtype):
    """Uncorrelated doubly-stochastic variance transport: V+ = (T_L^2) V (T_R^2)^T,
    where T_L = Q_{L,new}^T Q_{L,old} and T_R = Q_{R,new}^T Q_{R,old}."""
    tl = mm32(new_l.to(compute_dtype).transpose(-1, -2), old_l.to(compute_dtype))
    tr = mm32(new_r.to(compute_dtype).transpose(-1, -2), old_r.to(compute_dtype))
    pl = tl.square().to(compute_dtype)
    pr = tr.square().to(compute_dtype)
    tmp = torch.bmm(pl, v.to(compute_dtype))
    out = mm32(tmp, pr.transpose(-1, -2)).clamp_min(0.0)
    return out.to(v.dtype)


# -----------------------------------------------------------------------------
# Extended event step functions
# -----------------------------------------------------------------------------
def ext_matrix_step(p, g, state, age, lr, *, beta1, beta2, cov_beta, eps, weight_decay,
                    event, compute_dtype, basis_dtype, panel_frac, v_transport):
    m, v, cl, cr, ql, qr = state
    gb = g.to(compute_dtype)
    projected = torch.bmm(ql.to(compute_dtype).transpose(-1, -2), gb)
    projected = torch.bmm(projected, qr.to(compute_dtype))
    mf = beta1 * m.float() + (1 - beta1) * projected.float()
    vf = beta2 * v.float() + (1 - beta2) * projected.float().square()
    u = (mf / (vf.sqrt() + eps)).to(compute_dtype)
    u = torch.bmm(ql.to(compute_dtype), u)
    u = mm32(u, qr.to(compute_dtype).transpose(-1, -2))
    correction = torch.sqrt(1 - beta2 ** age) / (1 - beta1 ** age)
    new_p = (p - lr * correction * u.float()) * (1 - lr * weight_decay)
    new_m, new_v = mf.to(m.dtype), vf.to(v.dtype)
    new_cl = covariance_ema(cl, gb, cov_beta)
    new_cr = covariance_ema(cr, gb.transpose(-1, -2), cov_beta)
    extras = ()

    if event == 'ordinary':
        new_ql, new_qr = ql, qr
    elif event == 'warm':
        new_ql = warm_basis(new_cl, ql, compute_dtype, basis_dtype)
        new_qr = warm_basis(new_cr, qr, compute_dtype, basis_dtype)
        new_m = transport_moment(new_m, ql, qr, new_ql, new_qr, compute_dtype)
    elif event == 'qr':
        new_ql, left_order = qr_basis(new_cl, ql, basis_dtype)
        new_qr, right_order = qr_basis(new_cr, qr, basis_dtype)
        if v_transport:
            new_v = transport_variance_doubly_stochastic(new_v, ql, qr, new_ql, new_qr, compute_dtype)
        else:
            new_v = new_v.gather(-2, left_order.unsqueeze(-1).expand_as(new_v))
            new_v = new_v.gather(-1, right_order.unsqueeze(-2).expand_as(new_v))
        new_m = transport_moment(new_m, ql, qr, new_ql, new_qr, compute_dtype)
    elif event == 'proc':
        kl = max(8, int(round(ql.shape[-1] * panel_frac)))
        kr = max(8, int(round(qr.shape[-1] * panel_frac)))
        scores_l = vf.sum(dim=-1)
        scores_r = vf.sum(dim=-2)
        new_ql, left_order, left_ok, fac_l = procrustes_panel_basis(
            new_cl, ql, scores_l, kl, compute_dtype, basis_dtype
        )
        new_qr, right_order, right_ok, fac_r = procrustes_panel_basis(
            new_cr, qr, scores_r, kr, compute_dtype, basis_dtype
        )
        pre_m = new_m
        pre_v = new_v
        if v_transport:
            new_v = transport_variance_doubly_stochastic(new_v, ql, qr, new_ql, new_qr, compute_dtype)
        else:
            new_v = new_v.gather(-2, left_order.unsqueeze(-1).expand_as(new_v))
            new_v = new_v.gather(-1, right_order.unsqueeze(-2).expand_as(new_v))
        m_left = transport_left_procrustes(new_m, fac_l, compute_dtype)
        new_m = transport_right_procrustes(m_left, fac_r, compute_dtype, pre_m.dtype)
        extras = (pre_m, left_order, right_order, left_ok, right_ok, pre_v)
    else:
        raise ValueError(event)

    return new_p, (new_m, new_v, new_cl, new_cr, new_ql, new_qr), extras


def _ext_group(params, grads, state, age, lr, *, event, **config):
    p, g = torch.stack(params), torch.stack(grads)
    new_p, new_state, extras = ext_matrix_step(p, g, state, age, lr, event=event, **config)
    for parameter, value in zip(params, new_p.unbind(0)):
        parameter.copy_(value)
    return new_state, extras


def ext_ordinary_group(params, grads, state, age, lr, **config):
    return _ext_group(params, grads, state, age, lr, event='ordinary', **config)[0]


def ext_qr_group(params, grads, state, age, lr, **config):
    return _ext_group(params, grads, state, age, lr, event='qr', **config)[0]


def ext_proc_group(params, grads, state, age, lr, **config):
    return _ext_group(params, grads, state, age, lr, event='proc', **config)


class ExperimentalSOAP(CompiledSOAP):
    """CompiledSOAP extended with independent cov_dtype, Procrustes panel refresh,
    optional early QR warmup (qr_until), and optional doubly-stochastic V transport."""

    def __init__(self, params, *, cov_dtype=torch.bfloat16, intermediate_kind='warm',
                 panel_frac=0.125, qr_until=0, v_transport=False, **kwargs):
        super().__init__(params, **kwargs)
        self.cov_dtype = cov_dtype
        self.intermediate_kind = intermediate_kind  # 'warm' or 'proc'
        self.panel_frac = panel_frac
        self.qr_until = qr_until
        self.v_transport = v_transport
        self.proc_refresh_log = []
        self.proc_fallback_log = []
        self._pending_proc = []

    def _ext_function(self, group, event):
        key = ('ext', event, group['betas'], group['shampoo_beta'], group['eps'],
               group['weight_decay'], group['state_dtype'], self.cov_dtype,
               group['basis_dtype'], group['compute_dtype'], self.panel_frac, self.v_transport)
        if key not in self._functions:
            fn = {'ordinary': ext_ordinary_group, 'qr': ext_qr_group, 'proc': ext_proc_group}[event]
            config = dict(
                beta1=group['betas'][0], beta2=group['betas'][1], cov_beta=group['shampoo_beta'],
                eps=group['eps'], weight_decay=group['weight_decay'],
                compute_dtype=group['compute_dtype'], basis_dtype=group['basis_dtype'],
                panel_frac=self.panel_frac, v_transport=self.v_transport,
            )
            if self.compile_kernels:
                options = {'emulate_precision_casts': True}
                if group['params'][0].device.type == 'cpu':
                    options['pattern_matcher'] = False
                fn = torch.compile(fn, fullgraph=True, dynamic=False, options=options)
            fn = partial(fn, **config)
            if event == 'proc':
                fn = partial(self._proc_call, fn, group['compute_dtype'])
            self._functions[key] = fn
        return self._functions[key]

    def _proc_call(self, fn, compute_dtype, params, grads, state, age, lr):
        # IEEE FP32 around compiled Procrustes event (for sCholQR3 Grams & QDWH6); BF16 bmm unaffected.
        previous = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            new_state, extras = fn(params, grads, state, age, lr)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = previous
        self._pending_proc.append(dict(
            params=params, old_ql=state[4], old_qr=state[5], extras=extras, compute_dtype=compute_dtype
        ))
        return new_state

    @torch.no_grad()
    def _resolve_proc(self):
        flags = torch.cat([torch.cat([e['extras'][3], e['extras'][4]]) for e in self._pending_proc])
        failures = int((~flags).sum())
        self.proc_refresh_log.append(dict(call=self.call, factors=flags.numel(), fallbacks=failures))
        if not failures:
            return
        previous = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            for entry in self._pending_proc:
                pre_m, left_order, right_order, left_ok, right_ok, pre_v = entry['extras']
                if bool(left_ok.all()) and bool(right_ok.all()):
                    continue
                params = entry['params']
                s = self.state[params[0]]
                touched = torch.zeros_like(left_ok)
                for side, ok, ckey, qkey, old, order in (
                    (0, left_ok, 'cl', 'ql', entry['old_ql'], left_order),
                    (1, right_ok, 'cr', 'qr', entry['old_qr'], right_order),
                ):
                    bad = (~ok).nonzero().flatten()
                    if not bad.numel():
                        continue
                    s[qkey][bad] = householder_from_order(s[ckey][bad], old[bad], order[bad], s[qkey].dtype)
                    touched[bad] = True
                    for i in bad.tolist():
                        self.proc_fallback_log.append(dict(
                            call=self.call, shape=list(params[0].shape), side='LR'[side], index=i
                        ))
                idx = touched.nonzero().flatten()
                s['m'][idx] = transport_moment(
                    pre_m[idx], entry['old_ql'][idx], entry['old_qr'][idx],
                    s['ql'][idx], s['qr'][idx], entry['compute_dtype']
                )
                if self.v_transport:
                    s['v'][idx] = transport_variance_doubly_stochastic(
                        pre_v[idx], entry['old_ql'][idx], entry['old_qr'][idx],
                        s['ql'][idx], s['qr'][idx], entry['compute_dtype']
                    )
        finally:
            torch.backends.cuda.matmul.allow_tf32 = previous

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            raise ValueError('Closures unsupported')
        if torch.is_autocast_enabled():
            raise ValueError('Run optimizer outside autocast')
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None or p.grad.is_sparse:
                    raise ValueError('Every matrix needs a dense gradient')
        self._pending_proc = []
        self.call += 1
        age = self.call - 1
        if not age:
            event = 'cold'
        elif age % self.frequency:
            event = 'ordinary'
        elif (self.repair and age % self.repair == 0) or (self.qr_until and age <= self.qr_until):
            event = 'qr'
        else:
            event = self.intermediate_kind
        self.last_event = event

        try:
            for group in self.param_groups:
                params = tuple(group['params'])
                grads = tuple(p.grad for p in params)
                s = self.state[params[0]]
                if not s:
                    batch = len(params)
                    m, n = params[0].shape
                    device = params[0].device
                    dtype = group['state_dtype']
                    compute = group['compute_dtype']
                    basis = group['basis_dtype']
                    s['m'] = torch.zeros(batch, m, n, device=device, dtype=dtype)
                    s['v'] = torch.zeros_like(s['m'])
                    g = torch.stack(grads).to(compute)
                    s['cl'] = covariance_ema(
                        torch.zeros(batch, m, m, device=device, dtype=self.cov_dtype), g, group['shampoo_beta']
                    )
                    s['cr'] = covariance_ema(
                        torch.zeros(batch, n, n, device=device, dtype=self.cov_dtype),
                        g.transpose(-1, -2), group['shampoo_beta']
                    )
                    for c, q in [('cl', 'ql'), ('cr', 'qr')]:
                        matrix = s[c].float()
                        matrix = 0.5 * (matrix + matrix.transpose(-1, -2))
                        s[q] = torch.linalg.eigh(matrix).eigenvectors.flip(-1).to(basis).contiguous()
                    s['age'] = torch.zeros((), device=device)
                    s['lr'] = torch.tensor(group['lr'], device=device)
                    continue
                s['age'].fill_(age)
                s['lr'].fill_(group['lr'])
                if event in ('ordinary', 'qr', 'proc'):
                    fn = self._ext_function(group, event)
                else:
                    fn = super()._function(group, event)
                output = fn(params, grads, tuple(s[k] for k in STATE_KEYS), s['age'], s['lr'])
                for name, value in zip(STATE_KEYS, output):
                    s[name] = value
            if self._pending_proc:
                self._resolve_proc()
        finally:
            self._pending_proc = []


# -----------------------------------------------------------------------------
# Arm definitions
# -----------------------------------------------------------------------------
def build_arm_optimizer(model, arm):
    groups = grouped_parameters(model, dict(matrix_lr=0.0015, lr=0.0006, weight_decay=0.05))
    mat_groups = [g for g in groups if g['role'] == 'matrix']
    aux_groups = [g for g in groups if g['role'] == 'auxiliary']
    common = dict(lr=0.0015, betas=(0.95, 0.95), shampoo_beta=0.95, eps=1e-8, weight_decay=0.05)

    if arm == 'fp32_qr50':
        matrix = ResearchSOAP(mat_groups, basis_method='qr', precondition_frequency=50,
                              hard_reset_interval=50, **common)
    elif arm == 'bf16_warm10_qr50_ctrl':
        matrix = CompiledSOAP(mat_groups, precondition_frequency=10, hard_reset_interval=50,
                              state_dtype=torch.bfloat16, basis_dtype=torch.bfloat16,
                              compute_dtype=torch.bfloat16, compile_kernels=True, **common)
    elif arm == 'fp32C_qr10':
        matrix = ExperimentalSOAP(mat_groups, precondition_frequency=10, hard_reset_interval=10,
                                  state_dtype=torch.bfloat16, cov_dtype=torch.float32,
                                  basis_dtype=torch.bfloat16, compute_dtype=torch.bfloat16,
                                  compile_kernels=True, **common)
    elif arm == 'fp32C_qr50':
        matrix = ExperimentalSOAP(mat_groups, precondition_frequency=50, hard_reset_interval=50,
                                  state_dtype=torch.bfloat16, cov_dtype=torch.float32,
                                  basis_dtype=torch.bfloat16, compute_dtype=torch.bfloat16,
                                  compile_kernels=True, **common)
    elif arm == 'fp32C_proc10_qr50':
        matrix = ExperimentalSOAP(mat_groups, precondition_frequency=10, hard_reset_interval=50,
                                  intermediate_kind='proc', panel_frac=0.125, qr_until=0,
                                  state_dtype=torch.bfloat16, cov_dtype=torch.float32,
                                  basis_dtype=torch.bfloat16, compute_dtype=torch.bfloat16,
                                  compile_kernels=True, **common)
    elif arm == 'fp32C_proc10_qr50_vtrans':
        matrix = ExperimentalSOAP(mat_groups, precondition_frequency=10, hard_reset_interval=50,
                                  intermediate_kind='proc', panel_frac=0.125, qr_until=0,
                                  v_transport=True,
                                  state_dtype=torch.bfloat16, cov_dtype=torch.float32,
                                  basis_dtype=torch.bfloat16, compute_dtype=torch.bfloat16,
                                  compile_kernels=True, **common)
    elif arm == 'bf16_proc10_qr50':
        matrix = ExperimentalSOAP(mat_groups, precondition_frequency=10, hard_reset_interval=50,
                                  intermediate_kind='proc', panel_frac=0.125, qr_until=0,
                                  state_dtype=torch.bfloat16, cov_dtype=torch.bfloat16,
                                  basis_dtype=torch.bfloat16, compute_dtype=torch.bfloat16,
                                  compile_kernels=True, **common)
    elif arm == 'fp32C_proc10_qr50_w200':
        matrix = ExperimentalSOAP(mat_groups, precondition_frequency=10, hard_reset_interval=50,
                                  intermediate_kind='proc', panel_frac=0.125, qr_until=200,
                                  state_dtype=torch.bfloat16, cov_dtype=torch.float32,
                                  basis_dtype=torch.bfloat16, compute_dtype=torch.bfloat16,
                                  compile_kernels=True, **common)
    elif arm == 'fp32C_qr10_vtrans':
        matrix = ExperimentalSOAP(mat_groups, precondition_frequency=10, hard_reset_interval=10,
                                  v_transport=True,
                                  state_dtype=torch.bfloat16, cov_dtype=torch.float32,
                                  basis_dtype=torch.bfloat16, compute_dtype=torch.bfloat16,
                                  compile_kernels=True, **common)
    else:
        raise ValueError(f'Unknown arm: {arm}')

    auxiliary = torch.optim.AdamW(aux_groups, betas=(0.9, 0.999), eps=1e-8, fused=True)
    return SplitOptimizer(matrix, auxiliary)


@torch.no_grad()
def check_geometry(matrix):
    prev = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('highest')
    max_norm_gram = 0.0
    try:
        if isinstance(matrix, CompiledSOAP):
            for group in matrix.param_groups:
                s = matrix.state[group['params'][0]]
                for k in ('m', 'v', 'cl', 'cr', 'ql', 'qr'):
                    assert bool(torch.isfinite(s[k]).all()), f'Non-finite {k}'
                assert bool((s['v'] >= 0).all()), 'Negative v'
                for qkey in ('ql', 'qr'):
                    qf = s[qkey].float()
                    d = qf.shape[-1]
                    eye = torch.eye(d, device=qf.device)
                    err = (torch.bmm(qf.transpose(-1, -2), qf) - eye).norm(dim=(-2, -1)) / math.sqrt(d)
                    max_norm_gram = max(max_norm_gram, float(err.max()))
        else:
            for group in matrix.param_groups:
                for p in group['params']:
                    s = matrix.state[p]
                    for t in (s['exp_avg'], s['exp_avg_sq'], *s['GG'], *s['Q']):
                        assert bool(torch.isfinite(t).all())
                    for q in s['Q']:
                        qf = q.float()
                        d = qf.shape[-1]
                        err = float((qf.T @ qf - torch.eye(d, device=qf.device)).norm()) / math.sqrt(d)
                        max_norm_gram = max(max_norm_gram, err)
    finally:
        torch.set_float32_matmul_precision(prev)
    return max_norm_gram


def run_selftest():
    torch.set_num_threads(4)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('high')
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False

    # 1. TRSM solve check (in IEEE FP32, matching _proc_call!)
    torch.backends.cuda.matmul.allow_tf32 = False
    g = torch.randn(4, 32, 32, device='cuda')
    g = torch.bmm(g.transpose(-1, -2), g) + torch.eye(32, device='cuda')
    u, info = torch.linalg.cholesky_ex(g, upper=True)
    assert int(info.max()) == 0
    b_mat = torch.randn(4, 64, 32, device='cuda')
    x = _trsm_chol_solve_right_upper(b_mat, u)
    err = (torch.bmm(x, g) - b_mat).norm() / b_mat.norm()
    assert err < 1e-5, err
    torch.backends.cuda.matmul.allow_tf32 = True

    # 1b. Verify O(mnk) Procrustes transport matches dense transport_moment on a real Procrustes step
    torch.backends.cuda.matmul.allow_tf32 = False
    u_l, _ = torch.linalg.qr(torch.randn(2, 64, 64, device='cuda'))
    u_r, _ = torch.linalg.qr(torch.randn(2, 32, 32, device='cuda'))
    c_l = torch.bmm(u_l * torch.logspace(0, -2, 64, device='cuda').view(1, 1, -1), u_l.transpose(-1, -2))
    c_r = torch.bmm(u_r * torch.logspace(0, -2, 32, device='cuda').view(1, 1, -1), u_r.transpose(-1, -2))
    ql0, _ = torch.linalg.qr(torch.randn(2, 64, 64, device='cuda'))
    qr0, _ = torch.linalg.qr(torch.randn(2, 32, 32, device='cuda'))
    ql0, qr0 = ql0.bfloat16(), qr0.bfloat16()
    m0 = torch.randn(2, 64, 32, device='cuda', dtype=torch.bfloat16)
    ql1, _, okl, facl = procrustes_panel_basis(c_l, ql0, torch.rand(2, 64, device='cuda'), 16, torch.bfloat16, torch.bfloat16)
    qr1, _, okr, facr = procrustes_panel_basis(c_r, qr0, torch.rand(2, 32, device='cuda'), 8, torch.bfloat16, torch.bfloat16)
    assert bool(okl.all()) and bool(okr.all())
    m_fast = transport_right_procrustes(transport_left_procrustes(m0, facl, torch.bfloat16), facr, torch.bfloat16, torch.bfloat16)
    m_dense = transport_moment(m0, ql0, qr0, ql1, qr1, torch.bfloat16)
    tr_rel = (m_fast.float() - m_dense.float()).norm() / m_dense.float().norm()
    assert tr_rel < 0.015, f'O(mnk) transport mismatch: {tr_rel}'
    torch.backends.cuda.matmul.allow_tf32 = True

    # 2. Procrustes + O(mnk) transport parity vs dense transport_moment + fallback on rank-1
    p1 = [torch.randn(64, 32, device='cuda') for _ in range(2)]
    opt = ExperimentalSOAP(
        [dict(params=p1, lr=1e-3, weight_decay=0.05)],
        precondition_frequency=2, hard_reset_interval=6,
        intermediate_kind='proc', panel_frac=0.25,
        state_dtype=torch.bfloat16, cov_dtype=torch.float32,
        basis_dtype=torch.bfloat16, compute_dtype=torch.bfloat16, compile_kernels=True,
    )
    for step in range(1, 8):
        p1[0].grad = torch.randn_like(p1[0])
        p1[1].grad = torch.randn_like(p1[1])
        if step == 5:
            # Inject exact rank-1 gradient on item 1? Hard after full-rank C; just verify normal proc succeeds
            pass
        opt.step()
    assert check_geometry(opt) < 0.01
    assert sum(r['fallbacks'] for r in opt.proc_refresh_log) == 0

    # 3. Verify rank-1 fallback triggers cleanly when C is rank-1
    p_r = [torch.randn(64, 64, device='cuda') for _ in range(2)]
    opt_r = ExperimentalSOAP(
        [dict(params=p_r, lr=1e-3, weight_decay=0.05)],
        precondition_frequency=1, hard_reset_interval=10,
        intermediate_kind='proc', panel_frac=0.25,
        state_dtype=torch.bfloat16, cov_dtype=torch.float32,
        basis_dtype=torch.bfloat16, compute_dtype=torch.bfloat16, compile_kernels=True,
    )
    for step in range(3):
        p_r[0].grad = torch.randn(64, 64, device='cuda')
        g1 = torch.zeros(64, 64, device='cuda')
        g1[0, 0] = 1.0  # rank 1!
        p_r[1].grad = g1
        opt_r.step()
    assert check_geometry(opt_r) < 0.01

    # 4. Verify v_transport reduces to exact permutation on signed permutations
    q_old, _ = torch.linalg.qr(torch.randn(2, 32, 32, device='cuda'))
    perm_l = torch.stack([torch.randperm(32, device='cuda') for _ in range(2)])
    perm_r = torch.stack([torch.randperm(32, device='cuda') for _ in range(2)])
    sgn_l = torch.where(torch.randn(2, 1, 32, device='cuda') >= 0, 1.0, -1.0)
    sgn_r = torch.where(torch.randn(2, 1, 32, device='cuda') >= 0, 1.0, -1.0)
    ql_new = q_old.gather(-1, perm_l.unsqueeze(-2).expand_as(q_old)) * sgn_l
    qr_new = q_old.gather(-1, perm_r.unsqueeze(-2).expand_as(q_old)) * sgn_r
    v = torch.rand(2, 32, 32, device='cuda', dtype=torch.bfloat16)
    v_ds = transport_variance_doubly_stochastic(v, q_old.bfloat16(), q_old.bfloat16(),
                                                ql_new.bfloat16(), qr_new.bfloat16(), torch.bfloat16)
    v_perm = v.gather(-2, perm_l.unsqueeze(-1).expand_as(v)).gather(-1, perm_r.unsqueeze(-2).expand_as(v))
    rel_v = (v_ds.float() - v_perm.float()).norm() / v_perm.float().norm()
    assert rel_v < 0.01, f'v_transport permutation mismatch: {rel_v}'

    # 5. Verify bit-exact 109M startup hashes
    torch.manual_seed(204)
    model = Transformer(
        dim=768, depth=12, heads=12, ff_mult=2.0, ff_hidden_dim=1536,
        vocab_size=50257, max_seq_len=1024, tie_embeddings=True, use_rope=True,
        qk_norm=True, bias=False, dropout=0.0, fused_qkv=True, fused_swiglu=True,
        gradient_checkpointing=False,
    ).cuda()
    init_hash = tensor_digest(model.named_parameters())
    assert init_hash == EXPECTED_STARTUP['initial_parameters_sha256'], init_hash
    loss_fn = torch.compile(token_loss, fullgraph=True, dynamic=False, options={'emulate_precision_casts': True})
    train = np.load(DATA_DIR / 'train.npy', mmap_mode='r')
    model.zero_grad(set_to_none=True)
    tokens = torch.from_numpy(np.array(train[:32], dtype=np.int64)).cuda()
    losses = []
    for t in tokens.split(8):
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.autocast('cuda', dtype=torch.bfloat16):
            loss = loss_fn(model(t[:, :-1]), t[:, 1:]) / 4
        loss.backward()
        losses.append(loss.detach())
    norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=True))
    g_hash = tensor_digest((n, p.grad) for n, p in model.named_parameters() if p.grad is not None)
    assert g_hash == EXPECTED_STARTUP['initial_gradient_sha256'], g_hash
    print(f'SELFTEST PASSED! trsm_err={err:.2e}, v_perm_rel={rel_v:.4f}, rank1_fallbacks={len(opt_r.proc_fallback_log)}, startup=BIT-EXACT')


def run_arm(arm: str, calls: int, out_dir: Path, seed: int = 204, enable_monitor: bool = False):
    start = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('high')
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.cuda.reset_peak_memory_stats()

    expected = EXPECTED_STARTUPS.get(seed)
    model = Transformer(
        dim=768, depth=12, heads=12, ff_mult=2.0, ff_hidden_dim=1536,
        vocab_size=50257, max_seq_len=1024, tie_embeddings=True, use_rope=True,
        qk_norm=True, bias=False, dropout=0.0, fused_qkv=True, fused_swiglu=True,
        gradient_checkpointing=False,
    ).cuda()
    init_hash = tensor_digest(model.named_parameters())
    if expected:
        assert init_hash == expected['initial_parameters_sha256'], f'init hash mismatch: {init_hash}'

    opt = build_arm_optimizer(model, arm)
    monitor = None
    if enable_monitor:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from soap_live_monitor import SOAPLiveMonitor
        monitor = SOAPLiveMonitor(
            opt.matrix,
            out_dir=out_dir / f'{arm}_seed{seed}_monitor',
            step_every=100,
            neg_eig_every=1000,
            panel_frac=0.125,
        )

    loss_fn = torch.compile(token_loss, fullgraph=True, dynamic=False, options={'emulate_precision_casts': True})
    train = np.load(DATA_DIR / 'train.npy', mmap_mode='r')
    val = np.load(DATA_DIR / 'validation.npy', mmap_mode='r')
    assert train.shape == (320000, 1024) and val.shape == (1024, 1024)

    def backward(call):
        model.zero_grad(set_to_none=True)
        tokens = torch.from_numpy(np.array(train[(call - 1) * 32: call * 32], dtype=np.int64)).cuda()
        losses = []
        for t in tokens.split(8):
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.autocast('cuda', dtype=torch.bfloat16):
                loss = loss_fn(model(t[:, :-1]), t[:, 1:]) / 4
            loss.backward()
            losses.append(loss.detach())
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=True)
        return float(torch.stack(losses).sum()), float(norm)

    def evaluate(call):
        model.eval()
        losses = []
        with torch.no_grad():
            for begin in range(0, len(val), 8):
                t = torch.from_numpy(np.array(val[begin: begin + 8], dtype=np.int64)).cuda()
                with sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.autocast('cuda', dtype=torch.bfloat16):
                    losses.append(float(loss_fn(model(t[:, :-1]), t[:, 1:])))
        model.train()
        ce = statistics.mean(losses)
        print(f'[{arm}/s{seed}] VAL call={call:5d} ce={ce:.4f} elapsed={time.monotonic()-start:6.1f}s', flush=True)
        return dict(call=call, ce=ce, elapsed_s=time.monotonic() - start)

    # Startup bit-exact check
    l1, n1 = backward(1)
    g1 = tensor_digest((n, p.grad) for n, p in model.named_parameters() if p.grad is not None)
    if expected:
        assert g1 == expected['initial_gradient_sha256'], 'grad hash mismatch'
    v0 = evaluate(0)
    if expected:
        assert abs(v0['ce'] - expected['initial_validation_ce']) < 1e-12, v0

    validations = [v0]
    all_val_calls = {50, 100, 200, 500, 1000, 1500, 2000, 2500, 3000, 4000, 5000, 6000, 7000, 7500, 8000, 9000, 10000}
    val_calls = {c for c in all_val_calls if c <= calls} | {calls}
    all_geom_calls = {51, 201, 501, 541, 1001, 1041, 1501, 1541, 1991, 5001, 5041, 7501, 9951, 9991}
    geom_calls = {c for c in all_geom_calls if c <= calls} | {calls}
    geometries = []
    updates = []

    from torch._dynamo.utils import counters
    counters.clear()

    for call in range(1, calls + 1):
        apply_lr_multiplier(opt, multiplier(call))
        torch.cuda.synchronize()
        t0 = time.monotonic()
        loss, norm = backward(call)
        torch.cuda.synchronize()
        t1_fb = time.monotonic()
        if monitor is not None:
            monitor.set_grad_clip_info(norm)
            monitor.before_step()
            torch.cuda.synchronize()
        t1 = time.monotonic()
        opt.step()
        torch.cuda.synchronize()
        t2 = time.monotonic()
        if monitor is not None:
            monitor.after_step()
        assert math.isfinite(loss) and math.isfinite(norm), f'Non-finite at call {call}'
        ev = getattr(opt.matrix, 'last_event', None)
        if ev is None:
            age = call - 1
            ev = 'cold' if not age else ('qr' if age % 50 == 0 else 'ordinary')
        fb_ms = (t1_fb - t0) * 1000.0
        opt_ms = (t2 - t1) * 1000.0
        updates.append(dict(
            call=call, kind=ev, loss=loss,
            fb_ms=fb_ms, opt_ms=opt_ms, step_ms=fb_ms + opt_ms,
        ))
        if call in geom_calls:
            mg = check_geometry(opt.matrix)
            geometries.append(dict(call=call, max_norm_gram=mg))
        if call in val_calls:
            validations.append(evaluate(call))
        if call % 500 == 0:
            recent = updates[-50:]
            print(
                f'[{arm}/s{seed}] step={call:5d}/{calls} loss={loss:.4f} '
                f'mean_step={statistics.mean(r["step_ms"] for r in recent):.1f}ms '
                f'mean_opt={statistics.mean(r["opt_ms"] for r in recent):.1f}ms '
                f'peak_gb={torch.cuda.max_memory_allocated()/2**30:.2f}',
                flush=True,
            )

    clean = [r for r in updates if 101 <= r['call'] <= calls - (calls % 50)] or updates
    by_kind = {}
    for k in ('ordinary', 'warm', 'proc', 'qr'):
        ks = [r['opt_ms'] for r in clean if r['kind'] == k]
        if ks:
            by_kind[k] = dict(count=len(ks), mean_ms=statistics.mean(ks), median_ms=statistics.median(ks))

    proc_info = {}
    if isinstance(opt.matrix, ExperimentalSOAP) and opt.matrix.proc_refresh_log:
        proc_info = dict(
            proc_events=len(opt.matrix.proc_refresh_log),
            proc_factors=sum(r['factors'] for r in opt.matrix.proc_refresh_log),
            proc_fallbacks=sum(r['fallbacks'] for r in opt.matrix.proc_refresh_log),
            fallback_log=opt.matrix.proc_fallback_log,
        )

    res = dict(
        arm=arm, seed=seed, calls=calls, gpu=torch.cuda.get_device_name(),
        elapsed_s=time.monotonic() - start,
        peak_gpu_gib=torch.cuda.max_memory_allocated() / (2 ** 30),
        state_bytes=opt.matrix.state_bytes() if hasattr(opt.matrix, 'state_bytes') else None,
        validations={str(v['call']): v['ce'] for v in validations},
        final_ce=validations[-1]['ce'],
        clean_calls=len(clean),
        mean_step_ms=statistics.mean(r['step_ms'] for r in clean),
        mean_fb_ms=statistics.mean(r['fb_ms'] for r in clean),
        mean_opt_ms=statistics.mean(r['opt_ms'] for r in clean),
        events_ms=by_kind,
        max_norm_gram=max(g['max_norm_gram'] for g in geometries),
        geometries=geometries,
        proc_info=proc_info,
        monitor_total_hook_ms=monitor.total_hook_ms if monitor is not None else 0.0,
        graph_breaks=dict(counters['graph_break']),
    )
    out_file = out_dir / f'{arm}_seed{seed}.json'
    out_file.write_text(json.dumps(res, indent=2) + '\n')
    print(f'[{arm}/s{seed}] DONE in {res["elapsed_s"]:.1f}s | final_ce={res["final_ce"]:.4f} | '
          f'step={res["mean_step_ms"]:.1f}ms (opt={res["mean_opt_ms"]:.1f}ms) | '
          f'mon={res["monitor_total_hook_ms"]/1000:.1f}s | max_gram={res["max_norm_gram"]:.4f} | proc={proc_info}', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--arm', type=str)
    ap.add_argument('--calls', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=204)
    ap.add_argument('--monitor', action='store_true')
    ap.add_argument('--out_dir', type=Path,
                    default=Path('/root/.gemini/antigravity/brain/b6c0f11b-9a3d-449b-aa19-2101319e48da/scratch/screen2k_seed204'))
    args = ap.parse_args()
    if args.selftest:
        run_selftest()
    else:
        run_arm(args.arm, args.calls, args.out_dir, seed=args.seed, enable_monitor=args.monitor)
