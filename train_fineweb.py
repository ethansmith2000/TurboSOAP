"""Deterministic FineWeb-Edu 10BT Multi-GPU Trainer for TurboSOAP & SpikeFlatKL Papers.

Supports single-GPU, multi-GPU DDP, and layer-sharded ZeRO-1 across 109M–1.3B+ LLaMA-style
Transformers (RoPE, QK-RMSNorm, unfused Q/K/V/O & SwiGLU, MHA or GQA) with zero-copy memmap
streaming over `/workspace/data/tokenized/fineweb_edu_10bt_gpt2_u16_v1/`.

Supported optimizers (--optimizer):
  - adamw        : Fused decoupled FP32 AdamW
  - muon         : Batched Moonlight-scaled Muon (NS-5 + 0.2*sqrt(max(m,n))) + AdamW aux
  - turbosoap    : Unfused two-sided or one-sided FastQR10 SOAP (ProcrustesSOAP / FastOneSided)
  - shampoo      : Warm BCGS2 coupled KL-Shampoo baseline
  - spikeflat_kl : Production SpikeFlatKLShampoo (default adam_sandwich=True, optional wide cap)

Discipline:
  - `sealed_test.bin` is NEVER read during training unless `--eval-sealed-test` is explicitly
    passed in post-hoc evaluation mode (`--eval-only --eval-sealed-test`).
  - Bit-identical initial weights/gradients and step-aligned token windows across world sizes.
"""
from __future__ import annotations

import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('MKL_NUM_THREADS', '4')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('TORCHINDUCTOR_COMPILE_THREADS', '2')
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

import argparse
from collections import OrderedDict
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Optional

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.nn.attention import sdpa_kernel, SDPBackend
from torch.utils.checkpoint import checkpoint

from procrustes_soap import (
    BF16,
    FP32,
    ProcrustesSOAP,
    cholqr_shifted_guarded,
    covariance_ema,
    mm32,
    qr_basis_bcgs2_cholqr,
    qr_basis_householder,
    transport_moment_dense,
    transport_variance_dense,
)
from spikeflat_kl import SpikeFlatKLShampoo, _compute_rank

DEFAULT_DATA_DIR = Path('/workspace/data/tokenized/fineweb_edu_10bt_gpt2_u16_v1')

MODEL_PRESETS = {
    '124m': dict(dim=768, depth=12, heads=12, kv_heads=12, ff_dim=2048),
    '109m': dict(dim=768, depth=12, heads=12, kv_heads=12, ff_dim=1536),
    '417m': dict(dim=1536, depth=12, heads=16, kv_heads=16, ff_dim=4096),
    '381m_gqa': dict(dim=1536, depth=12, heads=16, kv_heads=4, ff_dim=4096),
    '1.2b_gqa': dict(dim=2048, depth=24, heads=16, kv_heads=4, ff_dim=5504),
}


# =============================================================================
# 1. Modern Unfused LLaMA-style Decoder Transformer (MHA or GQA)
# =============================================================================
class GQAAttention(nn.Module):
    def __init__(self, dim: int, heads: int, kv_heads: int, max_seq_len: int = 2048,
                 norm_eps: float = 1e-5, rope_theta: float = 10_000.0):
        super().__init__()
        if dim % heads != 0 or heads % kv_heads != 0:
            raise ValueError(f'Invalid heads={heads}, kv_heads={kv_heads} for dim={dim}')
        self.dim = dim
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = dim // heads
        self.kv_dim = kv_heads * self.head_dim
        self.n_rep = heads // kv_heads
        self.rope_theta = rope_theta
        if self.head_dim % 2 != 0:
            raise ValueError('RoPE requires even head_dim')

        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(dim, self.kv_dim, bias=False)
        self.to_v = nn.Linear(dim, self.kv_dim, bias=False)
        self.to_out = nn.Linear(dim, dim, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=norm_eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=norm_eps)

        half = self.head_dim // 2
        inv = rope_theta ** (-torch.arange(half, dtype=torch.float32) / half)
        ang = torch.outer(torch.arange(max_seq_len, dtype=torch.float32), inv)
        self.register_buffer('_cos', ang.cos()[None, None], persistent=False)
        self.register_buffer('_sin', ang.sin()[None, None], persistent=False)

    def _rope(self, x: torch.Tensor) -> torch.Tensor:
        seq = x.shape[-2]
        if seq > self._cos.shape[-2]:
            half = self.head_dim // 2
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                inv = self.rope_theta ** (-torch.arange(half, device=x.device, dtype=torch.float32) / half)
                ang = torch.outer(torch.arange(seq, device=x.device, dtype=torch.float32), inv)
                self._cos = ang.cos()[None, None]
                self._sin = ang.sin()[None, None]
        half = x.shape[-1] // 2
        c = self._cos[..., :seq, :].to(x.dtype)
        s = self._sin[..., :seq, :].to(x.dtype)
        x1, x2 = x[..., :half], x[..., half:]
        return torch.cat((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        q = self.to_q(x).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = self.to_k(x).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.to_v(x).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        q = self._rope(self.q_norm(q))
        k = self._rope(self.k_norm(k))
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.to_out(out.transpose(1, 2).contiguous().view(b, t, self.dim))


class UnfusedSwiGLU(nn.Module):
    def __init__(self, dim: int, ff_dim: int):
        super().__init__()
        self.up_proj = nn.Linear(dim, ff_dim, bias=False)
        self.gate_proj = nn.Linear(dim, ff_dim, bias=False)
        self.proj_out = nn.Linear(ff_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj_out(self.up_proj(x) * F.silu(self.gate_proj(x)))


class ModernBlock(nn.Module):
    def __init__(self, dim: int, heads: int, kv_heads: int, ff_dim: int, max_seq_len: int):
        super().__init__()
        self.attn_norm = nn.RMSNorm(dim, eps=1e-5)
        self.attn = GQAAttention(dim, heads, kv_heads, max_seq_len=max_seq_len)
        self.ff_norm = nn.RMSNorm(dim, eps=1e-5)
        self.ff = UnfusedSwiGLU(dim, ff_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x))
        x = x + self.ff(self.ff_norm(x))
        return x


class ModernGPT(nn.Module):
    def __init__(
        self,
        *,
        dim: int,
        depth: int,
        heads: int,
        kv_heads: int,
        ff_dim: int,
        vocab_size: int = 50257,
        max_seq_len: int = 1024,
        tie_embeddings: bool = True,
        grad_ckpt: bool = False,
    ):
        super().__init__()
        self.config = dict(
            dim=dim, depth=depth, heads=heads, kv_heads=kv_heads, ff_dim=ff_dim,
            vocab_size=vocab_size, max_seq_len=max_seq_len, tie_embeddings=tie_embeddings,
        )
        self.grad_ckpt = bool(grad_ckpt)
        self.token_embedding = nn.Embedding(vocab_size, dim)
        self.blocks = nn.ModuleList([
            ModernBlock(dim, heads, kv_heads, ff_dim, max_seq_len=max_seq_len) for _ in range(depth)
        ])
        self.final_norm = nn.RMSNorm(dim, eps=1e-5)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)

        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
            elif isinstance(m, nn.RMSNorm):
                nn.init.ones_(m.weight)
        res_std = 0.02 / math.sqrt(2.0 * depth)
        for blk in self.blocks:
            nn.init.normal_(blk.attn.to_out.weight, mean=0.0, std=res_std)
            nn.init.normal_(blk.ff.proj_out.weight, mean=0.0, std=res_std)
        if tie_embeddings:
            self.lm_head.weight = self.token_embedding.weight

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.token_embedding(input_ids)
        for blk in self.blocks:
            if self.grad_ckpt and self.training:
                h = checkpoint(blk, h, use_reentrant=False, preserve_rng_state=False)
            else:
                h = blk(h)
        return self.lm_head(self.final_norm(h))


# =============================================================================
# 2. Optimizers: Batched Moonlight Muon, One-Sided FastQR SOAP, Wide-Cap SF-KL
# =============================================================================
def _newton_schulz5_batched(g: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    a, b, c = (3.4445, -4.7750, 2.0315)
    x = g.to(BF16)
    transposed = x.shape[-2] > x.shape[-1]
    if transposed:
        x = x.transpose(-1, -2)
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + eps)
    for _ in range(steps):
        aa = torch.bmm(x, x.transpose(-1, -2))
        bb = b * aa + c * torch.bmm(aa, aa)
        x = a * x + torch.bmm(bb, x)
    if transposed:
        x = x.transpose(-1, -2)
    return x


def _muon_step_batched(params, grads, buf, lr, *, mu: float, nesterov: bool,
                       ns_steps: int, wd: float, scale: float):
    p = torch.stack(params)
    g = torch.stack(grads)
    gf = g.float()
    bf = mu * buf.float() + gf
    buf.copy_(bf.to(BF16))
    m_eff = (gf + mu * bf) if nesterov else bf
    u = scale * _newton_schulz5_batched(m_eff, steps=ns_steps).float()
    p_new = (p - lr * u) * (1.0 - lr * wd)
    for param, val in zip(params, p_new.unbind(0)):
        param.copy_(val)


class BatchedMoonlightMuon(torch.optim.Optimizer):
    """Shape-batched compiled Moonlight-scaled Muon for 2D hidden Transformer matrices."""

    def __init__(self, params, *, lr: float = 3e-3, momentum: float = 0.95, nesterov: bool = True,
                 ns_steps: int = 5, weight_decay: float = 0.05, rms_scale: float = 0.2,
                 compile_kernels: bool = True):
        raw = list(params)
        if raw and isinstance(raw[0], torch.Tensor):
            raw = [dict(params=raw)]
        grouped: OrderedDict = OrderedDict()
        for g in raw:
            vals = list(g['params'])
            names = g.get('param_names', [f'p{i}' for i in range(len(vals))])
            r = float(g.get('lr', lr))
            pk = float(g.get('peak_lr', r))
            wd = float(g.get('weight_decay', weight_decay))
            for nm, p in zip(names, vals):
                key = (tuple(p.shape), p.device, r, pk, wd)
                tgt = grouped.setdefault(key, dict(params=[], param_names=[], lr=r, peak_lr=pk, weight_decay=wd))
                tgt['params'].append(p)
                tgt['param_names'].append(nm)
        super().__init__(list(grouped.values()), dict(
            lr=lr, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps,
            weight_decay=weight_decay, rms_scale=rms_scale,
        ))
        self.compile_kernels = bool(compile_kernels)
        self.last_event = 'ordinary'
        self._fns: dict = {}

    def _get_fn(self, group: dict, m_d: int, n_d: int):
        from functools import partial
        dev = group['params'][0].device.type
        scale = group['rms_scale'] * math.sqrt(max(m_d, n_d))
        key = (dev, m_d, n_d, group['momentum'], group['nesterov'], group['ns_steps'], group['weight_decay'], scale)
        if key not in self._fns:
            fn = torch.compile(_muon_step_batched, fullgraph=True, dynamic=False) if (self.compile_kernels and dev == 'cuda') else _muon_step_batched
            self._fns[key] = partial(
                fn, mu=group['momentum'], nesterov=group['nesterov'],
                ns_steps=group['ns_steps'], wd=group['weight_decay'], scale=scale,
            )
        return self._fns[key]

    @torch.no_grad()
    def step(self):
        self.last_event = 'ordinary'
        for g in self.param_groups:
            params = tuple(g['params'])
            if all(p.grad is None for p in params):
                continue
            grads = tuple(p.grad if p.grad is not None else torch.zeros_like(p) for p in params)
            m_d, n_d = params[0].shape
            s = self.state[params[0]]
            if not s:
                s['buf'] = torch.zeros(len(params), m_d, n_d, device=params[0].device, dtype=BF16)
                s['lr'] = torch.tensor(g['lr'], device=params[0].device, dtype=FP32)
            s['lr'].fill_(g['lr'])
            self._get_fn(g, m_d, n_d)(params, grads, s['buf'], s['lr'])


class WideCapSpikeFlatKL(SpikeFlatKLShampoo):
    """SpikeFlatKLShampoo with optional separate cap for wide MLP dims (dim > d_model)."""

    def __init__(self, params, *, d_model: int, wide_rank_cap: int, **kwargs):
        self.d_model = int(d_model)
        self.wide_rank_cap = int(wide_rank_cap)
        super().__init__(params, **kwargs)

    def _rank(self, dim: int) -> tuple[int, int]:
        cap = self.wide_rank_cap if (self.wide_rank_cap > 0 and dim > self.d_model) else self.rank_cap
        return _compute_rank(dim, self.rank_frac, cap, self.oversample)


# Clean self-contained FastOneSidedSOAP (avoids importing scratch modules in production trainer)
def _ord_1side_l(params, grads, m, v, c_s, q_s, age, lr, *, b1, b2, cb, eps, wd):
    p, g = torch.stack(params), torch.stack(grads)
    gb = g.to(BF16)
    proj = torch.bmm(q_s.transpose(-1, -2), gb)
    mf = b1 * m.float() + (1.0 - b1) * proj.float()
    vf = b2 * v.float() + (1.0 - b2) * proj.float().square()
    u = mm32(q_s, (mf / (vf.sqrt() + eps)).to(BF16))
    corr = torch.sqrt(1.0 - b2 ** age) / (1.0 - b1 ** age)
    p.copy_((p - lr * corr * u) * (1.0 - lr * wd))
    m.copy_(mf.to(BF16)); v.copy_(vf.to(BF16))
    c_s.mul_(cb).add_(mm32(gb, gb.transpose(-1, -2)), alpha=1.0 - cb)
    for param, val in zip(params, p.unbind(0)):
        param.copy_(val)


def _ord_1side_r(params, grads, m, v, c_s, q_s, age, lr, *, b1, b2, cb, eps, wd):
    p, g = torch.stack(params), torch.stack(grads)
    gb = g.to(BF16)
    proj = torch.bmm(gb, q_s)
    mf = b1 * m.float() + (1.0 - b1) * proj.float()
    vf = b2 * v.float() + (1.0 - b2) * proj.float().square()
    u = mm32((mf / (vf.sqrt() + eps)).to(BF16), q_s.transpose(-1, -2))
    corr = torch.sqrt(1.0 - b2 ** age) / (1.0 - b1 ** age)
    p.copy_((p - lr * corr * u) * (1.0 - lr * wd))
    m.copy_(mf.to(BF16)); v.copy_(vf.to(BF16))
    c_s.mul_(cb).add_(mm32(gb.transpose(-1, -2), gb), alpha=1.0 - cb)
    for param, val in zip(params, p.unbind(0)):
        param.copy_(val)


class TurboOneSidedSOAP(torch.optim.Optimizer):
    """Self-contained compiled FastQR10 TurboSOAP (two-sided if dim<=max_precond_dim, else one-sided)."""

    def __init__(self, params, *, lr=1.5e-3, betas=(0.95, 0.95), shampoo_beta=0.95, eps=1e-8,
                 weight_decay=0.05, qr_freq=10, max_precond_dim=1536, bcgs2_panels=8,
                 qr_backend: str = 'bcgs2', compile_kernels=True):
        if qr_backend not in ('bcgs2', 'householder'):
            raise ValueError(f'Invalid qr_backend: {qr_backend}')
        from procrustes_soap import _ordinary_group_inplace
        self._ord_two_sided = _ordinary_group_inplace
        raw = list(params)
        if raw and isinstance(raw[0], torch.Tensor):
            raw = [dict(params=raw)]
        grouped: OrderedDict = OrderedDict()
        for g in raw:
            vals = list(g['params'])
            names = g.get('param_names', [f'p{i}' for i in range(len(vals))])
            for nm, p in zip(names, vals):
                rate = float(g.get('lr', lr))
                wd = float(g.get('weight_decay', weight_decay))
                pk = float(g.get('peak_lr', rate))
                pl = p.shape[0] <= max_precond_dim
                pr = p.shape[1] <= max_precond_dim
                mode = 'two_sided' if (pl and pr) else ('left' if pl else 'right')
                key = (mode, tuple(p.shape), p.device, rate, wd, pk)
                tgt = grouped.setdefault(key, dict(params=[], param_names=[], lr=rate, peak_lr=pk, weight_decay=wd, mode=mode))
                tgt['params'].append(p); tgt['param_names'].append(nm)
        super().__init__(list(grouped.values()), dict(
            lr=lr, betas=tuple(betas), shampoo_beta=shampoo_beta, eps=eps, weight_decay=weight_decay,
        ))
        self.qr_freq = int(qr_freq)
        self.bcgs2_panels = int(bcgs2_panels)
        self.qr_backend = str(qr_backend)
        self.compile_kernels = bool(compile_kernels)
        self.call = 0
        self.last_event = None
        self.qr_fallbacks = 0
        self._ord_fns: dict = {}
        self._bcgs_fn = None

    def _compile(self, fn, dev_type):
        return torch.compile(fn, fullgraph=True, dynamic=False) if (self.compile_kernels and dev_type == 'cuda') else fn

    def _get_ord(self, group):
        from functools import partial
        dev = group['params'][0].device.type
        key = (group['mode'], dev, group['betas'], group['shampoo_beta'], group['eps'], group['weight_decay'])
        if key not in self._ord_fns:
            if group['mode'] == 'two_sided':
                fn = self._compile(self._ord_two_sided, dev)
                self._ord_fns[key] = partial(
                    fn, beta1=group['betas'][0], beta2=group['betas'][1],
                    cov_beta=group['shampoo_beta'], eps=group['eps'],
                    weight_decay=group['weight_decay'], compute_dtype=BF16,
                )
            else:
                base = _ord_1side_l if group['mode'] == 'left' else _ord_1side_r
                fn = self._compile(base, dev)
                self._ord_fns[key] = partial(
                    fn, b1=group['betas'][0], b2=group['betas'][1],
                    cb=group['shampoo_beta'], eps=group['eps'], wd=group['weight_decay'],
                )
        return self._ord_fns[key]

    def _get_bcgs(self, dev_type):
        if self._bcgs_fn is None:
            p = self.bcgs2_panels
            def _bcgs(c_i, q_i):
                qn, _, ok, _ = qr_basis_bcgs2_cholqr(c_i, q_i, BF16, num_panels=p, orth_tol=1e-2)
                return qn, ok
            self._bcgs_fn = self._compile(_bcgs, dev_type)
        return self._bcgs_fn

    def _refresh_factor(self, c_i, q_i, dev_type):
        if self.qr_backend == 'householder':
            return qr_basis_householder(c_i, q_i, BF16)[0]
        if c_i.shape[-1] % self.bcgs2_panels == 0 and c_i.shape[-1] >= 64:
            qn, ok = self._get_bcgs(dev_type)(c_i, q_i)
            if bool((~ok).any()):
                qn = qn.clone()
                for idx in (~ok).nonzero(as_tuple=False).flatten().tolist():
                    self.qr_fallbacks += 1
                    qn[idx] = qr_basis_householder(c_i[idx:idx + 1], q_i[idx:idx + 1], BF16)[0][0]
            return qn
        return qr_basis_householder(c_i, q_i, BF16)[0]

    @torch.no_grad()
    def step(self):
        self.call += 1
        age = self.call - 1
        do_qr = (age > 0) and (age % self.qr_freq == 0)
        self.last_event = 'cold' if age == 0 else ('qr' if do_qr else 'ordinary')
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if torch.cuda.is_available() else False
        try:
            for g in self.param_groups:
                params = tuple(g['params'])
                grads = tuple(p.grad for p in params)
                s = self.state[params[0]]
                mode = g['mode']
                b, m_d, n_d = len(params), params[0].shape[0], params[0].shape[1]
                dev = params[0].device
                if not s:
                    s['m'] = torch.zeros(b, m_d, n_d, device=dev, dtype=BF16)
                    s['v'] = torch.zeros_like(s['m'])
                    gb = torch.stack(grads).to(BF16)
                    if mode == 'two_sided':
                        s['cl'] = covariance_ema(torch.zeros(b, m_d, m_d, device=dev, dtype=FP32), gb, g['shampoo_beta'])
                        s['cr'] = covariance_ema(torch.zeros(b, n_d, n_d, device=dev, dtype=FP32), gb.transpose(-1, -2), g['shampoo_beta'])
                        s['ql'] = torch.linalg.eigh(s['cl'])[1].flip(-1).to(BF16).contiguous()
                        s['qr'] = torch.linalg.eigh(s['cr'])[1].flip(-1).to(BF16).contiguous()
                    elif mode == 'left':
                        s['cs'] = covariance_ema(torch.zeros(b, m_d, m_d, device=dev, dtype=FP32), gb, g['shampoo_beta'])
                        s['qs'] = torch.linalg.eigh(s['cs'])[1].flip(-1).to(BF16).contiguous()
                    else:
                        s['cs'] = covariance_ema(torch.zeros(b, n_d, n_d, device=dev, dtype=FP32), gb.transpose(-1, -2), g['shampoo_beta'])
                        s['qs'] = torch.linalg.eigh(s['cs'])[1].flip(-1).to(BF16).contiguous()
                    s['age'] = torch.zeros((), device=dev, dtype=FP32)
                    s['lr'] = torch.tensor(g['lr'], device=dev, dtype=FP32)
                    continue

                s['age'].fill_(age)
                s['lr'].fill_(g['lr'])
                ord_fn = self._get_ord(g)
                if mode == 'two_sided':
                    ord_fn(params, grads, s['m'], s['v'], s['cl'], s['cr'], s['ql'], s['qr'], s['age'], s['lr'])
                    if do_qr:
                        if dev.type == 'cuda':
                            torch.backends.cuda.matmul.allow_tf32 = False
                        qln = self._refresh_factor(s['cl'], s['ql'], dev.type)
                        qrn = self._refresh_factor(s['cr'], s['qr'], dev.type)
                        if dev.type == 'cuda':
                            torch.backends.cuda.matmul.allow_tf32 = True
                        tl = mm32(qln.transpose(-1, -2), s['ql'])
                        tr = mm32(qrn.transpose(-1, -2), s['qr'])
                        s['m'].copy_(mm32(torch.bmm(tl.to(BF16), s['m']), tr.to(BF16).transpose(-1, -2)).to(BF16))
                        s['v'].copy_(mm32(torch.bmm(tl.square().to(BF16), s['v']), tr.square().to(BF16).transpose(-1, -2)).clamp_min(0.0).to(BF16))
                        s['ql'].copy_(qln); s['qr'].copy_(qrn)
                else:
                    ord_fn(params, grads, s['m'], s['v'], s['cs'], s['qs'], s['age'], s['lr'])
                    if do_qr:
                        if dev.type == 'cuda':
                            torch.backends.cuda.matmul.allow_tf32 = False
                        qn = self._refresh_factor(s['cs'], s['qs'], dev.type)
                        if dev.type == 'cuda':
                            torch.backends.cuda.matmul.allow_tf32 = True
                        t_mat = mm32(qn.transpose(-1, -2), s['qs'])
                        if mode == 'left':
                            s['m'].copy_(mm32(t_mat.to(BF16), s['m']).to(BF16))
                            s['v'].copy_(mm32(t_mat.square().to(BF16), s['v']).clamp_min(0.0).to(BF16))
                        else:
                            s['m'].copy_(mm32(s['m'], t_mat.to(BF16).transpose(-1, -2)).to(BF16))
                            s['v'].copy_(mm32(s['v'], t_mat.square().to(BF16).transpose(-1, -2)).clamp_min(0.0).to(BF16))
                        s['qs'].copy_(qn)
        finally:
            if torch.cuda.is_available():
                torch.backends.cuda.matmul.allow_tf32 = prev_tf32


class RegularFP32SOAP(torch.optim.Optimizer):
    """Faithful published FP32 two-sided SOAP baseline (Vyas et al. 2024).

    Full FP32 M, V, C, Q; exact FP32 eigh cold init; periodic FP32 Householder QR
    subspace iteration with exact eigenvalue-descending V reordering (or optional
    squared-overlap V transport via v_policy='overlap'); per-parameter
    in-place covariance updates so 417M (4096x4096) fits cleanly in 32 GiB VRAM.
    """

    def __init__(self, params, *, lr=2.5e-3, betas=(0.95, 0.95), shampoo_beta=0.95, eps=1e-8,
                 weight_decay=0.10, qr_freq=10, max_precond_dim=10000, v_policy: str = 'perm'):
        if v_policy not in ('perm', 'overlap'):
            raise ValueError(f'Invalid v_policy: {v_policy}')
        super().__init__(params, dict(
            lr=lr, betas=tuple(betas), shampoo_beta=shampoo_beta, eps=eps, weight_decay=weight_decay,
        ))
        self.qr_freq = int(qr_freq)
        self.max_precond_dim = int(max_precond_dim)
        self.v_policy = str(v_policy)
        self.call = 0
        self.last_event = None
        self.qr_fallbacks = 0

    @staticmethod
    def _eigh_desc(c_mat: torch.Tensor) -> torch.Tensor:
        d = c_mat.shape[0]
        eye = torch.eye(d, device=c_mat.device, dtype=FP32)
        try:
            q = torch.linalg.eigh(c_mat + 1e-30 * eye)[1]
        except RuntimeError:
            q = torch.linalg.eigh(c_mat.double() + 1e-30 * eye.double())[1].float()
        return q.flip(-1).contiguous()

    @torch.no_grad()
    def step(self):
        self.call += 1
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if torch.cuda.is_available() else False
        try:
            for g in self.param_groups:
                b1, b2 = g['betas']
                cb, lr, wd, eps = g['shampoo_beta'], g['lr'], g['weight_decay'], g['eps']
                for p in g['params']:
                    if p.grad is None:
                        continue
                    gf = p.grad.float()
                    m_d, n_d = gf.shape
                    pl = m_d <= self.max_precond_dim
                    pr = n_d <= self.max_precond_dim
                    s = self.state[p]

                    if not s:
                        s['step'] = 0
                        s['m'] = torch.zeros_like(gf)
                        s['v'] = torch.zeros_like(gf)
                        self.last_event = 'cold'
                        if gf.is_cuda:
                            torch.backends.cuda.matmul.allow_tf32 = False
                        if pl:
                            s['cl'] = (1.0 - cb) * (gf @ gf.T)
                            s['ql'] = self._eigh_desc(s['cl'])
                        if pr:
                            s['cr'] = (1.0 - cb) * (gf.T @ gf)
                            s['qr'] = self._eigh_desc(s['cr'])
                        if gf.is_cuda:
                            torch.backends.cuda.matmul.allow_tf32 = prev_tf32
                        continue

                    s['step'] += 1
                    age = int(s['step'])
                    do_qr = (age % self.qr_freq == 0)
                    self.last_event = 'qr' if do_qr else 'ordinary'

                    m, v = s['m'], s['v']
                    m.mul_(b1).add_(gf, alpha=1.0 - b1)
                    if pl and pr:
                        ql, qr = s['ql'], s['qr']
                        gp = (ql.T @ gf) @ qr
                        mp = (ql.T @ m) @ qr
                    elif pl:
                        ql = s['ql']
                        gp = ql.T @ gf
                        mp = ql.T @ m
                    elif pr:
                        qr = s['qr']
                        gp = gf @ qr
                        mp = m @ qr
                    else:
                        gp, mp = gf, m

                    v.mul_(b2).addcmul_(gp, gp, value=1.0 - b2)
                    corr = math.sqrt(1.0 - b2 ** age) / (1.0 - b1 ** age)
                    up = (mp / (v.sqrt() + eps)) * corr

                    if pl and pr:
                        u = (ql @ up) @ qr.T
                    elif pl:
                        u = ql @ up
                    elif pr:
                        u = up @ qr.T
                    else:
                        u = up

                    p.copy_((p.float() - lr * u).mul_(1.0 - lr * wd).to(p.dtype))

                    if pl:
                        s['cl'].addmm_(gf, gf.T, beta=cb, alpha=1.0 - cb)
                    if pr:
                        s['cr'].addmm_(gf.T, gf, beta=cb, alpha=1.0 - cb)

                    if do_qr:
                        if gf.is_cuda:
                            torch.backends.cuda.matmul.allow_tf32 = False
                        if pl:
                            cq = s['cl'] @ s['ql']
                            idx = (s['ql'] * cq).sum(dim=-2).argsort(descending=True)
                            q_ln = torch.linalg.qr(cq.index_select(1, idx), mode='reduced').Q
                            if self.v_policy == 'overlap':
                                p_l = (q_ln.T @ s['ql']).square()
                                v.copy_((p_l @ v).clamp_min(0.0))
                            else:
                                v.copy_(v.index_select(0, idx))
                            s['ql'].copy_(q_ln)
                        if pr:
                            cq = s['cr'] @ s['qr']
                            idx = (s['qr'] * cq).sum(dim=-2).argsort(descending=True)
                            q_rn = torch.linalg.qr(cq.index_select(1, idx), mode='reduced').Q
                            if self.v_policy == 'overlap':
                                p_r = (q_rn.T @ s['qr']).square()
                                v.copy_((v @ p_r.T).clamp_min(0.0))
                            else:
                                v.copy_(v.index_select(1, idx))
                            s['qr'].copy_(q_rn)
                        if gf.is_cuda:
                            torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        finally:
            if torch.cuda.is_available():
                torch.backends.cuda.matmul.allow_tf32 = prev_tf32


class WarmShampoo(torch.optim.Optimizer):
    """Self-contained Warm-Refresh BCGS2 Shampoo baseline (coupled KL or Adam-grafted)."""

    def __init__(self, params, *, lr=1.5e-3, betas=(0.95, 0.95), shampoo_beta=0.95, eps=1e-8,
                 weight_decay=0.05, variant='graft', refresh_freq=5, max_precond_dim=1536,
                 bcgs2_panels=8, eps_rel=1e-3, rms_cap=1.0):
        raw = list(params)
        if raw and isinstance(raw[0], torch.Tensor):
            raw = [dict(params=raw)]
        grouped: OrderedDict = OrderedDict()
        for g in raw:
            vals = list(g['params'])
            names = g.get('param_names', [f'p{i}' for i in range(len(vals))])
            for nm, p in zip(names, vals):
                rate = float(g.get('lr', lr))
                wd = float(g.get('weight_decay', weight_decay))
                pk = float(g.get('peak_lr', rate))
                pl = p.shape[0] <= max_precond_dim
                pr = p.shape[1] <= max_precond_dim
                mode = 'two_sided' if (pl and pr) else ('left' if pl else 'right')
                key = (mode, tuple(p.shape), p.device, rate, wd, pk)
                tgt = grouped.setdefault(key, dict(params=[], param_names=[], lr=rate, peak_lr=pk, weight_decay=wd, mode=mode))
                tgt['params'].append(p); tgt['param_names'].append(nm)
        super().__init__(list(grouped.values()), dict(
            lr=lr, betas=tuple(betas), shampoo_beta=shampoo_beta, eps=eps, weight_decay=weight_decay,
        ))
        self.variant = str(variant)
        self.refresh_freq = int(refresh_freq)
        self.bcgs2_panels = int(bcgs2_panels)
        self.eps_rel = float(eps_rel)
        self.rms_cap = float(rms_cap)
        self.call = 0
        self.last_event = None
        self.qr_fallbacks = 0

    def _inv_root(self, c_mat: torch.Tensor, q_mat: torch.Tensor, power: float, bc2: float) -> tuple[torch.Tensor, torch.Tensor]:
        if c_mat.shape[-1] % self.bcgs2_panels == 0 and c_mat.shape[-1] >= 64:
            qn, _, ok, _ = qr_basis_bcgs2_cholqr(c_mat, q_mat, BF16, num_panels=self.bcgs2_panels, orth_tol=1e-2)
            if bool((~ok).any()):
                qn = qn.clone()
                for i in (~ok).nonzero(as_tuple=False).flatten().tolist():
                    self.qr_fallbacks += 1
                    qn[i] = qr_basis_householder(c_mat[i:i + 1], q_mat[i:i + 1], BF16)[0][0]
        else:
            qn = qr_basis_householder(c_mat, q_mat, BF16)[0]
        qf = qn.float()
        lam = (qf * torch.bmm(c_mat, qf)).sum(dim=-2).clamp_min(0.0) / bc2
        mu = lam.mean(dim=-1, keepdim=True).clamp_min(1e-24)
        inv_l = (lam + self.eps_rel * mu + 1e-12).pow(power)
        p_mat = torch.bmm(qf * inv_l.unsqueeze(-2), qf.transpose(-1, -2)).to(BF16).contiguous()
        return qn, p_mat

    @torch.no_grad()
    def step(self):
        self.call += 1
        age = self.call - 1
        do_ref = (age > 0) and (age <= 15 or age % self.refresh_freq == 0)
        self.last_event = 'cold' if age == 0 else ('refresh' if do_ref else 'ordinary')
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if torch.cuda.is_available() else False
        try:
            for g in self.param_groups:
                params = tuple(g['params'])
                grads = tuple(p.grad for p in params)
                s = self.state[params[0]]
                mode = g['mode']
                b, m_d, n_d = len(params), params[0].shape[0], params[0].shape[1]
                dev = params[0].device
                b1, b2 = g['betas']
                cb, lr, wd, eps = g['shampoo_beta'], g['lr'], g['weight_decay'], g['eps']
                power = -0.25 if (mode == 'two_sided' and self.variant == 'graft') else -0.5

                if not s:
                    gb = torch.stack(grads).to(BF16)
                    gf = gb.float()
                    s['m'] = torch.zeros(b, m_d, n_d, device=dev, dtype=BF16)
                    if self.variant == 'graft':
                        s['v'] = torch.zeros_like(s['m'])
                    bc2_0 = 1.0 - cb
                    if mode in ('two_sided', 'left'):
                        eye_l = torch.eye(m_d, device=dev, dtype=BF16).unsqueeze(0).expand(b, -1, -1).contiguous()
                        s['cl'] = (1.0 - cb) * mm32(gb, gb.transpose(-1, -2)) / float(n_d)
                        s['ql'] = eye_l
                        s['pl'] = eye_l.clone()
                    if mode in ('two_sided', 'right'):
                        eye_r = torch.eye(n_d, device=dev, dtype=BF16).unsqueeze(0).expand(b, -1, -1).contiguous()
                        s['cr'] = (1.0 - cb) * mm32(gb.transpose(-1, -2), gb) / float(m_d)
                        s['qr'] = eye_r
                        s['pr'] = eye_r.clone()
                    continue

                p = torch.stack(params)
                gb = torch.stack(grads).to(BF16)
                gf = gb.float()
                mf = b1 * s['m'].float() + (1.0 - b1) * gf
                bc1 = 1.0 - b1 ** age
                mb = (mf / bc1).to(BF16)
                if mode == 'two_sided':
                    u = mm32(torch.bmm(s['pl'], mb), s['pr'])
                elif mode == 'left':
                    u = mm32(s['pl'], mb)
                else:
                    u = mm32(mb, s['pr'])

                if self.variant == 'graft':
                    vf = b2 * s['v'].float() + (1.0 - b2) * gf.square()
                    s['v'].copy_(vf.to(BF16))
                    bc2_v = 1.0 - b2 ** age
                    u_adam = (mf / bc1) / ((vf / bc2_v).sqrt() + eps)
                    g_scale = u_adam.norm(dim=(1, 2), keepdim=True) / u.norm(dim=(1, 2), keepdim=True).clamp_min(1e-12)
                    u = u * g_scale
                elif self.rms_cap > 0.0:
                    u_rms = u.square().mean(dim=(1, 2)).sqrt().clamp_min(1e-12)
                    u = u * torch.minimum(torch.ones_like(u_rms), self.rms_cap / u_rms).view(b, 1, 1)

                p.copy_((p - lr * u) * (1.0 - lr * wd))
                s['m'].copy_(mf.to(BF16))
                for param, val in zip(params, p.unbind(0)):
                    param.copy_(val)

                # Update covariances (coupled KL if variant='kl', raw if 'graft')
                if self.variant == 'kl' and mode == 'two_sided':
                    gpr = torch.bmm(gb, s['pr'])
                    plg = torch.bmm(s['pl'], gb)
                    s['cl'].mul_(cb).add_(mm32(gpr, gpr.transpose(-1, -2)), alpha=(1.0 - cb) / float(n_d))
                    s['cr'].mul_(cb).add_(mm32(plg.transpose(-1, -2), plg), alpha=(1.0 - cb) / float(m_d))
                else:
                    if mode in ('two_sided', 'left'):
                        s['cl'].mul_(cb).add_(mm32(gb, gb.transpose(-1, -2)), alpha=(1.0 - cb) / float(n_d))
                    if mode in ('two_sided', 'right'):
                        s['cr'].mul_(cb).add_(mm32(gb.transpose(-1, -2), gb), alpha=(1.0 - cb) / float(m_d))

                if do_ref:
                    bc2_c = 1.0 - cb ** (age + 1)
                    if dev.type == 'cuda':
                        torch.backends.cuda.matmul.allow_tf32 = False
                    if mode in ('two_sided', 'left'):
                        s['ql'], s['pl'] = self._inv_root(s['cl'], s['ql'], power, bc2_c)
                    if mode in ('two_sided', 'right'):
                        s['qr'], s['pr'] = self._inv_root(s['cr'], s['qr'], power, bc2_c)
                    if dev.type == 'cuda':
                        torch.backends.cuda.matmul.allow_tf32 = True
        finally:
            if torch.cuda.is_available():
                torch.backends.cuda.matmul.allow_tf32 = prev_tf32


def _subspace_refresh_factor(y_ext: torch.Tensor, q_ext: torch.Tensor):
    """Sorted guarded sCholQR3 + trans_Y sketch transport (zero dim x dim covariance!)."""
    qf = q_ext.float()
    scores = (qf * y_ext).sum(dim=-2)
    order = scores.argsort(dim=-1, descending=True)
    idx = order.unsqueeze(-2).expand_as(y_ext)
    y_ord = y_ext.gather(-1, idx)
    q_ord = qf.gather(-1, idx)
    u_new, ok, _ = cholqr_shifted_guarded(y_ord, passes=3, orth_tol=1e-2)
    fallbacks = 0
    if bool((~ok).any()):
        u_new = u_new.clone()
        for i in (~ok).nonzero(as_tuple=False).flatten().tolist():
            fallbacks += 1
            u_new[i] = torch.linalg.qr(y_ord[i], mode='reduced').Q
    t_ext = torch.bmm(q_ord.transpose(-1, -2), u_new)
    y_new = torch.bmm(y_ord, t_ext)
    return u_new.to(BF16).contiguous(), y_new.contiguous(), fallbacks


def _subspace_ord_large_left(params, grads, m_c, v_c, m_r, v_r, c_s, q_s, y_ext, q_ext, age, lr, *,
                             r, beta1, beta2, cov_beta, eps, weight_decay):
    p, g = torch.stack(params), torch.stack(grads)
    gb = g.to(BF16)
    qc = q_ext[:, :, :r]
    g_s = torch.bmm(gb, q_s)
    g_core = torch.bmm(qc.transpose(-1, -2), g_s)
    g_res = torch.baddbmm(g_s, qc, g_core, beta=1.0, alpha=-1.0)
    mcf = beta1 * m_c.float() + (1.0 - beta1) * g_core.float()
    vcf = beta2 * v_c.float() + (1.0 - beta2) * g_core.float().square()
    mrf = beta1 * m_r.float() + (1.0 - beta1) * g_res.float()
    vrf = beta2 * v_r.float() + (1.0 - beta2) * g_res.float().square()
    uc = (mcf / (vcf.sqrt() + eps)).to(BF16)
    ur = (mrf / (vrf.sqrt() + eps)).to(BF16)
    ur = torch.baddbmm(ur, qc, torch.bmm(qc.transpose(-1, -2), ur), beta=1.0, alpha=-1.0)
    u_s = torch.baddbmm(ur, qc, uc, beta=1.0, alpha=1.0)
    u_w = mm32(u_s, q_s.transpose(-1, -2))
    corr = torch.sqrt(1.0 - beta2 ** age) / (1.0 - beta1 ** age)
    p.copy_((p - lr * corr * u_w) * (1.0 - lr * weight_decay))
    m_c.copy_(mcf.to(BF16)); v_c.copy_(vcf.to(BF16))
    m_r.copy_(mrf.to(BF16)); v_r.copy_(vrf.to(BF16))
    c_s.mul_(cov_beta).add_(mm32(gb.transpose(-1, -2), gb), alpha=1.0 - cov_beta)
    gtq = torch.bmm(gb.transpose(-1, -2), q_ext)
    y_ext.mul_(cov_beta).add_(mm32(gb, gtq), alpha=1.0 - cov_beta)
    for parameter, value in zip(params, p.unbind(0)):
        parameter.copy_(value)


def _subspace_ord_large_right(params, grads, m_c, v_c, m_r, v_r, c_s, q_s, y_ext, q_ext, age, lr, *,
                              r, beta1, beta2, cov_beta, eps, weight_decay):
    p, g = torch.stack(params), torch.stack(grads)
    gb = g.to(BF16)
    qc = q_ext[:, :, :r]
    g_s = torch.bmm(q_s.transpose(-1, -2), gb)
    g_core = torch.bmm(g_s, qc)
    g_res = torch.baddbmm(g_s, g_core, qc.transpose(-1, -2), beta=1.0, alpha=-1.0)
    mcf = beta1 * m_c.float() + (1.0 - beta1) * g_core.float()
    vcf = beta2 * v_c.float() + (1.0 - beta2) * g_core.float().square()
    mrf = beta1 * m_r.float() + (1.0 - beta1) * g_res.float()
    vrf = beta2 * v_r.float() + (1.0 - beta2) * g_res.float().square()
    uc = (mcf / (vcf.sqrt() + eps)).to(BF16)
    ur = (mrf / (vrf.sqrt() + eps)).to(BF16)
    ur = torch.baddbmm(ur, torch.bmm(ur, qc), qc.transpose(-1, -2), beta=1.0, alpha=-1.0)
    u_s = torch.baddbmm(ur, uc, qc.transpose(-1, -2), beta=1.0, alpha=1.0)
    u_w = mm32(q_s, u_s)
    corr = torch.sqrt(1.0 - beta2 ** age) / (1.0 - beta1 ** age)
    p.copy_((p - lr * corr * u_w) * (1.0 - lr * weight_decay))
    m_c.copy_(mcf.to(BF16)); v_c.copy_(vcf.to(BF16))
    m_r.copy_(mrf.to(BF16)); v_r.copy_(vrf.to(BF16))
    c_s.mul_(cov_beta).add_(mm32(gb, gb.transpose(-1, -2)), alpha=1.0 - cov_beta)
    gq = torch.bmm(gb, q_ext)
    y_ext.mul_(cov_beta).add_(mm32(gb.transpose(-1, -2), gq), alpha=1.0 - cov_beta)
    for parameter, value in zip(params, p.unbind(0)):
        parameter.copy_(value)


class SubspaceCoreResSOAP(torch.optim.Optimizer):
    """Subspace Low-Rank Core/Residual SOAP: full 2-sided SOAP <= small_dim, thin linear-EMA
    subspace + exact Core<->Residual V transport on wide dims (> small_dim).
    """

    def __init__(self, params, *, lr=1.5e-3, betas=(0.95, 0.95), shampoo_beta=0.95, eps=1e-8,
                 weight_decay=0.05, refresh_freq=10, rank_large: int = 384, oversample: int = 32,
                 small_dim: int = 1536, bcgs2_panels: int = 8, compile_kernels: bool = True):
        from procrustes_soap import _ordinary_group_inplace
        self._ord_two_sided = _ordinary_group_inplace
        raw = list(params)
        if raw and isinstance(raw[0], torch.Tensor):
            raw = [dict(params=raw)]
        grouped: OrderedDict = OrderedDict()
        for g in raw:
            vals = list(g['params'])
            names = g.get('param_names', [str(i) for i in range(len(vals))])
            for nm, p in zip(names, vals):
                rate = float(g.get('lr', lr))
                wd = float(g.get('weight_decay', weight_decay))
                pk = float(g.get('peak_lr', rate))
                m_d, n_d = p.shape
                if m_d <= small_dim and n_d <= small_dim:
                    gmode = 'full_sq'
                elif m_d > small_dim:
                    gmode = 'sub_left'
                else:
                    gmode = 'sub_right'
                key = (gmode, tuple(p.shape), p.device, rate, wd, pk)
                tgt = grouped.setdefault(key, dict(
                    params=[], param_names=[], lr=rate, peak_lr=pk, weight_decay=wd, gmode=gmode,
                ))
                tgt['params'].append(p); tgt['param_names'].append(nm)
        super().__init__(list(grouped.values()), dict(
            lr=lr, betas=tuple(betas), shampoo_beta=shampoo_beta, eps=eps, weight_decay=weight_decay,
        ))
        self.refresh_freq = int(refresh_freq)
        self.rank_large = int(rank_large)
        self.oversample = int(oversample)
        self.small_dim = int(small_dim)
        self.bcgs2_panels = int(bcgs2_panels)
        self.compile_kernels = bool(compile_kernels)
        self.call = 0
        self.last_event = None
        self.proc_fallbacks = 0
        self.qr_fallbacks = 0
        self.refresh_fallbacks = 0
        self._ord_fns: dict = {}
        self._bcgs_fn = None

    def _compile(self, fn, dev_type):
        return torch.compile(fn, fullgraph=True, dynamic=False) if (self.compile_kernels and dev_type == 'cuda') else fn

    def _rank_for_dim(self, d: int) -> tuple[int, int]:
        r = min(self.rank_large, max(8, d // 2))
        ext = min(d, r + self.oversample)
        return r, ext

    def _get_bcgs(self, dev_type):
        if self._bcgs_fn is None:
            p = self.bcgs2_panels
            def _bcgs(c_i, q_i):
                qn, _, ok, _ = qr_basis_bcgs2_cholqr(c_i, q_i, BF16, num_panels=p, orth_tol=1e-2)
                return qn, ok
            self._bcgs_fn = self._compile(_bcgs, dev_type)
        return self._bcgs_fn

    def _refresh_small_side(self, c_i, q_i, dev_type):
        if c_i.shape[-1] % self.bcgs2_panels == 0 and c_i.shape[-1] >= 64:
            qn, ok = self._get_bcgs(dev_type)(c_i, q_i)
            if bool((~ok).any()):
                qn = qn.clone()
                for i in (~ok).nonzero(as_tuple=False).flatten().tolist():
                    self.qr_fallbacks += 1
                    qn[i:i + 1] = qr_basis_householder(c_i[i:i + 1], q_i[i:i + 1], BF16)[0]
            return qn
        return qr_basis_householder(c_i, q_i, BF16)[0]

    def _get_ord(self, group, shape):
        from functools import partial
        dev = group['params'][0].device.type
        gm = group['gmode']
        m_d, n_d = shape
        r_l, _ = self._rank_for_dim(m_d)
        r_r, _ = self._rank_for_dim(n_d)
        key = (gm, dev, r_l, r_r, group['betas'], group['shampoo_beta'], group['eps'], group['weight_decay'])
        if key not in self._ord_fns:
            cfg = dict(
                beta1=group['betas'][0], beta2=group['betas'][1],
                cov_beta=group['shampoo_beta'], eps=group['eps'], weight_decay=group['weight_decay'],
            )
            if gm == 'full_sq':
                self._ord_fns[key] = partial(self._compile(self._ord_two_sided, dev), compute_dtype=BF16, **cfg)
            elif gm == 'sub_left':
                self._ord_fns[key] = partial(self._compile(_subspace_ord_large_left, dev), r=r_l, **cfg)
            else:
                self._ord_fns[key] = partial(self._compile(_subspace_ord_large_right, dev), r=r_r, **cfg)
        return self._ord_fns[key]

    @staticmethod
    def _cold_init_thin_q(g_mat: torch.Tensor, ext: int, side: str) -> torch.Tensor:
        b, m_d, n_d = g_mat.shape
        dim = m_d if side == 'left' else n_d
        slices = []
        for i in range(b):
            u, _, vh = torch.linalg.svd(g_mat[i].float(), full_matrices=False)
            qi = u[:, :ext] if side == 'left' else vh[:ext, :].T
            if qi.shape[-1] < ext:
                pad = torch.randn(dim, ext - qi.shape[-1], device=g_mat.device, dtype=FP32)
                pad = pad - qi @ (qi.T @ pad)
                pad = torch.linalg.qr(pad, mode='reduced').Q
                qi = torch.cat([qi, pad], dim=-1)
            slices.append(qi)
        return torch.stack(slices, dim=0).to(BF16).contiguous()

    @torch.no_grad()
    def step(self):
        self.call += 1
        age = self.call - 1
        do_ref = (age > 0) and (age % self.refresh_freq == 0)
        self.last_event = 'cold' if age == 0 else ('sub_ref' if do_ref else 'ordinary')
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if torch.cuda.is_available() else False
        try:
            for group in self.param_groups:
                params = tuple(group['params'])
                if all(p.grad is None for p in params):
                    continue
                grads = tuple(p.grad if p.grad is not None else torch.zeros_like(p) for p in params)
                s = self.state[params[0]]
                gm = group['gmode']
                b, m_d, n_d = len(params), params[0].shape[0], params[0].shape[1]
                dev = params[0].device
                cb = group['shampoo_beta']

                if not s:
                    gb = torch.stack(grads).to(BF16)
                    if gm == 'full_sq':
                        s['m'] = torch.zeros(b, m_d, n_d, device=dev, dtype=BF16)
                        s['v'] = torch.zeros_like(s['m'])
                        s['cl'] = covariance_ema(torch.zeros(b, m_d, m_d, device=dev, dtype=FP32), gb, cb)
                        s['cr'] = covariance_ema(torch.zeros(b, n_d, n_d, device=dev, dtype=FP32), gb.transpose(-1, -2), cb)
                        for ck, qk in (('cl', 'ql'), ('cr', 'qr')):
                            mat = 0.5 * (s[ck] + s[ck].transpose(-1, -2))
                            s[qk] = torch.linalg.eigh(mat).eigenvectors.flip(-1).to(BF16).contiguous()
                    elif gm == 'sub_left':
                        r_l, ext_l = self._rank_for_dim(m_d)
                        s['m_c'] = torch.zeros(b, r_l, n_d, device=dev, dtype=BF16)
                        s['v_c'] = torch.zeros_like(s['m_c'])
                        s['m_r'] = torch.zeros(b, m_d, n_d, device=dev, dtype=BF16)
                        s['v_r'] = torch.zeros_like(s['m_r'])
                        s['c_s'] = covariance_ema(torch.zeros(b, n_d, n_d, device=dev, dtype=FP32), gb.transpose(-1, -2), cb)
                        mat = 0.5 * (s['c_s'] + s['c_s'].transpose(-1, -2))
                        s['q_s'] = torch.linalg.eigh(mat).eigenvectors.flip(-1).to(BF16).contiguous()
                        s['q_ext'] = self._cold_init_thin_q(gb, ext_l, 'left')
                        s['y_ext'] = (1.0 - cb) * mm32(gb, torch.bmm(gb.transpose(-1, -2), s['q_ext']))
                    else:
                        r_r, ext_r = self._rank_for_dim(n_d)
                        s['m_c'] = torch.zeros(b, m_d, r_r, device=dev, dtype=BF16)
                        s['v_c'] = torch.zeros_like(s['m_c'])
                        s['m_r'] = torch.zeros(b, m_d, n_d, device=dev, dtype=BF16)
                        s['v_r'] = torch.zeros_like(s['m_r'])
                        s['c_s'] = covariance_ema(torch.zeros(b, m_d, m_d, device=dev, dtype=FP32), gb, cb)
                        mat = 0.5 * (s['c_s'] + s['c_s'].transpose(-1, -2))
                        s['q_s'] = torch.linalg.eigh(mat).eigenvectors.flip(-1).to(BF16).contiguous()
                        s['q_ext'] = self._cold_init_thin_q(gb, ext_r, 'right')
                        s['y_ext'] = (1.0 - cb) * mm32(gb.transpose(-1, -2), torch.bmm(gb, s['q_ext']))
                    s['age'] = torch.zeros((), device=dev, dtype=FP32)
                    s['lr'] = torch.tensor(group['lr'], device=dev, dtype=FP32)
                    continue

                s['age'].fill_(age)
                s['lr'].fill_(group['lr'])
                ord_fn = self._get_ord(group, (m_d, n_d))
                if gm == 'full_sq':
                    ord_fn(params, grads, s['m'], s['v'], s['cl'], s['cr'], s['ql'], s['qr'], s['age'], s['lr'])
                    if do_ref:
                        if dev.type == 'cuda':
                            torch.backends.cuda.matmul.allow_tf32 = False
                        q_ln = self._refresh_small_side(s['cl'], s['ql'], dev.type)
                        q_rn = self._refresh_small_side(s['cr'], s['qr'], dev.type)
                        if dev.type == 'cuda':
                            torch.backends.cuda.matmul.allow_tf32 = True
                        s['m'].copy_(transport_moment_dense(s['m'], s['ql'], s['qr'], q_ln, q_rn, BF16))
                        s['v'].copy_(transport_variance_dense(s['v'], s['ql'], s['qr'], q_ln, q_rn, BF16))
                        s['ql'].copy_(q_ln); s['qr'].copy_(q_rn)
                else:
                    ord_fn(params, grads, s['m_c'], s['v_c'], s['m_r'], s['v_r'],
                           s['c_s'], s['q_s'], s['y_ext'], s['q_ext'], s['age'], s['lr'])
                    if do_ref:
                        r_act = self._rank_for_dim(m_d if gm == 'sub_left' else n_d)[0]
                        if dev.type == 'cuda':
                            torch.backends.cuda.matmul.allow_tf32 = False
                        q_ext_n, y_ext_n, fb_s = _subspace_refresh_factor(s['y_ext'], s['q_ext'])
                        self.proc_fallbacks += fb_s
                        q_s_n = self._refresh_small_side(s['c_s'], s['q_s'], dev.type)
                        if dev.type == 'cuda':
                            torch.backends.cuda.matmul.allow_tf32 = True

                        qc_o = s['q_ext'][:, :, :r_act]
                        qc_n = q_ext_n[:, :, :r_act]
                        t_s = mm32(q_s_n.transpose(-1, -2), s['q_s'])
                        t_sc, p_sc = t_s.to(BF16), t_s.square().to(BF16)
                        t_l = mm32(qc_n.transpose(-1, -2), qc_o)
                        r_perp = qc_n.float() - torch.bmm(qc_o.float(), t_l.transpose(-1, -2))
                        s_perp = qc_o.float() - torch.bmm(qc_n.float(), t_l)
                        p_l = t_l.square().to(BF16)
                        r2_c = r_perp.square().to(BF16)
                        s2_c = s_perp.square().to(BF16)
                        d_res = (1.0 - r_perp.square().sum(dim=-1)).clamp_min(0.0)

                        if gm == 'sub_left':
                            ms_o = torch.baddbmm(s['m_r'], qc_o, s['m_c'], beta=1.0, alpha=1.0)
                            ms_n = torch.bmm(ms_o, t_sc.transpose(-1, -2))
                            mc_n = torch.bmm(qc_n.transpose(-1, -2), ms_n)
                            mr_n = torch.baddbmm(ms_n, qc_n, mc_n, beta=1.0, alpha=-1.0)
                            vc_s = mm32(s['v_c'], p_sc.transpose(-1, -2)).clamp_min(0.0).to(BF16)
                            vr_s = mm32(s['v_r'], p_sc.transpose(-1, -2)).clamp_min(0.0).to(BF16)
                            vc_n = (mm32(p_l, vc_s) + mm32(r2_c.transpose(-1, -2), vr_s)).clamp_min(0.0).to(BF16)
                            vr_n = (d_res.unsqueeze(-1) * vr_s.float() + mm32(s2_c, vc_s)).clamp_min(0.0).to(BF16)
                        else:
                            ms_o = torch.baddbmm(s['m_r'], s['m_c'], qc_o.transpose(-1, -2), beta=1.0, alpha=1.0)
                            ms_n = torch.bmm(t_sc, ms_o)
                            mc_n = torch.bmm(ms_n, qc_n)
                            mr_n = torch.baddbmm(ms_n, mc_n, qc_n.transpose(-1, -2), beta=1.0, alpha=-1.0)
                            vc_s = mm32(p_sc, s['v_c']).clamp_min(0.0).to(BF16)
                            vr_s = mm32(p_sc, s['v_r']).clamp_min(0.0).to(BF16)
                            vc_n = (mm32(vc_s, p_l.transpose(-1, -2)) + mm32(vr_s, r2_c)).clamp_min(0.0).to(BF16)
                            vr_n = (vr_s.float() * d_res.unsqueeze(-2) + mm32(vc_s, s2_c.transpose(-1, -2))).clamp_min(0.0).to(BF16)

                        s['m_c'].copy_(mc_n); s['m_r'].copy_(mr_n)
                        s['v_c'].copy_(vc_n); s['v_r'].copy_(vr_n)
                        s['q_ext'].copy_(q_ext_n); s['y_ext'].copy_(y_ext_n); s['q_s'].copy_(q_s_n)
        finally:
            if torch.cuda.is_available():
                torch.backends.cuda.matmul.allow_tf32 = prev_tf32


class SplitOpt:
    def __init__(self, matrix, auxiliary):
        self.matrix = matrix
        self.auxiliary = auxiliary
        self.param_groups = matrix.param_groups + auxiliary.param_groups

    def step(self):
        self.matrix.step()
        self.auxiliary.step()

    def state_dict(self):
        return dict(matrix=self.matrix.state_dict(), auxiliary=self.auxiliary.state_dict())

    def load_state_dict(self, sd):
        self.matrix.load_state_dict(sd['matrix'])
        self.auxiliary.load_state_dict(sd['auxiliary'])
        self.param_groups = self.matrix.param_groups + self.auxiliary.param_groups


# =============================================================================
# 3. FineWeb-Edu 10BT Deterministic Zero-Copy Memmap Dataset
# =============================================================================
class FineWebMemmap:
    """Zero-copy deterministic window sampler over flat uint16 FineWeb-Edu bins."""

    def __init__(self, bin_path: Path, seq_len: int, *, shuffle_seed: Optional[int] = None):
        if not bin_path.exists():
            raise FileNotFoundError(f'Missing FineWeb bin: {bin_path}')
        self.arr = np.memmap(bin_path, dtype=np.uint16, mode='r')
        self.seq_len = int(seq_len)
        self.n_windows = (len(self.arr) - 1) // self.seq_len
        if self.n_windows < 1:
            raise ValueError(f'Bin too short ({len(self.arr)} tokens) for seq_len={seq_len}')
        self.shuffle_seed = shuffle_seed
        # Deterministic coprime linear permutation over [0, n_windows) -> zero RAM allocation!
        if shuffle_seed is not None:
            rng = np.random.default_rng(shuffle_seed)
            mult = int(rng.integers(1, max(2, self.n_windows))) | 1
            while math.gcd(mult, self.n_windows) != 1:
                mult += 2
            self._mult = mult
            self._offset = int(rng.integers(0, self.n_windows))
        else:
            self._mult = 1
            self._offset = 0

    def get_batch(self, global_start: int, count: int) -> np.ndarray:
        out = np.empty((count, self.seq_len + 1), dtype=np.int64)
        for i in range(count):
            idx = ((global_start + i) * self._mult + self._offset) % self.n_windows
            pos = idx * self.seq_len
            out[i] = self.arr[pos: pos + self.seq_len + 1]
        return out


def lr_multiplier(step: int, *, horizon: int, warmup: int, schedule: str,
                  min_ratio: float, decay_frac: float) -> float:
    if step <= warmup:
        return step / float(max(1, warmup))
    if schedule == 'cosine':
        prog = min(1.0, (step - warmup) / float(max(1, horizon - warmup)))
        return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))
    if schedule == 'wsd':
        decay_steps = max(1, int(round(horizon * decay_frac)))
        stable_end = max(warmup, horizon - decay_steps)
        if step <= stable_end:
            return 1.0
        prog = min(1.0, (step - stable_end) / float(decay_steps))
        return 1.0 - (1.0 - min_ratio) * prog
    raise ValueError(f'Unknown schedule: {schedule}')


def tensor_digest(named_tensors) -> str:
    h = hashlib.sha256()
    for name, t in named_tensors:
        h.update(name.encode())
        arr = t.detach().float().cpu().contiguous().numpy()
        h.update(arr.tobytes())
    return h.hexdigest()


def state_bytes(opt) -> int:
    seen, total = set(), 0
    def acc(obj):
        nonlocal total
        if isinstance(obj, torch.Tensor):
            k = (obj.data_ptr(), obj.numel(), obj.element_size())
            if k not in seen:
                seen.add(k)
                total += obj.numel() * obj.element_size()
        elif isinstance(obj, dict):
            for v in obj.values():
                acc(v)
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                acc(v)
    acc(opt.state)
    return total


def group_model_params(model: nn.Module, *, mat_lr: float, aux_lr: float, wd: float):
    groups = {}
    seen = set()
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        parent, _, leaf = name.rpartition('.')
        mod = model.get_submodule(parent) if parent else model
        is_mat = (name.startswith('blocks.') and isinstance(mod, nn.Linear) and leaf == 'weight' and p.ndim == 2)
        decay = (leaf == 'weight') and isinstance(mod, (nn.Linear, nn.Conv2d))
        role = 'matrix' if is_mat else 'auxiliary'
        rate = mat_lr if is_mat else aux_lr
        g = groups.setdefault((role, decay), dict(
            params=[], param_names=[], role=role, lr=rate, peak_lr=rate,
            weight_decay=wd if decay else 0.0,
        ))
        assert id(p) not in seen
        seen.add(id(p))
        g['params'].append(p)
        g['param_names'].append(name)
    assert seen == {id(p) for p in model.parameters() if p.requires_grad}
    return [g for g in groups.values() if g['role'] == 'matrix'], [g for g in groups.values() if g['role'] == 'auxiliary']


def build_optimizer(model: ModernGPT, args: argparse.Namespace) -> SplitOpt:
    mat_groups, aux_groups = group_model_params(
        model, mat_lr=args.matrix_lr, aux_lr=args.aux_lr, wd=args.weight_decay,
    )
    use_cuda = next(model.parameters()).is_cuda
    compile_k = args.compile_opt and use_cuda

    if args.optimizer == 'adamw':
        m_opt = torch.optim.AdamW(mat_groups, betas=(args.beta1, args.beta2), eps=1e-8, fused=use_cuda)
        m_opt.last_event = 'ordinary'
    elif args.optimizer == 'muon':
        m_opt = BatchedMoonlightMuon(
            mat_groups, lr=args.matrix_lr, momentum=args.beta1, nesterov=True,
            ns_steps=5, weight_decay=args.weight_decay, rms_scale=0.2, compile_kernels=compile_k,
        )
    elif args.optimizer == 'turbosoap':
        if args.soap_mode == 'one_sided':
            m_opt = TurboOneSidedSOAP(
                mat_groups, lr=args.matrix_lr, betas=(args.beta1, args.beta2),
                shampoo_beta=args.shampoo_beta, eps=1e-8, weight_decay=args.weight_decay,
                qr_freq=args.soap_qr_freq, max_precond_dim=args.soap_max_precond_dim,
                bcgs2_panels=8, qr_backend=args.soap_qr_backend, compile_kernels=compile_k,
            )
        elif args.soap_mode == 'subspace_l':
            m_opt = SubspaceCoreResSOAP(
                mat_groups, lr=args.matrix_lr, betas=(args.beta1, args.beta2),
                shampoo_beta=args.shampoo_beta, eps=1e-8, weight_decay=args.weight_decay,
                refresh_freq=args.soap_qr_freq, rank_large=args.soap_subspace_rank,
                oversample=32, small_dim=args.soap_max_precond_dim, bcgs2_panels=8,
                compile_kernels=compile_k,
            )
        else:
            m_opt = ProcrustesSOAP(
                mat_groups, lr=args.matrix_lr, betas=(args.beta1, args.beta2),
                shampoo_beta=args.shampoo_beta, eps=1e-8, weight_decay=args.weight_decay,
                proc_freq=args.soap_proc_freq, qr_freq=args.soap_qr_freq, ns_freq=0,
                panel_v_policy='structured', qr_v_policy='dense', qr_backend=args.soap_qr_backend,
                bcgs2_panels=8, max_precond_dim=args.soap_max_precond_dim,
                compile_kernels=compile_k, use_cudagraphs=False,
            )
    elif args.optimizer == 'regular_soap':
        m_opt = RegularFP32SOAP(
            mat_groups, lr=args.matrix_lr, betas=(args.beta1, args.beta2),
            shampoo_beta=args.shampoo_beta, eps=1e-8, weight_decay=args.weight_decay,
            qr_freq=args.soap_qr_freq, max_precond_dim=args.soap_max_precond_dim,
            v_policy=args.soap_v_policy,
        )
    elif args.optimizer == 'shampoo':
        m_opt = WarmShampoo(
            mat_groups, lr=args.matrix_lr, betas=(args.beta1, args.beta2),
            shampoo_beta=args.shampoo_beta, eps=1e-8, weight_decay=args.weight_decay,
            variant=args.shampoo_variant, refresh_freq=args.shampoo_refresh_freq,
            max_precond_dim=args.soap_max_precond_dim, bcgs2_panels=8,
        )
    elif args.optimizer == 'spikeflat_kl':
        sf_kw = dict(
            lr=args.matrix_lr, betas=(args.beta1, args.beta2), shampoo_beta=args.shampoo_beta,
            eps=1e-8, weight_decay=args.weight_decay, refresh_freq=args.sf_refresh_freq,
            warmup_refresh_steps=15, rank_frac=args.sf_rank_frac, rank_cap=args.sf_rank_cap,
            oversample=args.sf_oversample, eps_rel=1e-3,
            rms_cap=(None if args.sf_rms_cap <= 0 else args.sf_rms_cap),
            adam_sandwich=args.sf_adam_sandwich, split_fused='none',
            qr_passes=args.sf_qr_passes, orth_tol=1e-2, compile_kernels=compile_k,
        )
        if args.sf_wide_rank_cap > 0:
            m_opt = WideCapSpikeFlatKL(
                mat_groups, d_model=model.config['dim'], wide_rank_cap=args.sf_wide_rank_cap, **sf_kw
            )
        else:
            m_opt = SpikeFlatKLShampoo(mat_groups, **sf_kw)
    else:
        raise ValueError(f'Unknown optimizer: {args.optimizer}')

    a_opt = torch.optim.AdamW(aux_groups, betas=(0.9, 0.999), eps=1e-8, fused=use_cuda)
    return SplitOpt(m_opt, a_opt)


def ce_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1))


def evaluate_memmap(model: nn.Module, ds: FineWebMemmap, n_windows: int, eval_bs: int,
                    device: torch.device, rank: int, world: int) -> tuple[float, np.ndarray]:
    model.eval()
    local_losses = []
    # Distribute windows across ranks deterministically
    per_rank = (n_windows + world - 1) // world
    start_w = rank * per_rank
    end_w = min(n_windows, start_w + per_rank)
    with torch.no_grad():
        for w0 in range(start_w, end_w, eval_bs):
            cnt = min(eval_bs, end_w - w0)
            batch = torch.from_numpy(ds.get_batch(w0, cnt)).to(device, non_blocking=True)
            with (sdpa_kernel(SDPBackend.FLASH_ATTENTION) if device.type == 'cuda' else torch.enable_grad()):
                with torch.autocast(device_type=device.type, dtype=BF16, enabled=(device.type == 'cuda')):
                    logits = model(batch[:, :-1])
                    per_tok = F.cross_entropy(
                        logits.float().reshape(-1, logits.shape[-1]),
                        batch[:, 1:].reshape(-1),
                        reduction='none',
                    ).view(cnt, -1).mean(dim=-1)
            local_losses.extend(per_tok.cpu().tolist())
    model.train()
    if world > 1:
        gathered = [None] * world
        dist.all_gather_object(gathered, local_losses)
        all_losses = [v for sub in gathered for v in sub][:n_windows]
    else:
        all_losses = local_losses[:n_windows]
    arr = np.array(all_losses, dtype=np.float32)
    return float(arr.mean()), arr


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description='Deterministic FineWeb-Edu 10BT Multi-GPU Trainer')
    ap.add_argument('--model-preset', choices=tuple(MODEL_PRESETS.keys()), default='124m')
    ap.add_argument('--dim', type=int, default=0)
    ap.add_argument('--depth', type=int, default=0)
    ap.add_argument('--heads', type=int, default=0)
    ap.add_argument('--kv-heads', type=int, default=0)
    ap.add_argument('--ff-dim', type=int, default=0)
    ap.add_argument('--seq-len', type=int, default=1024)
    ap.add_argument('--grad-ckpt', action=argparse.BooleanOptionalAction, default=False)

    ap.add_argument('--data-dir', type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--run-name', type=str, required=True)
    ap.add_argument('--seed', type=int, default=206)

    ap.add_argument('--optimizer', choices=('adamw', 'muon', 'turbosoap', 'regular_soap', 'shampoo', 'spikeflat_kl'), required=True)
    ap.add_argument('--shampoo-variant', choices=('graft', 'kl'), default='graft')
    ap.add_argument('--shampoo-refresh-freq', type=int, default=5)
    ap.add_argument('--matrix-lr', type=float, required=True)
    ap.add_argument('--aux-lr', type=float, default=6e-4)
    ap.add_argument('--weight-decay', type=float, default=0.10)
    ap.add_argument('--beta1', type=float, default=0.95)
    ap.add_argument('--beta2', type=float, default=0.95)
    ap.add_argument('--shampoo-beta', type=float, default=0.95)
    ap.add_argument('--compile-opt', action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument('--compile-model', action=argparse.BooleanOptionalAction, default=False)

    ap.add_argument('--soap-mode', choices=('one_sided', 'two_sided', 'subspace_l'), default='one_sided')
    ap.add_argument('--soap-max-precond-dim', type=int, default=1536)
    ap.add_argument('--soap-qr-freq', type=int, default=10)
    ap.add_argument('--soap-proc-freq', type=int, default=0)
    ap.add_argument('--soap-qr-backend', choices=('bcgs2', 'householder'), default='bcgs2')
    ap.add_argument('--soap-v-policy', choices=('perm', 'overlap'), default='perm')
    ap.add_argument('--soap-subspace-rank', type=int, default=384)

    ap.add_argument('--sf-refresh-freq', type=int, default=2)
    ap.add_argument('--sf-rank-frac', type=float, default=0.25)
    ap.add_argument('--sf-rank-cap', type=int, default=384)
    ap.add_argument('--sf-wide-rank-cap', type=int, default=256)
    ap.add_argument('--sf-oversample', type=int, default=32)
    ap.add_argument('--sf-qr-passes', type=int, choices=(2, 3), default=3)
    ap.add_argument('--sf-rms-cap', type=float, default=1.0)
    ap.add_argument('--sf-adam-sandwich', action=argparse.BooleanOptionalAction, default=True)

    ap.add_argument('--global-batch', type=int, default=128)
    ap.add_argument('--microbatch', type=int, default=8)
    ap.add_argument('--steps', type=int, default=10000)
    ap.add_argument('--horizon', type=int, default=0)
    ap.add_argument('--warmup-steps', type=int, default=200)
    ap.add_argument('--schedule', choices=('cosine', 'wsd'), default='cosine')
    ap.add_argument('--min-lr-ratio', type=float, default=0.1)
    ap.add_argument('--decay-frac', type=float, default=0.15)

    ap.add_argument('--eval-windows', type=int, default=1024)
    ap.add_argument('--eval-every', type=int, default=1000)
    ap.add_argument('--save-ckpt', action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument('--resume', type=Path, default=None)
    ap.add_argument('--eval-only', action='store_true')
    ap.add_argument('--eval-sealed-test', action='store_true')
    ap.add_argument('--device', type=str, default='cuda')
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.eval_sealed_test and not args.eval_only:
        raise ValueError('Safety guard: --eval-sealed-test is only permitted with --eval-only!')

    world = int(os.environ.get('WORLD_SIZE', '1'))
    rank = int(os.environ.get('RANK', '0'))
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    is_dist = world > 1
    if is_dist:
        backend = 'nccl' if args.device == 'cuda' else 'gloo'
        dist.init_process_group(backend=backend)
    if args.device == 'cuda':
        torch.cuda.set_device(local_rank)
    device = torch.device(f'cuda:{local_rank}' if args.device == 'cuda' else 'cpu')

    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('high')
    if device.type == 'cuda':
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        torch.empty((), device=device)
        torch.cuda.reset_peak_memory_stats(device)

    torch.manual_seed(args.seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(args.seed)

    cfg = dict(MODEL_PRESETS[args.model_preset])
    for k in ('dim', 'depth', 'heads', 'kv_heads', 'ff_dim'):
        val = getattr(args, k)
        if val > 0:
            cfg[k] = val

    raw_model = ModernGPT(
        **cfg, vocab_size=50257, max_seq_len=args.seq_len,
        tie_embeddings=True, grad_ckpt=args.grad_ckpt,
    ).to(device)
    init_hash = tensor_digest(raw_model.named_parameters())
    n_total = sum(p.numel() for p in raw_model.parameters())

    opt = build_optimizer(raw_model, args)
    inner_model: nn.Module = (
        torch.compile(raw_model, dynamic=False, fullgraph=(not args.grad_ckpt))
        if (args.compile_model and device.type == 'cuda') else raw_model
    )
    ddp_model: nn.Module = DDP(inner_model, device_ids=[local_rank] if device.type == 'cuda' else None) if is_dist else inner_model
    fwd_model: nn.Module = ddp_model
    loss_fn = torch.compile(ce_loss, fullgraph=True, dynamic=False, options={'emulate_precision_casts': True}) if device.type == 'cuda' else ce_loss

    start_step = 0
    if args.resume is not None:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        raw_model.load_state_dict(ckpt['model'])
        if 'optimizer' in ckpt and not args.eval_only:
            opt.load_state_dict(ckpt['optimizer'])
        start_step = int(ckpt.get('step', 0))

    if args.eval_only:
        split_name = 'sealed_test.bin' if args.eval_sealed_test else 'dev.bin'
        eval_ds = FineWebMemmap(args.data_dir / split_name, args.seq_len, shuffle_seed=None)
        ce, arr = evaluate_memmap(raw_model, eval_ds, args.eval_windows, args.microbatch, device, rank, world)
        if rank == 0:
            args.out_dir.mkdir(parents=True, exist_ok=True)
            tag = 'sealed_test' if args.eval_sealed_test else 'dev'
            np.savez_compressed(args.out_dir / f'{args.run_name}_{tag}_docs.npz', ce=arr)
            res = dict(run_name=args.run_name, split=tag, step=start_step, ce=ce, ppl=math.exp(ce), n_windows=len(arr))
            (args.out_dir / f'{args.run_name}_{tag}_eval.json').write_text(json.dumps(res, indent=2) + '\n')
            print(f'EVAL [{args.run_name}/{tag}] step={start_step} ce={ce:.4f} ppl={math.exp(ce):.2f}', flush=True)
        if is_dist:
            dist.destroy_process_group()
        return

    if args.global_batch % (world * args.microbatch) != 0:
        raise ValueError(f'global_batch={args.global_batch} not divisible by world*microbatch={world * args.microbatch}')
    grad_accum = args.global_batch // (world * args.microbatch)
    per_rank_batch = args.global_batch // world

    train_ds = FineWebMemmap(args.data_dir / 'train.bin', args.seq_len, shuffle_seed=args.seed * 1009 + 7)
    dev_ds = FineWebMemmap(args.data_dir / 'dev.bin', args.seq_len, shuffle_seed=None)

    def do_backward(step_idx: int) -> tuple[float, float]:
        ddp_model.zero_grad(set_to_none=True)
        g_start = (step_idx - 1) * args.global_batch + rank * per_rank_batch
        tokens = torch.from_numpy(train_ds.get_batch(g_start, per_rank_batch)).to(device, non_blocking=True)
        losses = []
        for ai, mb in enumerate(tokens.split(args.microbatch)):
            sync_ctx = ddp_model.no_sync() if (is_dist and ai < grad_accum - 1) else torch.enable_grad()
            with sync_ctx:
                if device.type == 'cuda':
                    with sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.autocast('cuda', dtype=BF16):
                        loss = loss_fn(fwd_model(mb[:, :-1]), mb[:, 1:]) / grad_accum
                else:
                    loss = loss_fn(fwd_model(mb[:, :-1]), mb[:, 1:]) / grad_accum
                loss.backward()
                losses.append(loss.detach())
        norm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0, foreach=True)
        loss_sum = torch.stack(losses).sum()
        if is_dist:
            dist.all_reduce(loss_sum, op=dist.ReduceOp.AVG)
        return float(loss_sum), float(norm)

    start_t = time.monotonic()
    validations = []
    doc_map = {}

    from torch._dynamo.utils import counters
    counters.clear()

    if start_step == 0:
        l1, n1 = do_backward(1)
        g1_hash = tensor_digest((n, p.grad) for n, p in raw_model.named_parameters() if p.grad is not None)
        ce0, arr0 = evaluate_memmap(raw_model, dev_ds, args.eval_windows, args.microbatch, device, rank, world)
        validations.append(dict(step=0, ce=ce0, elapsed_s=time.monotonic() - start_t))
        doc_map['0'] = arr0
        if rank == 0:
            print(f'[{args.run_name}] params={n_total:,} init={init_hash[:10]} g1={g1_hash[:10]} val0={ce0:.4f}', flush=True)
    else:
        l1, n1, g1_hash = 0.0, 0.0, ''

    step_ms, opt_ms = [], []

    eval_steps = set(range(args.eval_every, args.steps + 1, args.eval_every))
    eval_steps.add(args.steps)
    # Also sample final quarter finely
    for frac in (0.75, 0.85, 0.925, 1.0):
        eval_steps.add(max(1, int(round(args.steps * frac))))

    lr_horizon = args.horizon if args.horizon > 0 else args.steps
    for step in range(start_step + 1, args.steps + 1):
        mult = lr_multiplier(
            step, horizon=lr_horizon, warmup=args.warmup_steps,
            schedule=args.schedule, min_ratio=args.min_lr_ratio, decay_frac=args.decay_frac,
        )
        for g in opt.param_groups:
            g['lr'] = g['peak_lr'] * mult

        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        t0 = time.monotonic()
        if step == 1 and start_step == 0:
            t_fb = 0.0
        else:
            do_backward(step)
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            t_fb = (time.monotonic() - t0) * 1000.0

        t1 = time.monotonic()
        opt.step()
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        t_opt = (time.monotonic() - t1) * 1000.0

        if step > min(250, args.steps // 4):
            opt_ms.append(t_opt)
            step_ms.append(t_fb + t_opt)

        if step in eval_steps:
            ce, arr = evaluate_memmap(raw_model, dev_ds, args.eval_windows, args.microbatch, device, rank, world)
            elapsed = time.monotonic() - start_t
            validations.append(dict(step=step, ce=ce, elapsed_s=elapsed))
            doc_map[str(step)] = arr
            if rank == 0:
                tok_b = (step * args.global_batch * args.seq_len) / 1e9
                print(f'[{args.run_name}] step={step:5d}/{args.steps} ({tok_b:.3f}B tok) dev_ce={ce:.4f} elapsed={elapsed:.1f}s', flush=True)

    if rank == 0:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.out_dir / f'{args.run_name}_dev_docs.npz', **doc_map)
        if args.save_ckpt:
            torch.save(
                dict(
                    model=raw_model.state_dict(),
                    optimizer=opt.state_dict(),
                    step=args.steps,
                    config=raw_model.config,
                    args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                ),
                args.out_dir / f'{args.run_name}_ckpt.pt',
            )
        m_opt = opt.matrix
        fq_cut = int(round(args.steps * 0.75))
        fq_vals = [v['ce'] for v in validations if v['step'] >= fq_cut]
        summary = dict(
            run_name=args.run_name,
            optimizer=args.optimizer,
            model_config=raw_model.config,
            model_params=n_total,
            world_size=world,
            seed=args.seed,
            steps=args.steps,
            tokens_total=args.steps * args.global_batch * args.seq_len,
            matrix_lr=args.matrix_lr,
            aux_lr=args.aux_lr,
            weight_decay=args.weight_decay,
            schedule=args.schedule,
            compile_model=bool(args.compile_model),
            soap_config=dict(
                mode=args.soap_mode,
                max_precond_dim=args.soap_max_precond_dim,
                qr_freq=args.soap_qr_freq,
                proc_freq=args.soap_proc_freq,
                qr_backend=args.soap_qr_backend,
                v_policy=args.soap_v_policy,
                subspace_rank=args.soap_subspace_rank,
            ),
            sf_config=dict(
                refresh_freq=args.sf_refresh_freq,
                rank_frac=args.sf_rank_frac,
                rank_cap=args.sf_rank_cap,
                wide_rank_cap=args.sf_wide_rank_cap,
                oversample=args.sf_oversample,
                qr_passes=args.sf_qr_passes,
                adam_sandwich=bool(args.sf_adam_sandwich),
                rms_cap=args.sf_rms_cap,
            ),
            initial_parameters_sha256=init_hash,
            initial_gradient_sha256=g1_hash,
            initial_loss=l1,
            validations=validations,
            final_dev_ce=validations[-1]['ce'],
            final_quarter_dev_ce=float(np.mean(fq_vals)) if fq_vals else validations[-1]['ce'],
            steady_step_ms=float(np.mean(step_ms)) if step_ms else 0.0,
            steady_opt_ms=float(np.mean(opt_ms)) if opt_ms else 0.0,
            matrix_state_mb=float(state_bytes(m_opt) / (1024 ** 2)),
            aux_state_mb=float(state_bytes(opt.auxiliary) / (1024 ** 2)),
            peak_mem_gib=float(torch.cuda.max_memory_allocated(device) / (1024 ** 3)) if device.type == 'cuda' else 0.0,
            fallbacks=dict(
                proc=int(getattr(m_opt, 'proc_fallbacks', 0)),
                qr=int(getattr(m_opt, 'qr_fallbacks', 0)),
                refresh=int(getattr(m_opt, 'refresh_fallbacks', 0)),
            ),
            graph_breaks=int(sum(counters['graph_break'].values())),
            wall_s=float(time.monotonic() - start_t),
        )
        (args.out_dir / f'{args.run_name}_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
        print(
            f'DONE [{args.run_name}] dev_ce={summary["final_dev_ce"]:.4f} fq={summary["final_quarter_dev_ce"]:.4f} '
            f'mat={summary["matrix_state_mb"]:.0f}MB opt={summary["steady_opt_ms"]:.1f}ms step={summary["steady_step_ms"]:.1f}ms '
            f'peak={summary["peak_mem_gib"]:.2f}GiB gb={summary["graph_breaks"]} wall={summary["wall_s"]:.0f}s',
            flush=True,
        )

    if is_dist:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
