"""Numerical, adversarial, checkpoint, zero-copy split, CLI, and CUDA tests for SpikeFlatKLShampoo."""
import copy

import pytest
import torch

from procrustes_soap import BF16, FP32
from spikeflat_kl import (
    SpikeFlatKLShampoo,
    _apply_woodbury_left,
    _apply_woodbury_right,
    woodbury_params_from_sketch,
)


def _exact_spec_gram(q: torch.Tensor) -> float:
    qf = q.float()
    k = qf.shape[-1]
    eye = torch.eye(k, device=qf.device, dtype=FP32)
    diff = torch.bmm(qf.transpose(-1, -2), qf) - eye
    return float(torch.linalg.svdvals(diff).max())


# -----------------------------------------------------------------------------
# 1. Exact Woodbury operator & spectral-tail math tests (CPU)
# -----------------------------------------------------------------------------
def test_woodbury_left_right_matches_dense_spd_operator():
    torch.manual_seed(7)
    b, m, n, r = 2, 32, 24, 8
    q_l = torch.linalg.qr(torch.randn(b, m, r, dtype=FP32), mode='reduced').Q
    q_r = torch.linalg.qr(torch.randn(b, n, r, dtype=FP32), mode='reduced').Q
    eigs_l = torch.logspace(0.0, -2.0, r, dtype=FP32).unsqueeze(0).expand(b, r)
    eigs_r = torch.logspace(0.0, -1.5, r, dtype=FP32).unsqueeze(0).expand(b, r)
    y_l = q_l * eigs_l.unsqueeze(1)
    y_r = q_r * eigs_r.unsqueeze(1)
    tr_l = eigs_l.sum(dim=-1) + 0.5
    tr_r = eigs_r.sum(dim=-1) + 0.4

    d_l, tau_l = woodbury_params_from_sketch(y_l, q_l, tr_l, 0.95, r=r, dim=m, eps_rel=1e-3)
    d_r, tau_r = woodbury_params_from_sketch(y_r, q_r, tr_r, 0.95, r=r, dim=n, eps_rel=1e-3)
    assert bool((tau_l > 0).all()) and bool((tau_r > 0).all())
    # Since lam_eff >= tail_mean, diff_w = (lam_eff + eps)^{-1/2} - (tail_mean + eps)^{-1/2} <= 0
    assert bool((d_l <= 1e-6).all()) and bool((d_r <= 1e-6).all())

    x = torch.randn(b, m, n, dtype=FP32)
    p_l_dense = (
        tau_l.view(b, 1, 1) * torch.eye(m, dtype=FP32).unsqueeze(0)
        + torch.bmm(q_l * d_l.unsqueeze(1), q_l.transpose(-1, -2))
    )
    p_r_dense = (
        tau_r.view(b, 1, 1) * torch.eye(n, dtype=FP32).unsqueeze(0)
        + torch.bmm(q_r * d_r.unsqueeze(1), q_r.transpose(-1, -2))
    )
    # Dense operators must be strictly SPD
    assert float(torch.linalg.eigvalsh(p_l_dense).min()) > 0.0
    assert float(torch.linalg.eigvalsh(p_r_dense).min()) > 0.0

    lx_wood = _apply_woodbury_left(x, q_l, d_l, tau_l, FP32)
    xr_wood = _apply_woodbury_right(x, q_r, d_r, tau_r, FP32)
    torch.testing.assert_close(lx_wood, torch.bmm(p_l_dense, x), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(xr_wood, torch.bmm(x, p_r_dense), atol=1e-5, rtol=1e-5)


# -----------------------------------------------------------------------------
# 2. Batched independence, zero-copy split parity & checkpoint resume (CPU)
# -----------------------------------------------------------------------------
@pytest.mark.parametrize('adam_sandwich', [False, True])
@pytest.mark.parametrize('rms_cap', [1.0, None])
def test_batched_independence_and_versioned_checkpoint_resume(adam_sandwich, rms_cap):
    torch.manual_seed(45)
    params = [
        torch.nn.Parameter(torch.randn(16, 16)),
        torch.nn.Parameter(torch.randn(16, 16)),
        torch.nn.Parameter(torch.randn(24, 16)),
    ]
    cfg = dict(
        lr=2e-3, refresh_freq=2, warmup_refresh_steps=3, rank_frac=0.25, rank_cap=8,
        oversample=4, rms_cap=rms_cap, adam_sandwich=adam_sandwich, compile_kernels=False,
    )
    batch = SpikeFlatKLShampoo(params, **cfg)
    sep_params = [torch.nn.Parameter(p.detach().clone()) for p in params]
    sep = [SpikeFlatKLShampoo([p], **cfg) for p in sep_params]

    events = []
    for _ in range(7):
        for p, q in zip(params, sep_params):
            p.grad = torch.randn_like(p)
            q.grad = p.grad.clone()
        batch.step()
        events.append(batch.last_event)
        for opt in sep:
            opt.step()

    assert events == ['cold', 'refresh', 'refresh', 'refresh', 'refresh', 'ordinary', 'refresh']
    for p, q in zip(params, sep_params):
        torch.testing.assert_close(p, q, atol=0, rtol=0)

    # Save -> Load -> Continue must preserve exact FP32 sketches & BF16 state bit-for-bit
    resumed_params = [torch.nn.Parameter(p.detach().clone()) for p in params]
    resumed = SpikeFlatKLShampoo(resumed_params, **cfg)
    saved = copy.deepcopy(batch.state_dict())
    resumed.load_state_dict(saved)

    s_res = resumed.state[resumed_params[0]]
    assert s_res['yl'].dtype == FP32 and s_res['yr'].dtype == FP32
    assert s_res['d_l'].dtype == FP32 and s_res['tau_l'].dtype == FP32
    assert s_res['m'].dtype == BF16 and s_res['ql_ext'].dtype == BF16
    assert ('v' in s_res) == adam_sandwich
    if adam_sandwich:
        assert s_res['v'].dtype == BF16

    for _ in range(6):
        for p, q in zip(params, resumed_params):
            p.grad = torch.randn_like(p)
            q.grad = p.grad.clone()
        batch.step()
        resumed.step()
        for p, q in zip(params, resumed_params):
            torch.testing.assert_close(p, q, atol=0, rtol=0)

    # Mismatched config must raise loudly
    wrong = SpikeFlatKLShampoo(
        [torch.nn.Parameter(p.detach().clone()) for p in params],
        **{**cfg, 'adam_sandwich': not adam_sandwich},
    )
    with pytest.raises(ValueError, match='mismatch'):
        wrong.load_state_dict(copy.deepcopy(saved))


def test_pure_bf16_weights_preserve_fp32_sketches_across_resume():
    """Verify load_state_dict does NOT truncate FP32 sketches yl/yr when model weights are BF16."""
    torch.manual_seed(17)
    p = torch.nn.Parameter(torch.randn(16, 16, dtype=BF16))
    cfg = dict(refresh_freq=2, warmup_refresh_steps=2, rank_frac=0.25, rank_cap=8, oversample=4, compile_kernels=False)
    opt1 = SpikeFlatKLShampoo([p], **cfg)
    for _ in range(5):
        p.grad = torch.randn_like(p)
        opt1.step()

    saved = copy.deepcopy(opt1.state_dict())
    p2 = torch.nn.Parameter(p.detach().clone())
    opt2 = SpikeFlatKLShampoo([p2], **cfg)
    opt2.load_state_dict(saved)

    assert opt2.state[p2]['yl'].dtype == FP32
    assert opt2.state[p2]['yr'].dtype == FP32
    torch.testing.assert_close(opt2.state[p2]['yl'], opt1.state[p]['yl'], atol=0, rtol=0)
    torch.testing.assert_close(opt2.state[p2]['yr'], opt1.state[p]['yr'], atol=0, rtol=0)

    for _ in range(5):
        g = torch.randn_like(p)
        p.grad = g.clone()
        p2.grad = g.clone()
        opt1.step()
        opt2.step()
        torch.testing.assert_close(p, p2, atol=0, rtol=0)


@pytest.mark.parametrize('adam_sandwich', [False, True])
def test_zero_copy_split_fused_matches_explicitly_unfused_params(adam_sandwich):
    torch.manual_seed(55)
    w_qkv_fused = torch.nn.Parameter(torch.randn(48, 16))
    w_in_fused = torch.nn.Parameter(torch.randn(64, 16))
    w_out_fused = torch.nn.Parameter(torch.randn(16, 16))

    q_chunks = [torch.nn.Parameter(c.detach().clone()) for c in w_qkv_fused.chunk(3, dim=0)]
    in_chunks = [torch.nn.Parameter(c.detach().clone()) for c in w_in_fused.chunk(2, dim=0)]
    w_out_sep = torch.nn.Parameter(w_out_fused.detach().clone())

    cfg = dict(
        lr=2e-3, refresh_freq=2, warmup_refresh_steps=2, rank_frac=0.25, rank_cap=8,
        oversample=4, adam_sandwich=adam_sandwich, compile_kernels=False,
    )
    opt_fused = SpikeFlatKLShampoo(
        [dict(
            params=[w_qkv_fused, w_in_fused, w_out_fused],
            param_names=['blocks.0.attn.to_qkv.weight', 'blocks.0.ff.proj_in.weight', 'blocks.0.attn.to_out.weight'],
        )],
        split_fused='unfused',
        **cfg,
    )
    opt_sep = SpikeFlatKLShampoo(q_chunks + in_chunks + [w_out_sep], split_fused='none', **cfg)

    # Confirm zero shadow parameters: opt_fused holds ONLY the 3 original parameters!
    held_ids = {id(p) for g in opt_fused.param_groups for p in g['params']}
    assert held_ids == {id(w_qkv_fused), id(w_in_fused), id(w_out_fused)}

    for _ in range(7):
        gqkv = torch.randn_like(w_qkv_fused)
        gin = torch.randn_like(w_in_fused)
        gout = torch.randn_like(w_out_fused)
        w_qkv_fused.grad = gqkv.clone()
        w_in_fused.grad = gin.clone()
        w_out_fused.grad = gout.clone()
        for p, gc in zip(q_chunks, gqkv.chunk(3, dim=0)):
            p.grad = gc.clone()
        for p, gc in zip(in_chunks, gin.chunk(2, dim=0)):
            p.grad = gc.clone()
        w_out_sep.grad = gout.clone()

        opt_fused.step()
        opt_sep.step()

    torch.testing.assert_close(w_qkv_fused, torch.cat([c.data for c in q_chunks], dim=0), atol=0, rtol=0)
    torch.testing.assert_close(w_in_fused, torch.cat([c.data for c in in_chunks], dim=0), atol=0, rtol=0)
    torch.testing.assert_close(w_out_fused, w_out_sep, atol=0, rtol=0)

    opt_fused.zero_grad(set_to_none=True)
    assert w_qkv_fused.grad is None and w_in_fused.grad is None and w_out_fused.grad is None


# -----------------------------------------------------------------------------
# 3. Ergonomics: grad=None, tiny/1D fallback, closure, autocast, forced fallback
# -----------------------------------------------------------------------------
@pytest.mark.parametrize('adam_sandwich', [False, True])
def test_grad_none_skipping_adamw_fallback_and_closure(adam_sandwich):
    torch.manual_seed(99)
    p_a = torch.nn.Parameter(torch.randn(16, 16))
    p_b = torch.nn.Parameter(torch.randn(16, 16))
    p_tiny = torch.nn.Parameter(torch.randn(2, 16))      # min dim < 4 -> AdamW
    p_1d = torch.nn.Parameter(torch.randn(12))           # 1D -> AdamW
    p_emb = torch.nn.Parameter(torch.randn(32, 16))      # precondition=False -> AdamW

    opt = SpikeFlatKLShampoo(
        [
            dict(params=[p_a, p_b, p_tiny, p_1d], precondition=True),
            dict(params=[p_emb], precondition=False, lr=5e-4, weight_decay=0.0),
        ],
        refresh_freq=2, warmup_refresh_steps=2, rank_frac=0.25, rank_cap=8,
        oversample=4, adam_sandwich=adam_sandwich, compile_kernels=False,
    )

    def closure():
        opt.zero_grad()
        loss = p_a.square().sum() + p_b.square().sum() + p_tiny.square().sum() + p_1d.square().sum() + p_emb.square().sum()
        loss.backward()
        return loss

    loss0 = opt.step(closure)
    assert torch.isfinite(loss0)
    assert 'yl' in opt.state[p_a]
    assert 'yl' not in opt.state[p_tiny] and 'yl' not in opt.state[p_1d] and 'yl' not in opt.state[p_emb]

    # Freeze p_b (grad=None) across ordinary and refresh steps; must remain untouched!
    p_b_before = p_b.detach().clone()
    for _ in range(5):
        p_a.grad = torch.randn_like(p_a)
        p_b.grad = None
        p_tiny.grad = torch.randn_like(p_tiny)
        p_1d.grad = torch.randn_like(p_1d)
        p_emb.grad = torch.randn_like(p_emb)
        opt.step()
    assert torch.equal(p_b, p_b_before), 'Frozen lane (grad=None) must remain completely untouched'
    for p in (p_a, p_tiny, p_1d, p_emb):
        assert torch.isfinite(p).all()

    # All-None step must be a clean no-op
    snap = [p.detach().clone() for p in (p_a, p_b, p_tiny, p_1d, p_emb)]
    opt.zero_grad(set_to_none=True)
    opt.step()
    for p, prev in zip((p_a, p_b, p_tiny, p_1d, p_emb), snap):
        assert torch.equal(p, prev)


def test_forced_singular_lane_triggers_householder_fallback_cpu():
    torch.manual_seed(101)
    p0 = torch.nn.Parameter(torch.randn(16, 16))
    p1 = torch.nn.Parameter(torch.randn(16, 16))
    opt = SpikeFlatKLShampoo(
        [p0, p1], refresh_freq=1, warmup_refresh_steps=2,
        rank_frac=0.25, rank_cap=4, oversample=4, compile_kernels=False,
    )
    for _ in range(2):
        p0.grad = torch.randn_like(p0)
        p1.grad = torch.randn_like(p1)
        opt.step()

    # Poison lane 1 yl to strict rank-1 and zero lane 1 grad so ord_fn doesn't restore rank
    s = opt.state[p0]
    s['yl'][1].zero_()
    s['yl'][1, :, 0] = 1.0
    p0.grad = torch.randn_like(p0)
    p1.grad = torch.zeros_like(p1)
    opt.step()

    assert opt.refresh_fallbacks >= 1
    assert _exact_spec_gram(s['ql_ext']) < 0.02
    assert torch.isfinite(p0).all() and torch.isfinite(p1).all()


def test_autocast_and_sparse_grad_rejected():
    p = torch.nn.Parameter(torch.randn(16, 16))
    opt = SpikeFlatKLShampoo([p], compile_kernels=False)
    p.grad = torch.randn_like(p)
    with torch.autocast('cpu', dtype=BF16):
        with pytest.raises(ValueError, match='outside autocast'):
            opt.step()

    idx = torch.tensor([[0], [0]])
    val = torch.tensor([1.0])
    p.grad = torch.sparse_coo_tensor(idx, val, (16, 16))
    with pytest.raises(ValueError, match='Sparse'):
        opt.step()


# -----------------------------------------------------------------------------
# 4. End-to-end train_llm.py CLI integration & exact resume test (CPU)
# -----------------------------------------------------------------------------
@pytest.mark.parametrize('adam_sandwich', [False, True])
def test_train_llm_spikeflat_kl_end_to_end_and_exact_resume(tmp_path, adam_sandwich):
    from train_llm import build_parser, train

    def _args(ckpt):
        argv = [
            '--optimizer', 'spikeflat_kl',
            '--learning-rate', '0.002',
            '--spikeflat-refresh-freq', '2',
            '--spikeflat-warmup-refresh-steps', '3',
            '--spikeflat-rank-frac', '0.25',
            '--spikeflat-rank-cap', '8',
            '--spikeflat-oversample', '4',
            '--spikeflat-split-fused', 'unfused',
            '--no-spikeflat-compile',
            '--soap-shampoo-beta', '0.95',
            '--beta1', '0.95',
            '--beta2', '0.95',
            '--dataset', 'synthetic',
            '--device', 'cpu',
            '--dtype', 'float32',
            '--dim', '16',
            '--depth', '2',
            '--heads', '4',
            '--sequence-length', '8',
            '--synthetic-train-samples', '24',
            '--synthetic-validation-samples', '8',
            '--synthetic-vocab-size', '32',
            '--batch-size', '4',
            '--steps', '9',
            '--warmup-steps', '2',
            '--timing-warmup', '0',
            '--eval-every', '3',
            '--eval-batches', '1',
            '--log-every', '3',
            '--checkpoint', str(ckpt),
            '--checkpoint-every', '3',
        ]
        argv.append('--spikeflat-adam-sandwich' if adam_sandwich else '--no-spikeflat-adam-sandwich')
        return build_parser().parse_args(argv)

    ctrl_ckpt = tmp_path / 'ctrl.pt'
    res_ckpt = tmp_path / 'res.pt'
    ctrl = train(_args(ctrl_ckpt))

    part_args = _args(res_ckpt)
    part_args.stop_after_step = 4
    part = train(part_args)
    assert part['progress']['completed_steps'] == 4

    res_args = _args(res_ckpt)
    res_args.resume = res_ckpt
    resumed = train(res_args)

    assert resumed['progress']['completed']
    assert resumed['history'] == ctrl['history']
    assert resumed['final']['validation_loss'] == ctrl['final']['validation_loss']
    diag = resumed['optimizer']['spikeflat_kl']
    assert diag['refresh_events'] >= 4
    assert diag['adam_sandwich'] is adam_sandwich
    assert diag['split_fused'] == 'unfused'
    assert diag == ctrl['optimizer']['spikeflat_kl']
    assert resumed['final']['validation_loss'] < resumed['history'][1]['validation_loss']

    saved = torch.load(res_ckpt, map_location='cpu', weights_only=False)
    for st in saved['optimizer']['state'].values():
        if 'yl' in st:
            assert st['yl'].dtype == FP32 and st['yr'].dtype == FP32
            assert st['m'].dtype == BF16 and st['ql_ext'].dtype == BF16
            assert ('v' in st) == adam_sandwich


# -----------------------------------------------------------------------------
# 5. CUDA GPU compiled fullgraph, zero graph breaks, parity, fallback & 109M mem
# -----------------------------------------------------------------------------
@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('adam_sandwich', [False, True])
@pytest.mark.parametrize('split_fused', ['none', 'unfused'])
def test_cuda_compiled_zero_graph_breaks_parity_and_resume(adam_sandwich, split_fused):
    from torch._dynamo.utils import counters
    torch._dynamo.reset()
    counters.clear()
    torch.manual_seed(206)
    torch.cuda.manual_seed_all(206)
    dev = torch.device('cuda')

    def _make_params():
        return (
            [
                torch.nn.Parameter(torch.randn(192, 64, device=dev)),
                torch.nn.Parameter(torch.randn(128, 64, device=dev)),
                torch.nn.Parameter(torch.randn(64, 64, device=dev)),
            ],
            ['blocks.0.attn.to_qkv.weight', 'blocks.0.ff.proj_in.weight', 'blocks.0.attn.to_out.weight'],
        )

    p_c, names = _make_params()
    p_e = [torch.nn.Parameter(p.detach().clone()) for p in p_c]
    cfg = dict(
        lr=1.5e-3, refresh_freq=2, warmup_refresh_steps=3, rank_frac=0.25, rank_cap=32,
        oversample=8, adam_sandwich=adam_sandwich, split_fused=split_fused,
    )
    opt_c = SpikeFlatKLShampoo([dict(params=p_c, param_names=names)], compile_kernels=True, **cfg)
    opt_e = SpikeFlatKLShampoo([dict(params=p_e, param_names=names)], compile_kernels=False, **cfg)

    for _ in range(10):
        grads = [torch.randn_like(p) * 0.1 for p in p_c]
        for pc, pe, g in zip(p_c, p_e, grads):
            pc.grad = g.clone()
            pe.grad = g.clone()
        opt_c.step()
        opt_e.step()

    gb = int(sum(counters['graph_break'].values()))
    assert gb == 0, f'Expected 0 graph breaks, got {dict(counters["graph_break"])}'
    assert opt_c.refresh_fallbacks == 0
    for pc, pe in zip(p_c, p_e):
        assert torch.isfinite(pc).all()
        torch.testing.assert_close(pc, pe, atol=2e-3, rtol=2e-3)

    # Exact CUDA Save -> Load -> Continue bit-identity under torch.compile
    p_r = [torch.nn.Parameter(p.detach().clone()) for p in p_c]
    opt_r = SpikeFlatKLShampoo([dict(params=p_r, param_names=names)], compile_kernels=True, **cfg)
    opt_r.load_state_dict(copy.deepcopy(opt_c.state_dict()))
    for _ in range(5):
        grads = [torch.randn_like(p) * 0.1 for p in p_c]
        for pc, pr, g in zip(p_c, p_r, grads):
            pc.grad = g.clone()
            pr.grad = g.clone()
        opt_c.step()
        opt_r.step()
    for pc, pr in zip(p_c, p_r):
        torch.testing.assert_close(pc, pr, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_cuda_forced_singular_lane_fallback_compiled():
    torch._dynamo.reset()
    torch.manual_seed(321)
    torch.cuda.manual_seed_all(321)
    dev = torch.device('cuda')
    params = [torch.nn.Parameter(torch.randn(64, 64, device=dev)) for _ in range(2)]
    opt = SpikeFlatKLShampoo(
        params, refresh_freq=1, warmup_refresh_steps=2,
        rank_frac=0.25, rank_cap=16, oversample=8, compile_kernels=True,
    )
    for _ in range(3):
        for p in params:
            p.grad = torch.randn_like(p) * 0.1
        opt.step()

    s = opt.state[params[0]]
    s['yl'][1].zero_()
    s['yl'][1, :, 0] = 1.0
    params[0].grad = torch.randn_like(params[0]) * 0.1
    params[1].grad = torch.zeros_like(params[1])
    opt.step()

    assert opt.refresh_fallbacks >= 1
    assert _exact_spec_gram(s['ql_ext']) < 0.02
    for p in params:
        assert torch.isfinite(p).all()


def test_qr_passes_2_matches_qr_passes_3_and_rejects_mismatch():
    torch.manual_seed(77)
    p2 = torch.nn.Parameter(torch.randn(16, 16))
    p3 = torch.nn.Parameter(p2.detach().clone())
    cfg = dict(refresh_freq=1, warmup_refresh_steps=2, rank_frac=0.25, rank_cap=4, oversample=4, compile_kernels=False)
    o2 = SpikeFlatKLShampoo([p2], qr_passes=2, **cfg)
    o3 = SpikeFlatKLShampoo([p3], qr_passes=3, **cfg)
    for _ in range(6):
        g = torch.randn_like(p2)
        p2.grad = g.clone()
        p3.grad = g.clone()
        o2.step()
        o3.step()
    assert o2.refresh_fallbacks == 0 and o3.refresh_fallbacks == 0
    torch.testing.assert_close(p2, p3, atol=5e-4, rtol=5e-4)
    saved = copy.deepcopy(o2.state_dict())
    with pytest.raises(ValueError, match='qr_passes'):
        o3.load_state_dict(saved)
    assert o2.adam_sandwich is True
    from train_llm import build_parser
    assert build_parser().parse_args([]).spikeflat_adam_sandwich is True


def test_step1_v_bias_correction_and_woodbury_high_spike_precision():
    torch.manual_seed(11)
    p = torch.nn.Parameter(torch.randn(16, 16))
    b2 = 0.95
    opt = SpikeFlatKLShampoo([p], betas=(0.95, b2), rank_cap=4, oversample=4, adam_sandwich=True, compile_kernels=False)
    g0 = torch.randn(16, 16)
    p.grad = g0.clone()
    opt.step()  # cold init
    assert torch.equal(opt.state[p]['v'], torch.zeros(1, 16, 16, dtype=BF16))

    g1 = torch.randn(16, 16) + 0.5
    p.grad = g1.clone()
    opt.step()  # age=1
    v_hat_1 = opt.state[p]['v'][0].float() / (1.0 - b2)
    torch.testing.assert_close(v_hat_1, g1.square(), atol=2e-2, rtol=2e-2)

    # Woodbury precision check across moderate & 1e6 spike spectra in FP32 and BF16
    b, m, n, r = 1, 32, 24, 8
    q_l = torch.linalg.qr(torch.randn(b, m, r, dtype=FP32), mode='reduced').Q
    eigs_l = torch.logspace(0.0, -6.0, r, dtype=FP32).unsqueeze(0)
    y_l = q_l * eigs_l.unsqueeze(1)
    tr_l = eigs_l.sum(dim=-1) + 0.25
    d_l, tau_l = woodbury_params_from_sketch(y_l, q_l, tr_l, 0.95, r=r, dim=m, eps_rel=1e-6)
    p_l_dense = (
        tau_l.view(b, 1, 1) * torch.eye(m, dtype=FP32).unsqueeze(0)
        + torch.bmm(q_l * d_l.unsqueeze(1), q_l.transpose(-1, -2))
    )
    x = torch.randn(b, m, n, dtype=FP32)
    ref = torch.bmm(p_l_dense, x)
    got_f32 = _apply_woodbury_left(x, q_l, d_l, tau_l, FP32)
    torch.testing.assert_close(got_f32, ref, atol=1e-4, rtol=1e-4)
    got_bf16 = _apply_woodbury_left(x.to(BF16), q_l.to(BF16), d_l, tau_l, BF16)
    rel_err = float((got_bf16.float() - ref).norm() / ref.norm().clamp_min(1e-12))
    assert rel_err < 0.02


def test_factored_sandwich_memory_and_convergence():
    """Verify Adafactor row/col factored-V sandwich allocates vr/vc (no 3D v), converges, handles partial grads & resumes."""
    torch.manual_seed(123)
    p1 = torch.nn.Parameter(torch.randn(32, 64))
    p2 = torch.nn.Parameter(torch.randn(32, 64))
    target1 = torch.randn(32, 64)
    target2 = torch.randn(32, 64)
    opt = SpikeFlatKLShampoo(
        [p1, p2], lr=5e-2, betas=(0.9, 0.95), rank_frac=0.25, rank_cap=8, oversample=4,
        sandwich_mode='factored', compile_kernels=False,
    )
    opt_dense = SpikeFlatKLShampoo(
        [torch.nn.Parameter(p1.detach().clone()), torch.nn.Parameter(p2.detach().clone())],
        lr=5e-2, betas=(0.9, 0.95), rank_frac=0.25, rank_cap=8, oversample=4,
        sandwich_mode='dense', compile_kernels=False,
    )
    assert opt.sandwich_mode == 'factored' and not opt.adam_sandwich

    losses = []
    for step in range(25):
        loss = (p1 - target1).square().mean() + (p2 - target2).square().mean()
        losses.append(float(loss.item()))
        p1.grad = 2.0 * (p1.detach() - target1) / p1.numel()
        # Test partial missing gradient on step 10
        p2.grad = None if step == 10 else 2.0 * (p2.detach() - target2) / p2.numel()
        opt.step()
    assert losses[-1] < losses[0] * 0.25
    s = opt.state[p1]
    assert 'v' not in s and 'vr' in s and 'vc' in s
    assert s['vr'].shape == (2, 32) and s['vr'].dtype == FP32
    assert s['vc'].shape == (2, 64) and s['vc'].dtype == FP32

    # Verify strict byte savings over dense-V sandwich
    for p in opt_dense.param_groups[0]['params']:
        p.grad = torch.randn_like(p)
    opt_dense.step()
    assert opt.state_bytes() < opt_dense.state_bytes()

    # Verify state_dict / load_state_dict round-trip
    sd = opt.state_dict()
    assert sd['spikeflat_kl_meta']['sandwich_mode'] == 'factored'
    p1_b = torch.nn.Parameter(p1.detach().clone())
    p2_b = torch.nn.Parameter(p2.detach().clone())
    opt_b = SpikeFlatKLShampoo(
        [p1_b, p2_b], lr=5e-2, betas=(0.9, 0.95), rank_frac=0.25, rank_cap=8, oversample=4,
        sandwich_mode='factored', compile_kernels=False,
    )
    opt_b.load_state_dict(sd)
    torch.testing.assert_close(opt_b.state[p1_b]['vr'], opt.state[p1]['vr'])
    torch.testing.assert_close(opt_b.state[p1_b]['vc'], opt.state[p1]['vc'])
    g1, g2 = torch.randn_like(p1), torch.randn_like(p2)
    p1.grad, p2.grad = g1.clone(), g2.clone()
    p1_b.grad, p2_b.grad = g1.clone(), g2.clone()
    opt.step()
    opt_b.step()
    torch.testing.assert_close(p1, p1_b, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(p2, p2_b, atol=1e-6, rtol=1e-6)


def test_tf32_sCholQR2_spikeflat_refresh():
    """Verify SpikeFlatKLShampoo(qr_passes=2, tf32_refresh=True, sandwich_mode='factored') stays orthogonal and converges."""
    torch.manual_seed(77)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    p = torch.nn.Parameter(torch.randn(64, 96, device=dev))
    target = torch.randn(64, 96, device=dev)
    opt = SpikeFlatKLShampoo(
        [p], lr=4e-2, rank_frac=0.25, rank_cap=16, oversample=8,
        refresh_freq=2, warmup_refresh_steps=4, sandwich_mode='factored',
        qr_passes=2, tf32_refresh=True, compile_kernels=False,
    )
    losses = []
    for _ in range(20):
        losses.append(float((p - target).square().mean().item()))
        p.grad = 2.0 * (p.detach() - target) / p.numel()
        opt.step()
    assert losses[-1] < losses[0] * 0.35
    assert opt.refresh_fallbacks == 0
    for k in ('ql_ext', 'qr_ext'):
        q = opt.state[p][k][0].float()
        err = float(torch.linalg.matrix_norm(q.T @ q - torch.eye(q.shape[-1], device=dev), ord=2))
        assert err < 1.5e-2, f'{k} orthogonality error {err}'


def test_factored_v_identity_whiteners_control():
    """Verify identity_whiteners=True matches P_L=P_R=I, allocates 2mn+4(m+n) bytes, and compiles with 0 graph breaks."""
    torch.manual_seed(91)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    m_d, n_d = 32, 48
    p_id = torch.nn.Parameter(torch.randn(m_d, n_d, device=dev))
    p_ref = torch.nn.Parameter(p_id.detach().clone())

    with pytest.raises(ValueError, match='factored'):
        SpikeFlatKLShampoo([p_id], sandwich_mode='dense', identity_whiteners=True)

    opt_id = SpikeFlatKLShampoo(
        [p_id], lr=2e-2, betas=(0.95, 0.95), weight_decay=0.1,
        sandwich_mode='factored', identity_whiteners=True, compile_kernels=(dev.type == 'cuda'),
    )
    opt_ref = SpikeFlatKLShampoo(
        [p_ref], lr=2e-2, betas=(0.95, 0.95), weight_decay=0.1,
        refresh_freq=100, warmup_refresh_steps=0, rank_frac=0.25, rank_cap=8, oversample=4,
        sandwich_mode='factored', compile_kernels=False,
    )

    from torch._dynamo.utils import counters
    counters.clear()
    for step in range(6):
        g = torch.randn(m_d, n_d, device=dev) * 0.1
        p_id.grad = g.clone()
        p_ref.grad = g.clone()
        opt_id.step()
        opt_ref.step()
        if step == 0:
            # Force P_L = P_R = I on opt_ref after cold init
            s_ref = opt_ref.state[p_ref]
            s_ref['d_l'].zero_()
            s_ref['d_r'].zero_()
            s_ref['tau_l'].fill_(1.0)
            s_ref['tau_r'].fill_(1.0)
        assert opt_id.last_event == ('cold' if step == 0 else 'ordinary')

    assert sum(counters['graph_break'].values()) == 0
    s_id = opt_id.state[p_id]
    assert set(s_id.keys()) == {'m', 'vr', 'vc', 'age', 'lr'}
    expected_bytes = 2 * m_d * n_d + 4 * (m_d + n_d) + 8  # +8 for FP32 scalar age, lr
    assert opt_id.state_bytes() == expected_bytes
    torch.testing.assert_close(p_id, p_ref, rtol=1e-2, atol=1e-4)


def test_nystrom_transport_and_ritz_accuracy_memory_fallback_and_compile():
    """Verify Cholesky-Nystrom transport + full-s Ritz lowers sketch error, adds 0 state bytes, survives NaN fallback, and compiles with 0 graph breaks."""
    from spikeflat_kl import _refresh_factor_graphable

    torch.manual_seed(17)
    d, s = 64, 16
    u0, _ = torch.linalg.qr(torch.randn(2, d, d, dtype=FP32))
    eigs = torch.logspace(1.0, -2.5, d, dtype=FP32)
    c_mat = (u0 * eigs.view(1, 1, d)) @ u0.transpose(-1, -2)
    # Construct a rotated thin basis Q with nontrivial angle to leading subspace
    raw_q = u0[:, :, :s] + 0.35 * torch.randn(2, d, s, dtype=FP32)
    q_old = torch.linalg.qr(raw_q, mode='reduced').Q.to(BF16)
    y_exact = torch.bmm(c_mat, q_old.float())
    tr = c_mat.diagonal(dim1=-2, dim2=-1).sum(dim=-1)

    q_p, y_p, ok_p = _refresh_factor_graphable(
        y_exact, q_old, state_dtype=BF16, qr_passes=3, orth_tol=1e-2,
        tr=tr, eps_rel=1e-3, sketch_transport='proj', use_ritz=False,
    )
    q_n, y_n, ok_n = _refresh_factor_graphable(
        y_exact, q_old, state_dtype=BF16, qr_passes=3, orth_tol=1e-2,
        tr=tr, eps_rel=1e-3, sketch_transport='nystrom', use_ritz=True,
    )
    assert bool(ok_p.all()) and bool(ok_n.all())
    err_p = float((y_p - torch.bmm(c_mat, q_p.float())).norm() / torch.bmm(c_mat, q_p.float()).norm())
    err_n = float((y_n - torch.bmm(c_mat, q_n.float())).norm() / torch.bmm(c_mat, q_n.float()).norm())
    assert err_n < err_p * 0.5, f'Expected Nystrom+Ritz error ({err_n:.4f}) << proj ({err_p:.4f})'
    # Projected covariance in Ritz basis must be SPD and nearly diagonal
    b_n = 0.5 * (torch.bmm(q_n.float().transpose(-1, -2), y_n) + torch.bmm(y_n.transpose(-1, -2), q_n.float()))
    assert float(torch.linalg.eigvalsh(b_n).min()) > 0.0
    off_diag = b_n - torch.diag_embed(b_n.diagonal(dim1=-2, dim2=-1))
    assert float(off_diag.norm() / b_n.norm()) < 2e-2

    # Adversarial NaN lane must NOT crash eigh and must cleanly flag ok=False on lane 0 only
    y_bad = y_exact.clone()
    y_bad[0, :, 0] = float('nan')
    _, _, ok_bad = _refresh_factor_graphable(
        y_bad, q_old, state_dtype=BF16, qr_passes=3, orth_tol=1e-2,
        tr=tr, eps_rel=1e-3, sketch_transport='nystrom', use_ritz=True,
    )
    assert ok_bad.tolist() == [False, True]

    # Full optimizer: 0 extra state bytes, checkpoint round-trip, and 0 graph breaks on CUDA
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    p_base = [torch.nn.Parameter(torch.randn(32, 32, device=dev)), torch.nn.Parameter(torch.randn(32, 64, device=dev))]
    p_upg = [torch.nn.Parameter(p.detach().clone()) for p in p_base]
    opt_base = SpikeFlatKLShampoo(
        p_base, lr=2e-3, refresh_freq=2, warmup_refresh_steps=2, rank_frac=0.25, rank_cap=8,
        oversample=4, sandwich_mode='factored', sketch_transport='proj', use_ritz=False,
        compile_kernels=(dev.type == 'cuda'),
    )
    opt_upg = SpikeFlatKLShampoo(
        p_upg, lr=2e-3, refresh_freq=2, warmup_refresh_steps=2, rank_frac=0.25, rank_cap=8,
        oversample=4, sandwich_mode='factored', sketch_transport='nystrom', use_ritz=True,
        compile_kernels=(dev.type == 'cuda'),
    )
    from torch._dynamo.utils import counters
    counters.clear()
    for _ in range(6):
        gs = [torch.randn_like(p) * 0.1 for p in p_base]
        for pb, pu, g in zip(p_base, p_upg, gs):
            pb.grad = g.clone(); pu.grad = g.clone()
        opt_base.step()
        opt_upg.step()
    assert sum(counters['graph_break'].values()) == 0
    assert opt_upg.state_bytes() == opt_base.state_bytes()
    assert opt_upg.refresh_fallbacks == 0
    for pu in p_upg:
        assert torch.isfinite(pu).all()

    # Checkpoint policy mismatch & round-trip check
    saved = copy.deepcopy(opt_upg.state_dict())
    p_res = [torch.nn.Parameter(p.detach().clone()) for p in p_upg]
    opt_wrong = SpikeFlatKLShampoo(
        p_res, lr=2e-3, refresh_freq=2, warmup_refresh_steps=2, rank_frac=0.25, rank_cap=8,
        oversample=4, sandwich_mode='factored', sketch_transport='proj', use_ritz=False,
        compile_kernels=False,
    )
    with pytest.raises(ValueError, match='sketch_transport'):
        opt_wrong.load_state_dict(saved)
    opt_ok = SpikeFlatKLShampoo(
        p_res, lr=2e-3, refresh_freq=2, warmup_refresh_steps=2, rank_frac=0.25, rank_cap=8,
        oversample=4, sandwich_mode='factored', sketch_transport='nystrom', use_ritz=True,
        compile_kernels=False,
    )
    opt_ok.load_state_dict(saved)
    g_next = [torch.randn_like(p) * 0.1 for p in p_upg]
    for pu, pr, g in zip(p_upg, p_res, g_next):
        pu.grad = g.clone(); pr.grad = g.clone()
    opt_upg.step(); opt_ok.step()
    for pu, pr in zip(p_upg, p_res):
        torch.testing.assert_close(pu, pr, atol=1e-4, rtol=1e-4)





