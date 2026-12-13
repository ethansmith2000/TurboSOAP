"""Numerical, adversarial, checkpoint, API, and CUDA-graph tests for ProcrustesSOAP."""
import copy
import math

import pytest
import torch

from procrustes_soap import (
    BF16,
    FP32,
    ProcrustesSOAP,
    STATE_KEYS,
    cholqr_shifted_guarded,
    polar_pe10_guarded,
    polar_qdwh2_pe4_guarded,
    polar_qdwh_guarded,
    procrustes_panel_guarded,
    qr_basis_bcgs2_cholqr,
    transport_moment_dense,
    transport_moment_structured,
    transport_variance_dense,
    transport_variance_structured,
)
from soap_monitor import SOAPLiveMonitor
from soap_reference import ResearchSOAP


def _exact_spec_gram(q: torch.Tensor) -> float:
    qf = q.float()
    n = qf.shape[-1]
    eye = torch.eye(n, device=qf.device, dtype=FP32)
    diff = torch.bmm(qf.transpose(-1, -2), qf) - eye
    return float(torch.linalg.svdvals(diff).max())


# -----------------------------------------------------------------------------
# 1. Adversarial numerical solver & guard tests (CPU, fast)
# -----------------------------------------------------------------------------
def test_polar_solvers_across_singular_spectrum():
    for s in (1e-4, 1.73e-5, 1e-5, 0.0):
        m = torch.diag(torch.tensor([1.0, s], dtype=FP32)).unsqueeze(0)
        _, ok5, e5 = polar_qdwh_guarded(m, steps=5)
        _, ok6, e6 = polar_qdwh_guarded(m, steps=6)
        _, okh, eh = polar_qdwh2_pe4_guarded(m)
        _, okp, ep = polar_pe10_guarded(m)
        if s > 0.0:
            assert bool(okh) and float(eh) < 1e-4
            assert bool(okp) and float(ep) < 1e-4
            assert bool(ok5) and float(e5) < 5e-3
            assert bool(ok6) and float(e6) < 1e-5
        else:
            for flag in (ok5, ok6, okh, okp):
                assert not bool(flag), 'Polar guard failed to reject singular overlap'


@pytest.mark.parametrize('polar_mode', ['pe10', 'qdwh2_pe4', 'qdwh5', 'qdwh6'])
def test_procrustes_rejects_pd_killer_and_indefinite_collapse(polar_mode):
    n, k = 16, 8
    c_pd = torch.eye(n, dtype=FP32)
    c_pd[0, 0] = 1e-18
    c_pd[0, 8] = 1e-9
    c_pd[8, 0] = 1e-9
    c_pd[8, 8] = 2.0
    q = torch.eye(n, dtype=BF16).unsqueeze(0)
    scores = torch.linspace(16.0, 1.0, n).unsqueeze(0)

    qn, _, ok, _ = procrustes_panel_guarded(
        c_pd.unsqueeze(0), q, scores, k, BF16, BF16, qr_passes=3, polar_mode=polar_mode
    )
    assert not bool(ok)
    assert torch.equal(qn, q)

    c_indef = torch.eye(n, dtype=FP32)
    c_indef[0, 0] = 0.0
    c_indef[0, 8] = 0.5
    c_indef[8, 0] = 0.5
    c_indef[8, 8] = 0.0
    qn_i, _, ok_i, _ = procrustes_panel_guarded(
        c_indef.unsqueeze(0), q, scores, k, BF16, BF16, qr_passes=3, polar_mode=polar_mode
    )
    assert not bool(ok_i)
    assert torch.equal(qn_i, q)


def test_scholqr3_vs_scholqr2_cliff():
    torch.manual_seed(42)
    u0, _ = torch.linalg.qr(torch.randn(128, 32, dtype=FP32))
    v0, _ = torch.linalg.qr(torch.randn(32, 32, dtype=FP32))
    sv = torch.logspace(0.0, math.log10(4.77e-5), 32, dtype=FP32)
    z_ill = (u0 * sv.unsqueeze(0)) @ v0.T
    _, ok2, _ = cholqr_shifted_guarded(z_ill.unsqueeze(0), passes=2, shift_s1=0.02317)
    _, ok3, e3 = cholqr_shifted_guarded(z_ill.unsqueeze(0), passes=3, shift_s1=0.02317)
    assert not bool(ok2)
    assert bool(ok3) and float(e3) < 1e-4


def test_mixed_good_and_bad_lane_isolation():
    n, k = 16, 8
    c_good = torch.diag(torch.logspace(0.0, -2.0, n, dtype=FP32))
    c_pd = torch.eye(n, dtype=FP32)
    c_pd[0, 0] = 1e-18; c_pd[0, 8] = 1e-9; c_pd[8, 0] = 1e-9; c_pd[8, 8] = 2.0
    c_indef = torch.eye(n, dtype=FP32)
    c_indef[0, 0] = 0.0; c_indef[0, 8] = 0.5; c_indef[8, 0] = 0.5; c_indef[8, 8] = 0.0

    c_mix = torch.stack([c_good, c_pd, c_good * 2.0, c_indef], dim=0)
    q_one = torch.eye(n, dtype=BF16).unsqueeze(0)
    q_mix = q_one.expand(4, n, n).clone()
    scores = torch.linspace(16.0, 1.0, n).unsqueeze(0)

    qn_m, _, ok_m, _ = procrustes_panel_guarded(c_mix, q_mix, scores.expand(4, n), k, BF16, BF16)
    qn_s, _, ok_s, _ = procrustes_panel_guarded(c_good.unsqueeze(0), q_one, scores, k, BF16, BF16)
    assert bool(ok_s)
    assert ok_m.tolist() == [True, False, True, False]
    assert torch.equal(qn_m[0], qn_s[0])
    assert torch.equal(qn_m[1], q_mix[1])
    assert torch.equal(qn_m[3], q_mix[3])


def test_bcgs2_matches_householder_up_to_kappa_1e7():
    torch.manual_seed(7)
    u_t, _ = torch.linalg.qr(torch.randn(2, 128, 128, dtype=FP32))
    q_t, _ = torch.linalg.qr(torch.randn(2, 128, 128, dtype=FP32))
    q_bf = q_t.bfloat16()
    for log_kap in (3, 5, 7):
        c_t = torch.bmm(u_t * torch.logspace(0.0, -log_kap, 128).view(1, 1, -1), u_t.transpose(-1, -2))
        z_ref = torch.bmm(c_t, q_bf.float())
        ord_ref = (q_bf.float() * z_ref).sum(-2).argsort(dim=-1, descending=True)
        q_ref = torch.linalg.qr(z_ref.gather(-1, ord_ref.unsqueeze(-2).expand_as(z_ref))).Q
        for npan in (4, 8):
            q_new, order, ok_b, q_f = qr_basis_bcgs2_cholqr(c_t, q_bf, BF16, num_panels=npan)
            assert bool(ok_b.all())
            assert torch.equal(order, ord_ref)
            assert _exact_spec_gram(q_f) < 1e-3
            assert _exact_spec_gram(q_new) < 0.01
            assert float((q_f * q_ref).sum(dim=-2).abs().min()) > 0.99


def test_bcgs2_cross_panel_guard_catches_rank_deficient_cancellation():
    """Reproduces the fastqr50 call=51 failure mode: rank-deficient early C where
    later panels lie inside span(Q_prev) so per-panel sCholQR3 would pass while
    cross-panel orthogonality collapses (spec_gram ~ 1.0)."""
    torch.manual_seed(11)
    n, r = 128, 24
    # Low-rank C + tiny 1e-12 noise so col_norms > 1e-30, forcing severe cross-panel cancellation!
    a = torch.randn(1, n, r, dtype=FP32)
    c_lowrank = torch.bmm(a, a.transpose(-1, -2)) + 1e-12 * torch.eye(n, dtype=FP32).unsqueeze(0)
    q_init = torch.eye(n, dtype=BF16).unsqueeze(0)

    q_new, _, ok, _ = qr_basis_bcgs2_cholqr(c_lowrank, q_init, BF16, num_panels=8, orth_tol=1e-2)
    assert not bool(ok.all()), 'Full-Gram BCGS2 guard MUST reject cross-panel cancellation!'
    assert torch.equal(q_new, q_init), 'Failed BCGS2 lane must preserve q_old untouched'

    # Now verify end-to-end inside ProcrustesSOAP: triggers Householder fallback & recovers exact Q!
    p = torch.nn.Parameter(torch.randn(n, 32, dtype=FP32))
    opt = ProcrustesSOAP(
        [p], proc_freq=0, qr_freq=1, qr_backend='bcgs2', bcgs2_panels=8,
        compile_kernels=False, use_cudagraphs=False,
    )
    p.grad = torch.randn_like(p)
    opt.step()  # cold start
    # Inject rank-deficient cl on call 2 (age=1 -> QR)
    opt.state[p]['cl'].copy_(c_lowrank)
    p.grad = torch.randn_like(p) * 1e-9  # tiny grad so cl stays severely rank-deficient
    opt.step()
    assert opt.qr_fallbacks >= 1, 'ProcrustesSOAP must detect & fall back to Householder QR'
    assert _exact_spec_gram(opt.state[p]['ql']) < 0.01
    assert torch.isfinite(p).all()


def test_structured_v_and_m_transport_doubly_stochastic_and_parity():
    torch.manual_seed(19)
    b, m_d, n_d = 2, 64, 48
    k_l, k_r = 8, 6
    ql, _ = torch.linalg.qr(torch.randn(b, m_d, m_d, dtype=FP32))
    qr, _ = torch.linalg.qr(torch.randn(b, n_d, n_d, dtype=FP32))
    ql_b, qr_b = ql.bfloat16(), qr.bfloat16()
    cl = torch.bmm(ql * torch.logspace(0, -3, m_d).view(1, 1, -1), ql.transpose(-1, -2))
    cr = torch.bmm(qr * torch.logspace(0, -3, n_d).view(1, 1, -1), qr.transpose(-1, -2))
    # Add mild rotation perturbation so head shifts genuinely
    al = torch.randn(b, m_d, m_d, dtype=FP32) * 0.05
    ar = torch.randn(b, n_d, n_d, dtype=FP32) * 0.05
    cl = cl + torch.bmm(al, al.transpose(-1, -2))
    cr = cr + torch.bmm(ar, ar.transpose(-1, -2))

    v = torch.exp(torch.randn(b, m_d, n_d, dtype=FP32) * 2.0).bfloat16()
    m_t = torch.randn(b, m_d, n_d, dtype=FP32).bfloat16()

    ql_n, _, ok_l, fac_l = procrustes_panel_guarded(cl, ql_b, v.float().sum(-1), k_l, BF16, BF16)
    qr_n, _, ok_r, fac_r = procrustes_panel_guarded(cr, qr_b, v.float().sum(-2), k_r, BF16, BF16)
    assert bool(ok_l.all()) and bool(ok_r.all())

    # Exact doubly-stochastic check: transporting ones matrix preserves ones!
    ones = torch.ones_like(v)
    ones_t = transport_variance_structured(ones, fac_l, fac_r, BF16)
    assert float((ones_t.float() - 1.0).abs().max()) < 0.03

    # Non-negativity & energy conservation
    v_s = transport_variance_structured(v, fac_l, fac_r, BF16)
    v_d = transport_variance_dense(v, ql_b, qr_b, ql_n, qr_n, BF16)
    assert bool((v_s >= 0).all())
    energy_ratio = float(v_s.float().sum() / v.float().sum())
    assert abs(energy_ratio - 1.0) < 0.02
    rel_head = float((v_s[:, :k_l, :k_r].float() - v_d[:, :k_l, :k_r].float()).norm() /
                     v_d[:, :k_l, :k_r].float().norm())
    assert rel_head < 0.03

    # M transport parity
    m_s = transport_moment_structured(m_t, fac_l, fac_r, BF16)
    m_d_out = transport_moment_dense(m_t, ql_b, qr_b, ql_n, qr_n, BF16)
    rel_m = float((m_s.float() - m_d_out.float()).norm() / m_d_out.float().norm())
    assert rel_m < 0.03


# -----------------------------------------------------------------------------
# 2. Optimizer agreement, checkpoint resume, ergonomics & monitor tests (CPU)
# -----------------------------------------------------------------------------
@pytest.mark.parametrize('shape', [(5, 5), (7, 3), (3, 7)])
@pytest.mark.parametrize('v_policy', ['permutation', 'overlap'])
def test_fp32_qr_mode_matches_research_soap(shape, v_policy):
    torch.manual_seed(31)
    a = torch.nn.Parameter(torch.randn(shape))
    b = torch.nn.Parameter(a.detach().clone())
    ref = ResearchSOAP(
        [a], lr=0.003, betas=(0.95, 0.95), shampoo_beta=0.95, weight_decay=0.07,
        precondition_frequency=2, basis_method='qr', variance_policy=v_policy,
    )
    cand = ProcrustesSOAP(
        [b], lr=0.003, betas=(0.95, 0.95), shampoo_beta=0.95, weight_decay=0.07,
        proc_freq=0, qr_freq=2, qr_backend='householder',
        qr_v_policy=('dense' if v_policy == 'overlap' else 'permutation'),
        state_dtype=FP32, cov_dtype=FP32, basis_dtype=FP32, compute_dtype=FP32,
        compile_kernels=False, use_cudagraphs=False,
    )
    for _ in range(13):
        g = torch.randn(shape)
        a.grad = g.clone()
        b.grad = g.clone()
        ref.step()
        cand.step()
        torch.testing.assert_close(a, b, atol=5e-6, rtol=5e-6)
        torch.testing.assert_close(ref.state[a]['exp_avg_sq'], cand.state[b]['v'][0], atol=5e-6, rtol=5e-5)


def test_batched_independence_and_versioned_checkpoint_resume():
    torch.manual_seed(45)
    params = [torch.nn.Parameter(torch.randn(16, 16)) for _ in range(2)]
    cfg = dict(
        proc_freq=2, qr_freq=6, ns_freq=4, panel_frac=0.25,
        panel_v_policy='structured', qr_v_policy='dense', qr_backend='bcgs2', bcgs2_panels=2,
        compile_kernels=False, use_cudagraphs=False,
    )
    batch = ProcrustesSOAP(params, **cfg)
    sep_params = [torch.nn.Parameter(p.detach().clone()) for p in params]
    sep = [ProcrustesSOAP([p], **cfg) for p in sep_params]

    events = []
    for _ in range(8):
        for p, q in zip(params, sep_params):
            p.grad = torch.randn_like(p)
            q.grad = p.grad.clone()
        batch.step()
        events.append(batch.last_event)
        for opt in sep:
            opt.step()

    assert events == ['cold', 'ordinary', 'proc', 'ordinary', 'proc+ns', 'ordinary', 'qr', 'ordinary']
    for i, (p, q, opt) in enumerate(zip(params, sep_params, sep)):
        torch.testing.assert_close(p, q, atol=0, rtol=0)
        for key in STATE_KEYS:
            torch.testing.assert_close(batch.state[params[0]][key][i], opt.state[q][key][0], atol=0, rtol=0)

    # Save -> Load -> Continue must preserve FP32 C and match bit-for-bit!
    resumed_params = [torch.nn.Parameter(p.detach().clone()) for p in params]
    resumed = ProcrustesSOAP(resumed_params, **cfg)
    saved = copy.deepcopy(batch.state_dict())
    resumed.load_state_dict(saved)

    s_res = resumed.state[resumed_params[0]]
    assert s_res['cl'].dtype == FP32 and s_res['cr'].dtype == FP32
    assert s_res['m'].dtype == BF16 and s_res['v'].dtype == BF16
    assert s_res['ql'].dtype == BF16 and s_res['qr'].dtype == BF16

    for _ in range(8):
        for p, q in zip(params, resumed_params):
            p.grad = torch.randn_like(p)
            q.grad = p.grad.clone()
        batch.step()
        resumed.step()
        for p, q in zip(params, resumed_params):
            torch.testing.assert_close(p, q, atol=0, rtol=0)

    # Mismatched config must raise loudly instead of silently downgrading!
    wrong = ProcrustesSOAP([torch.nn.Parameter(p.detach().clone()) for p in params],
                           **{**cfg, 'cov_dtype': BF16})
    with pytest.raises(ValueError, match='mismatch'):
        wrong.load_state_dict(copy.deepcopy(saved))


def test_grad_none_skipping_max_precond_dim_and_closure():
    torch.manual_seed(99)
    # 1. Mixed batched group with partial grad=None & all-None
    p_a = torch.nn.Parameter(torch.randn(8, 8))
    p_b = torch.nn.Parameter(torch.randn(8, 8))
    p_one_l = torch.nn.Parameter(torch.randn(6, 20))   # left-only (6 <= 8 < 20)
    p_one_r = torch.nn.Parameter(torch.randn(20, 6))   # right-only
    p_big = torch.nn.Parameter(torch.randn(20, 20))    # AdamW fallback
    p_1d = torch.nn.Parameter(torch.randn(12))         # 1D AdamW fallback
    opt = ProcrustesSOAP(
        [p_a, p_b, p_one_l, p_one_r, p_big, p_1d],
        proc_freq=2, qr_freq=4, max_precond_dim=8,
        compile_kernels=False, use_cudagraphs=False,
    )

    # Cold start with closure under torch.enable_grad()
    def closure():
        opt.zero_grad()
        loss = (p_a.square().sum() + p_b.square().sum() + p_one_l.square().sum() +
                p_one_r.square().sum() + p_big.square().sum() + p_1d.square().sum())
        loss.backward()
        return loss

    loss0 = opt.step(closure)
    assert torch.isfinite(loss0)
    # Verify one-sided and AdamW groups did NOT allocate 20x20 covariances!
    assert opt.state[p_one_l]['c'].shape == (1, 6, 6)
    assert opt.state[p_one_r]['c'].shape == (1, 6, 6)
    assert 'c' not in opt.state[p_big] and 'cl' not in opt.state[p_big]
    assert 'c' not in opt.state[p_1d]

    # Step 2..5: freeze p_b (grad=None) while p_a continues updating across ordinary/proc/qr!
    p_b_before = p_b.detach().clone()
    for _ in range(5):
        p_a.grad = torch.randn_like(p_a)
        p_b.grad = None
        p_one_l.grad = torch.randn_like(p_one_l)
        p_one_r.grad = torch.randn_like(p_one_r)
        p_big.grad = torch.randn_like(p_big)
        p_1d.grad = torch.randn_like(p_1d)
        opt.step()
    assert torch.equal(p_b, p_b_before), 'Frozen lane (grad=None) must remain completely untouched'
    for p in (p_a, p_one_l, p_one_r, p_big, p_1d):
        assert torch.isfinite(p).all()

    # All-None step should be a clean no-op
    snap = [p.detach().clone() for p in (p_a, p_b, p_one_l, p_one_r, p_big, p_1d)]
    opt.zero_grad(set_to_none=True)
    opt.step()
    for p, prev in zip((p_a, p_b, p_one_l, p_one_r, p_big, p_1d), snap):
        assert torch.equal(p, prev)


def test_soap_live_monitor_bitwise_identity(tmp_path):
    torch.manual_seed(77)
    p1 = [torch.nn.Parameter(torch.randn(16, 16)), torch.nn.Parameter(torch.randn(16, 16))]
    p2 = [torch.nn.Parameter(p.detach().clone()) for p in p1]
    cfg = dict(proc_freq=2, qr_freq=4, panel_frac=0.25, compile_kernels=False, use_cudagraphs=False)
    opt1 = ProcrustesSOAP(p1, **cfg)
    opt2 = ProcrustesSOAP(p2, **cfg)
    mon = SOAPLiveMonitor(opt2, out_dir=tmp_path / 'mon', step_every=2, refresh_calls={3, 5})
    mon.attach_hooks()

    for step_i in range(6):
        grads = [torch.randn_like(p) for p in p1]
        for p, g in zip(p1, grads):
            p.grad = g.clone()
        for p, g in zip(p2, grads):
            p.grad = g.clone()
        opt1.step()
        opt2.step()

    for a, b in zip(p1, p2):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    for k in STATE_KEYS:
        torch.testing.assert_close(opt1.state[p1[0]][k], opt2.state[p2[0]][k], atol=0, rtol=0)
    assert (tmp_path / 'mon' / 'monitor.jsonl').exists()
    assert (tmp_path / 'mon' / 'monitor.csv').exists()
    assert len(mon.records) >= 3
    mon.detach_hooks()


def test_train_llm_procrustes_soap_end_to_end_and_exact_resume(tmp_path):
    from train_llm import build_parser, train

    def _args(ckpt):
        return build_parser().parse_args([
            '--optimizer', 'procrustes_soap',
            '--procrustes-proc-freq', '2',
            '--procrustes-qr-freq', '6',
            '--procrustes-ns-freq', '4',
            '--procrustes-panel-frac', '0.25',
            '--procrustes-bcgs2-panels', '2',
            '--no-procrustes-cudagraphs',
            '--no-procrustes-compile',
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
        ])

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
    diag = resumed['optimizer']['procrustes_soap']
    assert diag['proc_events'] >= 2 and diag['qr_events'] >= 1
    assert diag['proc_fallbacks'] == 0
    # Tiny dim=16, batch=4 synthetic MLP covariances (e.g. 84x84) can be genuinely rank-deficient,
    # so BCGS2's full-Gram guard may legitimately route those lanes to Householder fallback.
    assert diag == ctrl['optimizer']['procrustes_soap']
    assert resumed['final']['validation_loss'] < resumed['history'][1]['validation_loss']

    saved = torch.load(res_ckpt, map_location='cpu', weights_only=False)
    for st in saved['optimizer']['state'].values():
        if 'cl' in st:
            assert st['cl'].dtype == FP32 and st['cr'].dtype == FP32
            assert st['m'].dtype == BF16 and st['v'].dtype == BF16


# -----------------------------------------------------------------------------
# 3. GPU static CUDAGraph, forced fallback, and checkpoint replay tests
# -----------------------------------------------------------------------------
@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_cuda_static_cudagraph_and_checkpoint_replay():
    torch.manual_seed(123)
    dev = torch.device('cuda')
    params_a = [
        torch.nn.Parameter(torch.randn(64, 64, device=dev)),
        torch.nn.Parameter(torch.randn(64, 64, device=dev)),
        torch.nn.Parameter(torch.randn(96, 64, device=dev)),
        torch.nn.Parameter(torch.randn(96, 64, device=dev)),
    ]
    params_b = [torch.nn.Parameter(p.detach().clone()) for p in params_a]
    cfg = dict(
        proc_freq=2, qr_freq=6, ns_freq=4, panel_frac=0.125,
        panel_v_policy='structured', qr_v_policy='dense', qr_backend='bcgs2', bcgs2_panels=4,
        compile_kernels=True, use_cudagraphs=True,
    )
    opt_a = ProcrustesSOAP(params_a, **cfg)
    opt_b = ProcrustesSOAP(params_b, **cfg)

    # Run 7 steps (cold, ord, proc, ord, proc+ns, ord, qr)
    for _ in range(7):
        grads = [torch.randn_like(p) for p in params_a]
        for p, g in zip(params_a, grads):
            p.grad = g.clone()
        for p, g in zip(params_b, grads):
            p.grad = g.clone()
        opt_a.step()
        opt_b.step()

    # Save opt_a -> load into fresh opt_c -> continue 6 more steps (incl. proc, proc+ns, qr!)
    params_c = [torch.nn.Parameter(p.detach().clone()) for p in params_a]
    opt_c = ProcrustesSOAP(params_c, **cfg)
    opt_c.load_state_dict(copy.deepcopy(opt_a.state_dict()))
    assert opt_c.state[params_c[0]]['cl'].dtype == FP32
    assert opt_c.state[params_c[2]]['cr'].dtype == FP32

    for _ in range(6):
        grads = [torch.randn_like(p) for p in params_a]
        for p, g in zip(params_a, grads):
            p.grad = g.clone()
        for p, g in zip(params_c, grads):
            p.grad = g.clone()
        opt_a.step()
        opt_c.step()

    for pa, pc in zip(params_a, params_c):
        torch.testing.assert_close(pa, pc, atol=0, rtol=0)
    assert opt_a.proc_fallbacks == 0 and opt_a.qr_fallbacks == 0
    assert _exact_spec_gram(opt_a.state[params_a[0]]['ql']) < 0.015
    assert _exact_spec_gram(opt_a.state[params_a[2]]['ql']) < 0.015


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_cuda_forced_lane_fallback_inside_cudagraph():
    torch.manual_seed(321)
    dev = torch.device('cuda')
    n = 64
    params = [torch.nn.Parameter(torch.randn(n, n, device=dev)) for _ in range(2)]
    opt = ProcrustesSOAP(
        params, proc_freq=2, qr_freq=4, panel_frac=0.125,
        qr_backend='bcgs2', bcgs2_panels=4, compile_kernels=True, use_cudagraphs=True,
    )
    # Cold start + step 2 (ordinary)
    for _ in range(2):
        for p in params:
            p.grad = torch.randn_like(p)
        opt.step()

    # Poison lane 1 with PD killer right before age=2 (proc) and zero lane 1 grad so ordinary doesn't heal it
    s = opt.state[params[0]]
    c_kill = torch.eye(n, device=dev, dtype=FP32)
    c_kill[0, 0] = 1e-18; c_kill[0, 8] = 1e-9; c_kill[8, 0] = 1e-9; c_kill[8, 8] = 2.0
    s['cl'][1].copy_(c_kill)
    s['ql'][1].copy_(torch.eye(n, device=dev, dtype=BF16))
    s['v'][1].copy_(torch.linspace(64.0, 1.0, n, device=dev, dtype=BF16).unsqueeze(1).expand(n, n))
    params[0].grad = torch.randn_like(params[0])
    params[1].grad = torch.zeros_like(params[1])
    opt.step()  # age=2 -> proc (must trigger fallback on lane 1!)
    assert opt.proc_fallbacks == 1
    assert _exact_spec_gram(s['ql']) < 0.015

    # Step 4 (ordinary) then poison lane 1 with severely rank-deficient C before age=4 (BCGS2 QR!)
    for p in params:
        p.grad = torch.randn_like(p)
    opt.step()
    a = torch.randn(n, 8, device=dev, dtype=FP32)
    c_lr = a @ a.T + 1e-12 * torch.eye(n, device=dev, dtype=FP32)
    s['cl'][1].copy_(c_lr)
    s['ql'][1].copy_(torch.eye(n, device=dev, dtype=BF16))
    params[0].grad = torch.randn_like(params[0])
    params[1].grad = torch.zeros_like(params[1])
    opt.step()  # age=4 -> BCGS2 QR (full-Gram cross-panel guard must catch lane 1 & repair!)
    assert opt.qr_fallbacks == 1
    assert _exact_spec_gram(s['ql']) < 0.01
    for p in params:
        assert torch.isfinite(p).all()


def test_one_sided_structured_transport_parity_and_mass_conservation():
    from procrustes_soap import (
        _transport_moment_one_sided,
        _transport_variance_one_sided,
        transport_moment_structured_one_sided,
        transport_variance_structured_one_sided,
    )
    torch.manual_seed(17)
    for side, (b, m_d, n_d, dim_q, k) in (('left', (2, 16, 24, 16, 4)), ('right', (2, 24, 16, 16, 4))):
        a = torch.randn(b, dim_q, dim_q, dtype=FP32)
        cov = torch.bmm(a, a.transpose(-1, -2)) + 0.05 * torch.eye(dim_q).unsqueeze(0)
        q_old = torch.linalg.qr(torch.randn(b, dim_q, dim_q, dtype=FP32)).Q.to(BF16)
        m_t = torch.randn(b, m_d, n_d, dtype=BF16)
        v_t = torch.rand(b, m_d, n_d, dtype=BF16) + 0.1
        sc = v_t.float().sum(-1 if side == 'left' else -2)
        q_new, _, ok, fac = procrustes_panel_guarded(cov, q_old, sc, k, BF16, BF16)
        assert bool(ok.all())

        mn_dense = _transport_moment_one_sided(m_t, q_old, q_new, side, BF16)
        mn_struct = transport_moment_structured_one_sided(m_t, fac, side, BF16)
        torch.testing.assert_close(mn_struct.float(), mn_dense.float(), atol=5e-2, rtol=5e-2)

        vn_dense = _transport_variance_one_sided(v_t, q_old, q_new, side, BF16)
        vn_struct = transport_variance_structured_one_sided(v_t, fac, side, BF16)
        torch.testing.assert_close(vn_struct.float(), vn_dense.float(), atol=5e-2, rtol=5e-2)
        # Doubly-stochastic variance conservation
        torch.testing.assert_close(vn_struct.float().sum(dim=(-2, -1)), v_t.float().sum(dim=(-2, -1)), atol=1e-1, rtol=2e-2)


def test_one_sided_procrustes_explorer_checkpoint_and_fallback_causes():
    torch.manual_seed(99)
    # 2x left (16x32) and 2x right (32x16) groups via max_precond_dim=16
    p_a = [
        torch.nn.Parameter(torch.randn(16, 32)),
        torch.nn.Parameter(torch.randn(16, 32)),
        torch.nn.Parameter(torch.randn(32, 16)),
        torch.nn.Parameter(torch.randn(32, 16)),
    ]
    cfg = dict(
        lr=1e-3, proc_freq=2, qr_freq=6, panel_frac=0.25, explorer_frac=0.25,
        max_precond_dim=16, panel_v_policy='structured', qr_v_policy='dense',
        qr_backend='householder', compile_kernels=False, use_cudagraphs=False,
    )
    opt_a = ProcrustesSOAP(p_a, **cfg)
    assert [g['precond_mode'] for g in opt_a.param_groups] == ['left', 'right']

    for _ in range(4):
        for p in p_a:
            p.grad = torch.randn_like(p)
        opt_a.step()

    # Verify exact checkpoint round-trip including explorer offsets
    p_b = [torch.nn.Parameter(p.detach().clone()) for p in p_a]
    opt_b = ProcrustesSOAP(p_b, **cfg)
    opt_b.load_state_dict(copy.deepcopy(opt_a.state_dict()))
    for _ in range(4):
        grads = [torch.randn_like(p) for p in p_a]
        for pa, pb, g in zip(p_a, p_b, grads):
            pa.grad = g.clone()
            pb.grad = g.clone()
        opt_a.step()
        opt_b.step()
    for pa, pb in zip(p_a, p_b):
        torch.testing.assert_close(pa, pb, atol=0, rtol=0)
    assert opt_a.proc_fallbacks == 0 and sum(opt_a.proc_fallback_causes.values()) == 0

    # Inject a known zero-diag indefinite failure on lane 1 right before proc step (age=8)
    s_l = opt_a.state[p_a[0]]
    c_indef = torch.eye(16, dtype=FP32)
    c_indef[0, 0] = 0.0; c_indef[0, 8] = 0.5; c_indef[8, 0] = 0.5; c_indef[8, 8] = 0.0
    s_l['c'][1].copy_(c_indef)
    s_l['q'][1].copy_(torch.eye(16, dtype=BF16))
    s_l['v'][1].copy_(torch.linspace(16.0, 1.0, 16, dtype=BF16).unsqueeze(1).expand(16, 32))
    p_a[0].grad = torch.randn_like(p_a[0])
    p_a[1].grad = torch.zeros_like(p_a[1])
    p_a[2].grad = torch.randn_like(p_a[2])
    p_a[3].grad = torch.randn_like(p_a[3])
    opt_a.step()  # age=8 -> proc
    assert opt_a.proc_fallbacks >= 1
    assert sum(opt_a.proc_fallback_causes.values()) == opt_a.proc_fallbacks
    assert _exact_spec_gram(s_l['q']) < 0.02


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_cuda_one_sided_procrustes_compiled_vs_eager_parity():
    torch._dynamo.reset()
    torch.manual_seed(206)
    torch.cuda.manual_seed_all(206)
    dev = torch.device('cuda')
    p_c = [
        torch.nn.Parameter(torch.randn(64, 128, device=dev)),
        torch.nn.Parameter(torch.randn(64, 128, device=dev)),
        torch.nn.Parameter(torch.randn(128, 64, device=dev)),
        torch.nn.Parameter(torch.randn(128, 64, device=dev)),
    ]
    p_e = [torch.nn.Parameter(p.detach().clone()) for p in p_c]
    cfg = dict(
        lr=1e-3, proc_freq=2, qr_freq=6, panel_frac=0.25, explorer_frac=0.25,
        max_precond_dim=64, panel_v_policy='structured', qr_v_policy='dense',
        qr_backend='bcgs2', bcgs2_panels=4, use_cudagraphs=False,
    )
    opt_c = ProcrustesSOAP(p_c, compile_kernels=True, **cfg)
    opt_e = ProcrustesSOAP(p_e, compile_kernels=False, **cfg)
    for _ in range(8):
        grads = [torch.randn_like(p) for p in p_c]
        for pc, pe, g in zip(p_c, p_e, grads):
            pc.grad = g.clone()
            pe.grad = g.clone()
        opt_c.step()
        opt_e.step()
    assert opt_c.proc_fallbacks == 0 and opt_c.qr_fallbacks == 0
    for pc, pe in zip(p_c, p_e):
        assert torch.isfinite(pc).all()
        torch.testing.assert_close(pc, pe, atol=2e-3, rtol=2e-3)


def test_polar_pe8_across_spectrum():
    """Verify trimmed PE8 polar solver achieves <1e-3 down to 1e-4, handles k=256 inf-norm, rejects 0, and guards PD-killer."""
    from procrustes_soap import polar_pe8_guarded
    for s in (1.0, 0.5, 1e-2, 1e-4, 0.0):
        m = torch.diag(torch.tensor([1.0, s], dtype=FP32)).unsqueeze(0)
        _, ok, err = polar_pe8_guarded(m)
        if s > 0.0:
            assert bool(ok) and float(err) < 1e-3, f'pe8 failed at s={s}: ok={ok}, err={err}'
        else:
            assert not bool(ok), 'pe8 failed to reject singular matrix'
    torch.manual_seed(0)
    u, _ = torch.linalg.qr(torch.randn(2, 256, 256))
    v, _ = torch.linalg.qr(torch.randn(2, 256, 256))
    sv = torch.cat([torch.linspace(0.92, 1.0, 240), torch.logspace(-3.5, -0.05, 16)])
    m256 = u @ torch.diag_embed(sv.expand(2, -1)) @ v.transpose(-1, -2)
    _, ok256, err256 = polar_pe8_guarded(m256)
    assert bool(ok256.all()) and float(err256.max()) < 1e-3
    n, k = 16, 8
    c_pd = torch.eye(n, dtype=FP32)
    c_pd[0, 0] = 1e-18; c_pd[0, 8] = 1e-9; c_pd[8, 0] = 1e-9; c_pd[8, 8] = 2.0
    q = torch.eye(n, dtype=BF16).unsqueeze(0)
    scores = torch.linspace(16.0, 1.0, n).unsqueeze(0)
    qn, _, ok, _ = procrustes_panel_guarded(
        c_pd.unsqueeze(0), q, scores, k, BF16, BF16, qr_passes=2, polar_mode='pe8'
    )
    assert not bool(ok) and torch.equal(qn, q)


def test_polar_pe5_and_consolidated_sync_multi_group():
    """Verify PE5 polar solver on [1e-2, 1], singular rejection, and consolidated guard sync across 1s+2s groups."""
    from procrustes_soap import polar_pe5_guarded
    for s in (1.0, 0.5, 0.1, 1e-2, 0.0):
        m = torch.diag(torch.tensor([1.0, s], dtype=FP32)).unsqueeze(0)
        _, ok, err = polar_pe5_guarded(m)
        if s > 0.0:
            assert bool(ok) and float(err) < 1e-4, f'pe5 failed at s={s}: ok={ok}, err={err}'
        else:
            assert not bool(ok), 'pe5 failed to reject singular matrix'

    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(206)
    params = [
        torch.nn.Parameter(torch.randn(64, 64, device=dev)),
        torch.nn.Parameter(torch.randn(64, 64, device=dev)),
        torch.nn.Parameter(torch.randn(64, 128, device=dev)),
        torch.nn.Parameter(torch.randn(128, 64, device=dev)),
    ]
    opt = ProcrustesSOAP(
        params, lr=1e-3, proc_freq=2, qr_freq=4, panel_frac=0.25,
        polar_mode='pe5', tf32_z1=False, max_precond_dim=64,
        qr_backend='bcgs2', bcgs2_panels=4, compile_kernels=(dev.type == 'cuda'),
        use_cudagraphs=False,
    )
    from torch._dynamo.utils import counters
    counters.clear()
    for step in range(6):
        for i, p in enumerate(params):
            p.grad = torch.zeros_like(p) if (step == 2 and i == 1) else (torch.randn_like(p) * 0.05)
        # Inject an adversarial PD-killer covariance on lane 1 right before step 2 (age=2 -> proc refresh)
        if step == 2:
            s_sq = opt.state[params[0]]
            s_sq['ql'][1].copy_(torch.eye(64, device=dev, dtype=BF16))
            s_sq['v'][1].zero_()
            s_sq['v'][1][0, 0] = 1e3
            s_sq['cl'][1].zero_()
            s_sq['cl'][1].fill_diagonal_(1.0)
            s_sq['cl'][1][0, 0] = 0.0
            s_sq['cl'][1][0, 20] = 0.5
            s_sq['cl'][1][20, 0] = 0.5
            s_sq['cl'][1][20, 20] = 0.0
        opt.step()
    assert sum(counters['graph_break'].values()) == 0
    assert opt.proc_fallbacks >= 1
    for p in params:
        assert torch.isfinite(p).all()
    saved = copy.deepcopy(opt.state_dict())
    assert saved['procrustes_soap_meta']['tf32_z1'] is False
    p_bad = [torch.nn.Parameter(p.detach().clone()) for p in params]
    opt_bad = ProcrustesSOAP(
        p_bad, lr=1e-3, proc_freq=2, qr_freq=4, panel_frac=0.25,
        polar_mode='pe5', tf32_z1=True, max_precond_dim=64,
        qr_backend='bcgs2', bcgs2_panels=4, compile_kernels=False, use_cudagraphs=False,
    )
    with pytest.raises(ValueError, match='tf32_z1'):
        opt_bad.load_state_dict(saved)


