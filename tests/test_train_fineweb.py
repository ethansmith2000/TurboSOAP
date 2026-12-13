"""CPU/GPU verification suite for train_fineweb.py (FineWeb-Edu 10BT multi-GPU trainer)."""
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import train_fineweb as tfw


def _make_fake_fineweb(tmp_path: Path, n_tokens: int = 4096) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(123)
    for name in ('train.bin', 'dev.bin', 'sealed_test.bin'):
        arr = rng.integers(0, 64, size=n_tokens, dtype=np.uint16)
        arr.tofile(tmp_path / name)
    return tmp_path


def test_sealed_test_guard_rejects_training(tmp_path):
    data_dir = _make_fake_fineweb(tmp_path / 'data')
    with pytest.raises(ValueError, match='sealed-test'):
        tfw.main([
            '--data-dir', str(data_dir),
            '--out-dir', str(tmp_path / 'out'),
            '--run-name', 'bad',
            '--optimizer', 'adamw',
            '--matrix-lr', '1e-3',
            '--eval-sealed-test',
            '--device', 'cpu',
        ])


def test_fineweb_memmap_deterministic_and_real_10bt_readable(tmp_path):
    data_dir = _make_fake_fineweb(tmp_path / 'data', n_tokens=2048)
    ds1 = tfw.FineWebMemmap(data_dir / 'train.bin', seq_len=32, shuffle_seed=77)
    ds2 = tfw.FineWebMemmap(data_dir / 'train.bin', seq_len=32, shuffle_seed=77)
    b1 = ds1.get_batch(0, 16)
    b2 = ds2.get_batch(0, 16)
    assert np.array_equal(b1, b2) and b1.shape == (16, 33)

    real_dir = tfw.DEFAULT_DATA_DIR
    if (real_dir / 'train.bin').exists():
        real_tr = tfw.FineWebMemmap(real_dir / 'train.bin', seq_len=1024, shuffle_seed=206)
        real_dev = tfw.FineWebMemmap(real_dir / 'dev.bin', seq_len=1024, shuffle_seed=None)
        assert real_tr.n_windows > 9_000_000
        assert real_dev.n_windows > 40_000
        sample = real_tr.get_batch(0, 2)
        assert sample.shape == (2, 1025) and sample.max() < 50257


@pytest.mark.parametrize('opt_name', ['adamw', 'muon', 'turbosoap', 'regular_soap', 'shampoo', 'spikeflat_kl'])
def test_all_optimizers_end_to_end_cpu_and_sealed_eval(tmp_path, opt_name):
    data_dir = _make_fake_fineweb(tmp_path / 'data', n_tokens=4096)
    out_dir = tmp_path / f'out_{opt_name}'
    extra = []
    if opt_name == 'turbosoap':
        extra = ['--soap-mode', 'one_sided', '--soap-max-precond-dim', '32', '--soap-qr-freq', '2']
    elif opt_name == 'regular_soap':
        extra = ['--soap-max-precond-dim', '10000', '--soap-qr-freq', '2']
    elif opt_name == 'shampoo':
        extra = ['--shampoo-variant', 'graft', '--soap-max-precond-dim', '32', '--shampoo-refresh-freq', '2']
    elif opt_name == 'spikeflat_kl':
        extra = ['--sf-rank-cap', '16', '--sf-wide-rank-cap', '8', '--sf-oversample', '4', '--sf-refresh-freq', '2']

    tfw.main([
        '--dim', '32', '--depth', '2', '--heads', '4', '--kv-heads', '2', '--ff-dim', '64',
        '--seq-len', '16', '--data-dir', str(data_dir), '--out-dir', str(out_dir),
        '--run-name', f'run_{opt_name}', '--optimizer', opt_name,
        '--matrix-lr', '2e-3', '--aux-lr', '1e-3', '--schedule', 'wsd',
        '--global-batch', '4', '--microbatch', '2', '--steps', '4', '--warmup-steps', '1',
        '--eval-windows', '4', '--eval-every', '2', '--save-ckpt', '--no-compile-opt',
        '--device', 'cpu', *extra,
    ])
    summ = json.loads((out_dir / f'run_{opt_name}_summary.json').read_text())
    assert summ['steps'] == 4 and np.isfinite(summ['final_dev_ce'])
    assert (out_dir / f'run_{opt_name}_ckpt.pt').exists()

    # Post-hoc sealed_test evaluation from saved checkpoint
    tfw.main([
        '--dim', '32', '--depth', '2', '--heads', '4', '--kv-heads', '2', '--ff-dim', '64',
        '--seq-len', '16', '--data-dir', str(data_dir), '--out-dir', str(out_dir),
        '--run-name', f'run_{opt_name}', '--optimizer', opt_name, '--matrix-lr', '2e-3',
        '--microbatch', '2', '--eval-windows', '4',
        '--resume', str(out_dir / f'run_{opt_name}_ckpt.pt'),
        '--eval-only', '--eval-sealed-test', '--no-compile-opt', '--device', 'cpu', *extra,
    ])
    ev = json.loads((out_dir / f'run_{opt_name}_sealed_test_eval.json').read_text())
    assert ev['split'] == 'sealed_test' and np.isfinite(ev['ce']) and ev['n_windows'] == 4


def test_spikeflat_wide_cap_exact_resume_cpu(tmp_path):
    data_dir = _make_fake_fineweb(tmp_path / 'data', n_tokens=4096)
    base = [
        '--dim', '32', '--depth', '2', '--heads', '4', '--kv-heads', '2', '--ff-dim', '64',
        '--seq-len', '16', '--data-dir', str(data_dir),
        '--optimizer', 'spikeflat_kl', '--matrix-lr', '2e-3', '--aux-lr', '1e-3',
        '--sf-rank-cap', '8', '--sf-wide-rank-cap', '6', '--sf-oversample', '4',
        '--sf-refresh-freq', '2', '--global-batch', '4', '--microbatch', '2',
        '--warmup-steps', '1', '--eval-windows', '4', '--eval-every', '2',
        '--no-compile-opt', '--device', 'cpu',
    ]
    out_ctrl = tmp_path / 'ctrl'
    tfw.main([*base, '--out-dir', str(out_ctrl), '--run-name', 'ctrl', '--steps', '6', '--horizon', '6'])

    out_res = tmp_path / 'res'
    tfw.main([*base, '--out-dir', str(out_res), '--run-name', 'res', '--steps', '3', '--horizon', '6', '--save-ckpt'])
    tfw.main([
        *base, '--out-dir', str(out_res), '--run-name', 'res2', '--steps', '6', '--horizon', '6',
        '--resume', str(out_res / 'res_ckpt.pt'),
    ])
    c_s = json.loads((out_ctrl / 'ctrl_summary.json').read_text())
    r_s = json.loads((out_res / 'res2_summary.json').read_text())
    assert abs(c_s['final_dev_ce'] - r_s['final_dev_ce']) < 1e-6


def test_model_preset_param_counts():
    counts = {}
    for name, cfg in tfw.MODEL_PRESETS.items():
        with torch.device('meta'):
            m = tfw.ModernGPT(**cfg, vocab_size=50257, max_seq_len=1024, tie_embeddings=True)
            counts[name] = sum(p.numel() for p in m.parameters())
    assert 120_000_000 < counts['124m'] < 130_000_000
    assert 410_000_000 < counts['417m'] < 425_000_000
    assert 370_000_000 < counts['381m_gqa'] < 380_000_000
    assert 1_050_000_000 < counts['1.2b_gqa'] < 1_250_000_000


def _run_12_steps(opt_factory, shape=(16, 16), steps=12):
    torch.manual_seed(42)
    p = torch.nn.Parameter(torch.randn(*shape, dtype=torch.float32) * 0.02)
    rng = torch.Generator().manual_seed(7)
    opt = opt_factory([p])
    for st in range(steps):
        g = torch.randn(*shape, generator=rng, dtype=torch.float32) * (
            torch.linspace(1.0, 0.2, shape[0])[:, None] * torch.linspace(1.0, 0.3, shape[1])[None, :]
        )
        if st == 0:
            # Distinct diagonal spectrum so initial eigh has no degenerate 0-eigenvalue subspace
            g = g + torch.diag(torch.linspace(3.0, 0.5, shape[0]))
        p.grad = g
        opt.step()
    return p.detach().clone(), opt


def test_soap_telescoping_rungs_cpu_parity():
    from procrustes_soap import ProcrustesSOAP
    # Rung 1 (FP32 RegSOAP + overlap-V) vs FP32 ProcrustesSOAP(hh10, dense V) -> exact FP32 parity
    p1, _ = _run_12_steps(lambda ps: tfw.RegularFP32SOAP(
        ps, lr=2e-3, qr_freq=10, max_precond_dim=10000, v_policy='overlap',
    ))
    p1_ref, _ = _run_12_steps(lambda ps: ProcrustesSOAP(
        ps, lr=2e-3, proc_freq=0, qr_freq=10, qr_backend='householder', qr_v_policy='dense',
        state_dtype=torch.float32, basis_dtype=torch.float32, compute_dtype=torch.float32,
        compile_kernels=False, use_cudagraphs=False,
    ))
    assert float((p1 - p1_ref).abs().max()) < 2e-4

    # Rung 1 (FP32 + overlap-V) vs Rung 2 (FP32 C + BF16 M/V/Q + Householder QR10 + overlap-V)
    p2, _ = _run_12_steps(lambda ps: tfw.TurboOneSidedSOAP(
        ps, lr=2e-3, qr_freq=10, max_precond_dim=10000, qr_backend='householder', compile_kernels=False,
    ))
    rms_diff_12 = float((p1 - p2).pow(2).mean().sqrt())
    max_diff_12 = float((p1 - p2).abs().max())
    assert rms_diff_12 < 1e-3 and max_diff_12 < 5e-3, f'Rung 1 vs Rung 2 drifted: rms={rms_diff_12}, max={max_diff_12}'

    # Rung 2 (Householder QR10) vs Rung 3 (BCGS2+sCholQR3 FastQR10) on >=64 dim
    p2_64, _ = _run_12_steps(lambda ps: tfw.TurboOneSidedSOAP(
        ps, lr=2e-3, qr_freq=10, max_precond_dim=10000, qr_backend='householder', compile_kernels=False,
    ), shape=(64, 64))
    p3_64, opt3_64 = _run_12_steps(lambda ps: tfw.TurboOneSidedSOAP(
        ps, lr=2e-3, qr_freq=10, max_precond_dim=10000, qr_backend='bcgs2', compile_kernels=False,
    ), shape=(64, 64))
    max_diff_23 = float((p2_64 - p3_64).abs().max())
    assert max_diff_23 < 5e-4, f'Rung 2 vs Rung 3 drifted: {max_diff_23}'
    assert opt3_64.qr_fallbacks == 0


def test_subspace_core_res_end_to_end_cpu(tmp_path):
    data_dir = _make_fake_fineweb(tmp_path / 'data', n_tokens=4096)
    out_dir = tmp_path / 'out_subspace_l'
    tfw.main([
        '--dim', '32', '--depth', '2', '--heads', '4', '--kv-heads', '2', '--ff-dim', '64',
        '--seq-len', '16', '--data-dir', str(data_dir), '--out-dir', str(out_dir),
        '--run-name', 'sub_l', '--optimizer', 'turbosoap',
        '--soap-mode', 'subspace_l', '--soap-max-precond-dim', '32',
        '--soap-subspace-rank', '16', '--soap-qr-freq', '4',
        '--matrix-lr', '2e-3', '--aux-lr', '1e-3',
        '--global-batch', '4', '--microbatch', '2', '--steps', '12', '--warmup-steps', '1',
        '--eval-windows', '4', '--eval-every', '6', '--no-compile-opt', '--device', 'cpu',
    ])
    summ = json.loads((out_dir / 'sub_l_summary.json').read_text())
    assert summ['steps'] == 12 and np.isfinite(summ['final_dev_ce'])
    assert summ['fallbacks']['proc'] == 0 and summ['fallbacks']['qr'] == 0
    assert summ['soap_config']['mode'] == 'subspace_l'


def test_turbo_one_sided_resume_oversized_adamw_and_widecap_validation():
    import copy
    torch.manual_seed(55)
    # One param (32x32) oversized on both dims (> max_precond_dim=16) -> 'adamw'; one (16x32) -> 'left'
    p_a = [torch.nn.Parameter(torch.randn(16, 32)), torch.nn.Parameter(torch.randn(32, 32))]
    opt_a = tfw.TurboOneSidedSOAP(
        p_a, lr=1e-3, qr_freq=3, max_precond_dim=16, qr_backend='householder', compile_kernels=False,
    )
    assert [g['mode'] for g in opt_a.param_groups] == ['left', 'adamw']
    for _ in range(4):
        for p in p_a:
            p.grad = torch.randn_like(p)
        opt_a.step()

    p_b = [torch.nn.Parameter(p.detach().clone()) for p in p_a]
    opt_b = tfw.TurboOneSidedSOAP(
        p_b, lr=1e-3, qr_freq=3, max_precond_dim=16, qr_backend='householder', compile_kernels=False,
    )
    opt_b.load_state_dict(copy.deepcopy(opt_a.state_dict()))
    assert opt_b.call == opt_a.call
    for _ in range(4):
        grads = [torch.randn_like(p) for p in p_a]
        for pa, pb, g in zip(p_a, p_b, grads):
            pa.grad = g.clone()
            pb.grad = g.clone()
        opt_a.step()
        opt_b.step()
    for pa, pb in zip(p_a, p_b):
        torch.testing.assert_close(pa, pb, atol=0, rtol=0)

    # WideCapSpikeFlatKL rejects mismatched wide_rank_cap / d_model on resume
    ps1 = [torch.nn.Parameter(torch.randn(16, 32))]
    sf1 = tfw.WideCapSpikeFlatKL(
        ps1, d_model=16, wide_rank_cap=8, rank_cap=12, oversample=4, compile_kernels=False,
    )
    ps1[0].grad = torch.randn_like(ps1[0])
    sf1.step()
    ps2 = [torch.nn.Parameter(ps1[0].detach().clone())]
    sf2 = tfw.WideCapSpikeFlatKL(
        ps2, d_model=16, wide_rank_cap=10, rank_cap=12, oversample=4, compile_kernels=False,
    )
    with pytest.raises(ValueError, match='wide_rank_cap'):
        sf2.load_state_dict(copy.deepcopy(sf1.state_dict()))

    # 915m_wide4k preset sanity check
    with torch.device('meta'):
        m = tfw.ModernGPT(**tfw.MODEL_PRESETS['915m_wide4k'], vocab_size=50257, max_seq_len=1024, tie_embeddings=True)
        n_p = sum(p.numel() for p in m.parameters())
    assert 900_000_000 < n_p < 950_000_000


def test_tangent_ns1_orthogonality_and_step():
    """Verify TurboOneSidedSOAP(qr_backend='tangent_ns1') stays orthogonal (<1e-2) over 60 steps without QR resets."""
    import math
    torch.manual_seed(7)
    p_sq = torch.nn.Parameter(torch.randn(32, 32))
    p_wide = torch.nn.Parameter(torch.randn(32, 64))
    t_sq = torch.randn(32, 32)
    t_wide = torch.randn(32, 64)
    opt = tfw.TurboOneSidedSOAP(
        [p_sq, p_wide], lr=5e-2, weight_decay=0.0, qr_freq=2, max_precond_dim=32,
        qr_backend='tangent_ns1', compile_kernels=False,
    )
    losses = []
    for step in range(60):
        loss = (p_sq - t_sq).square().mean() + (p_wide - t_wide).square().mean()
        losses.append(float(loss.item()))
        # Inject slight rotating anisotropy in gradients to exercise tangent tracking
        angle = 0.05 * step
        c, s_ang = math.cos(angle), math.sin(angle)
        p_sq.grad = 2.0 * (p_sq.detach() - t_sq) / p_sq.numel() + 1e-3 * c * torch.randn_like(p_sq)
        p_wide.grad = 2.0 * (p_wide.detach() - t_wide) / p_wide.numel() + 1e-3 * s_ang * torch.randn_like(p_wide)
        opt.step()
    assert losses[-1] < losses[0] * 0.25
    assert opt.qr_fallbacks == 0
    for p, keys in ((p_sq, ('ql', 'qr')), (p_wide, ('qs',))):
        for k in keys:
            q = opt.state[p][k][0].float()
            eye = torch.eye(q.shape[-1])
            err = float(torch.linalg.matrix_norm(q.T @ q - eye, ord=2))
            assert err < 1e-2, f'{k} orthogonality drift {err}'


def test_warm_shampoo_kl_gauge_balance():
    """Verify WarmShampoo(variant='kl') cold-inits at stationary scale and keeps tr(C_L)/m == tr(C_R)/n."""
    torch.manual_seed(11)
    p = torch.nn.Parameter(torch.randn(32, 64))
    opt = tfw.WarmShampoo(
        [p], lr=1e-2, variant='kl', refresh_freq=2, max_precond_dim=128,
        bcgs2_panels=8, compile_kernels=False,
    )
    max_step_rms = 0.0
    for step in range(20):
        prev = p.detach().clone()
        p.grad = 1e-3 * torch.randn(32, 64)
        opt.step()
        if step > 0:
            delta_rms = float(((p.detach() - prev) / 1e-2).square().mean().sqrt())
            max_step_rms = max(max_step_rms, delta_rms)
    assert max_step_rms < 5.0, f'KL-Shampoo step RMS exploded: {max_step_rms}'
    s = opt.state[p]
    mean_l = float(s['cl'][0].diagonal().sum() / 32.0)
    mean_r = float(s['cr'][0].diagonal().sum() / 64.0)
    # Check exact balance immediately after a refresh step (call=20 -> age=19; step once more -> age=20 refresh)
    p.grad = 1e-3 * torch.randn(32, 64)
    opt.step()
    mean_l = float(s['cl'][0].diagonal().sum() / 32.0)
    mean_r = float(s['cr'][0].diagonal().sum() / 64.0)
    assert abs(mean_l - mean_r) / max(mean_l, mean_r) < 1e-5, f'Gauge mismatch: {mean_l} vs {mean_r}'


def test_turbo_perm_v_policy_and_coreres_sub_both():
    """Verify TurboOneSidedSOAP(v_policy='perm') and SubspaceCoreResSOAP uniform d>2r sub_both mode."""
    torch.manual_seed(19)
    # 1. TurboOneSidedSOAP with v_policy='perm'
    p1 = torch.nn.Parameter(torch.randn(64, 64))
    p2 = torch.nn.Parameter(torch.randn(64, 128))
    t1, t2 = torch.randn(64, 64), torch.randn(64, 128)
    opt_t = tfw.TurboOneSidedSOAP(
        [p1, p2], lr=1e-1, weight_decay=0.0, qr_freq=4, max_precond_dim=64,
        qr_backend='bcgs2', v_policy='perm', compile_kernels=False,
    )
    losses_t = []
    for _ in range(30):
        losses_t.append(float(((p1 - t1).square().mean() + (p2 - t2).square().mean()).item()))
        p1.grad = 2.0 * (p1.detach() - t1) / p1.numel()
        p2.grad = 2.0 * (p2.detach() - t2) / p2.numel()
        opt_t.step()
    assert losses_t[-1] < losses_t[0] * 0.5 and opt_t.qr_fallbacks == 0

    # 2. SubspaceCoreResSOAP uniform d > 2r -> sub_both (zero d x d covariances, conserved M and V mass)
    p3 = torch.nn.Parameter(torch.randn(32, 48))
    t3 = torch.randn(32, 48)
    opt_c = tfw.SubspaceCoreResSOAP(
        [p3], lr=1e-1, weight_decay=0.0, refresh_freq=4, rank_large=8, oversample=4,
        small_dim=0, qr_passes=2, tf32_refresh=True, compile_kernels=False,
    )
    assert opt_c.param_groups[0]['gmode'] == 'sub_both'
    losses_c = []
    for step in range(30):
        losses_c.append(float((p3 - t3).square().mean().item()))
        p3.grad = 2.0 * (p3.detach() - t3) / p3.numel() + 1e-4 * torch.randn_like(p3)
        if step == 4:
            # Capture pre-refresh world momentum and total variance right before age=4 refresh
            s = opt_c.state[p3]
            qcl = s['ql_ext'][:, :, :8].float()
            qcr = s['qr_ext'][:, :, :8].float()
            # Run ordinary update step manually to check mass conservation on _subspace_transport_both directly
            m_c0, v_c0 = s['m_c'].clone(), s['v_c'].clone()
            m_r0, v_r0 = s['m_r'].clone(), s['v_r'].clone()
            m_tot_before = m_r0.float() + torch.bmm(torch.bmm(qcl, m_c0.float()), qcr.transpose(-1, -2))
            v_mass_before = float(v_c0.float().sum() + v_r0.float().sum())
            ql_n, yl_n = opt_c._refresh_thin(s['yl_ext'], s['ql_ext'], 'cpu')
            qr_n, yr_n = opt_c._refresh_thin(s['yr_ext'], s['qr_ext'], 'cpu')
            m_c1, v_c1, m_r1, v_r1 = m_c0.clone(), v_c0.clone(), m_r0.clone(), v_r0.clone()
            ql_c, yl_c, qr_c, yr_c = s['ql_ext'].clone(), s['yl_ext'].clone(), s['qr_ext'].clone(), s['yr_ext'].clone()
            tfw._subspace_transport_both(
                m_c1, v_c1, m_r1, v_r1, ql_c, yl_c, qr_c, yr_c, ql_n, yl_n, qr_n, yr_n, r_l=8, r_r=8
            )
            qcl_n, qcr_n = ql_n[:, :, :8].float(), qr_n[:, :, :8].float()
            m_tot_after = m_r1.float() + torch.bmm(torch.bmm(qcl_n, m_c1.float()), qcr_n.transpose(-1, -2))
            v_mass_after = float(v_c1.float().sum() + v_r1.float().sum())
            m_rel = float((m_tot_after - m_tot_before).norm() / m_tot_before.norm().clamp_min(1e-12))
            v_rel = abs(v_mass_after - v_mass_before) / max(v_mass_before, 1e-12)
            assert m_rel < 2e-2, f'sub_both momentum drift {m_rel}'
            assert v_rel < 2e-2, f'sub_both variance mass drift {v_rel}'
        opt_c.step()
    assert losses_c[-1] < losses_c[0] * 0.5
    s = opt_c.state[p3]
    assert 'cl' not in s and 'cr' not in s and 'c_s' not in s
    assert s['m_c'].shape == (1, 8, 8) and s['m_r'].shape == (1, 32, 48)


def test_eval_sealed_posthoc_zero_ckpt(tmp_path):
    """Verify --eval-sealed-posthoc writes sealed_test JSON+NPZ in-memory with zero .pt checkpoints."""
    data_dir = tmp_path / 'data'
    out_dir = tmp_path / 'out'
    _make_fake_fineweb(data_dir)
    tfw.main([
        '--dim', '32', '--depth', '2', '--heads', '4', '--kv-heads', '2', '--ff-dim', '64',
        '--seq-len', '16', '--data-dir', str(data_dir), '--out-dir', str(out_dir),
        '--run-name', 'posthoc_sf', '--seed', '206', '--matrix-lr', '1e-3',
        '--optimizer', 'spikeflat_kl', '--sf-sandwich-mode', 'factored',
        '--sf-rank-cap', '8', '--sf-oversample', '4', '--sf-wide-rank-cap', '0',
        '--global-batch', '2', '--microbatch', '2', '--steps', '4',
        '--eval-every', '4', '--eval-windows', '4',
        '--eval-sealed-posthoc', '--sealed-eval-windows', '4',
        '--no-save-ckpt', '--no-compile-opt', '--device', 'cpu',
    ])
    ev_p = out_dir / 'posthoc_sf_sealed_test_eval.json'
    docs_p = out_dir / 'posthoc_sf_sealed_test_docs.npz'
    assert ev_p.exists() and docs_p.exists()
    ev = json.loads(ev_p.read_text())
    assert ev['split'] == 'sealed_test' and ev['step'] == 4 and ev['n_windows'] == 4 and np.isfinite(ev['ce'])
    assert np.load(docs_p)['ce'].shape == (4,)
    assert list(out_dir.glob('*.pt')) == []


def test_warm_shampoo_kl_one_sided_and_factored_v():
    """Verify 1-sided Coupled KL-Shampoo and Dense 2-sided Coupled KL-Shampoo + Factored-V sandwich."""
    torch.manual_seed(131)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    from torch._dynamo.utils import counters

    # 1. 1-sided Coupled KL-Shampoo (max_precond_dim=64 on 64x64, 64x128, 128x64)
    p_sq = torch.nn.Parameter(torch.randn(64, 64, device=dev))
    p_l = torch.nn.Parameter(torch.randn(64, 128, device=dev))
    p_r = torch.nn.Parameter(torch.randn(128, 64, device=dev))
    opt_1s = tfw.WarmShampoo(
        [p_sq, p_l, p_r], lr=2e-3, variant='kl', refresh_freq=3,
        max_precond_dim=64, compile_kernels=(dev.type == 'cuda'),
    )
    counters.clear()
    for _ in range(8):
        for p in (p_sq, p_l, p_r):
            p.grad = torch.randn_like(p) * 0.05
        opt_1s.step()
    assert sum(counters['graph_break'].values()) == 0
    for p in (p_sq, p_l, p_r):
        assert torch.isfinite(p).all()
    assert 'cl' in opt_1s.state[p_l] and 'cr' not in opt_1s.state[p_l]
    assert 'cr' in opt_1s.state[p_r] and 'cl' not in opt_1s.state[p_r]
    # Exact byte check: sum_p (2*m*n + 8*sq) + 12 bytes per group for (age, lr, bc2)
    actual_1s = sum(t.numel() * t.element_size() for s in opt_1s.state.values() for t in s.values() if isinstance(t, torch.Tensor))
    expected_1s = (
        (2 * 64 * 64 + 8 * (64 * 64 + 64 * 64))
        + (2 * 64 * 128 + 8 * (64 * 64))
        + (2 * 128 * 64 + 8 * (64 * 64))
        + 3 * 12
    )
    assert actual_1s == expected_1s

    # 2. Dense 2-sided Coupled KL-Shampoo + Factored-V sandwich
    q1 = torch.nn.Parameter(torch.randn(64, 96, device=dev))
    opt_fv = tfw.WarmShampoo(
        [q1], lr=2e-3, variant='kl', sandwich_mode='factored', refresh_freq=3,
        max_precond_dim=10000, compile_kernels=(dev.type == 'cuda'),
    )
    counters.clear()
    for _ in range(8):
        q1.grad = torch.randn_like(q1) * 0.05
        opt_fv.step()
    assert sum(counters['graph_break'].values()) == 0
    assert torch.isfinite(q1).all()
    s_fv = opt_fv.state[q1]
    assert 'vr' in s_fv and 'vc' in s_fv and s_fv['vr'].dtype == tfw.FP32
    actual_fv = sum(t.numel() * t.element_size() for t in s_fv.values() if isinstance(t, torch.Tensor))
    expected_fv = 2 * 64 * 96 + 4 * (64 + 96) + 8 * (64 * 64 + 96 * 96) + 12
    assert actual_fv == expected_fv
    # Verify trace balance holds after refresh (step 8 -> age=7 <= 15 refreshed!)
    tr_l_mean = float(s_fv['cl'].diagonal(dim1=-2, dim2=-1).sum() / 64.0)
    tr_r_mean = float(s_fv['cr'].diagonal(dim1=-2, dim2=-1).sum() / 96.0)
    assert abs(tr_l_mean - tr_r_mean) / max(tr_l_mean, tr_r_mean) < 1e-4


def test_new_cli_flags_nystrom_ritz_and_procrustes_pe5_fp32z1(tmp_path):
    """Verify --sf-sketch-transport nystrom, --sf-use-ritz, --soap-polar-mode pe5, and --no-soap-tf32-z1 end-to-end."""
    data_dir = tmp_path / 'data'
    out_dir = tmp_path / 'out'
    _make_fake_fineweb(data_dir)
    tfw.main([
        '--dim', '32', '--depth', '2', '--heads', '4', '--kv-heads', '2', '--ff-dim', '64',
        '--seq-len', '16', '--data-dir', str(data_dir), '--out-dir', str(out_dir),
        '--run-name', 'sf_nr', '--seed', '206', '--matrix-lr', '1e-3',
        '--optimizer', 'spikeflat_kl', '--sf-sandwich-mode', 'factored',
        '--sf-rank-cap', '8', '--sf-oversample', '4', '--sf-wide-rank-cap', '0',
        '--sf-sketch-transport', 'nystrom', '--sf-use-ritz',
        '--global-batch', '2', '--microbatch', '2', '--steps', '4',
        '--eval-every', '4', '--eval-windows', '4',
        '--no-save-ckpt', '--no-compile-opt', '--device', 'cpu',
    ])
    sf_sum = json.loads((out_dir / 'sf_nr_summary.json').read_text())
    assert sf_sum['sf_config']['sketch_transport'] == 'nystrom'
    assert sf_sum['sf_config']['use_ritz'] is True
    assert np.isfinite(sf_sum['final_dev_ce'])

    tfw.main([
        '--dim', '32', '--depth', '2', '--heads', '4', '--kv-heads', '2', '--ff-dim', '64',
        '--seq-len', '16', '--data-dir', str(data_dir), '--out-dir', str(out_dir),
        '--run-name', 'proc_pe5', '--seed', '206', '--matrix-lr', '1e-3',
        '--optimizer', 'turbosoap', '--soap-mode', 'two_sided', '--soap-max-precond-dim', '10000',
        '--soap-proc-freq', '2', '--soap-qr-freq', '4', '--soap-polar-mode', 'pe5', '--no-soap-tf32-z1',
        '--global-batch', '2', '--microbatch', '2', '--steps', '4',
        '--eval-every', '4', '--eval-windows', '4',
        '--no-save-ckpt', '--no-compile-opt', '--device', 'cpu',
    ])
    pr_sum = json.loads((out_dir / 'proc_pe5_summary.json').read_text())
    assert pr_sum['soap_config']['polar_mode'] == 'pe5'
    assert pr_sum['soap_config']['tf32_z1'] is False
    assert np.isfinite(pr_sum['final_dev_ce'])





