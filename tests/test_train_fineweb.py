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
