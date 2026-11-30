"""Lightweight, zero-interference LiveMonitor for TurboSOAP optimizers.

Supports ``ProcrustesSOAP``, ``CompiledSOAP``, and ``ResearchSOAP``.
Attaches via PyTorch ``register_step_pre_hook`` / ``register_step_post_hook`` (or explicit
``before_step`` / ``after_step`` calls outside timed optimizer regions) with guaranteed
bitwise training identity:
  - Saves/restores CPU & CUDA RNG states and ``allow_tf32`` flag on every hook call.
  - Read-only on model parameters, gradients, and optimizer states.
  - Uses 24-step deterministic symmetric Lanczos (zero RNG, <0.2% error on flat BF16
    Wigner spectra) for ``spec_gram`` and deterministic stride quantiles for ``step_p999``
    and ``v_contrast_95_05``.

Logs per-role and global metrics to ``monitor.jsonl`` and ``monitor.csv``:
  * Step metrics (every ``step_every`` calls + immediate post-refresh calls):
      ``update_rms``, ``rel_update_rms``, ``grad_norm``, ``clipped``, ``kappa``, ``snr``,
      ``step_p999``, ``v_median``, ``v_contrast_95_05``
  * Refresh-transition metrics (on sampled refresh calls):
      ``rC_before``, ``rC_after``, ``head_rC_before``, ``head_rC_after``,
      ``ht_leak_before``, ``ht_leak_after``, ``full_gram``, ``head_gram``, ``comp_gram``,
      ``overlap_gram``, ``spec_gram``, ``e_M``, ``head_motion``, ``tail_motion``,
      ``trace_ratio_LR``, ``neg_eig_frac_L/R``, ``neg_eig_mass_L/R``,
      ``proc_fallbacks_total``, ``qr_fallbacks_total``
"""
import csv
import json
import math
from pathlib import Path
import time

import torch

from bf16_soap import CompiledSOAP, STATE_KEYS


def _role_of(name: str, shape: tuple[int, ...]) -> str:
    for tag in ('to_qkv', 'to_out', 'w1w3', 'w2'):
        if tag in name:
            return tag
    return 'x'.join(str(d) for d in shape)


def _iter_matrix_views(matrix_opt):
    """Yield (group_idx, shape, unique_role, params_list, state_dict_or_list) without mutating state."""
    seen = {}

    def _uniq(role: str, gi: int) -> str:
        if role not in seen:
            seen[role] = 1
            return role
        seen[role] += 1
        return f'{role}_g{gi}'

    if isinstance(matrix_opt, CompiledSOAP) or getattr(matrix_opt, '_is_stacked_soap', False):
        for gi, group in enumerate(matrix_opt.param_groups):
            if group.get('precond_mode', 'two_sided') != 'two_sided':
                continue
            params = group['params']
            if not params or params[0].ndim != 2:
                continue
            names = group.get('param_names', [str(i) for i in range(len(params))])
            s = matrix_opt.state.get(params[0])
            role = _uniq(_role_of(names[0], tuple(params[0].shape)), gi)
            yield gi, tuple(params[0].shape), role, params, s
    else:
        by_role = {}
        for group in matrix_opt.param_groups:
            names = group.get('param_names', [str(i) for i in range(len(group['params']))])
            for name, p in zip(names, group['params']):
                if p.ndim != 2:
                    continue
                role = _role_of(name, tuple(p.shape))
                by_role.setdefault((tuple(p.shape), role), []).append((p, matrix_opt.state.get(p)))
        for gi, ((shape, role), items) in enumerate(by_role.items()):
            params = [p for p, _ in items]
            states = [s for _, s in items]
            yield gi, shape, _uniq(role, gi), params, states


def _stack_state(matrix_opt, state_obj):
    """Return stacked (m, v, cl, cr, ql, qr) views without mutating optimizer state."""
    if not state_obj:
        return None
    if isinstance(matrix_opt, CompiledSOAP) or getattr(matrix_opt, '_is_stacked_soap', False):
        if any(k not in state_obj for k in STATE_KEYS):
            return None
        return tuple(state_obj[k] for k in STATE_KEYS)
    if not state_obj[0] or 'exp_avg' not in state_obj[0]:
        return None
    if state_obj[0]['Q'][0] is None or state_obj[0]['Q'][1] is None:
        return None
    m = torch.stack([s['exp_avg'] for s in state_obj])
    v = torch.stack([s['exp_avg_sq'] for s in state_obj])
    cl = torch.stack([s['GG'][0] for s in state_obj])
    cr = torch.stack([s['GG'][1] for s in state_obj])
    ql = torch.stack([s['Q'][0] for s in state_obj])
    qr = torch.stack([s['Q'][1] for s in state_obj])
    return m, v, cl, cr, ql, qr


def _safe_head_k(n: int, panel_frac: float) -> int:
    lo = 8 if n >= 64 else 1
    return max(lo, min(n - 1, int(round(n * panel_frac)))) if n > 1 else 1


@torch.no_grad()
def _coord_offdiag_residual(c: torch.Tensor, q: torch.Tensor, k_head: int):
    """Mean full, head, and head-tail leakage relative off-diagonal residuals of B = Q^T C Q."""
    cf, qf = c.float(), q.float()
    b_mat = torch.bmm(torch.bmm(qf.transpose(-1, -2), cf), qf)
    denom = b_mat.norm(dim=(-2, -1)).clamp_min(1e-30)
    off = b_mat.clone()
    off.diagonal(dim1=-2, dim2=-1).zero_()
    full_r = float((off.norm(dim=(-2, -1)) / denom).mean())
    bh = b_mat[:, :k_head, :k_head]
    dh = bh.norm(dim=(-2, -1)).clamp_min(1e-30)
    oh = bh.clone()
    oh.diagonal(dim1=-2, dim2=-1).zero_()
    head_r = float((oh.norm(dim=(-2, -1)) / dh).mean())
    ht_norm = math.sqrt(2.0) * b_mat[:, :k_head, k_head:].norm(dim=(-2, -1))
    ht_leak = float((ht_norm / denom).mean())
    return full_r, head_r, ht_leak


@torch.no_grad()
def _gram_metrics(q: torch.Tensor, k_head: int):
    """Orthogonality metrics on (b, n, n) basis using 24-step deterministic symmetric Lanczos."""
    qf = q.float()
    b, n, _ = qf.shape
    diff = torch.bmm(qf.transpose(-1, -2), qf) - torch.eye(n, device=qf.device, dtype=torch.float32)
    full_g = float((diff.norm(dim=(-2, -1)) / math.sqrt(n)).max())
    head_g = float((diff[:, :k_head, :k_head].norm(dim=(-2, -1)) / math.sqrt(k_head)).max())
    nt = max(1, n - k_head)
    comp_g = float((diff[:, k_head:, k_head:].norm(dim=(-2, -1)) / math.sqrt(nt)).max())
    ov_g = float((diff[:, :k_head, k_head:].norm(dim=(-2, -1)) / math.sqrt(k_head)).max())

    m_steps = min(24, n)
    t_idx = torch.arange(n, device=qf.device, dtype=torch.float32)
    q_cur = (
        torch.sin(0.73 * t_idx + 0.3) + 0.5 * torch.cos(1.91 * t_idx + 1.1)
    ).view(1, n, 1).expand(b, n, 1).contiguous()
    q_cur = q_cur / q_cur.norm(dim=-2, keepdim=True).clamp_min(1e-30)
    q_prev = torch.zeros_like(q_cur)
    beta_prev = torch.zeros(b, 1, 1, device=qf.device, dtype=torch.float32)
    alphas, betas = [], []
    for step in range(m_steps):
        w = torch.bmm(diff, q_cur) - beta_prev * q_prev
        alpha = (q_cur * w).sum(dim=-2, keepdim=True)
        w = w - alpha * q_cur
        beta = w.norm(dim=-2, keepdim=True)
        alphas.append(alpha.squeeze(-1).squeeze(-1))
        if step < m_steps - 1:
            betas.append(beta.squeeze(-1).squeeze(-1))
        q_prev = q_cur
        q_cur = w / beta.clamp_min(1e-30)
        beta_prev = beta
    tridiag = torch.zeros(b, m_steps, m_steps, device=qf.device, dtype=torch.float32)
    idx_m = torch.arange(m_steps, device=qf.device)
    tridiag[:, idx_m, idx_m] = torch.stack(alphas, dim=-1)
    if m_steps > 1:
        b_vec = torch.stack(betas, dim=-1)
        idx_o = torch.arange(m_steps - 1, device=qf.device)
        tridiag[:, idx_o, idx_o + 1] = b_vec
        tridiag[:, idx_o + 1, idx_o] = b_vec
    eigs = torch.linalg.eigvalsh(tridiag)
    spec_g = float(eigs.abs().max())
    return dict(full_gram=full_g, head_gram=head_g, comp_gram=comp_g, overlap_gram=ov_g, spec_gram=spec_g)


@torch.no_grad()
def _subspace_motion(q_old: torch.Tensor, q_new: torch.Tensor, k_head: int):
    """Subspace shift sqrt(1 - ||Q_old^T Q_new||_F^2 / k) for head and tail blocks."""
    qo, qn = q_old.float(), q_new.float()
    _, n, _ = qo.shape
    ov_h = torch.bmm(qo[:, :, :k_head].transpose(-1, -2), qn[:, :, :k_head])
    h_dist = float((1.0 - ov_h.square().sum(dim=(-2, -1)) / k_head).clamp_min(0.0).sqrt().mean())
    nt = max(1, n - k_head)
    ov_t = torch.bmm(qo[:, :, k_head:].transpose(-1, -2), qn[:, :, k_head:])
    t_dist = float((1.0 - ov_t.square().sum(dim=(-2, -1)) / nt).clamp_min(0.0).sqrt().mean())
    return h_dist, t_dist


class SOAPLiveMonitor:
    """Zero-interference live diagnostic monitor for ProcrustesSOAP / CompiledSOAP / ResearchSOAP."""

    def __init__(
        self,
        matrix_opt,
        out_dir: Path | str | None = None,
        *,
        step_every: int = 50,
        refresh_calls: set[int] | None = None,
        post_refresh_calls: set[int] | None = None,
        neg_eig_every: int = 1000,
        panel_frac: float = 0.125,
        beta1: float | None = None,
        beta2: float | None = None,
        eps: float | None = None,
    ):
        self.matrix_opt = matrix_opt
        self.out_dir = Path(out_dir) if out_dir is not None else None
        self.step_every = step_every
        self.refresh_calls = refresh_calls
        self.post_refresh_calls = post_refresh_calls
        self.neg_eig_every = neg_eig_every
        self.panel_frac = panel_frac

        g0 = matrix_opt.param_groups[0] if getattr(matrix_opt, 'param_groups', None) else {}
        betas_g = g0.get('betas', (0.95, 0.95))
        self.beta1 = float(betas_g[0]) if beta1 is None else float(beta1)
        self.beta2 = float(betas_g[1]) if beta2 is None else float(beta2)
        self.eps = float(g0.get('eps', 1e-8)) if eps is None else float(eps)

        self.call = 0
        self.last_unclipped_norm = None
        self.last_hook_ms = 0.0
        self.total_hook_ms = 0.0
        self.records = []
        self._pre_cache = None
        self._handles = []
        self._csv_header_written = False

        if self.out_dir is not None:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            self._jsonl_path = self.out_dir / 'monitor.jsonl'
            self._csv_path = self.out_dir / 'monitor.csv'
        else:
            self._jsonl_path = None
            self._csv_path = None

    def attach_hooks(self):
        h1 = self.matrix_opt.register_step_pre_hook(lambda opt, args, kwargs: self.before_step())
        h2 = self.matrix_opt.register_step_post_hook(lambda opt, args, kwargs: self.after_step())
        self._handles.extend([h1, h2])
        return self

    def detach_hooks(self):
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def set_grad_clip_info(self, unclipped_norm: float):
        self.last_unclipped_norm = float(unclipped_norm)

    def _should_step_log(self, call: int) -> bool:
        age = call - 1
        if age <= 0:
            return False
        if self.post_refresh_calls is not None and call in self.post_refresh_calls:
            return True
        if call % self.step_every == 0:
            return True
        if age % 500 in (1, 11, 41):
            return True
        return False

    def _should_refresh_log(self, call: int) -> bool:
        age = call - 1
        if age <= 0:
            return False
        if self.refresh_calls is not None:
            return call in self.refresh_calls
        return age in (10, 40, 50, 100, 200, 500, 540, 1000, 1040, 2000, 2040, 5000, 5040, 7500, 9950, 9990)

    def _save_env(self):
        cpu_rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state() if torch.cuda.is_available() else None
        tf32 = torch.backends.cuda.matmul.allow_tf32 if torch.cuda.is_available() else False
        return cpu_rng, cuda_rng, tf32

    def _restore_env(self, saved):
        cpu_rng, cuda_rng, tf32 = saved
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = tf32
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state(cuda_rng)

    @torch.no_grad()
    def before_step(self):
        self.call += 1
        call = self.call
        do_step = self._should_step_log(call)
        do_ref = self._should_refresh_log(call)
        if not (do_step or do_ref):
            self._pre_cache = None
            self.last_hook_ms = 0.0
            return

        t0 = time.monotonic()
        env = self._save_env()
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = False
        try:
            cache = dict(call=call, do_step=do_step, do_ref=do_ref, roles={})
            for gi, shape, role, params, s_obj in _iter_matrix_views(self.matrix_opt):
                if any(p.grad is None for p in params):
                    continue
                stacked = _stack_state(self.matrix_opt, s_obj)
                if stacked is None:
                    continue
                m, v, cl, cr, ql, qr = stacked
                entry = {}
                if do_step:
                    p_stack = torch.stack(params).detach()
                    g_stack = torch.stack([p.grad for p in params]).detach()
                    entry['p_before'] = p_stack.clone()
                    entry['p_rms'] = float(p_stack.float().square().mean().sqrt())
                    entry['grad_norm'] = float(g_stack.float().norm())
                    gf = g_stack.float()
                    g_bar = torch.bmm(torch.bmm(ql.float().transpose(-1, -2), gf), qr.float())
                    mf = m.float()
                    num = float((g_bar * mf).sum())
                    den = float((g_bar.abs() * mf.abs()).sum().clamp_min(1e-30))
                    entry['kappa'] = num / den
                if do_ref:
                    b = ql.shape[0]
                    sel = sorted({0, b // 2, b - 1})
                    idx = torch.tensor(sel, device=ql.device, dtype=torch.long)
                    entry['sel'] = sel
                    entry['ql_old'] = ql.index_select(0, idx).float().clone()
                    entry['qr_old'] = qr.index_select(0, idx).float().clone()
                    g_sel = torch.stack([params[i].grad for i in sel]).float()
                    ql_s, qr_s = entry['ql_old'], entry['qr_old']
                    g_bar_s = torch.bmm(torch.bmm(ql_s.transpose(-1, -2), g_sel), qr_s)
                    m_pre = (self.beta1 * m.index_select(0, idx).float() + (1.0 - self.beta1) * g_bar_s).to(m.dtype).float()
                    entry['world_m_before'] = torch.bmm(torch.bmm(ql_s, m_pre), qr_s.transpose(-1, -2))
                    kl = _safe_head_k(ql.shape[-1], self.panel_frac)
                    kr = _safe_head_k(qr.shape[-1], self.panel_frac)
                    rc_l, hrc_l, htl_l = _coord_offdiag_residual(cl.index_select(0, idx), ql_s, kl)
                    rc_r, hrc_r, htl_r = _coord_offdiag_residual(cr.index_select(0, idx), qr_s, kr)
                    entry['rC_before'] = 0.5 * (rc_l + rc_r)
                    entry['head_rC_before'] = 0.5 * (hrc_l + hrc_r)
                    entry['ht_leak_before'] = 0.5 * (htl_l + htl_r)
                cache['roles'][role] = entry
            self._pre_cache = cache
        finally:
            self._restore_env(env)
            dt = (time.monotonic() - t0) * 1000.0
            self.last_hook_ms = dt
            self.total_hook_ms += dt

    @torch.no_grad()
    def after_step(self):
        cache = self._pre_cache
        self._pre_cache = None
        if cache is None:
            return

        t0 = time.monotonic()
        env = self._save_env()
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = False
        try:
            call = cache['call']
            age = call - 1
            do_step = cache['do_step']
            do_ref = cache['do_ref']
            event = getattr(self.matrix_opt, 'last_event', None)
            if event is None:
                freq = self.matrix_opt.param_groups[0].get('precondition_frequency', 50) if self.matrix_opt.param_groups else 50
                event = 'cold' if not age else ('qr' if age % freq == 0 else 'ordinary')

            do_neg_eig = do_ref and (age in (50, 500, 2000, 5000, 9950) or age % self.neg_eig_every == 0)

            role_rows = {}
            for gi, shape, role, params, s_obj in _iter_matrix_views(self.matrix_opt):
                if role not in cache['roles']:
                    continue
                pre = cache['roles'][role]
                stacked = _stack_state(self.matrix_opt, s_obj)
                if stacked is None:
                    continue
                m, v, cl, cr, ql, qr = stacked
                row = dict(shape=list(shape))

                if do_step:
                    p_after = torch.stack(params).detach()
                    delta = (p_after - pre['p_before']).float()
                    u_rms = float(delta.square().mean().sqrt())
                    row['update_rms'] = u_rms
                    row['rel_update_rms'] = u_rms / max(pre['p_rms'], 1e-12)
                    row['grad_norm'] = pre['grad_norm']
                    row['kappa'] = pre['kappa']

                    mf, vf = m.float(), v.float()
                    row['snr'] = float(mf.square().mean() / vf.mean().clamp_min(1e-30))
                    step_mag = (mf.abs() / (vf.sqrt() + self.eps)).reshape(-1)
                    stride = max(1, step_mag.numel() // 65536)
                    row['step_p999'] = float(torch.quantile(step_mag[::stride], 0.999))
                    v_sub = vf.reshape(-1)[::stride]
                    qs = torch.quantile(v_sub, torch.tensor([0.05, 0.50, 0.95], device=v_sub.device))
                    row['v_median'] = float(qs[1])
                    row['v_contrast_95_05'] = float(qs[2] / qs[0].clamp_min(1e-30))

                if do_ref:
                    sel = pre['sel']
                    idx = torch.tensor(sel, device=ql.device, dtype=torch.long)
                    ql_n = ql.index_select(0, idx)
                    qr_n = qr.index_select(0, idx)
                    cl_s = cl.index_select(0, idx)
                    cr_s = cr.index_select(0, idx)
                    kl = _safe_head_k(ql.shape[-1], self.panel_frac)
                    kr = _safe_head_k(qr.shape[-1], self.panel_frac)

                    rc_lb, hrc_lb, htl_lb = _coord_offdiag_residual(cl_s, pre['ql_old'], kl)
                    rc_rb, hrc_rb, htl_rb = _coord_offdiag_residual(cr_s, pre['qr_old'], kr)
                    rc_la, hrc_la, htl_la = _coord_offdiag_residual(cl_s, ql_n, kl)
                    rc_ra, hrc_ra, htl_ra = _coord_offdiag_residual(cr_s, qr_n, kr)
                    row['rC_before'] = 0.5 * (rc_lb + rc_rb)
                    row['rC_after'] = 0.5 * (rc_la + rc_ra)
                    row['head_rC_before'] = 0.5 * (hrc_lb + hrc_rb)
                    row['head_rC_after'] = 0.5 * (hrc_la + hrc_ra)
                    row['ht_leak_before'] = 0.5 * (htl_lb + htl_rb)
                    row['ht_leak_after'] = 0.5 * (htl_la + htl_ra)

                    gl = _gram_metrics(ql_n, kl)
                    gr = _gram_metrics(qr_n, kr)
                    for gk in gl:
                        row[gk] = max(gl[gk], gr[gk])

                    m_after = m.index_select(0, idx).float()
                    world_after = torch.bmm(torch.bmm(ql_n.float(), m_after), qr_n.float().transpose(-1, -2))
                    wb = pre['world_m_before']
                    row['e_M'] = float(((world_after - wb).norm(dim=(-2, -1)) / wb.norm(dim=(-2, -1)).clamp_min(1e-30)).mean())

                    hl, tl = _subspace_motion(pre['ql_old'], ql_n, kl)
                    hr, tr = _subspace_motion(pre['qr_old'], qr_n, kr)
                    row['head_motion'] = 0.5 * (hl + hr)
                    row['tail_motion'] = 0.5 * (tl + tr)

                    tr_l = cl_s.float().diagonal(dim1=-2, dim2=-1).sum(-1).mean()
                    tr_r = cr_s.float().diagonal(dim1=-2, dim2=-1).sum(-1).mean()
                    row['trace_ratio_LR'] = float(tr_l / tr_r.clamp_min(1e-30))

                    if do_neg_eig:
                        mid = len(sel) // 2
                        cl_m = 0.5 * (cl_s[mid].float() + cl_s[mid].float().T)
                        cr_m = 0.5 * (cr_s[mid].float() + cr_s[mid].float().T)
                        el = torch.linalg.eigvalsh(cl_m)
                        er = torch.linalg.eigvalsh(cr_m)
                        row['neg_eig_frac_L'] = float((el < 0).float().mean())
                        row['neg_eig_frac_R'] = float((er < 0).float().mean())
                        row['neg_eig_mass_L'] = float((-el).clamp_min(0.0).sum() / el.abs().sum().clamp_min(1e-30))
                        row['neg_eig_mass_R'] = float((-er).clamp_min(0.0).sum() / er.abs().sum().clamp_min(1e-30))

                role_rows[role] = row

            record = dict(
                call=call,
                age=age,
                event=event,
                clipped=(self.last_unclipped_norm > 1.0) if self.last_unclipped_norm is not None else None,
                unclipped_norm=self.last_unclipped_norm,
                roles=role_rows,
            )
            if hasattr(self.matrix_opt, 'proc_refresh_log') and self.matrix_opt.proc_refresh_log:
                record['proc_fallbacks_total'] = sum(r['fallbacks'] for r in self.matrix_opt.proc_refresh_log)
            if hasattr(self.matrix_opt, 'qr_refresh_log') and self.matrix_opt.qr_refresh_log:
                record['qr_fallbacks_total'] = sum(r['fallbacks'] for r in self.matrix_opt.qr_refresh_log)
            self.records.append(record)

            if self._jsonl_path is not None:
                with self._jsonl_path.open('a') as f:
                    f.write(json.dumps(record) + '\n')
                self._append_csv(record)
        finally:
            self._restore_env(env)
            dt = (time.monotonic() - t0) * 1000.0
            self.last_hook_ms += dt
            self.total_hook_ms += dt

    def _append_csv(self, record):
        cols = [
            'call', 'age', 'event', 'role', 'clipped', 'update_rms', 'rel_update_rms',
            'grad_norm', 'kappa', 'snr', 'step_p999', 'v_median', 'v_contrast_95_05',
            'rC_before', 'rC_after', 'head_rC_after', 'ht_leak_after', 'full_gram', 'head_gram',
            'comp_gram', 'overlap_gram', 'spec_gram', 'e_M', 'head_motion', 'tail_motion',
            'trace_ratio_LR', 'neg_eig_frac_L', 'neg_eig_frac_R', 'neg_eig_mass_L', 'neg_eig_mass_R',
        ]
        write_header = not self._csv_header_written and not self._csv_path.exists()
        with self._csv_path.open('a', newline='') as f:
            w = csv.DictWriter(f, fieldnames=cols)
            if write_header:
                w.writeheader()
                self._csv_header_written = True
            for role, r in record['roles'].items():
                flat = {c: r.get(c, '') for c in cols}
                flat['call'] = record['call']
                flat['age'] = record['age']
                flat['event'] = record['event']
                flat['role'] = role
                flat['clipped'] = record['clipped']
                w.writerow(flat)
