"""Lightweight, zero-interference LiveMonitor for TurboSOAP optimizers.

Attaches via PyTorch register_step_pre_hook / register_step_post_hook (or explicit
before_step / after_step calls outside timed optimizer regions) with guaranteed
bitwise training identity:
  - Saves/restores CPU & CUDA RNG states and allow_tf32 flag on every hook call.
  - Read-only on model parameters, gradients, and optimizer states.
  - Zero extra backward passes; reductions run only on scheduled monitor calls.

Logs per-role (to_qkv, to_out, w1w3, w2) and global metrics to monitor.jsonl and monitor.csv:
  * Step metrics (every monitor_every steps + immediate post-refresh steps):
      update_rms, rel_update_rms, grad_norm, clipped, snr, step_p999, v_contrast, kappa
  * Refresh-transition metrics (on sampled refresh calls):
      rC_before, rC_after, head_rC_after, full_gram, head_gram, comp_gram, overlap_gram,
      spec_gram, e_M, head_motion, tail_motion, trace_ratio, neg_eig_frac, proc_fallbacks
"""
import csv
import json
import math
from pathlib import Path
import time
import torch

from bf16_soap import CompiledSOAP, STATE_KEYS


def _role_of(name: str, shape: tuple[int, int]) -> str:
    for tag in ('to_qkv', 'to_out', 'w1w3', 'w2'):
        if tag in name:
            return tag
    return f'{shape[0]}x{shape[1]}'


def _iter_matrix_views(matrix_opt):
    """Yield (group_idx, shape, role, params_tuple, state_dict_or_list) without mutating state."""
    if isinstance(matrix_opt, CompiledSOAP):
        for gi, group in enumerate(matrix_opt.param_groups):
            params = group['params']
            names = group.get('param_names', [str(i) for i in range(len(params))])
            s = matrix_opt.state.get(params[0])
            role = _role_of(names[0], tuple(params[0].shape))
            yield gi, tuple(params[0].shape), role, params, s
    else:
        # ResearchSOAP / per-parameter dict: group by shape for clean role aggregation
        by_role = {}
        for group in matrix_opt.param_groups:
            names = group.get('param_names', [str(i) for i in range(len(group['params']))])
            for name, p in zip(names, group['params']):
                role = _role_of(name, tuple(p.shape))
                by_role.setdefault((tuple(p.shape), role), []).append((p, matrix_opt.state.get(p)))
        for gi, ((shape, role), items) in enumerate(by_role.items()):
            params = [p for p, _ in items]
            states = [s for _, s in items]
            yield gi, shape, role, params, states


def _stack_state(matrix_opt, state_obj):
    """Return stacked (m, v, cl, cr, ql, qr) views without mutating optimizer state."""
    if not state_obj:
        return None
    if isinstance(matrix_opt, CompiledSOAP):
        if 'm' not in state_obj:
            return None
        return tuple(state_obj[k] for k in STATE_KEYS)
    # ResearchSOAP list of per-param states
    if not state_obj[0] or 'exp_avg' not in state_obj[0]:
        return None
    m = torch.stack([s['exp_avg'] for s in state_obj])
    v = torch.stack([s['exp_avg_sq'] for s in state_obj])
    cl = torch.stack([s['GG'][0] for s in state_obj])
    cr = torch.stack([s['GG'][1] for s in state_obj])
    ql = torch.stack([s['Q'][0] for s in state_obj])
    qr = torch.stack([s['Q'][1] for s in state_obj])
    return m, v, cl, cr, ql, qr


@torch.no_grad()
def _coord_offdiag_residual(c: torch.Tensor, q: torch.Tensor, k_head: int):
    """Mean full & head relative off-diagonal residual ||offdiag(Q^T C Q)||_F / ||Q^T C Q||_F."""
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
    return full_r, head_r


@torch.no_grad()
def _gram_metrics(q: torch.Tensor, k_head: int):
    """Orthogonality metrics on (b, n, n) basis: full, head, comp, overlap, and spectral norm."""
    qf = q.float()
    b, n, _ = qf.shape
    diff = torch.bmm(qf.transpose(-1, -2), qf) - torch.eye(n, device=qf.device, dtype=torch.float32)
    full_g = float((diff.norm(dim=(-2, -1)) / math.sqrt(n)).max())
    head_g = float((diff[:, :k_head, :k_head].norm(dim=(-2, -1)) / math.sqrt(k_head)).max())
    comp_g = float((diff[:, k_head:, k_head:].norm(dim=(-2, -1)) / math.sqrt(n - k_head)).max())
    ov_g = float((diff[:, :k_head, k_head:].norm(dim=(-2, -1)) / math.sqrt(k_head)).max())
    # Deterministic power iteration seed (no RNG consumption!)
    v = torch.linspace(1.0, 2.0, n, device=qf.device, dtype=torch.float32).view(1, n, 1).expand(b, n, 1).contiguous()
    v = v / v.norm(dim=-2, keepdim=True).clamp_min(1e-30)
    for _ in range(8):
        v = torch.bmm(diff, v)
        v = v / v.norm(dim=-2, keepdim=True).clamp_min(1e-30)
    spec_g = float(torch.bmm(diff, v).norm(dim=-2).max())
    return dict(full_gram=full_g, head_gram=head_g, comp_gram=comp_g, overlap_gram=ov_g, spec_gram=spec_g)


@torch.no_grad()
def _subspace_motion(q_old: torch.Tensor, q_new: torch.Tensor, k_head: int):
    """Subspace shift sqrt(1 - ||Q_old_1^T Q_new_1||_F^2 / k) for head and tail."""
    qo, qn = q_old.float(), q_new.float()
    b, n, _ = qo.shape
    ov_h = torch.bmm(qo[:, :, :k_head].transpose(-1, -2), qn[:, :, :k_head])
    h_dist = float((1.0 - ov_h.square().sum(dim=(-2, -1)) / k_head).clamp_min(0.0).sqrt().mean())
    nt = n - k_head
    ov_t = torch.bmm(qo[:, :, k_head:].transpose(-1, -2), qn[:, :, k_head:])
    t_dist = float((1.0 - ov_t.square().sum(dim=(-2, -1)) / nt).clamp_min(0.0).sqrt().mean())
    return h_dist, t_dist


class SOAPLiveMonitor:
    """Zero-interference live diagnostic monitor for CompiledSOAP / ExperimentalSOAP / ResearchSOAP."""

    def __init__(
        self,
        matrix_opt,
        out_dir: Path | None = None,
        *,
        step_every: int = 50,
        refresh_calls: set[int] | None = None,
        post_refresh_calls: set[int] | None = None,
        neg_eig_every: int = 1000,
        panel_frac: float = 0.125,
        beta1: float = 0.95,
        beta2: float = 0.95,
        eps: float = 1e-8,
    ):
        self.matrix_opt = matrix_opt
        self.out_dir = Path(out_dir) if out_dir is not None else None
        self.step_every = step_every
        self.refresh_calls = refresh_calls
        self.post_refresh_calls = post_refresh_calls
        self.neg_eig_every = neg_eig_every
        self.panel_frac = panel_frac
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps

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
        """Attach via standard PyTorch register_step_pre_hook / register_step_post_hook."""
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
        # Always capture the immediate post-refresh step right after every 500th refresh
        if age % 500 == 1 or age % 500 == 11 or age % 500 == 41:
            return True
        return False

    def _should_refresh_log(self, call: int) -> bool:
        age = call - 1
        if age <= 0:
            return False
        if self.refresh_calls is not None:
            return call in self.refresh_calls
        # Default: log QR50 & 4th-procrustes phase (age % 50 == 40) periodically
        if age in (10, 40, 50, 100, 200, 500, 540, 1000, 1040, 2000, 2040, 5000, 5040, 7500, 9950, 9990):
            return True
        return False

    def _save_env(self):
        cpu_rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state() if torch.cuda.is_available() else None
        tf32 = torch.backends.cuda.matmul.allow_tf32
        return cpu_rng, cuda_rng, tf32

    def _restore_env(self, saved):
        cpu_rng, cuda_rng, tf32 = saved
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
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            cache = dict(call=call, do_step=do_step, do_ref=do_ref, roles={})
            for gi, shape, role, params, s_obj in _iter_matrix_views(self.matrix_opt):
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
                    # Eigenbasis coherence kappa = <g_bar, m_prev> / <|g_bar|, |m_prev|>
                    # Use representative slice [:3] if large, or full batch (cheap BF16/FP32 bmm)
                    gf = g_stack.float()
                    g_bar = torch.bmm(torch.bmm(ql.float().transpose(-1, -2), gf), qr.float())
                    mf = m.float()
                    num = float((g_bar * mf).sum())
                    den = float((g_bar.abs() * mf.abs()).sum().clamp_min(1e-30))
                    entry['kappa'] = num / den
                if do_ref:
                    # Sample up to 3 layers (first, middle, last) to keep refresh hook super fast!
                    b = ql.shape[0]
                    sel = sorted({0, b // 2, b - 1})
                    idx = torch.tensor(sel, device=ql.device, dtype=torch.long)
                    entry['sel'] = sel
                    entry['ql_old'] = ql.index_select(0, idx).float().clone()
                    entry['qr_old'] = qr.index_select(0, idx).float().clone()
                    # Pre-transport world momentum (after ordinary M update on this step)
                    g_sel = torch.stack([params[i].grad for i in sel]).float()
                    ql_s = entry['ql_old']
                    qr_s = entry['qr_old']
                    g_bar_s = torch.bmm(torch.bmm(ql_s.transpose(-1, -2), g_sel), qr_s)
                    m_pre = (self.beta1 * m.index_select(0, idx).float() + (1.0 - self.beta1) * g_bar_s).to(m.dtype).float()
                    entry['world_m_before'] = torch.bmm(torch.bmm(ql_s, m_pre), qr_s.transpose(-1, -2))
                    # Pre-refresh r_C on current C (will also check against updated C post-step)
                    kl = max(8, int(round(ql.shape[-1] * self.panel_frac)))
                    kr = max(8, int(round(qr.shape[-1] * self.panel_frac)))
                    rc_l, hrc_l = _coord_offdiag_residual(cl.index_select(0, idx), ql_s, kl)
                    rc_r, hrc_r = _coord_offdiag_residual(cr.index_select(0, idx), qr_s, kr)
                    entry['rC_before'] = 0.5 * (rc_l + rc_r)
                    entry['head_rC_before'] = 0.5 * (hrc_l + hrc_r)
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
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            call = cache['call']
            age = call - 1
            do_step = cache['do_step']
            do_ref = cache['do_ref']
            event = getattr(self.matrix_opt, 'last_event', None)
            if event is None:
                event = 'cold' if not age else ('qr' if age % 50 == 0 else 'ordinary')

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

                    mf = m.float()
                    vf = v.float()
                    row['snr'] = float(mf.square().mean() / vf.mean().clamp_min(1e-30))
                    # Sample flat subset for fast quantiles (deterministic stride, zero RNG!)
                    step_mag = (mf.abs() / (vf.sqrt() + self.eps)).reshape(-1)
                    stride = max(1, step_mag.numel() // 65536)
                    sm_sub = step_mag[::stride]
                    row['step_p999'] = float(torch.quantile(sm_sub, 0.999))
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
                    kl = max(8, int(round(ql.shape[-1] * self.panel_frac)))
                    kr = max(8, int(round(qr.shape[-1] * self.panel_frac)))

                    # Re-evaluate rC_before on post-step updated C for exact same-C comparison
                    rc_lb, hrc_lb = _coord_offdiag_residual(cl_s, pre['ql_old'], kl)
                    rc_rb, hrc_rb = _coord_offdiag_residual(cr_s, pre['qr_old'], kr)
                    rc_la, hrc_la = _coord_offdiag_residual(cl_s, ql_n, kl)
                    rc_ra, hrc_ra = _coord_offdiag_residual(cr_s, qr_n, kr)
                    row['rC_before'] = 0.5 * (rc_lb + rc_rb)
                    row['rC_after'] = 0.5 * (rc_la + rc_ra)
                    row['head_rC_before'] = 0.5 * (hrc_lb + hrc_rb)
                    row['head_rC_after'] = 0.5 * (hrc_la + hrc_ra)

                    gl = _gram_metrics(ql_n, kl)
                    gr = _gram_metrics(qr_n, kr)
                    for gk in gl:
                        row[gk] = max(gl[gk], gr[gk])

                    # World momentum transport error e_M
                    m_after = m.index_select(0, idx).float()
                    world_after = torch.bmm(torch.bmm(ql_n.float(), m_after), qr_n.float().transpose(-1, -2))
                    wb = pre['world_m_before']
                    row['e_M'] = float(((world_after - wb).norm(dim=(-2, -1)) / wb.norm(dim=(-2, -1)).clamp_min(1e-30)).mean())

                    # Subspace motion
                    hl, tl = _subspace_motion(pre['ql_old'], ql_n, kl)
                    hr, tr = _subspace_motion(pre['qr_old'], qr_n, kr)
                    row['head_motion'] = 0.5 * (hl + hr)
                    row['tail_motion'] = 0.5 * (tl + tr)

                    # Trace ratio (gauge monitor for SOAP / KL-SOAP)
                    tr_l = cl_s.float().diagonal(dim1=-2, dim2=-1).sum(-1).mean()
                    tr_r = cr_s.float().diagonal(dim1=-2, dim2=-1).sum(-1).mean()
                    row['trace_ratio_LR'] = float(tr_l / tr_r.clamp_min(1e-30))

                    if do_neg_eig:
                        # Single middle-depth factor eigvalsh for negative-eigenvalue health
                        mid = len(sel) // 2
                        cl_m = 0.5 * (cl_s[mid].float() + cl_s[mid].float().T)
                        cr_m = 0.5 * (cr_s[mid].float() + cr_s[mid].float().T)
                        el = torch.linalg.eigvalsh(cl_m)
                        er = torch.linalg.eigvalsh(cr_m)
                        row['neg_eig_frac_L'] = float((el < 0).float().mean())
                        row['neg_eig_frac_R'] = float((er < 0).float().mean())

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
            'rC_before', 'rC_after', 'head_rC_after', 'full_gram', 'head_gram',
            'comp_gram', 'overlap_gram', 'spec_gram', 'e_M', 'head_motion', 'tail_motion',
            'trace_ratio_LR', 'neg_eig_frac_L', 'neg_eig_frac_R',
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
