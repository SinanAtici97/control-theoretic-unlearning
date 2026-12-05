"""PID-type, signed-actuation and feedback-optimization unlearning controllers, plus the LV-inspired reference.

Gated PID algorithm (reference controller):
  input: theta0, D_f, D_r, monitoring splits M_f, M_r, targets (T_f, T_r)
  for k = 1..K:
      a_f, a_r <- Acc(theta, M_f), Acc(theta, M_r)    # no augmentation, eval mode
      e_f = a_f - T_f ;  e_r = T_r - a_r
      u_f = PID_f(e_f) ; u_r = PID_r(e_r)             # output and integral clipped to +-L
      every T_adapt iterations: adapt K_P,f and K_P,r (mean of last 3 measurements)
      every T_fisher iterations: refresh the Fisher masks
      if e_f > delta:                                  # forget target not yet reached
          b_f = clip(1 + 0.5*max(0,e_f) + 0.6*max(0,u_f)/L_f, 0.2, 1.8)
          g = grad[-b_f * CE(theta; B_f)] -> scope mask -> Fisher forget mask -> clip -> SGD
          if e_r > eps: retain step (w_r * 0.7)
      else:
          retain step (w_r)
      retain step: w_r = clip(1 + 4*u_r, 3, 10); g = grad[w_r * CE(theta; B_r)] -> Fisher retain scaling -> clip -> SGD
      if a_f > 0.80 and a_r < 0.60 and k > 40: restart (reload the checkpoint with the lowest tracking cost J, reset PID)
  output: the final iterate theta_K

Notes:
  * The Fisher forget mask is applied in the forget step.
  * Measurements use the fixed monitoring split at every iteration.
  * The Lyapunov-like function V(k) is only monitored and logged; it never drives the control action.

Signed actuation (Section 3.3.3):
  controller='signed_pid'       : b = clip(Kp*e_f + Ki*I + Kd*de_f, +-b_max); no gate or dead band.
                                  b>0: gradient ascent on forget data (forgetting);
                                  b<0: gradient descent over the same parameter scope (relearning).
                                  Anti-windup by conditional integration; no gain adaptation.
  controller='signed_bang_bang' : b = b_max*sign(e_f) (same amplitude, no PID law)
  The signed proportional controller is signed_pid with Ki_f = Kd_f = 0.
  signed_retain_mode='constraint': retain step only while a_r < T_r (T_r is a lower bound);
                                  'always' runs a retain step at every iteration, which conflicts with the
                                  forget channel in the subset scenario (forget-class samples in the retain set).

Ablation flags:
  controller='bang_bang'   : on/off gate only (forget if e_f > delta), constant b_f = bang_amp (1.0 or 1.8), w_r=3
  fisher_forget_mask=False : no Fisher mask in the forget step
  controller='open_loop'   : no feedback; constant b_f=1 forget step plus constant w_r=3 retain step per iteration
  use_fisher=False         : Fisher masks disabled
  adaptive_gains=False     : constant K_P
  layer_targeting=False    : forget/retain steps update all head parameters
"""
import copy
import math
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from .model_ops import (FisherMasks, head_forward, head_state, load_head_state, logits_of, monitor,
                        param_groups, params_finite, safe_step, set_update_mode, trainable_params)


def lr_defaults(T_f: float) -> Dict[str, float]:
    """Default group learning rates (Section 3.3.2): forget-adapter and forget-logit rates are scaled by
    s = clip(0.25/T_f, 0.5, 2); retain-side rates (retain adapters, shared layers) do not depend on T_f."""
    s = max(0.5, min(2.0, 0.25 / max(T_f, 0.05)))
    return dict(lr_adapter=0.010 * s, lr_logit=0.008 * s, lr_shared=0.0008, lr_retain=0.004)


# --- PID ---

@dataclass
class PIDConfig:
    Kp_f: float = 1.80
    Ki_f: float = 0.30
    Kd_f: float = 0.50
    L_f: float = 3.0
    Kp_r: float = 3.00
    Ki_r: float = 0.50
    Kd_r: float = 0.30
    L_r: float = 5.0
    lr_adapter: Optional[float] = None
    lr_logit: Optional[float] = None
    lr_shared: Optional[float] = None
    lr_retain: Optional[float] = None
    lr_scale: float = 1.0                # scales all group learning rates
    controller: str = 'pid'              # 'pid' | 'open_loop' | 'bang_bang'
    fisher_forget_mask: bool = True      # False: retain mask only
    bang_amp: float = 1.0                # bang-bang forget amplitude (1.8 = PID boost saturation value)
    # -- signed actuation --
    b_max: float = 1.8                   # bound on |b|; b<0 means relearning on forget data
    signed_retain_w_min: float = 1.0     # lower bound of the retain weight in signed mode
    signed_retain_mode: str = 'always'   # 'always': retain step every iteration (w_r >= w_min)
                                         # 'constraint': retain step only while T_r is violated
                                         #   (T_r is a lower bound; the retain actuator is off when satisfied)
    adaptive_gains: bool = True
    use_fisher: bool = True
    layer_targeting: bool = True
    deadband: float = 0.02               # δ
    retain_trigger: float = 0.04         # ε
    adapt_every: int = 5                 # T_adapt
    fisher_every: int = 15               # T_fisher
    grad_clip: float = 1.5
    restart: bool = True
    max_restarts: int = 6
    freeze_head_bn: bool = True
    log_report_every: int = 10           # trajectory logging period on the report split

    def resolved(self, T_f):
        c = copy.deepcopy(self)
        for k, v in lr_defaults(T_f).items():
            if getattr(c, k) is None:
                setattr(c, k, v)
        for k in ('lr_adapter', 'lr_logit', 'lr_shared', 'lr_retain'):
            setattr(c, k, getattr(c, k) * c.lr_scale)
        c.lr_scale = 1.0
        return c


@dataclass
class PIDConfigR2(PIDConfig):
    """Extra fields for sign-restricted and feedback-optimization variants.

    controller: 'signed_p_pos' | 'dual_ascent' | 'adaptive_lr', or any base value.
    """
    alpha_f: float = 0.3                 # dual_ascent: step size of lambda_f
    gamma_f: float = 0.3                 # adaptive_lr: exponential update rate of m(k)
    m_min: float = 0.1                   # adaptive_lr: lower bound of m(k)
    m_max: float = 10.0                  # adaptive_lr: upper bound of m(k)
    retain_err: str = 'agg'              # 'agg': e_r = T_r − a_r ; 'classwise': e_r = max_c (T_r − a_{r,c})


R2_CONTROLLERS = ('signed_p_pos', 'dual_ascent', 'adaptive_lr')


@dataclass
class PIDConfigR3(PIDConfigR2):
    """Extra fields for the feedback-optimization schemes (Section 4.9); all off by default.

    controller: 'signed_dual' | 'pi_lag' | 'pi_lag_pos' | 'rprop'.
      signed_dual : b = lambda, lambda+ = clip(lambda + alpha_f*e_f, -b_max, b_max), lambda(0) = 0
      pi_lag      : b = signed PI (Kp_f, Ki_f, Kd_f=0; conditional integration), +-b_max
      pi_lag_pos  : lambda >= 0: I = max(0, I+e_f), lambda = clip(Kp*e_f + Ki*I, 0, b_max); no step when b=0
      rprop       : b = b_max*sign(e_f) (no step if e_f=0); forget LR multiplier nu is multiplied by
                    rprop_up if the sign of e_f equals the last nonzero sign, else by rprop_down,
                    clipped to [m_min, m_max]; nu(0) = rprop_nu0
    f_momentum_reset: if the sign of b differs from the previous nonzero sign, the forget optimizer
      state (momentum) is cleared (opt_f.state.clear()). Usable with all signed laws.
    """
    f_momentum_reset: bool = False
    rprop_up: float = 1.2
    rprop_down: float = 0.5
    rprop_nu0: float = 1.0


R3_CONTROLLERS = ('signed_dual', 'pi_lag', 'pi_lag_pos', 'rprop')


def monitor_classwise(model, ctx):
    """Like monitor(), plus per-class accuracy on the monitoring retain split.

    Returns: a_f, a_r, class list, per-class accuracies.
    """
    with torch.no_grad():
        if not hasattr(ctx, '_mon'):
            ctx._mon = (ctx.feats('monitor_forget'), ctx.feats('monitor_retain'))
        (ff, fy), (rf, ry) = ctx._mon
        lf, lr = logits_of(model, ff), logits_of(model, rf)
        a_f = float((lf.argmax(1) == fy).float().mean()) if len(fy) else float('nan')
        pr = lr.argmax(1)
        a_r = float((pr == ry).float().mean()) if len(ry) else float('nan')
        classes = sorted(int(c) for c in ry.unique().tolist())
        a_c = [float((pr[ry == c] == c).float().mean()) for c in classes]
    return a_f, a_r, classes, a_c


class _PID:
    def __init__(self, Kp, Ki, Kd, L):
        self.Kp0, self.Kp, self.Ki, self.Kd, self.L = Kp, Kp, Ki, Kd, L
        self.reset()

    def reset(self):
        self.I, self.prev = 0.0, None

    def __call__(self, e):
        self.I = max(-self.L, min(self.L, self.I + e))
        d = 0.0 if self.prev is None else e - self.prev
        self.prev = e
        return max(-self.L, min(self.L, self.Kp * e + self.Ki * self.I + self.Kd * d))


class _SignedPID:
    """u = Kp*e + Ki*I + Kd*de, output clipped to +-b_max.

    Anti-windup by conditional integration: the integral does not accumulate while the
    output is saturated and the error has the same sign.
    """

    def __init__(self, Kp, Ki, Kd, b_max):
        self.Kp, self.Ki, self.Kd, self.b_max = Kp, Ki, Kd, b_max
        self.I, self.prev, self.sat = 0.0, None, 0

    def __call__(self, e):
        if not (self.sat != 0 and np.sign(e) == self.sat):
            self.I += e
        d = 0.0 if self.prev is None else e - self.prev
        self.prev = e
        u = self.Kp * e + self.Ki * self.I + self.Kd * d
        self.sat = 1 if u > self.b_max else (-1 if u < -self.b_max else 0)
        return max(-self.b_max, min(self.b_max, u))


class _SignedPIDPos:
    """Non-negative PI-Lagrangian: I = max(0, I + e); lambda = clip(Kp*e + Ki*I, 0, b_max).

    The integrator is projected onto the non-negative reals (no lower windup);
    conditional integration at the upper saturation.
    """

    def __init__(self, Kp, Ki, Kd, b_max):
        self.Kp, self.Ki, self.Kd, self.b_max = Kp, Ki, Kd, b_max
        self.I, self.prev, self.sat = 0.0, None, 0

    def __call__(self, e):
        if not (self.sat > 0 and e > 0):
            self.I = max(0.0, self.I + e)
        self.prev = e
        u = self.Kp * e + self.Ki * self.I
        self.sat = 1 if u > self.b_max else 0
        return max(0.0, min(self.b_max, u))


def make_spid(c):
    cls = _SignedPIDPos if getattr(c, 'controller', '') == 'pi_lag_pos' else _SignedPID
    return cls(c.Kp_f, c.Ki_f, c.Kd_f, c.b_max)


class PIDUnlearner:
    def __init__(self, model, ctx, T_f: float, T_r: float, cfg: PIDConfig):
        self.model, self.ctx, self.T_f, self.T_r = model, ctx, T_f, T_r
        self.cfg = cfg.resolved(T_f)
        c = self.cfg
        g = param_groups(model, ctx.fcls)
        self.g = g
        if c.layer_targeting:
            f_groups = [(g['forget_adapter'], c.lr_adapter), (g['logit'], c.lr_logit)]
            r_groups = [(g['retain_adapters'], c.lr_retain), (g['shared'], c.lr_shared)]
        else:
            allg = [(g['forget_adapter'], c.lr_adapter), (g['logit'], c.lr_logit),
                    (g['retain_adapters'], c.lr_retain), (g['shared'], c.lr_shared)]
            f_groups = r_groups = allg
        self.f_params = [p for ps, _ in f_groups for p in ps]
        self.r_params = [p for ps, _ in r_groups for p in ps]
        mk = lambda groups: optim.SGD([{'params': ps, 'lr': lr} for ps, lr in groups if ps],
                                      momentum=0.9, nesterov=True)
        self._mk = lambda: (mk(f_groups), mk(r_groups))
        self.opt_f, self.opt_r = self._mk()
        self.pid_f = _PID(c.Kp_f, c.Ki_f, c.Kd_f, c.L_f)
        self.pid_r = _PID(c.Kp_r, c.Ki_r, c.Kd_r, c.L_r)
        self.spid_f = make_spid(c)
        self.fisher = FisherMasks(model, ctx, update_every=c.fisher_every) if c.use_fisher else None
        self.ce = nn.CrossEntropyLoss()
        self.all_params = trainable_params(model)
        self.skipped = 0          # steps skipped because of non-finite gradients
        self._cw = getattr(c, 'retain_err', 'agg') == 'classwise'
        self._a_rc, self._rc_classes, self._e_r_cw = None, None, 0.0
        self._f_base_lrs = [g['lr'] for g in self.opt_f.param_groups]
        self._m0 = float(np.clip(getattr(c, 'rprop_nu0', 1.0), c.m_min, c.m_max)) if getattr(
            c, 'controller', '') == 'rprop' else 1.0
        self.lam_f, self.m_lr = 0.0, self._m0  # dual_ascent lambda_f ; adaptive_lr m ; rprop nu
        self._mr = bool(getattr(c, 'f_momentum_reset', False))   # forget momentum reset (PIDConfigR3 only)
        self._last_b_sign, self.mom_resets = 0, 0                # sign of previous nonzero b ; number of resets
        self._rprop_prev = 0                                      # rprop: sign of previous nonzero e_f

    def _monitor(self):
        """Monitoring measurement; in classwise mode also computes per-class retain accuracies and e_r."""
        if not self._cw:
            return monitor(self.model, self.ctx)
        a_f, a_r, classes, a_c = monitor_classwise(self.model, self.ctx)
        self._rc_classes, self._a_rc = classes, a_c
        self._e_r_cw = max(self.T_r - x for x in a_c) if a_c else self.T_r - a_r
        return a_f, a_r

    def _set_f_lr_mult(self, m):
        for g_, base in zip(self.opt_f.param_groups, self._f_base_lrs):
            g_['lr'] = base * m

    # -- steps --
    def _zero_out_of_scope(self, scope):
        ids = {id(p) for p in scope}
        for p in self.all_params:
            if id(p) not in ids:
                p.grad = None

    def forget_step(self, b_f: float) -> float:
        if self._mr:
            sg = 1 if b_f > 0 else -1
            if self._last_b_sign != 0 and sg != self._last_b_sign:
                self.opt_f.state.clear()          # clear the Nesterov buffer before reversing direction
                self.mom_resets += 1
            self._last_b_sign = sg
        set_update_mode(self.model, self.cfg.freeze_head_bn)
        x, y = self.ctx.forget_src.next()
        self.model.zero_grad(set_to_none=True)
        loss = self.ce(head_forward(self.model, x), y)
        (-b_f * loss).backward()
        self._zero_out_of_scope(self.f_params)
        if self.cfg.layer_targeting:          # logit layer: only the forget-class row
            for p in self.g['logit']:
                if p.grad is not None:
                    m = torch.zeros_like(p.grad)
                    m[self.ctx.fcls] = 1.0
                    p.grad.mul_(m)
        if self.fisher and self.cfg.fisher_forget_mask:
            self.fisher.apply_forget()
        if not safe_step(self.opt_f, self.f_params, self.cfg.grad_clip):
            self.skipped += 1
        return loss.item()

    def retain_step(self, w_r: float) -> float:
        set_update_mode(self.model, self.cfg.freeze_head_bn)
        x, y = self.ctx.retain_src.next()
        self.model.zero_grad(set_to_none=True)
        loss = self.ce(head_forward(self.model, x), y)
        (w_r * loss).backward()
        self._zero_out_of_scope(self.r_params)
        if self.fisher:
            self.fisher.apply_retain()
        if not safe_step(self.opt_r, self.r_params, self.cfg.grad_clip):
            self.skipped += 1
        return loss.item()

    # -- main loop --
    def run(self, max_iter: int, report_fn=None, verbose=False) -> Dict:
        c = self.cfg
        hist = {k: [] for k in ('iter', 'a_f', 'a_r', 'u_f', 'u_r', 'Kp_f', 'Kp_r', 'b_f', 'w_r',
                                'forget_step', 'retain_step', 'relearn_step', 'I_f', 'V')}
        rep_hist = []
        original = head_state(self.model)
        best_feasible, best_J = None, math.inf
        restarts = 0

        r3c = c.controller in R3_CONTROLLERS
        r2c = c.controller in R2_CONTROLLERS or r3c
        if r2c:
            hist['lambda_f'], hist['lr_mult'] = [], []       # only for the feedback-optimization variants
        if r3c or self._mr:
            hist['mom_resets'] = []                          # cumulative number of momentum resets
        if self._cw:
            hist['a_rc'], hist['e_r'] = [], []               # per-class retain accuracies, e_r used
        a_f, a_r = self._monitor()
        hist['iter'].append(0); hist['a_f'].append(a_f); hist['a_r'].append(a_r)
        for k_ in ('u_f', 'u_r', 'b_f', 'w_r', 'forget_step', 'retain_step', 'relearn_step', 'I_f'):
            hist[k_].append(0.0)
        if r2c:
            hist['lambda_f'].append(0.0); hist['lr_mult'].append(self.m_lr if c.controller == 'rprop' else 1.0)
        if 'mom_resets' in hist:
            hist['mom_resets'].append(0)
        if self._cw:
            hist['a_rc'].append(self._a_rc); hist['e_r'].append(self._e_r_cw)
        hist['Kp_f'].append(self.pid_f.Kp); hist['Kp_r'].append(self.pid_r.Kp)
        hist['V'].append(0.5 * ((a_f - self.T_f) ** 2 + max(0.0, self.T_r - a_r) ** 2))
        if report_fn:
            rep_hist.append({'iter': 0, **report_fn()})

        for k in range(1, max_iter + 1):
            if self.fisher:
                self.fisher.maybe_update(k)
            e_f, e_r = a_f - self.T_f, self.T_r - a_r
            if self._cw:
                e_r = self._e_r_cw
            did_f = did_r = did_rl = 0
            b_f = w_r = 0.0
            if c.controller == 'pid':
                u_f, u_r = self.pid_f(e_f), self.pid_r(e_r)
                if c.adaptive_gains and k % c.adapt_every == 0 and len(hist['a_f']) >= 3:
                    mf = np.mean(hist['a_f'][-3:]) - self.T_f
                    mr = self.T_r - np.mean(hist['a_r'][-3:])
                    P = self.pid_f
                    if abs(mf) > 0.3:
                        P.Kp = min(P.Kp0 * 1.5, P.Kp * 1.12)
                    elif abs(mf) < 0.05:
                        P.Kp = max(P.Kp0 * 0.5, P.Kp * 0.92)
                    P = self.pid_r
                    if mr > 0.15:
                        P.Kp = min(P.Kp0 * 1.5, P.Kp * 1.12)
                    elif mr < -0.1:
                        P.Kp = max(P.Kp0 * 0.5, P.Kp * 0.92)
                w_r = max(3.0, min(10.0, 1.0 + 4.0 * u_r))
                if e_f > c.deadband:
                    b_f = 1.0 + 0.5 * max(0.0, e_f) + 0.6 * max(0.0, u_f) / max(c.L_f, 1e-6)
                    b_f = min(max(b_f, 0.2), 1.8)
                    self.forget_step(b_f); did_f = 1
                    if e_r > c.retain_trigger:
                        self.retain_step(w_r * 0.7); did_r = 1
                else:
                    self.retain_step(w_r); did_r = 1
            elif c.controller in ('signed_pid', 'signed_bang_bang'):
                # Signed actuation: no gate or dead band; b>0 forgets, b<0 relearns.
                # At most one forget-channel step (none if b = 0) and at most one retain step per iteration.
                if c.controller == 'signed_pid':
                    u_f = self.spid_f(e_f)
                    b_f = u_f
                else:
                    u_f = 0.0
                    b_f = float(np.sign(e_f)) * c.b_max
                if abs(b_f) > 1e-6:
                    self.forget_step(b_f)          # forget_step minimizes (-b)*CE, i.e. descent when b<0
                    did_f = 1 if b_f > 0 else 0
                    did_rl = 1 if b_f < 0 else 0
                if c.signed_retain_mode == 'constraint':
                    # constraint semantics: the retain actuator acts only on violation, and PID_r
                    # integrates only then (no accumulation while inactive: anti-windup)
                    if e_r > 0:
                        u_r = self.pid_r(e_r)
                        w_r = max(c.signed_retain_w_min, min(10.0, 1.0 + 4.0 * u_r))
                        self.retain_step(w_r); did_r = 1
                    else:
                        u_r, w_r = 0.0, 0.0
                else:
                    u_r = self.pid_r(e_r)
                    w_r = max(c.signed_retain_w_min, min(10.0, 1.0 + 4.0 * u_r))
                    self.retain_step(w_r); did_r = 1
            elif c.controller in R3_CONTROLLERS:
                # Feedback-optimization schemes: same operators, masks, LR rule and constraint-semantic
                # retention as the proposed controller; only the forget-channel law differs.
                u_f = 0.0
                lam_used, m_used = self.lam_f, self.m_lr
                if c.controller == 'signed_dual':
                    b_f = self.lam_f                            # b(k) = lambda(k)  (lambda before the update)
                    self.lam_f = float(np.clip(self.lam_f + c.alpha_f * e_f, -c.b_max, c.b_max))
                    u_f = self.lam_f
                elif c.controller in ('pi_lag', 'pi_lag_pos'):
                    u_f = self.spid_f(e_f)                      # Kp*e + Ki*I (Kd=0), +-b_max, conditional integration
                    b_f = u_f                                   # pi_lag_pos: _SignedPIDPos already yields lambda >= 0
                else:                                           # rprop
                    s_k = int(np.sign(e_f))
                    if s_k != 0:
                        if self._rprop_prev != 0:
                            self.m_lr = float(np.clip(self.m_lr * (c.rprop_up if s_k == self._rprop_prev
                                                                   else c.rprop_down), c.m_min, c.m_max))
                        self._rprop_prev = s_k
                    m_used = self.m_lr
                    self._set_f_lr_mult(self.m_lr)              # LR = base * nu(k)
                    b_f = c.b_max * s_k
                    u_f = b_f
                if abs(b_f) > 1e-6:
                    self.forget_step(b_f)
                    did_f = 1 if b_f > 0 else 0
                    did_rl = 1 if b_f < 0 else 0
                else:
                    b_f = 0.0
                if e_r > 0:
                    u_r = self.pid_r(e_r)
                    w_r = max(c.signed_retain_w_min, min(10.0, 1.0 + 4.0 * u_r))
                    self.retain_step(w_r); did_r = 1
                else:
                    u_r, w_r = 0.0, 0.0
            elif c.controller in R2_CONTROLLERS:
                # Sign-restricted and feedback-optimization variants: same operators and
                # constraint-semantic retention as the proposed controller; only the forget-channel law differs.
                u_f = 0.0
                lam_used, m_used = self.lam_f, self.m_lr
                if c.controller == 'signed_p_pos':
                    u_f = self.spid_f(e_f)                      # Kp*e (Ki=Kd=0), clipped to +-b_max
                    b_f = max(0.0, u_f)                         # negative actuation disabled
                elif c.controller == 'dual_ascent':
                    b_f = self.lam_f                            # b(k) = lambda_f(k)
                    self.lam_f = float(np.clip(self.lam_f + c.alpha_f * e_f, 0.0, c.b_max))
                    u_f = self.lam_f                            # lambda_f(k+1)
                else:                                           # adaptive_lr
                    b_f = 1.0 if e_f > 0 else 0.0
                    self._set_f_lr_mult(self.m_lr)              # LR = base * m(k)
                    self.m_lr = float(np.clip(self.m_lr * math.exp(c.gamma_f * e_f), c.m_min, c.m_max))
                if b_f > 1e-6:
                    self.forget_step(b_f); did_f = 1
                else:
                    b_f = 0.0
                if e_r > 0:
                    u_r = self.pid_r(e_r)
                    w_r = max(c.signed_retain_w_min, min(10.0, 1.0 + 4.0 * u_r))
                    self.retain_step(w_r); did_r = 1
                else:
                    u_r, w_r = 0.0, 0.0
            elif c.controller == 'bang_bang':
                # same threshold/gate rule, but no PID magnitude modulation (constant b_f, w_r)
                u_f = u_r = 0.0
                b_f, w_r = c.bang_amp, 3.0
                if e_f > c.deadband:
                    self.forget_step(b_f); did_f = 1
                    if e_r > c.retain_trigger:
                        self.retain_step(w_r * 0.7); did_r = 1
                else:
                    self.retain_step(w_r); did_r = 1
            elif c.controller == 'open_loop':
                u_f = u_r = 0.0
                b_f, w_r = 1.0, 3.0
                self.forget_step(b_f); self.retain_step(w_r); did_f = did_r = 1
            else:
                raise ValueError(c.controller)

            a_f, a_r = self._monitor()

            # checkpoint with the lowest tracking cost J = |a_f - T_f| + 2·max(0, T_r - a_r), used only for restarts
            J = abs(a_f - self.T_f) + 2 * max(0.0, self.T_r - a_r)
            if J < best_J:
                best_J, best_feasible = J, head_state(self.model)

            hist['iter'].append(k); hist['a_f'].append(a_f); hist['a_r'].append(a_r)
            hist['u_f'].append(u_f); hist['u_r'].append(u_r)
            hist['Kp_f'].append(self.pid_f.Kp); hist['Kp_r'].append(self.pid_r.Kp)
            hist['b_f'].append(b_f); hist['w_r'].append(w_r)
            hist['forget_step'].append(did_f); hist['retain_step'].append(did_r)
            hist['relearn_step'].append(did_rl)
            hist['I_f'].append(self.spid_f.I if c.controller in ('signed_pid', 'signed_p_pos', 'pi_lag', 'pi_lag_pos')
                               else self.pid_f.I)
            if r2c:
                hist['lambda_f'].append(lam_used if c.controller in ('dual_ascent', 'signed_dual') else 0.0)
                hist['lr_mult'].append(m_used if c.controller in ('adaptive_lr', 'rprop') else 1.0)
            if 'mom_resets' in hist:
                hist['mom_resets'].append(self.mom_resets)
            if self._cw:
                hist['a_rc'].append(self._a_rc); hist['e_r'].append(e_r)
            hist['V'].append(0.5 * ((a_f - self.T_f) ** 2 + max(0.0, self.T_r - a_r) ** 2))
            if report_fn and (k % c.log_report_every == 0 or k == max_iter):
                rep_hist.append({'iter': k, **report_fn()})
            if verbose and k % 20 == 0:
                print(f"    it={k:4d}  a_f={a_f:.3f}  a_r={a_r:.3f}  u_f={u_f:+.2f}  u_r={u_r:+.2f}")

            if (c.restart and c.controller in (('pid', 'signed_pid') + R2_CONTROLLERS + R3_CONTROLLERS) and a_f > 0.80 and a_r < 0.60
                    and k > 40 and restarts < c.max_restarts):
                restarts += 1
                load_head_state(self.model, best_feasible or original)
                self.pid_f.reset(); self.pid_r.reset()
                self.spid_f = make_spid(c)
                self.opt_f, self.opt_r = self._mk()
                self.lam_f, self.m_lr = 0.0, self._m0
                self._last_b_sign, self._rprop_prev = 0, 0
                a_f, a_r = self._monitor()

        return dict(history=hist, report_history=rep_hist, restarts=restarts,
                    skipped_steps=self.skipped, diverged=not params_finite(self.model),
                    fisher=self.fisher.stats() if self.fisher else {},
                    final_gains=dict(Kp_f=self.pid_f.Kp, Kp_r=self.pid_r.Kp),
                    config=asdict(self.cfg),
                    **({'rc_classes': self._rc_classes} if self._cw else {}),
                    **({'mom_resets': self.mom_resets} if 'mom_resets' in hist else {}))


# --- LV-inspired reference ---

@dataclass
class LVConfig:
    lr: float = 0.005
    grad_clip: float = 2.0
    dt: float = 0.1
    min_forget_weight: float = 0.15
    min_retain_weight: float = 0.15
    retain_safety_ratio: float = 0.85
    weight_ema: float = 0.6
    forget_rescue_ratio: float = 0.85
    forget_rescue_strength: float = 0.6
    ki_forget: float = 0.8
    integral_leak: float = 0.95
    integral_clip: float = 0.3
    ki_forget_boost: float = 2.0
    control_interval: int = 3
    use_fisher: bool = True
    layer_targeting: bool = False        # LV reference: all head parameters
    fisher_every: int = 10
    freeze_head_bn: bool = True
    log_report_every: int = 10


class LVUnlearner:
    """LV-inspired reference controller.

      w_f = EMA(clip(0.5 + 0.5*g_f - 0.5*g_r + K_i*I, w_min, 1-w_min))  (plus safety/rescue modes)
      b_f = max(0.3, 1.5 + 5.5*tanh(g_dist/0.15) + K_i^boost*I),  b_r = 1.5 + 3*w_r
      g   = w_f*grad[-b_f CE_f] (Fisher forget mask) + w_r*grad[b_r CE_r] (Fisher retain scaling)
    The LV states (R, F) are advanced by Euler steps and calibrated, but do not enter the
    update; they are only logged for diagnostics / phase-space plots.

    Measurements come from the monitoring split at every iteration; the integral and the LV
    calibration are updated at every iteration k <= control_interval and every control_interval iterations thereafter; the output is the final iterate.
    """

    def __init__(self, model, ctx, T_f: float, T_r: float, cfg: LVConfig):
        self.model, self.ctx, self.T_f, self.T_r, self.cfg = model, ctx, T_f, T_r, cfg
        self.params = trainable_params(model)
        self.opt = optim.SGD(self.params, lr=cfg.lr, momentum=0.9, nesterov=True)
        self.ce = nn.CrossEntropyLoss()
        self.fisher = FisherMasks(model, ctx, update_every=cfg.fisher_every) if cfg.use_fisher else None
        g = param_groups(model, ctx.fcls)
        self.g = g
        self.f_scope = {id(p) for p in g['forget_adapter'] + g['logit']}
        self.r_scope = {id(p) for p in g['retain_adapters'] + g['shared']}
        R_s, F_s = T_r, 1.0 - T_f
        self.R_star, self.F_star = R_s, F_s
        self.delta, self.gamma = 0.5, R_s * 0.5
        self.beta_lv, self.alpha = 0.6, F_s * 0.6
        self.R, self.F = R_s, F_s
        self.I = 0.0
        self.fw_ema = None
        self.skipped = 0

    def _weights(self, a_f, a_r):
        c, Tf, Tr = self.cfg, self.T_f, self.T_r
        gf = min(1.0, max(0.0, a_f - Tf) / max(1e-6, 1 - Tf))
        gr = min(1.0, max(0.0, Tr - a_r) / max(1e-6, Tr))
        raw = 0.5 + 0.5 * gf - 0.5 * gr + c.ki_forget * self.I
        safety = a_r / max(Tr, 1e-6)
        if safety < c.retain_safety_ratio:
            sev = min(1.0, (c.retain_safety_ratio - safety) / max(1e-6, c.retain_safety_ratio * 0.4))
            raw *= (1 - 0.85 * sev)
        else:
            lag = (1 - a_f) / max(1 - Tf, 1e-6)
            if lag < c.forget_rescue_ratio:
                sev = min(1.0, (c.forget_rescue_ratio - lag) / max(1e-6, c.forget_rescue_ratio * 0.4))
                raw = raw + (1 - raw) * c.forget_rescue_strength * sev
        raw = float(np.clip(raw, c.min_forget_weight, 1 - c.min_retain_weight))
        self.fw_ema = raw if self.fw_ema is None else c.weight_ema * self.fw_ema + (1 - c.weight_ema) * raw
        return self.fw_ema, 1 - self.fw_ema

    def _lv_step(self, fw):
        dt = self.cfg.dt
        dRf = -self.beta_lv * self.R * self.F * dt * 1.5
        dFf = self.delta * self.R * self.F * dt * 1.5
        dRr = self.alpha * self.R * dt * 0.5
        dFr = -self.gamma * self.F * dt * 0.5
        self.R = max(0.02, min(0.98, self.R + fw * dRf + (1 - fw) * dRr))
        self.F = max(0.02, min(0.98, self.F + fw * dFf + (1 - fw) * dFr))

    def _calibrate(self, a_f, a_r):
        a = 0.3
        self.R = max((1 - a) * self.R + a * max(0.02, a_r), self.R_star * 0.25)
        self.F = max((1 - a) * self.F + a * max(0.02, 1 - a_f), self.F_star * 0.25)

    def _grads(self, src, sign_boost, mask_fn, scope):
        x, y = src.next()
        self.opt.zero_grad(set_to_none=True)
        loss = self.ce(head_forward(self.model, x), y)
        (sign_boost * loss).backward()
        if self.cfg.layer_targeting:
            for p in self.params:
                if id(p) not in scope:
                    p.grad = None
            if scope is self.f_scope:
                for p in self.g['logit']:
                    if p.grad is not None:
                        m = torch.zeros_like(p.grad); m[self.ctx.fcls] = 1.0
                        p.grad.mul_(m)
        if mask_fn:
            mask_fn()
        return [None if p.grad is None else p.grad.clone() for p in self.params], loss.item()

    def run(self, max_iter: int, report_fn=None, verbose=False) -> Dict:
        c = self.cfg
        hist = {k: [] for k in ('iter', 'a_f', 'a_r', 'w_f', 'w_r', 'b_f', 'b_r', 'I', 'lv_R', 'lv_F', 'V')}
        rep_hist = []
        a_f, a_r = monitor(self.model, self.ctx)

        def log(k, fw, rw, bf, br):
            hist['iter'].append(k); hist['a_f'].append(a_f); hist['a_r'].append(a_r)
            hist['w_f'].append(fw); hist['w_r'].append(rw); hist['b_f'].append(bf); hist['b_r'].append(br)
            hist['I'].append(self.I); hist['lv_R'].append(self.R); hist['lv_F'].append(self.F)
            hist['V'].append(0.5 * ((a_f - self.T_f) ** 2 + max(0.0, self.T_r - a_r) ** 2))

        log(0, 0.0, 0.0, 0.0, 0.0)
        if report_fn:
            rep_hist.append({'iter': 0, **report_fn()})

        for k in range(1, max_iter + 1):
            if self.fisher:
                self.fisher.maybe_update(k)
            fw, rw = self._weights(a_f, a_r)
            set_update_mode(self.model, c.freeze_head_bn)
            dist = max(0.0, a_f - self.T_f)
            bf = max(0.3, 1.5 + 5.5 * float(np.tanh(dist / 0.15)) + c.ki_forget_boost * self.I)
            br = 1.5 + 3.0 * rw
            fg, _ = self._grads(self.ctx.forget_src, -bf,
                                self.fisher.apply_forget if self.fisher else None, self.f_scope)
            rg, _ = self._grads(self.ctx.retain_src, br,
                                self.fisher.apply_retain if self.fisher else None, self.r_scope)
            self.opt.zero_grad(set_to_none=True)
            for p, a, b in zip(self.params, fg, rg):
                g = None
                if a is not None:
                    g = fw * a
                if b is not None:
                    g = rw * b if g is None else g + rw * b
                p.grad = g
            if not safe_step(self.opt, self.params, c.grad_clip):
                self.skipped += 1
            self._lv_step(fw)

            a_f, a_r = monitor(self.model, self.ctx)
            if k % c.control_interval == 0 or k <= c.control_interval:
                e = a_f - self.T_f
                self.I = float(np.clip(c.integral_leak * self.I + e, -c.integral_clip, c.integral_clip))
                self._calibrate(a_f, a_r)
            log(k, fw, rw, bf, br)
            if report_fn and (k % c.log_report_every == 0 or k == max_iter):
                rep_hist.append({'iter': k, **report_fn()})
            if verbose and k % 20 == 0:
                print(f"    it={k:4d}  a_f={a_f:.3f}  a_r={a_r:.3f}  w_f={fw:.2f}  I={self.I:+.3f}")

        return dict(history=hist, report_history=rep_hist, restarts=0,
                    skipped_steps=self.skipped, diverged=not params_finite(self.model),
                    fisher=self.fisher.stats() if self.fisher else {},
                    lv_params=dict(alpha=self.alpha, beta=self.beta_lv, delta=self.delta, gamma=self.gamma),
                    config=asdict(self.cfg))
