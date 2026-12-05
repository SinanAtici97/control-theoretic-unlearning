"""Single entry point of the experiments (resumable: finished runs are skipped).

Phases (in order):
  prepare        feature cache + all (scenario, seed) splits + report of the original model
  tune           GA+PSO tuning of the gated PID gains (and of the signed/signed-c gain spaces)
  main           gated PID, LV-inspired reference, gated bang-bang and the signed variants (signed PID/P/bang-bang
                 with always-on retention; signed P and bang-bang with constraint-semantic retention, see --c-variants);
                 subset & class x 3 targets x 10 seeds (42-51)
  baselines      FT, gradient ascent, NegGrad+, RandomLabel, SalUn, SSD; LR grid + per-target selection, 5 seeds
  retrain        retraining from scratch; subset, class, class_heli x 5 seeds
  ablations      Balanced target, 5 seeds: open-loop NegGrad, bang-bang gate, PID without the Fisher forget mask (retain mask only), PID without Fisher,
                 PID without adaptive gains, PID without layer targeting, LV with layer targeting, LV without Fisher
  generalization class_heli (helicopter forgetting) x PID/LV x 3 targets x 5 seeds (class-level gains transferred)
  sweep          target sweep (T_f grid; 2-D T_f x T_r grid on subset) with gains tuned on the balanced target
  pilot          quick K_P x LR-scale feasibility grid for one scenario/target, 2 seeds (no GA+PSO)
  fixgains       write the fixed gains of the proposed controller (Kp_f=--fix-kp, lr_scale=--fix-lr; defaults 3 and 2) to
                 tuning/*_signedc.json; run after tune and before main
  std            transfer test on a standard (non-adapter) ResNet-18, scopes fc and l4
  r2pilot        pilot grid for dual_ascent_c (alpha_f) and adaptive_lr_c (gamma_f)
  r2             signed_p_c_pos, dual_ascent_c, adaptive_lr_c; class & subset x 3 targets x 10 seeds
  r2std          class-wise retain-constraint test on the standard ResNet-18 (l4 scope)
  r3pilot        pilot selection of method parameters (subset, Balanced, seeds 42-43)
  r3bridge       signed proportional controller, class, 3 targets, seeds 42-43 (bridge to the main runs)
  r3             independent-seed evaluation (Sections 4.9-4.10): 17 methods (+ signed_p_c_sel) x {subset, class} x 3 targets x seeds 52-61
  r3fid          fidelity runs: class x 3 targets x seeds 42-46 x 8 methods (heads saved under models/r3fid)
  all            prepare, tune, main, baselines, retrain, ablations, generalization (not the r2/r3 phases);
                 does not run fixgains, so the signed controllers would use the GA+PSO gains written by tune

Examples:
  python run_revision.py --phase prepare
  python run_revision.py --phase all
  python run_revision.py --phase main --scenarios class --seeds 42 43
  python run_revision.py --phase main --quick          # 2 seeds, 40 iterations: smoke test

Each run is a single JSON under rev_results/runs/...; existing runs are skipped (use --force to redo).
"""
import argparse
import glob
import json
import os
import random
import sys
import time
import traceback
from dataclasses import asdict

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rev import config as C
from rev.baselines import ITERATIVE, LR_GRID, retrain, run_iterative, run_ssd
from rev.controllers import LVConfig, LVUnlearner, PIDConfig, PIDConfigR2, PIDConfigR3, PIDUnlearner
from rev.data import Context, get_cache, list_split, make_split
from rev.gapso import TuneConfig, Tuner
from rev.metrics import control_metrics, tracking_cost
from rev.model_ops import head_state, load_head_state, load_original, report

COMPACT_KEYS = ('forget_acc', 'retain_acc', 'report_forget_acc', 'report_retain_acc',
                'test_forget_class_acc', 'test_other_classes_acc', 'test_acc')

SIGNED_VARIANTS = {
    'signed_pid':       dict(controller='signed_pid'),
    'signed_p':         dict(controller='signed_pid', Ki_f=0.0, Kd_f=0.0),   # without integral/derivative terms
    'signed_bang_bang': dict(controller='signed_bang_bang'),                 # same amplitude, no PID law
}
# Signed actuation + constraint-semantic retain: retain step only while T_r is violated
SIGNED_C_VARIANTS = {k + '_c': {**v, 'signed_retain_mode': 'constraint'} for k, v in SIGNED_VARIANTS.items()}
# Sign-restricted / feedback-optimization variants: same operators as signed_p_c, only the forget law differs
_R2_BASE = dict(Ki_f=0.0, Kd_f=0.0, signed_retain_mode='constraint')
R2_VARIANTS = {
    'signed_p_c_pos': dict(controller='signed_p_pos', **_R2_BASE),
    'dual_ascent_c':  dict(controller='dual_ascent', **_R2_BASE),
    'adaptive_lr_c':  dict(controller='adaptive_lr', **_R2_BASE),
    'signed_p_cw':    dict(controller='signed_pid', retain_err='classwise', **_R2_BASE),
}
R2_METHODS = ['signed_p_c_pos', 'dual_ascent_c', 'adaptive_lr_c']
R2_PILOT = {'dual_ascent_c': ('alpha_f', 'a', [0.03, 0.1, 0.3, 1.0]),
            'adaptive_lr_c': ('gamma_f', 'g', [0.03, 0.1, 0.3, 1.0])}
R2_TR_OVERRIDE = 0.95

# Selection rule, pilot grids and method definitions of the independent-seed evaluation (seeds 52-61; Sections 4.9-4.10)
R3_SELECT_RULE = 'min(ss_abs + ss_std + 0.5*undershoot + fraction_not_reached)'
R3_PILOT = {   # method -> (parameter -> grid)
    'signed_p_c':    dict(Kp_f=[1.5, 3.0, 6.0], lr_scale=[1.0, 2.0, 4.0]),
    'signed_dual_c': dict(alpha_f=[0.03, 0.1, 0.3, 1.0], lr_scale=[1.0, 2.0, 4.0]),
    'pi_lag_c':      dict(Kp_f=[1.5, 3.0, 6.0], Ki_f=[0.03, 0.1, 0.3], lr_scale=[1.0, 2.0, 4.0]),
    'pi_lag_pos_c':  dict(Kp_f=[1.5, 3.0, 6.0], Ki_f=[0.03, 0.1, 0.3]),
    'dual_ascent_c': dict(alpha_f=[0.03, 0.1, 0.3, 1.0]),
    'adaptive_lr_c': dict(gamma_f=[0.001, 0.003, 0.01, 0.03]),
    'rprop_c':       dict(rprop_nu0=[0.3, 1.0, 3.0]),
}
R3_SHORT = dict(Kp_f='kp', Ki_f='ki', lr_scale='lr', alpha_f='a', gamma_f='g', rprop_nu0='nu')
_R3C = dict(Ki_f=0.0, Kd_f=0.0, signed_retain_mode='constraint')
R3_OV = {   # method -> config overrides (same operators/masks/constraint semantics as signed_p_c)
    'signed_p_c':         SIGNED_C_VARIANTS['signed_p_c'],
    'signed_p_c_sel':     SIGNED_C_VARIANTS['signed_p_c'],
    'signed_bang_bang_c': SIGNED_C_VARIANTS['signed_bang_bang_c'],
    'pid':                {},
    'bang_bang_hi':       dict(controller='bang_bang', bang_amp=1.8),
    'bang_bang':          dict(controller='bang_bang'),
    'signed_p_c_pos':     R2_VARIANTS['signed_p_c_pos'],
    'dual_ascent_c':      R2_VARIANTS['dual_ascent_c'],
    'adaptive_lr_c':      R2_VARIANTS['adaptive_lr_c'],
    'signed_dual_c':      dict(controller='signed_dual', **_R3C),
    # pi_lag: Ki_f is not overridden (the pilot/tuned value must apply); only Kd_f=0
    'pi_lag_c':           dict(controller='pi_lag', Kd_f=0.0, signed_retain_mode='constraint'),
    'pi_lag_pos_c':       dict(controller='pi_lag_pos', Kd_f=0.0, signed_retain_mode='constraint'),
    'rprop_c':            dict(controller='rprop', **_R3C),
    'signed_p_always':    dict(controller='signed_pid', Ki_f=0.0, Kd_f=0.0, signed_retain_mode='always'),
}
for _m in ('signed_p_c', 'signed_bang_bang_c', 'signed_dual_c', 'pi_lag_c', 'rprop_c'):
    R3_OV[_m + '_mr'] = {**R3_OV[_m], 'f_momentum_reset': True}
# method whose pilot-selected parameters are used (otherwise the signedc gains as-is)
R3_SEL_SRC = {'signed_p_c_sel': 'signed_p_c', 'dual_ascent_c': 'dual_ascent_c', 'adaptive_lr_c': 'adaptive_lr_c',
              'signed_dual_c': 'signed_dual_c', 'signed_dual_c_mr': 'signed_dual_c',
              'pi_lag_c': 'pi_lag_c', 'pi_lag_c_mr': 'pi_lag_c', 'pi_lag_pos_c': 'pi_lag_pos_c',
              'rprop_c': 'rprop_c', 'rprop_c_mr': 'rprop_c'}
R3_GATED = ('pid', 'bang_bang_hi', 'bang_bang')          # GA+PSO-tuned (gated) gains, same source as the main phase
R3_MAIN_METHODS = ['signed_p_c', 'signed_bang_bang_c', 'pid', 'bang_bang_hi', 'bang_bang', 'signed_p_c_pos',
                   'dual_ascent_c', 'adaptive_lr_c', 'signed_dual_c', 'pi_lag_c', 'pi_lag_pos_c', 'rprop_c',
                   'signed_p_c_mr', 'signed_bang_bang_c_mr', 'signed_dual_c_mr', 'pi_lag_c_mr', 'rprop_c_mr']
R3_FID_METHODS = ['signed_p_c', 'signed_p_always', 'signed_dual_c', 'pi_lag_c', 'rprop_c', 'signed_p_c_mr',
                  'pid', 'signed_p_c_pos']
R3_SEEDS = list(range(52, 62))
R3_PILOT_SEEDS = [42, 43]
R3_FID_SEEDS = list(range(42, 47))
R3_BRIDGE_SEEDS = [42, 43]


def r3_cell_name(method, params):
    return method + '_' + '_'.join(f'{R3_SHORT[k]}{v:g}' for k, v in params.items())


def r3_cells(method):
    import itertools
    grid = R3_PILOT[method]
    keys = list(grid)
    return [dict(zip(keys, vals)) for vals in itertools.product(*[grid[k] for k in keys])]


def r3_sel(scenario, target, method, quick=False):
    """Return the 'best' entry of tuning/{sc}_{tg}_r3_{method}.json (signedc gains + pilot-selected parameters)."""
    g = read_tuning(scenario, target, f'_r3_{method}')
    if g is not None:
        return dict(g)
    if not quick:
        raise FileNotFoundError(f'tuning/{scenario}_{target}_r3_{method}.json not found; run --phase r3pilot first')
    mid = {k: v[1] for k, v in R3_PILOT[method].items()}
    print(f'  WARNING: quick mode: no r3 tuning file, using signedc + {mid}')
    return {**signedc_gains(scenario, target), **mid}


def r3_spec(method, scenario, target, quick=False, pilot=False):
    """Return (config overrides, gains); pilot selections are read from the r3 tuning files.

    pilot=True: base gains are signedc_gains (no r3 tuning file yet; the cell params are applied on top).
    """
    if pilot:
        gains = dict(signedc_gains(scenario, target))
    elif method in R3_GATED:
        gains = read_tuning(scenario, target, '') or {}
    elif method in R3_SEL_SRC:
        gains = r3_sel(scenario, target, R3_SEL_SRC[method], quick)
    else:
        gains = dict(signedc_gains(scenario, target))
    return dict(R3_OV[method]), gains


def r3_main_methods(quick=False):
    """Method list of the independent-seed evaluation (seeds 52-61; Sections 4.9-4.10); adds signed_p_c_sel if the pilot selected a cell other than K_P=3, scale 2."""
    ms = list(R3_MAIN_METHODS)
    g = read_tuning('subset', 'balanced', '_r3_signed_p_c')
    if g is not None and (float(g.get('Kp_f', 3.0)), float(g.get('lr_scale', 2.0))) != (3.0, 2.0):
        ms.insert(1, 'signed_p_c_sel')
    return ms
REAL_ROOT = C.OUT_ROOT            # --quick changes C.OUT_ROOT; this keeps the real root for read-only access to tuning/std files
SWEEP_TF = [0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]
SWEEP_TR_1D = 0.60                       # retain bound reachable for all T_f in both scenarios
SWEEP_2D_TF = [0.10, 0.30, 0.50, 0.70]
SWEEP_2D_TR = [0.60, 0.70, 0.80, 0.90]

ABLATIONS = {
    'open_loop_neggrad': ('pid', dict(controller='open_loop')),
    'pid_bang_bang':     ('pid', dict(controller='bang_bang')),
    'pid_old_masking':   ('pid', dict(fisher_forget_mask=False)),
    'pid_no_fisher':     ('pid', dict(use_fisher=False)),
    'pid_fixed_gains':   ('pid', dict(adaptive_gains=False)),
    'pid_no_layer_tgt':  ('pid', dict(layer_targeting=False)),
    'lv_layer_tgt':      ('lv', dict(layer_targeting=True)),
    'lv_no_fisher':      ('lv', dict(use_fisher=False)),
    'signed_pid_no_fisher': ('pid', dict(controller='signed_pid', use_fisher=False), '_signed'),
    'signed_p_c_no_fisher': ('pid', dict(controller='signed_pid', signed_retain_mode='constraint',
                                         Ki_f=0.0, Kd_f=0.0, use_fisher=False), '_signedc'),
}


# --- helpers ---

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def jdump(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(obj, f, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    os.replace(tmp, path)


def _proc_start(pid):
    """Return the process start time (if psutil is available), else None."""
    try:
        import psutil
        return psutil.Process(pid).create_time()
    except Exception:
        return None


def pid_alive(pid):
    """Check whether a pid is alive (psutil; otherwise OpenProcess/GetExitCodeProcess on Windows)."""
    try:
        import psutil
        return psutil.pid_exists(pid)
    except ImportError:
        pass
    if os.name == 'nt':
        import ctypes
        k32 = ctypes.windll.kernel32
        k32.OpenProcess.restype = ctypes.c_void_p
        h = k32.OpenProcess(0x1000, False, int(pid))      # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return k32.GetLastError() == 5                # ERROR_ACCESS_DENIED: exists but not accessible
        try:
            code = ctypes.c_ulong()
            if not k32.GetExitCodeProcess(ctypes.c_void_p(h), ctypes.byref(code)):
                return True
            return code.value == 259                       # STILL_ACTIVE
        finally:
            k32.CloseHandle(ctypes.c_void_p(h))
    try:
        os.kill(pid, 0)
        return True
    except PermissionError:
        return True
    except OSError:
        return False


def _claim_held(claim):
    """Return True if the existing claim file is held by a live process."""
    try:
        with open(claim) as f:
            info = json.load(f)
        pid = int(info['pid'])
    except FileNotFoundError:
        return False
    except Exception:                                      # partially written/corrupt: treat as held if young
        try:
            return time.time() - os.path.getmtime(claim) < 30
        except OSError:
            return False
    if not pid_alive(pid):
        return False
    st, cur = info.get('start'), _proc_start(pid)
    if st is not None and cur is not None and abs(st - cur) > 2.0:
        return False                                       # pid was reused
    return True


def claim_acquire(claim):
    """Atomically acquire a claim; False if another live process holds it (a stale claim is removed and retried once)."""
    os.makedirs(os.path.dirname(claim), exist_ok=True)
    for attempt in range(2):
        try:
            fd = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            if _claim_held(claim):
                return False
            if attempt == 1:
                return False
            try:
                os.replace(claim, f'{claim}.stale{os.getpid()}')   # atomic: only one process wins
                os.remove(f'{claim}.stale{os.getpid()}')
            except OSError:
                pass
            continue
        with os.fdopen(fd, 'w') as f:
            json.dump(dict(pid=os.getpid(), time=time.time(),
                           start=_proc_start(os.getpid())), f)
        return True
    return False


def claim_release(claim):
    try:
        os.remove(claim)
    except OSError:
        pass


def run_path(group, scenario, method, target, seed):
    return os.path.join(C.OUT_ROOT, 'runs', group, scenario, method, target, f's{seed}.json')


def model_path(group, scenario, method, target, seed):
    return os.path.join(C.OUT_ROOT, 'models', group, scenario, method, target, f's{seed}.pt')


def resolve_target(name):
    """Resolve a target name such as 'balanced' or a sweep name of the form 'tf0.30_tr0.60'."""
    if name in C.TARGETS:
        return C.TARGETS[name]
    a, b = name.split('_')
    return float(a[2:]), float(b[2:])


def sweep_name(T_f, T_r):
    return f'tf{T_f:.2f}_tr{T_r:.2f}'


def tuned_params(scenario, target, tag=''):
    p = os.path.join(C.OUT_ROOT, 'tuning', f'{scenario}_{target}{tag}.json')
    if not os.path.exists(p):
        print(f"  WARNING: {p} not found; using default gains")
        return {}
    with open(p) as f:
        return json.load(f)['best']


def read_tuning(scenario, target, tag):
    """Return 'best' from tuning/{sc}_{tg}{tag}.json (looked up in C.OUT_ROOT, then the real root; read-only) or None."""
    for root in (C.OUT_ROOT, REAL_ROOT):
        p = os.path.join(root, 'tuning', f'{scenario}_{target}{tag}.json')
        if os.path.exists(p):
            with open(p) as f:
                return json.load(f)['best']
    return None


def signedc_gains(scenario, target):
    g = read_tuning(scenario, target, '_signedc')
    if g is None:
        raise FileNotFoundError(f'tuning/{scenario}_{target}_signedc.json not found (run --phase fixgains first)')
    return g


def r2_gains(scenario, target, method, quick=False):
    """Gains for the sign-restricted variant (signedc as-is) and for dual_ascent_c/adaptive_lr_c (r2pilot output)."""
    if method not in R2_PILOT:
        return dict(signedc_gains(scenario, target))
    g = read_tuning(scenario, target, f'_r2_{method}')
    if g is not None:
        return dict(g)
    if not quick:
        raise FileNotFoundError(f'tuning/{scenario}_{target}_r2_{method}.json not found; run --phase r2pilot first')
    pname, _, grid = R2_PILOT[method]
    print(f'  WARNING: quick mode: no r2 tuning file, using signedc + {pname}={grid[1]}')
    return {**signedc_gains(scenario, target), pname: grid[1]}


class Runner:
    def __init__(self, args):
        self.args = args
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Device: {self.device}")
        self.model = load_original(C.MODEL_PATH, self.device)
        for p in self.model.features.parameters():
            p.requires_grad = False
        self.orig_head = head_state(self.model)
        self.train_items = list_split('train')
        self.tc = get_cache(self.model, 'original', 'train', self.device)
        self.te = get_cache(self.model, 'original', 'test', self.device)
        self._ctx = {}

    def ctx(self, scenario, seed, det=False):
        key = (scenario, seed) if not det else (scenario, seed, 'det')
        if key not in self._ctx:
            for old in self._ctx.values():
                if getattr(old, 'deterministic', False):
                    old.close()
            self._ctx.clear()          # only one context at a time (DataLoader workers)
            kw = dict(deterministic=True) if det else {}     # deterministic: augmentation stream depends only on the seed
            self._ctx[key] = Context(self.model, scenario, seed, self.device, mode=self.args.mode,
                                     train_cache=self.tc, test_cache=self.te, train_items=self.train_items, **kw)
        return self._ctx[key]

    def reset(self, ctx, seed):
        load_head_state(self.model, self.orig_head)
        set_seed(seed)
        ctx.reseed(seed)   # forget: seed*2+1, retain: seed*2+2 (see Context.reseed; both loaders are rebuilt in parallel)

    def compact(self, ctx):
        r = report(self.model, ctx)
        return {k: r[k] for k in COMPACT_KEYS}

    # -- controller run --
    def controller_run(self, group, scenario, method, target, seed, kind, overrides=None,
                       gains_from=None, tune_tag='', gains_target=None):
        path = run_path(group, scenario, method, target, seed)
        if os.path.exists(path) and not self.args.force:
            return
        T_f, T_r = resolve_target(target)
        ctx = self.ctx(scenario, seed)
        self.reset(ctx, seed)
        t0 = time.time()
        if kind == 'pid':
            gains = tuned_params(gains_from or scenario, gains_target or target, tune_tag)
            cfg = PIDConfig(**{**asdict(PIDConfig()), **gains, **(overrides or {})})
            u = PIDUnlearner(self.model, ctx, T_f, T_r, cfg)
        else:
            cfg = LVConfig(**{**asdict(LVConfig()), **(overrides or {})})
            u = LVUnlearner(self.model, ctx, T_f, T_r, cfg)
        res = u.run(self.args.max_iter, report_fn=lambda: self.compact(ctx), verbose=self.args.verbose)
        wall = time.time() - t0
        rec = dict(group=group, scenario=scenario, method=method, target=target, seed=seed,
                   T_f=T_f, T_r=T_r, wall_sec=wall, max_iter=self.args.max_iter, mode=self.args.mode,
                   final=report(self.model, ctx),
                   control=control_metrics(res['history'], T_f, T_r), **res)
        os.makedirs(os.path.dirname(model_path(group, scenario, method, target, seed)), exist_ok=True)
        torch.save(head_state(self.model), model_path(group, scenario, method, target, seed))
        jdump(rec, path)
        f = rec['final']
        print(f"  ✓ {group}/{scenario}/{method}/{target}/s{seed}: forget={f['forget_acc']:.3f} "
              f"retain={f['retain_acc']:.3f} test_fcls={f['test_forget_class_acc']:.3f} "
              f"test_other={f['test_other_classes_acc']:.3f}  ({wall:.0f}s)")

    def r2_run(self, group, scenario, method, target, seed, overrides, gains):
        """Same record format as controller_run, with PIDConfigR2; existing JSON is skipped (--force to redo)."""
        path = run_path(group, scenario, method, target, seed)
        if os.path.exists(path) and not self.args.force:
            return
        T_f, T_r = resolve_target(target)
        ctx = self.ctx(scenario, seed)
        self.reset(ctx, seed)
        t0 = time.time()
        cfg = PIDConfigR2(**{**asdict(PIDConfigR2()), **gains, **overrides})
        u = PIDUnlearner(self.model, ctx, T_f, T_r, cfg)
        res = u.run(self.args.max_iter, report_fn=lambda: self.compact(ctx), verbose=self.args.verbose)
        wall = time.time() - t0
        rec = dict(group=group, scenario=scenario, method=method, target=target, seed=seed,
                   T_f=T_f, T_r=T_r, wall_sec=wall, max_iter=self.args.max_iter, mode=self.args.mode,
                   final=report(self.model, ctx),
                   control=control_metrics(res['history'], T_f, T_r), **res)
        os.makedirs(os.path.dirname(model_path(group, scenario, method, target, seed)), exist_ok=True)
        torch.save(head_state(self.model), model_path(group, scenario, method, target, seed))
        jdump(rec, path)
        f = rec['final']
        print(f"  ✓ {group}/{scenario}/{method}/{target}/s{seed}: forget={f['forget_acc']:.3f} "
              f"retain={f['retain_acc']:.3f} test_fcls={f['test_forget_class_acc']:.3f} "
              f"test_other={f['test_other_classes_acc']:.3f}  ({wall:.0f}s)")

    # -- phases --
    def phase_prepare(self):
        seeds = sorted(set(C.SEEDS_MAIN) | {C.TUNE_SEED})
        for sc in C.SCENARIOS:
            for s in seeds:
                make_split(sc, s, self.train_items)
        get_cache(self.model, 'original', 'val', self.device)
        out = {}
        for sc in C.SCENARIOS:
            ctx = self.ctx(sc, 42)
            load_head_state(self.model, self.orig_head)
            out[sc] = report(self.model, ctx)
            r = out[sc]
            print(f"  [original | {sc}] forget={r['forget_acc']:.4f} retain={r['retain_acc']:.4f} "
                  f"test={r['test_acc']:.4f} test/class={['%.4f' % x for x in r['test_per_class']]} "
                  f"retain/class={['%.4f' % x for x in r['retain_per_class']]} MIA={r['mia_auc']:.3f}")
        v = get_cache(self.model, 'original', 'val', self.device)
        from rev.model_ops import logits_of, acc, per_class_acc
        lg = logits_of(self.model, v['feats'].to(self.device))
        out['val'] = dict(acc=acc(lg, v['labels'].to(self.device)),
                          per_class=per_class_acc(lg, v['labels'].to(self.device)))
        jdump(out, os.path.join(C.OUT_ROOT, 'original_model_report.json'))
        print(f"  [original | val] acc={out['val']['acc']:.4f}")

    def phase_tune(self):
        for space, tag, base in (('gated', '', PIDConfig()),
                                 ('signed', '_signed', PIDConfig(controller='signed_pid')),
                                 ('signed', '_signedc', PIDConfig(controller='signed_pid',
                                                                  signed_retain_mode='constraint'))):
            name = tag.strip('_') or 'gated'
            if self.args.tune_only and name not in self.args.tune_only:
                continue
            self._tune(space, tag, base)

    def _tune(self, space, tag, base):
        for sc in self.args.scenarios:
            if sc == 'class_heli':
                continue
            for tg in self.args.targets:
                p = os.path.join(C.OUT_ROOT, 'tuning', f'{sc}_{tg}{tag}.json')
                if os.path.exists(p) and not self.args.force:
                    continue
                print(f"\nGA+PSO [{space}]: {sc}/{tg}")
                T_f, T_r = C.TARGETS[tg]
                ctx = self.ctx(sc, C.TUNE_SEED)
                set_seed(C.TUNE_SEED)
                tc = TuneConfig()
                if self.args.tune_budget == 'small':      # ~55 evaluations x 80 iterations (~35% of the full budget)
                    tc = TuneConfig(ga_pop=8, ga_gens=4, pso_particles=6, pso_iters=4, proxy_iter=80)
                if self.args.quick:
                    tc = TuneConfig(ga_pop=4, ga_gens=2, pso_particles=3, pso_iters=2, proxy_iter=15)
                res = Tuner(self.model, self.orig_head, ctx, T_f, T_r, tc, base=base, space=space).run()
                jdump(res, p)
                print(f"  ✓ best J={res['best_J']:.4f}, {res['n_eval']} evaluations, {res['wall_sec']:.0f}s")

    def phase_main(self):
        for sc in [s for s in self.args.scenarios if s != 'class_heli']:
            for seed in self.args.seeds:
                for tg in self.args.targets:
                    for kind in ('pid', 'lv'):
                        self._safe(self.controller_run, 'main', sc, kind, tg, seed, kind)
                    # paired comparison over 10 seeds to isolate the contribution of PID magnitude modulation
                    self._safe(self.controller_run, 'main', sc, 'bang_bang', tg, seed, 'pid',
                               dict(controller='bang_bang'))
                    # same maximum amplitude: constant gate at the PID boost saturation value (1.8)
                    self._safe(self.controller_run, 'main', sc, 'bang_bang_hi', tg, seed, 'pid',
                               dict(controller='bang_bang', bang_amp=1.8))
                    # signed actuation
                    for name, ov in SIGNED_VARIANTS.items():
                        self._safe(self.controller_run, 'main', sc, name, tg, seed, 'pid', ov,
                                   None, '_signed')
                    for name, ov in SIGNED_C_VARIANTS.items():
                        if name not in self.args.c_variants:
                            continue
                        self._safe(self.controller_run, 'main', sc, name, tg, seed, 'pid', ov,
                                   None, '_signedc')

    def phase_ablations(self):
        for sc in [s for s in self.args.scenarios if s != 'class_heli']:
            for seed in self.args.small_seeds:
                for name, spec in ABLATIONS.items():
                    kind, ov = spec[0], spec[1]
                    tag = spec[2] if len(spec) > 2 else ''
                    self._safe(self.controller_run, 'ablations', sc, name, 'balanced', seed, kind, ov,
                               None, tag)

    def phase_fixgains(self):
        """Write a single fixed gain set (chosen from the pilot grid) instead of GA+PSO tuning.

        Writes tuning/{sc}_{tg}_signedc.json for all scenarios/targets. Forget: Kp_f = --fix-kp,
        Ki_f = Kd_f = 0, lr_scale = --fix-lr. Retain gains (active only on constraint violation)
        are taken from the balanced gated tuning of the scenario.
        """
        for sc in [s for s in self.args.scenarios if s in ('subset', 'class')]:
            g = tuned_params(sc, 'balanced')
            retain = {k: g[k] for k in ('Kp_r', 'Ki_r', 'Kd_r') if k in g}
            best = dict(Kp_f=self.args.fix_kp, Ki_f=0.0, Kd_f=0.0, lr_scale=self.args.fix_lr, **retain)
            for tg in C.TARGETS:
                p = os.path.join(C.OUT_ROOT, 'tuning', f'{sc}_{tg}_signedc.json')
                jdump(dict(best=best, source='fixed (pilot grid)', n_eval=0, wall_sec=0.0, best_J=None,
                           history=[], note='single gain set chosen from the pilot grid instead of GA+PSO tuning'), p)
                print(f"  ✓ {p}: {best}")

    def phase_std(self):
        """Transfer test on a standard (non-adapter) ResNet-18 (Section 4.8).

        Retain gains and the gated-PID gains are taken from the class-level tuning of the adapter model;
        Kp_f and the learning-rate scale of the signed controllers are re-selected per scope on a 3x3 pilot
        grid (Balanced target, 2 seeds), and the selected scale is applied to all methods. Scopes: 'fc'
        (classifier only) and 'l4' (layer4 + fc).
        """
        from rev import std_model as SM
        from rev.data import get_cache
        dev = self.device
        sd = os.path.join(C.OUT_ROOT, 'std'); os.makedirs(sd, exist_ok=True)
        mp = os.path.join(sd, 'std_resnet18.pth')
        if os.path.exists(mp):
            m = SM.build_std(dev, pretrained=False)
            m.load_state_dict(torch.load(mp, map_location=dev, weights_only=True)); m.eval()
        else:
            print('\nTraining standard ResNet-18 (layer4 + fc)')
            m, info = SM.train_std(dev, epochs=self.args.std_epochs)
            torch.save({k: v.cpu() for k, v in m.state_dict().items()}, mp)
            jdump(info, os.path.join(sd, 'std_train_info.json'))
        items, test_items = self.train_items, list_split('test')
        y_tr = torch.tensor([y for _, y in items]); y_te = torch.tensor([y for _, y in test_items])
        full = {k: v.detach().clone() for k, v in m.state_dict().items()}   # copy, not a reference
        methods = {'signed_p_c': ('_signedc', SIGNED_C_VARIANTS['signed_p_c']),
                   'signed_bang_bang_c': ('_signedc', SIGNED_C_VARIANTS['signed_bang_bang_c']),
                   'pid': ('', {})}
        for scope in self.args.std_scopes:
            m.load_state_dict(full)
            SM.attach_scope(m, scope, dev, items, test_items)
            orig = head_state(m)
            group = f'std2_{scope}'
            if scope == 'fc':
                cp = os.path.join(C.OUT_ROOT, 'cache', 'std_fc.pt')
                if os.path.exists(cp):
                    cc = torch.load(cp, map_location='cpu', weights_only=True)
                else:
                    print('  std/fc feature cache')
                    cc = dict(tr=SM.make_cache(m, 'fc', items, range(len(items)), dev),
                              te=SM.make_cache(m, 'fc', test_items, range(len(test_items)), dev))
                    os.makedirs(os.path.dirname(cp), exist_ok=True); torch.save(cc, cp)
            # gain selection: Balanced target, 2 seeds, K_P x LR-scale grid
            sel_p = os.path.join(sd, f'pilot_{scope}.json')
            chosen = json.load(open(sel_p))['chosen'] if os.path.exists(sel_p) else None
            seeds_all = self.args.small_seeds
            plan = ([('pilot', self.args.small_seeds[:2])] if chosen is None else []) + [('main', seeds_all)]
            for stage, seeds in plan:
              if stage == 'main' and chosen is None:
                  chosen = self._std_choose(sd, scope)
              for seed in seeds:
                  split = make_split('class', seed, items)
                  if scope == 'fc':
                      tc = dict(feats=cc['tr'], labels=y_tr); te = dict(feats=cc['te'], labels=y_te)
                  else:
                      need = sorted(set(split['monitor_forget']) | set(split['monitor_retain'])
                                    | set(split['fisher_forget']) | set(split['fisher_retain']))
                      tc = dict(feats=SM.SparseFeats(need, SM.make_cache(m, 'l4', items, need, dev)), labels=y_tr)
                      te = dict(feats=None, labels=y_te)
                  self._ctx.clear()
                  ctx = Context(m, 'class', seed, dev, mode=self.args.mode if scope == 'fc' else 'images',
                                train_cache=tc, test_cache=te, train_items=items)
                  if scope == 'fc':
                      load_head_state(m, orig)
                      jdump(report(m, ctx), os.path.join(sd, f'original_report_fc_s{seed}.json'))
                  tgs = ['balanced'] if stage == 'pilot' else self.args.targets
                  cells = ([(kp, lr) for kp in (1.5, 3.0, 6.0) for lr in (0.03, 0.1, 0.3)] if stage == 'pilot'
                           else [None])
                  for tg in tgs:
                      T_f, T_r = C.TARGETS[tg]
                      for cell in cells:
                       for name, (tag, ov) in methods.items():
                          if stage == 'pilot' and name != 'signed_p_c':
                              continue
                          gname = group if stage == 'main' else f'{group}_pilot'
                          mname = name if stage == 'main' else f'{name}_kp{cell[0]:g}_lr{cell[1]:g}'
                          path = run_path(gname, 'class', mname, tg, seed)
                          if os.path.exists(path) and not self.args.force:
                              continue
                          load_head_state(m, orig); set_seed(seed)
                          ctx.forget_src.reseed(seed * 2 + 1); ctx.retain_src.reseed(seed * 2 + 2)
                          gains = tuned_params('class', tg, tag)
                          extra = dict(log_report_every=10 if scope == 'fc' else 10 ** 9)
                          if scope == 'l4':
                              extra['lr_adapter'] = 0.0008          # layer4 forget learning rate = shared-layer learning rate
                          if stage == 'pilot':
                              extra.update(Kp_f=cell[0], lr_scale=cell[1])
                          else:
                              extra['lr_scale'] = chosen['lr_scale']           # same LR scale for all methods
                              if name.startswith('signed'):
                                  extra['Kp_f'] = chosen['Kp_f']
                          cfg = PIDConfig(**{**asdict(PIDConfig()), **gains, **ov, **extra})
                          t0 = time.time()
                          res = PIDUnlearner(m, ctx, T_f, T_r, cfg).run(
                              self.args.max_iter, report_fn=(lambda: self.compact(ctx)) if scope == 'fc' else None)
                          rec = dict(group=gname, scenario='class', method=mname, target=tg, seed=seed, T_f=T_f, T_r=T_r,
                                     wall_sec=time.time() - t0, max_iter=self.args.max_iter, mode='images',
                                     final=report(m, ctx), control=control_metrics(res['history'], T_f, T_r), **res)
                          jdump(rec, path)
                          f = rec['final']
                          print(f"  ✓ {gname}/{mname}/{tg}/s{seed}: forget={f['forget_acc']:.3f} "
                                f"test_fcls={f['test_forget_class_acc']:.3f} test_other={f['test_other_classes_acc']:.3f} "
                                f"({rec['wall_sec']:.0f}s)")
            m.load_state_dict(full)

    def _std_choose(self, sd, scope):
        from rev_process import process_metrics
        R = [json.load(open(p)) for p in glob.glob(os.path.join(C.OUT_ROOT, 'runs', f'std2_{scope}_pilot', '**', '*.json'),
                                                    recursive=True)]
        rows = []
        for r in R:
            pm = process_metrics(r)
            kp = float(r['method'].split('_kp')[1].split('_lr')[0]); lr = float(r['method'].split('_lr')[1])
            rows.append(dict(Kp_f=kp, lr_scale=lr, seed=r['seed'], ss_abs=pm['ss_abs'], ss_std=pm['ss_std'],
                             undershoot=pm['undershoot'], reach=pm['reach_time'],
                             report_err=abs(r['final']['report_forget_acc'] - r['T_f'])))
        import pandas as pd
        raw = pd.DataFrame(rows)
        raw['not_reached'] = raw['reach'].isna().astype(float)
        df = raw.groupby(['Kp_f', 'lr_scale']).mean(numeric_only=True).drop(columns='seed')
        # selection rule: steady-state error (mean |e_f|, last 50 iterations) + ripple + 0.5 x transient undershoot, +1 per run that never reaches the target band
        df['score'] = df.ss_abs + df.ss_std + 0.5 * df.undershoot + df.not_reached
        best = df['score'].idxmin()
        chosen = dict(Kp_f=float(best[0]), lr_scale=float(best[1]))
        print(f"\n  PILOT std/{scope} (Balanced, 2 seeds):\n{df.round(4).to_string()}\n  -> selected: {chosen}")
        jdump(dict(chosen=chosen, rule='min(ss_abs + ss_std + 0.5*undershoot + fraction_not_reached)', table=df.reset_index().to_dict('records')),
              os.path.join(sd, f'pilot_{scope}.json'))
        return chosen

    # -- sign-restricted / feedback-optimization phases --
    def phase_r2pilot(self):
        """Pilot grid for dual_ascent_c (alpha_f) and adaptive_lr_c (gamma_f): subset, balanced, 2 seeds.

        Selection rule: min(ss_abs + ss_std + 0.5*undershoot + fraction not reaching the target band).
        The selected value is written to tuning/{sc}_{tg}_r2_{method}.json for all (subset, class) x targets.
        """
        import pandas as pd
        from rev_process import process_metrics
        sc, tg = 'subset', 'balanced'
        seeds = self.args.small_seeds[:2]
        base_gains = signedc_gains(sc, tg)
        raw, summ = [], []
        for method, (pname, tagc, grid) in R2_PILOT.items():
            rows = []
            for v in grid:
                name = f'{method}_{tagc}{v:g}'
                for seed in seeds:
                    self._safe(self.r2_run, 'r2pilot', sc, name, tg, seed, {**R2_VARIANTS[method], pname: v}, base_gains)
                    p = run_path('r2pilot', sc, name, tg, seed)
                    if not os.path.exists(p):
                        continue
                    with open(p) as f:
                        r = json.load(f)
                    pm = process_metrics(r)
                    rows.append(dict(method=method, param=pname, value=v, seed=seed, ss_abs=pm['ss_abs'],
                                     ss_std=pm['ss_std'], undershoot=pm['undershoot'], reach=pm['reach_time'],
                                     not_reached=float(np.isnan(pm['reach_time'])),
                                     report_forget=r['final']['report_forget_acc'],
                                     report_retain=r['final']['report_retain_acc'],
                                     test_other=r['final']['test_other_classes_acc']))
            if not rows:
                continue
            raw += rows
            df = pd.DataFrame(rows).groupby('value').mean(numeric_only=True).drop(columns='seed')
            df['score'] = df.ss_abs + df.ss_std + 0.5 * df.undershoot + df.not_reached
            best = float(df['score'].idxmin())
            print(f"\n  R2 PILOT {method} ({sc}/{tg}, seeds={seeds}):\n{df.round(4).to_string()}\n  -> selected {pname}={best:g}")
            for _, row in df.reset_index().iterrows():
                summ.append(dict(method=method, param=pname, selected=bool(row['value'] == best), **row.to_dict()))
            for sc_ in ('subset', 'class'):
                for tg_ in C.TARGETS:
                    p = os.path.join(C.OUT_ROOT, 'tuning', f'{sc_}_{tg_}_r2_{method}.json')
                    if os.path.exists(p) and not self.args.force:
                        continue
                    jdump(dict(best={**signedc_gains(sc_, tg_), pname: best}, source='r2 pilot grid', n_eval=0,
                               wall_sec=0.0, best_J=None, history=[],
                               note=f'{method}: {pname} selected from the pilot grid ({sc}/{tg}, seeds {seeds}); '
                                    f'other fields from the signedc setting'), p)
        if raw:
            od = os.path.join(C.OUT_ROOT, 'r2', 'pilot')
            os.makedirs(od, exist_ok=True)
            pd.DataFrame(summ).to_csv(os.path.join(od, 'pilot_summary.csv'), index=False)
            pd.DataFrame(raw).to_csv(os.path.join(od, 'pilot_raw.csv'), index=False)
            print(f"  -> {od}")

    def phase_r2(self):
        """signed_p_c_pos, dual_ascent_c, adaptive_lr_c: class & subset x 3 targets x seeds (C.SEEDS_MAIN)."""
        for sc in [s for s in self.args.scenarios if s in ('class', 'subset')]:
            for seed in self.args.seeds:
                for tg in self.args.targets:
                    for method in R2_METHODS:
                        self._safe(self._r2_main_run, sc, method, tg, seed)

    def _r2_main_run(self, sc, method, tg, seed):
        self.r2_run('r2', sc, method, tg, seed, R2_VARIANTS[method], r2_gains(sc, tg, method, self.args.quick))

    def phase_r2std(self):
        """Class-wise retain-constraint test: standard ResNet-18, 'l4' scope, class scenario.

        Reuses the settings selected by phase_std (pilot_l4.json: lr_scale, Kp_f) and the class signedc
        retain gains. Configurations: signed_p_cw @ nominal T_r | signed_p_cw @ T_r=0.95 | signed_p_c @ T_r=0.95.
        """
        from rev import std_model as SM
        dev = self.device
        mp = os.path.join(C.OUT_ROOT, 'std', 'std_resnet18.pth')
        if not os.path.exists(mp):
            mp = os.path.join(REAL_ROOT, 'std', 'std_resnet18.pth')
        sel = os.path.join(C.OUT_ROOT, 'std', 'pilot_l4.json')
        if not os.path.exists(sel):
            sel = os.path.join(REAL_ROOT, 'std', 'pilot_l4.json')
        if not (os.path.exists(mp) and os.path.exists(sel)):
            raise FileNotFoundError('std_resnet18.pth / pilot_l4.json not found; run --phase std (l4) first')
        chosen = json.load(open(sel))['chosen']
        print(f"  std l4 selected setting: {chosen}")
        m = SM.build_std(dev, pretrained=False)
        m.load_state_dict(torch.load(mp, map_location=dev, weights_only=True)); m.eval()
        items, test_items = self.train_items, list_split('test')
        y_tr = torch.tensor([y for _, y in items]); y_te = torch.tensor([y for _, y in test_items])
        full = {k: v.detach().clone() for k, v in m.state_dict().items()}
        SM.attach_scope(m, 'l4', dev, items, test_items)
        orig = head_state(m)
        group = 'r2std_l4'
        cfgs = [('signed_p_cw', None), ('signed_p_cw', R2_TR_OVERRIDE), ('signed_p_c', R2_TR_OVERRIDE)]

        def tname(tg, tr):
            return tg if tr is None else f'{tg}_tr{tr:g}'

        for seed in self.args.small_seeds:
            todo = [(tg, meth, tr) for tg in self.args.targets for meth, tr in cfgs
                    if self.args.force or not os.path.exists(run_path(group, 'class', meth, tname(tg, tr), seed))]
            if not todo:
                continue
            split = make_split('class', seed, items)
            need = sorted(set(split['monitor_forget']) | set(split['monitor_retain'])
                          | set(split['fisher_forget']) | set(split['fisher_retain']))
            tc = dict(feats=SM.SparseFeats(need, SM.make_cache(m, 'l4', items, need, dev)), labels=y_tr)
            te = dict(feats=None, labels=y_te)
            self._ctx.clear()
            ctx = Context(m, 'class', seed, dev, mode='images', train_cache=tc, test_cache=te, train_items=items)
            for tg, meth, tr in todo:
                T_f, T_r = C.TARGETS[tg]
                if tr is not None:
                    T_r = tr
                name = tname(tg, tr)
                path = run_path(group, 'class', meth, name, seed)
                try:
                    load_head_state(m, orig); set_seed(seed)
                    ctx.forget_src.reseed(seed * 2 + 1); ctx.retain_src.reseed(seed * 2 + 2)
                    gains = signedc_gains('class', tg)
                    extra = dict(log_report_every=10 ** 9, lr_adapter=0.0008, lr_scale=chosen['lr_scale'],
                                 Kp_f=chosen['Kp_f'])
                    cfg = PIDConfigR2(**{**asdict(PIDConfigR2()), **gains, **{**R2_VARIANTS, 'signed_p_c': SIGNED_C_VARIANTS['signed_p_c']}[meth], **extra})
                    t0 = time.time()
                    res = PIDUnlearner(m, ctx, T_f, T_r, cfg).run(self.args.max_iter)
                    rec = dict(group=group, scenario='class', method=meth, target=name, seed=seed, T_f=T_f, T_r=T_r,
                               tr_override=tr, nominal_target=tg, wall_sec=time.time() - t0,
                               max_iter=self.args.max_iter, mode='images', final=report(m, ctx),
                               control=control_metrics(res['history'], T_f, T_r), **res)
                    jdump(rec, path)
                    f = rec['final']
                    print(f"  ✓ {group}/{meth}/{name}/s{seed}: forget={f['forget_acc']:.3f} "
                          f"retain/class={['%.3f' % x for x in f['retain_per_class']]} "
                          f"test_fcls={f['test_forget_class_acc']:.3f} test_other={f['test_other_classes_acc']:.3f} "
                          f"({rec['wall_sec']:.0f}s)")
                except KeyboardInterrupt:
                    raise
                except Exception as e:
                    print(f"  ERROR: r2std {meth}/{name}/s{seed}: {e}")
                    traceback.print_exc()
                    with open(os.path.join(C.OUT_ROOT, 'errors.log'), 'a') as f:
                        f.write(f"{time.ctime()} r2std {meth}/{name}/s{seed}: {e}\n{traceback.format_exc()}\n")
        m.load_state_dict(full)

    # -- independent-seed evaluation phases (seeds 52-61; Sections 4.9-4.10) --
    def r3_run(self, group, scenario, name, target, seed, method, params=None, quick=False):
        """One run with PIDConfigR3 and deterministic augmentation; existing JSON is skipped (--force to redo).

        method: key of R3_OV; params: pilot cell (overrides the gain fields).
        """
        path = run_path(group, scenario, name, target, seed)

        def done():
            if not os.path.exists(path):
                return False
            try:
                with open(path) as f:
                    json.load(f)
                return True
            except Exception:
                print(f"  WARNING: corrupt/partial JSON, will be re-run: {path}")
                return False
        if not self.args.force and done():
            return
        if not getattr(self.args, 'claim', False):
            return self._r3_run_body(path, group, scenario, name, target, seed, method, params, quick)
        claim = path + '.claim'
        if not claim_acquire(claim):
            return
        try:
            if not self.args.force and done():     # another process may have finished it before the claim
                return
            return self._r3_run_body(path, group, scenario, name, target, seed, method, params, quick)
        finally:
            claim_release(claim)

    def _r3_run_body(self, path, group, scenario, name, target, seed, method, params, quick):
        T_f, T_r = resolve_target(target)
        ov, gains = r3_spec(method, scenario, target, quick, pilot=params is not None)
        if params:
            gains = {**gains, **params}
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
        ctx = self.ctx(scenario, seed, det=True)
        self.reset(ctx, seed)
        t0 = time.time()
        cfg = PIDConfigR3(**{**asdict(PIDConfigR3()), **gains, **ov})
        # pilot-cell / tuned parameters must not be overwritten by the overrides
        chk = dict(params or {})
        chk.update({k: gains[k] for k in R3_PILOT.get(R3_SEL_SRC.get(method, method), {}) if k in gains})
        for k, v in chk.items():
            assert getattr(cfg, k) == v, f'{method}: cfg.{k}={getattr(cfg, k)} != {v} (overridden)'
        u = PIDUnlearner(self.model, ctx, T_f, T_r, cfg)
        res = u.run(self.args.max_iter, report_fn=lambda: self.compact(ctx), verbose=self.args.verbose)
        wall = time.time() - t0
        rec = dict(group=group, scenario=scenario, method=name, base_method=method, target=target, seed=seed,
                   T_f=T_f, T_r=T_r, wall_sec=wall, max_iter=self.args.max_iter, mode=self.args.mode,
                   deterministic=True, r3_params=params or {},
                   final=report(self.model, ctx),
                   control=control_metrics(res['history'], T_f, T_r), **res)
        os.makedirs(os.path.dirname(model_path(group, scenario, name, target, seed)), exist_ok=True)
        mp_ = model_path(group, scenario, name, target, seed)
        torch.save(head_state(self.model), mp_ + '.tmp')
        os.replace(mp_ + '.tmp', mp_)
        jdump(rec, path)
        f = rec['final']
        print(f"  ✓ {group}/{scenario}/{name}/{target}/s{seed}: forget={f['forget_acc']:.3f} "
              f"retain={f['retain_acc']:.3f} test_fcls={f['test_forget_class_acc']:.3f} "
              f"test_other={f['test_other_classes_acc']:.3f}  ({wall:.0f}s)")

    def _r3_scenarios(self, allowed=('subset', 'class')):
        return [s for s in self.args.scenarios if s in allowed]

    def phase_r3pilot(self):
        """Pilot selection (subset, Balanced, seeds 42-43) with deterministic augmentation.

        The rule is the same for all methods: min(ss_abs + ss_std + 0.5*undershoot + fraction not
        reaching the target band), averaged over seeds per cell. Selections are written to
        tuning/{sc}_{tg}_r3_{method}.json; the summary to r3/pilot/pilot_summary.csv.
        """
        import pandas as pd
        from rev_process import process_metrics
        sc, tg = 'subset', 'balanced'
        seeds = self.args.r3pilot_seeds
        base_gains = signedc_gains(sc, tg)
        raw, summ = [], []
        for method, grid in R3_PILOT.items():
            if self.args.r3_methods and method not in self.args.r3_methods:
                continue
            rows = []
            for seed in seeds:
                for cell in r3_cells(method):
                    name = r3_cell_name(method, cell)
                    self._safe(self.r3_run, 'r3pilot', sc, name, tg, seed, method, cell, self.args.quick)
            for cell in r3_cells(method):
                name = r3_cell_name(method, cell)
                for seed in seeds:
                    pth = run_path('r3pilot', sc, name, tg, seed)
                    if not os.path.exists(pth):
                        continue
                    with open(pth) as f:
                        r = json.load(f)
                    pm = process_metrics(r)
                    rows.append(dict(method=method, cell=name, seed=seed, **cell, ss_abs=pm['ss_abs'],
                                     ss_std=pm['ss_std'], undershoot=pm['undershoot'], reach=pm['reach_time'],
                                     not_reached=float(np.isnan(pm['reach_time'])),
                                     report_forget=r['final']['report_forget_acc'],
                                     report_retain=r['final']['report_retain_acc'],
                                     test_other=r['final']['test_other_classes_acc']))
            if not rows:
                print(f"  WARNING: {method}: 0/{len(r3_cells(method)) * len(seeds)} pilot runs available; tuning not written")
                self._n_fail += 1
                continue
            expected = len(r3_cells(method)) * len(seeds)
            n_have = len(rows)
            complete = n_have >= expected
            raw += [dict(r_, complete=complete) for r_ in rows]
            keys = list(grid)
            df = pd.DataFrame(rows).groupby(keys).mean(numeric_only=True).drop(columns='seed')
            df['score'] = df.ss_abs + df.ss_std + 0.5 * df.undershoot + df.not_reached
            best = df['score'].idxmin()
            best = best if isinstance(best, tuple) else (best,)
            chosen = {k: float(v) for k, v in zip(keys, best)}
            print(f"\n  R3 PILOT {method} ({sc}/{tg}, seeds={seeds}):\n{df.round(4).to_string()}\n  -> selected {chosen}")
            for idx, row in df.iterrows():
                idx = idx if isinstance(idx, tuple) else (idx,)
                summ.append(dict(method=method, **dict(zip(keys, idx)),
                                 selected=bool(tuple(float(v) for v in idx) == tuple(chosen.values())),
                                 **{**row.to_dict(), 'complete': complete}))
            if not complete:
                print(f"  WARNING: {method}: {n_have}/{expected} pilot runs available; tuning not written")
                self._n_fail += 1
                continue
            for sc_ in ('subset', 'class'):
                for tg_ in C.TARGETS:
                    pth = os.path.join(C.OUT_ROOT, 'tuning', f'{sc_}_{tg_}_r3_{method}.json')
                    if os.path.exists(pth) and not self.args.force:
                        try:
                            with open(pth) as f:
                                old = json.load(f)['best']
                            if any(abs(float(old[k]) - chosen[k]) > 1e-12 for k in keys):
                                print(f"  WARNING: {method}: {os.path.basename(pth)} existing selection differs from the full-data "
                                      f"computation (file has {{{', '.join(f'{k}: {old.get(k)}' for k in keys)}}}, "
                                      f"now {chosen}); file NOT modified (use --force to overwrite)")
                        except Exception as e:
                            print(f"  WARNING: {method}: {os.path.basename(pth)} could not be read/compared: {e}")
                        continue
                    jdump(dict(best={**signedc_gains(sc_, tg_), **chosen}, source='r3 pilot grid', n_eval=0,
                               wall_sec=0.0, best_J=None, history=[], rule=R3_SELECT_RULE,
                               note=f'{method}: {chosen} selected from the pilot grid ({sc}/{tg}, seeds {seeds}, r3 environment); '
                                    f'other fields from the signedc setting'), pth)
        if raw:
            od = os.path.join(C.OUT_ROOT, 'r3', 'pilot')
            os.makedirs(od, exist_ok=True)
            pd.DataFrame(summ).to_csv(os.path.join(od, 'pilot_summary.csv'), index=False)
            pd.DataFrame(raw).to_csv(os.path.join(od, 'pilot_raw.csv'), index=False)
            print(f"  -> {od}")

    def _r3_walk(self, jobs):
        """Run the job list; with --claim, each process uses its own permutation (--claim-shuffle, default pid)."""
        if getattr(self.args, 'claim', False):
            sd = self.args.claim_shuffle if self.args.claim_shuffle is not None else os.getpid()
            jobs = list(jobs)
            random.Random(sd).shuffle(jobs)
            print(f"  claim mode: {len(jobs)} jobs, shuffle seed={sd}")
        for j in jobs:
            self._safe(self.r3_run, *j)

    def phase_r3bridge(self):
        """Bridge runs: signed_p_c, class, 3 targets, seeds 42-43 (quantifies the environment difference to the main runs)."""
        jobs = []
        for sc in self._r3_scenarios(('class',)):
            for seed in self.args.r3bridge_seeds:
                for tg in self.args.targets:
                    jobs.append(('r3bridge', sc, 'signed_p_c', tg, seed, 'signed_p_c', None, self.args.quick))
        self._r3_walk(jobs)

    def phase_r3(self):
        """Independent-seed evaluation (seeds 52-61; Sections 4.9-4.10): 17 methods (+ signed_p_c_sel) x {subset, class} x 3 targets x seeds 52-61; pilot selections are read automatically."""
        methods = r3_main_methods(self.args.quick)
        if self.args.r3_methods:
            methods = [m for m in methods if m in self.args.r3_methods]
        print(f"  r3 methods ({len(methods)}): {methods}")
        jobs = []
        for sc in self._r3_scenarios():
            for seed in self.args.r3_seeds:
                for tg in self.args.targets:
                    for m in methods:
                        jobs.append(('r3', sc, m, tg, seed, m, None, self.args.quick))
        self._r3_walk(jobs)

    def phase_r3fid(self):
        """Fidelity runs: class x 3 targets x seeds 42-46 x 8 methods; heads are saved under models/r3fid/class/..."""
        methods = [m for m in R3_FID_METHODS if not self.args.r3_methods or m in self.args.r3_methods]
        jobs = []
        for sc in self._r3_scenarios(('class',)):
            for seed in self.args.r3fid_seeds:
                for tg in self.args.targets:
                    for m in methods:
                        jobs.append(('r3fid', sc, m, tg, seed, m, None, self.args.quick))
        self._r3_walk(jobs)

    def phase_pilot(self):
        """Quick feasibility check (no GA+PSO): small Kp_f x LR grid for one scenario/target, 2 seeds.

        Retain gains come from the existing (gated) tuning; forget gains from the grid.
        """
        from rev_process import process_metrics
        sc, tg, m = self.args.pilot_scenario, self.args.pilot_target, self.args.pilot_method
        base = {**SIGNED_VARIANTS, **SIGNED_C_VARIANTS,
                'pid': {}, 'bang_bang_hi': dict(controller='bang_bang', bang_amp=1.8)}[m]
        seeds = self.args.small_seeds[:2]
        rows = []
        for kp in self.args.pilot_kp:
            for lr in self.args.pilot_lr:
                ov = {**base, 'lr_scale': lr}
                if m.startswith('signed'):
                    ov.update(Kp_f=kp, Ki_f=0.0, Kd_f=0.0)
                name = f'{m}_kp{kp:g}_lr{lr:g}'
                for seed in seeds:
                    self._safe(self.controller_run, 'pilot', sc, name, tg, seed, 'pid', ov)
                    p = run_path('pilot', sc, name, tg, seed)
                    if os.path.exists(p):
                        with open(p) as f:
                            r = json.load(f)
                        pm = process_metrics(r)
                        rows.append(dict(Kp_f=kp, lr_scale=lr, seed=seed, a_f=r['final']['report_forget_acc'],
                                         a_r=r['final']['report_retain_acc'],
                                         other=r['final']['test_other_classes_acc'],
                                         ss_bias=pm['ss_bias'], ss_std=pm['ss_std'], reach=pm['reach_time'],
                                         undershoot=pm['undershoot']))
        if rows:
            import pandas as pd
            df = pd.DataFrame(rows).groupby(['Kp_f', 'lr_scale']).mean(numeric_only=True).drop(columns='seed')
            T_f, T_r = resolve_target(tg)
            print(f"\n  PILOT  {sc}/{tg}  (T_f={T_f}, T_r={T_r})  method={m}  seeds={seeds}  mode={self.args.mode}")
            print(df.round(3).to_string())
            out = os.path.join(C.OUT_ROOT, 'pilot', f'{sc}_{tg}_{m}_{self.args.mode}.csv')
            os.makedirs(os.path.dirname(out), exist_ok=True)
            df.to_csv(out)
            print(f"  -> {out}")

    def phase_sweep(self):
        """Target sweep; gains are those tuned on the balanced target only (one tuning, many targets)."""
        m = self.args.sweep_method
        if m in SIGNED_C_VARIANTS:
            ov, tag = SIGNED_C_VARIANTS[m], '_signedc'
        elif m in SIGNED_VARIANTS:
            ov, tag = SIGNED_VARIANTS[m], '_signed'
        else:
            ov, tag = {'pid': {}, 'bang_bang_hi': dict(controller='bang_bang', bang_amp=1.8)}[m], ''
        for sc in [s for s in self.args.scenarios if s in ('subset', 'class')]:
            for seed in self.args.small_seeds:
                for tf in SWEEP_TF:
                    self._safe(self.controller_run, 'sweep', sc, m, sweep_name(tf, SWEEP_TR_1D), seed, 'pid',
                               ov, None, tag, 'balanced')
        if 'subset' in self.args.scenarios:
            for seed in self.args.small_seeds[:3]:
                for tf in SWEEP_2D_TF:
                    for tr in SWEEP_2D_TR:
                        self._safe(self.controller_run, 'sweep2d', 'subset', m, sweep_name(tf, tr), seed, 'pid',
                                   ov, None, tag, 'balanced')

    def phase_generalization(self):
        for seed in self.args.small_seeds:
            for tg in self.args.targets:
                for kind in ('pid', 'lv'):
                    self._safe(self.controller_run, 'generalization', 'class_heli', kind, tg, seed, kind,
                               None, 'class')
                # proposed method: gains selected on the drone (class) scenario are transferred unchanged
                self._safe(self.controller_run, 'generalization', 'class_heli', 'signed_p_c', tg, seed, 'pid',
                           SIGNED_C_VARIANTS['signed_p_c'], 'class', '_signedc')

    def phase_baselines(self):
        for sc in [s for s in self.args.scenarios if s != 'class_heli']:
            for seed in self.args.small_seeds:
                for name in list(ITERATIVE) + ['ssd']:
                    self._safe(self.baseline_run, sc, name, seed)

    def baseline_run(self, sc, name, seed):
        path = run_path('baselines', sc, name, 'all', seed)
        if os.path.exists(path) and not self.args.force:
            return
        ctx = self.ctx(sc, seed)
        t0 = time.time()
        cands = []
        if name == 'ssd':
            self.reset(ctx, seed)
            for ck in run_ssd(self.model, ctx):
                cands.append(dict(hp=dict(alpha=ck['iter'], lam=ck['lam'], selected_frac=round(ck['selected_frac'], 5),
                                           mean_beta=round(ck['mean_beta'], 4)), **ck))
            n_search = len(cands)
        else:
            iters = self.args.baseline_iters
            for lr in LR_GRID[name]:
                self.reset(ctx, seed)
                for ck in run_iterative(self.model, ctx, name, lr, iters, self.args.ckpt_every, seed):
                    cands.append(dict(hp=dict(lr=lr, iter=ck['iter']), **ck))
            n_search = len(LR_GRID[name])
        wall = time.time() - t0
        # report for every candidate (cheap) + per-target selection (using the monitoring split only)
        for c in cands:
            load_head_state(self.model, c['state'])
            c['report'] = self.compact(ctx)
        selected = {}
        for tg, (T_f, T_r) in C.TARGETS.items():
            best = min(cands, key=lambda c: tracking_cost(c['a_f'], c['a_r'], T_f, T_r))
            load_head_state(self.model, best['state'])
            selected[tg] = dict(hp=best['hp'], monitor=dict(a_f=best['a_f'], a_r=best['a_r']),
                                final=report(self.model, ctx))
            mp = model_path('baselines', sc, name, tg, seed)
            os.makedirs(os.path.dirname(mp), exist_ok=True)
            torch.save(best['state'], mp)
        rec = dict(group='baselines', scenario=sc, method=name, seed=seed, wall_sec=wall,
                   n_search_runs=n_search, n_candidates=len(cands),
                   candidates=[dict(hp=c['hp'], a_f=c['a_f'], a_r=c['a_r'], report=c['report']) for c in cands],
                   selected=selected)
        load_head_state(self.model, self.orig_head)
        jdump(rec, path)
        s = selected['balanced']['final']
        print(f"  ✓ baselines/{sc}/{name}/s{seed}: [balanced selection {selected['balanced']['hp']}] "
              f"forget={s['forget_acc']:.3f} retain={s['retain_acc']:.3f} ({wall:.0f}s)")

    def phase_retrain(self):
        for sc in self.args.scenarios:
            for seed in self.args.small_seeds:
                self._safe(self.retrain_run, sc, seed)

    def retrain_run(self, sc, seed):
        path = run_path('retrain', sc, 'retrain', 'none', seed)
        if os.path.exists(path) and not self.args.force:
            return
        ctx = self.ctx(sc, seed)
        print(f"\nretrain {sc}/s{seed}")
        m, info = retrain(ctx, seed, epochs=self.args.retrain_epochs)
        tag = f'retrain_{sc}_s{seed}'
        tc = get_cache(m, tag, 'train', self.device)
        te = get_cache(m, tag, 'test', self.device)
        rep = report(m, ctx, train_cache=tc, test_cache=te)
        mp = model_path('retrain', sc, 'retrain', 'none', seed)
        os.makedirs(os.path.dirname(mp), exist_ok=True)
        torch.save({k: v.cpu() for k, v in m.state_dict().items()}, mp)
        jdump(dict(group='retrain', scenario=sc, method='retrain', seed=seed, final=rep,
                   cache_tag=tag, **info), path)
        print(f"  ✓ retrain/{sc}/s{seed}: forget={rep['forget_acc']:.3f} retain={rep['retain_acc']:.3f} "
              f"test_fcls={rep['test_forget_class_acc']:.3f} ({info['wall_sec']:.0f}s)")
        del m
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    _n_fail = 0

    def _safe(self, fn, *a):
        try:
            fn(*a)
        except KeyboardInterrupt:
            raise
        except Exception as e:
            self._n_fail += 1
            print(f"  ERROR: {fn.__name__}{a}: {e}")
            traceback.print_exc()
            with open(os.path.join(C.OUT_ROOT, 'errors.log'), 'a') as f:
                f.write(f"{time.ctime()} {fn.__name__}{a}: {e}\n{traceback.format_exc()}\n")
            if any(s in str(e) for s in ('CUDA error', 'cuDNN error', 'CUDNN_STATUS', 'CUBLAS_STATUS')):  # corrupted GPU context: later runs would fail too, so exit immediately
                print("  CUDA context corrupted; exiting with rc=3 (the launcher chain restarts the process)", flush=True)
                os._exit(3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', required=True,
                    choices=['prepare', 'tune', 'main', 'baselines', 'retrain', 'ablations',
                             'generalization', 'sweep', 'pilot', 'fixgains', 'std', 'r2pilot', 'r2', 'r2std',
                             'r3pilot', 'r3bridge', 'r3', 'r3fid', 'all'])
    ap.add_argument('--r3-seeds', type=int, nargs='+', default=R3_SEEDS)
    ap.add_argument('--r3pilot-seeds', type=int, nargs='+', default=R3_PILOT_SEEDS)
    ap.add_argument('--r3bridge-seeds', type=int, nargs='+', default=R3_BRIDGE_SEEDS)
    ap.add_argument('--r3fid-seeds', type=int, nargs='+', default=R3_FID_SEEDS)
    ap.add_argument('--r3-methods', nargs='+', default=None, help='restrict the r3 phases to these methods/pilot families (for testing)')
    ap.add_argument('--std-scopes', nargs='+', default=['fc', 'l4'])
    ap.add_argument('--std-epochs', type=int, default=6)
    ap.add_argument('--fix-kp', type=float, default=3.0)
    ap.add_argument('--fix-lr', type=float, default=2.0)
    ap.add_argument('--c-variants', nargs='+', default=['signed_p_c', 'signed_bang_bang_c'],
                    help="constraint-semantics signed variants to run in the main experiment")
    ap.add_argument('--tune-budget', choices=['full', 'small'], default='full')
    ap.add_argument('--tune-only', nargs='+', default=None,
                    help="only these tuning labels: gated signed signedc")
    ap.add_argument('--pilot-scenario', default='subset')
    ap.add_argument('--pilot-target', default='balanced')
    ap.add_argument('--pilot-method', default='signed_pid_c')
    ap.add_argument('--pilot-kp', type=float, nargs='+', default=[1.5, 3.0, 6.0])
    ap.add_argument('--pilot-lr', type=float, nargs='+', default=[1.0, 2.0, 4.0])
    ap.add_argument('--sweep-method', default='signed_p_c',
                    choices=['signed_pid_c', 'signed_p_c', 'signed_bang_bang_c', 'signed_pid', 'signed_p',
                             'signed_bang_bang', 'pid', 'bang_bang_hi'])
    ap.add_argument('--scenarios', nargs='+', default=['subset', 'class', 'class_heli'])
    ap.add_argument('--targets', nargs='+', default=list(C.TARGETS))
    ap.add_argument('--seeds', type=int, nargs='+', default=C.SEEDS_MAIN)
    ap.add_argument('--small-seeds', type=int, nargs='+', default=C.SEEDS_SMALL)
    ap.add_argument('--max-iter', type=int, default=C.MAX_ITER)
    ap.add_argument('--baseline-iters', type=int, default=300)
    ap.add_argument('--ckpt-every', type=int, default=25)
    ap.add_argument('--retrain-epochs', type=int, default=8)
    ap.add_argument('--mode', choices=['images', 'features'], default='images',
                    help="update batches: augmented images (as in the paper) or the feature cache")
    ap.add_argument('--quick', action='store_true', help='smoke test: 2 seeds, short runs')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--claim', action='store_true',
                    help='r3 phases: one atomic .claim file per run; N processes can share the work with the same command')
    ap.add_argument('--claim-shuffle', type=int, default=None,
                    help='job-list permutation seed used with --claim (default: pid)')
    ap.add_argument('--verbose', action='store_true')
    args = ap.parse_args()
    if args.quick:
        args.seeds, args.small_seeds = args.seeds[:2], args.small_seeds[:2]
        args.r3_seeds, args.r3pilot_seeds = args.r3_seeds[:2], args.r3pilot_seeds[:2]
        args.r3bridge_seeds, args.r3fid_seeds = args.r3bridge_seeds[:2], args.r3fid_seeds[:2]
        args.max_iter, args.baseline_iters, args.ckpt_every, args.retrain_epochs = 40, 50, 10, 2
        C.OUT_ROOT = os.path.join(C.OUT_ROOT, 'quick')
    os.makedirs(C.OUT_ROOT, exist_ok=True)
    with open(os.path.join(C.OUT_ROOT, 'last_command.txt'), 'a') as f:
        f.write(time.ctime() + '  ' + ' '.join(sys.argv) + '\n')

    if args.phase.startswith('r3'):          # log of the r3 phases: rev_results/r3/logs/
        ld = os.path.join(C.OUT_ROOT, 'r3', 'logs')
        os.makedirs(ld, exist_ok=True)
        lf = open(os.path.join(ld, f"{args.phase}_{time.strftime('%Y%m%d_%H%M%S')}.log"), 'a', encoding='utf-8',
                  buffering=1)

        class _Tee:
            def __init__(self, *streams):
                self.streams = streams

            def write(self, x):
                for st in self.streams:
                    try:
                        st.write(x)
                    except Exception:
                        pass

            def flush(self):
                for st in self.streams:
                    try:
                        st.flush()
                    except Exception:
                        pass

        sys.stdout, sys.stderr = _Tee(sys.__stdout__, lf), _Tee(sys.__stderr__, lf)
        print(' '.join(sys.argv))

    R = Runner(args)
    phases = (['prepare', 'tune', 'main', 'baselines', 'retrain', 'ablations', 'generalization']
              if args.phase == 'all' else [args.phase])
    for ph in phases:
        print(f"\n{'=' * 80}\n{ph.upper()}\n{'=' * 80}")
        t0 = time.time()
        getattr(R, f'phase_{ph}')()
        print(f"  {ph}: {(time.time() - t0) / 60:.1f} min")
    if R._n_fail:
        print(f"  ERROR: {R._n_fail} run(s) failed")
    sys.exit(1 if R._n_fail and args.phase.startswith('r3') else 0)


if __name__ == '__main__':
    main()
