"""Shared helpers for rev_r3_analysis.py: record loading, extra metrics, and plot styles."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path.insert(0, HERE)
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

import numpy as np
import pandas as pd

from rev_paper import fmt, run_rows          # noqa: F401  (fmt: "m ± h" format)
from rev_process import BAND, ci, load, paired_tests, process_metrics, traj   # noqa: F401

TORDER = ['conservative', 'balanced', 'aggressive']
TARGETS = {'conservative': (0.40, 0.80), 'balanced': (0.30, 0.70), 'aggressive': (0.20, 0.60)}

# Methods expected in the analysis (table order)
METHOD_ORDER = ['signed_p_c', 'signed_p_c_sel', 'signed_bang_bang_c', 'pid', 'bang_bang_hi', 'bang_bang',
                'signed_p_c_pos', 'dual_ascent_c', 'adaptive_lr_c', 'signed_dual_c', 'pi_lag_c', 'pi_lag_pos_c',
                'rprop_c', 'signed_p_c_mr', 'signed_bang_bang_c_mr', 'signed_dual_c_mr', 'pi_lag_c_mr',
                'rprop_c_mr', 'signed_p_always', 'lv']
# Signed (bidirectional) laws, used for the offset criterion and the proportional-superiority rule
SIGNED_BASE = ['signed_p_c', 'signed_bang_bang_c', 'signed_dual_c', 'pi_lag_c', 'rprop_c', 'signed_p_c_sel',
               'signed_p_always']
SIGNED_ALTS = ['signed_bang_bang_c', 'signed_dual_c', 'pi_lag_c', 'rprop_c', 'signed_p_c_sel',
               'signed_bang_bang_c_mr', 'signed_dual_c_mr', 'pi_lag_c_mr', 'rprop_c_mr']
PRIMARY_KEYS = ['abs_err', 'ss_bias', 'ss_std', 'reach_time', 'undershoot', 'crossings_tail', 'retain_viol_frac']
EXTRA_KEYS = ['iae_post', 'maxdev_post', 'settle_time', 'settled']
LOWER_BETTER = {'abs_err', 'ss_std', 'reach_time', 'undershoot', 'crossings_tail', 'retain_viol_frac', 'iae_post',
                'maxdev_post', 'settle_time'}      # ss_bias: smaller |mean| is better; settled: larger is better

# Test mode: group 'r2' reads the 'main' + 'r2' records as if they were the primary group
SOURCES = {'r3': ['r3'], 'r2': ['main', 'r2']}

STYLE = {
    'signed_p_c': ('Signed P', '#b2182b', '-'),
    'signed_p_c_sel': ('Signed P, pilot-selected', '#d6604d', '-'),
    'signed_p_c_pos': ('Signed P, sign-restricted', '#ef8a62', '--'),
    'dual_ascent_c': ('One-sided dual ascent', '#762a83', '-.'),
    'adaptive_lr_c': ('Adaptive learning rate', '#e6ab02', ':'),
    'signed_dual_c': ('Signed dual ascent', '#1b9e77', '-'),
    'pi_lag_c': ('Signed PI-Lagrangian', '#2166ac', '--'),
    'pi_lag_pos_c': ('One-sided PI-Lagrangian', '#7570b3', '-.'),
    'rprop_c': ('Rprop-type sign step', '#666666', ':'),
    'signed_bang_bang_c': ('Signed bang-bang', '#4d9221', '--'),
    'pid': ('Gated PID', '#2166ac', '-.'),
    'bang_bang_hi': ('Gated bang-bang (amp. 1.8)', '#8073ac', '--'),
    'bang_bang': ('Gated bang-bang (amp. 1.0)', '#e08214', ':'),
    'signed_p_always': ('Signed P, always-on retain', '#762a83', ':'),
    'signed_p': ('Signed P, always-on retain', '#762a83', ':'),
    'lv': ('LV-inspired', '#35978f', ':'),
}


def label_of(m):
    if m in STYLE:
        return STYLE[m][0]
    if m.endswith('_mr') and m[:-3] in STYLE:
        return STYLE[m[:-3]][0] + ', momentum reset'
    return m


def style_of(m):
    if m in STYLE:
        return STYLE[m][1], STYLE[m][2]
    if m.endswith('_mr') and m[:-3] in STYLE:
        return '#000000', '-'
    return '#444444', '-'


def parse_seeds(s):
    out = []
    for part in str(s).split(','):
        if '-' in part:
            a, b = part.split('-')
            out += list(range(int(a), int(b) + 1))
        elif part.strip():
            out.append(int(part))
    return out


def load_records(out, groups, seeds=None):
    """Load records for the given groups, one per (scenario, method, target, seed); later groups override earlier ones."""
    if isinstance(groups, str):
        groups = SOURCES.get(groups, [groups])
    d = {}
    for g in groups:
        for r in load(out, g):
            if seeds is not None and r['seed'] not in seeds:
                continue
            d[(r['scenario'], r['method'], r['target'], r['seed'])] = r
    return list(d.values())


def extra_metrics(r):
    """Extra metrics: post-reach IAE and max |e_f|, relearning mass (plain and nu-weighted), and momentum-reset count."""
    h, T_f = r['history'], r['T_f']
    it = np.asarray(h['iter'], float)
    af = np.asarray(h['a_f'], float)
    e = af - T_f
    idx = np.where(af <= T_f + BAND)[0]
    if len(idx):
        post = np.abs(e[idx[0]:])
        iae, mx = float(post.mean()), float(post.max())
    else:
        iae = mx = np.nan
    b = h.get('b_f')
    if b is None or np.all(np.isnan(np.asarray(b, float))):
        b = h.get('u_f')
    mass = mass_nu = mass_nu_ratio = np.nan
    if b is not None:
        b = np.asarray(b, float)
        nu = np.asarray(h['lr_mult'], float) if 'lr_mult' in h else np.ones_like(b)   # nu = 1 if lr_mult is absent
        neg, posv = np.clip(-b, 0, None), np.clip(b, 0, None)
        pos = np.nansum(posv)
        mass = float(np.nansum(neg) / pos) if pos > 0 else np.nan
        mass_nu = float(np.nansum(neg * nu))                       # Σ|b⁻|·ν
        pnu = np.nansum(posv * nu)
        mass_nu_ratio = float(mass_nu / pnu) if pnu > 0 else np.nan
    # Momentum-reset count: history['mom_resets'] is cumulative (take the last value); NaN if absent (only meaningful for _mr methods)
    mr = np.nan
    v = h.get('mom_resets')
    if v is not None and len(v):
        mr = float(np.asarray(v, float)[-1])
    elif 'mom_resets' in r:
        mr = float(r['mom_resets'])
    return dict(iae_post=iae, maxdev_post=mx, relearn_mass=mass, relearn_mass_nu=mass_nu,
                relearn_mass_nu_ratio=mass_nu_ratio, mom_resets=mr)


def run_frame(R):
    df = run_rows(R)
    ex = pd.DataFrame([extra_metrics(r) for r in R])
    df = pd.concat([df.reset_index(drop=True), ex], axis=1)
    df['settled'] = df['settled'].astype(float)
    return df


def order_methods(ms):
    ms = list(dict.fromkeys(ms))
    return sorted(ms, key=lambda m: (METHOD_ORDER.index(m) if m in METHOD_ORDER else 99, m))


def md_table(df, floatfmt='.3f'):
    try:
        return df.to_markdown(index=False, floatfmt=floatfmt)
    except ImportError:
        return '```\n' + df.to_string(index=False) + '\n```'


def save_fig(fig, S, name):
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(S, f'{name}.{ext}'), dpi=300, bbox_inches='tight')
    import matplotlib.pyplot as plt
    plt.close(fig)
