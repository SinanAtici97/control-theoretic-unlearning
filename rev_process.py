"""Trajectory (process) analysis: how each controller settles onto the target band.

  python rev_process.py                     # PNG + CSV + process.md under <out>/process/
  python rev_process.py --out ./rev_results

Process metrics (monitoring-split trajectory, every iteration; target band = +/-0.05):
  reach_time      first iteration with a_f <= T_f + band (entry into the band from above)
  settle_time     first iteration from which |a_f - T_f| <= band holds until the end
  undershoot      max(0, T_f - min_{k >= reach} a_f)  (transient undershoot below the target)
  ss_bias, ss_std mean and std of a_f - T_f over the last 50 iterations (steady-state bias, ripple)
  in_band_tail    fraction of the last 100 iterations inside the band
  duty_tail       fraction of the last 100 iterations with a forget step (chattering indicator)
  forget_steps    total number of forget steps (control effort)
  retain_viol_frac fraction of iterations with a_r < T_r;  retain_min
  gen_gap         mean absolute difference between a_f on the report split and on the monitoring split
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

TARGETS = {'conservative': (0.40, 0.80), 'balanced': (0.30, 0.70), 'aggressive': (0.20, 0.60)}
TORDER = ['conservative', 'balanced', 'aggressive']
TLABEL = {'conservative': 'Conservative (T_f=0.40, T_r=0.80)', 'balanced': 'Balanced (T_f=0.30, T_r=0.70)',
          'aggressive': 'Aggressive (T_f=0.20, T_r=0.60)'}
COLORS = {'pid': '#1f5fa8', 'bang_bang': '#d9822b', 'lv': '#2e8b57', 'open_loop_neggrad': '#8b1e3f',
          'pid_old_masking': '#7a5195', 'pid_no_fisher': '#c44e52', 'pid_no_layer_tgt': '#55a868',
          'pid_fixed_gains': '#8c8c8c', 'lv_layer_tgt': '#64b5cd', 'lv_no_fisher': '#ccb974',
          'pid_bang_bang': '#d9822b', 'retrain': '#000000', 'bang_bang_hi': '#b8860b',
          'signed_pid': '#6a0dad', 'signed_p': '#e377c2', 'signed_bang_bang': '#17becf', 'signed_pid_no_fisher': '#c44e52',
          'signed_pid_c': '#4b0082', 'signed_p_c': '#d62728', 'signed_bang_bang_c': '#2ca02c', 'signed_pid_c_no_fisher': '#ff7f0e'}
NAMES = {'pid': 'PID', 'bang_bang': 'Bang-bang gate', 'lv': 'LV', 'open_loop_neggrad': 'Open-loop NegGrad',
         'pid_old_masking': 'PID, old masking', 'pid_no_fisher': 'PID, no Fisher',
         'pid_no_layer_tgt': 'PID, no layer targeting', 'pid_fixed_gains': 'PID, fixed gains',
         'lv_layer_tgt': 'LV + layer targeting', 'lv_no_fisher': 'LV, no Fisher', 'pid_bang_bang': 'Bang-bang gate', 'bang_bang_hi': 'Bang-bang gate, amp 1.8',
         'signed_pid': 'Signed PID', 'signed_p': 'Signed P', 'signed_bang_bang': 'Signed bang-bang',
         'signed_pid_no_fisher': 'Signed PID, no Fisher',
         'signed_pid_c': 'Signed PID (constraint retain)', 'signed_p_c': 'Signed P (constraint retain)',
         'signed_bang_bang_c': 'Signed bang-bang (constraint retain)',
         'signed_pid_c_no_fisher': 'Signed PID (constraint), no Fisher',
         'signed_p_c_no_fisher': 'Signed P (constraint), no Fisher'}
BAND = 0.05


def load(out, group):
    return [json.load(open(p)) for p in glob.glob(os.path.join(out, 'runs', group, '**', '*.json'), recursive=True)]


def process_metrics(r):
    T_f, T_r = r['T_f'], r['T_r']
    h = r['history']
    it = np.asarray(h['iter'], float); af = np.asarray(h['a_f'], float); ar = np.asarray(h['a_r'], float)
    e = af - T_f
    idx = np.where(af <= T_f + BAND)[0]
    reach = float(it[idx[0]]) if len(idx) else np.nan
    under = float(max(0.0, T_f - af[idx[0]:].min())) if len(idx) else 0.0
    inside = np.abs(e) <= BAND
    settle = np.nan
    if inside[-1]:
        j = len(inside) - 1
        while j > 0 and inside[j - 1]:
            j -= 1
        settle = float(it[j])
    tail50, tail100 = e[-50:], slice(-100, None)
    fs = np.asarray(h.get('forget_step', [np.nan] * len(af)), float)
    rep = r.get('report_history', [])
    gap = np.nan
    if rep:
        m = {int(k): v for k, v in zip(h['iter'], af)}
        d = [abs(x['report_forget_acc'] - m[x['iter']]) for x in rep if x['iter'] in m]
        gap = float(np.mean(d)) if d else np.nan
    s_ = np.sign(e[len(e) // 2:]); s_ = s_[s_ != 0]
    cross = int(np.sum(s_[1:] != s_[:-1])) if len(s_) > 1 else 0
    rl = np.asarray(h.get('relearn_step', [0] * len(af)), float)
    return dict(reach_time=reach, settle_time=settle, crossings_tail=cross,
                relearn_steps=float(rl.sum()), relearn_duty_tail=float(rl[tail100].mean()), settled=bool(not np.isnan(settle)),
                undershoot=under, ss_bias=float(tail50.mean()), ss_abs=float(np.abs(tail50).mean()),
                ss_std=float(tail50.std()), in_band_tail=float(inside[tail100].mean()),
                duty_tail=float(np.nanmean(fs[tail100])) if not np.all(np.isnan(fs)) else np.nan,
                forget_steps=float(np.nansum(fs)) if not np.all(np.isnan(fs)) else np.nan,
                retain_viol_frac=float((ar < T_r).mean()), retain_min=float(ar.min()), gen_gap=gap)


def ci(x):
    x = np.asarray([v for v in x if not np.isnan(v)], float)
    if len(x) == 0:
        return np.nan, np.nan, 0
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan
    return x.mean(), h, len(x)


def fmt(x):
    m, h, n = ci(x)
    if np.isnan(m):
        return '—'
    s = f"{m:.3f} ± {h:.3f}" if not np.isnan(h) else f"{m:.3f}"
    return s


def traj(recs, key):
    A = np.array([r['history'][key] for r in recs], float)
    m = A.mean(0)
    h = stats.t.ppf(0.975, len(A) - 1) * A.std(0, ddof=1) / np.sqrt(len(A)) if len(A) > 1 else np.zeros_like(m)
    return np.asarray(recs[0]['history']['iter']), m, h


def band_plot(ax, recs_by_m, key, T, title, show_report=None, ylabel=None):
    for mth, recs in recs_by_m.items():
        if not recs:
            continue
        it, m, h = traj(recs, key)
        c = COLORS.get(mth, None)
        ax.plot(it, m, color=c, lw=1.6, label=f"{NAMES.get(mth, mth)} (n={len(recs)})")
        ax.fill_between(it, m - h, m + h, color=c, alpha=0.18, lw=0)
        if show_report and mth in show_report:
            pts = {}
            for r in recs:
                for x in r.get('report_history', []):
                    pts.setdefault(x['iter'], []).append(x[show_report[mth]])
            ks = sorted(pts)
            ax.plot(ks, [np.mean(pts[k]) for k in ks], 'o', ms=3, color=c, mfc='white', mew=1)
    ax.axhline(T, color='k', ls='--', lw=1)
    if key == 'a_f':
        ax.axhspan(T - BAND, T + BAND, color='k', alpha=0.06, lw=0)
    ax.set_title(title, fontsize=9)
    ax.set_xlim(0, None)
    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.25)
    if ylabel:
        ax.set_ylabel(ylabel)


def fig_main(main, S, scen, methods=('pid', 'bang_bang', 'bang_bang_hi', 'lv'), tag=''):
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.2), sharex=True)
    for j, tg in enumerate(TORDER):
        T_f, T_r = TARGETS[tg]
        by = {m: [r for r in main if r['scenario'] == scen and r['target'] == tg and r['method'] == m]
              for m in methods}
        band_plot(axes[0, j], by, 'a_f', T_f, TLABEL[tg],
                  show_report={methods[0]: 'report_forget_acc'},
                  ylabel='Forget accuracy (monitor)' if j == 0 else None)
        band_plot(axes[1, j], by, 'a_r', T_r, '', ylabel='Retain accuracy (monitor)' if j == 0 else None)
        axes[1, j].set_xlabel('Iteration')
    axes[0, 0].legend(fontsize=8, loc='upper right')
    fig.suptitle(f'{scen}: closed-loop trajectories, mean ± 95% CI over seeds '
                 f'(lines: monitor split; circles: disjoint report split; shaded: ±{BAND} band)', fontsize=10)
    fig.tight_layout()
    p = os.path.join(S, f'fig_trajectories{tag}_{scen}.png')
    fig.savefig(p, dpi=160)
    plt.close(fig)
    return p


def fig_signals(main, S):
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.2), sharex=True)
    for i, scen in enumerate(('class', 'subset')):
        recs = {m: [r for r in main if r['scenario'] == scen and r['target'] == 'balanced' and r['method'] == m]
                for m in ('pid', 'bang_bang', 'bang_bang_hi')}
        for m, rs in recs.items():
            if not rs:
                continue
            c = COLORS[m]
            it, mf, _ = traj(rs, 'a_f')
            axes[i, 0].plot(it, mf - 0.30, color=c, label=NAMES[m])
            it, mb, _ = traj(rs, 'b_f')
            axes[i, 1].plot(it, mb, color=c)
            fs = np.array([r['history']['forget_step'] for r in rs], float).mean(0)
            k = 9
            axes[i, 2].plot(it, np.convolve(fs, np.ones(k) / k, mode='same'), color=c)
            if m == 'pid':
                it, mu, _ = traj(rs, 'u_f')
                axes[i, 3].plot(it, mu, color=c, label='u_f')
                it, mk, _ = traj(rs, 'Kp_f')
                axes[i, 3].plot(it, mk, color=c, ls=':', label='K_P,f')
        axes[i, 0].axhline(0, color='k', lw=0.8); axes[i, 0].axhspan(-BAND, BAND, color='k', alpha=0.06)
        axes[i, 0].set_ylabel(f'{scen}\nforget error e_f')
        axes[i, 1].set_ylabel('forget boost b_f'); axes[i, 2].set_ylabel('forget-step duty (MA-9)')
        axes[i, 3].set_ylabel('PID: u_f, K_P,f')
        for a in axes[i]:
            a.grid(alpha=0.25)
    for a in axes[1]:
        a.set_xlabel('Iteration')
    axes[0, 0].legend(fontsize=8); axes[0, 3].legend(fontsize=8)
    fig.suptitle('Balanced target: control signals, mean over seeds', fontsize=10)
    fig.tight_layout()
    p = os.path.join(S, 'fig_control_signals.png')
    fig.savefig(p, dpi=160)
    plt.close(fig)
    return p


def fig_ablations(main, abl, S):
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.2), sharex=True)
    seeds = sorted({r['seed'] for r in abl})
    for j, scen in enumerate(('class', 'subset')):
        by = {'pid': [r for r in main if r['scenario'] == scen and r['target'] == 'balanced'
                      and r['method'] == 'pid' and r['seed'] in seeds]}
        for m in ('pid_bang_bang', 'open_loop_neggrad', 'pid_old_masking', 'pid_no_fisher',
                  'pid_no_layer_tgt', 'pid_fixed_gains'):
            by[m] = [r for r in abl if r['scenario'] == scen and r['method'] == m]
        band_plot(axes[0, j], by, 'a_f', 0.30, f'{scen} — Balanced: ablations (n={len(seeds)})',
                  ylabel='Forget accuracy' if j == 0 else None)
        band_plot(axes[1, j], by, 'a_r', 0.70, '', ylabel='Retain accuracy' if j == 0 else None)
        axes[1, j].set_xlabel('Iteration')
    axes[0, 1].legend(fontsize=7, loc='upper right')
    fig.tight_layout()
    p = os.path.join(S, 'fig_ablations.png')
    fig.savefig(p, dpi=160)
    plt.close(fig)
    return p


def fig_baselines(main, base, retrain, S):
    """Open-loop baseline trajectories (one path per learning rate) versus the closed-loop PID."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    for j, scen in enumerate(('class', 'subset')):
        ax = axes[j]
        for name, c in (('grad_ascent', '#c44e52'), ('neggrad_plus', '#8172b2'),
                        ('random_label', '#937860'), ('salun', '#da8bc3'), ('finetune', '#8c8c8c')):
            rs = [r for r in base if r['scenario'] == scen and r['method'] == name]
            if not rs:
                continue
            lrs = sorted({c_['hp']['lr'] for c_ in rs[0]['candidates']})
            lr = lrs[len(lrs) // 2]
            its = sorted({c_['hp']['iter'] for c_ in rs[0]['candidates'] if c_['hp']['lr'] == lr})
            A = np.array([[next(c_['a_f'] for c_ in r['candidates'] if c_['hp']['lr'] == lr and c_['hp']['iter'] == k)
                           for k in its] for r in rs])
            ax.plot(its, A.mean(0), '-o', ms=2.5, color=c, lw=1.2, label=f'{name} (lr={lr:g})')
        rs = [r for r in main if r['scenario'] == scen and r['target'] == 'balanced' and r['method'] == 'pid']
        if rs:
            it, m, h = traj(rs, 'a_f')
            ax.plot(it, m, color=COLORS['pid'], lw=2.2, label='PID (closed loop)')
        rt = [r for r in retrain if r['scenario'] == scen]
        if rt:
            ax.axhline(np.mean([r['final']['report_forget_acc'] for r in rt]), color='k', lw=1.4, ls=':',
                       label='retrain reference')
        ax.axhline(0.30, color='k', ls='--', lw=1); ax.axhspan(0.25, 0.35, color='k', alpha=0.06)
        ax.set_title(f'{scen}: open-loop baselines (middle LR) vs PID, Balanced target', fontsize=9)
        ax.set_xlabel('Iteration'); ax.grid(alpha=0.25); ax.set_xlim(0, 300)
    axes[0].set_ylabel('Forget accuracy (monitor)')
    axes[1].legend(fontsize=7, loc='upper right')
    fig.tight_layout()
    p = os.path.join(S, 'fig_baselines_openloop.png')
    fig.savefig(p, dpi=160)
    plt.close(fig)
    return p


def fig_signed_signals(main, S, sfx=''):
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.2), sharex=True)
    for i, scen in enumerate(('class', 'subset')):
        for m in ('signed_pid' + sfx, 'signed_p' + sfx, 'signed_bang_bang' + sfx):
            rs = [r for r in main if r['scenario'] == scen and r['target'] == 'balanced' and r['method'] == m]
            if not rs:
                continue
            c = COLORS[m]
            it, mf, _ = traj(rs, 'a_f'); axes[i, 0].plot(it, mf - 0.30, color=c, label=NAMES[m])
            it, mb, _ = traj(rs, 'b_f'); axes[i, 1].plot(it, mb, color=c)
            rl = np.array([r['history']['relearn_step'] for r in rs], float).mean(0)
            axes[i, 2].plot(it, np.convolve(rl, np.ones(9) / 9, mode='same'), color=c)
            if not m.startswith('signed_bang_bang'):
                it, mi, _ = traj(rs, 'I_f'); axes[i, 3].plot(it, mi, color=c)
        axes[i, 0].axhline(0, color='k', lw=0.8); axes[i, 0].axhspan(-BAND, BAND, color='k', alpha=0.06)
        axes[i, 1].axhline(0, color='k', lw=0.8)
        axes[i, 0].set_ylabel(f'{scen}\nforget error e_f'); axes[i, 1].set_ylabel('signed actuation b (mean)')
        axes[i, 2].set_ylabel('relearn-step duty (MA-9)'); axes[i, 3].set_ylabel('integral state I_f')
        for a in axes[i]:
            a.grid(alpha=0.25)
    for a in axes[1]:
        a.set_xlabel('Iteration')
    axes[0, 0].legend(fontsize=8)
    fig.suptitle('Balanced target, signed actuation: control signals, mean over seeds', fontsize=10)
    fig.tight_layout()
    p = os.path.join(S, f'fig_control_signals_signed{sfx}.png'); fig.savefig(p, dpi=160); plt.close(fig)
    return p


def fig_sweep(sw, sw2, S, tag=''):
    out = []
    if sw:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
        for scen, mk in (('class', 'o'), ('subset', 's')):
            rs = [r for r in sw if r['scenario'] == scen]
            if not rs:
                continue
            tfs = sorted({r['T_f'] for r in rs})
            def stat(fn):
                M, H = [], []
                for t in tfs:
                    m_, h_, _ = ci([fn(r) for r in rs if r['T_f'] == t]); M.append(m_); H.append(0 if np.isnan(h_) else h_)
                return np.array(M), np.array(H)
            m1, h1 = stat(lambda r: r['final']['report_forget_acc'])
            axes[0].errorbar(tfs, m1, yerr=h1, marker=mk, capsize=3, label=f'{scen} (report split)')
            m2, h2 = stat(lambda r: process_metrics(r)['ss_bias'])
            axes[1].errorbar(tfs, m2, yerr=h2, marker=mk, capsize=3, label=scen)
            m3, h3 = stat(lambda r: process_metrics(r)['reach_time'])
            axes[2].errorbar(tfs, m3, yerr=h3, marker=mk, capsize=3, label=scen)
        axes[0].plot([0, 1], [0, 1], 'k--', lw=1); axes[0].set_xlabel('Commanded T_f'); axes[0].set_ylabel('Achieved forget accuracy')
        axes[0].set_title('Calibration: achieved vs commanded (gains tuned once, at T_f=0.30)', fontsize=9)
        axes[1].axhline(0, color='k', lw=1); axes[1].axhspan(-BAND, BAND, color='k', alpha=0.06)
        axes[1].set_xlabel('Commanded T_f'); axes[1].set_ylabel('Steady-state bias (last 50 it.)')
        axes[2].set_xlabel('Commanded T_f'); axes[2].set_ylabel('Reach time (iterations)')
        for a in axes:
            a.grid(alpha=0.25); a.legend(fontsize=8)
        fig.tight_layout()
        p = os.path.join(S, f'fig_sweep_calibration{tag}.png'); fig.savefig(p, dpi=160); plt.close(fig); out.append(p)
    if sw2:
        fig, ax = plt.subplots(figsize=(7, 6))
        fa = np.array([r['final']['report_forget_acc'] for r in sw2]); ra = np.array([r['final']['report_retain_acc'] for r in sw2])
        cmds = sorted({(r['T_f'], r['T_r']) for r in sw2})
        for tf, tr in cmds:
            g = [r for r in sw2 if r['T_f'] == tf and r['T_r'] == tr]
            af = np.mean([r['final']['report_forget_acc'] for r in g]); ar = np.mean([r['final']['report_retain_acc'] for r in g])
            ok = all(r['final']['report_forget_acc'] <= tf + BAND and r['final']['report_retain_acc'] >= tr for r in g)
            ax.plot(tf, tr, 'o' if ok else 'x', color='green' if ok else 'red', ms=8, mfc='none' if ok else None)
            ax.annotate('', xy=(af, ar), xytext=(tf, tr), arrowprops=dict(arrowstyle='->', color='gray', lw=0.8))
        A = np.vstack([fa, np.ones_like(fa)]).T
        slope, icpt = np.linalg.lstsq(A, ra, rcond=None)[0]
        xs = np.linspace(0, 1, 50)
        ax.plot(xs, icpt + slope * xs, 'k-', lw=1.5, label=f'fitted frontier r ≈ {icpt:.3f} + {slope:.3f}·f')
        ax.fill_between(xs, icpt + slope * xs, 1.0, color='red', alpha=0.06, label='infeasible (above frontier)')
        ax.set_xlabel('Forget accuracy'); ax.set_ylabel('Retain accuracy'); ax.set_xlim(0, 1.0); ax.set_ylim(0.55, 1.0)
        ax.set_title('subset: commanded (T_f, T_r) → achieved (arrow); o = both constraints met, x = not', fontsize=9)
        ax.grid(alpha=0.25); ax.legend(fontsize=8, loc='lower right')
        fig.tight_layout()
        p = os.path.join(S, f'fig_sweep_feasibility_subset{tag}.png'); fig.savefig(p, dpi=160); plt.close(fig); out.append(p)
    return out


def one_sample_bias(df):
    rows = []
    for (sc, tg, m), d in df.groupby(['scenario', 'target', 'method']):
        x = d['ss_bias'].astype(float).dropna().values
        if len(x) < 3:
            continue
        try:
            p = stats.wilcoxon(x).pvalue if np.any(x != 0) else 1.0
        except ValueError:
            p = np.nan
        m_, h_, n = ci(x)
        rows.append(dict(scenario=sc, target=tg, method=m, n=n, ss_bias=m_, ci95=h_, p_vs_zero=p))
    return pd.DataFrame(rows)


def paired_tests(df, a, b, keys):
    rows = []
    for (sc, tg), d in df.groupby(['scenario', 'target']):
        A = d[d.method == a].set_index('seed'); B = d[d.method == b].set_index('seed')
        seeds = sorted(set(A.index) & set(B.index))
        ps = []
        for k in keys:
            x = A.loc[seeds, k].astype(float).values; y = B.loc[seeds, k].astype(float).values
            ok = ~(np.isnan(x) | np.isnan(y)); x, y = x[ok], y[ok]
            if len(x) < 3:
                continue
            dlt = x - y
            try:
                p = stats.wilcoxon(x, y).pvalue if np.any(dlt != 0) else 1.0
            except ValueError:
                p = np.nan
            m, h, n = ci(dlt)
            rows.append(dict(scenario=sc, target=tg, comparison=f'{a} − {b}', metric=k, n=n,
                             mean_a=x.mean(), mean_b=y.mean(), diff=m, ci95=h, p=p))
    res = pd.DataFrame(rows)
    if len(res):
        res['p_holm'] = np.nan
        for _, idx in res.groupby(['scenario', 'target', 'comparison']).groups.items():
            p = res.loc[idx, 'p'].fillna(1).values
            o = np.argsort(p); adj = np.empty_like(p); run = 0
            for rank, i in enumerate(o):
                run = max(run, (len(p) - rank) * p[i]); adj[i] = min(1, run)
            res.loc[idx, 'p_holm'] = adj
        res['sig'] = res.p_holm < 0.05
    return res


def md_table(df):
    try:
        return df.to_markdown(index=False)
    except ImportError:
        return '```\n' + df.to_string(index=False) + '\n```'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.environ.get('REV_OUT', './rev_results'))
    a = ap.parse_args()
    S = os.path.join(a.out, 'process'); os.makedirs(S, exist_ok=True)
    main_r, abl = load(a.out, 'main'), load(a.out, 'ablations')
    base, rt, gen = load(a.out, 'baselines'), load(a.out, 'retrain'), load(a.out, 'generalization')

    rows = []
    sw, sw2 = load(a.out, 'sweep'), load(a.out, 'sweep2d')
    std = load(a.out, 'std2_fc') + load(a.out, 'std2_l4')
    for r in main_r + abl + gen + sw + sw2 + std:
        rows.append(dict(group=r['group'], scenario=r['scenario'], target=r['target'], method=r['method'],
                         seed=r['seed'], **process_metrics(r)))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(S, 'process_raw.csv'), index=False)
    keys = ['reach_time', 'settle_time', 'settled', 'undershoot', 'ss_bias', 'ss_abs', 'ss_std', 'in_band_tail',
            'duty_tail', 'forget_steps', 'crossings_tail', 'relearn_steps', 'retain_viol_frac', 'retain_min',
            'gen_gap']
    agg = []
    for (g, sc, tg, m), d in df.groupby(['group', 'scenario', 'target', 'method']):
        row = dict(group=g, scenario=sc, target=tg, method=m, n=len(d))
        for k in keys:
            row[k] = fmt(d[k].astype(float).values)
        agg.append(row)
    agg = pd.DataFrame(agg)
    agg['t'] = agg.target.map({t: i for i, t in enumerate(TORDER)})
    agg = agg.sort_values(['group', 'scenario', 't', 'method']).drop(columns='t')
    agg.to_csv(os.path.join(S, 'process_summary.csv'), index=False)

    md = ['# Process analysis\n', f'Band = ±{BAND}. All metrics are computed from the monitoring trajectory (every iteration).\n']
    dm = df[df.group == 'main']
    pk = ['reach_time', 'settle_time', 'undershoot', 'ss_abs', 'ss_std', 'in_band_tail', 'duty_tail',
          'forget_steps', 'retain_viol_frac']
    pt = pd.concat([paired_tests(dm, 'pid', 'bang_bang', pk), paired_tests(dm, 'pid', 'bang_bang_hi', pk)],
                   ignore_index=True)
    sk = ['ss_bias', 'ss_abs', 'ss_std', 'in_band_tail', 'reach_time', 'crossings_tail', 'relearn_steps',
          'undershoot', 'retain_viol_frac']
    pairs = [('signed_pid', 'signed_bang_bang'), ('signed_pid', 'signed_p'), ('signed_pid', 'pid'),
             ('signed_pid_c', 'signed_bang_bang_c'), ('signed_pid_c', 'signed_p_c'), ('signed_pid_c', 'pid'),
             ('signed_pid_c', 'signed_pid'),
             ('signed_p_c', 'signed_bang_bang_c'), ('signed_p_c', 'pid'), ('signed_p_c', 'signed_p')]
    have = set(dm.method)
    ps = pd.concat([paired_tests(dm, a_, b_, sk) for a_, b_ in pairs if a_ in have and b_ in have]
                   or [pd.DataFrame()], ignore_index=True)
    ps.to_csv(os.path.join(S, 'paired_signed.csv'), index=False)
    ob = one_sample_bias(dm)
    ob.to_csv(os.path.join(S, 'ss_bias_vs_zero.csv'), index=False)
    pt.to_csv(os.path.join(S, 'paired_pid_vs_bangbang.csv'), index=False)
    for g in ('main', 'ablations', 'generalization', 'sweep', 'sweep2d', 'std2_fc', 'std2_l4'):
        d = agg[agg.group == g]
        if len(d):
            md += [f'\n## {g}\n', md_table(d.drop(columns='group')), '']
    md += ['\n## PID − bang-bang and PID − bang-bang(1.8) (seed-paired, Wilcoxon, Holm)\n', md_table(pt.round(4)) if len(pt) else '(none)']
    md += ['\n## Signed actuation: signed PID − {signed bang-bang, signed P, gated PID}\n',
           md_table(ps.round(4)) if len(ps) else '(none)']
    md += ['\n## Is the steady-state bias different from zero? (one-sample Wilcoxon)\n',
           md_table(ob.round(4)) if len(ob) else '(none)']

    figs = []
    for scen in ('class', 'subset'):
        if any(r['scenario'] == scen for r in main_r):
            figs.append(fig_main(main_r, S, scen))
    if main_r:
        figs.append(fig_signals(main_r, S))
    if any(r['method'] == 'signed_pid' for r in main_r):
        for scen in ('class', 'subset'):
            figs.append(fig_main(main_r, S, scen, ('signed_pid', 'signed_p', 'signed_bang_bang', 'pid'), '_signed'))
        figs.append(fig_signed_signals(main_r, S))
    if any(r['method'] in ('signed_pid_c', 'signed_p_c') for r in main_r):
        have_m = {r['method'] for r in main_r}
        ms = tuple(m for m in ('signed_p_c', 'signed_pid_c', 'signed_bang_bang_c', 'pid') if m in have_m)
        for scen in ('class', 'subset'):
            figs.append(fig_main(main_r, S, scen, ms, '_signedc'))
        figs.append(fig_signed_signals(main_r, S, '_c'))
    for m in sorted({r['method'] for r in sw + sw2}):
        figs += fig_sweep([r for r in sw if r['method'] == m], [r for r in sw2 if r['method'] == m], S, f'_{m}')
    if abl:
        figs.append(fig_ablations(main_r, abl, S))
    if base:
        figs.append(fig_baselines(main_r, base, rt, S))
    md += ['\n## Figures\n'] + [f'- {os.path.basename(f)}' for f in figs]
    with open(os.path.join(S, 'process.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(md))
    print(f'✓ {S}/process.md  ({len(figs)} figures)')


if __name__ == '__main__':
    main()
