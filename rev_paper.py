"""
Generate the figures and tables of the paper from the evaluation output (no new runs needed).

  python rev_eval.py        # first (eval_raw.csv)
  python rev_paper.py       # rev_results/paper/{figs,tables}/

Figures (300 dpi PNG + PDF):
  fig1_gated_anatomy        gated PID vs. gated bang-bang of equal amplitude: e_f and b_f (class & subset, balanced)
  fig2_signed_class         class: signed P / signed bang-bang / gated PID; a_f and a_r trajectories
  fig3_signed_subset        subset: same as fig2
  fig4_ablations            signed P: Fisher-mask and retain-semantics ablations (balanced)
  fig5_calibration          target sweep: achieved vs commanded, time to reach (class & subset)
  fig6_feasibility          subset (T_f, T_r) map + fitted feasibility boundary
  fig7_openloop             open-loop baselines vs closed-loop signed P
  fig8_pareto               forget-retain plane: baseline candidates, signed-P sweep, retrain
Tables (CSV, mean +/- 95% CI):
  tab_main.csv, tab_paired.csv, tab_ablations.csv, tab_baselines.csv, tab_fidelity.csv,
  tab_perclass.csv, tab_sweep.csv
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

from rev_process import BAND, ci, load, process_metrics, traj

plt.rcParams.update({'font.family': 'serif', 'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9,
                     'legend.fontsize': 7.5, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
                     'axes.spines.top': False, 'axes.spines.right': False})
TARGETS = {'conservative': (0.40, 0.80), 'balanced': (0.30, 0.70), 'aggressive': (0.20, 0.60)}
TORDER = ['conservative', 'balanced', 'aggressive']
TTITLE = {'conservative': 'Conservative ($T_f$=0.40, $T_r$=0.80)', 'balanced': 'Balanced ($T_f$=0.30, $T_r$=0.70)',
          'aggressive': 'Aggressive ($T_f$=0.20, $T_r$=0.60)'}
STY = {  # paper names and styles
    'signed_p_c':         ('Signed P (proposed)', '#b2182b', '-'),
    'signed_bang_bang_c': ('Signed bang-bang', '#4d9221', '--'),
    'pid':                ('Gated PID', '#2166ac', '-.'),
    'bang_bang':          ('Gated bang-bang (amp. 1.0)', '#e08214', ':'),
    'bang_bang_hi':       ('Gated bang-bang (amp. 1.8)', '#8073ac', '--'),
    'lv':                 ('LV-inspired', '#35978f', ':'),
    'signed_p_c_no_fisher': ('Signed P, no Fisher mask', '#f4a582', '--'),
    'signed_p':           ('Signed P, always-on retain', '#762a83', ':'),
}
METH_MAIN = ['signed_p_c', 'signed_bang_bang_c', 'pid', 'lv']
BN_ = {'grad_ascent': 'Gradient ascent', 'neggrad_plus': 'NegGrad+', 'random_label': 'Random labels', 'salun': 'SalUn', 'finetune': 'Fine-tuning', 'ssd': 'SSD'}


def save(fig, S, name):
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(S, f'{name}.{ext}'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    return name


def band(ax, recs, key, label, color, ls, lw=1.4):
    if not recs:
        return
    it, m, h = traj(recs, key)
    ax.plot(it, m, color=color, ls=ls, lw=lw, label=label)
    ax.fill_between(it, m - h, m + h, color=color, alpha=0.15, lw=0)


def sel(R, **kw):
    return [r for r in R if all(r.get(k) == v for k, v in kw.items())]


# ─────────────────────────────────────────────────────────────
def fig_gated(main, S):
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 4.6), sharex=True)
    for i, sc in enumerate(('class', 'subset')):
        for m in ('pid', 'bang_bang', 'bang_bang_hi'):
            rs = sel(main, scenario=sc, target='balanced', method=m)
            if not rs:
                continue
            lab, c, ls = STY[m]
            it, mf, h = traj(rs, 'a_f')
            ax[i, 0].plot(it, mf - 0.30, color=c, ls=ls, label=lab)
            ax[i, 0].fill_between(it, mf - h - 0.30, mf + h - 0.30, color=c, alpha=0.15, lw=0)
            it, mb, _ = traj(rs, 'b_f')
            ax[i, 1].plot(it, mb, color=c, ls=ls)
        ax[i, 0].axhline(0, color='k', lw=0.7); ax[i, 0].axhspan(-BAND, BAND, color='k', alpha=0.06)
        ax[i, 0].set_ylabel(f'{sc}: forget error $e_f$'); ax[i, 1].set_ylabel('forget weight $b(k)$')
    for a in ax[1]:
        a.set_xlabel('Iteration')
    ax[0, 0].legend(frameon=False)
    fig.tight_layout()
    return save(fig, S, 'fig1_gated_anatomy')


def fig_signed(main, S, sc, name):
    fig, ax = plt.subplots(2, 3, figsize=(7.2, 4.4), sharex=True, sharey='row')
    for j, tg in enumerate(TORDER):
        T_f, T_r = TARGETS[tg]
        for m in ('signed_p_c', 'signed_bang_bang_c', 'pid'):
            lab, c, ls = STY[m]
            rs = sel(main, scenario=sc, target=tg, method=m)
            band(ax[0, j], rs, 'a_f', lab, c, ls)
            band(ax[1, j], rs, 'a_r', lab, c, ls)
        ax[0, j].axhline(T_f, color='k', lw=0.7, ls='--'); ax[0, j].axhspan(T_f - BAND, T_f + BAND, color='k', alpha=0.06)
        ax[1, j].axhline(T_r, color='k', lw=0.7, ls='--')
        ax[0, j].set_title(TTITLE[tg]); ax[1, j].set_xlabel('Iteration')
    ax[0, 0].set_ylabel('Forget accuracy'); ax[1, 0].set_ylabel('Retain accuracy')
    ax[0, 0].set_ylim(0, 1.02); ax[1, 0].set_ylim(0.5 if sc == 'subset' else 0.9, 1.0)
    ax[0, 2].legend(frameon=False, loc='upper right')
    fig.tight_layout()
    return save(fig, S, name)


def fig_ablations(main, abl, S):
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
    for j, sc in enumerate(('class', 'subset')):
        seeds = {r['seed'] for r in sel(abl, scenario=sc, method='signed_p_c_no_fisher')}
        for m, src in (('signed_p_c', main), ('signed_p_c_no_fisher', abl), ('signed_p', main)):
            rs = [r for r in sel(src, scenario=sc, target='balanced', method=m) if not seeds or r['seed'] in seeds]
            lab, c, ls = STY[m]
            band(ax[j], rs, 'a_f', lab, c, ls)
        ax[j].axhline(0.30, color='k', lw=0.7, ls='--'); ax[j].axhspan(0.25, 0.35, color='k', alpha=0.06)
        ax[j].set_title(f'{sc} — Balanced'); ax[j].set_xlabel('Iteration')
    ax[0].set_ylabel('Forget accuracy'); ax[0].set_ylim(0, 1.02); ax[1].legend(frameon=False)
    fig.tight_layout()
    return save(fig, S, 'fig4_ablations')


def fig_calibration(sw, S):
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for sc, mk, c in (('class', 'o', '#b2182b'), ('subset', 's', '#2166ac')):
        rs = sel(sw, scenario=sc, method='signed_p_c')
        if not rs:
            continue
        tfs = sorted({r['T_f'] for r in rs})
        M, H, RT, RH = [], [], [], []
        for t in tfs:
            g = [r for r in rs if r['T_f'] == t]
            m_, h_, _ = ci([r['final']['report_forget_acc'] for r in g]); M.append(m_); H.append(h_ if not np.isnan(h_) else 0)
            m_, h_, _ = ci([process_metrics(r)['reach_time'] for r in g]); RT.append(m_); RH.append(h_ if not np.isnan(h_) else 0)
        ax[0].errorbar(tfs, M, yerr=H, marker=mk, ms=3.5, capsize=2, color=c, lw=1, label=sc)
        ax[1].errorbar(tfs, RT, yerr=RH, marker=mk, ms=3.5, capsize=2, color=c, lw=1, label=sc)
    ax[0].plot([0, 1], [0, 1], 'k--', lw=0.7)
    ax[0].set_xlabel('Commanded $T_f$'); ax[0].set_ylabel('Achieved forget accuracy')
    ax[1].set_xlabel('Commanded $T_f$'); ax[1].set_ylabel('Reach time (iterations)')
    for a in ax:
        a.legend(frameon=False)
    fig.tight_layout()
    return save(fig, S, 'fig5_calibration')


def fig_feasibility(sw2, S):
    rs = sel(sw2, method='signed_p_c')
    if not rs:
        return None
    fig, ax = plt.subplots(figsize=(3.6, 3.3))
    fa = np.array([r['final']['report_forget_acc'] for r in rs]); ra = np.array([r['final']['report_retain_acc'] for r in rs])
    ok_all = (np.array([r['final']['test_other_classes_acc'] for r in rs]) > 0.95)
    A = np.vstack([fa[ok_all], np.ones(ok_all.sum())]).T
    slope, icpt = np.linalg.lstsq(A, ra[ok_all], rcond=None)[0]
    xs = np.linspace(0, 1, 50)
    ax.plot(xs, icpt + slope * xs, 'k-', lw=1, label=f'fitted frontier $r$={icpt:.3f}+{slope:.3f}$f$')
    ax.fill_between(xs, icpt + slope * xs, 1.0, color='#b2182b', alpha=0.07, label='infeasible region')
    for tf, tr in sorted({(r['T_f'], r['T_r']) for r in rs}):
        g = [r for r in rs if r['T_f'] == tf and r['T_r'] == tr]
        af = np.median([r['final']['report_forget_acc'] for r in g]); ar = np.median([r['final']['report_retain_acc'] for r in g])
        feas = tr <= icpt + slope * tf
        ax.plot(tf, tr, 'o', mfc='none', mec='#2166ac' if feas else '#b2182b', ms=5)
        ax.annotate('', xy=(af, ar), xytext=(tf, tr), arrowprops=dict(arrowstyle='->', color='0.4', lw=0.6))
    ax.set_xlabel('Forget accuracy'); ax.set_ylabel('Retain accuracy')
    ax.set_xlim(0, 1); ax.set_ylim(0.55, 1.0)
    ax.legend(frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.18), ncol=1, fontsize=7)
    fig.tight_layout()
    return save(fig, S, 'fig6_feasibility')


def fig_openloop(main, base, S):
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True)
    cols = {'grad_ascent': '#d6604d', 'neggrad_plus': '#8073ac', 'random_label': '#a6761d', 'salun': '#e7298a',
            'finetune': '#7f7f7f', 'ssd': '#1b7837'}
    for j, sc in enumerate(('class', 'subset')):
        for name, c in cols.items():
            rs = sel(base, scenario=sc, method=name)
            if not rs or name == 'ssd':
                continue
            lrs = sorted({k['hp']['lr'] for k in rs[0]['candidates']})
            lr = lrs[len(lrs) // 2]
            its = sorted({k['hp']['iter'] for k in rs[0]['candidates'] if k['hp']['lr'] == lr})
            A = np.array([[next(k['a_f'] for k in r['candidates'] if k['hp']['lr'] == lr and k['hp']['iter'] == t)
                           for t in its] for r in rs])
            ax[j].plot(its, A.mean(0), '-o', ms=2, lw=0.9, color=c, label=f'{BN_[name]} (lr={lr:g})')
        lab, c, ls = STY['signed_p_c']
        band(ax[j], sel(main, scenario=sc, target='balanced', method='signed_p_c'), 'a_f', lab + ', closed loop', c, '-', 1.8)
        ax[j].axhline(0.30, color='k', lw=0.7, ls='--'); ax[j].axhspan(0.25, 0.35, color='k', alpha=0.06)
        ax[j].set_title(f'{sc} — Balanced target'); ax[j].set_xlabel('Iteration'); ax[j].set_xlim(0, 300)
    ax[0].set_ylabel('Forget accuracy (monitor)')
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=3, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    return save(fig, S, 'fig7_openloop')


def fig_pareto(base, sw, rt, S):
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
    cols = {'grad_ascent': '#d6604d', 'neggrad_plus': '#8073ac', 'random_label': '#a6761d', 'salun': '#e7298a',
            'finetune': '#7f7f7f', 'ssd': '#1b7837'}
    ykey = {'class': ('test_other_classes_acc', 'Test accuracy, retained classes'),
            'subset': ('report_retain_acc', 'Retain accuracy (report split)')}
    for j, sc in enumerate(('class', 'subset')):
        yk, yl = ykey[sc]
        for name, c in cols.items():
            pts = [(k['report']['report_forget_acc'], k['report'][yk]) for r in sel(base, scenario=sc, method=name)
                   for k in r['candidates']]
            if pts:
                x, y = zip(*pts)
                ax[j].scatter(x, y, s=4, color=c, alpha=0.35, lw=0, label=BN_[name])
        rs = sel(sw, scenario=sc, method='signed_p_c')
        if rs:
            tfs = sorted({r['T_f'] for r in rs})
            x = [np.mean([r['final']['report_forget_acc'] for r in rs if r['T_f'] == t]) for t in tfs]
            y = [np.mean([r['final'][yk] for r in rs if r['T_f'] == t]) for t in tfs]
            ax[j].plot(x, y, '-o', color='#b2182b', ms=3, lw=1.4, label='Signed P (target sweep)')
        g = sel(rt, scenario=sc)
        if g:
            ax[j].plot(np.mean([r['final']['report_forget_acc'] for r in g]), np.mean([r['final'][yk] for r in g]),
                       '*', color='k', ms=9, label='Retrain')
        ax[j].set_xlabel('Forget accuracy (report split)'); ax[j].set_ylabel(yl); ax[j].set_title(sc)
    ax[0].set_ylim(0.85, 1.0); ax[1].set_ylim(0.55, 1.0)
    ax[1].legend(frameon=False, fontsize=6.5, loc='lower right', markerscale=2)
    fig.tight_layout()
    return save(fig, S, 'fig8_pareto')


# ─────────────────────────────────────────────────────────────
def fmt(x, d=3):
    m, h, n = ci(list(x))
    if np.isnan(m):
        return '—'
    return f'{m:.{d}f} ± {h:.{d}f}' if not np.isnan(h) else f'{m:.{d}f}'


def run_rows(R):
    rows = []
    for r in R:
        f = r['final']; pm = process_metrics(r)
        T_f, T_r = r['T_f'], r['T_r']
        rows.append(dict(group=r['group'], scenario=r['scenario'], method=r['method'], target=r['target'], seed=r['seed'],
                         forget=f['report_forget_acc'], retain=f['report_retain_acc'], test_fcls=f['test_forget_class_acc'],
                         test_other=f['test_other_classes_acc'],
                         abs_err=abs(f['report_forget_acc'] - T_f),
                         forget_ok=float(f['report_forget_acc'] <= T_f + BAND and f['report_forget_acc'] >= T_f - BAND),
                         retain_ok=float(f['report_retain_acc'] >= T_r),
                         retain_pc=f['retain_per_class'], test_pc=f['test_per_class'], **pm))
    return pd.DataFrame(rows)


def tables(main, abl, sw, base, rt, S, eval_csv):
    T = os.path.join(S, '..', 'tables'); os.makedirs(T, exist_ok=True)
    df = run_rows(main)
    keys = [('forget', 3), ('retain', 3), ('test_fcls', 3), ('test_other', 3), ('abs_err', 3), ('forget_ok', 2),
            ('retain_ok', 2), ('ss_bias', 4), ('ss_std', 4), ('reach_time', 1), ('undershoot', 3), ('relearn_steps', 1)]
    out = []
    for sc in ('class', 'subset'):
        for tg in TORDER:
            for m in METH_MAIN:
                d = df[(df.scenario == sc) & (df.target == tg) & (df.method == m)]
                if len(d):
                    out.append(dict(scenario=sc, target=tg, method=STY[m][0], n=len(d),
                                    **{k: fmt(d[k], p) for k, p in keys}))
    pd.DataFrame(out).to_csv(os.path.join(T, 'tab_main.csv'), index=False)

    # per class (retain and test): signed P and gated PID
    out = []
    for sc in ('class', 'subset'):
        for tg in TORDER:
            for m in ('signed_p_c', 'signed_bang_bang_c', 'pid', 'lv'):
                d = df[(df.scenario == sc) & (df.target == tg) & (df.method == m)]
                if not len(d):
                    continue
                row = dict(scenario=sc, target=tg, method=STY[m][0])
                for i, cname in enumerate(('airplane', 'drone', 'helicopter')):
                    row[f'retain_{cname}'] = fmt([v[i] for v in d.retain_pc])
                    row[f'test_{cname}'] = fmt([v[i] for v in d.test_pc])
                out.append(row)
    pd.DataFrame(out).to_csv(os.path.join(T, 'tab_perclass.csv'), index=False)

    # paired tests
    pk = ['abs_err', 'ss_bias', 'ss_std', 'reach_time', 'undershoot', 'crossings_tail', 'retain_viol_frac']
    out = []
    for a, b in (('signed_p_c', 'signed_bang_bang_c'), ('signed_p_c', 'pid'), ('pid', 'bang_bang_hi'),
                 ('pid', 'bang_bang')):
        for sc in ('class', 'subset'):
            for tg in TORDER:
                A = df[(df.scenario == sc) & (df.target == tg) & (df.method == a)].set_index('seed')
                B = df[(df.scenario == sc) & (df.target == tg) & (df.method == b)].set_index('seed')
                seeds = sorted(set(A.index) & set(B.index))
                if len(seeds) < 3:
                    continue
                ps, rows = [], []
                for k in pk:
                    x, y = A.loc[seeds, k].astype(float).values, B.loc[seeds, k].astype(float).values
                    ok = ~(np.isnan(x) | np.isnan(y)); x, y = x[ok], y[ok]
                    if len(x) < 3:
                        continue
                    try:
                        p = stats.wilcoxon(x, y).pvalue if np.any(x != y) else 1.0
                    except ValueError:
                        p = 1.0
                    m_, h_, _ = ci(x - y)
                    rows.append(dict(comparison=f'{STY[a][0]} − {STY[b][0]}', scenario=sc, target=tg, metric=k,
                                     n=len(x), mean_a=x.mean(), mean_b=y.mean(), diff=m_, ci95=h_, p=p))
                if rows:
                    p = np.array([r['p'] for r in rows]); o = np.argsort(p); adj = np.empty_like(p); run = 0
                    for rank, i in enumerate(o):
                        run = max(run, (len(p) - rank) * p[i]); adj[i] = min(1, run)
                    for r, q in zip(rows, adj):
                        r['p_holm'] = q
                    out += rows
    pd.DataFrame(out).round(5).to_csv(os.path.join(T, 'tab_paired.csv'), index=False)

    # ablations (balanced, same seeds)
    da = run_rows(abl) if abl else pd.DataFrame()
    out = []
    for sc in ('class', 'subset'):
        seeds = set(da[(da.scenario == sc)].seed) if len(da) else set()
        srcs = [(m, df) for m in ('signed_p_c', 'signed_p', 'pid', 'bang_bang_hi')] + \
               [(m, da) for m in sorted(set(da.method)) if len(da)]
        for m, src in srcs:
            d = src[(src.scenario == sc) & (src.method == m) & (src.target == 'balanced')]
            if seeds:
                d = d[d.seed.isin(seeds)]
            if len(d):
                out.append(dict(scenario=sc, method=STY.get(m, (m,))[0], n=len(d),
                                **{k: fmt(d[k], p) for k, p in [('forget', 3), ('retain', 3), ('test_other', 3),
                                                                ('ss_bias', 4), ('ss_std', 4), ('reach_time', 1),
                                                                ('undershoot', 3), ('relearn_steps', 1)]}))
    pd.DataFrame(out).to_csv(os.path.join(T, 'tab_ablations.csv'), index=False)

    # sweep
    ds = run_rows(sel(sw, method='signed_p_c'))
    out = []
    for sc in ('class', 'subset'):
        for t in sorted(set(ds.target)):
            d = ds[(ds.scenario == sc) & (ds.target == t)]
            if len(d):
                out.append(dict(scenario=sc, T_f=float(t.split('_')[0][2:]), n=len(d),
                                **{k: fmt(d[k], p) for k, p in [('forget', 3), ('abs_err', 3), ('test_other', 3),
                                                                ('reach_time', 1), ('undershoot', 3), ('ss_bias', 4)]}))
    pd.DataFrame(out).to_csv(os.path.join(T, 'tab_sweep.csv'), index=False)

    # generalization: forgetting the helicopter class (gains reused from the drone scenario)
    gen = load(os.path.join(S, '..', '..'), 'generalization')
    if gen:
        dg = run_rows(gen)
        out = []
        for tg in TORDER:
            for m in ('signed_p_c', 'pid', 'lv'):
                d = dg[(dg.target == tg) & (dg.method == m)]
                if len(d):
                    out.append(dict(target=tg, method=STY[m][0], n=len(d), **{k: fmt(d[k], p) for k, p in keys}))
        pd.DataFrame(out).to_csv(os.path.join(T, 'tab_generalization.csv'), index=False)

    # standard ResNet-18 (no adapters): fc and layer4+fc scopes
    base_out = os.path.join(S, '..', '..')
    out = []
    for grp in ('std2_fc', 'std2_l4'):
        R = load(base_out, grp)
        if not R:
            continue
        dg = run_rows(R)
        for tg in TORDER:
            for m in ('signed_p_c', 'signed_bang_bang_c', 'pid'):
                d = dg[(dg.target == tg) & (dg.method == m)]
                if len(d):
                    out.append(dict(scope=grp, target=tg, method=STY[m][0], n=len(d),
                                    **{k: fmt(d[k], p) for k, p in keys}))
    if out:
        pd.DataFrame(out).to_csv(os.path.join(T, 'tab_std.csv'), index=False)

    # baselines (per-target selection) + retrain
    out = []
    for r in base:
        for tg, s in r['selected'].items():
            T_f, T_r = TARGETS[tg]; f = s['final']
            out.append(dict(scenario=r['scenario'], method=r['method'], target=tg, seed=r['seed'],
                            forget=f['report_forget_acc'], retain=f['report_retain_acc'],
                            test_other=f['test_other_classes_acc'], abs_err=abs(f['report_forget_acc'] - T_f),
                            retain_ok=float(f['report_retain_acc'] >= T_r), n_search=r['n_search_runs'],
                            wall=r['wall_sec']))
    db = pd.DataFrame(out)
    agg = []
    if len(db):
        for (sc, tg, m), d in db.groupby(['scenario', 'target', 'method']):
            agg.append(dict(scenario=sc, target=tg, method=m, n=len(d),
                            **{k: fmt(d[k]) for k in ('forget', 'retain', 'test_other', 'abs_err', 'retain_ok')},
                            search_runs=int(d.n_search.iloc[0]), wall_min=round(d.wall.mean() / 60, 2)))
    for r in rt:
        pass
    if rt:
        drt = pd.DataFrame([dict(scenario=r['scenario'], forget=r['final']['report_forget_acc'],
                                 retain=r['final']['report_retain_acc'], test_other=r['final']['test_other_classes_acc'],
                                 wall=r.get('wall_sec', np.nan)) for r in rt])
        for sc, d in drt.groupby('scenario'):
            agg.append(dict(scenario=sc, target='—', method='retrain', n=len(d),
                            **{k: fmt(d[k]) for k in ('forget', 'retain', 'test_other')}, wall_min=round(d.wall.mean() / 60, 2)))
    pd.DataFrame(agg).to_csv(os.path.join(T, 'tab_baselines.csv'), index=False)

    # fidelity to retrain and model health (from rev_eval output)
    if os.path.exists(eval_csv):
        ev = pd.read_csv(eval_csv)
        keys = ['report_forget_acc', 'test_other_classes_acc', 'js_forget', 'agree_forget', 'js_test_fcls',
                'agree_test_fcls', 'mia_auc', 'overforget_gap', 'test_ece_other', 'max_abs_logit']
        keys = [k for k in keys if k in ev]
        agg = []
        for (g, sc, m, tg), d in ev.groupby(['group', 'scenario', 'method', 'target']):
            if g == 'sweep' and m != 'signed_p_c':
                continue
            if g == 'main' and m not in METH_MAIN:
                continue
            agg.append(dict(group=g, scenario=sc, method=m, target=tg, n=len(d), **{k: fmt(d[k]) for k in keys}))
        pd.DataFrame(agg).to_csv(os.path.join(T, 'tab_fidelity.csv'), index=False)
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.environ.get('REV_OUT', './rev_results'))
    a = ap.parse_args()
    S = os.path.join(a.out, 'paper', 'figs'); os.makedirs(S, exist_ok=True)
    main_r, abl = load(a.out, 'main'), load(a.out, 'ablations')
    sw, sw2 = load(a.out, 'sweep'), load(a.out, 'sweep2d')
    base, rt = load(a.out, 'baselines'), load(a.out, 'retrain')
    made = [fig_gated(main_r, S), fig_signed(main_r, S, 'class', 'fig2_signed_class'),
            fig_signed(main_r, S, 'subset', 'fig3_signed_subset'), fig_ablations(main_r, abl, S),
            fig_calibration(sw, S), fig_feasibility(sw2, S), fig_openloop(main_r, base, S),
            fig_pareto(base, sw, rt, S)]
    T = tables(main_r, abl, sw, base, rt, S, os.path.join(a.out, 'eval', 'eval_raw.csv'))
    print(f'✓ figures: {[m for m in made if m]}  →  {S}')
    print(f'✓ tables: {sorted(os.listdir(T))}  →  {os.path.abspath(T)}')


if __name__ == '__main__':
    main()
