"""
Build the summary tables of the experiments from the run outputs.

  python rev_summarize.py                 # writes CSVs + summary.md to rev_results/summary/
  python rev_summarize.py --out ./rev_results/quick

Tables:
  T1 main_final.csv        PID/LV x scenario x target: final accuracies (report split + test), 95% CI
  T2 main_control.csv      control metrics
  T3 paired_pid_vs_lv.csv  seed-paired differences: mean difference, 95% CI, Wilcoxon & paired t-test, Holm
  T4 baselines.csv         per-target selected baselines + retrain reference
  T5 per_class.csv         per-class retain and test accuracy
  T6 ablations.csv         ablations on the Balanced target (+ main PID/LV on the same seeds)
  T7 generalization.csv    class_heli
  T8 cost.csv              GA+PSO evaluation count/time, run times, baseline search cost
  pareto_candidates.csv    all baseline candidates (for Pareto curves)
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

FINAL_KEYS = ['report_forget_acc', 'report_retain_acc', 'forget_acc', 'retain_acc',
              'test_forget_class_acc', 'test_other_classes_acc', 'test_acc',
              'mia_auc', 'mia_auc_strength']
CTRL_KEYS = ['track_err_forget', 'retain_violation', 'forget_ok', 'retain_ok', 'both_ok',
             'rise_time', 'forget_margin', 'settled', 'settling_time', 'sse_forget',
             'sse_retain_viol', 'crossings', 'tv_forget_tail', 'itae_forget', 'itae_retain', 'retain_min']
TARGET_ORDER = ['conservative', 'balanced', 'aggressive']
TARGETS = {'conservative': (0.40, 0.80), 'balanced': (0.30, 0.70), 'aggressive': (0.20, 0.60)}


def load(out, group):
    recs = []
    for p in glob.glob(os.path.join(out, 'runs', group, '**', '*.json'), recursive=True):
        with open(p) as f:
            recs.append(json.load(f))
    return recs


def ci95(x):
    x = np.asarray([v for v in x if v is not None and not (isinstance(v, float) and np.isnan(v))], float)
    n = len(x)
    if n == 0:
        return np.nan, np.nan, 0
    m = x.mean()
    h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    return m, h, n


def fmt(m, h):
    if np.isnan(m):
        return '—'
    return f"{m:.3f} ± {h:.3f}" if not np.isnan(h) else f"{m:.3f}"


def controller_rows(recs):
    rows = []
    for r in recs:
        row = dict(scenario=r['scenario'], method=r['method'], target=r['target'], seed=r['seed'],
                   wall_sec=r.get('wall_sec'), restarts=r.get('restarts', 0))
        row.update({k: r['final'][k] for k in FINAL_KEYS})
        rpc = r['final']['retain_per_class']; tpc = r['final']['test_per_class']
        for i, c in enumerate(['airplane', 'drone', 'helicopter']):
            row[f'retain_{c}'] = rpc[i]; row[f'test_{c}'] = tpc[i]
        row.update({k: r['control'][k] for k in CTRL_KEYS})
        T_f, T_r = r['T_f'], r['T_r']
        h = r.get('history', {})
        if h.get('a_f'):
            Js = [abs(f - T_f) + 2 * max(0.0, T_r - a) for f, a in zip(h['a_f'], h['a_r'])]
            j = int(np.argmin(Js))
            row['final_J'] = Js[-1]
            row['oracle_J'] = Js[j]          # best point along the trajectory
            row['oracle_iter'] = h['iter'][j]
        row['skipped_steps'] = r.get('skipped_steps', 0)
        row['diverged'] = bool(r.get('diverged', False))
        row['report_track_err_forget'] = abs(r['final']['report_forget_acc'] - T_f)
        row['report_retain_violation'] = max(0.0, T_r - r['final']['report_retain_acc'])
        rows.append(row)
    return pd.DataFrame(rows)


def aggregate(df, keys, group_cols):
    out = []
    for g, d in df.groupby(group_cols, sort=False, observed=True):
        row = dict(zip(group_cols, g if isinstance(g, tuple) else (g,)))
        row['n'] = len(d)
        for k in keys:
            if k not in d:
                continue
            v = d[k].astype(float).values
            m, h, _ = ci95(v)
            row[k] = fmt(m, h)
        out.append(row)
    return pd.DataFrame(out)


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def paired(df, a='pid', b='lv'):
    """Seed-paired differences a - b; columns are named mean_a / mean_b."""
    keys = ['report_forget_acc', 'report_retain_acc', 'test_forget_class_acc', 'test_other_classes_acc',
            'report_track_err_forget', 'report_retain_violation', 'sse_forget', 'tv_forget_tail',
            'crossings', 'rise_time', 'mia_auc_strength']
    rows = []
    for (sc, tg), d in df.groupby(['scenario', 'target'], observed=True):
        A = d[d.method == a].set_index('seed'); B = d[d.method == b].set_index('seed')
        seeds = sorted(set(A.index) & set(B.index))
        for k in keys:
            x = A.loc[seeds, k].astype(float).values; y = B.loc[seeds, k].astype(float).values
            ok = ~(np.isnan(x) | np.isnan(y)); x, y = x[ok], y[ok]
            if len(x) < 2:
                continue
            diff = x - y
            m, h, n = ci95(diff)
            try:
                pw = stats.wilcoxon(x, y).pvalue if np.any(diff != 0) else 1.0
            except ValueError:
                pw = np.nan
            pt = stats.ttest_rel(x, y).pvalue if np.std(diff) > 0 else 1.0
            rows.append(dict(scenario=sc, target=tg, comparison=f'{a} − {b}', metric=k, n=n, mean_a=x.mean(), mean_b=y.mean(),
                             diff=m, ci95=h, p_wilcoxon=pw, p_ttest=pt))
    res = pd.DataFrame(rows)
    if len(res):
        res['p_holm'] = np.nan
        for _, idx in res.groupby(['scenario', 'target', 'comparison'], observed=True).groups.items():
            pv = res.loc[idx, 'p_wilcoxon'].fillna(1.0).values
            res.loc[idx, 'p_holm'] = holm(pv)
        res['significant'] = res['p_holm'] < 0.05
    return res


def baseline_rows(recs):
    rows, cands = [], []
    for r in recs:
        for tg, s in r['selected'].items():
            T_f, T_r = TARGETS[tg]
            f = s['final']
            row = dict(scenario=r['scenario'], method=r['method'], target=tg, seed=r['seed'],
                       hp=json.dumps(s['hp']), n_search_runs=r['n_search_runs'], wall_sec=r['wall_sec'],
                       report_track_err_forget=abs(f['report_forget_acc'] - T_f),
                       report_retain_violation=max(0.0, T_r - f['report_retain_acc']),
                       both_ok=(f['report_forget_acc'] <= T_f + 0.05) and (f['report_retain_acc'] >= T_r))
            row.update({k: f[k] for k in FINAL_KEYS})
            for i, c in enumerate(['airplane', 'drone', 'helicopter']):
                row[f'retain_{c}'] = f['retain_per_class'][i]; row[f'test_{c}'] = f['test_per_class'][i]
            rows.append(row)
        for c in r['candidates']:
            cands.append(dict(scenario=r['scenario'], method=r['method'], seed=r['seed'],
                              hp=json.dumps(c['hp']), monitor_a_f=c['a_f'], monitor_a_r=c['a_r'],
                              **{f'rep_{k}': v for k, v in c['report'].items()}))
    return pd.DataFrame(rows), pd.DataFrame(cands)


def retrain_rows(recs):
    rows = []
    for r in recs:
        f = r['final']
        row = dict(scenario=r['scenario'], method='retrain', target='—', seed=r['seed'],
                   wall_sec=r.get('wall_sec'), best_val=r.get('best_val'))
        row.update({k: f[k] for k in FINAL_KEYS})
        for i, c in enumerate(['airplane', 'drone', 'helicopter']):
            row[f'retain_{c}'] = f['retain_per_class'][i]; row[f'test_{c}'] = f['test_per_class'][i]
        rows.append(row)
    return pd.DataFrame(rows)


def to_md(df, title):
    if df is None or len(df) == 0:
        return f"\n### {title}\n\n(no data)\n"
    try:
        body = df.to_markdown(index=False)
    except ImportError:                       # tabulate not installed
        body = "```\n" + df.to_string(index=False) + "\n```"
    return f"\n### {title}\n\n" + body + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.environ.get('REV_OUT', './rev_results'))
    a = ap.parse_args()
    S = os.path.join(a.out, 'summary'); os.makedirs(S, exist_ok=True)
    md = ["# Experiment summary — automatically generated\n",
          "All values: mean ± half-width of the 95% confidence interval (t-distribution); number of seeds `n`.\n",
          "`report_*` = report split disjoint from the monitoring split; `test_*` = test set.\n"]

    main_df = controller_rows(load(a.out, 'main'))
    ret_df = retrain_rows(load(a.out, 'retrain'))
    if len(main_df):
        main_df['target'] = pd.Categorical(main_df['target'], TARGET_ORDER, ordered=True)
        main_df = main_df.sort_values(['scenario', 'target', 'method', 'seed'])
        main_df.to_csv(os.path.join(S, 'main_raw.csv'), index=False)
        t1 = aggregate(main_df, FINAL_KEYS + ['report_track_err_forget', 'report_retain_violation', 'both_ok'],
                       ['scenario', 'target', 'method'])
        t2 = aggregate(main_df, CTRL_KEYS + ['wall_sec', 'restarts'], ['scenario', 'target', 'method'])
        t3 = pd.concat([paired(main_df, 'pid', 'lv'), paired(main_df, 'pid', 'bang_bang')], ignore_index=True)
        t3b = aggregate(main_df, ['final_J', 'oracle_J', 'oracle_iter', 'skipped_steps', 'diverged'],
                        ['scenario', 'target', 'method']) if 'oracle_J' in main_df else pd.DataFrame()
        t1.to_csv(os.path.join(S, 'main_final.csv'), index=False)
        t2.to_csv(os.path.join(S, 'main_control.csv'), index=False)
        t3.to_csv(os.path.join(S, 'paired_pid_vs_lv.csv'), index=False)
        md += [to_md(t1, 'T1 — Final accuracies (PID / LV)'), to_md(t2, 'T2 — Control metrics'),
               to_md(t3.round(4) if len(t3) else t3, 'T3 — Seed-paired comparisons: PID − LV and PID − bang-bang (Holm-corrected)'),
               to_md(t3b, 'T3b — Final vs. best-over-trajectory (oracle) tracking cost; divergence')]

    if len(ret_df):
        ret_df.to_csv(os.path.join(S, 'retrain_raw.csv'), index=False)
        md.append(to_md(aggregate(ret_df, FINAL_KEYS + ['best_val', 'wall_sec'], ['scenario']),
                        'Retrain-from-scratch reference'))

    b_recs = load(a.out, 'baselines')
    if b_recs:
        bdf, cdf = baseline_rows(b_recs)
        bdf['target'] = pd.Categorical(bdf['target'], TARGET_ORDER, ordered=True)
        bdf.to_csv(os.path.join(S, 'baselines_raw.csv'), index=False)
        cdf.to_csv(os.path.join(S, 'pareto_candidates.csv'), index=False)
        t4 = aggregate(bdf, ['report_forget_acc', 'report_retain_acc', 'test_forget_class_acc',
                             'test_other_classes_acc', 'report_track_err_forget', 'report_retain_violation',
                             'both_ok', 'mia_auc_strength'], ['scenario', 'target', 'method'])
        t4.to_csv(os.path.join(S, 'baselines.csv'), index=False)
        md.append(to_md(t4, 'T4 — Per-target selected baselines (selection on the monitoring split, measurement on the report split)'))

    pc_cols = ['scenario', 'method', 'target'] + [f'{s}_{c}' for s in ('retain', 'test')
                                                  for c in ('airplane', 'drone', 'helicopter')]
    parts = [d for d in (main_df if len(main_df) else None, ret_df if len(ret_df) else None) if d is not None]
    if parts:
        pc = pd.concat(parts, ignore_index=True)
        t5 = aggregate(pc, pc_cols[3:], ['scenario', 'target', 'method'])
        t5.to_csv(os.path.join(S, 'per_class.csv'), index=False)
        md.append(to_md(t5, 'T5 — Per-class accuracy (retain and test)'))

    abl = controller_rows(load(a.out, 'ablations'))
    if len(abl):
        seeds = set(abl.seed)
        ref = main_df[(main_df.target == 'balanced') & (main_df.seed.isin(seeds))] if len(main_df) else pd.DataFrame()
        both = pd.concat([ref, abl], ignore_index=True) if len(ref) else abl
        t6 = aggregate(both, ['report_forget_acc', 'report_retain_acc', 'test_forget_class_acc',
                              'test_other_classes_acc', 'report_track_err_forget', 'report_retain_violation',
                              'sse_forget', 'tv_forget_tail', 'forget_margin', 'rise_time'],
                       ['scenario', 'method'])
        t6.to_csv(os.path.join(S, 'ablations.csv'), index=False)
        md.append(to_md(t6, 'T6 — Ablations (Balanced; main PID/LV on the same seeds)'))

    gen = controller_rows(load(a.out, 'generalization'))
    if len(gen):
        gen['target'] = pd.Categorical(gen['target'], TARGET_ORDER, ordered=True)
        t7 = aggregate(gen, ['report_forget_acc', 'report_retain_acc', 'test_forget_class_acc',
                             'test_other_classes_acc', 'report_track_err_forget', 'both_ok'],
                       ['target', 'method'])
        t7.to_csv(os.path.join(S, 'generalization.csv'), index=False)
        md.append(to_md(t7, 'T7 — Generalization: forgetting the helicopter class (class gains transferred)'))

    cost = []
    for p in glob.glob(os.path.join(a.out, 'tuning', '*.json')):
        with open(p) as f:
            t = json.load(f)
        cost.append(dict(item='GA+PSO ' + os.path.basename(p)[:-5], evaluations=t['n_eval'],
                         wall_min=t['wall_sec'] / 60, best_J=t['best_J']))
    if len(main_df):
        for (m,), d in main_df.groupby(['method'], observed=True):
            cost.append(dict(item=f'{m} run (mean)', wall_min=d.wall_sec.mean() / 60))
    if b_recs:
        for (m,), d in bdf.drop_duplicates(['scenario', 'method', 'seed']).groupby(['method'], observed=True):
            cost.append(dict(item=f'baseline {m} (including search, mean)', evaluations=d.n_search_runs.iloc[0],
                             wall_min=d.wall_sec.mean() / 60))
    if len(ret_df):
        cost.append(dict(item='retrain (mean)', wall_min=ret_df.wall_sec.mean() / 60))
    if cost:
        cdf_ = pd.DataFrame(cost); cdf_.to_csv(os.path.join(S, 'cost.csv'), index=False)
        md.append(to_md(cdf_.round(3), 'T8 — Cost'))

    with open(os.path.join(S, 'summary.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(md))
    print(f"✓ Summary: {S}/summary.md")


if __name__ == '__main__':
    main()
