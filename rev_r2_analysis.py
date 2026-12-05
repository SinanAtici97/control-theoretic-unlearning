"""Supplementary comparison analyses; read existing results from rev_results (no new runs needed).

  python rev_r2_analysis.py indep       # paired tests on seeds 44-51 (not used for method selection)
  python rev_r2_analysis.py fidelity    # agreement/JS with the retrained model vs. achieved forget accuracy
  python rev_r2_analysis.py mechanism   # what drives the agreement gap (prediction distribution, conditional agreement)
  python rev_r2_analysis.py stdclass    # standard ResNet-18: per-class test/retain accuracy
  python rev_r2_analysis.py paperfigs   # paper figures (fidelity_paper, r2_tracking)
  python rev_r2_analysis.py all         # everything

All outputs go to rev_results/r2/<subcommand>/; existing files are not overwritten.
Head evaluations use cached backbone features and run on CPU by default (--device cuda for GPU).
Metric definitions are imported from rev_paper.py / rev_process.py / rev_eval.py.
"""
import argparse
import glob
import json
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)                      # rev.config default paths are relative
sys.path.insert(0, HERE)
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

import numpy as np
import pandas as pd
import torch
from scipy import stats

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from rev import config as C
from rev.data import get_cache, list_split, make_split
from rev.model_ops import build_model, head_state, load_head_state, load_original, logits_of
from rev_eval import distance, evaluate
from rev_paper import STY, tables as paper_tables
from rev_process import ci, load

SEEDS_REF = list(range(42, 47))            # retrain reference seeds
SC_FCLS = 1                                # drone
CLS_NAMES = ['airplane', 'drone', 'helicopter']
TARGET_MAP = {'conservative': (0.40, 0.80), 'balanced': (0.30, 0.70), 'aggressive': (0.20, 0.60)}
MAIN_METHODS = ['signed_p_c', 'signed_bang_bang_c', 'pid', 'lv']
R2_GROUPS = ['r2']                         # additional unlearning groups (models/<group>/...)
R2STD_GROUPS = ['std2_l4', 'std2_fc', 'r2std_l4']


# ─────────────────────────────────────────────────────────────
# Shared helpers
# ─────────────────────────────────────────────────────────────
def out_dir(root, name):
    d = os.path.join(root, 'r2', name)
    os.makedirs(d, exist_ok=True)
    return d


def md_table(df, floatfmt='.3f'):
    try:
        return df.to_markdown(index=False, floatfmt=floatfmt)
    except ImportError:
        return '```\n' + df.to_string(index=False) + '\n```'


def mpm(x, d=3):
    m, h, n = ci(list(x))
    if np.isnan(m):
        return '—'
    return f'{m:.{d}f} ± {h:.{d}f}' if not np.isnan(h) else f'{m:.{d}f}'


def agg_numeric(df, by, cols):
    """Group by `by`; per column return _mean, _ci (t-based 95% half-width) and n."""
    rows = []
    for key, d in df.groupby(by, sort=False, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(by, key))
        row['n'] = len(d)
        for c in cols:
            if c in d:
                m, h, _ = ci(d[c].astype(float).values)
                row[f'{c}_mean'], row[f'{c}_ci'] = m, h
        rows.append(row)
    return pd.DataFrame(rows)


def parse_target(target):
    """Parse a target name ('tf0.10_tr0.60' or conservative/balanced/aggressive) into (T_f, T_r); (nan, nan) if unparsable."""
    if target in TARGET_MAP:
        return TARGET_MAP[target]
    try:
        a, b = target.split('_')
        return float(a[2:]), float(b[2:])
    except Exception:
        return float('nan'), float('nan')


def iter_models(out, group):
    base = os.path.join(out, 'models', group)
    for p in sorted(glob.glob(os.path.join(base, '**', 's*.pt'), recursive=True)):
        parts = os.path.relpath(p, base).split(os.sep)
        if len(parts) != 4:
            continue
        sc, method, target, f = parts
        if sc not in ('class', 'subset', 'class_heli'):
            continue
        try:
            seed = int(f[1:-3])
        except ValueError:
            continue
        T_f, T_r = parse_target(target)
        yield dict(group=group, scenario=sc, method=method, target=target, seed=seed, T_f=T_f, T_r=T_r, path=p)


class SplitCtx:
    """Lightweight context sufficient for rev_eval.evaluate (no batch sources)."""
    def __init__(self, sc, seed, items, dev):
        self.scenario, self.seed, self.device = sc, seed, dev
        self.split = make_split(sc, seed, items)
        self.fcls = self.split['forget_class_idx']


class Env:
    """Original model, feature caches, and retrain references (loaded from caches)."""

    def __init__(self, out, device='cpu'):
        C.OUT_ROOT = out
        self.out = out
        self.dev = torch.device(device)
        self.model = load_original(C.MODEL_PATH, self.dev)
        self.orig = head_state(self.model)
        self.items = list_split('train')
        self.tc = get_cache(self.model, 'original', 'train', self.dev)
        self.te = get_cache(self.model, 'original', 'test', self.dev)
        self._ctx = {}
        self.ref = {}          # (sc, seed) -> dict(probs=..., preds=..., res=...)
        self._load_retrain()

    def ctx(self, sc, seed):
        if (sc, seed) not in self._ctx:
            self._ctx[(sc, seed)] = SplitCtx(sc, seed, self.items, self.dev)
        return self._ctx[(sc, seed)]

    def _load_retrain(self):
        for p in sorted(glob.glob(os.path.join(self.out, 'models', 'retrain', '*', 'retrain', 'none', 's*.pt'))):
            sc = p.split(os.sep)[-4]
            seed = int(os.path.basename(p)[1:-3])
            if sc not in ('class', 'subset') or seed not in SEEDS_REF:
                continue
            rm = build_model(self.dev)
            rm.load_state_dict(torch.load(p, map_location=self.dev, weights_only=True))
            rm.eval()
            tag = f'retrain_{sc}_s{seed}'
            rtc, rte = get_cache(rm, tag, 'train', self.dev), get_cache(rm, tag, 'test', self.dev)
            res, pr = evaluate(rm, self.ctx(sc, seed), rtc, rte)
            self.ref[(sc, seed)] = dict(probs=pr, res=res, preds=self.preds(rm, sc, seed, rtc, rte))
            del rm

    # Predictions of the model (shared backbone, head loaded)
    def preds(self, model, sc, seed, tc=None, te=None):
        tc, te = tc or self.tc, te or self.te
        s = self.ctx(sc, seed).split
        tr_y, te_y = tc['labels'], te['labels']
        fi = torch.tensor(s['report_forget'])
        tr_lg = logits_of(model, tc['feats'].to(self.dev)).cpu()
        te_lg = logits_of(model, te['feats'].to(self.dev)).cpu()
        m_t = te_y == self.ctx(sc, seed).fcls
        return dict(forget=tr_lg[fi].argmax(1).numpy(), test=te_lg[m_t].argmax(1).numpy(),
                    test_all=te_lg.argmax(1).numpy())

    def with_head(self, path):
        load_head_state(self.model, torch.load(path, map_location=self.dev, weights_only=True))
        return self.model

    def reset_head(self):
        load_head_state(self.model, self.orig)


# ─────────────────────────────────────────────────────────────
# 1) indep
# ─────────────────────────────────────────────────────────────
def cmd_indep(a):
    S = out_dir(a.out, 'indep')
    t0 = time.time()
    main_all = load(a.out, 'main')
    others = {g: load(a.out, g) for g in ('ablations', 'sweep', 'baselines', 'retrain')}
    work = os.path.join(S, '_work')
    if os.path.isdir(work):
        shutil.rmtree(work)

    def run(main_recs, tag):
        figs = os.path.join(work, tag, 'figs')
        os.makedirs(figs, exist_ok=True)
        # Same table routine as the main pipeline; only the main group is swapped
        T = paper_tables(main_recs, others['ablations'], others['sweep'], others['baselines'], others['retrain'],
                         figs, os.path.join(work, 'missing', 'eval_raw.csv'))
        return os.path.abspath(T)

    # ── regression check: all seeds ──
    T_all = run(main_all, 'all')
    ref_dir = os.path.join(a.out, 'paper', 'tables')
    reg = []
    for name in ('tab_main.csv', 'tab_paired.csv'):
        new, old = os.path.join(T_all, name), os.path.join(ref_dir, name)
        same_bytes = open(new, 'rb').read() == open(old, 'rb').read()
        dn, do = pd.read_csv(new), pd.read_csv(old)
        same_df = dn.equals(do)
        reg.append((name, same_bytes, same_df, dn.shape, do.shape))
    reg_ok = all(r[1] for r in reg)

    # ── seeds 44-51 only ──
    seeds = list(range(a.seed_lo, a.seed_hi + 1))
    main_sub = [r for r in main_all if r['seed'] in seeds]
    T_sub = run(main_sub, 'sub')
    tm_sub = pd.read_csv(os.path.join(T_sub, 'tab_main.csv'))
    tp_sub = pd.read_csv(os.path.join(T_sub, 'tab_paired.csv'))
    tm_all = pd.read_csv(os.path.join(T_all, 'tab_main.csv'))
    tp_all = pd.read_csv(os.path.join(T_all, 'tab_paired.csv'))
    sfx = f's{seeds[0]}_{seeds[-1]}'
    tm_sub.to_csv(os.path.join(S, f'tab_main_{sfx}.csv'), index=False)
    shutil.copyfile(os.path.join(T_sub, 'tab_paired.csv'), os.path.join(S, f'tab_paired_{sfx}.csv'))
    shutil.copyfile(os.path.join(T_sub, 'tab_main.csv'), os.path.join(S, f'tab_main_{sfx}.csv'))
    shutil.rmtree(work)

    # ── side-by-side markdown ──
    key7 = [('forget', 'report_forget_acc'), ('retain', 'report_retain_acc'), ('test_fcls', 'test_forget_class_acc'),
            ('test_other', 'test_other_classes_acc'), ('abs_err', '|a_f−T_f|'), ('forget_ok', 'spec F'),
            ('retain_ok', 'spec R')]
    key8 = [('ss_bias', 'ss_bias'), ('ss_std', 'ss_std'), ('reach_time', 'reach_time'), ('undershoot', 'undershoot'),
            ('relearn_steps', 'relearn_steps')]
    idx = ['scenario', 'target', 'method']
    mm = tm_all.merge(tm_sub, on=idx, suffixes=('_all', '_sub'), how='outer')

    def side(keys):
        d = mm[idx + ['n_all', 'n_sub']].copy()
        for k, lab in keys:
            d[f'{lab} [all]'] = mm[f'{k}_all']
            d[f'{lab} [{seeds[0]}-{seeds[-1]}]'] = mm[f'{k}_sub']
        return d

    pm = tp_all.merge(tp_sub, on=['comparison', 'scenario', 'target', 'metric'], suffixes=('_all', '_sub'), how='right')
    pv = pm[['comparison', 'scenario', 'target', 'metric', 'n_sub', 'diff_sub', 'ci95_sub', 'p_sub', 'p_holm_sub',
             'n_all', 'diff_all', 'ci95_all', 'p_all', 'p_holm_all']].copy()
    pv.columns = ['comparison', 'scenario', 'target', 'metric', f'n[{sfx}]', 'diff', 'CI95±', 'p (uncorrected)',
                  'p_Holm', 'n[all]', 'diff[all]', 'CI95±[all]', 'p[all]', 'p_Holm[all]']
    nsig_sub = int((tp_sub.p_holm < 0.05).sum()); nsig_all = int((tp_all.p_holm < 0.05).sum())
    nraw_sub = int((tp_sub.p < 0.05).sum()); nraw_all = int((tp_all.p < 0.05).sum())
    pmin = tp_sub.p.min(); hmin = tp_sub.p_holm.min()
    ns = sorted(tp_sub.n.unique())

    L = [f'# Independent-seed analysis (seeds {seeds[0]}–{seeds[-1]}; n={len(seeds)})', '',
         f'Generated by: `python rev_r2_analysis.py indep` — {time.strftime("%Y-%m-%d %H:%M")}', '',
         '## Regression check (all seeds → existing tables)', '',
         'rev_paper.tables() was called with the same input (all seeds); the output was compared with rev_results/paper/tables/:', '']
    for n_, sb, sd, s1, s2 in reg:
        L.append(f'- `{n_}`: byte-identical = **{sb}**, DataFrame equal = {sd}, shape new {s1} / existing {s2}')
    L += ['', f'**Result: {"PASSED — identical" if reg_ok else "DIFFERENCE FOUND — see below"}**', '']
    L += ['## Note on statistical power', '',
          f'- With 8 seeds, the smallest p a two-sided paired Wilcoxon test can attain (no ties/zero differences, exact distribution) is 2/2^8 = 2/256 ≈ 0.0078.',
          '- With Holm correction over the 7-metric family, the smallest attainable corrected p = 7 × 2/256 ≈ 0.0547 > 0.05. '
          'Hence with n=8 no comparison can fall below 0.05 after Holm correction; this is a power limit, not evidence of no effect.',
          f'- Observed in this run: smallest uncorrected p = {pmin:.4f}, smallest Holm p = {hmin:.4f}; '
          f'p<0.05 (uncorrected) {nraw_sub}/{len(tp_sub)} (all seeds: {nraw_all}/{len(tp_all)}); '
          f'Holm p<0.05 {nsig_sub}/{len(tp_sub)} (all seeds: {nsig_all}/{len(tp_all)}). Values of n in the pairs: {ns}.',
          '- Therefore, for seeds 44–51 the main information is the uncorrected p and the 95% CI (diff = first method − second method; '
          'CI95± is the t-based half-width). The Holm column is within the same 7-metric family (per comparison × scenario × target).', '',
          f'## Table 7-like: final state (mean ± 95% CI) — all seeds vs {seeds[0]}–{seeds[-1]}', '', md_table(side(key7)), '',
          f'## Table 8-like: process metrics — all seeds vs {seeds[0]}–{seeds[-1]}', '', md_table(side(key8)), '',
          f'## Paired tests (Wilcoxon; Holm: 7-metric family) — seeds {seeds[0]}–{seeds[-1]}, next to all seeds', '',
          md_table(pv, '.4f'), '']
    with open(os.path.join(S, f'indep_{sfx}.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(L))
    print(f'✓ indep: regression {"OK (identical)" if reg_ok else "DIFFERENCE"}; smallest p={pmin:.4f}, Holm={hmin:.4f}  '
          f'[{time.time() - t0:.0f} s]  → {S}')
    return reg_ok


# ─────────────────────────────────────────────────────────────
# 2) fidelity
# ─────────────────────────────────────────────────────────────
def fid_select(m):
    g = m['group']
    if g == 'sweep':
        return m['method'] == 'signed_p_c'
    if g == 'main':
        return m['method'] in MAIN_METHODS
    return True        # baselines, r2, ...


def cmd_fidelity(a):
    S = out_dir(a.out, 'fidelity')
    t0 = time.time()
    env = Env(a.out, a.device)
    rows = []
    # original and retrain (reference points)
    for (sc, seed), r in sorted(env.ref.items()):
        rows.append(dict(group='retrain', scenario=sc, method='retrain', target='—', T_f=np.nan, T_r=np.nan, seed=seed,
                         **r['res']))
        res, pr = evaluate(env.model, env.ctx(sc, seed), env.tc, env.te)
        res.update(distance(pr, r['probs']))
        rows.append(dict(group='original', scenario=sc, method='original', target='—', T_f=np.nan, T_r=np.nan,
                         seed=seed, **res))
    skipped = {}
    for g in a.groups:
        ms = [m for m in iter_models(a.out, g) if fid_select(m)]
        if not ms:
            skipped[g] = 'models/%s/ missing or empty — skipped' % g
            print(f'  ⚠ {g}: no model, skipped')
            continue
        n = 0
        for m in ms:
            if (m['scenario'], m['seed']) not in env.ref:
                continue
            env.with_head(m['path'])
            res, pr = evaluate(env.model, env.ctx(m['scenario'], m['seed']), env.tc, env.te)
            res.update(distance(pr, env.ref[(m['scenario'], m['seed'])]['probs']))
            env.reset_head()
            rows.append(dict(**{k: v for k, v in m.items() if k != 'path'}, **res))
            n += 1
        print(f'  ✓ {g}: {n} model')
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(S, 'fidelity_raw.csv'), index=False)

    cols = ['report_forget_acc', 'report_retain_acc', 'test_forget_class_acc', 'test_other_classes_acc',
            'agree_forget', 'js_forget', 'kl_forget', 'agree_test_fcls', 'js_test_fcls', 'kl_test_fcls',
            'agree_test_other', 'js_test_other', 'mia_auc']
    summ = agg_numeric(df, ['group', 'scenario', 'method', 'target', 'T_f'], cols)
    summ.to_csv(os.path.join(S, 'fidelity_summary.csv'), index=False)

    for view, lab in (('test_fcls', 'test drone images'), ('forget', 'forget set (train drones)')):
        fig_fidelity(summ, view, lab, S)

    # markdown
    show = summ[['group', 'scenario', 'method', 'target', 'n', 'report_forget_acc_mean', 'report_retain_acc_mean',
                 'agree_forget_mean', 'js_forget_mean', 'agree_test_fcls_mean', 'js_test_fcls_mean']].copy()
    show.columns = ['group', 'scenario', 'method', 'target', 'n', 'forget_acc(report)', 'retain_acc(report)',
                    'agree(forget set)', 'JS(forget set)', 'agree(test drone)', 'JS(test drone)']
    L = ['# Agreement with retrain and JS — by achieved forget accuracy', '',
         'Each row is the mean over seeds 42–46 (paired with the retrain model of the same (scenario, seed)). '
         'agree = argmax-prediction agreement, JS = Jensen–Shannon divergence (definitions in rev_eval.py). '
         'forget_acc/retain_acc are from the report split.', '']
    for g, why in skipped.items():
        L.append(f'- `{g}`: {why}')
    L += ['', md_table(show, '.3f'), '']
    with open(os.path.join(S, 'fidelity.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(L))
    print(f'✓ fidelity: {len(df)} rows [{time.time() - t0:.0f} s] → {S}')


MARK = {'signed_bang_bang_c': ('s', '#4d9221'), 'pid': ('^', '#2166ac'), 'lv': ('D', '#35978f'),
        'finetune': ('v', '#7f7f7f'), 'grad_ascent': ('<', '#d6604d'), 'neggrad_plus': ('>', '#8073ac'),
        'random_label': ('P', '#a6761d'), 'salun': ('X', '#e7298a'), 'ssd': ('h', '#1b7837'),
        'signed_p_c': ('o', '#b2182b')}
EXTRA_C = ['#e6ab02', '#66a61e', '#1f78b4', '#a6cee3', '#fb9a99', '#cab2d6']


def fig_fidelity(summ, view, lab, S):
    scs = [s for s in ('class', 'subset') if (summ.scenario == s).any()]
    fig, ax = plt.subplots(len(scs), 2, figsize=(7.4, 2.9 * len(scs)), squeeze=False)
    extra, labels_done = {}, set()
    for i, sc in enumerate(scs):
        d = summ[summ.scenario == sc]
        for j, (ycol, yl) in enumerate(((f'agree_{view}', 'Agreement with retrain'), (f'js_{view}', 'JS divergence to retrain'))):
            a_ = ax[i, j]
            sw = d[(d.group == 'sweep') & (d.method == 'signed_p_c')].sort_values('report_forget_acc_mean')
            if len(sw):
                a_.errorbar(sw.report_forget_acc_mean, sw[f'{ycol}_mean'], yerr=sw[f'{ycol}_ci'].fillna(0), color='#b2182b',
                            lw=1.3, marker='o', ms=3, capsize=1.5, elinewidth=0.6,
                            label='Signed P, target sweep' if 'sw' not in labels_done else None)
                labels_done.add('sw')
            for _, r in d[d.group != 'sweep'].iterrows():
                m = r['method']
                if m in ('retrain',):
                    continue
                if m == 'original':
                    mk, col, name = '*', 'k', 'Original'
                elif m in MARK:
                    mk, col = MARK[m]; name = STY.get(m, (m,))[0] if m in STY else m
                else:
                    if m not in extra:
                        extra[m] = (['p', 'H', '8', 'd', '1', '2'][len(extra) % 6], EXTRA_C[len(extra) % len(EXTRA_C)])
                    mk, col = extra[m]; name = m
                if r['group'] == 'main' and m == 'signed_p_c':
                    name = 'Signed P, main targets'; mk, col = 'o', '#b2182b'
                    face = 'white'
                else:
                    face = col
                a_.errorbar(r.report_forget_acc_mean, r[f'{ycol}_mean'], yerr=None if np.isnan(r[f'{ycol}_ci']) else r[f'{ycol}_ci'],
                            marker=mk, ms=5.5, mfc=face, mec=col, color=col, ls='none', elinewidth=0.5,
                            label=name if name not in labels_done else None)
                labels_done.add(name)
            a_.set_xlabel('Achieved forget accuracy (report split)')
            a_.set_ylabel(yl)
            a_.set_title(f'{sc}: {lab}', fontsize=8)
            a_.grid(alpha=0.25, lw=0.4)
            if j == 0:
                a_.set_ylim(top=1.02)
            else:
                a_.set_ylim(bottom=-0.01)
    hh = {}
    for a_ in ax.ravel():
        for h_, l_ in zip(*a_.get_legend_handles_labels()):
            hh.setdefault(l_, h_)
    fig.legend(list(hh.values()), list(hh.keys()), loc='lower center', ncol=4, frameon=False, fontsize=6.5,
               bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.12 if len(scs) == 2 else 0.2, 1, 1))
    name = f'fig_fidelity_{view}'
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(S, f'{name}.{ext}'), dpi=300, bbox_inches='tight')
    plt.close(fig)


# ─────────────────────────────────────────────────────────────
# 3) mechanism
# ─────────────────────────────────────────────────────────────
def mech_select(m, a):
    g = m['group']
    if m['scenario'] not in a.scenarios:
        return False
    if g == 'sweep':
        return m['method'] == 'signed_p_c' and any(abs(m['T_f'] - t) < 1e-9 for t in (0.05, 0.10, 0.20))
    if g == 'main':
        return m['method'] in a.mech_main
    if g == 'baselines':
        return m['method'] in ('random_label', 'salun')
    return True


def mech_stats(p, pr):
    """Agreement decomposition between model predictions p and retrain predictions pr on the same samples (classes: 0 airplane, 1 drone, 2 helicopter)."""
    n = len(p)
    d = {f'frac_{c}': float((p == i).mean()) for i, c in enumerate(CLS_NAMES)}
    wrong = p != SC_FCLS
    r_wrong = pr != SC_FCLS
    d['n'] = n
    d['agree'] = float((p == pr).mean())
    d['comp_drone_both'] = float(((p == SC_FCLS) & (pr == SC_FCLS)).mean())      # both predict drone (correct recognition)
    d['comp_same_wrong'] = float((wrong & (p == pr)).mean())                      # both predict the same non-drone class
    d['comp_disagree'] = 1.0 - d['agree']
    d['cond_same_given_wrong'] = float((p[wrong] == pr[wrong]).mean()) if wrong.any() else np.nan   # P(same class | model wrong)
    both = wrong & r_wrong
    d['cond_same_given_both_wrong'] = float((p[both] == pr[both]).mean()) if both.any() else np.nan
    d['wrong_airplane_share'] = float((p[wrong] == 0).mean()) if wrong.any() else np.nan   # share of wrong predictions that are airplane
    d['ret_wrong_airplane_share'] = float((pr[r_wrong] == 0).mean()) if r_wrong.any() else np.nan
    d['model_wrong_frac'] = float(wrong.mean())
    d['ret_wrong_frac'] = float(r_wrong.mean())
    return d


def cmd_mechanism(a):
    S = out_dir(a.out, 'mechanism')
    t0 = time.time()
    env = Env(a.out, a.device)
    rows = []

    def add(meta, sc, seed, preds):
        pr = env.ref[(sc, seed)]['preds']
        for setname, key in (('forget_report', 'forget'), ('test_drone', 'test')):
            rows.append(dict(**meta, scenario=sc, seed=seed, set=setname, **mech_stats(preds[key], pr[key])))

    for (sc, seed) in sorted(env.ref):
        if sc not in a.scenarios:
            continue
        add(dict(group='retrain', method='retrain', target='—', T_f=np.nan), sc, seed, env.ref[(sc, seed)]['preds'])
        add(dict(group='original', method='original', target='—', T_f=np.nan), sc, seed, env.preds(env.model, sc, seed))
    skipped = {}
    for g in a.groups:
        ms = [m for m in iter_models(a.out, g) if mech_select(m, a)]
        if not ms:
            skipped[g] = 'no model to select — skipped'
            print(f'  ⚠ {g}: no model, skipped')
            continue
        for m in ms:
            if (m['scenario'], m['seed']) not in env.ref:
                continue
            env.with_head(m['path'])
            pd_ = env.preds(env.model, m['scenario'], m['seed'])
            env.reset_head()
            add(dict(group=m['group'], method=m['method'], target=m['target'], T_f=m['T_f']), m['scenario'], m['seed'], pd_)
        print(f'  ✓ {g}: {len(ms)} model')
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(S, 'mechanism_raw.csv'), index=False)
    cols = ['frac_airplane', 'frac_drone', 'frac_helicopter', 'agree', 'comp_drone_both', 'comp_same_wrong', 'comp_disagree',
            'cond_same_given_wrong', 'cond_same_given_both_wrong', 'wrong_airplane_share', 'ret_wrong_airplane_share',
            'model_wrong_frac', 'ret_wrong_frac']
    summ = agg_numeric(df, ['set', 'scenario', 'group', 'method', 'target', 'T_f'], cols)
    summ.to_csv(os.path.join(S, 'mechanism_summary.csv'), index=False)

    L = ['# Mechanism of the agreement gap', '',
         'Seeds 42–46, matched sample-by-sample with the retrain model of the same seed; mean ± 95% CI. '
         '"forget_report": forget report split (training drones); "test_drone": drone images in the test set. '
         'Classes: 0 airplane, 1 drone, 2 helicopter.', '',
         'Columns: `frac_*` = fraction of predicted classes; `agree` = fraction choosing the same class as retrain; '
         '`comp_drone_both` = both said drone (the "correct recognition" component of agreement); `comp_same_wrong` = the model chose a non-drone class and the same class as retrain '
         '(the "same class when wrong" component); agree = comp_drone_both + comp_same_wrong. '
         '`P(same|wrong)` = fraction with the same class as retrain when the model predicts a non-drone class (conditional agreement); '
         '`P(same|both wrong)` is the same but restricted to samples where retrain also chose a non-drone class; '
         'in the class scenario retrain never chooses drone, so comp_drone_both = 0 and agree = (1 − frac_drone) × P(same|wrong): '
         'agreement factorizes into "not recognizing drone" (low frac_drone) and "choosing the same class when wrong". '
         '`airplane share of wrong` = fraction of non-drone predictions that are airplane (`retrain airplane share` for retrain).', '']
    for g, why in skipped.items():
        L.append(f'- `{g}`: {why}')
    for setname in ('forget_report', 'test_drone'):
        d = summ[summ.set == setname]
        for sc in a.scenarios:
            e = d[d.scenario == sc]
            if not len(e):
                continue
            t = pd.DataFrame(dict(
                group=e.group, method=e.method, target=e.target, n=e.n,
                airplane=[f'{m:.3f}' for m in e.frac_airplane_mean], drone=[f'{m:.3f}' for m in e.frac_drone_mean],
                helicopter=[f'{m:.3f}' for m in e.frac_helicopter_mean],
                agree=[f'{m:.3f} ± {c:.3f}' for m, c in zip(e.agree_mean, e.agree_ci)],
                drone_both=[f'{m:.3f}' for m in e.comp_drone_both_mean],
                same_wrong=[f'{m:.3f}' for m in e.comp_same_wrong_mean],
               **{'P(same|wrong)': [f'{m:.3f}' for m in e.cond_same_given_wrong_mean],
                  'P(same|both wrong)': [f'{m:.3f}' for m in e.cond_same_given_both_wrong_mean],
                  'airplane share of wrong': [f'{m:.3f}' for m in e.wrong_airplane_share_mean],
                  'retrain airplane share': [f'{m:.3f}' for m in e.ret_wrong_airplane_share_mean]}))
            L += [f'## {sc} — {setname}', '', md_table(t), '']
    with open(os.path.join(S, 'mechanism.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(L))
    print(f'✓ mechanism: {len(df)} rows [{time.time() - t0:.0f} s] → {S}')


# ─────────────────────────────────────────────────────────────
# 4) stdclass
# ─────────────────────────────────────────────────────────────
def cmd_stdclass(a):
    S = out_dir(a.out, 'stdclass')
    t0 = time.time()
    rows, skipped = [], []
    for g in R2STD_GROUPS:
        R = load(a.out, g)
        if not R:
            skipped.append(g)
            print(f'  ⚠ {g}: no runs, skipped')
            continue
        for r in R:
            f = r['final']
            tp, rp = f['test_per_class'], f['retain_per_class']
            kept = [0, 2]
            vals = dict(test_airplane=tp[0], test_helicopter=tp[2], retain_airplane=rp[0], retain_helicopter=rp[2])
            rows.append(dict(group=g, scenario=r['scenario'], method=r['method'], target=r['target'], seed=r['seed'],
                             report_forget_acc=f['report_forget_acc'], test_drone=tp[1],
                             **vals, min_test_kept=min(tp[i] for i in kept), min_retain_kept=min(rp[i] for i in kept),
                             min_kept_any=min(list(vals.values())), test_other=f['test_other_classes_acc']))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(S, 'stdclass_raw.csv'), index=False)
    cols = ['report_forget_acc', 'test_drone', 'test_airplane', 'test_helicopter', 'retain_airplane', 'retain_helicopter',
            'test_other', 'min_test_kept', 'min_retain_kept', 'min_kept_any']
    rows = []
    for key, d in df.groupby(['group', 'scenario', 'method', 'target'], sort=False):
        row = dict(zip(['group', 'scenario', 'method', 'target'], key), n=len(d))
        for c in cols:
            m, h, _ = ci(d[c].values)
            row[f'{c}_mean'], row[f'{c}_ci'] = m, h
        # worst case across seeds of the per-seed minimum class accuracy
        row['worst_seed_min_kept'] = float(d.min_kept_any.min())
        row['worst_seed'] = int(d.loc[d.min_kept_any.idxmin(), 'seed'])
        row['worst_seed_min_test'] = float(d.min_test_kept.min())
        row['worst_seed_min_retain'] = float(d.min_retain_kept.min())
        rows.append(row)
    summ = pd.DataFrame(rows)
    summ.to_csv(os.path.join(S, 'stdclass_summary.csv'), index=False)

    order = {'conservative': 0, 'balanced': 1, 'aggressive': 2}
    summ = summ.assign(_t=summ.target.map(order)).sort_values(['group', '_t', 'method']).drop(columns='_t')
    t = pd.DataFrame(dict(
        group=summ.group, method=[STY.get(m, (m,))[0] for m in summ.method], target=summ.target, n=summ.n,
        forget_rep=[mpm([m]) if np.isnan(c) else f'{m:.3f} ± {c:.3f}' for m, c in zip(summ.report_forget_acc_mean, summ.report_forget_acc_ci)],
        **{f'{k}': [f'{m:.4f} ± {c:.4f}' for m, c in zip(summ[f'{k}_mean'], summ[f'{k}_ci'])]
           for k in ('test_airplane', 'test_helicopter', 'retain_airplane', 'retain_helicopter')},
        worst_seed_min=[f'{v:.4f} (s{s})' for v, s in zip(summ.worst_seed_min_kept, summ.worst_seed)]))
    L = ['# Standard ResNet-18: per-class accuracy on the retained classes (airplane, helicopter)', '',
         'class scenario (drone is forgotten). Mean ± 95% CI, seeds 42–46. `worst_seed_min` = the worst across seeds of the smallest of the four per-seed values '
         '(test/retain × airplane/helicopter) (seed in parentheses). '
         'retain_* = per-class accuracy on the training retain set; test_* = test set.']
    if skipped:
        L.append(f'\nSkipped groups (no runs): {", ".join(skipped)}')
    L += ['', md_table(t, '.4f'), '']
    with open(os.path.join(S, 'stdclass.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(L))
    print(f'✓ stdclass: {len(df)} runs [{time.time() - t0:.0f} s] → {S}')


# ─────────────────────────────────────────────────────────────
# 5) paperfigs: two paper figures (class-level fidelity, tracking trajectories)
# ─────────────────────────────────────────────────────────────
PF_STYLE = [  # (label, group, method, marker, color)
    ('Signed P, main targets', 'main', 'signed_p_c', 'o', '#b2182b'),
    ('Signed P, sign-restricted', 'r2', 'signed_p_c_pos', 'o', '#ef8a62'),
    ('Dual ascent', 'r2', 'dual_ascent_c', 'p', '#762a83'),
    ('Adaptive learning rate', 'r2', 'adaptive_lr_c', 'H', '#e6ab02'),
    ('Signed bang-bang', 'main', 'signed_bang_bang_c', 's', '#4d9221'),
    ('Gated PID', 'main', 'pid', '^', '#2166ac'),
    ('LV-inspired', 'main', 'lv', 'D', '#35978f'),
    ('Fine-tuning', 'baselines', 'finetune', 'v', '#7f7f7f'),
    ('Gradient ascent', 'baselines', 'grad_ascent', '<', '#d6604d'),
    ('NegGrad+', 'baselines', 'neggrad_plus', '>', '#8073ac'),
    ('Random labels', 'baselines', 'random_label', 'P', '#a6761d'),
    ('SalUn', 'baselines', 'salun', 'X', '#e7298a'),
    ('SSD', 'baselines', 'ssd', 'h', '#1b7837'),
]


def paperfig_fidelity(a):
    S = out_dir(a.out, 'fidelity')
    summ = pd.read_csv(os.path.join(S, 'fidelity_summary.csv'))
    d = summ[summ.scenario == 'class']
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.2))
    panels = (('agree_forget', 'Agreement with retrained model'), ('js_forget', 'JS divergence to retrained model'))
    for j, (ycol, yl) in enumerate(panels):
        a_ = ax[j]
        sw = d[(d.group == 'sweep') & (d.method == 'signed_p_c')].sort_values('report_forget_acc_mean')
        a_.errorbar(sw.report_forget_acc_mean, sw[f'{ycol}_mean'], yerr=sw[f'{ycol}_ci'].fillna(0), color='#b2182b',
                    lw=1.2, marker='o', ms=3, capsize=1.5, elinewidth=0.6, alpha=0.9, label='Signed P, target sweep', zorder=2)
        for lab, g, m, mk, col in PF_STYLE:
            e = d[(d.group == g) & (d.method == m)]
            if not len(e):
                continue
            face = 'white' if m == 'signed_p_c' else col
            a_.errorbar(e.report_forget_acc_mean, e[f'{ycol}_mean'], yerr=e[f'{ycol}_ci'].fillna(0).values, marker=mk,
                        ms=5.5, mfc=face, mec=col, color=col, ls='none', elinewidth=0.7, capsize=1.5, label=lab, zorder=3)
        o = d[d.group == 'original']
        if len(o):
            a_.errorbar(o.report_forget_acc_mean, o[f'{ycol}_mean'], yerr=o[f'{ycol}_ci'].fillna(0).values, marker='*',
                        ms=9, color='k', ls='none', elinewidth=0.7, capsize=1.5, label='Original', zorder=3)
        a_.set_xlabel('Achieved forget accuracy (report split)')
        a_.set_ylabel(yl)
        a_.set_xlim(-0.04, 1.04)
        a_.grid(alpha=0.25, lw=0.4)
        if j == 0:
            a_.set_ylim(-0.02, 1.02)
        else:
            a_.set_ylim(bottom=-0.01)
        a_.set_title('(a)' if j == 0 else '(b)', fontsize=9, loc='left')
    hh, ll = ax[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.2, 1, 1))
    fig.legend(hh, ll, loc='lower center', ncol=5, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 0.0),
               columnspacing=1.2, handletextpad=0.4)
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(S, f'fig_fidelity_paper.{ext}'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'✓ paperfigs: {S}/fig_fidelity_paper.png')


def paperfig_tracking(a):
    from rev_process import BAND, traj
    S = os.path.join(a.out, 'r2')
    os.makedirs(S, exist_ok=True)
    seeds = set(range(42, 52))
    spec = [('Signed P', 'main', 'signed_p_c', '#d62728', '-'),
            ('Signed P, sign-restricted', 'r2', 'signed_p_c_pos', '#ef8a62', '--'),
            ('Dual ascent', 'r2', 'dual_ascent_c', '#762a83', '-.'),
            ('Adaptive learning rate', 'r2', 'adaptive_lr_c', '#e6ab02', ':')]
    by = {'main': load(a.out, 'main'), 'r2': load(a.out, 'r2')}
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=True)
    T = 0.30
    for j, (sc, title) in enumerate((('class', 'Class-level, Balanced ($T_f$=0.30)'),
                                     ('subset', 'Subset-level, Balanced ($T_f$=0.30)'))):
        a_ = ax[j]
        for lab, g, m, col, ls in spec:
            recs = [r for r in by[g] if r['scenario'] == sc and r['target'] == 'balanced' and r['method'] == m
                    and r['seed'] in seeds]
            if not recs:
                print(f'  ⚠ {sc}/{m}: no runs')
                continue
            it, mu, h = traj(recs, 'a_f')
            a_.plot(it, mu, color=col, ls=ls, lw=1.5, label=lab)
            a_.fill_between(it, mu - h, mu + h, color=col, alpha=0.15, lw=0)
        a_.axhline(T, color='k', ls='--', lw=1, label='Target $T_f$')
        a_.axhspan(T - BAND, T + BAND, color='k', alpha=0.07, lw=0, label='$T_f \\pm 0.05$ band')
        a_.set_title(title, fontsize=9)
        a_.set_xlim(0, None)
        a_.set_ylim(-0.02, 1.02)
        a_.set_xlabel('Iteration')
        a_.grid(alpha=0.25, lw=0.4)
        if j == 0:
            a_.set_ylabel('Forget accuracy (monitoring split)')
    hh, ll = ax[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.legend(hh, ll, loc='lower center', ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 0.0))
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(S, f'fig_r2_tracking.{ext}'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'✓ paperfigs: {S}/fig_r2_tracking.png')


def cmd_paperfigs(a):
    paperfig_fidelity(a)
    paperfig_tracking(a)


# ─────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['indep', 'fidelity', 'mechanism', 'stdclass', 'paperfigs', 'all'])
    ap.add_argument('--out', default=C.OUT_ROOT)
    ap.add_argument('--device', default='cpu', help='device for head evaluation (default cpu: do not touch the GPU)')
    ap.add_argument('--groups', nargs='+', default=['sweep', 'main', 'baselines'] + R2_GROUPS,
                    help="model groups for fidelity/mechanism (skipped if 'r2' is absent)")
    ap.add_argument('--seed-lo', type=int, default=44)
    ap.add_argument('--seed-hi', type=int, default=51)
    ap.add_argument('--scenarios', nargs='+', default=['class'], help='scenarios for mechanism')
    ap.add_argument('--mech-main', nargs='+', default=['signed_p_c', 'pid'], help='mechanism: methods of the main group')
    a = ap.parse_args()
    a.out = os.path.abspath(a.out)
    C.OUT_ROOT = a.out
    cmds = ['indep', 'fidelity', 'mechanism', 'stdclass'] if a.cmd == 'all' else [a.cmd]
    for c in cmds:
        globals()[f'cmd_{c}'](a)


if __name__ == '__main__':
    main()
