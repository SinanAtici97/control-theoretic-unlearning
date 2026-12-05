"""Analyses for the pre-specified decision rules, duplicate checks, pilot re-scoring, and figures.

  python rev_r3_analysis.py e7        # near-duplicate definitions sensitivity + train md5 groups x splits (no runs needed)
  python rev_r3_analysis.py e7b --group main   # within-split twin effect (for the primary group: --group r3)
  python rev_r3_analysis.py e8        # re-score the pilot grid of the proposed controller (runs/pilot, seeds 42-43) with the common rule (no runs needed)
  python rev_r3_analysis.py e8r3      # score the signed_p_c grid of the r3pilot group with the common rule
  python rev_r3_analysis.py bridge    # compare r3bridge (signed_p_c, class, seeds 42-43) with the main group (seeds 42-51)
  python rev_r3_analysis.py tables    # tab_r3_main / paired / offset / superiority / seedcmp
  python rev_r3_analysis.py fid       # fidelity: agreement with retrain, JS, airplane share among errors, deviation from the sweep curve
  python rev_r3_analysis.py figs      # tracking and momentum-ablation figures (png+pdf, 300 dpi)
  python rev_r3_analysis.py decide    # pre-specified decision rules -> rev_results/r3/decisions.md/.json (run tables/bridge/e8r3/fid first)
  python rev_r3_analysis.py all

Outputs go to rev_results/r3/<subcommand>/; nothing under rev_results/r2/ is written.
Test mode: --group r2 reads the main + r2 groups as if they were the primary group (default seeds 42-51);
outputs then go to rev_results/r3/_test_r2/.
"""
import argparse
import glob
import hashlib
import json
import os
import time
from collections import defaultdict

from rev_r3_util import *      # noqa: F401,F403  (np, pd, os, ci, fmt, load, paired_tests, process_metrics, ...)
from rev_r3_util import (BAND, EXTRA_KEYS, HERE, LOWER_BETTER, PRIMARY_KEYS, SIGNED_ALTS, SIGNED_BASE, STYLE,
                         TARGETS, TORDER, ci, fmt, label_of, load_records, md_table, order_methods, parse_seeds,
                         process_metrics, run_frame, save_fig, style_of, traj, paired_tests)
import numpy as np
import pandas as pd
from scipy import stats

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


# ─────────────────────────────────────────────────────────────
def out_root(a, sub, test_scoped=True):
    """Output directory rev_results/r3/<sub> (rev_results/r3/_test_<group>/<sub> for non-primary test groups)."""
    base = os.path.join(a.out, 'r3')
    if test_scoped and a.group != 'r3':
        base = os.path.join(base, f'_test_{a.group}')
    d = os.path.join(base, sub)
    os.makedirs(d, exist_ok=True)
    return d


def write_md(path, lines):
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))


def default_seeds(a):
    return parse_seeds(a.seeds) if a.seeds else (list(range(52, 62)) if a.group == 'r3' else list(range(42, 52)))


# ─────────────────────────────────────────────────────────────
# E7
# ─────────────────────────────────────────────────────────────
DEF_NOTE = {'A_phash<=4_or_cos>=0.98': 'uninformative (~89% of the test set is flagged)'}
DEF_ORDER = ['A_phash<=4_or_cos>=0.98', 'B_phash<=8_or_cos>=0.95', 'C_phash==0_or_cos>=0.99',
             'D_phash<=4_and_cos>=0.98', 'E_phash==0_and_cos>=0.98', 'F_md5_dup_in_train',
             'G_F_or_dhash==0_and_cos>=0.99']
CTRL4 = ['signed_p_c', 'signed_bang_bang_c', 'pid', 'lv']


def train_md5(a, S):
    from rev import config as C
    from rev.data import list_split
    p = os.path.join(S, 'train_md5.csv')
    items = list_split('train')
    if os.path.exists(p):
        d = pd.read_csv(p)
        if len(d) == len(items):
            return items, d.md5.tolist()
    md5 = [hashlib.md5(open(it[0], 'rb').read()).hexdigest() for it in items]
    pd.DataFrame(dict(idx=range(len(items)), path=[os.path.relpath(i[0], C.DATA_ROOT) for i in items],
                      label=[i[1] for i in items], md5=md5)).to_csv(p, index=False)
    return items, md5


def cmd_e7(a):
    from rev import config as C
    from rev.data import make_split, split_path
    C.OUT_ROOT = a.out
    S = out_root(a, 'e7', test_scoped=False)
    t0 = time.time()
    nd = os.path.join(a.out, 'r2', 'neardup')       # read-only
    flags = pd.read_csv(os.path.join(nd, 'test_flags.csv'))
    # (1) definition sensitivity: number/fraction of flagged test images
    rows = []
    for dn in DEF_ORDER:
        if dn not in flags:
            continue
        f = flags[dn].astype(bool)
        rows.append(dict(definition=dn, n_test=len(flags), n_flagged=int(f.sum()), frac_flagged=float(f.mean()),
                         flagged_drone=int(f[flags.label == 1].sum()), flagged_other=int(f[flags.label != 1].sum()),
                         n_clean=int((~f).sum()), clean_drone=int((~f)[flags.label == 1].sum()),
                         clean_other=int((~f)[flags.label != 1].sum()), note=DEF_NOTE.get(dn, '')))
    ft = pd.DataFrame(rows)
    ft.to_csv(os.path.join(S, 'e7_definitions.csv'), index=False)

    # (2) controller sensitivity: clean minus full test accuracy
    raw = pd.concat([pd.read_csv(os.path.join(nd, 'clean_eval_raw.csv')),
                     pd.read_csv(os.path.join(nd, 'clean_eval_md5_raw.csv'))], ignore_index=True)
    raw = raw[(raw.group == 'main') & raw.method.isin(CTRL4)].copy()
    raw['d_fcls'] = raw.fcls_clean - raw.fcls_full
    raw['d_other'] = raw.other_clean - raw.other_full
    rows = []
    for (dn, sc, tg, m), d in raw.groupby(['definition', 'scenario', 'target', 'method'], sort=False):
        row = dict(definition=dn, scenario=sc, target=tg, method=m, n=len(d))
        for k, nm in (('d_fcls', 'test_fcls'), ('d_other', 'test_other')):
            mean, h, _ = ci(d[k].values)
            i = d[k].abs().idxmax()
            row.update({f'{nm}_delta_mean': mean, f'{nm}_delta_ci95': h, f'{nm}_delta_maxabs_seed': float(d.loc[i, k]),
                        f'{nm}_maxabs_seed_id': int(d.loc[i, 'seed'])})
        row['test_fcls_full_mean'] = d.fcls_full.mean(); row['test_fcls_clean_mean'] = d.fcls_clean.mean()
        row['test_other_full_mean'] = d.other_full.mean(); row['test_other_clean_mean'] = d.other_clean.mean()
        rows.append(row)
    sens = pd.DataFrame(rows)
    sens['_o'] = sens.definition.map({d: i for i, d in enumerate(DEF_ORDER)})
    sens = sens.sort_values(['_o', 'scenario', 'target', 'method']).drop(columns='_o')
    sens.to_csv(os.path.join(S, 'e7_controller_sensitivity.csv'), index=False)
    agg = []
    for (dn, m), d in sens.groupby(['definition', 'method'], sort=False):
        agg.append(dict(definition=dn, method=m, cells=len(d),
                        fcls_delta_mean_over_cells=d.test_fcls_delta_mean.mean(),
                        fcls_delta_maxabs_cell_mean=d.test_fcls_delta_mean.abs().max(),
                        fcls_delta_maxabs_seed=d.test_fcls_delta_maxabs_seed.abs().max(),
                        other_delta_mean_over_cells=d.test_other_delta_mean.mean(),
                        other_delta_maxabs_cell_mean=d.test_other_delta_mean.abs().max(),
                        other_delta_maxabs_seed=d.test_other_delta_maxabs_seed.abs().max()))
    agg = pd.DataFrame(agg)
    agg['_o'] = agg.definition.map({d: i for i, d in enumerate(DEF_ORDER)})
    agg = agg.sort_values(['_o', 'method']).drop(columns='_o')
    agg.to_csv(os.path.join(S, 'e7_controller_sensitivity_summary.csv'), index=False)

    # (3) train md5 duplicate groups x splits
    items, md5 = train_md5(a, S)
    grp = defaultdict(list)
    for i, h in enumerate(md5):
        grp[h].append(i)
    groups = [v for v in grp.values() if len(v) > 1]
    n_g, n_img = len(groups), sum(len(v) for v in groups)
    label_conf = sum(len({items[i][1] for i in v}) > 1 for v in groups)
    rows, missing = [], []
    seeds = sorted(set(parse_seeds(a.e7_seeds)))
    for sc in ('class', 'subset'):
        for seed in seeds:
            if not os.path.exists(split_path(sc, seed)):
                missing.append(f'{sc}_s{seed}')
                continue
            s = make_split(sc, seed, items)          # only reads if the split file exists
            role = {}
            for key, ids in (('FM', s['monitor_forget']), ('FR', s['report_forget']),
                             ('RM', s['monitor_retain']), ('RR', s['report_retain'])):
                for i in ids:
                    role[i] = key
            cnt = defaultdict(int)
            twin = defaultdict(int)
            for v in groups:
                rs = [role.get(i, '-') for i in v]
                mon = any(r in ('FM', 'RM') for r in rs); rep = any(r in ('FR', 'RR') for r in rs)
                fo = any(r in ('FM', 'FR') for r in rs); re_ = any(r in ('RM', 'RR') for r in rs)
                cnt['cross_monitor_report'] += int(mon and rep)
                cnt['cross_forget_retain'] += int(fo and re_)
                cnt['cross_forget_monitor_report'] += int('FM' in rs and 'FR' in rs)
                cnt['cross_retain_monitor_report'] += int('RM' in rs and 'RR' in rs)
                cnt['groups_with_any_forget'] += int(fo)
                if 'FM' in rs:
                    twin['report_forget_imgs_with_monitor_forget_twin'] += rs.count('FR')
                if 'RM' in rs:
                    twin['report_retain_imgs_with_monitor_retain_twin'] += rs.count('RR')
                if mon:
                    twin['report_imgs_with_monitor_twin'] += rs.count('FR') + rs.count('RR')
            rows.append(dict(scenario=sc, seed=seed, n_groups=n_g, n_images=n_img, label_conflict_groups=label_conf,
                             **dict(cnt), **dict(twin),
                             n_report_forget=len(s['report_forget']), n_report_retain=len(s['report_retain'])))
    sp = pd.DataFrame(rows)
    sp.to_csv(os.path.join(S, 'e7_trainmd5_groups_vs_splits.csv'), index=False)
    spsum = pd.DataFrame()
    if len(sp):
        cols = [c for c in sp.columns if c.startswith('cross_') or c.startswith('groups_with') or 'twin' in c]
        spsum = sp.groupby('scenario')[cols].agg(['mean', 'min', 'max']).round(2)
        spsum.columns = [f'{c}_{s}' for c, s in spsum.columns]
        spsum = spsum.reset_index()
        spsum.to_csv(os.path.join(S, 'e7_trainmd5_groups_vs_splits_summary.csv'), index=False)

    L = ['# E7 — sensitivity to near-duplicate definitions and within-split duplicates', '',
         f'Generated by: `python rev_r3_analysis.py e7` — {time.strftime("%Y-%m-%d %H:%M")}. Source: rev_results/r2/neardup/ (read-only), '
         'train md5 recomputed (cache: train_md5.csv). No training runs.', '',
         '## 1. Flagged test images (relative to TRAIN)', '',
         'F = md5 (byte-identical file); G = F ∪ (dHash=0 ∧ cosine≥0.99); A–E are the earlier definitions. A is "uninformative": ~89% of the test set '
         'is flagged, leaving a clean set of 324 images.', '', md_table(ft, '.4f'), '',
         '## 2. Clean − full test accuracy for the four controllers (Table 7)', '',
         'Δ = clean − full (seed-paired). Cell = scenario × target (6 cells). `*_delta_maxabs_cell_mean` is the largest absolute cell mean; '
         '`*_delta_maxabs_seed` is the largest absolute per-seed change (all cells). Details: e7_controller_sensitivity.csv.', '',
         md_table(agg, '.4f'), '',
         '## 3. Within-train md5 duplicate groups and splits', '',
         f'Train: {n_g} duplicate groups / {n_img} images (groups with conflicting labels: {label_conf}). For each (scenario, seed), the members of each group '
         'are checked against the monitor (FM: forget-monitor, RM: retain-monitor) and report (FR, RR) splits. `cross_monitor_report` = number of groups with members in both a monitor '
         'and a report split; `cross_forget_retain` = number of groups with both forget and retain members (meaningful in the subset scenario); '
         '`report_*_twin` = number of report images with a twin in the monitor split.', '']
    if len(spsum):
        L += [md_table(spsum, '.2f'), '']
    if missing:
        L += [f'Split files not found (skipped): {", ".join(missing)} (not generated by make_split; read-only).', '']
    write_md(os.path.join(S, 'e7.md'), L)
    print(f'✓ e7 [{time.time() - t0:.0f} s] → {S}')


# ─────────────────────────────────────────────────────────────
# E7b: effect of within-split (monitor<->report) byte-identical twins on report accuracy
# ─────────────────────────────────────────────────────────────
def cmd_e7b(a):
    import torch
    from rev import config as C
    from rev.data import get_cache, make_split, split_path
    from rev.model_ops import head_state, load_head_state, load_original, logits_of
    C.OUT_ROOT = a.out
    S = out_root(a, 'e7', test_scoped=False)
    t0 = time.time()
    grp_name = a.group
    seeds = set(default_seeds(a))
    dev = torch.device(a.device)
    items, md5 = train_md5(a, S)
    byh = defaultdict(list)
    for i, h in enumerate(md5):
        byh[h].append(i)
    dup_of = {i: v for v in byh.values() if len(v) > 1 for i in v}
    model = load_original(C.MODEL_PATH, dev)
    tc = get_cache(model, 'original', 'train', dev)
    y = tc['labels'].numpy()
    feats = tc['feats'].to(dev)
    orig = head_state(model)
    R = [r for r in load_records(a.out, grp_name, seeds) if r['scenario'] in ('class', 'subset') and r['target'] in TORDER]
    rows, skipped_split, maxdiff = [], defaultdict(set), 0.0
    skipped_models = []
    splits = {}
    for r in R:
        sc, seed = r['scenario'], r['seed']
        if (sc, seed) not in splits:
            splits[(sc, seed)] = make_split(sc, seed, items) if os.path.exists(split_path(sc, seed)) else None
        sp = splits[(sc, seed)]
        if sp is None:
            skipped_split[sc].add(seed)
            skipped_models.append((sc, r['method'], r['target'], seed, 'no split'))
            continue
        mp = os.path.join(a.out, 'models', grp_name, sc, r['method'], r['target'], f's{seed}.pt')
        if not os.path.exists(mp):
            skipped_models.append((sc, r['method'], r['target'], seed, 'no model'))
            continue
        mon = set(sp['monitor_forget']) | set(sp['monitor_retain'])
        load_head_state(model, torch.load(mp, map_location=dev, weights_only=True))
        pred = logits_of(model, feats).argmax(1).cpu().numpy()
        load_head_state(model, orig)
        ok = pred == y
        row = dict(group=grp_name, scenario=sc, target=r['target'], controller=r['method'], seed=seed)
        for side in ('forget', 'retain'):
            ids = np.asarray(sp[f'report_{side}'])
            tw = np.array([any(j in mon for j in dup_of.get(int(i), ())) for i in ids], bool)
            full = float(ok[ids].mean()); clean = float(ok[ids[~tw]].mean())
            row[f'n_twins_{side}'] = int(tw.sum()); row[f'n_report_{side}'] = len(ids)
            row[f'full_{side}'] = full; row[f'clean_{side}'] = clean; row[f'Δ{side}'] = clean - full
            maxdiff = max(maxdiff, abs(full - r['final'][f'report_{side}_acc']))
        rows.append(row)
    cols = ['group', 'scenario', 'target', 'controller', 'seed', 'n_twins_forget', 'n_twins_retain', 'Δforget', 'Δretain',
            'n_report_forget', 'n_report_retain', 'full_forget', 'clean_forget', 'full_retain', 'clean_retain']
    df = pd.DataFrame(rows, columns=cols)
    fp = os.path.join(S, 'e7b_within_split.csv')
    if os.path.exists(fp):                                   # keep rows of other groups
        old = pd.read_csv(fp)
        df = pd.concat([old[old.group != grp_name], df], ignore_index=True)
    df.to_csv(fp, index=False)
    # summary
    srows = []
    for (g, sc, tg, m), d in df.groupby(['group', 'scenario', 'target', 'controller'], sort=False):
        srows.append(dict(group=g, scenario=sc, target=tg, controller=m, n_seeds=len(d),
                          twins_forget_mean=d.n_twins_forget.mean(), twins_retain_mean=d.n_twins_retain.mean(),
                          dforget_mean=d['Δforget'].mean(), dforget_maxabs_seed=d['Δforget'].abs().max(),
                          dretain_mean=d['Δretain'].mean(), dretain_maxabs_seed=d['Δretain'].abs().max(),
                          full_forget_mean=d.full_forget.mean(), clean_forget_mean=d.clean_forget.mean(),
                          full_retain_mean=d.full_retain.mean(), clean_retain_mean=d.clean_retain.mean()))
    sm = pd.DataFrame(srows)
    sm.to_csv(os.path.join(S, 'e7b_within_split_summary.csv'), index=False)
    # twin counts (per seed; independent of the controller)
    tw = df.drop_duplicates(['group', 'scenario', 'seed']).copy()
    tw['total'] = tw.n_twins_forget + tw.n_twins_retain
    twsum = tw.groupby(['group', 'scenario']).agg(
        seeds=('seed', 'nunique'), forget_min=('n_twins_forget', 'min'), forget_max=('n_twins_forget', 'max'),
        retain_min=('n_twins_retain', 'min'), retain_max=('n_twins_retain', 'max'),
        total_min=('total', 'min'), total_max=('total', 'max')).reset_index()
    # retained drone (drone accuracy on the retain split of the subset scenario)
    drows = []
    for r in load_records(a.out, grp_name, seeds):
        if r['scenario'] == 'subset' and r['method'] in ('signed_p_c', 'signed_p') and r['target'] in TORDER:
            drows.append(dict(group=grp_name, controller=r['method'], target=r['target'], seed=r['seed'],
                              retain_drone=r['final']['retain_per_class'][1]))
    dr = pd.DataFrame(drows)
    drs = pd.DataFrame()
    if len(dr):
        drs = dr.groupby(['controller', 'target']).retain_drone.agg(['count', 'mean', 'std', 'min', 'max']).reset_index()
        drs['_o'] = drs.target.map({t: i for i, t in enumerate(TORDER)})
        drs = drs.sort_values(['controller', '_o']).drop(columns='_o')
        dr.to_csv(os.path.join(S, f'e7b_retained_drone_{grp_name}.csv'), index=False)
    n_ok = int((df.group == grp_name).sum())
    L = ['# E7b — effect of within-split byte-identical twins on report accuracy', '',
         f'Generated by: `python rev_r3_analysis.py e7b --group {grp_name}` — {time.strftime("%Y-%m-%d %H:%M")}. Method: the heads of the saved unlearned models '
         '(rev_results/models/<group>/...) were re-evaluated on CPU over the original backbone cache (original_train.pt). '
         '"Twin" = a report (report_forget / report_retain) image whose within-train md5 group has at least one member in the monitoring '
         '(monitor_forget ∪ monitor_retain) split. Δ = clean (twins removed) − full report accuracy.', '',
         f'Verification: maximum absolute difference between the recomputed full report accuracy and the JSON final = {maxdiff:.2e} '
         f'({grp_name}, {n_ok} runs evaluated).', '',
         f'Skipped runs ({grp_name}): {len(skipped_models)} / {len(R)} '
         f'(no split file: {sum(1 for x in skipped_models if x[4] == "no split")}; no model file: '
         f'{sum(1 for x in skipped_models if x[4] == "no model")}).', '']
    if skipped_split:
        L += ['Missing split files: ' + ', '.join(f'{k}: seed {sorted(v)}' for k, v in skipped_split.items()), '']
    L += ['## 1. Number of report images with a monitoring twin (per-seed min–max)', '', md_table(twsum, '.0f'), '',
          'Consistency: the `report_imgs_with_monitor_twin` definition in e7.md (class 51–64, subset 29–52) equals the forget+retain total '
          '(total_min/max). The count "31–47 in the forget class" in e7 includes only forget-monitor twins; here a forget report image is counted if it has '
          'any monitor (forget∪retain) twin, so forget_min/max is ≥ that value.', '']
    if len(sm):
        top = sm.assign(m=lambda d: d[['dforget_maxabs_seed', 'dretain_maxabs_seed']].max(axis=1)).sort_values('m', ascending=False).head(5)
        L += ['## 2. Largest |Δ| (per seed) — top 5 cells', '', md_table(top.drop(columns='m'), '.4f'), '',
              '## 3. Cell means (all controllers): Δ = clean − full', '',
              md_table(sm[['group', 'scenario', 'target', 'controller', 'n_seeds', 'twins_forget_mean', 'twins_retain_mean', 'dforget_mean',
                           'dforget_maxabs_seed', 'dretain_mean', 'dretain_maxabs_seed']], '.4f'), '']
    if len(drs):
        L += [f'## 4. Subset scenario: retained drone (retain split) accuracy — {grp_name}', '',
              'Expected (main, signed_p_c): Cons ≈ 0.456 / Bal ≈ 0.288 / Aggr ≈ 0.195.', '', md_table(drs, '.4f'), '']
    write_md(os.path.join(S, 'e7b.md'), L)
    print(f'✓ e7b [{time.time() - t0:.0f} s] → {S}')
    print(df.head(8).to_string()); print(twsum.to_string()); print(sm.to_string()); print(drs.to_string())
    print(f'skipped: {len(skipped_models)}/{len(R)}; maxdiff full vs JSON: {maxdiff:.2e}')


# ─────────────────────────────────────────────────────────────
# E8 / E8-r3: scoring the pilot grid with the common rule
# ─────────────────────────────────────────────────────────────
def pilot_cells(R, prefix=('signed_p', 'signed_pid')):
    rows = []
    for r in R:
        if not r['method'].startswith(prefix):
            continue
        import re
        mt = re.search(r'kp([\d.]+)_lr([\d.]+)', r['method'])      # config keeps lr_scale at its base value; take the grid cell from the method name
        if mt:
            kp, lr = float(mt.group(1)), float(mt.group(2))
        else:
            kp, lr = float(r['config']['Kp_f']), float(r['config']['lr_scale'])
        pm = process_metrics(r)
        rows.append(dict(method=r['method'], Kp_f=kp, lr_scale=lr, seed=r['seed'],
                         ss_abs=pm['ss_abs'], ss_std=pm['ss_std'], undershoot=pm['undershoot'], reach=pm['reach_time'],
                         not_reached=float(np.isnan(pm['reach_time'])), max_iter=r.get('max_iter', 200),
                         report_forget=r['final']['report_forget_acc'], report_retain=r['final']['report_retain_acc'],
                         test_other=r['final']['test_other_classes_acc'], ss_bias=pm['ss_bias']))
    return pd.DataFrame(rows)


def score_pilot(a, group, sub, title, sel=(3.0, 2.0)):
    S = out_root(a, sub, test_scoped=False)
    R = [r for r in load_records(a.out, [group]) if r['scenario'] == 'subset' and r['target'] == 'balanced']
    raw = pilot_cells(R)
    if not len(raw):
        print(f'  ⚠ {sub}: no suitable runs under runs/{group}/ — skipped')
        return None
    raw['score'] = raw.ss_abs + raw.ss_std + 0.5 * raw.undershoot + raw.not_reached     # common rule (per-run score)
    raw.to_csv(os.path.join(S, f'{sub}_raw.csv'), index=False)
    g = raw.groupby(['Kp_f', 'lr_scale'])
    cell = g[['ss_abs', 'ss_std', 'undershoot', 'not_reached', 'report_forget', 'report_retain', 'test_other', 'ss_bias']].mean()
    cell['reach'] = g['reach'].mean()
    cell['n_seeds'] = g.size()
    cell['score'] = cell.ss_abs + cell.ss_std + 0.5 * cell.undershoot + cell.not_reached     # same score, per cell
    # sensitivity: alternative weights and a reach/undershoot trade-off criterion
    var = {
        'common (0.5*under)': cell.score,
        'under w=0.25': cell.ss_abs + cell.ss_std + 0.25 * cell.undershoot + cell.not_reached,
        'under w=1': cell.ss_abs + cell.ss_std + 1.0 * cell.undershoot + cell.not_reached,
        'under w=2': cell.ss_abs + cell.ss_std + 2.0 * cell.undershoot + cell.not_reached,
        'no ss_std': cell.ss_abs + 0.5 * cell.undershoot + cell.not_reached,
        'reach/200 + undershoot': cell.reach.fillna(200) / 200.0 + cell.undershoot,
    }
    ranks = pd.DataFrame({k: v.rank(method='min') for k, v in var.items()})
    cell = cell.reset_index()
    cell['rank'] = cell.score.rank(method='min').astype(int)
    cell['score_minus_best'] = cell.score - cell.score.min()
    cell = cell.sort_values('score')
    cell.to_csv(os.path.join(S, f'{sub}_cells.csv'), index=False)
    ranks = ranks.reset_index()
    ranks.to_csv(os.path.join(S, f'{sub}_rank_sensitivity.csv'), index=False)
    # per-run (seed) ranking
    per_seed = raw.pivot_table(index=['Kp_f', 'lr_scale'], columns='seed', values='score')
    per_seed_rank = per_seed.rank(method='min').astype(int).add_prefix('rank_s')
    per_seed = per_seed.add_prefix('score_s').join(per_seed_rank).reset_index()
    per_seed.to_csv(os.path.join(S, f'{sub}_per_seed.csv'), index=False)
    best = cell.iloc[0]
    me = cell[(cell.Kp_f == sel[0]) & (cell.lr_scale == sel[1])]
    L = [f'# {title}', '',
         f'Group: runs/{group} (subset, Balanced); number of cells {len(cell)}; seeds per cell {sorted(cell.n_seeds.unique())}. '
         'Rule (shared with the r2/r3 pilots, rev_process.process_metrics): score = ss_abs + ss_std + 0.5·undershoot + not_reached '
         '(seed mean within each cell; lower is better).', '',
         md_table(cell[['rank', 'Kp_f', 'lr_scale', 'score', 'score_minus_best', 'ss_abs', 'ss_std', 'undershoot', 'reach',
                        'not_reached', 'report_forget', 'report_retain']], '.4f'), '']
    if len(me):
        me = me.iloc[0]
        L += [f'**Cell selected by the common rule: K_P={best.Kp_f:g}, LR scale={best.lr_scale:g} (score {best.score:.4f}).** '
              f'K_P={sel[0]:g} / scale {sel[1]:g}: rank {int(me["rank"])}/{len(cell)}, score {me.score:.4f}, '
              f'gap to best {me.score_minus_best:.4f} (relative {100 * me.score_minus_best / best.score:.1f}%). '
              f'Gaps of the next-closest cells: ' + ', '.join(
                  f'(K_P={r.Kp_f:g}, scale {r.lr_scale:g}: +{r.score_minus_best:.4f})' for r in cell.iloc[1:4].itertuples()) + '.', '']
    else:
        L += [f'Selected cell ({sel}) is not in the grid.', '']
    L += ['## Rule sensitivity (cell ranks)', '', md_table(ranks, '.0f'), '',
          '## Per-seed score and rank (n=2: noisy)', '', md_table(per_seed, '.4f'), '']
    write_md(os.path.join(S, f'{sub}.md'), L)
    print(f'✓ {sub}: common rule → K_P={best.Kp_f:g}, scale {best.lr_scale:g}; selected-cell rank '
          f'{int(me["rank"]) if len(me) else "—"}/{len(cell)}, gap {me.score_minus_best if len(me) else float("nan"):.4f} → {S}')
    return cell


def cmd_e8(a):
    score_pilot(a, 'pilot', 'e8', 'E8 — earlier signed_p_c pilot grid re-scored with the common rule')


def cmd_e8r3(a):
    score_pilot(a, a.r3pilot_group, 'e8r3', 'E8-r3 — signed_p_c grid of the r3 pilot (common rule)')


# ─────────────────────────────────────────────────────────────
# Bridge: r3bridge vs. the main group (seeds 42-51)
# ─────────────────────────────────────────────────────────────
def cmd_bridge(a):
    S = out_root(a, 'bridge', test_scoped=False)
    seeds = [42, 43]
    new = [r for r in load_records(a.out, [a.bridge_group], seeds) if r['method'] == a.bridge_method and r['scenario'] == 'class']
    old = [r for r in load_records(a.out, [a.bridge_old], seeds) if r['method'] == a.bridge_method and r['scenario'] == 'class']
    if not new or not old:
        print(f'  ⚠ bridge: runs/{a.bridge_group} ({len(new)}) or runs/{a.bridge_old} ({len(old)}) is empty — skipped')
        return
    dn, do = run_frame(new), run_frame(old)
    mets = ['forget', 'retain', 'test_fcls', 'test_other', 'abs_err', 'forget_ok', 'retain_ok', 'ss_bias', 'ss_std',
            'reach_time', 'undershoot', 'crossings_tail', 'relearn_steps', 'iae_post', 'maxdev_post', 'settle_time']
    m = do.merge(dn, on=['scenario', 'target', 'method', 'seed'], suffixes=('_old', '_new'))
    rows = []
    for _, r in m.iterrows():
        row = dict(target=r.target, seed=r.seed)
        for k in mets:
            row[f'{k}_old'], row[f'{k}_new'], row[f'{k}_diff'] = r[f'{k}_old'], r[f'{k}_new'], r[f'{k}_new'] - r[f'{k}_old']
        # a_f trajectory difference
        ro = next(x for x in old if x['target'] == r.target and x['seed'] == r.seed)
        rn = next(x for x in new if x['target'] == r.target and x['seed'] == r.seed)
        n = min(len(ro['history']['a_f']), len(rn['history']['a_f']))
        d = np.abs(np.asarray(ro['history']['a_f'][:n]) - np.asarray(rn['history']['a_f'][:n]))
        row['traj_af_mean_abs_diff'], row['traj_af_max_abs_diff'] = float(d.mean()), float(d.max())
        rows.append(row)
    ps = pd.DataFrame(rows).sort_values(['target', 'seed'])
    ps['_o'] = ps.target.map({t: i for i, t in enumerate(TORDER)})
    ps = ps.sort_values(['_o', 'seed']).drop(columns='_o')
    ps.to_csv(os.path.join(S, 'bridge_per_seed.csv'), index=False)
    summ = []
    for tg, d in ps.groupby('target', sort=False):
        row = dict(target=tg, n=len(d))
        for k in mets:
            row[f'{k}_old'], row[f'{k}_new'], row[f'{k}_diff_mean'] = d[f'{k}_old'].mean(), d[f'{k}_new'].mean(), d[f'{k}_diff'].mean()
            row[f'{k}_diff_maxabs'] = d[f'{k}_diff'].abs().max()
        row['traj_af_mean_abs_diff'] = d.traj_af_mean_abs_diff.mean()
        summ.append(row)
    summ = pd.DataFrame(summ)
    summ.to_csv(os.path.join(S, 'bridge_summary.csv'), index=False)
    show = summ[['target', 'n'] + [c for k in ('forget', 'abs_err', 'ss_bias', 'ss_std', 'reach_time', 'undershoot',
                                                'test_other') for c in (f'{k}_old', f'{k}_new', f'{k}_diff_maxabs')]]
    write_md(os.path.join(S, 'bridge.md'),
             [f'# Bridge: {a.bridge_method} — runs/{a.bridge_group} (new environment) vs runs/{a.bridge_old} (old), class, seeds 42–43', '',
              'Descriptive only (n=2): seed-paired differences and maximum absolute difference. Same seed, different environment (augmentation stream).', '',
              md_table(show, '.4f'), '', '## Per seed', '', md_table(ps[['target', 'seed'] + [f'{k}_{s}' for k in
              ('forget', 'ss_bias', 'reach_time', 'undershoot') for s in ('old', 'new', 'diff')] +
              ['traj_af_mean_abs_diff', 'traj_af_max_abs_diff']], '.4f'), ''])
    print(f'✓ bridge: {len(ps)} matched pairs → {S}')


# ─────────────────────────────────────────────────────────────
# Tables
# ─────────────────────────────────────────────────────────────
MAIN_KEYS = [('forget', 3), ('retain', 3), ('test_fcls', 3), ('test_other', 3), ('abs_err', 3), ('forget_ok', 2),
             ('retain_ok', 2), ('ss_bias', 4), ('ss_std', 4), ('reach_time', 1), ('undershoot', 3), ('relearn_steps', 1),
             ('relearn_mass', 3), ('relearn_mass_nu', 2), ('mom_resets', 1), ('iae_post', 4), ('maxdev_post', 3),
             ('settle_time', 1), ('settled', 2), ('crossings_tail', 1), ('retain_viol_frac', 3)]


def build_pairs(have):
    prim = [('signed_p_c', x) for x in ('signed_p_c_pos', 'dual_ascent_c', 'adaptive_lr_c', 'signed_dual_c', 'pi_lag_c',
                                        'pi_lag_pos_c', 'rprop_c')]
    prim += [('signed_p_c', 'signed_bang_bang_c'), ('signed_p_c', 'pid'), ('pid', 'bang_bang_hi'), ('pid', 'bang_bang')]
    mom = [(x, x + '_mr') for x in ('signed_p_c', 'signed_bang_bang_c', 'signed_dual_c', 'pi_lag_c', 'rprop_c')]
    used = set(prim) | set(mom)
    extra = [('signed_p_c', m) for m in order_methods(have) if m != 'signed_p_c' and ('signed_p_c', m) not in used
             and m not in ('lv',)]
    out = [(p, 'primary') for p in prim] + [(p, 'mom_ablation') for p in mom] + [(p, 'extra') for p in extra]
    return [(p, s) for p, s in out if p[0] in have and p[1] in have]


def cmd_tables(a):
    S = out_root(a, 'tables')
    t0 = time.time()
    seeds = default_seeds(a)
    R = load_records(a.out, a.group, seeds)
    if not R:
        print(f'  ⚠ tables: no records for {a.group} — skipped')
        return
    df = run_frame(R)
    df.to_csv(os.path.join(S, 'tab_r3_raw.csv'), index=False)
    have = set(df.method)
    # (1) main table
    out = []
    for sc in ('class', 'subset'):
        for tg in TORDER:
            for m in order_methods(have):
                d = df[(df.scenario == sc) & (df.target == tg) & (df.method == m)]
                if len(d):
                    out.append(dict(scenario=sc, target=tg, method=m, label=label_of(m), n=len(d),
                                    **{k: (fmt(d[k], p) if d[k].notna().any() else '—') for k, p in MAIN_KEYS}))
    pd.DataFrame(out).to_csv(os.path.join(S, 'tab_r3_main.csv'), index=False)
    # (2) paired tests
    frames, extra_frames = [], []
    for (x, y), setn in build_pairs(have):
        t = paired_tests(df, x, y, PRIMARY_KEYS)
        if len(t):
            t['set'] = setn; frames.append(t)
        t2 = paired_tests(df, x, y, EXTRA_KEYS)
        if len(t2):
            t2['set'] = setn; extra_frames.append(t2)
    pt = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    pt.to_csv(os.path.join(S, 'tab_r3_paired.csv'), index=False)
    (pd.concat(extra_frames, ignore_index=True) if extra_frames else pd.DataFrame()).to_csv(
        os.path.join(S, 'tab_r3_paired_extra_metrics.csv'), index=False)
    # (3) offset criterion
    rows = []
    for m in order_methods(have):
        ok_t, cells = [], {}
        for tg in TORDER:
            d = df[(df.scenario == 'class') & (df.target == tg) & (df.method == m)]
            if not len(d):
                continue
            bias, spec = d.ss_bias.mean(), d.forget_ok.mean()
            ok = bool(abs(bias) <= 0.005 and spec >= 0.9)
            ok_t.append(ok)
            cells[tg] = (bias, spec, ok, len(d))
        if not cells:
            continue
        row = dict(method=m, label=label_of(m), signed_actuation=bool(m.replace('_mr', '') in ('pi_lag_c', 'rprop_c') or (m.startswith('signed_') and 'pos' not in m)))
        for tg in TORDER:
            b, s, ok, n = cells.get(tg, (np.nan, np.nan, False, 0))
            row.update({f'{tg}_ss_bias': b, f'{tg}_abs_bias': abs(b), f'{tg}_spec_met': s, f'{tg}_ok': ok, f'{tg}_n': n})
        row['offset_removed_all3'] = bool(len(ok_t) == 3 and all(ok_t))
        rows.append(row)
    off = pd.DataFrame(rows)
    off.to_csv(os.path.join(S, 'tab_r3_offset.csv'), index=False)
    # (4) proportional-superiority table (primary family, p_Holm<0.05, difference favouring signed_p_c)
    sup_rows = []
    alts_present = [m for m in SIGNED_ALTS if m in have]
    if 'signed_p_c' in have and alts_present and len(pt):
        for sc in ('class', 'subset'):
            for tg in TORDER:
                for k in PRIMARY_KEYS:
                    beaten, not_beaten = [], []
                    for alt in alts_present:
                        r = pt[(pt.comparison == f'signed_p_c − {alt}') & (pt.scenario == sc) & (pt.target == tg) & (pt.metric == k)]
                        if not len(r):
                            not_beaten.append(f'{alt}(missing)'); continue
                        r = r.iloc[0]
                        better = (abs(r.mean_a) < abs(r.mean_b)) if k == 'ss_bias' else (r['diff'] < 0)
                        (beaten if (r.p_holm < 0.05 and better) else not_beaten).append(alt)
                    sup_rows.append(dict(scenario=sc, target=tg, metric=k, n_alternatives=len(alts_present),
                                         n_beaten_sig=len(beaten), superior_to_all=len(not_beaten) == 0,
                                         not_beaten=';'.join(not_beaten)))
    sup = pd.DataFrame(sup_rows)
    sup.to_csv(os.path.join(S, 'tab_r3_superiority.csv'), index=False)
    # (5) seeds 42-51 vs 52-61 (independent Welch test)
    ref_groups = [g for g in a.ref_groups.split(',') if g]
    ref = load_records(a.out, ref_groups, parse_seeds(a.ref_seeds))
    sc_rows = []
    if ref:
        dr = run_frame(ref)
        cmpk = ['forget', 'retain', 'test_other', 'abs_err', 'forget_ok', 'retain_ok', 'ss_bias', 'ss_std', 'reach_time',
                'undershoot', 'relearn_steps', 'iae_post']
        for sc in ('class', 'subset'):
            for tg in TORDER:
                for m in order_methods(have & set(dr.method)):
                    d1 = dr[(dr.scenario == sc) & (dr.target == tg) & (dr.method == m)]
                    d2 = df[(df.scenario == sc) & (df.target == tg) & (df.method == m)]
                    if len(d1) < 2 or len(d2) < 2:
                        continue
                    for k in cmpk:
                        x, y = d1[k].dropna().values, d2[k].dropna().values
                        if len(x) < 2 or len(y) < 2:
                            continue
                        try:
                            p = stats.ttest_ind(y, x, equal_var=False).pvalue if (x.std() > 0 or y.std() > 0) else 1.0
                        except Exception:
                            p = np.nan
                        mx, hx, _ = ci(x); my, hy, _ = ci(y)
                        sc_rows.append(dict(scenario=sc, target=tg, method=m, metric=k, n_ref=len(x), n_new=len(y),
                                            mean_ref=mx, ci95_ref=hx, mean_new=my, ci95_new=hy, diff_new_minus_ref=my - mx,
                                            welch_p=p, ci_overlap=bool(abs(my - mx) <= hx + hy)))
    scmp = pd.DataFrame(sc_rows)
    scmp.to_csv(os.path.join(S, 'tab_r3_seedcmp.csv'), index=False)

    # summary markdown
    L = [f'# Tables ({a.group}; seeds {min(seeds)}–{max(seeds)}; n={len(sorted(set(df.seed)))} seeds)', '',
         f'Generated by: `python rev_r3_analysis.py tables --group {a.group}` — {time.strftime("%Y-%m-%d %H:%M")}. Methods: ' +
         ', '.join(order_methods(have)), '',
         '## Offset criterion (class; |ss_bias| ≤ 0.005 and spec met ≥ 0.9, using seed means on all three targets)', '']
    if len(off):
        o = off[['method', 'signed_actuation'] + [f'{t}_{c}' for t in TORDER for c in ('ss_bias', 'spec_met', 'ok')] + ['offset_removed_all3']]
        L += [md_table(o, '.4f'), '']
    if len(sup):
        s2 = sup.groupby('metric').agg(superior_conditions=('superior_to_all', 'sum'), conditions=('superior_to_all', 'size')).reset_index()
        L += ['## Proportional superiority rule (signed_p_c is better than all signed alternatives at p_Holm<0.05; primary family)', '',
              f'Alternatives: {", ".join(alts_present)}. The statement is made for a metric only if it holds in all 6 conditions.', '', md_table(s2, '.0f'), '']
    else:
        L += ['## Proportional superiority rule', '', 'No signed-alternative data (computed once r3 is available).', '']
    if len(pt):
        nsig = pt[pt.p_holm < 0.05].groupby('comparison').size().rename('n_sig_holm').reset_index()
        L += ['## Paired tests: counts with Holm<0.05 (7-metric family × scenario × target; no additional correction across methods)', '', md_table(nsig, '.0f'), '']
    write_md(os.path.join(S, 'tables.md'), L)
    print(f'✓ tables: {len(df)} runs, {len(pt)} paired-test rows, {len(scmp)} seedcmp rows [{time.time() - t0:.0f} s] → {S}')


# ─────────────────────────────────────────────────────────────
# Fidelity
# ─────────────────────────────────────────────────────────────
FID_METRICS = ['js_forget', 'agree_forget', 'js_test_fcls', 'agree_test_fcls']


def cmd_fid(a):
    from rev_eval import distance, evaluate
    import rev_r2_analysis as R2
    from rev import config as C
    C.OUT_ROOT = a.out
    S = out_root(a, 'fid')
    t0 = time.time()
    env = R2.Env(a.out, a.device)
    groups = a.fid_groups.split(',')
    ms = [m for g in groups for m in R2.iter_models(a.out, g) if m['scenario'] == 'class' and (('class', m['seed']) in env.ref)
          and (not a.fid_methods or m['method'] in a.fid_methods.split(','))]
    sw = [m for m in R2.iter_models(a.out, 'sweep') if m['scenario'] == 'class' and m['method'] == 'signed_p_c'
          and ('class', m['seed']) in env.ref]
    # retrain-retrain ceiling
    ceil = []
    seeds_ref = sorted(s for (sc, s) in env.ref if sc == 'class')
    for i in range(len(seeds_ref)):
        for j in range(i + 1, len(seeds_ref)):
            si, sj = seeds_ref[i], seeds_ref[j]
            d = distance(env.ref[('class', si)]['probs'], env.ref[('class', sj)]['probs'])
            pi_, pj = env.ref[('class', si)]['preds'], env.ref[('class', sj)]['preds']
            st = R2.mech_stats(pi_['forget'], pj['forget'])
            ceil.append(dict(seed_a=si, seed_b=sj, **{k: d[k] for k in FID_METRICS},
                             wrong_airplane_share_forget=st['wrong_airplane_share']))
    ceil = pd.DataFrame(ceil)
    ceil.to_csv(os.path.join(S, 'retrain_ceiling_pairs.csv'), index=False)
    ceil_m = {k: float(ceil[k].mean()) for k in FID_METRICS + ['wrong_airplane_share_forget']} if len(ceil) else {}
    if not ms:
        print(f'  ⚠ fid: no model for {groups} (rev_results/models/<group>/class/<method>/<target>/s<seed>.pt) — only the retrain–retrain ceiling was written')
        return
    rows = []
    for m in ms + sw:
        env.with_head(m['path'])
        res, pr = evaluate(env.model, env.ctx('class', m['seed']), env.tc, env.te)
        res.update(distance(pr, env.ref[('class', m['seed'])]['probs']))
        pd_ = env.preds(env.model, 'class', m['seed'])
        env.reset_head()
        refp = env.ref[('class', m['seed'])]['preds']
        for setn, key in (('forget', 'forget'), ('test_drone', 'test')):
            st = R2.mech_stats(pd_[key], refp[key])
            res[f'wrong_airplane_share_{setn}'] = st['wrong_airplane_share']
            res[f'retrain_wrong_airplane_share_{setn}'] = st['ret_wrong_airplane_share']
            res[f'frac_drone_{setn}'] = st['frac_drone']
        rows.append(dict(**{k: v for k, v in m.items() if k != 'path'}, **res))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(S, 'fid_raw.csv'), index=False)


    # sweep curve (seed mean) and deviation from it
    sdf = df[df.group == 'sweep']
    dev_metrics = FID_METRICS + ['wrong_airplane_share_forget', 'wrong_airplane_share_test_drone']
    curve = sdf.groupby('target').agg(x=('report_forget_acc', 'mean'), **{k: (k, 'mean') for k in dev_metrics}).sort_values('x')
    curve.to_csv(os.path.join(S, 'sweep_curve.csv'))
    xmin, xmax = (curve.x.min(), curve.x.max()) if len(curve) else (np.nan, np.nan)
    d2 = df[df.group != 'sweep'].copy()
    d2['in_curve_range'] = (d2.report_forget_acc >= xmin) & (d2.report_forget_acc <= xmax)
    for k in dev_metrics:
        d2[f'dev_{k}'] = np.where(d2.in_curve_range, d2[k] - np.interp(d2.report_forget_acc, curve.x.values, curve[k].values), np.nan)
    # seed-paired difference vs. signed_p_c
    base = d2[d2.method == 'signed_p_c'].set_index(['target', 'seed'])
    for k in FID_METRICS:
        d2[f'diff_vs_signed_p_c_{k}'] = [r[k] - base[k].get((r['target'], r['seed']), np.nan) if r['method'] != 'signed_p_c' else np.nan
                                          for _, r in d2.iterrows()]
    d2.to_csv(os.path.join(S, 'fid_with_deviation.csv'), index=False)

    rows = []
    for (m, tg), d in d2.groupby(['method', 'target'], sort=False):
        row = dict(group=d.group.iloc[0], method=m, target=tg, n=len(d), n_in_curve_range=int(d.in_curve_range.sum()))
        for k in ['report_forget_acc'] + FID_METRICS + ['wrong_airplane_share_forget', 'wrong_airplane_share_test_drone']:
            row[f'{k}_mean'], row[f'{k}_ci'], _ = ci(d[k].values)
        for k in dev_metrics:
            row[f'dev_{k}_mean'], row[f'dev_{k}_ci'], _ = ci(d[f'dev_{k}'].values)
        for k in FID_METRICS:
            x = d[f'diff_vs_signed_p_c_{k}'].dropna().values
            row[f'diff_vs_signed_p_c_{k}_mean'], row[f'diff_vs_signed_p_c_{k}_ci'], _ = ci(x)
            try:
                row[f'diff_vs_signed_p_c_{k}_p'] = stats.wilcoxon(x).pvalue if len(x) >= 3 and np.any(x != 0) else np.nan
            except ValueError:
                row[f'diff_vs_signed_p_c_{k}_p'] = np.nan
        rows.append(row)
    summ = pd.DataFrame(rows)
    summ['_t'] = summ.target.map({t: i for i, t in enumerate(TORDER)}).fillna(9)
    summ = summ.sort_values(['_t', 'method']).drop(columns='_t')
    summ.to_csv(os.path.join(S, 'fid_summary.csv'), index=False)

    # Decision rule: is the deviation of signed_p_always larger than half of the pid deviation (forget set)?
    ov = []
    for m, d in d2.groupby('method', sort=False):
        x = d.dev_js_forget.dropna()
        # primary: signed deviation of forget-set agreement from the curve; seed mean within target, then mean over targets
        per_t = d.groupby('target').dev_agree_forget.mean().dropna()
        pj = d.groupby('target').dev_js_forget.mean().dropna()
        ov.append(dict(method=m, n_in_range=len(x), n_total=len(d), n_targets=len(per_t),
                       dev_agree_forget_signed_mean_over_targets=per_t.mean(),
                       dev_js_forget_signed_mean_over_targets=pj.mean(),
                       dev_js_forget_signed_mean=x.mean(), dev_js_forget_abs_mean=x.abs().mean(),
                       dev_agree_forget_signed_mean=d.dev_agree_forget.dropna().mean()))
    ov = pd.DataFrame(ov)
    ov.to_csv(os.path.join(S, 'fid_deviation_overall.csv'), index=False)
    verdict = 'no data (signed_p_always and/or pid missing)'
    al = a.always_name
    c = 'dev_agree_forget_signed_mean_over_targets'
    if al in set(ov.method) and 'pid' in set(ov.method):
        da = float(ov[ov.method == al][c].iloc[0]); dp = float(ov[ov.method == 'pid'][c].iloc[0])
        lit = bool(da > 0.5 * dp)
        mag = bool(abs(da) > 0.5 * abs(dp))
        js_a = float(ov[ov.method == al].dev_js_forget_signed_mean_over_targets.iloc[0])
        js_p = float(ov[ov.method == 'pid'].dev_js_forget_signed_mean_over_targets.iloc[0])
        verdict = (f'MEAN SIGNED agreement deviation (forget set, 3 targets): {al}={da:+.4f}, pid={dp:+.4f}; '
                   f'{al} > 0.5×pid ({0.5 * dp:+.4f}) → ' + ('YES' if lit else 'NO') +
                   (': the difference is attributed to the retention schedule (constraint semantics).' if lit else ': no attribution is made; cause "uncertain".') +
                   f' [Direction sensitivity: magnitude comparison |{al}| > 0.5|pid| → {"YES" if mag else "NO"}.] '
                   f'Secondary (mean signed JS deviation): {al}={js_a:+.4f}, pid={js_p:+.4f}.')

    show = summ[['method', 'target', 'n', 'n_in_curve_range', 'report_forget_acc_mean', 'agree_forget_mean', 'js_forget_mean',
                 'agree_test_fcls_mean', 'js_test_fcls_mean', 'wrong_airplane_share_forget_mean',
                 'dev_js_forget_mean', 'dev_agree_forget_mean', 'diff_vs_signed_p_c_js_forget_mean']]
    L = ['# E-fid / fidelity (class, agreement with retrain)', '',
         f'Groups: {groups}; seeds ∈ retrain reference set {seeds_ref}. Curve = per-target seed mean of signed_p_c in the earlier sweep group '
         f'(report-forget accuracy x ∈ [{xmin:.3f}, {xmax:.3f}]); deviation = (model − curve(x)); runs outside the curve range are excluded '
         '(`n_in_curve_range`). Positive JS deviation = farther from retrain; negative agreement deviation = farther.', '',
         f'**Retrain–retrain ceiling (class, {len(ceil)} pairs):** ' + ', '.join(f'{k}={v:.4f}' for k, v in ceil_m.items()), '',
         f'**Decision rule:** {verdict}', '', md_table(show, '.4f'), '',
         '## Overall deviation (targets pooled)', '', md_table(ov, '.4f'), '']
    write_md(os.path.join(S, 'fid.md'), L)
    print(f'✓ fid: {len(df)} models, {len(ceil)} retrain pairs [{time.time() - t0:.0f} s] → {S}\n  {verdict}')


# ─────────────────────────────────────────────────────────────
# Figures
# ─────────────────────────────────────────────────────────────
def _plot_traj(ax, R, scen, tg, methods):
    T_f = TARGETS[tg][0]
    for m in methods:
        rs = [r for r in R if r['scenario'] == scen and r['target'] == tg and r['method'] == m]
        if not rs:
            print(f'  ⚠ {scen}/{tg}/{m}: no runs')
            continue
        col, ls = style_of(m)
        it, mu, h = traj(rs, 'a_f')
        ax.plot(it, mu, color=col, ls=ls, lw=1.4, label=label_of(m))
        ax.fill_between(it, mu - h, mu + h, color=col, alpha=0.13, lw=0)
    ax.axhline(T_f, color='k', ls='--', lw=0.9, label='Target $T_f$')
    ax.axhspan(T_f - BAND, T_f + BAND, color='k', alpha=0.07, lw=0, label='$T_f \\pm 0.05$ band')
    ax.set_xlim(0, None); ax.set_ylim(-0.02, 1.02); ax.grid(alpha=0.25, lw=0.4)


def cmd_figs(a):
    plt.rcParams.update({'font.family': 'serif', 'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9,
                         'legend.fontsize': 7, 'axes.spines.top': False, 'axes.spines.right': False})
    S = out_root(a, 'figs')
    seeds = default_seeds(a)
    R = load_records(a.out, a.group, seeds)
    if not R:
        print(f'  ⚠ figs: no records for {a.group} — skipped')
        return
    tg = 'balanced'
    rowA = ['signed_p_c', 'signed_dual_c', 'pi_lag_c', 'rprop_c']                       # signed laws
    rowB = ['signed_p_c', 'signed_p_c_pos', 'dual_ascent_c', 'pi_lag_pos_c', 'adaptive_lr_c']   # sign-restricted / one-sided / gated
    all8 = ['signed_p_c', 'signed_p_c_pos', 'dual_ascent_c', 'adaptive_lr_c', 'signed_dual_c', 'pi_lag_c', 'pi_lag_pos_c', 'rprop_c']
    ttl = {'class': 'Class-level', 'subset': 'Subset-level'}
    # (a) main figure: 2 rows (law families) x 2 columns (scenarios)
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.4), sharex=True, sharey=True)
    for j, sc in enumerate(('class', 'subset')):
        for i, ms in enumerate((rowA, rowB)):
            _plot_traj(ax[i, j], R, sc, tg, ms)
            if i == 0:
                ax[i, j].set_title(f'{ttl[sc]}, Balanced ($T_f$=0.30)')
            if i == 1:
                ax[i, j].set_xlabel('Iteration')
            if j == 0:
                ax[i, j].set_ylabel('Forget accuracy (monitoring split)')
        ax[0, j].text(0.98, 0.96, 'signed actuation', transform=ax[0, j].transAxes, ha='right', va='top', fontsize=7, style='italic')
        ax[1, j].text(0.98, 0.96, 'sign-restricted / one-sided / gated', transform=ax[1, j].transAxes, ha='right', va='top', fontsize=7, style='italic')
    for i in range(2):
        ax[i, 1].legend(frameon=False, loc='center right', fontsize=6.5)
    fig.tight_layout()
    save_fig(fig, S, 'fig_r3_tracking')
    # full version (appendix): all eight laws in one panel
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.4), sharey=True)
    for j, sc in enumerate(('class', 'subset')):
        _plot_traj(ax[j], R, sc, tg, all8)
        ax[j].set_title(f'{ttl[sc]}, Balanced ($T_f$=0.30)'); ax[j].set_xlabel('Iteration')
    ax[0].set_ylabel('Forget accuracy (monitoring split)')
    hh, ll = ax[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.2, 1, 1))
    fig.legend(hh, ll, loc='lower center', ncol=4, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, 0.0))
    save_fig(fig, S, 'fig_r3_tracking_all')
    # (b) momentum ablation
    x, y = a.mr_pair.split(':')
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
    for j, t in enumerate(TORDER):
        _plot_traj(ax[j], R, 'class', t, [x, y])
        ax[j].set_title({'conservative': 'Conservative', 'balanced': 'Balanced', 'aggressive': 'Aggressive'}[t] +
                        f' ($T_f$={TARGETS[t][0]:.2f})')
        ax[j].set_xlabel('Iteration')
    ax[0].set_ylabel('Forget accuracy (monitoring split)')
    hh, ll = ax[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.16, 1, 1))
    fig.legend(hh, ll, loc='lower center', ncol=4, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 0.0))
    save_fig(fig, S, 'fig_r3_momentum')
    print(f'✓ figs: fig_r3_tracking, fig_r3_tracking_all, fig_r3_momentum (.png/.pdf) → {S}')


# ─────────────────────────────────────────────────────────────
# DECIDE: pre-specified decision rules -> r3/decisions.md + decisions.json
# ─────────────────────────────────────────────────────────────
EXPECTED_METHODS = [m for m in METHOD_ORDER if m not in ('signed_p_always', 'lv')]       # 18 methods
DEC_METRICS = [('forget', 3), ('retain', 3), ('test_fcls', 3), ('test_other', 3), ('abs_err', 3), ('forget_ok', 2),
               ('retain_ok', 2), ('ss_bias', 4), ('ss_std', 4), ('reach_time', 1), ('undershoot', 3), ('iae_post', 4),
               ('maxdev_post', 3), ('settle_time', 1), ('settled', 2), ('relearn_steps', 1), ('relearn_mass', 3),
               ('relearn_mass_nu', 2), ('mom_resets', 1)]
MAIN4 = [('signed_p_c', 'signed_bang_bang_c'), ('signed_p_c', 'pid'), ('pid', 'bang_bang_hi'), ('pid', 'bang_bang')]
MOM_PAIRS = [(x, x + '_mr') for x in ('signed_p_c', 'signed_bang_bang_c', 'signed_dual_c', 'pi_lag_c', 'rprop_c')]
PIL_GRID = {'signed_p_c': dict(Kp_f=[1.5, 3.0, 6.0], lr_scale=[1.0, 2.0, 4.0]),
            'signed_dual_c': dict(alpha_f=[0.03, 0.1, 0.3, 1.0], lr_scale=[1.0, 2.0, 4.0]),
            'pi_lag_c': dict(Kp_f=[1.5, 3.0, 6.0], Ki_f=[0.03, 0.1, 0.3], lr_scale=[1.0, 2.0, 4.0]),
            'pi_lag_pos_c': dict(Kp_f=[1.5, 3.0, 6.0], Ki_f=[0.03, 0.1, 0.3]),
            'dual_ascent_c': dict(alpha_f=[0.03, 0.1, 0.3, 1.0]),
            'adaptive_lr_c': dict(gamma_f=[0.001, 0.003, 0.01, 0.03]),
            'rprop_c': dict(rprop_nu0=[0.3, 1.0, 3.0])}       # copy of the pilot grid definition (importing the original would load GPU/torch)


def _eff(r, k):
    """Effective difference a - b (negative = a better; all primary metrics are lower-is-better; |.| is compared for ss_bias)."""
    if hasattr(r, '_asdict'):
        r = r._asdict()
    return abs(r['mean_a']) - abs(r['mean_b']) if k == 'ss_bias' else r['diff']


def _scope_word(k, n):
    return 'NONE' if k == 0 else ('ALL cells' if k == n else ('MOST' if k > n / 2 else 'SOME'))


def _pilot_summary(a):
    """Recompute pilot selections from runs/r3pilot (subset/Balanced, seeds 42-43)."""
    seeds = {42, 43}
    R = [r for r in load_records(a.out, ['r3pilot'], seeds) if r['scenario'] == 'subset' and r['target'] == 'balanced']
    rows, out = [], {}
    for meth, grid in PIL_GRID.items():
        keys = list(grid)
        rs = [r for r in R if r.get('base_method') == meth]
        exp = int(np.prod([len(v) for v in grid.values()])) * len(seeds)
        if not rs:
            out[meth] = dict(n_runs=0, n_expected=exp, status='MISSING (no pilot runs)')
            continue
        recs = []
        for r in rs:
            pm = process_metrics(r)
            sc_ = pm['ss_abs'] + pm['ss_std'] + 0.5 * pm['undershoot'] + float(np.isnan(pm['reach_time']))
            recs.append(dict(cell=tuple(float(r['r3_params'][k]) for k in keys), seed=r['seed'], score=sc_))
        d = pd.DataFrame(recs)
        cs = d.groupby('cell').score.agg(['mean', 'size']).reset_index().sort_values('mean')
        best = cs.iloc[0]
        sel = dict(zip(keys, best.cell))
        edge = [k for k in keys if len(grid[k]) > 1 and sel[k] in (min(grid[k]), max(grid[k]))]
        tune_p = os.path.join(a.out, 'tuning', f'subset_balanced_r3_{meth}.json')
        tuned = None
        if os.path.exists(tune_p):
            b = json.load(open(tune_p))['best']
            tuned = {k: b.get(k) for k in keys}
        complete = len(rs) >= exp
        out[meth] = dict(n_runs=len(rs), n_expected=exp, complete=complete, selected_recomputed=sel, score=float(best['mean']),
                         tuning_file=tuned, tuning_matches=(None if tuned is None else
                                                            all(abs(float(tuned[k]) - sel[k]) < 1e-9 for k in keys)),
                         edge_params=edge, on_grid_edge=bool(edge), grid=grid)
        rows.append(dict(method=meth, runs=f'{len(rs)}/{exp}', selected=str(sel), score=float(best['mean']),
                         grid_edge=','.join(edge) if edge else '—', tuning_file=str(tuned) if tuned else 'none',
                         tuning_matches={None: '—', True: 'yes', False: 'NO'}[out[meth]['tuning_matches']]))
    return pd.DataFrame(rows), out


def cmd_decide(a):
    t0 = time.time()
    S = out_root(a, '.')
    seeds = default_seeds(a)
    ns = len(seeds)
    R = load_records(a.out, a.group, seeds)
    J = dict(group=a.group, seeds=seeds, generated=time.strftime('%Y-%m-%d %H:%M'), notes=[])
    L = ['# Decision report for the pre-specified rules (automatic)', '',
         f'Generated by: `python rev_r3_analysis.py decide --group {a.group}` — {J["generated"]}. Pre-specified decision rules (analysis plan, see docs/analysis_plan.md). '
         f'Seeds {min(seeds)}–{max(seeds)} (n={ns}); paired Wilcoxon + Holm (7-metric family × comparison × scenario × target; no additional correction across methods). '
         '**This report only applies the rules and contains no interpretation.**', '']
    if not R:
        L += [f'⚠ No records for {a.group} — no decision could be produced.']
        write_md(os.path.join(S, 'decisions.md'), L)
        print('⚠ decide: no records')
        return
    df = run_frame(R)
    have = set(df.method)

    # (0) coverage
    cov = df.groupby(['method', 'scenario', 'target']).size().rename('n').reset_index()
    exp_total = len(EXPECTED_METHODS) * 6 * ns
    miss_rows = []
    for m in EXPECTED_METHODS:
        for sc in ('class', 'subset'):
            for tg in TORDER:
                n = int(cov[(cov.method == m) & (cov.scenario == sc) & (cov.target == tg)].n.sum())
                if n < ns:
                    miss_rows.append(dict(method=m, scenario=sc, target=tg, n=n, missing=ns - n))
    miss = pd.DataFrame(miss_rows)
    n_have = int(len(df[df.method.isin(EXPECTED_METHODS)]))
    complete = (n_have == exp_total)
    unexpected = sorted(have - set(EXPECTED_METHODS))
    J['coverage'] = dict(runs_found=int(len(df)), runs_expected=exp_total, runs_in_expected_methods=n_have, complete=complete,
                         incomplete_cells=int(len(miss)), cells_total=len(EXPECTED_METHODS) * 6, unexpected_methods=unexpected,
                         missing_methods=[m for m in EXPECTED_METHODS if m not in have])
    L += ['## 0. Data coverage', '',
          f'Runs found: {len(df)}; expected {len(EXPECTED_METHODS)} methods × 2 scenarios × 3 targets × {ns} seeds = {exp_total}. '
          f'Missing cells (n<{ns}): {len(miss)}/{len(EXPECTED_METHODS) * 6}. **Status: ' + ('COMPLETE' if complete else 'PARTIAL — the results below are not final') + '**', '']
    if unexpected:
        L += [f'Unexpected method names (present in the analysis, not counted in the coverage): {unexpected}', '']
    if len(miss):
        mp = miss.pivot_table(index='method', columns=['scenario', 'target'], values='n', aggfunc='sum').reindex(
            [m for m in EXPECTED_METHODS if m in set(miss.method)])
        cnt = df.groupby(['method', 'scenario', 'target']).size().unstack(['scenario', 'target']).reindex(EXPECTED_METHODS)
        cnt = cnt.reindex(columns=[(s, t) for s in ('class', 'subset') for t in TORDER]).fillna(0).astype(int)
        cnt.columns = [f'{s[:3]}_{t[:4]}' for s, t in cnt.columns]
        L += ['Runs per cell (expected ' + str(ns) + '):', '', md_table(cnt.reset_index(), '.0f'), '']
        miss.to_csv(os.path.join(S, 'decisions_missing_cells.csv'), index=False)

    # (1) main metrics
    rows = []
    for (sc, tg, m), d in df.groupby(['scenario', 'target', 'method'], sort=False):
        row = dict(scenario=sc, target=tg, method=m, n=len(d))
        for k, _ in DEC_METRICS:
            mean, h, nn = ci(d[k].astype(float).values) if d[k].notna().any() else (np.nan, np.nan, 0)
            row[f'{k}_mean'], row[f'{k}_ci95'] = mean, h
        row['reached_frac'] = float(d.reach_time.notna().mean())
        rows.append(row)
    em = pd.DataFrame(rows)
    em['_s'] = em.scenario.map({'class': 0, 'subset': 1}); em['_t'] = em.target.map({t: i for i, t in enumerate(TORDER)})
    em['_m'] = em.method.map({m: i for i, m in enumerate(order_methods(have))})
    em = em.sort_values(['_s', '_t', '_m']).drop(columns=['_s', '_t', '_m'])
    em.to_csv(os.path.join(S, 'decisions_main_metrics.csv'), index=False)
    show = []
    for _, r in em.iterrows():
        show.append(dict(scenario=r.scenario, target=r.target, method=r.method, n=r.n,
                         forget=f'{r.forget_mean:.3f}±{r.forget_ci95:.3f}', abs_err=f'{r.abs_err_mean:.3f}', spec=f'{r.forget_ok_mean:.2f}',
                         ret_ok=f'{r.retain_ok_mean:.2f}', ss_bias=f'{r.ss_bias_mean:+.4f}', ss_std=f'{r.ss_std_mean:.4f}',
                         reach=f'{r.reach_time_mean:.0f}', under=f'{r.undershoot_mean:.3f}', iae=f'{r.iae_post_mean:.4f}',
                         ts_settled=f'{r.settled_mean:.2f}', mom=f'{r.mom_resets_mean:.0f}' if not np.isnan(r.mom_resets_mean) else '—'))
    L += ['## 1. E-main metrics (cell means; full table with ± 95% CI: `decisions_main_metrics.csv`)', '',
          md_table(pd.DataFrame(show)), '']
    J['main_metrics_csv'] = 'decisions_main_metrics.csv'

    # (2) rule 2: paired tests
    frames = []
    for (x, y), setn in build_pairs(have):
        t = paired_tests(df, x, y, PRIMARY_KEYS)
        if len(t):
            t['set'] = setn; frames.append(t)
    pt = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    pt.to_csv(os.path.join(S, 'decisions_paired.csv'), index=False)

    def nsig(cmp_):
        d = pt[pt.comparison == cmp_] if len(pt) else pt
        return int((d.p_holm < 0.05).sum()), len(d)
    L += ['## 2. Paired tests (7 primary metrics; Holm p<0.05)', '']
    r2 = []
    J['rule2'] = {}
    for (x, y) in MAIN4:
        c = f'{x} − {y}'
        k_, n_ = nsig(c)
        J['rule2'][c] = dict(n_sig=k_, n_tests=n_)
        if n_ == 0:
            r2.append(dict(comparison=c, n_tests=0, n_significant=0, note='no data')); continue
        d = pt[(pt.comparison == c) & (pt.p_holm < 0.05)]
        r2.append(dict(comparison=c, n_tests=n_, n_significant=k_,
                       note='; '.join(f'{r.scenario[:3]}/{r.target[:4]}/{r.metric}({"a<b" if _eff(r, r.metric) < 0 else "a>b"})' for r in d.itertuples())[:600]))
    L += ['Four main comparisons (a−b; "a<b" = a is better, for lower-is-better metrics):', '', md_table(pd.DataFrame(r2)), '']
    alts = [m for m in order_methods(have) if m not in ('signed_p_c', 'lv')]
    rr = []
    for m in alts:
        c = f'signed_p_c − {m}'
        d = pt[pt.comparison == c] if len(pt) else pt
        if not len(d):
            rr.append(dict(alternative=m, n_tests=0, signed_p_c_better=0, alternative_better=0)); continue
        sig = d[d.p_holm < 0.05]
        better = sum(_eff(r, r.metric) < 0 for r in sig.itertuples())
        rr.append(dict(alternative=m, n_tests=len(d), signed_p_c_better=int(better), alternative_better=int(len(sig) - better)))
    J['rule2']['signed_p_c_vs_all'] = rr
    L += ['signed_p_c vs. each alternative (significant Holm counts; 7 metrics × 6 cells = 42 possible tests):', '', md_table(pd.DataFrame(rr), '.0f'), '']

    # (3) offset rule
    L += ['## 3. Offset criterion: class, seed-mean |ss_bias| ≤ 0.005 AND spec met ≥ 0.9 on all three targets', '']
    off, J['offset'] = [], {}
    for m in order_methods(have):
        row, oks, ns_ = dict(method=m), [], []
        for tg in TORDER:
            d = df[(df.scenario == 'class') & (df.target == tg) & (df.method == m)]
            nn = len(d); ns_.append(nn)
            if nn:
                b, sp = float(d.ss_bias.mean()), float(d.forget_ok.mean())
                ok = bool(abs(b) <= 0.005 and sp >= 0.9)
            else:
                b = sp = np.nan; ok = None
            row.update({f'{tg[:4]}_bias': b, f'{tg[:4]}_spec': sp, f'{tg[:4]}_n': nn})
            oks.append(ok)
        full = all(n == ns for n in ns_)
        if any(o is None for o in oks):
            verdict = 'MISSING'
        else:
            verdict = 'YES' if all(oks) else 'NO'
        if verdict != 'MISSING' and not full:
            verdict += ' (partial n)'
        row['decision'] = verdict
        off.append(row); J['offset'][m] = dict(verdict=verdict, complete=full, cells=row)
    offd = pd.DataFrame(off)
    offd.to_csv(os.path.join(S, 'decisions_offset.csv'), index=False)
    L += [md_table(offd, '.4f'), '']
    removers = [r['method'] for r in off if r['decision'].startswith('YES')]
    L += [f'Methods that remove the offset (with the available data): {removers if removers else "none"}. '
          'Among those without signed (negative) actuation, the ones with YES: ' +
          str([m for m in removers if not (m.replace('_mr', '') in ('pi_lag_c', 'rprop_c') or (m.startswith('signed_') and 'pos' not in m))]), '']

    # (4) proportional superiority
    L += ['## 4. Proportional superiority rule: is signed_p_c better than all signed alternatives at p_Holm<0.05', '']
    exp_alts = [m for m in SIGNED_ALTS if m != 'signed_p_c']
    sup, J['superiority'] = [], {}
    for k in PRIMARY_KEYS:
        n_all, cells_ = 0, []
        for sc in ('class', 'subset'):
            for tg in TORDER:
                beaten, not_b, absent = [], [], []
                for alt in exp_alts:
                    r = pt[(pt.comparison == f'signed_p_c − {alt}') & (pt.scenario == sc) & (pt.target == tg) & (pt.metric == k)] if len(pt) else pt
                    if not len(r):
                        absent.append(alt); continue
                    r = r.iloc[0]
                    (beaten if (r.p_holm < 0.05 and _eff(r, k) < 0) else not_b).append(alt)
                allb = (not not_b) and (not absent)
                n_all += int(allb)
                cells_.append(dict(scenario=sc, target=tg, superior_to_all=allb, n_beaten=len(beaten), not_beaten=not_b, missing=absent))
                sup.append(dict(metric=k, scenario=sc, target=tg, beaten=len(beaten), of=len(exp_alts), superior_to_all=allb,
                                not_beaten=';'.join(not_b), missing=';'.join(absent)))
        inc = any(c['missing'] for c in cells_)
        J['superiority'][k] = dict(cells_superior_to_all=n_all, cells=6, scope=_scope_word(n_all, 6), incomplete=inc, detail=cells_)
    supd = pd.DataFrame(sup)
    supd.to_csv(os.path.join(S, 'decisions_superiority.csv'), index=False)
    ssum = pd.DataFrame([dict(metric=k, cells_superior_to_all_alternatives=f'{v["cells_superior_to_all"]}/6', scope=v['scope'],
                              data='PARTIAL (alternative missing)' if v['incomplete'] else 'complete') for k, v in J['superiority'].items()])
    L += [f'Alternatives ({len(exp_alts)}): {", ".join(exp_alts)}. A missing alternative counts as "not beaten".', '', md_table(ssum), '',
          'Per-cell details: `decisions_superiority.csv`.', '']

    # (5) momentum
    L += ['## 5. Momentum rule: does X_mr significantly beat X on undershoot', '']
    mom, J['momentum'] = [], {}
    for x, y in MOM_PAIRS:
        c = f'{x} − {y}'
        d = pt[(pt.comparison == c) & (pt.metric == 'undershoot')] if len(pt) else pt
        ksig = 0
        for r in d.itertuples():
            better_mr = bool(r.p_holm < 0.05 and r.diff > 0)       # diff = x - x_mr > 0 means x_mr has less undershoot
            ksig += int(better_mr)
            mom.append(dict(pair=c, scenario=r.scenario, target=r.target, n=r.n, undershoot_x=r.mean_a, undershoot_mr=r.mean_b,
                            diff=r.diff, p_holm=r.p_holm, mr_sig_better=better_mr))
        J['momentum'][y] = dict(cells_tested=int(len(d)), cells_mr_sig_better=ksig, scope=_scope_word(ksig, max(len(d), 1)) if len(d) else 'no data')
    momd = pd.DataFrame(mom)
    momd.to_csv(os.path.join(S, 'decisions_momentum_undershoot.csv'), index=False)
    L += [md_table(pd.DataFrame([dict(mr_method=k, **{kk: v[kk] for kk in ('cells_tested', 'cells_mr_sig_better', 'scope')}) for k, v in J['momentum'].items()]), '.0f'), '']
    if len(momd):
        L += ['Undershoot values side by side:', '', md_table(momd, '.4f'), '']
    for x, y in MOM_PAIRS[:1]:
        c = f'{x} − {y}'
        d = pt[pt.comparison == c] if len(pt) else pt
        if len(d):
            piv = d.pivot_table(index=['scenario', 'target'], columns='metric', values='diff')
            sg = d.assign(s=lambda z: np.where(z.p_holm < 0.05, '*', '')).pivot_table(index=['scenario', 'target'], columns='metric', values='s', aggfunc='first')
            L += [f'Change in the other metrics ({c}; diff = x − x_mr, * = Holm<0.05):', '',
                  md_table((piv.round(4).astype(str) + sg).reset_index()), '']
    mr_cnt = em[em.method.str.endswith('_mr')][['scenario', 'target', 'method', 'n', 'mom_resets_mean', 'mom_resets_ci95']]
    L += ['Number of momentum resets (cell mean):', '', md_table(mr_cnt, '.1f'), '']

    # (6) pilot selection / signed_p_c_sel
    L += ['## 6. E8 / signed_p_c_sel', '']
    sel = pt[pt.comparison == 'signed_p_c − signed_p_c_sel'] if len(pt) else pd.DataFrame()
    J['sel'] = dict(present=bool(len(sel)))
    if len(sel):
        L += ['Difference = signed_p_c − signed_p_c_sel (7 primary metrics):', '',
              md_table(sel[['scenario', 'target', 'metric', 'n', 'mean_a', 'mean_b', 'diff', 'p_holm']], '.4f'), '']
        J['sel']['n_sig'] = int((sel.p_holm < 0.05).sum())
    else:
        L += ['No signed_p_c_sel (or signed_p_c) data / n<3.', '']
    e8c = os.path.join(a.out, 'r3', 'e8r3', 'e8r3_cells.csv')
    if os.path.exists(e8c):
        e8 = pd.read_csv(e8c).head(3)
        L += ['r3 pilot (E8-r3), common rule, top 3 cells:', '', md_table(e8[['rank', 'Kp_f', 'lr_scale', 'score', 'score_minus_best', 'n_seeds']], '.4f'), '']

    # (7) fidelity
    L += ['## 7. Fidelity rule (E-fid)', '']
    fd = out_root(a, 'fid')
    ovp, cp = os.path.join(fd, 'fid_deviation_overall.csv'), os.path.join(fd, 'retrain_ceiling_pairs.csv')
    J['fidelity'] = dict(status='PENDING')
    if os.path.exists(cp):
        ce = pd.read_csv(cp)
        J['fidelity']['retrain_ceiling'] = {k: float(ce[k].mean()) for k in FID_METRICS + ['wrong_airplane_share_forget'] if k in ce}
        L += [f'Retrain–retrain ceiling ({len(ce)} pairs): ' + ', '.join(f'{k}={v:.4f}' for k, v in J['fidelity']['retrain_ceiling'].items()), '']
    else:
        L += ['Retrain–retrain ceiling: PENDING (run `python rev_r3_analysis.py fid` first).', '']
    if os.path.exists(ovp):
        ov = pd.read_csv(ovp)
        c = 'dev_agree_forget_signed_mean_over_targets'
        al, dd = a.always_name, 'pid'
        if al in set(ov.method) and dd in set(ov.method):
            da, dp = float(ov[ov.method == al][c].iloc[0]), float(ov[ov.method == dd][c].iloc[0])
            if dp <= 0:
                branch, txt = 'i', f'pid deviation ≤ 0 ({dp:+.4f}): there is no difference to explain.'
            elif da > 0.5 * dp:
                branch, txt = 'ii', f'{al} deviation ({da:+.4f}) > 0.5×pid ({0.5 * dp:+.4f}): the difference is attributed to the retention schedule (constraint semantics).'
            else:
                branch, txt = 'iii', f'{al} deviation ({da:+.4f}) ≤ 0.5×pid ({0.5 * dp:+.4f}): no attribution is made; cause "uncertain".'
            J['fidelity'].update(status='COMPUTED', branch=branch, dev_always=da, dev_pid=dp, text=txt)
            L += [f'**Branch ({branch}):** {txt}', '']
        else:
            J['fidelity']['status'] = 'PARTIAL (signed_p_always and/or pid missing)'
            L += ['PARTIAL: signed_p_always and/or pid missing.', '']
        L += [md_table(ov[['method', 'n_in_range', 'n_total', c, 'dev_js_forget_signed_mean_over_targets']], '.4f'), '']
    else:
        L += ['Deviation table: PENDING (`fid` requires models/r3fid/class/...).', '']

    # (8) bridge and seed 42-51 / 52-61 consistency
    L += ['## 8. Bridge and seed 42–51 / 52–61 consistency', '']
    try:
        cmd_bridge(a)
    except Exception as e:
        print(f'  ⚠ bridge: {e}')
    bp = os.path.join(a.out, 'r3', 'bridge', 'bridge_summary.csv')
    J['bridge'] = dict(status='PENDING')
    if os.path.exists(bp):
        b = pd.read_csv(bp)
        cols = ['target', 'n'] + [c for k in ('forget', 'abs_err', 'ss_bias', 'ss_std', 'undershoot', 'reach_time')
                                  for c in (f'{k}_diff_mean', f'{k}_diff_maxabs') if c in b]
        L += [f'Bridge (signed_p_c, class, seeds 42–43; new − old): {int(b.n.sum())} matched pairs / 6 expected.', '', md_table(b[cols], '.4f'), '']
        J['bridge'] = dict(status='COMPUTED' if int(b.n.sum()) >= 6 else 'PARTIAL', n_pairs=int(b.n.sum()),
                           maxabs={k: float(b[f'{k}_diff_maxabs'].max()) for k in ('forget', 'abs_err', 'ss_bias', 'ss_std', 'undershoot') if f'{k}_diff_maxabs' in b})
    else:
        L += ['No bridge data (r3bridge).', '']
    ref = load_records(a.out, [g for g in a.ref_groups.split(',') if g], parse_seeds(a.ref_seeds))
    J['consistency'] = {}
    if ref and len(pt):
        dr = run_frame(ref)
        cons = []
        for (x, y) in MAIN4:
            if not ({x, y} <= set(dr.method)):
                cons.append(dict(comparison=f'{x} − {y}', note='method missing in the reference group')); continue
            t_ref = paired_tests(dr, x, y, PRIMARY_KEYS)
            t_new = pt[pt.comparison == f'{x} − {y}']
            if not len(t_ref) or not len(t_new):
                cons.append(dict(comparison=f'{x} − {y}', note='no test (n<3)')); continue
            m_ = t_new.merge(t_ref, on=['scenario', 'target', 'comparison', 'metric'], suffixes=('_n', '_r'))
            sn = np.sign([_eff(dict(mean_a=r.mean_a_n, mean_b=r.mean_b_n, diff=r.diff_n), r.metric) for r in m_.itertuples()])
            sr = np.sign([_eff(dict(mean_a=r.mean_a_r, mean_b=r.mean_b_r, diff=r.diff_r), r.metric) for r in m_.itertuples()])
            sn_sig, sr_sig = (m_.p_holm_n < 0.05).values, (m_.p_holm_r < 0.05).values
            row = dict(comparison=f'{x} − {y}', n_cell_metrics=len(m_), same_sign=int((sn == sr).sum()),
                       both_sig_same_direction=int((sn_sig & sr_sig & (sn == sr)).sum()),
                       both_sig_opposite_direction=int((sn_sig & sr_sig & (sn != sr)).sum()),
                       only_new_sig=int((sn_sig & ~sr_sig).sum()), only_old_sig=int((~sn_sig & sr_sig).sum()))
            cons.append(row)
        cd = pd.DataFrame(cons)
        cd.to_csv(os.path.join(S, 'decisions_consistency.csv'), index=False)
        J['consistency'] = cons
        L += [f'Consistency of the difference sign in the four main comparisons between {a.ref_seeds} (ref: {a.ref_groups}) and {min(seeds)}–{max(seeds)} '
              '(metric × scenario × target; sign = a−b, |.| for ss_bias):', '', md_table(cd, '.0f'), '']
    else:
        L += ['No reference/new test data for the consistency comparison.', '']

    # (9) pilot summaries
    L += ['## 9. Pilot selections (subset/Balanced, seeds 42–43; runs/r3pilot re-scored)', '']
    pdf, J['pilot'] = _pilot_summary(a)
    if len(pdf):
        pdf.to_csv(os.path.join(S, 'decisions_pilot.csv'), index=False)
        L += [md_table(pdf, '.4f'), '', 'grid_edge ≠ "—": the selected value lies at an edge of the grid (flag: the grid may need extending). '
              'tuning_matches=NO: the tuning file differs from the value computed with the full data.', '']
    miss_p = [m for m, v in J['pilot'].items() if v.get('n_runs', 0) == 0 or not v.get('complete', False)]
    if miss_p:
        L += [f'Missing pilots: {miss_p}', '']

    J['complete_data'] = bool(complete)
    with open(os.path.join(S, 'decisions.json'), 'w', encoding='utf-8') as f:
        json.dump(J, f, ensure_ascii=False, indent=1, default=lambda o: (float(o) if isinstance(o, (np.floating, float)) else
                                                                         int(o) if isinstance(o, np.integer) else
                                                                         bool(o) if isinstance(o, np.bool_) else str(o)))
    write_md(os.path.join(S, 'decisions.md'), L)
    print(f'✓ decide [{time.time() - t0:.0f} s]: {len(df)}/{exp_total} runs, {len(miss)} missing cells, '
          f'{"COMPLETE" if complete else "PARTIAL"} → {S}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['e7', 'e7b', 'decide', 'e8', 'e8r3', 'bridge', 'tables', 'fid', 'figs', 'all'])
    ap.add_argument('--out', default=os.path.join(HERE, 'rev_results'))
    ap.add_argument('--group', default='r3', help="source group for tables/figs ('r3'; test: 'r2' = main+r2)")
    ap.add_argument('--seeds', default=None, help="e.g. 52-61 (default: 52-61 for r3, 42-51 otherwise)")
    ap.add_argument('--ref-groups', default='main,r2', help='reference groups for seedcmp')
    ap.add_argument('--ref-seeds', default='42-51')
    ap.add_argument('--e7-seeds', default='42-61')
    ap.add_argument('--r3pilot-group', default='r3pilot')
    ap.add_argument('--bridge-group', default='r3bridge')
    ap.add_argument('--bridge-old', default='main')
    ap.add_argument('--bridge-method', default='signed_p_c')
    ap.add_argument('--fid-groups', default='r3fid', help="comma-separated; iter_models uses the 4-level layout: models/<group>/<sc>/<method>/<target>/s*.pt")
    ap.add_argument('--fid-methods', default=None, help='comma-separated method filter')
    ap.add_argument('--always-name', default='signed_p_always')
    ap.add_argument('--mr-pair', default='signed_p_c:signed_p_c_mr', help='momentum figure: X:X_mr (another pair may be given for testing)')
    ap.add_argument('--device', default='cpu')
    a = ap.parse_args()
    a.out = os.path.abspath(a.out)
    cmds = ['e7', 'e8', 'e8r3', 'bridge', 'tables', 'fid', 'figs', 'decide'] if a.cmd == 'all' else [a.cmd]
    for c in cmds:
        globals()[f'cmd_{c}'](a)


if __name__ == '__main__':
    main()
