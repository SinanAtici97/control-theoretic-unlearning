"""
rev_r4fid.py — Phase 3, additional analysis r4fid: repeat of the fidelity analysis on independent seeds (52-61).
Pre-registration: docs/analysis_plan_round3.md.  All outputs are written under rev_results/r4fid/ (existing results are not overwritten).

Environment variables:
  R4FID_OUT       output folder (default rev_results/r4fid). The amended primary analysis used
                  R4FID_OUT=rev_results/r4fid/amend_s57.
  R4FID_RUNSEEDS  space-separated seeds for the retrain part of `run` (default: all of 52-61). The amended
                  primary analysis used a single seed-57 retrain via R4FID_RUNSEEDS=57.

  python rev_r4fid.py setup     # copy splits/tuning/original cache (rev_results -> rev_results/r4fid)
  python rev_r4fid.py run       # retrain 52-61 + signed_p_always + sweep (resumes where it left off; rc=3 on CUDA error)
  python rev_r4fid.py eval      # fid_raw.csv (r3 models read-only + new models)
  python rev_r4fid.py analyze   # fid_deviation_overall.csv, sweep_curve.csv, retrain_ceiling_pairs.csv, fid.md
  python rev_r4fid.py sanity    # same analysis code on seeds 42-46 using r3/fid/fid_raw.csv; compare with the r3 outputs
Note: keep top-level imports light (on Windows, spawned DataLoader children import this file as __mp_main__).
"""
import argparse
import glob
import itertools
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REAL = os.path.join(HERE, 'rev_results')
OUT = os.environ.get('R4FID_OUT', os.path.join(REAL, 'r4fid'))     # R4FID_OUT overrides the output folder (e.g. for amend_s57)
SEEDS = list(range(52, 62))
SWEEP_TF = [0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]
TARGETS3 = ['conservative', 'balanced', 'aggressive']
R3_METHODS = ['signed_p_c', 'signed_p_c_mr', 'signed_p_c_pos', 'pi_lag_c', 'rprop_c', 'signed_dual_c', 'pid']
FID_METRICS = ['js_forget', 'agree_forget', 'js_test_fcls', 'agree_test_fcls']
TORDER = ['conservative', 'balanced', 'aggressive']


# ─────────────────────────────────────────────────────────────
def cmd_setup():
    os.makedirs(OUT, exist_ok=True)
    for sub in ('splits', 'tuning'):
        os.makedirs(os.path.join(OUT, sub), exist_ok=True)
        for p in glob.glob(os.path.join(REAL, sub, '*.json')):
            d = os.path.join(OUT, sub, os.path.basename(p))
            if not os.path.exists(d):
                shutil.copy2(p, d)
    os.makedirs(os.path.join(OUT, 'cache'), exist_ok=True)
    for sp in ('train', 'test', 'val'):
        s, d = os.path.join(REAL, 'cache', f'original_{sp}.pt'), os.path.join(OUT, 'cache', f'original_{sp}.pt')
        if not os.path.exists(d):
            shutil.copy2(s, d)
    print('setup tamam:', OUT)


def cmd_run(a):
    RUN_SEEDS = [int(x) for x in os.environ.get('R4FID_RUNSEEDS', '').split()] or SEEDS
    os.environ['REV_OUT'] = OUT            # set before rev.config is imported; spawned children inherit it
    import json
    import torch
    sys.path.insert(0, HERE)
    import run_revision as RR
    from rev import config as C
    from rev.baselines import retrain
    from rev.data import get_cache
    from rev.model_ops import report
    assert os.path.abspath(C.OUT_ROOT) == os.path.abspath(OUT), C.OUT_ROOT
    orig_spec = RR.r3_spec

    def spec(method, scenario, target, quick=False, pilot=False):      # sweep: gains come from the balanced target (as in the old sweep)
        return orig_spec(method, scenario, 'balanced' if target.startswith('tf') else target, quick, pilot)
    RR.r3_spec = spec
    args = argparse.Namespace(mode='images', max_iter=C.MAX_ITER, force=False, claim=False, verbose=False,
                              quick=False, retrain_epochs=8)
    R = RR.Runner(args)
    sc = 'class'

    def do_retrain(seed):
        path = RR.run_path('retrain', sc, 'retrain', 'none', seed)
        if os.path.exists(path):
            return
        ctx = R.ctx(sc, seed, det=True)
        print(f'\n retrain {sc}/s{seed}', flush=True)
        m, info = retrain(ctx, seed, epochs=8)
        tag = f'retrain_{sc}_s{seed}'
        tc, te = get_cache(m, tag, 'train', R.device), get_cache(m, tag, 'test', R.device)
        rep = report(m, ctx, train_cache=tc, test_cache=te)
        mp = RR.model_path('retrain', sc, 'retrain', 'none', seed)
        os.makedirs(os.path.dirname(mp), exist_ok=True)
        torch.save({k: v.cpu() for k, v in m.state_dict().items()}, mp)
        RR.jdump(dict(group='retrain', scenario=sc, method='retrain', seed=seed, final=rep, cache_tag=tag,
                      deterministic_ctx=True, **info), path)
        print(f"  OK retrain/{sc}/s{seed}: forget={rep['forget_acc']:.3f} retain={rep['retain_acc']:.3f} "
              f"test_fcls={rep['test_forget_class_acc']:.3f} ({info['wall_sec']:.0f}s)", flush=True)
        del m
        torch.cuda.empty_cache()

    t0 = time.time()
    if 'retrain' in a.parts:
        for s in RUN_SEEDS:
            R._safe(do_retrain, s)
        print(f'  retrain bitti {(time.time() - t0) / 60:.1f} dk', flush=True)
    if 'always' in a.parts:
        for s in SEEDS:
            for tg in TARGETS3:
                R._safe(R.r3_run, 'r4fid', sc, 'signed_p_always', tg, s, 'signed_p_always', None, False)
        print(f'  always bitti {(time.time() - t0) / 60:.1f} dk', flush=True)
    if 'sweep' in a.parts:
        for s in SEEDS:
            for tf in SWEEP_TF:
                R._safe(R.r3_run, 'sweep', sc, 'signed_p_c', RR.sweep_name(tf, RR.SWEEP_TR_1D), s, 'signed_p_c', None, False)
        print(f'  sweep bitti {(time.time() - t0) / 60:.1f} dk', flush=True)
    print(f'  hata sayisi: {R._n_fail}')
    sys.exit(1 if R._n_fail else 0)


# ─────────────────────────────────────────────────────────────
def cmd_eval():
    import pandas as pd
    import torch
    sys.path.insert(0, HERE)
    from rev import config as C
    C.OUT_ROOT = OUT
    from rev_eval import distance, evaluate
    import rev_r2_analysis as R2
    from rev.data import get_cache, list_split
    from rev.model_ops import build_model, head_state, load_head_state, load_original
    dev = torch.device('cpu')
    model = load_original(C.MODEL_PATH, dev)
    orig = head_state(model)
    items = list_split('train')
    tc, te = get_cache(model, 'original', 'train', dev), get_cache(model, 'original', 'test', dev)
    ctxs = {}

    def ctx(seed):
        if seed not in ctxs:
            ctxs[seed] = R2.SplitCtx('class', seed, items, dev)
        return ctxs[seed]

    def preds(m, seed, tcc, tee):
        s = ctx(seed).split
        tr_lg = R2.logits_of(m, tcc['feats'].to(dev)).cpu()
        te_lg = R2.logits_of(m, tee['feats'].to(dev)).cpu()
        m_t = tee['labels'] == ctx(seed).fcls
        fi = torch.tensor(s['report_forget'])
        return dict(forget=tr_lg[fi].argmax(1).numpy(), test=te_lg[m_t].argmax(1).numpy())

    ref = {}
    for seed in SEEDS:
        p = os.path.join(OUT, 'models', 'retrain', 'class', 'retrain', 'none', f's{seed}.pt')
        rm = build_model(dev)
        rm.load_state_dict(torch.load(p, map_location=dev, weights_only=True))
        rm.eval()
        tag = f'retrain_class_s{seed}'
        rtc, rte = get_cache(rm, tag, 'train', dev), get_cache(rm, tag, 'test', dev)
        res, pr = evaluate(rm, ctx(seed), rtc, rte)
        ref[seed] = dict(probs=pr, preds=preds(rm, seed, rtc, rte), res=res)
        del rm
    import json
    json.dump({str(s): {k: v for k, v in ref[s]['res'].items()} for s in ref},
              open(os.path.join(OUT, 'retrain_eval.json'), 'w'), default=float, indent=1)
    # retrain-retrain ceiling
    ceil = []
    for si, sj in itertools.combinations(SEEDS, 2):
        d = distance(ref[si]['probs'], ref[sj]['probs'])
        st = R2.mech_stats(ref[si]['preds']['forget'], ref[sj]['preds']['forget'])
        ceil.append(dict(seed_a=si, seed_b=sj, **{k: d[k] for k in FID_METRICS},
                         wrong_airplane_share_forget=st['wrong_airplane_share']))
    os.makedirs(OUT, exist_ok=True)
    pd.DataFrame(ceil).to_csv(os.path.join(OUT, 'retrain_ceiling_pairs.csv'), index=False)

    # model list: (group, method, target, seed, path)
    ms = []
    for m in R3_METHODS:
        for tg in TORDER:
            for s in SEEDS:
                ms.append(('r3', m, tg, s, os.path.join(REAL, 'models', 'r3', 'class', m, tg, f's{s}.pt')))
    for tg in TORDER:
        for s in SEEDS:
            ms.append(('r4fid', 'signed_p_always', tg, s, os.path.join(OUT, 'models', 'r4fid', 'class', 'signed_p_always', tg, f's{s}.pt')))
    for s in SEEDS:
        for tf in SWEEP_TF:
            tg = f'tf{tf:.2f}_tr0.60'
            ms.append(('sweep', 'signed_p_c', tg, s, os.path.join(OUT, 'models', 'sweep', 'class', 'signed_p_c', tg, f's{s}.pt')))
    rows, missing = [], []
    for g, m, tg, s, p in ms:
        if not os.path.exists(p):
            missing.append(p)
            continue
        load_head_state(model, torch.load(p, map_location=dev, weights_only=True))
        res, pr = evaluate(model, ctx(s), tc, te)
        res.update(distance(pr, ref[s]['probs']))
        pd_ = preds(model, s, tc, te)
        load_head_state(model, orig)
        refp = ref[s]['preds']
        for setn, key in (('forget', 'forget'), ('test_drone', 'test')):
            st = R2.mech_stats(pd_[key], refp[key])
            res[f'wrong_airplane_share_{setn}'] = st['wrong_airplane_share']
            res[f'retrain_wrong_airplane_share_{setn}'] = st['ret_wrong_airplane_share']
            res[f'frac_drone_{setn}'] = st['frac_drone']
        T_f, T_r = R2.parse_target(tg)
        rows.append(dict(group=g, scenario='class', method=m, target=tg, seed=s, T_f=T_f, T_r=T_r, **res))
    df = pd.DataFrame(rows)
    # column order identical to r3/fid/fid_raw.csv
    cols = list(pd.read_csv(os.path.join(REAL, 'r3', 'fid', 'fid_raw.csv'), nrows=1).columns)
    df = df[cols]
    df.to_csv(os.path.join(OUT, 'fid_raw.csv'), index=False)
    print(f'fid_raw.csv: {len(df)} satir; eksik model: {len(missing)}')
    for p in missing[:20]:
        print('  EKSIK', p)


# ─────────────────────────────────────────────────────────────
def analyze(df, ceil, S, label, always='signed_p_always', write=True):
    """Same definitions as rev_r3_analysis.cmd_fid; df=fid_raw, ceil=retrain_ceiling_pairs."""
    import numpy as np
    import pandas as pd
    dev_metrics = FID_METRICS + ['wrong_airplane_share_forget', 'wrong_airplane_share_test_drone']
    sdf = df[df.group == 'sweep']
    curve = sdf.groupby('target').agg(x=('report_forget_acc', 'mean'), **{k: (k, 'mean') for k in dev_metrics}).sort_values('x')
    xmin, xmax = curve.x.min(), curve.x.max()
    d2 = df[df.group != 'sweep'].copy()
    d2['in_curve_range'] = (d2.report_forget_acc >= xmin) & (d2.report_forget_acc <= xmax)
    for k in dev_metrics:
        d2[f'dev_{k}'] = np.where(d2.in_curve_range, d2[k] - np.interp(d2.report_forget_acc, curve.x.values, curve[k].values), np.nan)
    ov = []
    for m, d in d2.groupby('method', sort=False):
        x = d.dev_js_forget.dropna()
        per_t = d.groupby('target').dev_agree_forget.mean().dropna()
        pj = d.groupby('target').dev_js_forget.mean().dropna()
        ov.append(dict(method=m, n_in_range=len(x), n_total=len(d), n_targets=len(per_t),
                       dev_agree_forget_signed_mean_over_targets=per_t.mean(),
                       dev_js_forget_signed_mean_over_targets=pj.mean(),
                       dev_js_forget_signed_mean=x.mean(), dev_js_forget_abs_mean=x.abs().mean(),
                       dev_agree_forget_signed_mean=d.dev_agree_forget.dropna().mean()))
    ov = pd.DataFrame(ov).sort_values('method').reset_index(drop=True)
    c = 'dev_agree_forget_signed_mean_over_targets'
    verdict = 'veri yok'
    if always in set(ov.method) and 'pid' in set(ov.method):
        da = float(ov[ov.method == always][c].iloc[0]); dp = float(ov[ov.method == 'pid'][c].iloc[0])
        if dp > 0:
            lit = da > 0.5 * dp
            verdict = (f'pid deviation {dp:+.4f} > 0 -> rule applies. {always} deviation {da:+.4f} vs 0.5 x pid = {0.5 * dp:+.4f}: '
                       + ('EXCEEDS -> the gap is attributed to the retention schedule (constraint semantics).' if lit
                          else 'DOES NOT EXCEED -> no attribution; cause stays "uncertain".'))
        else:
            verdict = f'pid deviation {dp:+.4f} <= 0 -> there is no gap to explain (rule not applied).'
    # conditional agreement
    d2['cond_agree'] = d2.agree_forget / (1 - d2.frac_drone_forget)
    sdf = sdf.copy()
    sdf['cond_agree'] = sdf.agree_forget / (1 - sdf.frac_drone_forget)
    sdf['tf'] = sdf.target.str.extract(r'tf([\d.]+)_')[0].astype(float)
    res = dict(curve=curve, ov=ov, verdict=verdict, d2=d2, sdf=sdf, xmin=xmin, xmax=xmax)
    if write:
        os.makedirs(S, exist_ok=True)
        curve.to_csv(os.path.join(S, 'sweep_curve.csv'))
        ov.to_csv(os.path.join(S, 'fid_deviation_overall.csv'), index=False)
        d2.to_csv(os.path.join(S, 'fid_with_deviation.csv'), index=False)
    return res


def cmd_analyze(excl=()):
    import numpy as np
    import pandas as pd
    df = pd.read_csv(os.path.join(OUT, 'fid_raw.csv'))
    ceil = pd.read_csv(os.path.join(OUT, 'retrain_ceiling_pairs.csv'))
    S = OUT
    if excl:           # sensitivity analysis (NOT the pre-registered primary analysis): defective reference seeds are excluded
        S = os.path.join(OUT, 'sens_excl_' + '_'.join(map(str, excl)))
        os.makedirs(S, exist_ok=True)
        df = df[~df.seed.isin(excl)]
        ceil = ceil[~ceil.seed_a.isin(excl) & ~ceil.seed_b.isin(excl)]
    r = analyze(df, ceil, S, 'r4fid')
    old = pd.read_csv(os.path.join(REAL, 'r3', 'fid', 'fid_deviation_overall.csv')).set_index('method')
    d2, sdf, ov, curve = r['d2'], r['sdf'], r['ov'], r['curve']
    c = 'dev_agree_forget_signed_mean_over_targets'

    def tab(d, fmt='{:.4f}'):
        return d.to_markdown(index=False) if hasattr(d, 'to_markdown') else d.to_string(index=False)
    try:
        import tabulate  # noqa
    except ImportError:
        tab = lambda d: '```\n' + d.to_string(index=False) + '\n```'  # noqa
    L = ['# r4fid: fidelity analysis on independent seeds 52-61 (class scenario)' + (f' -- SENSITIVITY, seeds {list(excl)} excluded' if excl else ''), '',
         'Pre-registration: docs/faz3/00_on_kayit_r4.md. Same definitions as rev_r3_analysis.py (fid). Sweep curve built from the new '
         f'signed_p_c sweep (seeds 52-61, report-forget accuracy x in [{r["xmin"]:.3f}, {r["xmax"]:.3f}]); deviation = model - curve(x), '
         'runs outside the curve range excluded (`n_in_range`/`n_total`); seed mean within target, then mean over the three targets.', '',
         f'**Decision rule:** {r["verdict"]}', '']
    cmp_ = ov[['method', 'n_in_range', 'n_total', c, 'dev_js_forget_signed_mean_over_targets']].copy()
    cmp_['dev_agree_42_46'] = cmp_.method.map(old[c])
    cmp_['n_in_range_42_46'] = cmp_.method.map(old['n_in_range'])
    cmp_.columns = ['method', 'n_in_range(52-61)', 'n_total', 'dev_agree(52-61)', 'dev_js(52-61)', 'dev_agree(42-46)', 'n_in_range(42-46)']
    L += ['## Signed deviation of forget-set agreement from the sweep curve', '', tab(cmp_.round(4)), '']
    L += ['Descriptive consistency criterion (constraint-semantics schemes that hold the target): |deviation| <= 0.01 -> ' +
          ', '.join(f'{m}: {"yes" if abs(v) <= 0.01 else "no"} ({v:+.4f})' for m, v in ov.set_index('method')[c].items()
                    if m not in ('pid', 'signed_p_always')), '']
    cond = sdf.groupby('tf').cond_agree.mean()
    low = cond[cond.index <= 0.40 + 1e-9]
    L += [f'## Conditional agreement = agree_forget / (1 - frac_drone_forget)', '',
          f'Sweep, T_f <= 0.40 (seed means per target): min {low.min():.3f}, max {low.max():.3f}  (per T_f: ' +
          ', '.join(f'{k:.2f}: {v:.3f}' for k, v in low.items()) + ')', '']
    cm = d2.groupby('method').cond_agree.agg(['mean', 'min', 'max']).round(3)
    cm['by target (seed mean)'] = [', '.join(f'{t[:3]}={d2[(d2.method == m) & (d2.target == t)].cond_agree.mean():.3f}' for t in TORDER) for m in cm.index]
    L += ['Per method (all runs, all targets):', '', tab(cm.reset_index()), '']
    sh = d2.groupby('method').wrong_airplane_share_forget.mean()
    ret_sh = pd.concat([d2.retrain_wrong_airplane_share_forget, sdf.retrain_wrong_airplane_share_forget]).mean()
    ret_sw = sdf.groupby('tf').wrong_airplane_share_forget.mean()
    L += ['## Airplane share of wrong predictions (forget set)', '',
          f'proposed signed_p_c (r3, 3 targets): {sh.get("signed_p_c", np.nan):.3f}; signed_p_c sweep (all T_f): {sdf.wrong_airplane_share_forget.mean():.3f}; '
          f'always-retain signed_p_always: {sh.get("signed_p_always", np.nan):.3f}; gated PID: {sh.get("pid", np.nan):.3f}; '
          f'retrained references (mean over seeds, report-forget set): {ret_sh:.3f}', '',
          'All methods: ' + ', '.join(f'{m}={v:.3f}' for m, v in sh.items()), '',
          'Sweep per T_f: ' + ', '.join(f'{k:.2f}={v:.3f}' for k, v in ret_sw.items()), '']
    ceil_m = {k: float(ceil[k].mean()) for k in FID_METRICS + ['wrong_airplane_share_forget']}
    L += [f'## Retrain-retrain ceiling ({len(ceil)} seed pairs, seeds 52-61)', '', ', '.join(f'{k}={v:.4f}' for k, v in ceil_m.items()),
          f'(agree_forget range over pairs: {ceil.agree_forget.min():.3f}-{ceil.agree_forget.max():.3f})', '']
    sw = sdf.groupby('tf').agg(report_forget=('report_forget_acc', 'mean'), report_retain=('report_retain_acc', 'mean'),
                              retain_acc=('retain_acc', 'mean'), test_other=('test_other_classes_acc', 'mean'),
                              agree_forget=('agree_forget', 'mean'), js_forget=('js_forget', 'mean'),
                              cond_agree=('cond_agree', 'mean'), n=('seed', 'size'))
    L += ['## Sweep (seed means; retain accuracy along the sweep)', '', tab(sw.reset_index().round(4)), '']
    L += ['## Agreement at the extremes', '',
          f'T_f=0.05: agree_forget={sw.loc[0.05, "agree_forget"]:.3f}; T_f=0.90: agree_forget={sw.loc[0.9, "agree_forget"]:.3f}', '']
    summ = d2.groupby(['method', 'target']).agg(n=('seed', 'size'), n_in_range=('in_curve_range', 'sum'),
                                               report_forget=('report_forget_acc', 'mean'), agree_forget=('agree_forget', 'mean'),
                                               js_forget=('js_forget', 'mean'), cond_agree=('cond_agree', 'mean'),
                                               airplane=('wrong_airplane_share_forget', 'mean'),
                                               dev_agree=('dev_agree_forget', 'mean'), dev_js=('dev_js_forget', 'mean')).reset_index()
    summ['t'] = summ.target.map({t: i for i, t in enumerate(TORDER)})
    summ = summ.sort_values(['t', 'method']).drop(columns='t')
    summ.to_csv(os.path.join(S, 'fid_summary.csv'), index=False)
    L += ['## Per method x target', '', tab(summ.round(4)), '']
    L += ['## Overall deviation table (all columns)', '', tab(ov.round(4)), '']
    with open(os.path.join(S, 'fid.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(L))
    print('\n'.join(L[:12]))
    print('fid.md yazildi')


def cmd_sanity():
    import numpy as np
    import pandas as pd
    df = pd.read_csv(os.path.join(REAL, 'r3', 'fid', 'fid_raw.csv'))
    ceil = pd.read_csv(os.path.join(REAL, 'r3', 'fid', 'retrain_ceiling_pairs.csv'))
    S = os.path.join(OUT, 'sanity_42_46')
    r = analyze(df, ceil, S, 'sanity')
    ref_ov = pd.read_csv(os.path.join(REAL, 'r3', 'fid', 'fid_deviation_overall.csv')).set_index('method').sort_index()
    mine = r['ov'].set_index('method').sort_index()
    maxd = 0.0
    for col in ref_ov.columns:
        dd = np.nanmax(np.abs(mine.loc[ref_ov.index, col].values.astype(float) - ref_ov[col].values.astype(float)))
        maxd = max(maxd, dd)
        print(f'  {col}: max abs diff {dd:.2e}')
    ref_c = pd.read_csv(os.path.join(REAL, 'r3', 'fid', 'sweep_curve.csv')).set_index('target').sort_index()
    mc = r['curve'].sort_index()
    dc = max(np.nanmax(np.abs(mc[c].values - ref_c[c].values)) for c in ref_c.columns)
    print(f'  sweep_curve max abs diff {dc:.2e}; overall max abs diff {maxd:.2e}')
    print(r['verdict'])
    sdf, d2 = r['sdf'], r['d2']
    cond = sdf.groupby('tf').cond_agree.mean()
    print('cond agree sweep Tf<=0.40:', cond[cond.index <= 0.4 + 1e-9].round(3).to_dict())
    print('airplane share by method:', d2.groupby('method').wrong_airplane_share_forget.mean().round(3).to_dict())
    print('retrain airplane share:', round(float(pd.concat([d2.retrain_wrong_airplane_share_forget, sdf.retrain_wrong_airplane_share_forget]).mean()), 3))
    print('ceiling:', {k: round(float(ceil[k].mean()), 4) for k in FID_METRICS + ['wrong_airplane_share_forget']})
    sw = sdf.groupby('tf').agg(a=('agree_forget', 'mean'), ret=('retain_acc', 'mean'))
    print('agree at 0.05/0.90:', sw.loc[0.05, 'a'], sw.loc[0.9, 'a']); print(sw.round(3))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['setup', 'run', 'eval', 'analyze', 'sanity'])
    ap.add_argument('--exclude-seeds', type=int, nargs='*', default=[])
    ap.add_argument('--parts', nargs='+', default=['retrain', 'always', 'sweep'])
    a = ap.parse_args()
    if a.cmd == 'setup':
        cmd_setup()
    elif a.cmd == 'run':
        cmd_run(a)
    elif a.cmd == 'eval':
        cmd_eval()
    elif a.cmd == 'analyze':
        cmd_analyze(tuple(a.exclude_seeds))
    else:
        cmd_sanity()
