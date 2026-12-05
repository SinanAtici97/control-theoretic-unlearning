"""Additional evaluations from saved models (no new runs required).

  python rev_eval.py                       # CSV + eval.md under <out>/eval/
  python rev_eval.py --groups main sweep   # only some groups

For every model (main, sweep [T_f <= 0.10], baselines, retrain):
  * Recomputed final metrics (mean losses in float64).
  * Membership-inference AUC with members = forget set and non-members = test images of
    the same class; mia_strength = max(AUC, 1 - AUC).
  * Over-forgetting indicator: forget_acc - test_forget_class_acc.
  * Distance to the retrained model (same scenario and seed; retrain seeds 42-46): KL(p_retrain || p_model),
    JS divergence and prediction agreement, computed separately on the forget set, the test
    images of the forget class and the test images of the other classes.
  * Calibration: test ECE (15 bins) and mean maximum softmax on the forget set (overconfidence).

The distance to retrain is a meaningful full-erasure reference only for targets near 0
(in the class-level scenario, retrain forget accuracy is 0). For graded targets
(T_f = 0.2-0.4) a gap to retrain is expected, so sweep runs with T_f <= 0.10 are evaluated separately.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rev import config as C
from rev.data import Context, get_cache, list_split
from rev.model_ops import auc_score, build_model, head_state, load_head_state, load_original, logits_of

EPS = 1e-8


def ece(probs, labels, n_bins=15):
    conf, pred = probs.max(1)
    acc = (pred == labels).double()
    bins = torch.linspace(0, 1, n_bins + 1, device=probs.device)
    e = torch.zeros((), dtype=torch.float64, device=probs.device)
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.double().mean() * (conf[m].double().mean() - acc[m].mean()).abs()
    return float(e)


def kl(p, q):
    p, q = p.double().clamp_min(EPS), q.double().clamp_min(EPS)
    return (p * (p.log() - q.log())).sum(1)


def js(p, q):
    m = 0.5 * (p.double() + q.double())
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def evaluate(model, ctx, tc, te):
    dev = ctx.device
    s = ctx.split
    fcls = ctx.fcls
    tr_lg = logits_of(model, tc['feats'].to(dev)).double()
    te_lg = logits_of(model, te['feats'].to(dev)).double()
    tr_y, te_y = tc['labels'].to(dev), te['labels'].to(dev)
    fi = torch.tensor(s['forget'], device=dev)
    ri = torch.tensor(s['retain'], device=dev)
    rfi = torch.tensor(s['report_forget'], device=dev)
    rri = torch.tensor(s['report_retain'], device=dev)
    m_f = te_y == fcls
    acc = lambda lg, y: float((lg.argmax(1) == y).double().mean()) if len(y) else float('nan')
    ce = lambda lg, y: F.cross_entropy(lg, y, reduction='none')
    l_f, l_t = ce(tr_lg[fi], tr_y[fi]), ce(te_lg[m_f], te_y[m_f])
    auc = auc_score(-l_f.cpu().numpy(), -l_t.cpu().numpy())
    p_te = te_lg.softmax(1)
    out = dict(
        forget_acc=acc(tr_lg[fi], tr_y[fi]), retain_acc=acc(tr_lg[ri], tr_y[ri]),
        report_forget_acc=acc(tr_lg[rfi], tr_y[rfi]), report_retain_acc=acc(tr_lg[rri], tr_y[rri]),
        test_acc=acc(te_lg, te_y), test_forget_class_acc=acc(te_lg[m_f], te_y[m_f]),
        test_other_classes_acc=acc(te_lg[~m_f], te_y[~m_f]),
        forget_loss_mean=float(l_f.mean()), test_forget_class_loss_mean=float(l_t.mean()),
        mia_auc=auc, mia_strength=max(auc, 1 - auc),
        test_ece=ece(p_te, te_y),
        # The forgotten class is misclassified on purpose and dominates the overall test ECE,
        # so ECE on the other classes is the main calibration indicator.
        test_ece_other=ece(p_te[~m_f], te_y[~m_f]),
        forget_mean_maxprob=float(tr_lg[fi].softmax(1).max(1).values.mean()),
        max_abs_logit=float(tr_lg.abs().max()),
    )
    out['overforget_gap'] = out['forget_acc'] - out['test_forget_class_acc']
    probs = dict(forget=tr_lg[fi].softmax(1), test_fcls=p_te[m_f], test_other=p_te[~m_f])
    return out, probs


def distance(probs, ref):
    d = {}
    for k in probs:
        d[f'kl_{k}'] = float(kl(ref[k], probs[k]).mean())
        d[f'js_{k}'] = float(js(ref[k], probs[k]).mean())
        d[f'agree_{k}'] = float((ref[k].argmax(1) == probs[k].argmax(1)).double().mean())
    return d


def fmt(x):
    x = np.asarray([v for v in x if v is not None and not np.isnan(v)], float)
    if len(x) == 0:
        return '—'
    if len(x) == 1:
        return f'{x[0]:.3f}'
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return f'{x.mean():.3f} ± {h:.3f}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=C.OUT_ROOT)
    ap.add_argument('--groups', nargs='+', default=['main', 'sweep', 'baselines', 'generalization'])
    ap.add_argument('--sweep-max-tf', type=float, default=0.10)
    a = ap.parse_args()
    C.OUT_ROOT = a.out
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_original(C.MODEL_PATH, dev)
    orig = head_state(model)
    items = list_split('train')
    tc = get_cache(model, 'original', 'train', dev)
    te = get_cache(model, 'original', 'test', dev)
    ctxs = {}

    def ctx(sc, seed):
        if (sc, seed) not in ctxs:
            ctxs[(sc, seed)] = Context(model, sc, seed, dev, mode='features', train_cache=tc, test_cache=te,
                                       train_items=items)
        return ctxs[(sc, seed)]

    # retrain references
    ref, rows = {}, []
    for p in sorted(glob.glob(os.path.join(C.OUT_ROOT, 'models', 'retrain', '*', 'retrain', 'none', 's*.pt'))):
        sc = p.split(os.sep)[-4]
        seed = int(os.path.basename(p)[1:-3])
        rm = build_model(dev)
        rm.load_state_dict(torch.load(p, map_location=dev, weights_only=True))
        rm.eval()
        tag = f'retrain_{sc}_s{seed}'
        rtc, rte = get_cache(rm, tag, 'train', dev), get_cache(rm, tag, 'test', dev)
        res, pr = evaluate(rm, ctx(sc, seed), rtc, rte)
        ref[(sc, seed)] = pr
        rows.append(dict(group='retrain', scenario=sc, method='retrain', target='—', seed=seed, **res))
        del rm
        print(f'  ✓ retrain/{sc}/s{seed}')

    # unlearning models
    for g in a.groups:
        for p in sorted(glob.glob(os.path.join(C.OUT_ROOT, 'models', g, '**', 's*.pt'), recursive=True)):
            parts = os.path.relpath(p, os.path.join(C.OUT_ROOT, 'models', g)).split(os.sep)
            if len(parts) != 4:
                continue
            sc, method, target, f = parts
            seed = int(f[1:-3])
            if sc not in ('class', 'subset', 'class_heli'):
                continue
            if g == 'sweep':
                try:
                    tf = float(target.split('_')[0][2:])
                except ValueError:
                    continue
                if tf > a.sweep_max_tf:
                    continue
            load_head_state(model, torch.load(p, map_location=dev, weights_only=True))
            res, pr = evaluate(model, ctx(sc, seed), tc, te)
            if (sc, seed) in ref:
                res.update(distance(pr, ref[(sc, seed)]))
            rows.append(dict(group=g, scenario=sc, method=method, target=target, seed=seed, **res))
            load_head_state(model, orig)
        print(f'  ✓ {g}: {sum(r["group"] == g for r in rows)} model')

    # original model (seed-42 split) as reference
    for sc in ('class', 'subset'):
        res, pr = evaluate(model, ctx(sc, 42), tc, te)
        if (sc, 42) in ref:
            res.update(distance(pr, ref[(sc, 42)]))
        rows.append(dict(group='original', scenario=sc, method='original', target='—', seed=42, **res))

    S = os.path.join(C.OUT_ROOT, 'eval')
    os.makedirs(S, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(S, 'eval_raw.csv'), index=False)
    keys = ['report_forget_acc', 'report_retain_acc', 'test_forget_class_acc', 'test_other_classes_acc',
            'overforget_gap', 'mia_auc', 'mia_strength', 'test_ece', 'test_ece_other', 'forget_mean_maxprob', 'max_abs_logit',
            'kl_forget', 'js_forget', 'agree_forget', 'kl_test_fcls', 'js_test_fcls', 'agree_test_fcls',
            'kl_test_other', 'agree_test_other']
    agg = []
    for (g, sc, m, tg), d in df.groupby(['group', 'scenario', 'method', 'target'], sort=False):
        row = dict(group=g, scenario=sc, method=m, target=tg, n=len(d))
        for k in keys:
            if k in d:
                row[k] = fmt(d[k].astype(float).values)
        agg.append(row)
    agg = pd.DataFrame(agg)
    agg.to_csv(os.path.join(S, 'eval_summary.csv'), index=False)
    try:
        body = agg.to_markdown(index=False)
    except ImportError:
        body = agg.to_string(index=False)
    with open(os.path.join(S, 'eval.md'), 'w', encoding='utf-8') as f:
        f.write('# Additional evaluations (from saved models)\n\nmean ± 95% CI. Retrain distances '
                'are computed for the retrain seeds (42–46) only.\n\n' + body + '\n')
    print(f'✓ {S}/eval.md  ({len(df)} model)')


if __name__ == '__main__':
    main()
