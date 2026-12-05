"""Near-duplicate screening across train/val/test splits and re-evaluation on a de-duplicated ("clean") test set.

  python rev_r2_neardup.py                 # all steps: (a) perceptual hashes, (b) feature cosine, (c) clean-test evaluation
  python rev_r2_neardup.py --skip-hash     # reuse cached hashes (already the default when a cache exists)
  python rev_r2_neardup.py --threads 8

Outputs (rev_results/r2/neardup/):
  hashes.npz                       64-bit pHash (DCT) and dHash of all images (cache)
  pairs_<hash>_<a>_<b>_le<t>.csv   pairs with Hamming distance <= t (t=4; t=8 only if the pair count is manageable)
  hash_counts.csv                  split pair x hash x threshold (0,4,8): pair count and number of affected query images
  cosine_nn_<q>_to_<ref>.csv       nearest neighbour of each query image (cosine, L2-normalised features)
  cosine_counts.csv, cosine_distribution.csv
  test_flags.csv                   near-duplicate flags for test images (definitions A-G)
  clean_eval_raw.csv, clean_eval_summary.csv   full vs clean test (original + main-group methods)
  montage_*.png                    example pair images
  neardup.md                       summary
pHash/dHash use the imagehash package if installed, otherwise an equivalent PIL+numpy+scipy implementation.
"""
import argparse
import glob
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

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
import torch
from PIL import Image
from scipy.fft import dct

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from rev import config as C
from rev.data import get_cache, list_split
from rev.model_ops import head_state, load_head_state, load_original, logits_of
from rev_process import ci
from rev_r2_analysis import MAIN_METHODS, iter_models, md_table
from rev_paper import STY

SPLITS = ['train', 'val', 'test']
PAIRS = [('train', 'test'), ('train', 'val'), ('val', 'test')]   # (reference, query)
HAM_T = [0, 4, 8]
COS_T = [0.99, 0.98, 0.95]
DEFS = {   # Near-duplicate definitions (test image vs. train): (hash threshold, cosine threshold, combination 'or' | 'and')
    'A_phash<=4_or_cos>=0.98': (4, 0.98, 'or'),
    'B_phash<=8_or_cos>=0.95': (8, 0.95, 'or'),
    'C_phash==0_or_cos>=0.99': (0, 0.99, 'or'),
    # pHash is not discriminative on low-detail (sky-dominated) images, so the 'or' definitions discard most of the test set;
    # for a practical clean subset, require both hash AND cosine conditions.
    'D_phash<=4_and_cos>=0.98': (4, 0.98, 'and'),
    'E_phash==0_and_cos>=0.98': (0, 0.98, 'and'),
}
PRIMARY = 'A_phash<=4_or_cos>=0.98'   # used for montages and validation

try:
    import imagehash  # noqa
    HAVE_IH = True
except ImportError:
    HAVE_IH = False


# ───────────────────────── (a) hashes ─────────────────────────
def _hashes(path):
    img = Image.open(path).convert('L')
    if HAVE_IH:
        im = Image.open(path)
        import imagehash
        return (np.array(imagehash.phash(im).hash, dtype=np.uint8).ravel(),
                np.array(imagehash.dhash(im).hash, dtype=np.uint8).ravel())
    p = np.asarray(img.resize((32, 32), Image.LANCZOS), dtype=np.float64)
    d = dct(dct(p, axis=0), axis=1)[:8, :8]
    ph = (d > np.median(d)).astype(np.uint8).ravel()
    q = np.asarray(img.resize((9, 8), Image.LANCZOS), dtype=np.float64)
    dh = (q[:, 1:] > q[:, :-1]).astype(np.uint8).ravel()
    return ph, dh


def compute_hashes(items_by_split, out, threads):
    path = os.path.join(out, 'hashes.npz')
    if os.path.exists(path):
        z = np.load(path, allow_pickle=True)
        ok = all(len(z[f'phash_{s}']) == len(items_by_split[s]) for s in SPLITS)
        if ok:
            print('  hash cache used')
            return {s: (z[f'phash_{s}'], z[f'dhash_{s}']) for s in SPLITS}
    res, save = {}, {}
    for s in SPLITS:
        t = time.time()
        with ThreadPoolExecutor(threads) as ex:
            r = list(ex.map(_hashes, [p for p, _ in items_by_split[s]], chunksize=64))
        res[s] = (np.stack([x[0] for x in r]), np.stack([x[1] for x in r]))
        save[f'phash_{s}'], save[f'dhash_{s}'] = res[s]
        print(f'  hash {s}: {len(r)} images, {time.time() - t:.0f} s')
    np.savez_compressed(path, **save)
    return res


def ham_matrix(A, B, chunk=2048):
    """Chunked Hamming distance between 0/1 matrices A [n,64] and B [m,64]; returns int16 [n,m]."""
    A, B = A.astype(np.float32), B.astype(np.float32)
    bs = B.sum(1)
    out = np.empty((len(A), len(B)), np.int16)
    for i in range(0, len(A), chunk):
        a = A[i:i + chunk]
        out[i:i + chunk] = (a.sum(1)[:, None] + bs[None] - 2 * a @ B.T).round().astype(np.int16)
    return out


# ───────────────────────── (b) cosine ─────────────────────────
def cos_nn(Q, R, chunk=1024):
    Q = torch.nn.functional.normalize(Q.float(), dim=1)
    R = torch.nn.functional.normalize(R.float(), dim=1)
    sims, idx = [], []
    for i in range(0, len(Q), chunk):
        s = Q[i:i + chunk] @ R.T
        v, j = s.max(1)
        sims.append(v); idx.append(j)
    return torch.cat(sims).numpy(), torch.cat(idx).numpy()


def short(p):
    return os.path.relpath(p, C.DATA_ROOT).replace(os.sep, '/')


def montage(pairs, items, path, title):
    """Save a montage of image pairs; pairs = [(test_idx, train_idx, caption)]."""
    if not pairs:
        return
    n = len(pairs)
    cols_pairs = 3
    rows = (n + cols_pairs - 1) // cols_pairs
    fig, ax = plt.subplots(rows, cols_pairs * 2, figsize=(cols_pairs * 4.2, rows * 2.35), squeeze=False)
    for a in ax.ravel():
        a.axis('off')
    for k, (ti, ri, cap) in enumerate(pairs):
        r, c = divmod(k, cols_pairs)
        for off, (it, lab) in enumerate(((items['test'][ti], 'test'), (items['train'][ri], 'train'))):
            a = ax[r, c * 2 + off]
            a.imshow(Image.open(it[0]).convert('RGB').resize((224, 224)))
            a.set_title(f'{lab}: {C.CLASSES[it[1]]}' + (f'\n{cap}' if off == 0 else ''), fontsize=6.5)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)


# ───────────────────────── (c) clean test ─────────────────────────
def cmd(a):
    out = os.path.join(a.out, 'r2', 'neardup')
    os.makedirs(out, exist_ok=True)
    C.OUT_ROOT = a.out
    t0 = time.time()
    items = {s: list_split(s) for s in SPLITS}
    L = ['# Near-duplicate screening', '',
         f'Image counts: ' + ', '.join(f'{s}={len(items[s])}' for s in SPLITS) +
         f'. Hash implementation: {"imagehash package" if HAVE_IH else "PIL+numpy+scipy (imagehash algorithm: pHash 32x32 DCT->8x8 median; dHash 9x8)"}.', '']

    # (a) hashes
    H = compute_hashes(items, out, a.threads)
    rows, hmin = [], {}
    for hn, hi in (('phash', 0), ('dhash', 1)):
        for ref, q in PAIRS:
            D = ham_matrix(H[q][hi], H[ref][hi])           # [q, ref]
            hmin[(hn, ref, q)] = (D.min(1), D.argmin(1))
            for t in HAM_T:
                m = D <= t
                rows.append(dict(hash=hn, ref=ref, query=q, thr=t, n_pairs=int(m.sum()), n_query_imgs=int(m.any(1).sum()),
                                 n_ref_imgs=int(m.any(0).sum()), n_query=len(items[q]),
                                 frac_query=float(m.any(1).mean())))
                if t in (0, 4) or int(m.sum()) <= 300000:
                    qi, ri = np.nonzero(m)
                    pd.DataFrame(dict(
                        query_split=q, query_path=[short(items[q][i][0]) for i in qi], query_class=[C.CLASSES[items[q][i][1]] for i in qi],
                        ref_split=ref, ref_path=[short(items[ref][j][0]) for j in ri], ref_class=[C.CLASSES[items[ref][j][1]] for j in ri],
                        hamming=D[qi, ri])).sort_values('hamming').to_csv(
                        os.path.join(out, f'pairs_{hn}_{ref}_{q}_le{t}.csv'), index=False)
            del D
    hc = pd.DataFrame(rows)
    hc.to_csv(os.path.join(out, 'hash_counts.csv'), index=False)
    L += ['## (a) Perceptual hash (64-bit; Hamming-distance threshold)', '',
          'For threshold t: `n_pairs` = number of (reference, query) pairs with Hamming ≤ t; `n_query_imgs` = number of query images with at least one match '
          '(one image can produce several pairs). Query = the second split.', '', md_table(hc, '.4f'), '']

    # (b) feature cosine
    dev = torch.device('cpu')
    model = load_original(C.MODEL_PATH, dev)
    F = {s: get_cache(model, 'original', s, dev) for s in SPLITS}
    cos_rows, dist_rows, nn = [], [], {}
    for ref, q in PAIRS:
        s, j = cos_nn(F[q]['feats'], F[ref]['feats'])
        nn[(ref, q)] = (s, j)
        for t in COS_T:
            cos_rows.append(dict(ref=ref, query=q, thr=t, n_query_imgs=int((s >= t).sum()), n_query=len(s), frac=float((s >= t).mean())))
        qs = np.quantile(s, [0, .01, .05, .25, .5, .75, .95, .99, 1.0])
        dist_rows.append(dict(ref=ref, query=q, mean=float(s.mean()), **{f'q{int(p * 100)}': v for p, v in zip([0, .01, .05, .25, .5, .75, .95, .99, 1.0], qs)}))
        qc = np.array([it[1] for it in items[q]]); rc = np.array([items[ref][k][1] for k in j])
        pd.DataFrame(dict(query_path=[short(it[0]) for it in items[q]], query_class=[C.CLASSES[c] for c in qc],
                          nn_path=[short(items[ref][k][0]) for k in j], nn_class=[C.CLASSES[c] for c in rc],
                          cosine=s, same_class=(qc == rc),
                          phash_ham_to_nn=[int(np.sum(H[q][0][i] != H[ref][0][k])) for i, k in enumerate(j)])).to_csv(
            os.path.join(out, f'cosine_nn_{q}_to_{ref}.csv'), index=False)
    cc, cd = pd.DataFrame(cos_rows), pd.DataFrame(dist_rows)
    cc.to_csv(os.path.join(out, 'cosine_counts.csv'), index=False)
    cd.to_csv(os.path.join(out, 'cosine_distribution.csv'), index=False)
    st, sj = nn[('train', 'test')]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for (ref, q), (s, _) in nn.items():
        ax[0].hist(s, bins=100, range=(0.5, 1.0), histtype='step', label=f'{q}→{ref}', lw=1)
    for t in COS_T:
        ax[0].axvline(t, color='k', lw=0.5, ls=':')
    ax[0].set_yscale('log'); ax[0].set_xlabel('Nearest-neighbour cosine similarity'); ax[0].set_ylabel('# query images'); ax[0].legend(frameon=False, fontsize=7)
    qlab = np.array([it[1] for it in items['test']])
    for c in range(3):
        ax[1].hist(st[qlab == c], bins=60, range=(0.5, 1.0), histtype='step', label=C.CLASSES[c], lw=1)
    ax[1].set_xlabel('test→train NN cosine, by test class'); ax[1].legend(frameon=False, fontsize=7); ax[1].set_yscale('log')
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(out, f'fig_cosine_nn.{ext}'), dpi=300)
    plt.close(fig)
    L += ['## (b) Backbone features, cosine similarity (L2-normalized, cache/original_*.pt)', '',
          'Nearest neighbour in the reference split for each query image. Note: the features are post-ReLU (non-negative) and 512-dimensional, so '
          'cosines are generally high; the distribution is attached to the table.', '',
          md_table(cc, '.4f'), '', 'Distribution (nearest-neighbour cosine):', '', md_table(cd, '.4f'), '']
    for hn in ('phash', 'dhash'):
        pass

    # test flags (relative to train)
    cos_t, cos_j = nn[('train', 'test')]
    ph_min, ph_j = hmin[('phash', 'train', 'test')]
    dh_min, _ = hmin[('dhash', 'train', 'test')]
    flags = pd.DataFrame(dict(path=[short(it[0]) for it in items['test']], label=qlab, cos_nn=cos_t, cos_nn_train=[short(items['train'][k][0]) for k in cos_j],
                              phash_min=ph_min, phash_nn_train=[short(items['train'][k][0]) for k in ph_j], dhash_min=dh_min))
    import hashlib
    md5 = {sp: [hashlib.md5(open(it[0], 'rb').read()).hexdigest() for it in items[sp]] for sp in ('train', 'test')}
    trset = set(md5['train'])
    flags['exact_md5_in_train'] = [h in trset for h in md5['test']]
    for name, (ht, ct, op) in DEFS.items():
        c1, c2 = flags.phash_min <= ht, flags.cos_nn >= ct
        flags[name] = (c1 | c2) if op == 'or' else (c1 & c2)
    flags.to_csv(os.path.join(out, 'test_flags.csv'), index=False)
    ft = [dict(definition=n, n_flagged=int(flags[n].sum()), frac=float(flags[n].mean()),
               flagged_drone=int(flags[n][flags.label == 1].sum()), flagged_other=int(flags[n][flags.label != 1].sum()),
               n_clean=int((~flags[n]).sum()), clean_drone=int((~flags[n])[flags.label == 1].sum()),
               clean_other=int((~flags[n])[flags.label != 1].sum())) for n in DEFS]
    ft += [dict(definition='phash<=4 only', n_flagged=int((flags.phash_min <= 4).sum()), frac=float((flags.phash_min <= 4).mean())),
           dict(definition='cos>=0.98 only', n_flagged=int((flags.cos_nn >= 0.98).sum()), frac=float((flags.cos_nn >= 0.98).mean())),
           dict(definition='phash<=4 AND cos>=0.98', n_flagged=int(((flags.phash_min <= 4) & (flags.cos_nn >= 0.98)).sum()),
                frac=float(((flags.phash_min <= 4) & (flags.cos_nn >= 0.98)).mean()))]
    ft.append(dict(definition='exact file duplicate (md5) of a train image', n_flagged=int(flags.exact_md5_in_train.sum()),
                   frac=float(flags.exact_md5_in_train.mean())))
    ft = pd.DataFrame(ft)
    ft.to_csv(os.path.join(out, 'test_flag_counts.csv'), index=False)
    L += ['## Test images with a near-duplicate (relative to TRAIN)', '',
          f'A (requested primary): pHash ≤ 4 OR cosine ≥ 0.98; B loose, C strict. D/E: hash AND cosine together (for a practical clean set, since pHash is not discriminative on this dataset).', '', md_table(ft, '.4f'), '']

    # montages
    rng = np.random.RandomState(0)
    fl = flags.index[flags[PRIMARY]].values
    top = fl[np.argsort(-cos_t[fl])][:6] if len(fl) else []
    rest = [i for i in fl if i not in set(top)]
    rnd = list(rng.choice(rest, min(6, len(rest)), replace=False)) if rest else []
    montage([(int(i), int(cos_j[i]), f'cos={cos_t[i]:.3f}, pHash d={ph_min[i] if False else int(np.sum(H["test"][0][i] != H["train"][0][cos_j[i]]))}') for i in list(top) + rnd],
            items, os.path.join(out, 'montage_cosine_flagged.png'), 'Flagged test images and their cosine nearest train neighbours (top-6 by cosine + 6 random flagged)')
    ph_idx = np.where(ph_min <= 4)[0]
    sel = list(ph_idx[np.argsort(ph_min[ph_idx])][:6])
    rest = [i for i in ph_idx if i not in set(sel)]
    sel += list(rng.choice(rest, min(6, len(rest)), replace=False)) if rest else []
    montage([(int(i), int(ph_j[i]), f'pHash d={int(ph_min[i])}, cos={float(np.dot(torch.nn.functional.normalize(F["test"]["feats"][i].float(), dim=0), torch.nn.functional.normalize(F["train"]["feats"][ph_j[i]].float(), dim=0))):.3f}') for i in sel],
            items, os.path.join(out, 'montage_phash_le4.png'), 'Test images with a train pHash neighbour at Hamming <= 4 (6 smallest distance + 6 random)')

    # (c) clean-test evaluation
    te = F['test']
    te_y = te['labels'].numpy()
    te_f = te['feats']

    def correct(model):
        return (logits_of(model, te_f).argmax(1).numpy() == te_y)

    def accs(corr, mask):
        d = {}
        for tag, m in (('full', np.ones_like(mask, bool)), ('clean', mask)):
            d[f'fcls_{tag}'] = float(corr[m & (te_y == 1)].mean())
            d[f'other_{tag}'] = float(corr[m & (te_y != 1)].mean())
        return d

    orig = head_state(model)
    rows = []
    for dn in DEFS:
        keep = ~flags[dn].values
        rows.append(dict(definition=dn, group='original', scenario='—', method='original', target='—', seed=-1, **accs(correct(model), keep)))
    nmod = 0
    for m in iter_models(a.out, 'main'):
        if m['method'] not in MAIN_METHODS:
            continue
        load_head_state(model, torch.load(m['path'], map_location=dev, weights_only=True))
        cr = correct(model)
        load_head_state(model, orig)
        for dn in DEFS:
            rows.append(dict(definition=dn, group='main', scenario=m['scenario'], method=m['method'], target=m['target'], seed=m['seed'],
                             **accs(cr, ~flags[dn].values)))
        nmod += 1
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, 'clean_eval_raw.csv'), index=False)

    # sanity check: full-test values must match the saved JSON 'final' values
    chk = []
    dd = df[(df.definition == PRIMARY) & (df.group == 'main')]
    for _, r in dd.iterrows():
        j = json.load(open(os.path.join(a.out, 'runs', 'main', r.scenario, r.method, r.target, f's{r.seed}.json')))['final']
        chk.append(max(abs(j['test_forget_class_acc'] - r.fcls_full), abs(j['test_other_classes_acc'] - r.other_full)))
    maxdiff = max(chk) if chk else float('nan')

    rows = []
    for key, d in df.groupby(['definition', 'group', 'scenario', 'method', 'target'], sort=False):
        row = dict(zip(['definition', 'group', 'scenario', 'method', 'target'], key), n=len(d))
        for k in ('fcls', 'other'):
            for tag in ('full', 'clean'):
                m, h, _ = ci(d[f'{k}_{tag}'].values); row[f'{k}_{tag}_mean'], row[f'{k}_{tag}_ci'] = m, h
            m, h, _ = ci((d[f'{k}_clean'] - d[f'{k}_full']).values); row[f'{k}_delta_mean'], row[f'{k}_delta_ci'] = m, h
        rows.append(row)
    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(out, 'clean_eval_summary.csv'), index=False)

    def fm(m, h, d=4):
        return f'{m:.{d}f}' if np.isnan(h) else f'{m:.{d}f} ± {h:.{d}f}'
    L += [f'## (c) Re-evaluation on the clean test set', '',
          f'Number of models (main, {", ".join(MAIN_METHODS)}): {nmod} + original. Full-test values were compared with the saved JSON `final`: '
          f'max absolute difference = {maxdiff:.2e} (expected at the level of CPU/GPU numerical differences). '
          '`fcls` = test drone accuracy (forgotten class), `other` = other classes. Δ = clean − full (seed-paired, mean ± 95% CI).', '']
    order = {'conservative': 0, 'balanced': 1, 'aggressive': 2, '—': -1}
    for dn in DEFS:
        s = sm[sm.definition == dn].copy()
        s['_t'] = s.target.map(order)
        s = s.sort_values(['scenario', '_t', 'method'])
        t = pd.DataFrame(dict(
            scenario=s.scenario, target=s.target, method=[STY.get(m, (m,))[0] if m != 'original' else 'Original' for m in s.method], n=s.n,
            **{'drone full': [fm(m, h) for m, h in zip(s.fcls_full_mean, s.fcls_full_ci)],
               'drone clean': [fm(m, h) for m, h in zip(s.fcls_clean_mean, s.fcls_clean_ci)],
               'drone Δ': [fm(m, h) for m, h in zip(s.fcls_delta_mean, s.fcls_delta_ci)],
               'other full': [fm(m, h) for m, h in zip(s.other_full_mean, s.other_full_ci)],
               'other clean': [fm(m, h) for m, h in zip(s.other_clean_mean, s.other_clean_ci)],
               'other Δ': [fm(m, h) for m, h in zip(s.other_delta_mean, s.other_delta_ci)]}))
        nfl = int(flags[dn].sum())
        L += [f'### Definition {dn} — {nfl} test images removed ({len(flags) - nfl} remain)', '', md_table(t), '']
    # ── extra: md5-based duplicate analysis and clean subsets F/G ──
    import hashlib
    from collections import defaultdict
    md5all = {sp: [hashlib.md5(open(it[0], 'rb').read()).hexdigest() for it in items[sp]] for sp in SPLITS}
    grp = {}
    for sp in SPLITS:
        d_ = defaultdict(list)
        for i, h_ in enumerate(md5all[sp]):
            d_[h_].append(i)
        grp[sp] = d_
    brow, cls_rows = [], []
    for ref, q in PAIRS:
        pr_ = [(qi, ri) for qi, h_ in enumerate(md5all[q]) for ri in grp[ref].get(h_, [])]
        same = sum(items[q][qi][1] == items[ref][ri][1] for qi, ri in pr_)
        brow.append(dict(kind='between', split_a=ref, split_b=q, n_pairs=len(pr_), n_b_imgs_with_dup=len({x[0] for x in pr_}),
                         n_a_imgs_with_dup=len({x[1] for x in pr_}), pairs_same_label=same, pairs_label_conflict=len(pr_) - same))
        pd.DataFrame(dict(split_a=ref, path_a=[short(items[ref][ri][0]) for _, ri in pr_], class_a=[C.CLASSES[items[ref][ri][1]] for _, ri in pr_],
                          split_b=q, path_b=[short(items[q][qi][0]) for qi, _ in pr_], class_b=[C.CLASSES[items[q][qi][1]] for qi, _ in pr_],
                          same_label=[items[q][qi][1] == items[ref][ri][1] for qi, ri in pr_])).to_csv(
            os.path.join(out, f'md5_pairs_{ref}_{q}.csv'), index=False)
        idxs = sorted({x[0] for x in pr_})
        cnt = np.bincount([items[q][i][1] for i in idxs], minlength=3)
        cls_rows.append(dict(set=f'{q} imgs with md5 dup in {ref}', **{C.CLASSES[c]: int(cnt[c]) for c in range(3)}, total=int(cnt.sum())))
        if ref == 'train' and q == 'val':
            idxs = sorted({x[1] for x in pr_})
            cnt = np.bincount([items['train'][i][1] for i in idxs], minlength=3)
            cls_rows.append(dict(set='train imgs duplicated in val', **{C.CLASSES[c]: int(cnt[c]) for c in range(3)}, total=int(cnt.sum())))
    for sp in SPLITS:
        gs = [v for v in grp[sp].values() if len(v) > 1]
        conf = sum(len({items[sp][i][1] for i in v}) > 1 for v in gs)
        brow.append(dict(kind='within', split_a=sp, split_b=sp, n_pairs=sum(len(v) * (len(v) - 1) // 2 for v in gs),
                         n_b_imgs_with_dup=sum(len(v) for v in gs), n_a_imgs_with_dup=len(gs),
                         pairs_same_label=np.nan, pairs_label_conflict=conf))
    mb = pd.DataFrame(brow)
    mb.to_csv(os.path.join(out, 'md5_counts.csv'), index=False)
    cdf = pd.DataFrame(cls_rows)
    cdf.to_csv(os.path.join(out, 'md5_class_distribution.csv'), index=False)

    exact = flags.exact_md5_in_train.values
    flags['F_md5_dup_in_train'] = exact
    flags['G_F_or_dhash==0_and_cos>=0.99'] = exact | ((flags.dhash_min <= 0) & (flags.cos_nn >= 0.99))
    flags.to_csv(os.path.join(out, 'test_flags.csv'), index=False)
    FG = ['F_md5_dup_in_train', 'G_F_or_dhash==0_and_cos>=0.99']
    rows2 = []
    for dn in FG:
        rows2.append(dict(definition=dn, group='original', scenario='—', method='original', target='—', seed=-1,
                          **accs(correct(model), ~flags[dn].values)))
    for m in iter_models(a.out, 'main'):
        if m['method'] not in MAIN_METHODS:
            continue
        load_head_state(model, torch.load(m['path'], map_location=dev, weights_only=True))
        cr = correct(model)
        load_head_state(model, orig)
        for dn in FG:
            rows2.append(dict(definition=dn, group='main', scenario=m['scenario'], method=m['method'], target=m['target'],
                              seed=m['seed'], **accs(cr, ~flags[dn].values)))
    df2 = pd.DataFrame(rows2)
    df2.to_csv(os.path.join(out, 'clean_eval_md5_raw.csv'), index=False)
    rows = []
    for key, d in df2.groupby(['definition', 'group', 'scenario', 'method', 'target'], sort=False):
        row = dict(zip(['definition', 'group', 'scenario', 'method', 'target'], key), n=len(d))
        for k in ('fcls', 'other'):
            for tag in ('full', 'clean'):
                m_, h_, _ = ci(d[f'{k}_{tag}'].values); row[f'{k}_{tag}_mean'], row[f'{k}_{tag}_ci'] = m_, h_
            m_, h_, _ = ci((d[f'{k}_clean'] - d[f'{k}_full']).values); row[f'{k}_delta_mean'], row[f'{k}_delta_ci'] = m_, h_
        rows.append(row)
    sm2 = pd.DataFrame(rows)
    sm2.to_csv(os.path.join(out, 'clean_eval_md5_summary.csv'), index=False)
    fcnt = np.bincount(flags.label[flags.F_md5_dup_in_train].values, minlength=3)
    gcnt = np.bincount(flags.label[flags[FG[1]]].values, minlength=3)
    L += ['## Additional: md5 (byte-identical file) duplicates', '',
          'md5 digest of the file bytes. `between`: pairs between split_a and split_b; `pairs_label_conflict` = number of pairs with different labels. '
          '`within`: within a split; n_a_imgs_with_dup = number of duplicate groups, n_b_imgs_with_dup = number of images in duplicate groups, '
          'pairs_label_conflict = number of duplicate groups with conflicting labels.', '', md_table(mb, '.4f'), '',
          'Class distributions (airplane/drone/helicopter):', '', md_table(cdf), '',
          f'Definition F (test ∩ train md5): {int(exact.sum())} test images removed — class distribution: '
          + ', '.join(f'{C.CLASSES[c]}={int(fcnt[c])}' for c in range(3)) + '. '
          f'Definition G (F ∪ [dHash==0 AND cos≥0.99]): {int(flags[FG[1]].sum())} images — ' + ', '.join(f'{C.CLASSES[c]}={int(gcnt[c])}' for c in range(3)) + '.', '']
    for dn in FG:
        s_ = sm2[sm2.definition == dn].copy()
        s_['_t'] = s_.target.map(order)
        s_ = s_.sort_values(['scenario', '_t', 'method'])
        t_ = pd.DataFrame(dict(
            scenario=s_.scenario, target=s_.target, method=[STY.get(m_, (m_,))[0] if m_ != 'original' else 'Original' for m_ in s_.method], n=s_.n,
            **{'drone full': [fm(m_, h_) for m_, h_ in zip(s_.fcls_full_mean, s_.fcls_full_ci)],
               'drone clean': [fm(m_, h_) for m_, h_ in zip(s_.fcls_clean_mean, s_.fcls_clean_ci)],
               'drone Δ': [fm(m_, h_) for m_, h_ in zip(s_.fcls_delta_mean, s_.fcls_delta_ci)],
               'other full': [fm(m_, h_) for m_, h_ in zip(s_.other_full_mean, s_.other_full_ci)],
               'other clean': [fm(m_, h_) for m_, h_ in zip(s_.other_clean_mean, s_.other_clean_ci)],
               'other Δ': [fm(m_, h_) for m_, h_ in zip(s_.other_delta_mean, s_.other_delta_ci)]}))
        nfl = int(flags[dn].sum())
        L += [f'### Definition {dn} — {nfl} test images removed ({len(flags) - nfl} remain)', '', md_table(t_), '']
    with open(os.path.join(out, 'neardup.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(L))
    print(f'✓ neardup  [{time.time() - t0:.0f} s]  → {out}')
    print(f'  full-test check max diff = {maxdiff:.2e}; flagged (A) = {int(flags[PRIMARY].sum())}/{len(flags)}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=C.OUT_ROOT)
    ap.add_argument('--threads', type=int, default=6)
    ap.add_argument('--skip-hash', action='store_true', help='(compatibility) the hash cache is used anyway if it exists')
    a = ap.parse_args()
    a.out = os.path.abspath(a.out)
    cmd(a)
