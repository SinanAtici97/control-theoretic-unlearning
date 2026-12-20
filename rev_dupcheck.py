"""
rev_dupcheck.py — Train-val byte-identical duplicates vs checkpoint selection (added during the third review round).

  python rev_dupcheck.py                 # full run -> rev_results/r4dup/dupcheck.{json,md}
  python rev_dupcheck.py --dry           # seed 42, 1 epoch, writes to r4dup/dry/

Part A: original best (ep6) / final (ep8) checkpoints, val acc with/without the duplicate val images.
Part B: class-level retrain references (mirrors rev.baselines.retrain), per-epoch val acc with/without
        duplicates; if selection differs, fidelity (agree_forget) of existing unlearned models vs both refs.
"""
import argparse
import glob
import json
import os
import shutil
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rev import config as C
from rev.baselines import _orth_loss
from rev.data import EVAL_TF, TRAIN_TF, Context, ImageList, get_cache, list_split
from rev.model_ops import build_model, full_state, head_state, load_head_state, load_original, logits_of

ROOT = os.path.dirname(os.path.abspath(__file__))
PAIRS = os.path.join(C.OUT_ROOT, 'r2', 'neardup', 'md5_pairs_train_val.csv')


def rel(p):
    return os.path.relpath(p, C.DATA_ROOT).replace('\\', '/')


@torch.no_grad()
def predict(model, items, dev):
    model.eval()
    dl = DataLoader(ImageList(items, EVAL_TF), batch_size=64, shuffle=False, num_workers=C.NUM_WORKERS)
    out = []
    for x, _, _ in dl:
        out.append(model(x.to(dev)).argmax(1).cpu())
    return torch.cat(out)


def acc_pair(pred, y, dupmask):
    keep = ~dupmask
    return dict(acc_full=float((pred == y).float().mean()), n_full=len(y),
                acc_nodup=float((pred[keep] == y[keep]).float().mean()), n_nodup=int(keep.sum()),
                dup_correct=int(((pred == y) & dupmask).sum()), dup_wrong=int(((pred != y) & dupmask).sum()))


def part_a(dev, dupset, val_items):
    y = torch.tensor([l for _, l in val_items])
    dm = torch.tensor([rel(p) in dupset for p, _ in val_items])
    res = {}
    for name, path in [('epoch6_best', 'saved_models/disentangled_model_best.pth'),
                       ('epoch8_final', 'saved_models/disentangled_model.pth')]:
        m = load_original(os.path.join(ROOT, path), dev)
        res[name] = acc_pair(predict(m, val_items, dev), y, dm)
        res[name]['n_dup_val_images'] = int(dm.sum())
        del m
    tm = json.load(open(os.path.join(ROOT, 'saved_models', 'training_metrics.json')))
    res['training_metrics_raw'] = tm
    return res


def part_b_seed(seed, dev, dupset, model0, tc, items, epochs, tmp):
    ctx = Context(model0, 'class', seed, dev, mode='features', train_cache=tc, train_items=items)
    # --- mirrors rev.baselines.retrain() ---
    torch.manual_seed(seed); np.random.seed(seed)
    model = build_model(dev, pretrained_backbone=True)
    tr = DataLoader(ImageList([items[i] for i in ctx.split['retain']], TRAIN_TF), batch_size=16, shuffle=True,
                    num_workers=C.NUM_WORKERS, persistent_workers=C.NUM_WORKERS > 0,
                    generator=torch.Generator().manual_seed(seed))
    val_items = list_split('val')
    if ctx.split['forget_ratio'] >= 1.0:
        val_items = [it for it in val_items if it[1] != ctx.fcls]
    va = DataLoader(ImageList(val_items, EVAL_TF), batch_size=64, shuffle=False, num_workers=C.NUM_WORKERS)
    dm = np.array([rel(p) in dupset for p, _ in val_items])
    yv = np.array([l for _, l in val_items])
    opt = optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)
    warmup = 3
    sch = optim.lr_scheduler.LambdaLR(opt, lambda e: e / max(1, warmup) if e < warmup else 0.5 ** (e // 10))
    ce = nn.CrossEntropyLoss()
    log = []
    for ep in range(epochs):
        model.train()
        for x, y, _ in tr:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad(set_to_none=True)
            loss = ce(model(x), y) + 1e-4 * _orth_loss(model)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            opt.step()
        sch.step()
        model.eval()
        preds = []
        with torch.no_grad():
            for x, _, _ in va:
                preds.append(model(x.to(dev)).argmax(1).cpu())
        pr = torch.cat(preds).numpy()
        ok = pr == yv
        e = dict(epoch=ep + 1, val_acc_full=float(ok.mean()), val_acc_nodup=float(ok[~dm].mean()),
                 dup_wrong=int((~ok & dm).sum()), n_full=len(yv), n_nodup=int((~dm).sum()))
        log.append(e)
        torch.save(full_state(model), os.path.join(tmp, f's{seed}_e{ep + 1}.pt'))
        print(f'  seed {seed} ep {ep + 1}: full={e["val_acc_full"]:.4f} nodup={e["val_acc_nodup"]:.4f}', flush=True)
    sel_full = int(np.argmax([l['val_acc_full'] for l in log])) + 1      # first max, as in retrain()
    sel_nodup = int(np.argmax([l['val_acc_nodup'] for l in log])) + 1
    orig_log = None
    p = os.path.join(C.OUT_ROOT, 'runs', 'retrain', 'class', 'retrain', 'none', f's{seed}.json')
    if os.path.exists(p):
        orig_log = json.load(open(p))['epochs_log']
    r = dict(seed=seed, rerun=log, selected_with_dups=sel_full, selected_without_dups=sel_nodup,
             differ=sel_full != sel_nodup, original_logged_epochs=orig_log,
             original_logged_selected=(int(np.argmax([l['val_acc'] for l in orig_log])) + 1) if orig_log else None)
    del model, tr, va
    return r, ctx


def forget_preds_ref(state, ctx, items, dev):
    m = build_model(dev)
    m.load_state_dict(state)
    fitems = [items[i] for i in ctx.split['forget']]
    p = predict(m, fitems, dev)
    del m
    return p


def fidelity(seed, r, ctx, items, dev, model0, tc, tmp):
    sels = {'with_dups': r['selected_with_dups'], 'without_dups': r['selected_without_dups']}
    refs = {k: forget_preds_ref(torch.load(os.path.join(tmp, f's{seed}_e{e}.pt'), map_location='cpu'), ctx, items, dev)
            for k, e in sels.items()}
    op = os.path.join(C.OUT_ROOT, 'models', 'retrain', 'class', 'retrain', 'none', f's{seed}.pt')
    if os.path.exists(op):
        refs['original_saved'] = forget_preds_ref(torch.load(op, map_location='cpu', weights_only=True), ctx, items, dev)
    files = sorted(glob.glob(os.path.join(C.OUT_ROOT, 'models', 'sweep', 'class', 'signed_p_c', '*', f's{seed}.pt'))) + \
        sorted(glob.glob(os.path.join(C.OUT_ROOT, 'models', 'r3fid', 'class', '*', '*', f's{seed}.pt')))
    orig_head = head_state(model0)
    fi = torch.tensor(ctx.split['forget'])
    feats = tc['feats'][fi].to(dev)
    rows = []
    for f in files:
        load_head_state(model0, torch.load(f, map_location=dev, weights_only=True))
        pu = logits_of(model0, feats).argmax(1).cpu()
        row = dict(model=os.path.relpath(f, os.path.join(C.OUT_ROOT, 'models')).replace('\\', '/'))
        for k, pr in refs.items():
            row[f'agree_{k}'] = float((pu == pr).float().mean())
        row['abs_change'] = abs(row['agree_with_dups'] - row['agree_without_dups'])
        rows.append(row)
        load_head_state(model0, orig_head)
    return dict(selected_epochs=sels, n_models=len(rows), models=rows,
                mean_abs_change=float(np.mean([x['abs_change'] for x in rows])) if rows else None,
                max_abs_change=float(np.max([x['abs_change'] for x in rows])) if rows else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry', action='store_true')
    ap.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44, 45, 46])
    a = ap.parse_args()
    out = os.path.join(C.OUT_ROOT, 'r4dup', 'dry' if a.dry else '')
    tmp = os.path.join(C.OUT_ROOT, 'r4dup', 'tmp')
    os.makedirs(out, exist_ok=True); os.makedirs(tmp, exist_ok=True)
    seeds, epochs = ([42], 1) if a.dry else (a.seeds, 8)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    df = pd.read_csv(PAIRS)
    dupset = set(df['path_b'].str.replace('\\', '/'))
    val_items = list_split('val')
    present = {rel(p) for p, _ in val_items}
    print(f'dup pairs {len(df)}, unique val images {len(dupset)}, matched in val list {len(dupset & present)}')
    assert dupset <= present, 'some duplicate paths not found in val list'

    R = dict(n_pairs=len(df), n_dup_val_images=len(dupset))
    R['part_a'] = part_a(dev, dupset, val_items)
    A = R['part_a']
    print('Part A:', {k: v for k, v in A.items() if k.startswith('epoch')})

    model0 = load_original(C.MODEL_PATH, dev)
    items = list_split('train')
    tc = get_cache(model0, 'original', 'train', dev)
    R['part_b'] = {}
    for seed in seeds:
        t0 = time.time()
        r, ctx = part_b_seed(seed, dev, dupset, model0, tc, items, epochs, tmp)
        r['wall_sec'] = time.time() - t0
        if r['differ'] and not a.dry:
            r['fidelity'] = fidelity(seed, r, ctx, items, dev, model0, tc, tmp)
        R['part_b'][str(seed)] = r
        ctx.close()
        json.dump(R, open(os.path.join(out, 'dupcheck.json'), 'w'), indent=1)
        print(f'seed {seed}: sel with={r["selected_with_dups"]} without={r["selected_without_dups"]} '
              f'differ={r["differ"]} ({r["wall_sec"]:.0f}s)', flush=True)
    write_md(R, out, a.dry)
    shutil.rmtree(tmp, ignore_errors=True)
    print('done ->', out)


def write_md(R, out, dry):
    A = R['part_a']
    tm = A['training_metrics_raw']
    L = ['# Train-validation duplicate impact on checkpoint selection', '',
         f'{R["n_pairs"]} byte-identical train-val pairs, {R["n_dup_val_images"]} unique validation images.', '',
         '## Part A: original model', '',
         '| checkpoint | val acc (full) | val acc (no dups) | n full / n no-dup | dup images misclassified |',
         '|---|---|---|---|---|']
    for k in ('epoch6_best', 'epoch8_final'):
        v = A[k]
        L.append(f'| {k} | {v["acc_full"]:.4f} | {v["acc_nodup"]:.4f} | {v["n_full"]} / {v["n_nodup"]} | '
                 f'{v["dup_wrong"]} of {v["n_dup_val_images"]} |')
    b, f_ = A['epoch6_best'], A['epoch8_final']
    L += ['', f'Epoch 6 selected over epoch 8 without duplicates: **{b["acc_nodup"] > f_["acc_nodup"]}** '
          f'(margin full {b["acc_full"] - f_["acc_full"]:+.4f}, no-dup {b["acc_nodup"] - f_["acc_nodup"]:+.4f}).', '',
          'Logged training metrics (unsaved epochs): ```' + json.dumps(tm)[:1500] + '```', '']
    L += ['## Part B: retrained references (class scenario)', '']
    for s, r in R['part_b'].items():
        L += [f'### Seed {s}: selected with dups = epoch {r["selected_with_dups"]}, without = epoch '
              f'{r["selected_without_dups"]} (differ: {r["differ"]}); original logged selection: '
              f'{r["original_logged_selected"]}', '',
              '| epoch | rerun full | rerun no-dup | dup wrong | original logged |', '|---|---|---|---|---|']
        ol = {l['epoch']: l['val_acc'] for l in (r['original_logged_epochs'] or [])}
        for e in r['rerun']:
            L.append(f'| {e["epoch"]} | {e["val_acc_full"]:.4f} | {e["val_acc_nodup"]:.4f} | {e["dup_wrong"]} | '
                     f'{ol.get(e["epoch"], float("nan")):.4f} |')
        fd = r.get('fidelity')
        if fd:
            L += ['', f'Fidelity (agree_forget) over {fd["n_models"]} unlearned models: mean |change| = '
                  f'{fd["mean_abs_change"]:.5f}, max = {fd["max_abs_change"]:.5f}']
        L.append('')
    diff = [s for s, r in R['part_b'].items() if r['differ']]
    L += ['## Conclusion', '',
          f'Part A: selection of epoch 6 {"unchanged" if b["acc_nodup"] > f_["acc_nodup"] else "CHANGED"} '
          f'when duplicates are removed. Part B: selected epoch differs for seeds {diff or "none"}.', '']
    open(os.path.join(out, 'dupcheck.md'), 'w', encoding='utf-8').write('\n'.join(L))


if __name__ == '__main__':
    main()
