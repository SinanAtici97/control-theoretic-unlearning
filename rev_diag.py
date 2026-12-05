"""Loss-explosion diagnostics; does not require re-running the experiments.

  python rev_diag.py

Finds runs whose final mean loss exceeds 1e3, loads their saved head weights and compares
them with the original model: parameter magnitudes, head BN statistics, logit magnitudes,
and how many samples (and which classes) are affected. Output: <OUT_ROOT>/diag.txt
"""
import glob
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rev import config as C
from rev.data import get_cache
from rev.model_ops import head_state, load_head_state, load_original, logits_of


def main():
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    m = load_original(C.MODEL_PATH, dev)
    orig = head_state(m)
    tc = get_cache(m, 'original', 'train', dev)
    F, Y = tc['feats'].to(dev), tc['labels'].to(dev)
    out = []

    def describe(tag):
        lg = logits_of(m, F)
        mx = lg.abs().max(1).values
        big = mx > 100
        ce = torch.nn.functional.cross_entropy(lg, Y, reduction='none')
        lines = [f"== {tag}",
                 f"   max|logit|={mx.max().item():.3g}  median={mx.median().item():.3g}  "
                 f"samples(|logit|>100)={int(big.sum())}  class distribution={[int((Y[big] == c).sum()) for c in range(3)]}",
                 f"   CE: mean={ce.mean().item():.3g}  median={ce.median().item():.3g}  max={ce.max().item():.3g}"]
        ps = sorted(((n, p.detach().abs().max().item(), p.detach().norm().item())
                     for n, p in m.named_parameters() if p.requires_grad), key=lambda x: -x[1])[:5]
        lines.append("   largest parameters: " + ", ".join(f"{n} max={a:.3g} norm={b:.3g}" for n, a, b in ps))
        for n, b in m.named_buffers():
            if 'running_var' in n and not n.startswith('features'):
                lines.append(f"   {n}: min={b.min().item():.3g}  #(<1e-4)={int((b < 1e-4).sum())}")
        # Pre-BN output: does the blow-up come from the linear layer or from BN scaling?
        with torch.no_grad():
            f = torch.nn.functional.normalize(F, dim=1)
            for name, seq in [('main_classifier', m.main_classifier)] + [(f'adapters.{i}', a) for i, a in enumerate(m.adapters)]:
                z = seq[0](f); zb = seq[1](z)
                lines.append(f"   {name}: |Linear output| max={z.abs().max().item():.3g}  |BN output| max={zb.abs().max().item():.3g}")
        return lines

    out += describe('ORIGINAL MODEL')
    for p in sorted(glob.glob(os.path.join(C.OUT_ROOT, 'runs', '**', '*.json'), recursive=True)):
        r = json.load(open(p))
        fins = [r['final']] if 'final' in r else [s['final'] for s in r.get('selected', {}).values()]
        if not any(max(f.get('forget_loss_mean', 0), f.get('retain_loss_mean', 0)) > 1e3 for f in fins):
            continue
        rel = os.path.relpath(p, os.path.join(C.OUT_ROOT, 'runs'))[:-5]
        mp = os.path.join(C.OUT_ROOT, 'models', rel + '.pt')
        if not os.path.exists(mp) or r.get('group') in ('baselines', 'retrain'):
            out.append(f"== {rel}: model file missing/skipped"); continue
        load_head_state(m, torch.load(mp, map_location=dev, weights_only=True))
        out += describe(rel)
        load_head_state(m, orig)
    txt = "\n".join(out)
    print(txt)
    with open(os.path.join(C.OUT_ROOT, 'diag.txt'), 'w', encoding='utf-8') as f:
        f.write(txt)


if __name__ == '__main__':
    import argparse
    argparse.ArgumentParser(description=__doc__.strip().splitlines()[0]).parse_args()
    main()
