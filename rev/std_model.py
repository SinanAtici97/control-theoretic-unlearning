"""Standard ResNet-18 without adapters: torchvision backbone plus a single linear classifier (Section 4.8).

Training starts from ImageNet weights; stem through layer3 are frozen (eval mode), and
layer4 and fc are fine-tuned on the full training data (including the forgotten class).

Unlearning scopes (attached through the rev_* hooks used by model_ops):
  'fc' : only fc is updated. Cache = pooled 512-d layer4 features for all images.
  'l4' : layer4 and fc are updated (the representation changes). Cache = layer3 output
         (256x14x14, fp16) for the monitoring and Fisher subsets only; reporting uses a
         full image pass.
Forget operator: the forget-class row of fc (plus layer4 in the 'l4' scope).
Retain operator: all of fc (plus layer4 in the 'l4' scope).
"""
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import models

from . import config as C
from .data import EVAL_TF, TRAIN_TF, ImageList, list_split


def build_std(device, pretrained=True):
    w = models.ResNet18_Weights.DEFAULT if (pretrained and not os.environ.get('REV_NO_PRETRAINED')) else None
    m = models.resnet18(weights=w)
    m.fc = nn.Linear(512, 3)
    return m.to(device)


def trunk(m, x):
    x = m.maxpool(m.relu(m.bn1(m.conv1(x))))
    return m.layer3(m.layer2(m.layer1(x)))


def train_std(device, seed=0, epochs=6, bs=32, verbose=True):
    """Fine-tune layer4 and fc on all training data and return the model with the best validation accuracy."""
    torch.manual_seed(seed); np.random.seed(seed)
    m = build_std(device)
    for n, p in m.named_parameters():
        p.requires_grad = n.startswith(('layer4.', 'fc.'))
    tr = DataLoader(ImageList(list_split('train'), TRAIN_TF), batch_size=bs, shuffle=True,
                    num_workers=C.NUM_WORKERS, persistent_workers=C.NUM_WORKERS > 0,
                    generator=torch.Generator().manual_seed(seed))
    va = DataLoader(ImageList(list_split('val'), EVAL_TF), batch_size=128, num_workers=C.NUM_WORKERS)
    opt = optim.AdamW([{'params': m.layer4.parameters(), 'lr': 1e-4},
                       {'params': m.fc.parameters(), 'lr': 1e-3}], weight_decay=1e-4)
    sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    ce = nn.CrossEntropyLoss()
    best, best_state, log = -1, None, []
    t0 = time.time()
    for ep in range(epochs):
        m.train()
        for mod in (m.conv1, m.bn1, m.layer1, m.layer2, m.layer3):
            mod.eval()                                   # frozen trunk: BN statistics fixed
        for x, y, _ in tr:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = ce(m(x), y)
            loss.backward()
            opt.step()
        sch.step()
        m.eval()
        c = n = 0
        with torch.no_grad():
            for x, y, _ in va:
                c += (m(x.to(device)).argmax(1).cpu() == y).sum().item(); n += len(y)
        log.append(dict(epoch=ep + 1, val_acc=c / n))
        if verbose:
            print(f'    [std] epoch {ep + 1}/{epochs} val_acc={c / n:.4f}')
        if c / n > best:
            best, best_state = c / n, {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
    m.load_state_dict(best_state); m.eval()
    return m, dict(best_val=best, log=log, wall_sec=time.time() - t0)


class SparseFeats:
    """Cache for a subset of global indices, with the same interface as ctx.feats() (tensor[idx])."""

    def __init__(self, idx, data):
        self.map = {int(i): k for k, i in enumerate(idx)}
        self.data = data

    def __getitem__(self, idx):
        rows = torch.tensor([self.map[int(i)] for i in idx])
        return self.data[rows]


def attach_scope(m, scope, device, train_items, test_items):
    """Attach the rev_* hooks to the model. scope is 'fc' or 'l4'."""
    for n, p in m.named_parameters():
        p.requires_grad = n.startswith('fc.') or (scope == 'l4' and n.startswith('layer4.'))
    m.rev_prefixes = ('fc.',) if scope == 'fc' else ('layer4.', 'fc.')
    m.rev_set_update_mode = lambda: m.eval()             # all BN layers in eval; ResNet has no dropout

    if scope == 'fc':
        @torch.no_grad()
        def bb(x):
            m.eval()
            return torch.flatten(m.avgpool(m.layer4(trunk(m, x))), 1)
        m.rev_backbone = bb
        m.rev_head = lambda f: m.fc(f)
    else:
        @torch.no_grad()
        def bb(x):
            m.eval()
            return trunk(m, x)
        m.rev_backbone = bb
        m.rev_head = lambda z: m.fc(torch.flatten(m.avgpool(m.layer4(z.float())), 1))
        m.rev_chunk = 256

        @torch.no_grad()
        def full_logits():
            out = []
            for items in (train_items, test_items):
                dl = DataLoader(ImageList(items, EVAL_TF), batch_size=128, num_workers=C.NUM_WORKERS)
                lg = []
                m.eval()
                for x, _, _ in dl:
                    lg.append(m(x.to(device)))
                out.append(torch.cat(lg))
            return out[0], out[1]
        m.rev_full_logits = full_logits

    def groups(fcls):
        fc = list(m.fc.parameters())
        l4 = list(m.layer4.parameters()) if scope == 'l4' else []
        # forget operator: layer4 + fc (forget row); retain operator: layer4 + all of fc
        return {'forget_adapter': l4, 'logit': fc, 'shared': l4, 'retain_adapters': fc, 'head_bn': []}
    m.rev_groups = groups
    return m


@torch.no_grad()
def make_cache(m, scope, items, idx, device, bs=128):
    """Build the feature cache: 512-d features for scope 'fc'; layer3 outputs (fp16) for scope 'l4'."""
    sel = [items[i] for i in idx]
    dl = DataLoader(ImageList(sel, EVAL_TF), batch_size=bs, shuffle=False, num_workers=C.NUM_WORKERS)
    out = []
    for x, _, _ in dl:
        f = m.rev_backbone(x.to(device))
        out.append((f.half() if scope == 'l4' else f).cpu())
    return torch.cat(out)
