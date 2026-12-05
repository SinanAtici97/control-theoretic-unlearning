"""Baseline unlearning methods, evaluated with the same protocol as the controllers.

All iterative baselines update all head parameters with SGD (momentum 0.9) and gradient
clipping at 2.0, with a frozen eval-mode backbone and the same batch sources. For each
learning rate, a checkpoint is stored every `ckpt_every` iterations; checkpoint selection
is target-based and uses the monitoring split only (the same information the controllers
see). Reporting uses the report split and the test set.

  finetune      : CE(D_r)
  grad_ascent   : -CE(D_f)                                   (NegGrad)
  neggrad_plus  : 0.5*CE(D_r) - 0.5*CE(D_f)                  (Kurmanji et al., 2023)
  random_label  : CE(D_f, random wrong label) + CE(D_r)
  salun         : random_label restricted to the top 50% of the |grad L_f| saliency mask (Fan et al., 2024)
  ssd           : one-shot Selective Synaptic Dampening over an (alpha, lambda) grid (Foster et al., 2024)
  retrain       : training from scratch on D_r only, following the original training procedure
"""
import copy
import os
import time
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from . import config as C
from .data import EVAL_TF, TRAIN_TF, ImageList, get_cache, list_split
from .model_ops import (build_model, fisher_diag, full_state, head_forward, head_state,
                        logits_of, monitor, safe_step, set_update_mode, trainable_params)

ITERATIVE = ('finetune', 'grad_ascent', 'neggrad_plus', 'random_label', 'salun')
LR_GRID = {
    'finetune':     [3e-4, 1e-3, 3e-3],
    'grad_ascent':  [1e-4, 5e-4, 2e-3],
    'neggrad_plus': [3e-4, 1e-3, 3e-3],
    'random_label': [3e-4, 1e-3, 3e-3],
    'salun':        [3e-4, 1e-3, 3e-3],
}
SSD_ALPHAS = [1, 2, 5, 10, 50]
SSD_LAMBDAS = [1.0, 0.3, 0.1, 0.01]   # lambda < 1 gives stronger dampening


def _wrong_labels(y, n_classes=3, gen=None):
    r = torch.randint(1, n_classes, y.shape, device=y.device, generator=gen)
    return (y + r) % n_classes


def salun_mask(model, ctx, ratio=0.5) -> List[torch.Tensor]:
    params = trainable_params(model)
    ff, fy = ctx.feats('forget')
    model.eval()
    model.zero_grad(set_to_none=True)
    ce = nn.CrossEntropyLoss(reduction='sum')
    acc = [torch.zeros_like(p) for p in params]
    for i in range(0, len(ff), 256):
        g = torch.autograd.grad(ce(head_forward(model, ff[i:i + 256]), fy[i:i + 256]), params, allow_unused=True)
        for a, gi in zip(acc, g):
            if gi is not None:
                a += gi
    flat = torch.cat([a.abs().flatten() for a in acc])
    thr = torch.quantile(flat.float().cpu(), 1 - ratio).item()
    return [(a.abs() >= thr).float() for a in acc]


def run_iterative(model, ctx, kind: str, lr: float, iters: int, ckpt_every: int, seed: int) -> List[Dict]:
    params = trainable_params(model)
    opt = optim.SGD(params, lr=lr, momentum=0.9)
    ce = nn.CrossEntropyLoss()
    gen = torch.Generator(device=ctx.device).manual_seed(seed)
    mask = salun_mask(model, ctx) if kind == 'salun' else None
    ckpts = []
    a_f, a_r = monitor(model, ctx)
    ckpts.append(dict(iter=0, a_f=a_f, a_r=a_r, state=head_state(model)))
    for k in range(1, iters + 1):
        set_update_mode(model)
        opt.zero_grad(set_to_none=True)
        if kind == 'finetune':
            x, y = ctx.retain_src.next(); loss = ce(head_forward(model, x), y)
        elif kind == 'grad_ascent':
            x, y = ctx.forget_src.next(); loss = -ce(head_forward(model, x), y)
        elif kind == 'neggrad_plus':
            xf, yf = ctx.forget_src.next(); xr, yr = ctx.retain_src.next()
            loss = 0.5 * ce(head_forward(model, xr), yr) - 0.5 * ce(head_forward(model, xf), yf)
        elif kind in ('random_label', 'salun'):
            xf, yf = ctx.forget_src.next(); xr, yr = ctx.retain_src.next()
            loss = ce(head_forward(model, xf), _wrong_labels(yf, gen=gen)) + ce(head_forward(model, xr), yr)
        else:
            raise ValueError(kind)
        loss.backward()
        if mask is not None:
            for p, m in zip(params, mask):
                if p.grad is not None:
                    p.grad.mul_(m)
        safe_step(opt, params, 2.0)
        if k % ckpt_every == 0 or k == iters:
            a_f, a_r = monitor(model, ctx)
            ckpts.append(dict(iter=k, a_f=a_f, a_r=a_r, state=head_state(model)))
    return ckpts


def run_ssd(model, ctx, alphas=SSD_ALPHAS, lambdas=SSD_LAMBDAS, batch: int = 16) -> List[Dict]:
    """Selective Synaptic Dampening over an (alpha, lambda) grid.

    Parameters with I_f > alpha*I_D are scaled by min(lambda*I_D/I_f, 1), where I_D and I_f
    are Fisher diagonals on the full training set and the forget set. Importances use small
    batches (16) because averaging over large batches cancels gradients and distorts I_D/I_f.
    """
    params = trainable_params(model)
    af_, ay_ = ctx.train_cache['feats'].to(ctx.device), ctx.train_cache['labels'].to(ctx.device)
    ff, fy = ctx.feats('forget')
    I_D = fisher_diag(model, af_, ay_, params, batch=batch)
    I_f = fisher_diag(model, ff, fy, params, batch=batch)
    base = head_state(model)
    n_tot = sum(p.numel() for p in params)
    ckpts = []
    for a in alphas:
        for lam in lambdas:
            model.load_state_dict(base, strict=False)
            n_sel, damp = 0, []
            with torch.no_grad():
                for p, d, f in zip(params, I_D, I_f):
                    sel = f > a * d
                    beta = torch.clamp(lam * d / (f + 1e-12), max=1.0)
                    p.mul_(torch.where(sel, beta, torch.ones_like(p)))
                    n_sel += int(sel.sum())
                    if sel.any():
                        damp.append(beta[sel].flatten())
            a_f, a_r = monitor(model, ctx)
            mean_beta = float(torch.cat(damp).mean()) if damp else 1.0
            ckpts.append(dict(iter=a, lam=lam, a_f=a_f, a_r=a_r, state=head_state(model),
                              selected_frac=n_sel / n_tot, mean_beta=mean_beta))
    model.load_state_dict(base, strict=False)
    return ckpts


# ─────────────────────────────────────────────────────────────
# Retrain from scratch (gold standard)
# ─────────────────────────────────────────────────────────────

def _orth_loss(model):
    w = torch.stack([a[-1].weight.squeeze(0) for a in model.adapters])
    return torch.norm(w @ w.t() - torch.eye(w.size(0), device=w.device))


def retrain(ctx, seed: int, epochs: int = 8, lr: float = 5e-4, warmup: int = 3,
            batch_size: int = 16, verbose=True):
    """Repeat the original training procedure on D_r only, starting from an ImageNet backbone.

    Settings: batch size 16, lr 5e-4, 8 epochs, warmup 3, AdamW (weight decay 1e-2),
    gradient clipping 0.5, orthogonality weight 1e-4. Backbone BN statistics are updated
    on D_r only (model.train()), as in the original training.

    The warmup factor is epoch/warmup, so the learning rate is 0 in the first epoch (only
    BN statistics change). The contrastive loss is omitted because it yields no gradient
    for the trainable parameters. The model with the best validation accuracy is kept
    (retain classes only in the class-level scenario).
    """
    dev = ctx.device
    torch.manual_seed(seed); np.random.seed(seed)
    model = build_model(dev, pretrained_backbone=True)
    items = ctx.train_items
    tr = DataLoader(ImageList([items[i] for i in ctx.split['retain']], TRAIN_TF), batch_size=batch_size,
                    shuffle=True, num_workers=C.NUM_WORKERS, persistent_workers=C.NUM_WORKERS > 0,
                    generator=torch.Generator().manual_seed(seed))
    val_items = list_split('val')
    if ctx.split['forget_ratio'] >= 1.0:
        val_items = [it for it in val_items if it[1] != ctx.fcls]
    va = DataLoader(ImageList(val_items, EVAL_TF), batch_size=64, shuffle=False, num_workers=C.NUM_WORKERS)
    opt = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sch = optim.lr_scheduler.LambdaLR(opt, lambda e: e / max(1, warmup) if e < warmup else 0.5 ** (e // 10))
    ce = nn.CrossEntropyLoss()
    best, best_state, log = -1, None, []
    t0 = time.time()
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
        c = n = 0
        with torch.no_grad():
            for x, y, _ in va:
                c += (model(x.to(dev)).argmax(1).cpu() == y).sum().item(); n += len(y)
        va_acc = c / n
        log.append(dict(epoch=ep + 1, val_acc=va_acc, lr=opt.param_groups[0]['lr']))
        if verbose:
            print(f"    [retrain] epoch {ep + 1}/{epochs} val_acc={va_acc:.4f}")
        if va_acc > best:
            best, best_state = va_acc, full_state(model)
    model.load_state_dict(best_state)
    model.eval()
    return model, dict(epochs_log=log, best_val=best, wall_sec=time.time() - t0)
