"""Model loading, train/eval mode handling, head forward, evaluation and Fisher masks.

The frozen ResNet-18 backbone is always kept in eval mode and its features are computed
under no_grad, so BatchNorm running statistics never change (requires_grad=False alone
does not prevent this). Unlearning therefore updates only the classification head
(231,683 parameters).
"""
import contextlib
import copy
import os
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import model_and_utils as MU

HEAD_PREFIXES = ('main_classifier.', 'adapters.')


# ─────────────────────────────────────────────────────────────
# Loading
# ─────────────────────────────────────────────────────────────

@contextlib.contextmanager
def _no_download():
    """Avoid downloading ImageNet weights when a checkpoint will be loaded."""
    orig = MU.models.resnet18
    MU.models.resnet18 = lambda *a, **k: orig(weights=None)
    try:
        yield
    finally:
        MU.models.resnet18 = orig


def build_model(device, pretrained_backbone: bool = False) -> nn.Module:
    if pretrained_backbone and not os.environ.get('REV_NO_PRETRAINED'):
        m = MU.AerialVehicleCNNDisentangled(num_classes=3)
    else:
        with _no_download():
            m = MU.AerialVehicleCNNDisentangled(num_classes=3)
    return m.to(device)


def load_original(path: str, device) -> nn.Module:
    m = build_model(device)
    ck = torch.load(path, map_location=device, weights_only=False)
    state = ck['model_state_dict'] if isinstance(ck, dict) and 'model_state_dict' in ck else ck
    m.load_state_dict(state)
    m.eval()
    return m


def head_state(model) -> Dict[str, torch.Tensor]:
    pref = getattr(model, 'rev_prefixes', HEAD_PREFIXES)
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            if k.startswith(pref)}


def load_head_state(model, hs: Dict[str, torch.Tensor]):
    model.load_state_dict(hs, strict=False)


def full_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


# ─────────────────────────────────────────────────────────────
# Modes and forward
# ─────────────────────────────────────────────────────────────

def set_update_mode(model, freeze_head_bn: bool = True):
    """Set the mode for update steps: frozen backbone in eval, dropout active in the head.

    With freeze_head_bn=True the head BatchNorm1d layers also stay in eval mode, because
    single-class forget batches would distort the forward pass and shift running statistics.
    """
    if hasattr(model, 'rev_set_update_mode'):
        model.rev_set_update_mode()
        return
    model.train()
    model.features.eval()
    if freeze_head_bn:
        for name, m in model.named_modules():
            if name.startswith(('main_classifier', 'adapters')) and isinstance(m, nn.BatchNorm1d):
                m.eval()


@torch.no_grad()
def backbone_features(model, imgs) -> torch.Tensor:
    if hasattr(model, 'rev_backbone'):
        return model.rev_backbone(imgs)
    was = model.features.training
    model.features.eval()
    f = torch.flatten(model.features(imgs), 1)
    model.features.train(was)
    return f


def head_forward(model, feats: torch.Tensor) -> torch.Tensor:
    """Head computation identical to model.forward, starting from backbone features."""
    if hasattr(model, 'rev_head'):
        return model.rev_head(feats)
    f = F.normalize(feats, dim=1)
    main = model.main_classifier(f)
    ad = torch.cat([a(f) for a in model.adapters], dim=1)   # [B, C]
    return main + 0.1 * ad


# ─────────────────────────────────────────────────────────────
# Parameter groups
# ─────────────────────────────────────────────────────────────

def param_groups(model, fcls: int) -> Dict[str, List[nn.Parameter]]:
    if hasattr(model, 'rev_groups'):
        return model.rev_groups(fcls)
    g = {'forget_adapter': [], 'logit': [], 'shared': [], 'retain_adapters': [], 'head_bn': []}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith(f'adapters.{fcls}.'):
            g['forget_adapter'].append(p)
        elif n.startswith('adapters.'):
            g['retain_adapters'].append(p)
        elif n.startswith('main_classifier.4.'):
            g['logit'].append(p)
        elif n.startswith('main_classifier.0.'):
            g['shared'].append(p)
        elif n.startswith('main_classifier.1.'):
            g['head_bn'].append(p)
    return g


def safe_step(opt, params, max_norm: float) -> bool:
    """Clip gradients and step; skip the step if the gradient norm is not finite. Returns True if stepped."""
    norm = torch.nn.utils.clip_grad_norm_(params, max_norm)
    if not torch.isfinite(norm):
        for p in params:
            p.grad = None
        return False
    opt.step()
    return True


def params_finite(model) -> bool:
    return all(torch.isfinite(p).all() for p in model.parameters() if p.requires_grad)


def trainable_params(model) -> List[nn.Parameter]:
    return [p for p in model.parameters() if p.requires_grad]


# ─────────────────────────────────────────────────────────────
# Evaluation (on cached features, eval mode)
# ─────────────────────────────────────────────────────────────

@torch.no_grad()
def logits_of(model, feats, chunk: int = 4096) -> torch.Tensor:
    chunk = getattr(model, 'rev_chunk', chunk)
    was = model.training
    model.eval()
    out = torch.cat([head_forward(model, feats[i:i + chunk]) for i in range(0, len(feats), chunk)])
    model.train(was)
    return out


def acc(logits, labels) -> float:
    return float((logits.argmax(1) == labels).float().mean()) if len(labels) else float('nan')


def per_class_acc(logits, labels, n_classes=3) -> List[float]:
    pred = logits.argmax(1)
    out = []
    for c in range(n_classes):
        m = labels == c
        out.append(float((pred[m] == c).float().mean()) if m.any() else float('nan'))
    return out


def auc_score(pos: np.ndarray, neg: np.ndarray) -> float:
    """Mann-Whitney AUC, P(score_pos > score_neg), without a scikit-learn dependency."""
    from scipy.stats import rankdata
    s = np.concatenate([pos, neg])
    r = rankdata(s)
    n1, n0 = len(pos), len(neg)
    if n1 == 0 or n0 == 0:
        return float('nan')
    return float((r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


@torch.no_grad()
def monitor(model, ctx) -> Tuple[float, float]:
    """Controller feedback (forget acc, retain acc), computed on the monitoring split only."""
    if not hasattr(ctx, '_mon'):
        ctx._mon = (ctx.feats('monitor_forget'), ctx.feats('monitor_retain'))
    (ff, fy), (rf, ry) = ctx._mon
    return acc(logits_of(model, ff), fy), acc(logits_of(model, rf), ry)


@torch.no_grad()
def report(model, ctx, train_cache=None, test_cache=None) -> Dict:
    """Compute reported metrics; train_cache/test_cache override the context caches (e.g. retrained model with its own backbone)."""
    tc = train_cache or ctx.train_cache
    te = test_cache or ctx.test_cache
    dev = ctx.device
    s = ctx.split
    fcls = ctx.fcls

    if hasattr(model, 'rev_full_logits'):          # no feature cache: full image pass
        tr_logits, te_logits = model.rev_full_logits()
    else:
        tr_logits = logits_of(model, tc['feats'].to(dev))
        te_logits = logits_of(model, te['feats'].to(dev))
    tr_y = tc['labels'].to(dev)
    te_y = te['labels'].to(dev)

    def sub(key):
        i = torch.tensor(s[key], device=dev)
        return tr_logits[i], tr_y[i]

    out = {}
    for key in ('forget', 'retain', 'report_forget', 'report_retain', 'monitor_forget', 'monitor_retain'):
        lg, y = sub(key)
        out[f'{key}_acc'] = acc(lg, y)
    lg, y = sub('retain')
    out['retain_per_class'] = per_class_acc(lg, y)
    out['test_acc'] = acc(te_logits, te_y)
    out['test_per_class'] = per_class_acc(te_logits, te_y)
    m_f = te_y == fcls
    out['test_forget_class_acc'] = acc(te_logits[m_f], te_y[m_f])
    out['test_other_classes_acc'] = acc(te_logits[~m_f], te_y[~m_f])

    # Loss-based MIA: members = forget set, non-members = test images of the same class
    ce = nn.CrossEntropyLoss(reduction='none')
    lg_f, y_f = sub('forget')
    l_f = ce(lg_f, y_f).cpu().numpy()
    l_t = ce(te_logits[m_f], te_y[m_f]).cpu().numpy()
    lg_r, y_r = sub('retain')
    l_r = ce(lg_r, y_r).cpu().numpy()
    auc = auc_score(-l_f, -l_t)            # low loss -> high membership score
    out['mia_auc'] = auc
    out['mia_auc_strength'] = max(auc, 1 - auc)
    # forget vs retain AUC (not a member/non-member test)
    out['legacy_forget_vs_retain_auc'] = auc_score(-l_f, -l_r)
    out['forget_loss_mean'] = float(l_f.mean())
    out['test_forget_class_loss_mean'] = float(l_t.mean())
    out['retain_loss_mean'] = float(l_r.mean())
    return out


# ─────────────────────────────────────────────────────────────
# Fisher diagonal and masks (on cached features)
# ─────────────────────────────────────────────────────────────

def fisher_diag(model, feats, labels, params, batch: int = 48) -> List[torch.Tensor]:
    """Mean over mini-batches of the squared gradient of the mini-batch loss (diagonal Fisher-type
    approximation, Eq. (12)), computed in eval mode."""
    was = model.training
    model.eval()
    acc_ = [torch.zeros_like(p) for p in params]
    ce = nn.CrossEntropyLoss()
    nb = 0
    for i in range(0, len(feats), batch):
        model.zero_grad(set_to_none=True)
        loss = ce(head_forward(model, feats[i:i + batch]), labels[i:i + batch])
        grads = torch.autograd.grad(loss, params, allow_unused=True)
        for a, g in zip(acc_, grads):
            if g is not None:
                a += g.detach() ** 2
        nb += 1
    model.train(was)
    return [a / max(nb, 1) for a in acc_]


def _per_tensor_norm(ts: List[torch.Tensor]) -> List[torch.Tensor]:
    out = []
    for t in ts:
        mn, mx = t.min(), t.max()
        out.append(torch.zeros_like(t) if (mx - mn) < 1e-10 else (t - mn) / (mx - mn + 1e-10))
    return out


class FisherMasks:
    """Fisher-type importance masks (Section 3.3.4, Eqs. (12)-(14)).

    Per-tensor min-max normalized importances are exponentially smoothed and recomputed every
    `update_every` iterations on fixed, un-augmented subsets; retain score = h_r - lam*h_f,
    forget score = h_f - lam*h_r, with exact top-rho selection. apply_forget() is used in the
    forget step and apply_retain() in the retain step of the controllers, unless Fisher masking
    is disabled.
    """

    def __init__(self, model, ctx, rho_retain=0.35, rho_forget=0.50, lam=0.5,
                 ema=0.3, update_every=15):
        self.model, self.ctx = model, ctx
        self.params = trainable_params(model)
        self.rho_r, self.rho_f, self.lam, self.ema, self.every = rho_retain, rho_forget, lam, ema, update_every
        self.h_r = self.h_f = None
        self.retain_mask = self.forget_mask = None
        self._last = -10 ** 9
        self._fis = (ctx.feats('fisher_forget'), ctx.feats('fisher_retain'))

    def maybe_update(self, it: int) -> bool:
        if it - self._last < self.every:
            return False
        self._last = it
        (ff, fy), (rf, ry) = self._fis
        hr = _per_tensor_norm([torch.nan_to_num(t) for t in fisher_diag(self.model, rf, ry, self.params)])
        hf = _per_tensor_norm([torch.nan_to_num(t) for t in fisher_diag(self.model, ff, fy, self.params)])
        if self.h_r is None:
            self.h_r, self.h_f = hr, hf
        else:
            a = self.ema
            self.h_r = [a * n + (1 - a) * o for n, o in zip(hr, self.h_r)]
            self.h_f = [a * n + (1 - a) * o for n, o in zip(hf, self.h_f)]
        r_score = torch.cat([(r - self.lam * f).flatten() for r, f in zip(self.h_r, self.h_f)])
        f_score = torch.cat([(f - self.lam * r).flatten() for r, f in zip(self.h_r, self.h_f)])
        # Exact top-rho selection: a quantile threshold with '>=' would keep far more than
        # the target fraction because per-tensor normalization yields many tied zeros.
        def topk_mask(score, ratio):
            # Run on CPU with NaN/Inf removed: CUDA topk can return invalid indices on NaN input.
            sc = torch.nan_to_num(score.detach().float().cpu(), nan=-1e9, posinf=1e9, neginf=-1e9)
            k = max(1, int(round(ratio * sc.numel())))
            m = torch.zeros_like(sc)
            m[torch.topk(sc, k).indices] = 1.0
            return m.to(score.device)
        r_flat, f_flat = topk_mask(r_score, self.rho_r), topk_mask(f_score, self.rho_f)
        rm, fm, i = [], [], 0
        for p in self.params:
            n = p.numel()
            rm.append(r_flat[i:i + n].view_as(p))
            fm.append(f_flat[i:i + n].view_as(p))
            i += n
        self.retain_mask, self.forget_mask = rm, fm
        return True

    def apply_forget(self):
        """Forget step: update only forget-specific weights that are not retain-critical (Eq. (14))."""
        if self.retain_mask is None:
            return
        for p, rm, fm in zip(self.params, self.retain_mask, self.forget_mask):
            if p.grad is not None:
                p.grad.mul_(fm * (1 - rm))

    def apply_retain(self):
        """Retain step: scale gradients of forget-specific weights by 0.2 (Eq. (14))."""
        if self.forget_mask is None:
            return
        for p, fm in zip(self.params, self.forget_mask):
            if p.grad is not None:
                p.grad.mul_(1 - 0.8 * fm)

    def stats(self) -> Dict:
        if self.retain_mask is None:
            return {}
        n = sum(m.numel() for m in self.retain_mask)
        prot = sum(float(m.sum()) for m in self.retain_mask) / n
        allow = sum(float((fm * (1 - rm)).sum()) for rm, fm in zip(self.retain_mask, self.forget_mask)) / n
        return {'retain_protected_ratio': prot, 'forget_update_allowed_ratio': allow}
