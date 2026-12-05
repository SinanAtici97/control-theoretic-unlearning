"""Deterministic splits, feature cache and batch sources.

  * File lists are read in sorted order (no dependence on os.listdir order).
  * Forget / retain / monitor splits are stored as JSON per (scenario, seed).
  * Evaluation and controller feedback use un-augmented images through cached
    features of the frozen backbone (identical to a full forward pass, since
    the backbone is frozen and in eval mode).
  * Update-step batches come from augmented images ('images' mode) or from the
    feature cache ('features' mode).
"""
import gc
import hashlib
import json
import os
import random
import threading
from typing import Dict, List, Optional

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from . import config as C

IMG_EXT = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff')

TRAIN_TF = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
EVAL_TF = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


# --- File lists ---

def list_split(split: str, data_root: str = None):
    """Return [(path, label)] with fixed class order and sorted file names."""
    root = os.path.join(data_root or C.DATA_ROOT, split)
    items = []
    for cls in C.CLASSES:
        d = os.path.join(root, cls)
        if not os.path.isdir(d):
            raise FileNotFoundError(f"Directory not found: {d}")
        files = sorted(f for f in os.listdir(d) if f.lower().endswith(IMG_EXT))
        items += [(os.path.join(d, f), C.CLASS_TO_IDX[cls]) for f in files]
    return items


def _fingerprint(items) -> str:
    h = hashlib.sha1()
    for p, y in items:
        h.update(f"{os.path.basename(p)}|{y}\n".encode())
    return h.hexdigest()[:12]


class ImageList(Dataset):
    def __init__(self, items, transform):
        self.items, self.transform = items, transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, y = self.items[i]
        img = Image.open(p).convert('RGB')
        return self.transform(img), y, i


# --- Splits ---

def split_path(scenario: str, seed: int) -> str:
    return os.path.join(C.OUT_ROOT, 'splits', f'{scenario}_s{seed}.json')


def make_split(scenario: str, seed: int, train_items=None) -> Dict:
    """Create (or load) and save the forget/retain/monitor/report indices for (scenario, seed).

    In the subset scenario the forget subset depends on the seed; in class-level
    scenarios the forget set is fixed; only the monitoring/report partition and the Fisher subsets
    depend on the seed.
    """
    path = split_path(scenario, seed)
    train_items = train_items or list_split('train')
    fp = _fingerprint(train_items)
    if os.path.exists(path):
        with open(path) as f:
            s = json.load(f)
        if s['train_fingerprint'] != fp:
            raise RuntimeError(f"{path}: train file list has changed (fingerprint mismatch).")
        return s

    sc = C.SCENARIOS[scenario]
    fcls = C.CLASS_TO_IDX[sc['forget_class']]
    rng = random.Random(1000 + seed)

    cls_idx = [i for i, (_, y) in enumerate(train_items) if y == fcls]
    n_f = len(cls_idx) if sc['forget_ratio'] >= 1.0 else int(len(cls_idx) * sc['forget_ratio'])
    forget = sorted(rng.sample(cls_idx, n_f))
    fset = set(forget)
    retain = [i for i in range(len(train_items)) if i not in fset]

    mon_f = sorted(rng.sample(forget, max(1, int(len(forget) * C.MONITOR_FRAC_FORGET))))
    n_mr = min(C.MONITOR_MAX_RETAIN, max(1, int(len(retain) * C.MONITOR_FRAC_RETAIN)))
    mon_r = sorted(rng.sample(retain, n_mr))
    mf, mr = set(mon_f), set(mon_r)

    fis_f = sorted(rng.sample(forget, min(C.FISHER_N_FORGET, len(forget))))
    fis_r = sorted(rng.sample(retain, min(C.FISHER_N_RETAIN, len(retain))))

    s = dict(
        scenario=scenario, seed=seed, forget_class=sc['forget_class'], forget_class_idx=fcls,
        forget_ratio=sc['forget_ratio'], train_fingerprint=fp,
        forget=forget, retain=retain,
        monitor_forget=mon_f, monitor_retain=mon_r,
        report_forget=[i for i in forget if i not in mf],
        report_retain=[i for i in retain if i not in mr],
        fisher_forget=fis_f, fisher_retain=fis_r,
    )
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(s, f)
    return s


# --- Feature cache (frozen backbone, no augmentation) ---

def cache_path(tag: str, split: str) -> str:
    return os.path.join(C.OUT_ROOT, 'cache', f'{tag}_{split}.pt')


@torch.no_grad()
def compute_features(model, items, device, batch_size=64, desc='') -> torch.Tensor:
    from .model_ops import backbone_features
    loader = DataLoader(ImageList(items, EVAL_TF), batch_size=batch_size, shuffle=False,
                        num_workers=C.NUM_WORKERS, persistent_workers=False)
    out = []
    n = 0
    for imgs, _, _ in loader:
        out.append(backbone_features(model, imgs.to(device)).cpu())
        n += imgs.size(0)
        if desc and (len(out) % 50 == 0):
            print(f"    [{desc}] {n}/{len(items)}")
    return torch.cat(out)


def get_cache(model, tag: str, split: str, device) -> Dict[str, torch.Tensor]:
    """Return {'feats': [N,512] (not L2-normalized), 'labels': [N]}, cached on disk."""
    path = cache_path(tag, split)
    items = list_split(split)
    fp = _fingerprint(items)
    if os.path.exists(path):
        d = torch.load(path, map_location='cpu', weights_only=True)
        if d.get('fingerprint') == fp:
            return d
        print(f"  WARNING: {path} is stale, recomputing")
    print(f"  Feature cache: {tag}/{split} ({len(items)} images)")
    feats = compute_features(model, items, device, desc=f'{tag}/{split}')
    d = dict(feats=feats, labels=torch.tensor([y for _, y in items]), fingerprint=fp)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(d, path)
    return d


# --- Batch sources for update steps ---

class BatchSource:
    """Infinite batch generator; .next() returns (feats [B,512], labels [B]) on the device.

    mode='images'  : augmented images through the frozen backbone (no_grad, eval)
    mode='features': sampling from cached un-augmented features
    """

    def __init__(self, model, items, indices: List[int], device, batch_size: int,
                 mode: str = 'images', cache: Optional[Dict] = None, seed: int = 0,
                 deterministic: bool = False):
        # deterministic=True: reseed() rebuilds the DataLoader (and its persistent workers);
        # worker RNGs are freshly seeded from a base_seed drawn from the generator,
        # so the augmentation stream depends only on the seed.
        self.model, self.device, self.mode = model, device, mode
        self.deterministic = deterministic
        self._items, self._num_workers = items, C.NUM_WORKERS
        self.indices = list(indices)
        self.batch_size = min(batch_size, len(self.indices))
        self.gen = torch.Generator().manual_seed(seed)
        if mode == 'images':
            self.loader, self._it = None, None
            if not deterministic:
                self._build_loader()
            # deterministic: the loader is built lazily (first reseed/next) to avoid
            # spawning workers that would be discarded immediately by reseed
        elif mode == 'features':
            assert cache is not None
            idx = torch.tensor(self.indices)
            self.f = cache['feats'][idx]
            self.y = cache['labels'][idx]
            self._perm, self._pos = None, 0
        else:
            raise ValueError(mode)

    def _build_loader(self):
        ds = ImageList([self._items[i] for i in self.indices], TRAIN_TF)
        self.loader = DataLoader(
            ds, batch_size=self.batch_size, shuffle=True, generator=self.gen,
            num_workers=self._num_workers, persistent_workers=self._num_workers > 0,
            drop_last=False)
        self._it = iter(self.loader)

    def close(self):
        """Shut down the worker processes (called on every run/reseed in deterministic mode)."""
        it = getattr(self, '_it', None)
        if it is not None and hasattr(it, '_shutdown_workers'):
            it._shutdown_workers()
        self._it = None
        if hasattr(self, 'loader'):
            self.loader = None
        gc.collect()                       # drop stale iterator/worker references (avoids memory leaks)

    def _prepare_reseed(self, seed: int) -> bool:
        """Seed the generator; return True in deterministic images mode (close + _build_loader needed)."""
        self.gen.manual_seed(seed)
        return self.mode == 'images' and self.deterministic

    def reseed(self, seed: int):
        if self._prepare_reseed(seed):
            self.close()
            self._build_loader()              # fresh workers: RNG = f(gen(seed)), independent of the previous run
        elif self.mode == 'images':
            self._it = iter(self.loader)
        else:
            self._perm = None

    def next(self):
        from .model_ops import backbone_features
        if self.mode == 'images':
            if self._it is None:
                self._build_loader()          # lazy construction (deterministic mode)
            try:
                imgs, y, _ = next(self._it)
            except StopIteration:
                self._it = iter(self.loader)
                imgs, y, _ = next(self._it)
            return backbone_features(self.model, imgs.to(self.device)), y.to(self.device)
        if self._perm is None or self._pos + self.batch_size > len(self._perm):
            self._perm = torch.randperm(len(self.f), generator=self.gen)
            self._pos = 0
        sel = self._perm[self._pos:self._pos + self.batch_size]
        self._pos += self.batch_size
        return self.f[sel].to(self.device), self.y[sel].to(self.device)


def _parallel(fns):
    """Run fns in threads and re-raise the first error (worker spawn waits overlap)."""
    errs = []

    def wrap(fn):
        try:
            fn()
        except BaseException as e:      # noqa
            errs.append(e)
    th = [threading.Thread(target=wrap, args=(f,)) for f in fns]
    for t in th:
        t.start()
    for t in th:
        t.join()
    if errs:
        raise errs[0]


def reseed_sources(pairs):
    """Reseed [(src, seed), ...], shutting down/rebuilding deterministic image workers in parallel.

    Each loader draws its base_seed from its own generator (no global RNG), so the
    result is bit-identical to sequential reseeding.
    """
    heavy = [(s, sd) for s, sd in pairs if s._prepare_reseed(sd)]
    for s, sd in pairs:
        if not any(s is h for h, _ in heavy):
            s.reseed(sd)               # generator already seeded; reseeding again is harmless
    _parallel([s.close for s, _ in heavy])
    _parallel([s._build_loader for s, _ in heavy])


class Context:
    """Everything needed for one (scenario, seed): splits, caches, batch sources."""

    def __init__(self, model, scenario: str, seed: int, device, mode: str = 'images',
                 batch_size: int = None, train_cache=None, test_cache=None, train_items=None,
                 deterministic: bool = False):
        self.scenario, self.seed, self.device, self.mode = scenario, seed, device, mode
        self.deterministic = deterministic
        self.train_items = train_items or list_split('train')
        self.split = make_split(scenario, seed, self.train_items)
        self.fcls = self.split['forget_class_idx']
        self.train_cache = train_cache if train_cache is not None else get_cache(model, 'original', 'train', device)
        self.test_cache = test_cache if test_cache is not None else get_cache(model, 'original', 'test', device)
        bs = batch_size or C.BATCH_SIZE
        self.forget_src = BatchSource(model, self.train_items, self.split['forget'], device, bs,
                                      mode, self.train_cache, seed=seed * 2 + 1, deterministic=deterministic)
        self.retain_src = BatchSource(model, self.train_items, self.split['retain'], device, bs,
                                      mode, self.train_cache, seed=seed * 2 + 2, deterministic=deterministic)

    def close(self):
        _parallel([src.close for src in (self.forget_src, self.retain_src) if src.mode == 'images'])

    def reseed(self, seed: int):
        """Reseed the forget/retain sources with (seed*2+1, seed*2+2) in parallel."""
        reseed_sources([(self.forget_src, seed * 2 + 1), (self.retain_src, seed * 2 + 2)])

    def feats(self, key: str, device=None):
        """Return (feats, labels) of one split from the training cache."""
        idx = torch.tensor(self.split[key])
        d = device or self.device
        return self.train_cache['feats'][idx].to(d), self.train_cache['labels'][idx].to(d)
