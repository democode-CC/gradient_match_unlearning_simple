"""
CIFAR-10 data loading and forget/retain split.
"""
import os
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


# ── Transforms ────────────────────────────────────────────────────────────────

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD  = (0.2023, 0.1994, 0.2010)

train_transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
])

test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
])


# ── Helpers ───────────────────────────────────────────────────────────────────

def _get_cifar10(data_dir="./data"):
    full_train = datasets.CIFAR10(data_dir, train=True,  download=True, transform=train_transform)
    test_set   = datasets.CIFAR10(data_dir, train=False, download=True, transform=test_transform)
    return full_train, test_set


def make_splits(forget_fraction=0.1, seed=42, data_dir="./data"):
    """
    Returns
    -------
    full_set   : full CIFAR-10 training set (50 000 samples)
    retain_set : Subset — D_retain  (training indices not in D_forget)
    forget_set : Subset — D_forget  (randomly selected forget_fraction of train)
    test_set   : full CIFAR-10 test  set (10 000 samples)
    """
    rng = np.random.default_rng(seed)
    full_set, test_set = _get_cifar10(data_dir)

    n_train  = len(full_set)
    n_forget = int(n_train * forget_fraction)

    all_idx    = np.arange(n_train)
    forget_idx = rng.choice(all_idx, size=n_forget, replace=False)
    retain_idx = np.setdiff1d(all_idx, forget_idx)

    forget_set = Subset(full_set, forget_idx.tolist())
    retain_set = Subset(full_set, retain_idx.tolist())

    return full_set, retain_set, forget_set, test_set


def make_loaders(full_set, retain_set, forget_set, test_set,
                 batch_size=128, num_workers=4):
    """Build DataLoaders from split datasets."""
    kw = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=True)
    full_loader   = DataLoader(full_set,   shuffle=True,  **kw)
    retain_loader = DataLoader(retain_set, shuffle=True,  **kw)
    forget_loader = DataLoader(forget_set, shuffle=False, **kw)
    test_loader   = DataLoader(test_set,   shuffle=False, **kw)
    return full_loader, retain_loader, forget_loader, test_loader


def get_eval_loader(dataset, batch_size=256, num_workers=4):
    """Single-use evaluation loader (no shuffle)."""
    return DataLoader(dataset, batch_size=batch_size, shuffle=False,
                      num_workers=num_workers, pin_memory=True)
