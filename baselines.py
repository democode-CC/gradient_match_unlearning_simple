"""
Baseline unlearning / training methods.

All functions return a trained/modified model.
"""
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset

import config
from models import resnet18
from unlearn import run_unlearning


# ── Helper: standard training loop ───────────────────────────────────────────

def _train_loop(model, loader, epochs, lr, device, desc=""):
    model.train()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr,
                          momentum=config.MOMENTUM,
                          weight_decay=config.WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    for epoch in range(1, epochs + 1):
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            loss = criterion(model(inputs), targets)
            loss.backward()
            optimizer.step()
        scheduler.step()
        if epoch % max(1, epochs // 5) == 0:
            print(f"    {desc} epoch {epoch}/{epochs}")

    return model


# ── Baselines ─────────────────────────────────────────────────────────────────

def random_buy_model(retain_set, device=None):
    """
    RandomBuy: train a *fresh* model only on D_retain (never saw D_forget).
    This is the naive alternative to buying all data — used as a lower bound.
    """
    if device is None:
        device = config.DEVICE
    torch.manual_seed(config.SEED)
    loader = DataLoader(retain_set, batch_size=config.BATCH_SIZE,
                        shuffle=True, num_workers=config.NUM_WORKERS,
                        pin_memory=True)
    model = resnet18().to(device)
    print("  [RandomBuy] training from scratch on D_retain …")
    return _train_loop(model, loader, config.EPOCHS, config.LR, device,
                       desc="RandomBuy")


def retrain_model(retain_set, device=None):
    """
    Retrain: identical to RandomBuy but semantically the "gold standard".
    (Same implementation; labelled separately for clarity in results.)
    """
    if device is None:
        device = config.DEVICE
    torch.manual_seed(config.SEED + 1)
    loader = DataLoader(retain_set, batch_size=config.BATCH_SIZE,
                        shuffle=True, num_workers=config.NUM_WORKERS,
                        pin_memory=True)
    model = resnet18().to(device)
    print("  [Retrain] training from scratch on D_retain …")
    return _train_loop(model, loader, config.EPOCHS, config.LR, device,
                       desc="Retrain")


def finetune_model(model, retain_loader, device=None):
    """
    FineTune: continue training the full model on D_retain for a few epochs.
    """
    if device is None:
        device = config.DEVICE
    model = copy.deepcopy(model).to(device)
    print("  [FineTune] fine-tuning on D_retain …")
    return _train_loop(model, retain_loader,
                       config.FINETUNE_EPOCHS, config.FINETUNE_LR,
                       device, desc="FineTune")


def gradient_ascent(model, forget_loader, device=None):
    """
    GradAscent: take gradient *ascent* steps on D_forget to increase loss
    (thus degrading performance on forgotten data).
    """
    if device is None:
        device = config.DEVICE
    model = copy.deepcopy(model).to(device)
    model.train()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=config.GRADASCENT_LR,
                          momentum=config.MOMENTUM)

    print("  [GradAscent] ascending on D_forget …")
    for epoch in range(1, config.GRADASCENT_EPOCHS + 1):
        for inputs, targets in forget_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            loss = criterion(model(inputs), targets)
            (-loss).backward()   # ascent
            optimizer.step()
        print(f"    GradAscent epoch {epoch}/{config.GRADASCENT_EPOCHS}")

    return model


def random_select_unlearn(model, retain_loader, device=None):
    """
    RandomSelect+Unlearn: same PCG-based unlearning pipeline as GradMatch,
    but the coreset is chosen *randomly* (not by OMP).
    Ablation to prove that subset selection quality matters.
    """
    if device is None:
        device = config.DEVICE

    dataset = retain_loader.dataset
    if hasattr(dataset, "indices"):
        all_idx = dataset.indices
    else:
        all_idx = list(range(len(dataset)))

    k = max(1, int(len(all_idx) * config.GRADMATCH_BUDGET))
    rng = np.random.default_rng(config.SEED)
    selected = rng.choice(len(all_idx), size=k, replace=False).tolist()
    random_indices = [all_idx[s] for s in selected]
    random_weights = np.ones(k) / k

    print(f"  [RandomSelect] random coreset size: {k}")
    return run_unlearning(model, retain_loader,
                          coreset_indices=random_indices,
                          coreset_weights=random_weights,
                          use_gradmatch=False)
