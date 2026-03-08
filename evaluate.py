"""
Evaluation metrics for machine unlearning experiments.

Metrics:
  - retain_acc  : accuracy on D_retain
  - forget_acc  : accuracy on D_forget  (lower = better unlearning)
  - test_acc    : accuracy on test set  (model utility)
  - mia_score   : MIA attack success rate (0.5 = perfect unlearning)
  - time_sec    : wall-clock time
  - memory_mb   : peak GPU/CPU memory
"""
import time
import tracemalloc
import torch
import torch.nn as nn
import numpy as np
from sklearn.metrics import roc_auc_score


# ── Accuracy helper ───────────────────────────────────────────────────────────

@torch.no_grad()
def accuracy(model, loader, device):
    model.eval()
    correct = total = 0
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        preds = model(inputs).argmax(dim=1)
        correct += preds.eq(targets).sum().item()
        total   += targets.size(0)
    return correct / total if total > 0 else 0.0


# ── Loss helper (for MIA) ─────────────────────────────────────────────────────

@torch.no_grad()
def per_sample_loss(model, loader, device):
    """Return per-sample cross-entropy losses as a numpy array."""
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="none")
    losses = []
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        loss = criterion(model(inputs), targets)
        losses.append(loss.cpu().numpy())
    return np.concatenate(losses)


# ── Membership Inference Attack ───────────────────────────────────────────────

def mia_attack(model, forget_loader, test_loader, device):
    """
    Threshold-based MIA using per-sample loss.

    Intuition:
      - A model that "remembers" D_forget has *low* loss on those samples.
      - A properly unlearned model has *high* loss on D_forget (similar to unseen data).
      - We treat forget samples as "members" and test samples as "non-members".
      - AUC ≈ 0.5  →  model can't distinguish  →  good unlearning.
      - AUC ≫ 0.5  →  model still memorised D_forget.

    Returns
    -------
    mia_auc : float — AUC of the attack (0.5 = ideal, 1.0 = fully memorised)
    """
    forget_losses = per_sample_loss(model, forget_loader, device)
    test_losses   = per_sample_loss(model, test_loader,   device)

    # Members (forget) have lower loss if memorised → label=1 for members
    # Classifier: predict member if loss < threshold  →  use -loss as score
    scores = np.concatenate([-forget_losses, -test_losses])
    labels = np.concatenate([np.ones(len(forget_losses)),
                              np.zeros(len(test_losses))])

    try:
        auc = roc_auc_score(labels, scores)
    except ValueError:
        auc = 0.5   # degenerate case (all same label)

    return float(auc)


# ── All-in-one evaluator ──────────────────────────────────────────────────────

def evaluate_all(model, retain_loader, forget_loader, test_loader,
                 device=None):
    """
    Compute all metrics.

    Returns
    -------
    dict with keys: retain_acc, forget_acc, test_acc, mia_score
    """
    if device is None:
        import config
        device = config.DEVICE

    model = model.to(device)

    ret_acc    = accuracy(model, retain_loader, device)
    forget_acc = accuracy(model, forget_loader, device)
    tst_acc    = accuracy(model, test_loader,   device)
    mia        = mia_attack(model, forget_loader, test_loader, device)

    return {
        "retain_acc" : ret_acc,
        "forget_acc" : forget_acc,
        "test_acc"   : tst_acc,
        "mia_score"  : mia,
    }


# ── Timed wrapper ─────────────────────────────────────────────────────────────

def timed_run(fn, *args, **kwargs):
    """
    Run `fn(*args, **kwargs)` and record wall-clock time + peak memory.

    Returns (result, time_sec, memory_mb)
    Memory is measured via tracemalloc (CPU) or torch.cuda if GPU is available.
    """
    import config

    if config.DEVICE == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.time()
        result = fn(*args, **kwargs)
        torch.cuda.synchronize()
        elapsed = time.time() - t0
        mem_mb = torch.cuda.max_memory_allocated() / 1024**2
    else:
        tracemalloc.start()
        t0 = time.time()
        result = fn(*args, **kwargs)
        elapsed = time.time() - t0
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        mem_mb = peak / 1024**2

    return result, elapsed, mem_mb
