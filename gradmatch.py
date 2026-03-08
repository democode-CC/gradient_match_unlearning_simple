"""
GradMatch subset selection via Orthogonal Matching Pursuit (OMP).

Operates on the last linear layer only to keep memory tractable.
"""
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


# ── OMP ───────────────────────────────────────────────────────────────────────

def omp(A: np.ndarray, b: np.ndarray, k: int, lam: float = 0.0):
    """
    Orthogonal Matching Pursuit.

    Parameters
    ----------
    A   : (d, n)  — column matrix (each column = one candidate gradient)
    b   : (d,)    — target vector (e.g. mean retain gradient)
    k   : int     — budget (number of columns to select)
    lam : float   — optional L2 regularisation on the final LS solve

    Returns
    -------
    selected : list[int]   — indices of selected columns (length ≤ k)
    weights  : np.ndarray  — regression coefficients for selected columns
    """
    d, n = A.shape
    k = min(k, n)

    selected = []
    residual = b.copy().astype(np.float64)
    A = A.astype(np.float64)

    for _ in range(k):
        # Correlation of residual with each unselected column
        corr = np.abs(A.T @ residual)
        corr[selected] = -1.0          # mask already chosen
        best = int(np.argmax(corr))
        selected.append(best)

        # Least-squares update over selected columns
        A_sel = A[:, selected]
        if lam > 0:
            # (A^T A + lam I) w = A^T b
            gram = A_sel.T @ A_sel + lam * np.eye(len(selected))
            rhs  = A_sel.T @ b
            try:
                weights = np.linalg.solve(gram, rhs)
            except np.linalg.LinAlgError:
                weights = np.linalg.lstsq(A_sel, b, rcond=None)[0]
        else:
            weights = np.linalg.lstsq(A_sel, b, rcond=None)[0]

        residual = b - A_sel @ weights

        if np.linalg.norm(residual) < 1e-10:
            break

    return selected, weights


# ── Last-layer gradient extraction ───────────────────────────────────────────

@torch.no_grad()
def _get_features(model, loader, device):
    """
    Compute feature vectors (output of backbone before final fc) and labels
    for every sample in `loader`.

    Returns
    -------
    features : (N, d_feat) float32 tensor  on CPU
    labels   : (N,) long tensor            on CPU
    """
    model.eval()
    feats_list, labels_list = [], []

    for inputs, targets in loader:
        inputs = inputs.to(device)
        f = model.features(inputs)          # (B, d_feat)
        feats_list.append(f.cpu())
        labels_list.append(targets)

    return torch.cat(feats_list), torch.cat(labels_list)


def extract_last_layer_gradients(model, loader, device):
    """
    Per-sample gradient of CrossEntropy w.r.t. the last linear layer (fc).

    For a linear layer fc: y = f·W^T + b, the gradient of loss w.r.t. W is:
        dL/dW = δ ⊗ f        (δ = softmax - one_hot, f = feature vector)

    Returns
    -------
    G : (d_out * d_feat, N)  np.ndarray  — per-sample gradient matrix
    """
    model.eval()
    features, labels = _get_features(model, loader, device)
    N, d_feat = features.shape
    num_classes = model.fc.out_features

    # Compute softmax probs in batches using the fc layer weights
    W = model.fc.weight.detach().cpu().float()   # (C, d_feat)
    b = model.fc.bias.detach().cpu().float()     # (C,)

    logits = features @ W.T + b                  # (N, C)
    probs  = torch.softmax(logits, dim=1)        # (N, C)

    # δ_i = p_i - e_{y_i}
    delta = probs.clone()
    delta[torch.arange(N), labels] -= 1.0        # (N, C)

    # dL/dW_i = δ_i ⊗ f_i  →  flatten to (C * d_feat,)
    # G[:, i] = outer product flattened
    # Use einsum: G = delta^T ⊗ features  → shape (N, C, d_feat) → (N, C*d_feat)
    G_per_sample = torch.einsum("nc,nd->ncd", delta, features)  # (N, C, d_feat)
    G_per_sample = G_per_sample.reshape(N, -1)                   # (N, C*d_feat)

    return G_per_sample.numpy().T   # (d, N) where d = C * d_feat


# ── Main selection function ───────────────────────────────────────────────────

def gradmatch_select(model, retain_loader, budget: float, device: str,
                     omp_lam: float = 1e-6):
    """
    Select a subset of D_retain using GradMatch (OMP on last linear layer).

    Parameters
    ----------
    model         : trained PyTorch model with `.features()` and `.fc`
    retain_loader : DataLoader for D_retain (no shuffle preferred)
    budget        : fraction of D_retain to select  (e.g. 0.1)
    device        : "cuda" or "cpu"
    omp_lam       : regularisation for the OMP least-squares step

    Returns
    -------
    selected_indices : list[int]  — positions within retain_loader's dataset
    weights          : np.ndarray — non-negative OMP coefficients
    """
    print("  [GradMatch] extracting per-sample gradients …")
    G = extract_last_layer_gradients(model, retain_loader, device)   # (d, N)
    d, N = G.shape

    k = max(1, int(N * budget))
    print(f"  [GradMatch] OMP: d={d}, N={N}, k={k}")

    # Target = mean gradient over D_retain
    target = G.mean(axis=1)   # (d,)

    # Normalise columns for numerical stability
    col_norms = np.linalg.norm(G, axis=0, keepdims=True) + 1e-12
    G_norm = G / col_norms

    selected, weights = omp(G_norm, target, k, lam=omp_lam)

    # Rescale weights back (we normalised the columns)
    weights = weights / col_norms[0, selected]

    # Map selected positions to dataset indices
    dataset_indices = list(retain_loader.dataset.indices) \
        if hasattr(retain_loader.dataset, "indices") \
        else list(range(N))
    selected_dataset_indices = [dataset_indices[s] for s in selected]

    return selected_dataset_indices, weights
