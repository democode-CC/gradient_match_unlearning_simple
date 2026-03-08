"""
GradMatch-based machine unlearning pipeline.

Math recap:
    G   ∈ ℝ^{d×k}     per-sample gradients of last linear layer (coreset)
    r   = ∇L_{retain} - G w          (residual)
    Solve:  (G^T H G + ridge I) α = G^T r   via PCG
    Δθ  = G α
    θ_unlearn = θ_old - Δθ
"""
import copy
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

import config
from gradmatch import gradmatch_select, extract_last_layer_gradients


# ── Retain-set mean gradient ──────────────────────────────────────────────────

def compute_retain_gradient(model, retain_loader, device):
    """
    Mean gradient of CrossEntropy w.r.t. last linear layer (fc) over D_retain.
    Returns a flat numpy vector of shape (d,)  where d = C * d_feat.
    """
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")

    # accumulate sum of gradients
    grad_accum = None
    n_total = 0

    for inputs, targets in retain_loader:
        inputs, targets = inputs.to(device), targets.to(device)
        model.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()

        fc_grad = model.fc.weight.grad.detach().cpu().numpy().ravel()
        if model.fc.bias is not None and model.fc.bias.grad is not None:
            fc_grad = np.concatenate([fc_grad,
                                      model.fc.bias.grad.detach().cpu().numpy().ravel()])
        if grad_accum is None:
            grad_accum = fc_grad.copy()
        else:
            grad_accum += fc_grad
        n_total += inputs.size(0)

    model.zero_grad()
    return grad_accum / n_total


def compute_residual(retain_grad: np.ndarray,
                     G: np.ndarray,
                     weights: np.ndarray) -> np.ndarray:
    """r = retain_grad - G @ weights"""
    return retain_grad - G @ weights


# ── Hessian-vector product (Pearlmutter trick) ────────────────────────────────

def hvp(model, retain_loader, v_dict: dict, damping: float, device: str):
    """
    Compute H @ v using the Pearlmutter trick on the retain set.
    H is the Hessian of CrossEntropy w.r.t. last-layer parameters only.

    Parameters
    ----------
    model        : model in eval mode
    retain_loader: DataLoader for D_retain
    v_dict       : dict mapping param name → vector (same shape as param)
    damping      : λ so we compute (H + λI) @ v

    Returns
    -------
    hvp_dict : dict with same keys as v_dict
    """
    model.eval()
    criterion = nn.CrossEntropyLoss()

    # Flatten v
    v_flat = torch.cat([v_dict[n].view(-1) for n in sorted(v_dict)])

    # We need gradient of (∇L · v) w.r.t. last-layer params  →  H v
    # Step 1: compute ∇L
    model.zero_grad()
    total_loss = 0.0
    n_batches  = 0
    for inputs, targets in retain_loader:
        inputs, targets = inputs.to(device), targets.to(device)
        loss = criterion(model(inputs), targets)
        total_loss += loss
        n_batches  += 1
    total_loss /= n_batches

    # Only differentiate w.r.t. last linear layer
    last_params = list(model.fc.parameters())
    grad1 = torch.autograd.grad(total_loss, last_params, create_graph=True)

    # Step 2: directional derivative grad1 · v
    v_tensors = [v_dict[n].to(device) for n in sorted(v_dict)]
    gv = sum((g * vt).sum() for g, vt in zip(grad1, v_tensors))

    # Step 3: differentiate gv w.r.t. last-layer params  →  H v
    hvp_tensors = torch.autograd.grad(gv, last_params)

    hvp_dict = {}
    for param, hvp_t, name in zip(last_params,
                                   hvp_tensors,
                                   sorted(v_dict)):
        hvp_dict[name] = hvp_t.detach() + damping * v_dict[name].to(device)

    model.zero_grad()
    return hvp_dict


# ── PCG solver ────────────────────────────────────────────────────────────────

def pcg_solve(hvp_fn, G: np.ndarray, r: np.ndarray,
              ridge: float, max_iter: int, tol: float) -> np.ndarray:
    """
    Solve  (G^T H G + ridge I) α = G^T r  via Preconditioned Conjugate Gradient.

    We never form G^T H G explicitly; instead we apply it via:
        (G^T H G + ridge I) v = G^T (H (G v)) + ridge v

    Parameters
    ----------
    hvp_fn  : callable  α_flat → (H @ G @ α)_flat  (G already embedded)
    G       : (d, k) numpy array
    r       : (d,)   numpy array
    ridge   : float
    max_iter: int
    tol     : float

    Returns
    -------
    alpha : (k,) numpy array
    """
    k = G.shape[1]
    rhs = G.T @ r                   # (k,)

    # Matrix-vector product for the k×k system
    def matvec(alpha):
        Ga = G @ alpha               # (d,)
        HGa = hvp_fn(Ga)            # (d,)
        return G.T @ HGa + ridge * alpha

    # CG loop
    x   = np.zeros(k)
    res = rhs - matvec(x)
    p   = res.copy()
    rs_old = res @ res

    for i in range(max_iter):
        Ap    = matvec(p)
        alpha_step = rs_old / (p @ Ap + 1e-30)
        x    += alpha_step * p
        res  -= alpha_step * Ap
        rs_new = res @ res

        if np.sqrt(rs_new) < tol:
            print(f"  [PCG] converged at iter {i+1}, residual={np.sqrt(rs_new):.2e}")
            break
        p = res + (rs_new / (rs_old + 1e-30)) * p
        rs_old = rs_new

    return x


# ── Full unlearning pipeline ──────────────────────────────────────────────────

def run_unlearning(model, retain_loader, cfg=None, coreset_indices=None,
                   coreset_weights=None, use_gradmatch=True):
    """
    Execute the GradMatch unlearning update on `model`.

    Parameters
    ----------
    model           : trained model (will be deep-copied, original unmodified)
    retain_loader   : DataLoader for D_retain
    cfg             : config module (defaults to global config)
    coreset_indices : precomputed GradMatch indices (or None to recompute)
    coreset_weights : precomputed GradMatch weights  (or None to recompute)
    use_gradmatch   : if False, skip GradMatch and use all retain samples

    Returns
    -------
    unlearned_model : copy of model with updated last linear layer
    """
    if cfg is None:
        import config as cfg

    device = cfg.DEVICE
    model  = model.to(device)
    model.eval()

    # ── 1. GradMatch subset selection ────────────────────────────────────────
    if use_gradmatch:
        if coreset_indices is None:
            coreset_indices, coreset_weights = gradmatch_select(
                model, retain_loader, cfg.GRADMATCH_BUDGET, device)
        print(f"  Coreset size: {len(coreset_indices)}")
    else:
        # Use all retain samples (for RandomSelect baseline this is overridden)
        dataset = retain_loader.dataset
        if hasattr(dataset, "indices"):
            coreset_indices = dataset.indices
        else:
            coreset_indices = list(range(len(dataset)))
        coreset_weights = np.ones(len(coreset_indices)) / len(coreset_indices)

    # ── 2. Build coreset loader ───────────────────────────────────────────────
    base_dataset = retain_loader.dataset
    # coreset_indices are indices into the *original* dataset
    # We need them relative to base_dataset for Subset
    if hasattr(base_dataset, "indices"):
        parent_indices = base_dataset.indices
        # map coreset absolute indices → relative positions inside base_dataset
        idx_map = {v: i for i, v in enumerate(parent_indices)}
        coreset_rel = [idx_map[i] for i in coreset_indices if i in idx_map]
        coreset_dataset = Subset(base_dataset, coreset_rel)
    else:
        coreset_dataset = Subset(base_dataset, coreset_indices)

    coreset_loader = DataLoader(coreset_dataset, batch_size=retain_loader.batch_size,
                                shuffle=False, num_workers=0)

    # ── 3. G matrix: per-sample gradients of coreset ─────────────────────────
    print("  [Unlearn] computing coreset gradient matrix G …")
    G = extract_last_layer_gradients(model, coreset_loader, device)  # (d, k)
    weights = np.array(coreset_weights, dtype=np.float64)

    # ── 4. Retain mean gradient ───────────────────────────────────────────────
    print("  [Unlearn] computing retain mean gradient …")
    retain_grad = compute_retain_gradient(model, retain_loader, device)

    # ── 5. Residual ───────────────────────────────────────────────────────────
    r = compute_residual(retain_grad, G, weights)
    print(f"  [Unlearn] residual norm: {np.linalg.norm(r):.4e}")

    # ── 6. HVP wrapper ────────────────────────────────────────────────────────
    # Build a flat-vector HVP: given Ga (d,), return H @ Ga (d,) via PCG aux
    # We route through the model's last-layer HVP
    last_params_names = sorted([n for n, _ in model.fc.named_parameters()])
    last_shapes = {n: p.shape for n, p in model.fc.named_parameters()}

    def flat_hvp_fn(Ga_flat):
        """Convert flat (d,) → param dict → HVP → flat (d,)"""
        # Reconstruct param-shaped vectors from flat Ga
        v_dict = {}
        offset = 0
        for name in last_params_names:
            shape = last_shapes[name]
            sz = int(np.prod(shape))
            v_dict[name] = torch.tensor(
                Ga_flat[offset:offset+sz].reshape(shape), dtype=torch.float32)
            offset += sz

        hvp_out = hvp(model, retain_loader, v_dict, cfg.DAMPING, device)

        flat_out = np.concatenate([
            hvp_out[n].cpu().numpy().ravel() for n in last_params_names])
        return flat_out

    # ── 7. PCG solve ─────────────────────────────────────────────────────────
    print("  [Unlearn] PCG solve …")
    alpha = pcg_solve(flat_hvp_fn, G, r,
                      ridge=cfg.RIDGE,
                      max_iter=cfg.PCG_MAX_ITER,
                      tol=cfg.PCG_TOL)

    # ── 8. Reconstruct Δθ and apply ──────────────────────────────────────────
    delta_theta = G @ alpha   # (d,)

    unlearned_model = copy.deepcopy(model)
    offset = 0
    with torch.no_grad():
        for name in last_params_names:
            param = dict(unlearned_model.fc.named_parameters())[name]
            sz = param.numel()
            update = torch.tensor(
                delta_theta[offset:offset+sz].reshape(param.shape),
                dtype=torch.float32).to(device)
            param.data -= update
            offset += sz

    print("  [Unlearn] done.")
    return unlearned_model
