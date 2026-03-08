import torch

# ─── Forget / Retain split ───────────────────────────────────────────────────
FORGET_FRACTION = 0.1        # fraction of training data to "forget"
GRADMATCH_BUDGET = 0.1       # fraction of D_retain used as coreset

# ─── GradMatch / PCG ─────────────────────────────────────────────────────────
DAMPING   = 1e-4             # HVP damping (λ in H + λI)
RIDGE     = 1e-4             # PCG ridge regularisation
PCG_MAX_ITER = 200
PCG_TOL      = 1e-6

# ─── Training ────────────────────────────────────────────────────────────────
EPOCHS        = 100
BATCH_SIZE    = 128
LR            = 0.1
MOMENTUM      = 0.9
WEIGHT_DECAY  = 5e-4
LR_MILESTONES = [50, 75]     # for MultiStepLR
LR_GAMMA      = 0.1

# ─── Baselines ───────────────────────────────────────────────────────────────
FINETUNE_EPOCHS   = 10
FINETUNE_LR       = 1e-3
GRADASCENT_EPOCHS = 5
GRADASCENT_LR     = 1e-4

# ─── Misc ────────────────────────────────────────────────────────────────────
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED   = 42
NUM_WORKERS = 4
CHECKPOINT_DIR = "checkpoints"
RESULTS_DIR    = "results"
