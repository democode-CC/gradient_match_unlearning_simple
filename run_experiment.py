"""
End-to-end experiment runner.

Usage:
    python train.py                    # train full model first (~30 min GPU)
    python run_experiment.py           # run all methods, save results/results.csv

Results are saved to results/results.csv and a comparison table is printed.
"""
import os
import copy
import time
import csv

import torch
import numpy as np
import pandas as pd

import config
from models import resnet18
from data import make_splits, make_loaders, get_eval_loader
from unlearn import run_unlearning
from baselines import (
    random_buy_model, retrain_model,
    finetune_model, gradient_ascent, random_select_unlearn,
)
from evaluate import evaluate_all, timed_run


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_full_model(device):
    ckpt_path = os.path.join(config.CHECKPOINT_DIR, "model_full.pt")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(
            f"Checkpoint not found: {ckpt_path}\n"
            "Run `python train.py` first.")
    model = resnet18().to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    return model


def print_table(df):
    """Pretty-print results table."""
    print("\n" + "=" * 90)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("=" * 90)


# ── Single-fraction experiment ────────────────────────────────────────────────

def run_one_fraction(forget_fraction, device):
    """
    Run all methods for a given forget_fraction.
    Returns a list of result dicts.
    """
    print(f"\n{'='*70}")
    print(f"  forget_fraction = {forget_fraction}")
    print(f"{'='*70}")

    torch.manual_seed(config.SEED)
    np.random.seed(config.SEED)

    # ── Data ─────────────────────────────────────────────────────────────────
    full_set, retain_set, forget_set, test_set = make_splits(
        forget_fraction=forget_fraction, seed=config.SEED)
    _, retain_loader, forget_loader, test_loader = make_loaders(
        full_set, retain_set, forget_set, test_set,
        batch_size=config.BATCH_SIZE, num_workers=config.NUM_WORKERS)

    # Eval loaders (no shuffle, larger batch)
    eval_retain = get_eval_loader(retain_set)
    eval_forget = get_eval_loader(forget_set)
    eval_test   = get_eval_loader(test_set)

    # ── Load full model ───────────────────────────────────────────────────────
    full_model = load_full_model(device)

    results = []

    def record(method_name, model, t_sec, mem_mb):
        metrics = evaluate_all(model, eval_retain, eval_forget, eval_test, device)
        row = {
            "method"          : method_name,
            "forget_fraction" : forget_fraction,
            "retain_acc"      : metrics["retain_acc"],
            "forget_acc"      : metrics["forget_acc"],
            "test_acc"        : metrics["test_acc"],
            "mia_score"       : metrics["mia_score"],
            "time_sec"        : round(t_sec, 2),
            "memory_mb"       : round(mem_mb, 1),
        }
        results.append(row)
        print(f"  [{method_name:25s}] "
              f"retain={row['retain_acc']:.4f}  forget={row['forget_acc']:.4f}  "
              f"test={row['test_acc']:.4f}  mia={row['mia_score']:.4f}  "
              f"t={row['time_sec']:.1f}s  mem={row['memory_mb']:.0f}MB")

    # ── 1. Full model (no unlearning, baseline reference) ────────────────────
    record("FullModel", full_model, 0.0, 0.0)

    # ── 2. GradMatch + Unlearn (ours) ─────────────────────────────────────────
    def run_gm():
        return run_unlearning(copy.deepcopy(full_model), retain_loader,
                              use_gradmatch=True)
    gm_model, t, m = timed_run(run_gm)
    record("GradMatch+Unlearn", gm_model, t, m)

    # ── 3. RandomSelect + Unlearn ─────────────────────────────────────────────
    def run_rs():
        return random_select_unlearn(copy.deepcopy(full_model), retain_loader, device)
    rs_model, t, m = timed_run(run_rs)
    record("RandomSelect+Unlearn", rs_model, t, m)

    # ── 4. FineTune ───────────────────────────────────────────────────────────
    def run_ft():
        return finetune_model(copy.deepcopy(full_model), retain_loader, device)
    ft_model, t, m = timed_run(run_ft)
    record("FineTune", ft_model, t, m)

    # ── 5. GradAscent ─────────────────────────────────────────────────────────
    def run_ga():
        return gradient_ascent(copy.deepcopy(full_model), forget_loader, device)
    ga_model, t, m = timed_run(run_ga)
    record("GradAscent", ga_model, t, m)

    # ── 6. RandomBuy (train fresh on D_retain) ────────────────────────────────
    def run_rb():
        return random_buy_model(retain_set, device)
    rb_model, t, m = timed_run(run_rb)
    record("RandomBuy", rb_model, t, m)

    # ── 7. Retrain (gold standard) ────────────────────────────────────────────
    def run_rt():
        return retrain_model(retain_set, device)
    rt_model, t, m = timed_run(run_rt)
    record("Retrain", rt_model, t, m)

    return results


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    device = config.DEVICE
    print(f"Device: {device}")

    forget_fractions = [0.05, 0.10, 0.20, 0.30]

    all_results = []
    for ff in forget_fractions:
        rows = run_one_fraction(ff, device)
        all_results.extend(rows)

    # ── Save results ──────────────────────────────────────────────────────────
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    csv_path = os.path.join(config.RESULTS_DIR, "results.csv")

    fieldnames = ["method", "forget_fraction",
                  "retain_acc", "forget_acc", "test_acc",
                  "mia_score", "time_sec", "memory_mb"]

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_results)

    print(f"\nResults saved to {csv_path}")

    # ── Pretty-print ──────────────────────────────────────────────────────────
    try:
        df = pd.DataFrame(all_results)
        # Show per-fraction comparison for the default fraction
        default_ff = 0.10
        print(f"\n=== Results at forget_fraction={default_ff} ===")
        sub = df[df["forget_fraction"] == default_ff].copy()
        print_table(sub)

        print("\n=== All results ===")
        print_table(df)
    except ImportError:
        # pandas not available — just print raw
        for row in all_results:
            print(row)


if __name__ == "__main__":
    main()
