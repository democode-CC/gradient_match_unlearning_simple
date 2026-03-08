"""
Train ResNet18 on the full CIFAR-10 training set.
Saves checkpoint to checkpoints/model_full.pt

Usage:
    python train.py
"""
import os
import time
import torch
import torch.nn as nn
import torch.optim as optim

import config
from models import resnet18
from data import make_splits, make_loaders


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = correct = total = 0
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(targets).sum().item()
        total   += inputs.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = correct = total = 0
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        total_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(targets).sum().item()
        total   += inputs.size(0)
    return total_loss / total, correct / total


def train_model(loader, device, epochs=None, lr=None, seed=None):
    """
    General training routine.  Returns a trained model.
    Parameters override config defaults when provided.
    """
    if seed is None:
        seed = config.SEED
    torch.manual_seed(seed)

    if epochs is None:
        epochs = config.EPOCHS
    if lr is None:
        lr = config.LR

    model = resnet18().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr,
                          momentum=config.MOMENTUM,
                          weight_decay=config.WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=config.LR_MILESTONES, gamma=config.LR_GAMMA)

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_one_epoch(model, loader, criterion, optimizer, device)
        scheduler.step()
        elapsed = time.time() - t0
        if epoch % 10 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}/{epochs}  loss={tr_loss:.4f}  acc={tr_acc:.4f}  [{elapsed:.1f}s]")

    return model


def main():
    device = config.DEVICE
    torch.manual_seed(config.SEED)

    print("=== Full-dataset training ===")
    print(f"Device: {device}  |  Epochs: {config.EPOCHS}  |  LR: {config.LR}")

    # Use forget_fraction=0.0 equivalent → train on full set
    full_set, retain_set, forget_set, test_set = make_splits(
        forget_fraction=config.FORGET_FRACTION, seed=config.SEED)
    full_loader, _, _, test_loader = make_loaders(
        full_set, retain_set, forget_set, test_set,
        batch_size=config.BATCH_SIZE, num_workers=config.NUM_WORKERS)

    model = train_model(full_loader, device)

    # Final evaluation
    criterion = nn.CrossEntropyLoss()
    _, test_acc = evaluate(model, test_loader, criterion, device)
    print(f"\nFinal test accuracy: {test_acc:.4f}")

    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
    ckpt_path = os.path.join(config.CHECKPOINT_DIR, "model_full.pt")
    torch.save(model.state_dict(), ckpt_path)
    print(f"Checkpoint saved → {ckpt_path}")


if __name__ == "__main__":
    main()
