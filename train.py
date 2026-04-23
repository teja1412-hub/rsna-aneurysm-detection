# train.py
# Trains EfficientNet-B3 on preprocessed RSNA CTA slices.
# Run after preprocess.py has finished.
#
# Usage:
#   python3 train.py
#
# Output:
#   best_model.pth        ← saved when val AUROC improves
#   training_curves.png   ← loss + metrics plot
#   results.txt           ← final metrics summary

import sys
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision.models as models
from sklearn.metrics import roc_auc_score

from dataset import build_dataloaders


# Model --------------------------------------------------------------------------------
class AneurysmDetector(nn.Module):
    """
    EfficientNet-B3 with a custom classification head.
    Output: 14 logits — [aneurysm_present, loc1...loc13]
    """

    def __init__(self, n_outputs=14, dropout=0.4):
        super().__init__()
        self.backbone = models.efficientnet_b3(
            weights=models.EfficientNet_B3_Weights.IMAGENET1K_V1
        )
        for param in self.backbone.parameters():
            param.requires_grad = False

        in_feats = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_feats, 256),
            nn.ReLU(),
            nn.Dropout(p=dropout / 2),
            nn.Linear(256, n_outputs)
        )

    def forward(self, x):
        return self.backbone(x)

    def unfreeze(self):
        for param in self.backbone.parameters():
            param.requires_grad = True
        print("Backbone unfrozen — fine-tuning all layers")


# Focal Loss ---------------------------------------------------------------

class FocalLoss(nn.Module):
    """
    Focal Loss for multi-label classification.
    Down-weights easy examples, focuses learning on hard ones.

    FL(p) = -alpha * (1-p)^gamma * log(p)

    When model is confident and correct: (1-p) is small
    → loss contribution small → model focuses elsewhere.
    When model is uncertain or wrong: (1-p) is large
    → loss contribution large → model learns from this.

    gamma=2 is the standard value from the original paper.
    pos_weight still handles class imbalance on top of focal weighting.
    """

    def __init__(self, gamma=2.0, pos_weight=None):
        super().__init__()
        self.gamma      = gamma
        self.pos_weight = pos_weight

    def forward(self, logits, targets):
        bce     = F.binary_cross_entropy_with_logits(
            logits, targets,
            pos_weight=self.pos_weight,
            reduction='none'
        )
        probs   = torch.sigmoid(logits)
        p_t     = probs * targets + (1 - probs) * (1 - targets)
        focal_w = (1 - p_t) ** self.gamma
        return (focal_w * bce).mean()


# Evaluation ---------------------------------------------------------------

LABEL_NAMES = [
    "Aneurysm Present",
    "Left Infraclinoid ICA",
    "Right Infraclinoid ICA",
    "Left Supraclinoid ICA",
    "Right Supraclinoid ICA",
    "Left MCA",
    "Right MCA",
    "Anterior Communicating",
    "Left ACA",
    "Right ACA",
    "Left Posterior Communicating",
    "Right Posterior Communicating",
    "Basilar Tip",
    "Other Posterior",
]


def evaluate(model, loader, device):
    """
    Runs model on validation set.
    Aggregates slice predictions to patient level via max pooling.
    """
    model.eval()
    patient_probs  = defaultdict(lambda: defaultdict(list))
    patient_labels = {}

    with torch.no_grad():
        for imgs, labels, pids in loader:
            imgs   = imgs.to(device)
            logits = model(imgs)
            probs  = torch.sigmoid(logits).cpu().numpy()

            for i, pid in enumerate(pids):
                for j in range(14):
                    patient_probs[pid][j].append(float(probs[i, j]))
                if pid not in patient_labels:
                    patient_labels[pid] = labels[i].numpy()

    patient_max_probs = {
        pid: np.array([max(patient_probs[pid][j]) for j in range(14)])
        for pid in patient_probs
    }

    pids_list  = list(patient_labels.keys())
    all_probs  = np.stack([patient_max_probs[p] for p in pids_list])
    all_labels = np.stack([patient_labels[p]    for p in pids_list])

    aurocs = {}
    for j, name in enumerate(LABEL_NAMES):
        y_true = all_labels[:, j]
        y_pred = all_probs[:,  j]
        if y_true.sum() == 0 or y_true.sum() == len(y_true):
            aurocs[name] = None
            continue
        aurocs[name] = float(roc_auc_score(y_true, y_pred))

    valid = [v for v in aurocs.values() if v is not None]
    aurocs["__mean__"] = float(np.mean(valid))
    return aurocs, all_probs, all_labels


# Training loop -------------------------------------------------------------

def train(n_epochs=20, batch_size=16, unfreeze_epoch=3,
          lr_head=1e-3, lr_backbone=1e-4, resume_from=None,
          accumulation_steps=4):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB")

    train_loader, val_loader, _, _ = build_dataloaders(batch_size=batch_size)

    model = AneurysmDetector(n_outputs=14, dropout=0.4).to(device)

    # Resume from checkpoint ---------------------------------------------
    start_epoch = 1
    best_auroc  = 0.0
    if resume_from is not None:
        checkpoint  = torch.load(resume_from, map_location=device)
        model.load_state_dict(checkpoint["model_state"])
        best_auroc  = checkpoint["auroc"]
        start_epoch = checkpoint["epoch"] + 1
        print(f"Resuming from {resume_from}")
        print(f"  Previous epoch: {checkpoint['epoch']}")
        print(f"  Previous AUROC: {checkpoint['auroc']:.4f}")
        print(f"  Starting from epoch: {start_epoch}")
        model.unfreeze()

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable params: {n_params:,}")

    # Pos weights --------------------------------------------------------------
    print("\nComputing pos_weights from training data...")
    all_train_labels = []
    for _, labels, _ in train_loader:
        all_train_labels.append(labels.numpy())
    all_train_labels = np.vstack(all_train_labels)

    n_pos       = all_train_labels.sum(axis=0)
    n_neg       = len(all_train_labels) - n_pos
    pw          = np.clip(n_neg / np.maximum(n_pos, 1), 1.0, 20.0)
    pos_weights = torch.tensor(pw, dtype=torch.float32).to(device)

    print("Pos weights per label:")
    for name, w in zip(LABEL_NAMES, pw):
        print(f"  {name:<35s}: {w:.1f}")

    # Loss, optimizer, scheduler -------------------------------------------
    criterion = FocalLoss(gamma=2.0, pos_weight=pos_weights)

    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr_head, weight_decay=1e-4
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=2
    )
    scaler = torch.amp.GradScaler('cuda')

    history = {
        "train_loss": [], "val_mean_auroc": [],
        "val_overall_auroc": [], "epoch_times": [],
    }
    no_improve = 0
    patience = 8

    optimizer.zero_grad()

    # Epoch loop ---------------------------------------------------------
    for epoch in range(start_epoch, start_epoch + n_epochs):
        t0 = time.time()

        if epoch == unfreeze_epoch and resume_from is None:
            model.unfreeze()
            # Add backbone params to EXISTING optimizer
            # This preserves momentum history for the head
            # Backbone gets a new param group with low LR
            optimizer.add_param_group({
                "params": model.backbone.features.parameters(),
                "lr": lr_backbone,
                "weight_decay": 1e-4
            })
            print(f"Added backbone to optimizer with lr={lr_backbone}")
            print(f"Trainable params (all): "
                f"{sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

        # Training pass
        model.train()
        train_loss, n_batches = 0.0, 0

        for batch_idx, (imgs, labels, _) in enumerate(train_loader):
            imgs   = imgs.to(device)
            labels = labels.to(device)

            # optimizer.zero_grad()
            with torch.amp.autocast('cuda'):
                logits = model(imgs)
                loss   = criterion(logits, labels) / accumulation_steps

            scaler.scale(loss).backward()
            if (batch_idx + 1) % accumulation_steps == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

            # scaler.step(optimizer)
            # scaler.update()

            train_loss += loss.item() * accumulation_steps #un-scale for logging
            n_batches  += 1

            if batch_idx % 100 == 0:
                print(f"  Epoch {epoch} [{batch_idx:4d}/{len(train_loader)}]"
                      f" loss={loss.item() * accumulation_steps:.4f}")

        avg_loss = train_loss / n_batches

        # Validation pass
        aurocs, _, _  = evaluate(model, val_loader, device)
        mean_auroc    = aurocs["__mean__"]
        overall_auroc = aurocs.get("Aneurysm Present", 0.0) or 0.0
        elapsed       = time.time() - t0

        print(f"\nEpoch {epoch}/{start_epoch+n_epochs-1} | "
              f"loss={avg_loss:.4f} | "
              f"overall_AUROC={overall_auroc:.4f} | "
              f"mean_AUROC={mean_auroc:.4f} | "
              f"time={elapsed/60:.1f}min")

        if epoch % 2 == 0:
            print("  Per-label AUROC:")
            for name, score in aurocs.items():
                if name.startswith("__"):
                    continue
                s = f"{score:.4f}" if score is not None else "N/A"
                print(f"    {name:<35s}: {s}")

        history["train_loss"].append(avg_loss)
        history["val_mean_auroc"].append(mean_auroc)
        history["val_overall_auroc"].append(overall_auroc)
        history["epoch_times"].append(elapsed)

        scheduler.step(mean_auroc)

        if overall_auroc > best_auroc:
            best_auroc = overall_auroc
            no_improve = 0
            torch.save({
                "epoch":       epoch,
                "model_state": model.state_dict(),
                "auroc":       best_auroc,
                "mean_auroc":  mean_auroc,
            }, "best_model.pth")
            print(f"  Saved best model (overall AUROC: {best_auroc:.4f}, "
                  f"mean: {mean_auroc:.4f})")
        else:
            no_improve += 1
            print(f"No improvement for {no_improve}/{patience} epochs")
            if no_improve >= patience:
                print(f"\nEarly stopping triggered at epoch {epoch}")
                break


    plot_training(history, n_epochs)
    save_results(aurocs, history)
    print(f"\nTraining complete.")
    print(f"Best overall AUROC: {best_auroc:.4f}")
    print(f"Avg time/epoch:  {np.mean(history['epoch_times'])/60:.1f} min")


# Plotting & results --------------------------------------------------

def plot_training(history, n_epochs):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epochs, history["train_loss"],
                 "o-", color="steelblue", label="Train loss")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")
    axes[0].set_title("Training loss")
    axes[0].legend(); axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, history["val_overall_auroc"],
                 "o-", color="tomato", label="Overall AUROC")
    axes[1].plot(epochs, history["val_mean_auroc"],
                 "s--", color="steelblue", label="Mean per-location AUROC")
    axes[1].axhline(0.5, color="gray", linestyle=":",
                    linewidth=0.8, label="Random baseline")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("AUROC")
    axes[1].set_title("Validation metrics")
    axes[1].set_ylim(0.4, 1.0)
    axes[1].legend(); axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("training_curves.png", dpi=150)
    print("Saved: training_curves.png")


def save_results(aurocs, history):
    with open("results.txt", "w") as f:
        f.write("=== Final Validation Results ===\n\n")
        f.write(f"Overall AUROC (Aneurysm Present): "
                f"{aurocs.get('Aneurysm Present', 'N/A')}\n")
        f.write(f"Mean per-location AUROC: {aurocs['__mean__']:.4f}\n\n")
        f.write("Per-location AUROC:\n")
        for name, score in aurocs.items():
            if name.startswith("__"):
                continue
            s = f"{score:.4f}" if score is not None else "N/A"
            f.write(f"  {name:<40s}: {s}\n")
    print("Saved: results.txt")


def main(argv):
    train(
        n_epochs       = 30,
        batch_size     = 8,
        unfreeze_epoch = 4,
        lr_head        = 1e-3,
        lr_backbone    = 5e-5,
        resume_from    = None,    # fresh start with focal loss
        accumulation_steps = 4
    )


if __name__ == "__main__":
    main(sys.argv)