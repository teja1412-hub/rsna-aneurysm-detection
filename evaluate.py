# evaluate.py
# Post-training evaluation with Test-Time Augmentation (TTA)
# and ROC curve plotting.
#
# Follows after training:
#   python3 evaluate.py
#
# Output:
#   tta_results.txt       ← per-label AUROC with TTA
#   roc_curves.png        ← ROC curve plot
#   auroc_bar.png         ← per-location AUROC bar chart

import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
from collections import defaultdict

import torch
import torchvision.transforms as T
from sklearn.metrics import roc_auc_score, roc_curve

from train import AneurysmDetector, LABEL_NAMES
from dataset import PROCESSED_DIR, build_dataloaders


# TTA Evaluation --------------------------------------------------------------------

def evaluate_with_tta(model, val_pids, device, n_aug=8):
    """
    Test-Time Augmentation evaluation.

    Instead of going through the DataLoader (which is awkward to augment),
    we directly load PNGs from disk and apply random augmentations n_aug times.
    For each patient, each slice gets n_aug predictions averaged together,
    then we max-pool across slices to get the patient-level prediction.

    Why TTA helps:
    The model has some uncertainty at inference time. Running the same image
    through slightly different augmented versions and averaging reduces that
    uncertainty — it's like getting n_aug opinions and averaging them.
    Typically adds 2-4 AUROC points for free.
    """
    # Standard transform (no augmentation) for baseline
    base_transform = T.Compose([
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406],
                    std= [0.229, 0.224, 0.225]),
    ])

    # Augmented transform for TTA
    tta_transform = T.Compose([
        T.RandomHorizontalFlip(p=0.5),
        T.RandomRotation(degrees=10),
        T.ColorJitter(brightness=0.1, contrast=0.1),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406],
                    std= [0.229, 0.224, 0.225]),
    ])

    model.eval()
    patient_max_probs = {}
    patient_labels    = {}

    print(f"Running TTA evaluation ({n_aug} augmentations per slice)...")
    print(f"Processing {len(val_pids)} validation patients...")

    for i, pid in enumerate(val_pids):
        if i % 50 == 0:
            print(f"  {i}/{len(val_pids)} patients done...")

        patient_dir = PROCESSED_DIR / pid
        label_path  = patient_dir / "label.npy"

        if not label_path.exists():
            continue

        label = np.load(str(label_path))   # [14]
        patient_labels[pid] = label

        slices = sorted(patient_dir.glob("slice_*.png"))
        # slice_max_probs = [np.zeros(14)]
        slice_all_probs = []

        for sl_path in slices:
            img     = Image.open(sl_path).convert("L")
            img_rgb = Image.merge("RGB", [img, img, img])

            # Run n_aug augmented versions + 1 original
            aug_probs = []

            # Original (no augmentation)
            t = base_transform(img_rgb).unsqueeze(0).to(device)
            with torch.no_grad():
                p = torch.sigmoid(model(t)).cpu().numpy()[0]
            aug_probs.append(p)

            # n_aug augmented versions
            for _ in range(n_aug):
                t = tta_transform(img_rgb).unsqueeze(0).to(device)
                with torch.no_grad():
                    p = torch.sigmoid(model(t)).cpu().numpy()[0]
                aug_probs.append(p)

            # Average across augmentations for this slice
            slice_avg = np.mean(aug_probs, axis=0)   # [14]
            slice_all_probs.append(slice_avg)

            # Max pool across slices
            # slice_max_probs = np.maximum(slice_max_probs, slice_avg)

        # patient_max_probs[pid] = slice_max_probs
        patient_max_probs[pid] = np.mean(slice_all_probs, axis=0)

    # Compute AUROC per label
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


# ROC Curve Plot ----------------------------------------------------------------

def plot_roc_curves(all_probs, all_labels, aurocs):
    """
    Plots ROC curves for the overall label and top locations.

    ROC curve shows the sensitivity/specificity tradeoff at every
    possible classification threshold. The area under it (AUROC)
    summarizes performance in one number.

    A perfect model hugs the top-left corner.
    A random model follows the diagonal.
    """
    # Select which labels to plot:
    # Overall + top 4 by AUROC (excluding None and __mean__)
    valid_labels = {k: v for k, v in aurocs.items()
                    if v is not None and not k.startswith("__")}
    top4 = sorted(valid_labels, key=valid_labels.get, reverse=True)[:4]
    plot_labels = ["Aneurysm Present"] + [l for l in top4
                                          if l != "Aneurysm Present"][:3]

    colors = ["tomato", "steelblue", "seagreen", "darkorange", "purple"]

    fig, ax = plt.subplots(figsize=(9, 7))

    for name, color in zip(plot_labels, colors):
        j     = LABEL_NAMES.index(name)
        y_true = all_labels[:, j]
        y_pred = all_probs[:,  j]

        if y_true.sum() == 0:
            continue

        fpr, tpr, _ = roc_curve(y_true, y_pred)
        auc         = aurocs[name]
        ax.plot(fpr, tpr, color=color, linewidth=2,
                label=f"{name}\n(AUROC={auc:.3f})")

    # Random baseline
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5,
            label="Random (AUROC=0.500)")

    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=12)
    ax.set_ylabel("True Positive Rate (Sensitivity)", fontsize=12)
    ax.set_title("ROC Curves — Aneurysm Detection by Location\n"
                 f"(Test-Time Augmentation, n_aug=8)", fontsize=12)
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    plt.tight_layout()
    plt.savefig("roc_curves_run6_meanpool.png", dpi=150)
    print("Saved: roc_curves_run6_meanpool.png")


# Per-location AUROC bar chart --------------------------------------------------------

def plot_auroc_bar(aurocs):
    """
    Horizontal bar chart of per-location AUROC.
    Color-coded: green=good (>0.70), orange=moderate (0.60-0.70), red=poor (<0.60)
    Includes mean AUROC reference line.
    """
    names, scores = [], []
    for name in LABEL_NAMES:
        score = aurocs.get(name)
        if score is not None:
            names.append(name)
            scores.append(score)

    colors = ["#2ecc71" if s >= 0.70 else
              "#f39c12" if s >= 0.60 else
              "#e74c3c" for s in scores]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(names, scores, color=colors, alpha=0.85, edgecolor="white")

    # Reference lines
    ax.axvline(0.5, color="gray", linestyle="--",
               linewidth=1, alpha=0.7, label="Random (0.50)")
    ax.axvline(aurocs["__mean__"], color="steelblue", linestyle="--",
               linewidth=1.5, label=f"Mean AUROC ({aurocs['__mean__']:.3f})")

    # Value labels on bars
    for bar, score in zip(bars, scores):
        ax.text(score + 0.005, bar.get_y() + bar.get_height()/2,
                f"{score:.3f}", va="center", fontsize=9)

    ax.set_xlabel("AUROC", fontsize=11)
    ax.set_title("Per-location AUROC — Aneurysm Detection\n"
                 "(green ≥ 0.70, orange ≥ 0.60, red < 0.60)", fontsize=11)
    ax.set_xlim(0.3, 1.05)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis="x")

    plt.tight_layout()
    plt.savefig("auroc_bar_run6_meanpool.png", dpi=150)
    print("Saved: auroc_bar_run6_meanpool.png")


# Save TTA results

def save_tta_results(aurocs):
    with open("tta_results_run6_meanpool.txt", "w") as f:
        f.write("=== TTA Evaluation Results (n_aug=8) ===\n\n")
        f.write(f"Overall AUROC (Aneurysm Present): "
                f"{aurocs.get('Aneurysm Present', 'N/A'):.4f}\n")
        f.write(f"Mean per-location AUROC: {aurocs['__mean__']:.4f}\n\n")
        f.write("Per-location AUROC:\n")
        for name in LABEL_NAMES:
            score = aurocs.get(name)
            s = f"{score:.4f}" if score is not None else "N/A"
            f.write(f"  {name:<45s}: {s}\n")
    print("Saved: tta_results_run6_meanpool.txt")


def main(argv):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load best model
    model_path = "best_model_run6.pth"
    model      = AneurysmDetector(n_outputs=14).to(device)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    print(f"Loaded model from epoch {checkpoint['epoch']}, "
          f"overall AUROC={checkpoint['auroc']:.4f}")

    # Get val patients
    _, _, _, val_pids = build_dataloaders()
    print(f"Validation patients: {len(val_pids)}")

    # TTA evaluation
    aurocs, all_probs, all_labels = evaluate_with_tta(
        model, val_pids, device, n_aug=8
    )

    # Print results
    print(f"\n=== TTA Results ===")
    print(f"Overall AUROC: {aurocs.get('Aneurysm Present', 'N/A'):.4f}")
    print(f"Mean AUROC:    {aurocs['__mean__']:.4f}")
    print(f"\nPer-location:")
    for name in LABEL_NAMES:
        score = aurocs.get(name)
        s = f"{score:.4f}" if score is not None else "N/A"
        print(f"  {name:<45s}: {s}")

    # Save and plot
    save_tta_results(aurocs)
    plot_roc_curves(all_probs, all_labels, aurocs)
    plot_auroc_bar(aurocs)

    print(f"\nAll outputs saved.")


if __name__ == "__main__":
    main(sys.argv)