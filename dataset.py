# dataset.py
# Defines the PyTorch Dataset and builds train/val DataLoaders.
#
# Key design decisions made here:
# 1. One SAMPLE = one SLICE (not one patient)
#    The model sees individual 2D images, not full volumes.
#    We aggregate back to patient level during evaluation only.
#
# 2. Patient-level train/val split
#    CRITICAL: we split by patient, not by slice.
#    If we split by slice, the same patient's slices end up in both
#    train and val → the model "memorizes" that patient → falsely
#    high validation accuracy → your results are meaningless.
#
# 3. Weighted sampler for class imbalance
#    53.8% of CTA patients have aneurysms. Without weighting,
#    the model learns to predict "aneurysm present" for everything
#    and gets 53.8% accuracy while being clinically useless.

import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image
from sklearn.model_selection import train_test_split

import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T

PROCESSED_DIR = Path("processed_512")
IMG_SIZE      = 300

class AneurysmDataset(Dataset):
    """
    Loads 2D PNG slices from the preprocessed directory.
    
    Each item returned is a tuple: (image_tensor, label_tensor, patient_id)
    
    Why include patient_id?
    During evaluation we need to group slices back by patient.
    A patient has 32 slices — we take the MAX prediction score
    across all their slices as the patient-level prediction.
    This is called max pooling over the slice dimension.
    """

    def __init__(self, patient_ids, transform=None):
        """
        patient_ids: list of str — SeriesInstanceUIDs to include
        transform:   torchvision transform pipeline
        """
        self.samples   = []   # list of (png_path, label_array, patient_id)
        self.transform = transform

        for pid in patient_ids:
            patient_dir = PROCESSED_DIR / pid
            label_path  = patient_dir / "label.npy"

            if not label_path.exists():
                continue

            label = np.load(str(label_path))   # shape [14]

            for png in sorted(patient_dir.glob("slice_*.png")):
                self.samples.append((png, label, pid))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        """
        Called by DataLoader for each sample.
        
        The image is grayscale (1 channel).
        EfficientNet expects 3 channels (RGB).
        We repeat the single channel 3 times.
        This is standard practice for grayscale → pretrained model.
        It works because the pretrained features (edges, shapes,
        textures) are channel-agnostic at a fundamental level.
        """
        png_path, label, pid = self.samples[idx]

        # Load as grayscale, convert to RGB by repeating channel
        img     = Image.open(png_path).convert("L")      # grayscale
        img_rgb = Image.merge("RGB", [img, img, img])    # fake RGB

        if self.transform:
            img_tensor = self.transform(img_rgb)
        else:
            img_tensor = T.ToTensor()(img_rgb)

        label_tensor = torch.tensor(label, dtype=torch.float32)
        return img_tensor, label_tensor, pid
    
def build_dataloaders(processed_dir=PROCESSED_DIR,
                      val_split=0.2,
                      batch_size=16,
                      seed=42):
    """
    Scans processed/ for all patient folders, builds a
    patient-level stratified train/val split, and returns
    DataLoaders ready for training.

    Returns: train_loader, val_loader, train_pids, val_pids
    """
    processed_dir = Path(processed_dir)

    # Find all valid patient folders (must have label.npy)
    all_pids    = []
    all_labels  = []   # overall aneurysm present/absent for stratification

    for p in sorted(processed_dir.iterdir()):
        label_path = p / "label.npy"
        if not label_path.exists():
            continue
        label = np.load(str(label_path))
        all_pids.append(p.name)
        all_labels.append(int(label[0]))   # index 0 = Aneurysm Present

    print(f"Total patients found: {len(all_pids)}")
    print(f"  Aneurysm present: {sum(all_labels)}")
    print(f"  Aneurysm absent:  {len(all_labels) - sum(all_labels)}")

    # Patient-level stratified split
    # stratify=all_labels ensures both train and val have ~same
    # aneurysm rate — important for meaningful evaluation
    train_pids, val_pids = train_test_split(
        all_pids,
        test_size=val_split,
        stratify=all_labels,
        random_state=seed
    )

    print(f"\nTrain patients: {len(train_pids)}")
    print(f"Val patients:   {len(val_pids)}")
    print(f"Train slices:   ~{len(train_pids) * 32}")
    print(f"Val slices:     ~{len(val_pids)   * 32}")

    # Transforms ---------------------------------------------------------------
    # Training: augmentation helps the model generalize
    # We use conservative augmentations appropriate for medical images:
    # - Horizontal flip: a brain aneurysm can be on either side
    # - Small rotation: scanner positioning varies slightly
    # - Slight brightness/contrast: scanner calibration varies
    # We do NOT use:
    # - Vertical flip: would flip the brain upside down
    # - Large crops: would cut off important anatomy
    # - Color jitter: we're grayscale, so only brightness/contrast matter
    train_transform = T.Compose([
        T.RandomHorizontalFlip(p=0.5),
        T.RandomVerticalFlip(p=0.2),
        T.RandomRotation(degrees=15),
        T.RandomAffine(
            degrees=0,
            translate=(0.05, 0.05),
            scale=(0.95, 1.05)
        ),
        T.ColorJitter(
            brightness=0.15,
            contrast=0.15
        ),
        T.ToTensor(),
        T.Normalize(
            mean=[0.485, 0.456, 0.406],
            std= [0.229, 0.224, 0.225]
        ),
    ])

    val_transform = T.Compose([
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406],
                    std= [0.229, 0.224, 0.225])
    ])
    # No augmentation on val — we want consistent, reproducible evaluation

    # Datasets ---------------------------------------------------------------
    train_ds = AneurysmDataset(train_pids, transform=train_transform)
    val_ds   = AneurysmDataset(val_pids,   transform=val_transform)

    # Weighted sampler -----------------------------------------------------------
    # Problem: 53.8% positive rate means model might just predict
    # "aneurysm present" for everything.
    # Solution: weight each sample so the model sees equal numbers
    # of positive and negative patients during training.
    #
    # Weight formula:
    #   positive sample weight = 1 / n_positive_slices
    #   negative sample weight = 1 / n_negative_slices
    # This makes each class contribute equally to the loss on average.

    train_labels = [int(np.load(str(
        processed_dir / pid / "label.npy"))[0])
        for pid in train_pids]

    n_pos = sum(train_labels)
    n_neg = len(train_labels) - n_pos

    w_pos = 1.0 / (n_pos)
    w_neg = 1.0 / (n_neg)

    # Each slice inherits the weight of its patient
    sample_weights = []
    for pid, lbl in zip(train_pids, train_labels):
        n_slices = len(list((processed_dir / pid).glob("slice_*.png")))
        w        = w_pos if lbl == 1 else w_neg
        sample_weights.extend([w] * n_slices)

    sampler = torch.utils.data.WeightedRandomSampler(
        weights     = sample_weights,
        num_samples = len(sample_weights),
        replacement = True
    )

    # DataLoaders -------------------------------------------------------------------
    train_loader = DataLoader(
        train_ds,
        batch_size  = batch_size,
        sampler     = sampler,     # weighted sampler replaces shuffle=True
        num_workers = 4,           # parallel data loading
        pin_memory  = True,        # faster CPU→GPU transfer
    )
    val_loader = DataLoader(
        val_ds,
        batch_size  = batch_size * 2,   # no gradients → can use larger batch
        shuffle     = False,
        num_workers = 4,
        pin_memory  = True,
    )

    return train_loader, val_loader, train_pids, val_pids

if __name__ == "__main__":
    train_loader, val_loader, train_pids, val_pids = build_dataloaders()

    # Check one batch
    imgs, labels, pids = next(iter(train_loader))
    print(f"\nBatch check:")
    print(f"  Image tensor shape:  {imgs.shape}")
    # [16, 3, 300, 300]
    # 16=batch, 3=RGB channels, 300x300=image size

    print(f"  Label tensor shape:  {labels.shape}")
    # [16, 14]
    # 16=batch, 14=labels (1 overall + 13 locations)

    print(f"  Image value range:   "
          f"{imgs.min():.2f} to {imgs.max():.2f}")
    # roughly -2 to +2 after ImageNet normalization

    print(f"  Sample patient IDs:  {pids[0][:40]}...")
    print(f"  Sample labels:")
    for i in range(3):
        print(f"    [{i}]: aneurysm={labels[i][0]:.0f}  "
              f"locations={labels[i][1:].sum():.0f} positive")

    print(f"\nDataset sizes:")
    print(f"  Train: {len(train_loader.dataset)} slices")
    print(f"  Val:   {len(val_loader.dataset)} slices")