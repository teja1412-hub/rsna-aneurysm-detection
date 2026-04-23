# Intracranial Aneurysm Detection and Localization

A deep learning pipeline for automated detection and anatomical localization of intracranial aneurysms from CT Angiography (CTA) brain scans, built on the RSNA 2025 challenge dataset.

---

## The Problem

Intracranial aneurysms affect ~3.2% of the global population. Up to 50% are discovered only after rupture, which carries 30% immediate mortality. Early detection requires radiologists to manually scroll through 200-800 CT slices per patient looking for subtle vessel bulges as small as 1-2mm — a tedious, fatigue-prone task with high stakes.

This project applies transfer learning to automate that detection across 13 anatomical vessel locations in the brain's Circle of Willis.

---

## Dataset

**RSNA 2025 Intracranial Aneurysm Detection** — the largest publicly available annotated aneurysm dataset:
- 4,348 patients across 18 institutions on 5 continents
- Annotated by 60 expert radiologists
- CTA, MRA, and conventional MRI modalities
- 13 anatomical location labels per patient

We use the CTA subset: **1,808 patients, 53.8% positive rate**.

---

## Approach

### Why 2D Instead of 3D

3D volumetric models (used by competition winners) require 24-40GB VRAM and days of training on multi-GPU clusters. We solve this on a single consumer GPU (RTX 5060, 8GB) by treating the problem as 2D multi-label classification with patient-level aggregation.

### Pipeline

    Raw DICOM files
         ↓  HU conversion + vessel windowing (center=80, width=200)
    Normalized 2D axial slices
         ↓  Uniform sampling — 32 slices per patient (10%-90% depth)
    Preprocessed PNGs (300×300 or 512×512)
         ↓  EfficientNet-B3 (ImageNet pretrained, custom 14-output head)
    Per-slice predictions [14]
         ↓  Max pooling across 32 slices per patient
    Patient-level probabilities [14]
         ↓  AUROC evaluation + Grad-CAM interpretability

### Model

EfficientNet-B3 pretrained on ImageNet with a custom classification head:

    [EfficientNet-B3 backbone — 1536 features]
    → Dropout(0.4) → Linear(1536→256) → ReLU → Dropout(0.2) → Linear(256→14)

14 outputs: 1 overall presence label + 13 anatomical location labels.

### Training Strategy

Two-phase training with a key engineering insight:

- **Phase 1 (epochs 1-2):** Head only, backbone frozen — prevents random gradients from destroying pretrained features
- **Phase 2 (epoch 3+):** Full fine-tuning using `optimizer.add_param_group()` — **critical**: adding backbone parameters to the existing optimizer preserves momentum history, avoiding the AUROC degradation that occurs when creating a new optimizer at unfreeze time

Additional components:
- **Focal Loss** (γ=2) — down-weights easy examples, focuses learning on hard/rare cases
- **Per-label pos_weight** — handles severe class imbalance (8:1 ratio between most and least common location)
- **Weighted random sampler** — balanced positive/negative sampling per epoch
- **Early stopping** — patience=5 epochs on overall AUROC
- **Mixed precision training** — ~30% speedup via `torch.amp.autocast`

---

## Results

### Best Model (Run 6 — Focal Loss + Augmentation + Optimizer Fix)

| Metric | Value |
|---|---|
| Overall AUROC (Aneurysm Present) | 0.6625 |
| Overall AUROC with TTA + mean pooling (Run 6) | 0.6815 |
| **Overall AUROC with TTA + mean pooling (Run 9 — best)** | **0.6958** |
| Mean per-location AUROC (Run 9) | 0.6013 |

Run 9 (512×512 with gradient accumulation) achieved our best overall AUROC of 0.6958, a +0.014 improvement over Run 6. Mean pooling across slices consistently outperforms max pooling by ~1.6 AUROC points.

### Per-Location AUROC (Run 9, TTA + mean pooling)

| Location | Cases | AUROC |
|---|---|---|
| Right Posterior Communicating | 101 | **0.782** |
| Basilar Tip | 110 | **0.711** |
| Left Posterior Communicating | 86 | 0.697 |
| Right Infraclinoid ICA | 98 | 0.691 |
| Left MCA | 219 | 0.628 |
| Anterior Communicating | 363 | 0.637 |
| Aneurysm Present (overall) | 973 | 0.696 |
| Right ACA | 56 | 0.595 |
| Left ACA | 46 | 0.559 |
| Right MCA | 294 | 0.539 |
| Right Supraclinoid ICA | 278 | 0.525 |
| Left Supraclinoid ICA | 330 | 0.507 |
| Other Posterior | 113 | 0.494 |
| Left Infraclinoid ICA | 78 | 0.358 |

Performance correlates with training data availability but not perfectly — Left ACA (46 cases) outperforms Anterior Communicating (363 cases), suggesting anatomical distinctiveness matters as much as case count.

---

## Training Iterations

Six systematic training runs with documented improvements:

| Run | Key Change | Best Overall AUROC | Finding |
|---|---|---|---|
| 1 | Baseline BCELoss | 0.706 | AUROC peaked early, still declining at epoch 10 |
| 2 | Lower learning rate | 0.640 | Head-only warmup too slow |
| 3 | CT-specific normalization | 0.640 | ImageNet stats work fine — black background skews all-pixel mean |
| 4 | Focal loss | 0.630 | Batch variance dropped dramatically; unfreeze crash persisted |
| 5 | Optimizer momentum fix | 0.678 | First run where AUROC improved at unfreeze |
| 6 | + Augmentation + early stopping | **0.663** | Mean AUROC 0.611 — highest across all runs |
| 7 | 512×512 resolution, batch=8 | 0.633 | Head warmup failed — epoch 2 AUROC 0.63 then crashed; patience=5 too short for recovery |
| 8 | 512×512 + lower backbone LR + patience=8 | 0.527 | Head never warmed up — epoch 2 AUROC only 0.53; batch size 8 too noisy for stable gradient estimates |
| 9 | 512×512 + gradient accumulation (eff. batch 32) | **0.695** (TTA+mean pool) | Head warmed up properly (epoch 1: 0.637); best overall result |

**Key engineering insight discovered at Run 5:** Creating a new optimizer at backbone unfreeze destroys accumulated momentum, causing 2-3 epochs of AUROC degradation. Using `optimizer.add_param_group()` preserves head momentum while adding backbone parameters — eliminating the crash.

---

## Interpretability

Grad-CAM heatmaps reveal where the model focuses when predicting aneurysm presence:

- Posterior circulation vessel regions highlighted in anatomically correct locations (consistent with Basilar tip and Posterior Communicating artery aneurysm sites)
- Skull boundary attention observed — a known artifact of CT-based models where consistent skull morphology serves as a partial proxy feature
- False positives on negative patients cluster near the decision boundary (0.52-0.61), suggesting threshold calibration rather than fundamental model confusion

ROC curve analysis shows the model achieves 0.77 sensitivity at 0.20 FPR for Right Posterior Communicating artery aneurysms — clinically meaningful at moderate operating points.

---

## Limitations and Future Work

**Current limitations:**
- 2D approach loses 3D spatial context — aneurysms span 2-5 consecutive slices
- Uniform slice sampling includes non-brain slices (neck, skull base)
- Rare locations with <60 training cases approach random performance
- Results reported on validation set only (no independent test set)

**What would improve results:**
- 512×512 input with gradient accumulation was successfully implemented in Run 9, achieving AUROC 0.6958 — the best result overall
- Deep learning-based anatomical landmark detection for slice selection — HU-based scoring was attempted during exploration and failed because muscle tissue (40-80 HU) is indistinguishable from brain tissue by HU value alone
- Medical imaging pretrained weights (RadImageNet vs ImageNet)
- 2.5D input — stack 3 consecutive slices as RGB channels for depth context without full 3D processing
- 3D volumetric approach with adequate compute
- Cross-validation across 5 folds for robust evaluation

---

## Setup

**Requirements:** WSL2 / Linux, Python 3.12+, NVIDIA GPU (8GB+ VRAM)

**Note for RTX 50-series (Blackwell):** Requires PyTorch nightly — stable release does not support sm_120 architecture.

```bash
# PyTorch nightly (RTX 5060/5070/5080/5090)
pip install --pre torch torchvision \
    --index-url https://download.pytorch.org/whl/nightly/cu128

# All other dependencies
pip install pydicom scikit-learn tqdm opencv-python-headless \
    matplotlib pandas numpy Pillow
```

---

## Usage

```bash
# 1. Download dataset (accept data agreement at kaggle.com first)
kaggle competitions download -c rsna-intracranial-aneurysm-detection
unzip rsna-intracranial-aneurysm-detection.zip \
    -d rsna-intracranial-aneurysm-detection

# 2. Preprocess DICOMs to PNGs (~3-4 hours)
python3 preprocess.py

# 3. Verify dataset
python3 dataset.py

# 4. Train (~8-15 hours depending on GPU)
python3 train.py

# 5. Grad-CAM visualization
python3 gradcam.py

# 6. TTA evaluation + ROC curves
python3 evaluate.py
```

---

## Project Structure

    rsna-aneurysm-detection/
    ├── explore.ipynb          Data exploration — slice analysis, windowing,
    │                          class balance, demographic distributions
    ├── preprocess.py          DICOM → HU → windowing → PNG (run once)
    ├── dataset.py             PyTorch Dataset, patient-level splits,
    │                          weighted sampling, augmentation
    ├── train.py               Two-phase training, focal loss, early stopping
    ├── gradcam.py             Grad-CAM heatmap visualization
    ├── evaluate.py            TTA evaluation, ROC curves, AUROC bar chart
    └── docs/
        └── knowledge.md       Complete project knowledge document

---

## Key Technical Decisions

**Vessel windowing (center=80 HU, width=200 HU):** Confirmed through visual comparison against brain and bone windows. Maps the blood HU range (-20 to +180) to full display contrast, making vessel structures maximally visible.

**Patient-level train/val split:** Slice-level splitting would leak the same patient's slices into both train and val sets, producing falsely optimistic validation accuracy. All splits are patient-level with stratification.

**Max pooling aggregation:** A patient with 32 slices gets the maximum predicted probability across all slices as their patient-level score. Clinically motivated: if any single slice shows a suspicious finding, the patient should be flagged.

**Focal loss over BCEWithLogitsLoss:** Reduced batch loss variance from 0.7-1.6 to 0.19-0.43, focusing learning on uncertain/hard examples rather than easy negatives which dominate the dataset.

---

## Acknowledgements

- RSNA, ASNR, ESNR, and SNIS for the dataset
- PyTorch and torchvision teams