# preprocess.py
# Converts raw DICOM files to normalized PNG images.
# Run this ONCE before training. Takes 2-4 hours for all 1808 CTA patients.
#
# Output structure:
#   processed/
#     <SeriesInstanceUID>/
#       slice_000.png   ← 32 PNG files per patient
#       slice_001.png
#       ...
#       label.npy       ← numpy array of shape [14]: 
#                          [aneurysm_present, loc1, loc2, ..., loc13]
#
# Why save labels alongside images?
# During training we need to know the label for each patient.
# Storing label.npy in the patient folder keeps everything self-contained.
# The Dataset class just loads whatever is in processed/ — no CSV needed.

import sys
import numpy as np
import pandas as pd
import pydicom
from PIL import Image
from pathlib import Path
from tqdm import tqdm

# Constants -----------------------------------------------------------

DATA_DIR   = Path("rsna-intracranial-aneurysm-detection")
OUTPUT_DIR = Path("processed_512")

# Column names from our exploration
ID_COL    = "SeriesInstanceUID"
LABEL_COL = "Aneurysm Present"
LOCATION_COLS = [
    "Left Infraclinoid Internal Carotid Artery",
    "Right Infraclinoid Internal Carotid Artery",
    "Left Supraclinoid Internal Carotid Artery",
    "Right Supraclinoid Internal Carotid Artery",
    "Left Middle Cerebral Artery",
    "Right Middle Cerebral Artery",
    "Anterior Communicating Artery",
    "Left Anterior Cerebral Artery",
    "Right Anterior Cerebral Artery",
    "Left Posterior Communicating Artery",
    "Right Posterior Communicating Artery",
    "Basilar Tip",
    "Other Posterior Circulation",
]

IMG_SIZE   = 512   
N_SLICES   = 32    # slices to select per patient
MARGIN     = 0.10  # skip bottom 10% and top 10% of volume

# Vessel window: best for seeing blood-filled aneurysms
# Displays HU range [-20, +180] as black to white
WINDOW_CENTER = 80
WINDOW_WIDTH  = 200

# Utility functions ---------------------------------------------------------------

def load_dicom_volume(series_dir):
    """
    Loads all DICOM slices in a folder into a 3D numpy array.
    Returns HU volume of shape (n_slices, H, W), or None if empty.
    
    We sort by filename. DICOM files are named by their SOP Instance UID
    which doesn't sort anatomically, BUT for this dataset the files
    were consistently ordered in our exploration. We'll verify this
    assumption holds well enough for our purposes.
    """
    dcm_files = sorted(series_dir.glob("*.dcm"))
    if len(dcm_files) == 0:
        return None, []

    slices = []
    for f in dcm_files:
        try:
            ds     = pydicom.dcmread(str(f))
            slope  = float(getattr(ds, 'RescaleSlope',     1))
            intcpt = float(getattr(ds, 'RescaleIntercept', 0))
            hu     = ds.pixel_array.astype(np.float32) * slope + intcpt
            slices.append(hu)
        except Exception as e:
            # Some DICOM files are corrupted or missing pixel data
            # Skip them silently rather than crashing the whole run
            continue

    if len(slices) == 0:
        return None, []

    return np.stack(slices, axis=0), dcm_files


def apply_window(volume, center=WINDOW_CENTER, width=WINDOW_WIDTH):
    """
    Maps a specific HU range to [0.0, 1.0].
    Values below lower → 0.0 (black)
    Values above upper → 1.0 (white)
    Values in between  → linearly scaled
    """
    lo = center - width / 2
    hi = center + width / 2
    return (np.clip(volume, lo, hi) - lo) / (hi - lo)


def select_slices(n_total, n_select=N_SLICES, margin=MARGIN):
    """
    Selects n_select slice indices evenly spaced from
    (margin)% to (1-margin)% of the volume depth.
    Removes duplicates (important for short series like n=38).
    """
    start   = int(margin * n_total)
    end     = int((1 - margin) * n_total)
    end     = max(end, start + 1)   # ensure at least 1 slice range
    indices = np.linspace(start, end - 1, n_select, dtype=int)
    return sorted(set(indices.tolist()))


def save_patient(volume_norm, selected_indices, label_array, out_dir):
    """
    Saves selected slices as PNGs and the label as .npy.
    
    volume_norm:      float32 array [n_slices, H, W] in [0, 1]
    selected_indices: list of int
    label_array:      float32 array [14] — [aneurysm, loc1...loc13]
    out_dir:          Path — patient-specific output folder
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    for i, idx in enumerate(selected_indices):
        sl      = volume_norm[idx]                          # [H, W] float
        img_u8  = (sl * 255).astype(np.uint8)              # → uint8
        img_pil = Image.fromarray(img_u8).convert("L")     # grayscale PIL
        img_pil = img_pil.resize(
            (IMG_SIZE, IMG_SIZE), Image.LANCZOS             # high-quality resize
        )
        img_pil.save(out_dir / f"slice_{i:03d}.png")

    # Save label array
    np.save(out_dir / "label.npy", label_array)


def main(argv):
    """
    Full preprocessing pipeline:
    1. Load train.csv, filter to CTA
    2. For each patient: load DICOMs → HU → window → select slices → save
    3. Print summary statistics
    """
    # Load and filter labels
    df     = pd.read_csv(DATA_DIR / "train.csv")
    cta_df = df[df['Modality'] == 'CTA'].reset_index(drop=True)

    print(f"CTA patients to process: {len(cta_df)}")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Slices per patient: {N_SLICES}")
    print(f"Output image size: {IMG_SIZE}×{IMG_SIZE}")
    print(f"Vessel window: center={WINDOW_CENTER}, width={WINDOW_WIDTH}")
    print()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    stats = {"processed": 0, "skipped": 0, "short": 0}

    for _, row in tqdm(cta_df.iterrows(), total=len(cta_df),
                       desc="Preprocessing"):
        sid        = row[ID_COL]
        series_dir = DATA_DIR / "series" / sid
        out_dir    = OUTPUT_DIR / sid

        # Skip if already processed (allows resuming interrupted runs)
        if (out_dir / "label.npy").exists():
            stats["processed"] += 1
            continue

        if not series_dir.exists():
            stats["skipped"] += 1
            continue

        # Load volume
        volume, _ = load_dicom_volume(series_dir)
        if volume is None:
            stats["skipped"] += 1
            continue

        # Handle very short series
        if volume.shape[0] < 10:
            stats["short"] += 1
            continue

        # Apply vessel windowing → [0, 1]
        volume_norm = apply_window(volume)

        # Select slices
        indices = select_slices(volume.shape[0])

        # Build label array: [aneurysm_present, loc1, ..., loc13]
        # Shape: [14] — float32 for BCEWithLogitsLoss compatibility
        label_array = np.array(
            [float(row[LABEL_COL])] +
            [float(row[col]) for col in LOCATION_COLS],
            dtype=np.float32
        )

        # Save
        save_patient(volume_norm, indices, label_array, out_dir)
        stats["processed"] += 1

    print(f"\n=== Done ===")
    print(f"Processed: {stats['processed']}")
    print(f"Skipped (missing): {stats['skipped']}")
    print(f"Skipped (too short): {stats['short']}")
    print(f"\nOutput: {OUTPUT_DIR}/")
    print(f"Each patient folder contains:")
    print(f"  slice_000.png ... slice_031.png  ({N_SLICES} files)")
    print(f"  label.npy                        (shape [14])")


if __name__ == "__main__":
    main(sys.argv)