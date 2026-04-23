# gradcam.py
# Generates Grad-CAM visualizations for the trained model.
# Follows after training is complete (best_model.pth must exist).
#
# Usage:
#   python3 gradcam.py
#
# Output:
#   gradcam_results.png   ← grid of CT slices with heatmap overlays

import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import torch
import torch.nn.functional as F
from pathlib import Path
from PIL import Image
import torchvision.transforms as T

from train import AneurysmDetector, LABEL_NAMES
from dataset import build_dataloaders, PROCESSED_DIR

class GradCAM:
    """
    Attaches hooks to the last convolutional block of EfficientNet-B3
    to capture activations and gradients during forward/backward passes.

    Why the last conv layer?
    Earlier layers detect low-level features (edges, textures).
    The last conv layer detects high-level features most relevant
    to the final prediction — this is where spatial information
    about "where is the aneurysm" is most concentrated before
    being collapsed by global average pooling.
    """

    def __init__(self, model):
        self.model       = model
        self.activations = None
        self.gradients   = None

        # EfficientNet-B3 last conv block is features[-1]
        target = model.backbone.features[-1]

        # Forward hook: runs after the layer computes its output
        # Captures the feature maps (activations)
        target.register_forward_hook(self._save_activations)

        # Backward hook: runs during backprop
        # Captures the gradients flowing through this layer
        target.register_full_backward_hook(self._save_gradients)

    def _save_activations(self, module, input, output):
        # output shape: [batch, C, h, w]
        # C = number of channels, h/w = spatial dimensions
        self.activations = output.detach()

    def _save_gradients(self, module, grad_input, grad_output):
        # grad_output[0] shape: [batch, C, h, w]
        self.gradients = grad_output[0].detach()

    def generate(self, img_tensor, label_idx=0):
        """
        Generates a Grad-CAM heatmap for one image.

        img_tensor: [1, 3, 300, 300] on device
        label_idx:  which output to explain (0=overall aneurysm)

        Returns:
            heatmap: numpy [H, W] in [0, 1]
            prob:    float — predicted probability for label_idx
        """
        self.model.eval()

        # Forward pass
        logits = self.model(img_tensor)         # [1, 14]
        prob   = torch.sigmoid(logits[0, label_idx]).item()

        # Backward pass on the specific label we want to explain
        self.model.zero_grad()
        logits[0, label_idx].backward()

        # Global average pooling of gradients
        # gradients: [1, C, h, w]
        # weights:   [C] — importance of each feature map channel
        weights = self.gradients[0].mean(dim=[1, 2])   # [C]

        # Weighted sum of activation maps
        # activations: [1, C, h, w]
        cam = torch.zeros(
            self.activations.shape[2:],
            device=self.activations.device
        )
        for i, w in enumerate(weights):
            cam += w * self.activations[0, i]   # [h, w]

        # ReLU: keep only positive activations
        # Negative values mean the feature suppressed this class
        # We only care about what activated the class
        cam = F.relu(cam)

        # Normalize to [0, 1]
        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()

        return cam.cpu().numpy(), prob

# Visualization -----------------------------------------------------------

def overlay_heatmap(original_gray, heatmap, alpha=0.45):
    """
    Overlays a Grad-CAM heatmap on a grayscale CT slice.

    original_gray: numpy [H, W] in [0, 1]
    heatmap:       numpy [h, w] in [0, 1] — smaller, will be resized
    alpha:         heatmap opacity (0=invisible, 1=fully opaque)

    Returns: RGB numpy [H, W, 3] in [0, 1]
    """
    H, W = original_gray.shape

    # Resize heatmap to match image
    hm_resized = np.array(
        Image.fromarray(
            (heatmap * 255).astype(np.uint8)
        ).resize((W, H), Image.BILINEAR)
    ) / 255.0

    # Apply jet colormap: blue=low attention, red=high attention
    colormap = matplotlib.colormaps["jet"]
    hm_colored    = colormap(hm_resized)[:, :, :3]   # RGB, drop alpha

    # Convert grayscale to RGB
    gray_rgb      = np.stack([original_gray] * 3, axis=-1)

    # Blend
    blended = (1 - alpha) * gray_rgb + alpha * hm_colored
    return np.clip(blended, 0, 1)


def load_slice_for_gradcam(png_path):
    """
    Loads a PNG slice and prepares two versions:
    1. original_gray: for display (not normalized)
    2. img_tensor:    for model input (normalized)
    """
    img     = Image.open(png_path).convert("L")

    # Display version — just 0 to 1
    original_gray = np.array(img, dtype=np.float32) / 255.0

    # Model input version — normalized with ImageNet stats
    img_rgb    = Image.merge("RGB", [img, img, img])
    transform  = T.Compose([
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406],
                    std= [0.229, 0.224, 0.225]),
    ])
    img_tensor = transform(img_rgb).unsqueeze(0)  # [1, 3, 300, 300]

    return original_gray, img_tensor

# Main point
def run_gradcam(model_path="best_model.pth",
                n_pos=4, n_neg=4,
                label_idx=0):
    """
    Loads the trained model and generates Grad-CAM visualizations
    for n_pos positive patients and n_neg negative patients.

    For each patient we pick the slice with the HIGHEST predicted
    probability — that's the slice the model found most suspicious,
    so it's the most interesting one to visualize.

    label_idx=0 means we explain the "Aneurysm Present" output.
    You can change this to explain specific location outputs.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model
    model      = AneurysmDetector(n_outputs=14).to(device)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    print(f"Loaded model from epoch {checkpoint['epoch']}, "
          f"AUROC={checkpoint['auroc']:.4f}")

    gradcam = GradCAM(model)

    # Get val patients from dataset
    _, val_loader, _, val_pids = build_dataloaders()

    # Load val labels
    pos_pids = []
    neg_pids = []
    for pid in val_pids:
        label = np.load(str(PROCESSED_DIR / pid / "label.npy"))
        if label[0] == 1 and len(pos_pids) < n_pos:
            pos_pids.append(pid)
        elif label[0] == 0 and len(neg_pids) < n_neg:
            neg_pids.append(pid)
        if len(pos_pids) == n_pos and len(neg_pids) == n_neg:
            break

    all_cases = [(pid, 1) for pid in pos_pids] + \
                [(pid, 0) for pid in neg_pids]

    # For each patient: find the most suspicious slice
    # then generate Grad-CAM for it
    transform = T.Compose([
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406],
                    std= [0.229, 0.224, 0.225]),
    ])

    n_cases = len(all_cases)
    fig, axes = plt.subplots(n_cases, 3, figsize=(15, n_cases * 4))
    fig.suptitle(
        f"Grad-CAM — '{LABEL_NAMES[label_idx]}'\n"
        f"Left: CT slice | Middle: Grad-CAM overlay | "
        f"Right: heatmap only",
        fontsize=13
    )

    for row, (pid, true_label) in enumerate(all_cases):
        patient_dir = PROCESSED_DIR / pid
        slices      = sorted(patient_dir.glob("slice_*.png"))

        # Find most suspicious slice for this patient
        best_prob  = -1.0
        best_slice = slices[len(slices)//2]   # fallback: middle slice

        with torch.no_grad():
            for sl_path in slices:
                img = Image.open(sl_path).convert("L")
                img_rgb = Image.merge("RGB", [img, img, img])
                t   = transform(img_rgb).unsqueeze(0).to(device)
                logit = model(t)
                prob  = torch.sigmoid(logit[0, label_idx]).item()
                if prob > best_prob:
                    best_prob  = prob
                    best_slice = sl_path

        # Generate Grad-CAM for most suspicious slice
        original_gray, img_tensor = load_slice_for_gradcam(best_slice)
        img_tensor = img_tensor.to(device)
        img_tensor.requires_grad_(True)

        heatmap, prob = gradcam.generate(img_tensor, label_idx)
        overlay       = overlay_heatmap(original_gray, heatmap)

        # Plot
        true_str = "POSITIVE" if true_label == 1 else "NEGATIVE"
        pred_str = "aneurysm" if prob >= 0.5 else "normal"

        axes[row][0].imshow(original_gray, cmap="gray")
        axes[row][0].set_title(
            f"True: {true_str}\n{best_slice.name}", fontsize=9)
        axes[row][0].axis("off")

        axes[row][1].imshow(overlay)
        axes[row][1].set_title(
            f"Grad-CAM overlay\npred={pred_str} ({prob:.2f})",
            fontsize=9)
        axes[row][1].axis("off")

        axes[row][2].imshow(heatmap, cmap="jet")
        axes[row][2].set_title("Heatmap only", fontsize=9)
        axes[row][2].axis("off")

    plt.tight_layout()
    plt.savefig("gradcam_results_run9.png", dpi=150, bbox_inches="tight")
    print("Saved: gradcam_results_run9.png")


def main(argv):
    run_gradcam(
        model_path = "best_model_run9.pth",
        n_pos      = 4,
        n_neg      = 4,
        label_idx  = 0,   # 0 = overall "Aneurysm Present"
    )


if __name__ == "__main__":
    main(sys.argv)