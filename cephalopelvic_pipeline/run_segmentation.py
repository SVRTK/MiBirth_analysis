"""
Stage 1 — Preprocessing and segmentation.

Resamples the reconstructed T2 to 1.5 mm isotropic, pads or crops it to a
256^3 grid, and runs the 15-label AttentionUnet.

Runs on CPU. No GPU required.

Usage:
    python run_segmentation.py                    # all subjects in data/
    python run_segmentation.py mibirth999901      # one subject
    python run_segmentation.py mibirth999901 mibirth999902

Outputs, per subject, into outputs/:
    <id>-t2-256.nii.gz            resampled and padded T2
    <id>-seg-15label.nii.gz       segmentation on the same grid
    <id>-seg-15label-orig.nii.gz  segmentation mapped back to the original grid,
                                  for visual QC against the input T2
    <id>-preprocess.json          transform record, needed to map coordinates back
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import nibabel as nib
from scipy.ndimage import zoom, map_coordinates

import torch
import monai
from monai.networks.nets import AttentionUnet

import warnings
warnings.filterwarnings("ignore")


# ── Configuration ──────────────────────────────────────────────────────────
# Resolve all project paths relative to THIS script, not the terminal's
# current working directory. This makes the script robust when launched
# from VS Code, PowerShell, or another folder.
BASE_DIR = Path(__file__).resolve().parent

DATA_DIR   = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs" / "step1_segmentation"
MODEL_PATH = BASE_DIR / "network_weights" / "red_at_unet_pelvis_head_red_082026_15_lab_best_metric_model.pth"

TARGET_SPACING = 1.5       # mm, isotropic — matches the network's training data
GRID_SIZE      = 256
N_LABELS       = 15        # foreground labels; model outputs N_LABELS + 1

# CPU only. The whole 256^3 volume goes through in a single forward pass with
# no tiling, so this is memory-bound rather than compute-bound. Expect a few
# minutes and several GB of RAM per case.
DEVICE = torch.device("cpu")


# ── Preprocessing ──────────────────────────────────────────────────────────
def resample_and_pad(img, target_spacing, grid_size):
    """
    Resample to isotropic target_spacing, then centre-pad or centre-crop to
    grid_size^3.

    Returns the new data array, the new affine, and a record of what was done
    so coordinates can be mapped back later.
    """
    data    = img.get_fdata().astype(np.float32)
    spacing = np.array(img.header.get_zooms()[:3], dtype=float)

    # Resample to isotropic
    factors   = spacing / target_spacing
    resampled = zoom(data, factors, order=3)

    # Centre pad or crop each axis to grid_size
    offsets = []
    padded  = resampled
    for axis in range(3):
        n = padded.shape[axis]
        if n < grid_size:
            before = (grid_size - n) // 2
            after  = grid_size - n - before
            width  = [(0, 0)] * 3
            width[axis] = (before, after)
            padded = np.pad(padded, width, mode="constant", constant_values=0)
            offsets.append(-before)          # negative: content shifted forward
        elif n > grid_size:
            start  = (n - grid_size) // 2
            sl     = [slice(None)] * 3
            sl[axis] = slice(start, start + grid_size)
            padded = padded[tuple(sl)]
            offsets.append(start)
        else:
            offsets.append(0)

    # New affine: scale to the target spacing, then shift for the pad/crop
    affine = img.affine.copy()
    affine[:3, :3] = affine[:3, :3] @ np.diag(1.0 / factors)
    affine[:3, 3]  = affine[:3, 3] + affine[:3, :3] @ np.array(offsets, dtype=float)

    record = {
        "original_shape":   [int(s) for s in data.shape],
        "original_spacing": [float(s) for s in spacing],
        "original_affine":  img.affine.tolist(),
        "zoom_factors":     [float(f) for f in factors],
        "resampled_shape":  [int(s) for s in resampled.shape],
        "pad_crop_offsets": [int(o) for o in offsets],
        "target_spacing":   float(target_spacing),
        "grid_size":        int(grid_size),
        "final_affine":     affine.tolist(),
    }
    return padded, affine, record


def labels_to_original_space(labels, labels_affine, reference_img):
    """
    Resample a label volume back onto the reference image's grid.

    Used for visual QC only — the pipeline itself works in 256^3 space. Nearest
    neighbour throughout, so label values are never interpolated.
    """
    ref_shape = reference_img.shape[:3]

    # For each voxel of the reference grid, find where it lands in label space
    grid = np.indices(ref_shape, dtype=np.float32).reshape(3, -1)
    homogeneous = np.vstack([grid, np.ones(grid.shape[1], dtype=np.float32)])

    world = reference_img.affine @ homogeneous
    voxel = np.linalg.inv(labels_affine) @ world

    sampled = map_coordinates(
        labels.astype(np.float32), voxel[:3], order=0, mode="constant", cval=0
    )
    return np.rint(sampled).reshape(ref_shape).astype(np.int16)


# ── Segmentation ───────────────────────────────────────────────────────────
def load_model(weights_path, n_labels, device):
    model = AttentionUnet(
        spatial_dims=3,
        in_channels=1,
        out_channels=n_labels + 1,
        channels=(16, 32, 64, 128, 256),
        strides=(2, 2, 2, 2),
        kernel_size=3,
        up_kernel_size=3,
        dropout=0.2,
    )
    state = torch.load(str(weights_path), map_location=device)
    model.load_state_dict(state, strict=True)  # error if any weight does not match the model
    model.to(device)
    model.eval()
    return model


def segment(model, volume, device):
    """Whole-volume forward pass. Returns an int16 label array."""
    scaler = monai.transforms.ScaleIntensity(minv=0.0, maxv=1.0)
    scaled = scaler(torch.tensor(volume).unsqueeze(0))

    with torch.no_grad():
        logits = model(scaled.unsqueeze(0).to(device))
        labels = torch.argmax(logits, dim=1).detach().cpu()[0]

    return labels.numpy().astype(np.int16)


# ── Main ───────────────────────────────────────────────────────────────────
def subject_id_from(path):
    """Extract mibirth###### from a filename."""
    match = re.search(r"mibirth\d+", path.name)
    if not match:
        raise ValueError(f"No mibirth subject ID found in: {path.name}")
    return match.group(0)


def find_inputs(data_dir, subject_ids=None):
    """All mibirth volumes in data_dir, optionally filtered to given IDs."""
    volumes = sorted(
        p for p in data_dir.iterdir()
        if p.name.endswith((".nii", ".nii.gz")) and "mibirth" in p.name
    )
    if not subject_ids:
        return volumes

    selected = []
    for wanted in subject_ids:
        matches = [p for p in volumes if subject_id_from(p) == wanted]
        if not matches:
            raise FileNotFoundError(f"No volume found for {wanted} in {data_dir}/")
        selected.extend(matches)
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "subjects", nargs="*",
        help="Subject IDs to process, e.g. mibirth999901. Omit to process all.",
    )
    args = parser.parse_args()

    print(f"Project root : {BASE_DIR}")
    print(f"Data dir     : {DATA_DIR}")
    print(f"Output dir   : {OUTPUT_DIR}")
    print(f"Model path   : {MODEL_PATH}\n")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    inputs = find_inputs(DATA_DIR, args.subjects)
    if not inputs:
        raise FileNotFoundError(f"No NIfTI files found in {DATA_DIR}/")

    print(f"Found {len(inputs)} input volume(s)")
    print(f"Loading model from {MODEL_PATH.name}\n")
    model = load_model(MODEL_PATH, N_LABELS, DEVICE)

    for path in inputs:
        subject_id = subject_id_from(path)
        print(f"{subject_id}")

        img = nib.load(str(path))
        print(f"  input     : {img.shape}  spacing {np.round(img.header.get_zooms()[:3], 2)}")

        volume, affine, record = resample_and_pad(img, TARGET_SPACING, GRID_SIZE)
        print(f"  resampled : {volume.shape}  spacing {TARGET_SPACING}")

        t2_path = OUTPUT_DIR / f"{subject_id}-t2-256.nii.gz"
        nib.save(nib.Nifti1Image(volume, affine), str(t2_path))

        labels = segment(model, volume, DEVICE)
        present = np.unique(labels)
        print(f"  labels    : {len(present) - 1} foreground  {present[1:]}")

        seg_path = OUTPUT_DIR / f"{subject_id}-seg-15label.nii.gz"
        nib.save(nib.Nifti1Image(labels, affine), str(seg_path))

        # Original-space copy for visual QC — overlays directly on the input T2
        labels_orig = labels_to_original_space(labels, affine, img)
        orig_path = OUTPUT_DIR / f"{subject_id}-seg-15label-orig.nii.gz"
        nib.save(
            nib.Nifti1Image(labels_orig, img.affine, img.header), str(orig_path)
        )

        with open(OUTPUT_DIR / f"{subject_id}-preprocess.json", "w") as f:
            json.dump(record, f, indent=2)

        print(f"  saved     : {seg_path.name}\n")

    print(f"Done. Outputs in {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
