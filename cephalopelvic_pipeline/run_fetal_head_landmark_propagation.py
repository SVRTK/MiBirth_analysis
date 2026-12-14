"""
Stage 4 - multi-atlas fetal head landmark propagation.

Summary
-------
Five fetal-head atlases are registered to each reoriented target head with
VoxelMorph. Atlas landmarks are propagated and fused with a coordinate-wise
median. No anatomical snapping or landmark refinement is applied.

The final landmarks are also transformed from reoriented world coordinates
back to subject/original world coordinates using the rigid transform saved by
the head reorientation step, then rasterised on the original input image grid.

Inputs
------
outputs/step1_segmentation/
    <id>-seg-15label-orig.nii.gz
        Original input grid used for landmark-only output.

outputs/step3_reorientation/
    <id>-head-reoriented-t2-masked.nii.gz
    <id>-head-reoriented-labels.nii.gz
    <id>-reorientation-transform.npy
        Maps reoriented world coordinates -> subject world coordinates.

templates/head_atlases/
    Five reoriented fetal-head T2 + landmark atlases (atlas01-atlas05;
    not distributed, see templates/README.md).

network_weights/
    fetal_head_registration_model_paired_best.pth

Outputs
-------
outputs/step4_head_landmarks/
    <id>-head-roi-reoriented-regions-landmarks.nii.gz
    <id>-head-roi-reoriented-t2-masked.nii.gz
    <id>-head-landmarks-original.nii.gz
    <id>-head-qc-landmarks.csv
    <id>-head-qc-landmarks-per-atlas.csv
    <id>-head-qc-registration.csv
"""

import argparse
import csv
import re
import shutil
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from monai.losses import LocalNormalizedCrossCorrelationLoss
from monai.networks.blocks import Warp
from monai.networks.nets import VoxelMorph, VoxelMorphUNet


# =============================================================================
# Configuration
# =============================================================================

SEG_DIR = Path("outputs/step1_segmentation")
REOR_DIR = Path("outputs/step3_reorientation")
OUTPUT_DIR = Path("outputs/step4_head_landmark_propagation")

TEMPLATE_DIR = Path("templates/head_atlases")
MODEL_PATH = Path("network_weights/fetal_head_registration_model_paired_best.pth")

TEMPLATES = {
    "atlas01": (
        TEMPLATE_DIR / "atlas01_head_t2.nii.gz",
        TEMPLATE_DIR / "atlas01_head_landmarks.nii.gz",
    ),
    "atlas02": (
        TEMPLATE_DIR / "atlas02_head_t2.nii.gz",
        TEMPLATE_DIR / "atlas02_head_landmarks.nii.gz",
    ),
    "atlas03": (
        TEMPLATE_DIR / "atlas03_head_t2.nii.gz",
        TEMPLATE_DIR / "atlas03_head_landmarks.nii.gz",
    ),
    "atlas04": (
        TEMPLATE_DIR / "atlas04_head_t2.nii.gz",
        TEMPLATE_DIR / "atlas04_head_landmarks.nii.gz",
    ),
    "atlas05": (
        TEMPLATE_DIR / "atlas05_head_t2.nii.gz",
        TEMPLATE_DIR / "atlas05_head_landmarks.nii.gz",
    ),
}

HEAD_LABELS = list(range(10, 16))
LANDMARKS = [16, 17, 18, 19, 20, 21, 22, 23, 25, 26]  # 24 unused

LANDMARK_DIAMETER_MM = 12.0
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =============================================================================
# Loading
# =============================================================================

def subject_id(path):
    """Extract mibirth###### from a filename."""
    match = re.search(r"mibirth\d+", path.name)
    if not match:
        raise ValueError(f"No subject ID found in {path.name}")
    return match.group(0)


def load_t2(path):
    """Load and percentile-normalise one T2 volume to [0, 1]."""
    img = nib.load(str(path))
    data = img.get_fdata().astype(np.float32)

    lo, hi = np.percentile(data, [1, 99])

    if hi > lo:
        data = np.clip((data - lo) / (hi - lo), 0.0, 1.0)
    else:
        data = np.zeros_like(data)

    return img, data.astype(np.float32)


def load_labels(path):
    """Load a label NIfTI as int16."""
    img = nib.load(str(path))
    labels = np.rint(img.get_fdata()).astype(np.int16)
    return img, labels


def load_model():
    """Load the trained fetal-head VoxelMorph registration model."""
    backbone = VoxelMorphUNet(
        spatial_dims=3,
        in_channels=2,
        unet_out_channels=32,
        channels=(16, 32, 32, 32, 32, 32),
        final_conv_channels=(16, 16),
    )

    model = VoxelMorph(
        backbone=backbone,
        integration_steps=7,
        half_res=False,
    ).to(DEVICE)

    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
    return model


# =============================================================================
# Registration and landmark propagation
# =============================================================================

def centroid(mask):
    """Soft centroid of a warped landmark mask in voxel coordinates."""
    array = mask.detach().cpu().numpy()
    total = array.sum()

    if total < 1e-6:
        return None

    grid = np.indices(array.shape)
    return np.array([
        (grid[axis] * array).sum() / total
        for axis in range(3)
    ])


def propagate(model, atlas_t2, atlas_landmarks, target_t2, target_affine):
    """Register one atlas and propagate all fetal-head landmarks."""
    moving = torch.from_numpy(atlas_t2)[None, None].to(DEVICE)
    fixed = torch.from_numpy(target_t2)[None, None].to(DEVICE)

    landmark_warp = Warp(
        mode="bilinear",
        padding_mode="zeros",
    ).to(DEVICE)

    ncc_loss = LocalNormalizedCrossCorrelationLoss(
        spatial_dims=3,
        kernel_size=9,
    )

    with torch.no_grad():
        warped_t2, ddf = model(moving, fixed)
        local_ncc = -ncc_loss(warped_t2, fixed).item()

        points = {}

        for label in LANDMARKS:
            mask = (atlas_landmarks == label).astype(np.float32)
            mask = torch.from_numpy(mask)[None, None].to(DEVICE)

            warped = landmark_warp(mask, ddf)[0, 0]
            voxel = centroid(warped)

            if voxel is None:
                raise RuntimeError(f"Landmark {label} disappeared")

            points[label] = nib.affines.apply_affine(
                target_affine,
                voxel,
            )

    return points, local_ncc


# =============================================================================
# Coordinate transforms
# =============================================================================

def transform_point(point, transform):
    """Apply a 4x4 world-to-world transform to one 3-D point."""
    homogeneous = np.append(point, 1.0)
    return (transform @ homogeneous)[:3]


def to_subject_world(points, transform):
    """
    Transform landmarks from reoriented world to subject world.

    The saved reorientation transform already has this direction, so it is
    applied directly and is not inverted.
    """
    return {
        label: transform_point(point, transform)
        for label, point in points.items()
    }


# =============================================================================
# QC
# =============================================================================

def calculate_spread(raw):
    """
    Measure disagreement between the 5 atlas predictions.

    RMS = typical distance from the mean prediction.
    Max = largest distance from the mean prediction.
    """
    spread = {}

    for label, values in raw.items():
        points = np.asarray(values)
        distances = np.linalg.norm(
            points - points.mean(axis=0),
            axis=1,
        )

        spread[label] = {
            "rms": float(np.sqrt((distances ** 2).mean())),
            "max": float(distances.max()),
        }

    return spread


# =============================================================================
# Landmark rasterisation
# =============================================================================

def add_sphere(volume, centre_world, affine, label):
    """Draw one labelled 12 mm landmark sphere into a volume."""
    radius = LANDMARK_DIAMETER_MM / 2.0
    centre_voxel = nib.affines.apply_affine(
        np.linalg.inv(affine),
        centre_world,
    )

    radius_voxel = np.ceil(
        radius / nib.affines.voxel_sizes(affine)
    ).astype(int)

    lo = np.maximum(
        np.floor(centre_voxel).astype(int) - radius_voxel,
        0,
    )
    hi = np.minimum(
        np.ceil(centre_voxel).astype(int) + radius_voxel,
        np.array(volume.shape) - 1,
    )

    i, j, k = np.meshgrid(
        np.arange(lo[0], hi[0] + 1),
        np.arange(lo[1], hi[1] + 1),
        np.arange(lo[2], hi[2] + 1),
        indexing="ij",
    )

    voxels = np.stack([i, j, k], axis=-1)
    world = nib.affines.apply_affine(affine, voxels)
    inside = np.linalg.norm(world - centre_world, axis=-1) <= radius

    region = volume[
        lo[0]:hi[0] + 1,
        lo[1]:hi[1] + 1,
        lo[2]:hi[2] + 1,
    ]
    region[inside] = label


# =============================================================================
# CSV outputs
# =============================================================================

def save_landmark_qc_csv(
    path,
    reoriented_points,
    subject_points,
    spread,
    reoriented_affine,
    original_affine,
):
    """Save final landmarks with original coordinates first, then reoriented ROI coordinates."""
    fields = [
        "label",
        "original_world_x_mm", "original_world_y_mm", "original_world_z_mm",
        "original_i", "original_j", "original_k",
        "head_roi_reoriented_world_x_mm",
        "head_roi_reoriented_world_y_mm",
        "head_roi_reoriented_world_z_mm",
        "head_roi_reoriented_i",
        "head_roi_reoriented_j",
        "head_roi_reoriented_k",
        "spread_rms_mm", "spread_max_mm",
    ]

    inv_reoriented = np.linalg.inv(reoriented_affine)
    inv_original = np.linalg.inv(original_affine)

    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()

        for label in LANDMARKS:
            reor_world = reoriented_points[label]
            orig_world = subject_points[label]

            reor_voxel = nib.affines.apply_affine(
                inv_reoriented,
                reor_world,
            )
            orig_voxel = nib.affines.apply_affine(
                inv_original,
                orig_world,
            )

            writer.writerow({
                "label": label,
                "original_world_x_mm": orig_world[0],
                "original_world_y_mm": orig_world[1],
                "original_world_z_mm": orig_world[2],
                "original_i": orig_voxel[0],
                "original_j": orig_voxel[1],
                "original_k": orig_voxel[2],
                "head_roi_reoriented_world_x_mm": reor_world[0],
                "head_roi_reoriented_world_y_mm": reor_world[1],
                "head_roi_reoriented_world_z_mm": reor_world[2],
                "head_roi_reoriented_i": reor_voxel[0],
                "head_roi_reoriented_j": reor_voxel[1],
                "head_roi_reoriented_k": reor_voxel[2],
                "spread_rms_mm": spread[label]["rms"],
                "spread_max_mm": spread[label]["max"],
            })


def save_per_atlas_qc_csv(path, raw_by_atlas, reoriented_affine):
    """Save every raw atlas prediction in the reoriented head ROI space."""
    fields = [
        "atlas", "label",
        "head_roi_reoriented_world_x_mm",
        "head_roi_reoriented_world_y_mm",
        "head_roi_reoriented_world_z_mm",
        "head_roi_reoriented_i",
        "head_roi_reoriented_j",
        "head_roi_reoriented_k",
    ]

    inv_affine = np.linalg.inv(reoriented_affine)

    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()

        for atlas_id, points in raw_by_atlas.items():
            for label in LANDMARKS:
                world = points[label]
                voxel = nib.affines.apply_affine(inv_affine, world)

                writer.writerow({
                    "atlas": atlas_id,
                    "label": label,
                    "head_roi_reoriented_world_x_mm": world[0],
                    "head_roi_reoriented_world_y_mm": world[1],
                    "head_roi_reoriented_world_z_mm": world[2],
                    "head_roi_reoriented_i": voxel[0],
                    "head_roi_reoriented_j": voxel[1],
                    "head_roi_reoriented_k": voxel[2],
                })


def save_registration_qc_csv(path, qc):
    """Save one local NCC registration score per atlas."""
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["atlas", "local_ncc"],
        )
        writer.writeheader()
        writer.writerows(qc)


# =============================================================================
# NIfTI outputs
# =============================================================================

def save_reoriented_landmarks(subject, labels_img, target_labels, points):
    """Save head regions plus final landmarks in reoriented space."""
    output = np.where(
        np.isin(target_labels, HEAD_LABELS),
        target_labels,
        0,
    ).astype(np.int16)

    for label in LANDMARKS:
        add_sphere(output, points[label], labels_img.affine, label)

    header = labels_img.header.copy()
    header.set_data_dtype(np.int16)

    path = OUTPUT_DIR / f"{subject}-head-roi-reoriented-regions-landmarks.nii.gz"
    nib.save(
        nib.Nifti1Image(output, labels_img.affine, header),
        str(path),
    )


def save_original_landmarks(subject, points):
    """Save landmark spheres only on the original input image grid."""
    reference_path = SEG_DIR / f"{subject}-seg-15label-orig.nii.gz"

    if not reference_path.exists():
        raise FileNotFoundError(
            f"Missing original-space reference: {reference_path}"
        )

    reference = nib.load(str(reference_path))
    output = np.zeros(reference.shape[:3], dtype=np.int16)

    for label in LANDMARKS:
        add_sphere(output, points[label], reference.affine, label)

    header = reference.header.copy()
    header.set_data_dtype(np.int16)

    path = OUTPUT_DIR / f"{subject}-head-landmarks-original.nii.gz"
    nib.save(
        nib.Nifti1Image(output, reference.affine, header),
        str(path),
    )

    return reference.affine


# =============================================================================
# Atlas loading
# =============================================================================

def load_templates():
    """Load and validate all five fetal-head atlases."""
    templates = {}

    for atlas_id, (t2_path, landmark_path) in TEMPLATES.items():
        if not t2_path.exists() or not landmark_path.exists():
            raise FileNotFoundError(
                f"Missing fetal head atlas {atlas_id} in {TEMPLATE_DIR}. The atlases contain "
                "participant data and are not distributed with the code; see templates/README.md."
            )

        t2_img, t2 = load_t2(t2_path)
        landmark_img, landmarks = load_labels(landmark_path)

        if t2.shape != landmarks.shape:
            raise ValueError(
                f"{atlas_id}: T2 and landmark shapes do not match"
            )

        if not np.allclose(t2_img.affine, landmark_img.affine):
            raise ValueError(
                f"{atlas_id}: T2 and landmark affines do not match"
            )

        missing = [
            label
            for label in LANDMARKS
            if label not in np.unique(landmarks)
        ]

        if missing:
            raise ValueError(
                f"{atlas_id}: missing landmarks {missing}"
            )

        templates[atlas_id] = {
            "t2": t2,
            "landmarks": landmarks,
        }

    return templates


# =============================================================================
# Process one subject
# =============================================================================

def process(t2_path, model, templates):
    subject = subject_id(t2_path)
    print(subject)

    labels_path = REOR_DIR / f"{subject}-head-reoriented-labels.nii.gz"
    transform_path = REOR_DIR / f"{subject}-reorientation-transform.npy"
    original_ref_path = SEG_DIR / f"{subject}-seg-15label-orig.nii.gz"

    if not labels_path.exists():
        raise FileNotFoundError(f"Missing segmentation: {labels_path}")

    if not transform_path.exists():
        raise FileNotFoundError(
            f"Missing reorientation transform: {transform_path}"
        )

    if not original_ref_path.exists():
        raise FileNotFoundError(
            f"Missing original-space reference: {original_ref_path}"
        )

    t2_img, target_t2 = load_t2(t2_path)
    labels_img, target_labels = load_labels(labels_path)

    if target_t2.shape != target_labels.shape:
        raise ValueError(
            f"{subject}: T2 and segmentation shapes do not match"
        )

    if not np.allclose(t2_img.affine, labels_img.affine):
        raise ValueError(
            f"{subject}: T2 and segmentation affines do not match"
        )

    raw = {label: [] for label in LANDMARKS}
    raw_by_atlas = {}
    registration_qc = []

    # ----- 1. Register each atlas and propagate its landmarks -----
    for atlas_id, atlas in templates.items():
        points, local_ncc = propagate(
            model,
            atlas["t2"],
            atlas["landmarks"],
            target_t2,
            t2_img.affine,
        )

        raw_by_atlas[atlas_id] = points

        for label in LANDMARKS:
            raw[label].append(points[label])

        registration_qc.append({
            "atlas": atlas_id,
            "local_ncc": local_ncc,
        })

        print(f"  {atlas_id} -> local NCC {local_ncc:.4f}")

    # ----- 2. Median fusion + inter-atlas QC -----
    spread = calculate_spread(raw)

    final = {
        label: np.median(np.asarray(raw[label]), axis=0)
        for label in LANDMARKS
    }

    median_spread = np.median([
        spread[label]["rms"]
        for label in LANDMARKS
    ])
    worst = max(
        spread,
        key=lambda label: spread[label]["rms"],
    )

    print(
        f"  spread: median {median_spread:.2f} mm, "
        f"worst label {worst} at {spread[worst]['rms']:.2f} mm"
    )

    # ----- 3. Map final landmarks back to subject/original world space -----
    reorientation_transform = np.load(transform_path)
    subject_points = to_subject_world(
        final,
        reorientation_transform,
    )

    # ----- 4. Save NIfTI outputs -----
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Keep the masked reoriented T2 beside the landmark outputs.
    masked_t2_output = (
        OUTPUT_DIR /
        f"{subject}-head-roi-reoriented-t2-masked.nii.gz"
    )
    shutil.copy2(t2_path, masked_t2_output)

    save_reoriented_landmarks(
        subject,
        labels_img,
        target_labels,
        final,
    )

    original_affine = save_original_landmarks(
        subject,
        subject_points,
    )

    # ----- 5. Save QC CSV outputs -----
    save_landmark_qc_csv(
        OUTPUT_DIR / f"{subject}-head-qc-landmarks.csv",
        final,
        subject_points,
        spread,
        labels_img.affine,
        original_affine,
    )

    save_per_atlas_qc_csv(
        OUTPUT_DIR / f"{subject}-head-qc-landmarks-per-atlas.csv",
        raw_by_atlas,
        labels_img.affine,
    )

    save_registration_qc_csv(
        OUTPUT_DIR / f"{subject}-head-qc-registration.csv",
        registration_qc,
    )

    print("  saved\n")


# =============================================================================
# Main
# =============================================================================

def find_targets(wanted=None):
    """Find reoriented masked fetal-head T2 volumes."""
    targets = sorted(
        REOR_DIR.glob("*-head-reoriented-t2-masked.nii.gz")
    )

    if wanted:
        targets = [
            path
            for path in targets
            if subject_id(path) in wanted
        ]

    return targets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "subjects",
        nargs="*",
        help="Subject IDs, or omit to process all subjects.",
    )
    args = parser.parse_args()

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    templates = load_templates()
    model = load_model()
    targets = find_targets(args.subjects)

    if not targets:
        raise FileNotFoundError(
            f"No inference T2 images found in {REOR_DIR}"
        )

    print(f"Device: {DEVICE}")
    print(f"Atlases: {len(templates)}")
    print(f"Landmarks: {LANDMARKS}")
    print(f"Sphere diameter: {LANDMARK_DIAMETER_MM} mm")
    print("Landmark refinement: none")
    print("Original-space output: enabled\n")

    for target in targets:
        process(
            target,
            model,
            templates,
        )

    print(f"Done. Outputs in {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
