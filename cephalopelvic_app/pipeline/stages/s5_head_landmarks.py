"""
Stage 5 - multi-atlas fetal head landmark propagation.

Five fetal-head atlases are registered to the reoriented target head with
VoxelMorph. Atlas landmarks are propagated and fused with a coordinate-wise
median. No anatomical snapping or landmark refinement is applied.

The final landmarks are also transformed from reoriented world coordinates
back to subject/original world coordinates using the rigid transform saved by
Stage 3, then rasterised on the original input image grid.

Inputs:
    01_segmentation/<id>-seg-15label-orig.nii.gz       original grid
    03_reorientation/<id>-head-reoriented-t2-masked.nii.gz
    03_reorientation/<id>-head-reoriented-labels.nii.gz
    03_reorientation/<id>-reorientation-transform.npy  reoriented world -> subject world
    config.HEAD_ATLASES, config.HEAD_REGISTRATION_WEIGHTS
Outputs (05_head_landmarks/):
    <id>-head-roi-reoriented-regions-landmarks.nii.gz
    <id>-head-roi-reoriented-t2-masked.nii.gz          (copy of the Stage 3 masked T2)
    <id>-head-landmarks-original.nii.gz
    <id>-head-qc-landmarks.csv
    <id>-head-qc-landmarks-per-atlas.csv
    <id>-head-qc-registration.csv

Ported from run_fetal_head_landmark_propagation.py; processing unchanged.
"""

import csv
import shutil
from functools import lru_cache

import nibabel as nib
import numpy as np

from pipeline import config
from pipeline.common import add_sphere, calculate_spread, resolve_device, soft_centroid
from pipeline.paths import SubjectPaths


HEAD_LABELS = config.HEAD_LABELS
LANDMARKS = config.HEAD_LANDMARKS  # 24 unused


# =============================================================================
# Loading
# =============================================================================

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


@lru_cache(maxsize=1)
def load_model():
    """Load the trained fetal-head VoxelMorph registration model once per process."""
    import torch
    from monai.networks.nets import VoxelMorph, VoxelMorphUNet

    if not config.HEAD_REGISTRATION_WEIGHTS.exists():
        raise FileNotFoundError(f"Model not found: {config.HEAD_REGISTRATION_WEIGHTS}")
    device = resolve_device(config.HEAD_PROPAGATION_DEVICE)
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
    ).to(device)

    model.load_state_dict(torch.load(config.HEAD_REGISTRATION_WEIGHTS, map_location=device))
    model.eval()
    return model, device


@lru_cache(maxsize=1)
def load_templates():
    """Load and validate all five fetal-head atlases once per process."""
    templates = {}

    for atlas_id, (t2_path, landmark_path) in config.HEAD_ATLASES.items():
        if not t2_path.exists() or not landmark_path.exists():
            raise FileNotFoundError(
                f"Missing fetal head atlas {atlas_id} in {config.HEAD_ATLAS_DIR}. The atlases contain "
                "participant data and are not distributed with the code; see resources/templates/README.md.")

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
# Registration and landmark propagation
# =============================================================================

def propagate(model, device, atlas_t2, atlas_landmarks, target_t2, target_affine):
    """Register one atlas and propagate all fetal-head landmarks."""
    import torch
    from monai.losses import LocalNormalizedCrossCorrelationLoss
    from monai.networks.blocks import Warp

    moving = torch.from_numpy(atlas_t2)[None, None].to(device)
    fixed = torch.from_numpy(target_t2)[None, None].to(device)

    landmark_warp = Warp(
        mode="bilinear",
        padding_mode="zeros",
    ).to(device)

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
            mask = torch.from_numpy(mask)[None, None].to(device)

            warped = landmark_warp(mask, ddf)[0, 0]
            voxel = soft_centroid(warped)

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

def save_reoriented_landmarks(paths, labels_img, target_labels, points):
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

    nib.save(
        nib.Nifti1Image(output, labels_img.affine, header),
        str(paths.head_roi_reoriented_regions_landmarks),
    )


def save_original_landmarks(paths, points):
    """Save landmark spheres only on the original input image grid."""
    reference = nib.load(str(paths.seg_orig))
    output = np.zeros(reference.shape[:3], dtype=np.int16)

    for label in LANDMARKS:
        add_sphere(output, points[label], reference.affine, label)

    header = reference.header.copy()
    header.set_data_dtype(np.int16)

    nib.save(
        nib.Nifti1Image(output, reference.affine, header),
        str(paths.head_landmarks_original),
    )

    return reference.affine


# =============================================================================
# Run
# =============================================================================

def run(subject_id, paths=None):
    paths = paths or SubjectPaths(subject_id)
    paths.require(
        paths.head_reoriented_t2_masked, paths.head_reoriented_labels,
        paths.reorientation_transform, paths.seg_orig,
    )
    paths.make_stage_dir("head_landmarks")

    templates = load_templates()
    model, device = load_model()

    print(subject_id)
    print(f"  device: {device}")

    t2_img, target_t2 = load_t2(paths.head_reoriented_t2_masked)
    labels_img, target_labels = load_labels(paths.head_reoriented_labels)

    if target_t2.shape != target_labels.shape:
        raise ValueError(
            f"{subject_id}: T2 and segmentation shapes do not match"
        )

    if not np.allclose(t2_img.affine, labels_img.affine):
        raise ValueError(
            f"{subject_id}: T2 and segmentation affines do not match"
        )

    raw = {label: [] for label in LANDMARKS}
    raw_by_atlas = {}
    registration_qc = []

    # ----- 1. Register each atlas and propagate its landmarks -----
    for atlas_id, atlas in templates.items():
        points, local_ncc = propagate(
            model,
            device,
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
    reorientation_transform = np.load(paths.reorientation_transform)
    subject_points = to_subject_world(
        final,
        reorientation_transform,
    )

    # ----- 4. Save NIfTI outputs -----
    # Keep the masked reoriented T2 beside the landmark outputs.
    shutil.copy2(paths.head_reoriented_t2_masked, paths.head_landmarks_reoriented_t2_masked)

    save_reoriented_landmarks(
        paths,
        labels_img,
        target_labels,
        final,
    )

    original_affine = save_original_landmarks(
        paths,
        subject_points,
    )

    # ----- 5. Save QC CSV outputs -----
    save_landmark_qc_csv(
        paths.head_qc_landmarks,
        final,
        subject_points,
        spread,
        labels_img.affine,
        original_affine,
    )

    save_per_atlas_qc_csv(
        paths.head_qc_landmarks_per_atlas,
        raw_by_atlas,
        labels_img.affine,
    )

    save_registration_qc_csv(
        paths.head_qc_registration,
        registration_qc,
    )

    print("  saved\n")
