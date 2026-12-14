"""
Helpers shared by several stages / QC modules.

Only functions that were exact duplicates across the original scripts live
here; their code is copied unchanged so results are identical.

Origin of each function (original scripts):
    subject_id                         all scripts (subject_id / subject_id_from / subject_id_from_path)
    clean_label                        run_roi_extraction, run_biometry, run_qc_roi_extraction
    add_sphere                         run_pelvis_landmark_propagation, run_fetal_head_landmark_propagation, run_biometry
    calculate_spread                   run_pelvis_landmark_propagation, run_fetal_head_landmark_propagation
    soft_centroid                      run_pelvis_landmark_propagation, run_fetal_head_landmark_propagation (centroid)
    largest_component                  run_reorientation, run_qc_reorientation
    largest_component_centroid_world   run_reorientation, run_qc_reorientation (centroid_world)
    cohort_range                       all cohort-rule QC steps (replaces empirical_percentile; uses reference percentiles only)
    cohort_verdict                     run_qc_pelvis_propagation, run_qc_head_propagation, run_qc_reorientation
    overall_verdict                    all QC scripts (worst_verdict in run_qc_reorientation)
"""

import re
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage

from pipeline import config


# 26-connectivity used for all connected-component operations.
CONNECTIVITY = np.ones((3, 3, 3), dtype=bool)


# =============================================================================
# Subject IDs and devices
# =============================================================================

def subject_id(path):
    """Extract mibirth###### from a file path or file name."""
    name = Path(path).name
    match = re.search(config.SUBJECT_ID_PATTERN, name)
    if not match:
        raise ValueError(f"No mibirth subject ID found in: {name}")
    return match.group(0)


def resolve_device(setting):
    """Turn a config device setting ('cpu', 'cuda', 'auto') into a torch.device."""
    import torch

    if setting == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(setting)


# =============================================================================
# Label cleanup and components
# =============================================================================

def clean_label(mask, keep_ratio=config.COMPONENT_KEEP_RATIO):
    """Keep the largest component and any others close enough in size."""
    components, n = ndimage.label(mask, structure=CONNECTIVITY)
    if n <= 1:
        return mask

    sizes = np.asarray(ndimage.sum(mask, components, range(1, n + 1)), dtype=float)
    largest = sizes.max()
    keep_ids = np.where(sizes >= largest * keep_ratio)[0] + 1
    return np.isin(components, keep_ids)


def largest_component(binary):
    """Keep only the largest 26-connected component."""
    components, n = ndimage.label(binary, structure=CONNECTIVITY)
    if n <= 1:
        return binary
    sizes = ndimage.sum(binary, components, range(1, n + 1))
    return components == (np.argmax(sizes) + 1)


# =============================================================================
# Centroids (two different definitions, deliberately kept separate)
# =============================================================================

def largest_component_centroid_world(labels, value, affine):
    """
    World centroid of the largest component of one label, or None if absent.

    Used by head reorientation and its QC to build anatomical landmarks.
    """
    binary = labels == value
    if not binary.any():
        return None
    voxel = np.array(np.nonzero(largest_component(binary))).mean(axis=1)
    return (affine @ np.append(voxel, 1.0))[:3]


def soft_centroid(mask):
    """
    Soft (intensity-weighted) centroid of a warped landmark mask, in voxel
    coordinates, or None if the mask is empty.

    Used by the landmark propagation stages on torch tensors.
    """
    array = mask.detach().cpu().numpy()
    total = array.sum()
    if total < 1e-6:
        return None
    grid = np.indices(array.shape)
    return np.array([
        (grid[axis] * array).sum() / total
        for axis in range(3)
    ])


# =============================================================================
# Landmarks
# =============================================================================

def add_sphere(volume, centre_world, affine, label, diameter_mm=config.LANDMARK_DIAMETER_MM):
    """Draw one labelled landmark sphere (default 12 mm) into a volume."""
    radius = diameter_mm / 2.0
    centre_voxel = nib.affines.apply_affine(np.linalg.inv(affine), centre_world)
    radius_voxel = np.ceil(radius / nib.affines.voxel_sizes(affine)).astype(int)
    lo = np.maximum(np.floor(centre_voxel).astype(int) - radius_voxel, 0)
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


def calculate_spread(raw):
    """
    Measure disagreement between the raw atlas predictions.

    raw: {label: [point_atlas1, point_atlas2, ...]}
    RMS = typical distance from the mean prediction.
    Max = largest distance from the mean prediction.
    """
    spread = {}
    for label, values in raw.items():
        points = np.asarray(values)
        distances = np.linalg.norm(points - points.mean(axis=0), axis=1)
        spread[label] = {
            "rms": float(np.sqrt((distances ** 2).mean())),
            "max": float(distances.max()),
        }
    return spread


# =============================================================================
# QC verdicts
# =============================================================================

def cohort_range(value, reference_row):
    """
    Where a value falls in the cohort distribution, read from the reference
    percentiles (P2.5, P5, P25, P75, P95, P97.5). Boundaries match the verdict
    rules (Acceptable/QC concern start strictly beyond P5/P95 and P2.5/P97.5).
    """
    if value is None or not np.isfinite(value):
        return np.nan
    if value < reference_row["p2_5"]:
        return "<P2.5"
    if value < reference_row["p5"]:
        return "P2.5-P5"
    if value < reference_row["p25"]:
        return "P5-P25"
    if value <= reference_row["p75"]:
        return "P25-P75"
    if value <= reference_row["p95"]:
        return "P75-P95"
    if value <= reference_row["p97_5"]:
        return "P95-P97.5"
    return ">P97.5"


def cohort_verdict(value, reference, direction):
    """
    Apply one-sided cohort-reference thresholds.

    high_bad: > P95 Acceptable, > P97.5 QC concern.
    low_bad:  < P5 Acceptable,  < P2.5 QC concern.
    Non-finite values are a QC concern.
    """
    if not np.isfinite(value):
        return "QC concern"

    if direction == "high_bad":
        if value > reference["p97_5"]:
            return "QC concern"
        if value > reference["p95"]:
            return "Acceptable"
        return "Good"

    if direction == "low_bad":
        if value < reference["p2_5"]:
            return "QC concern"
        if value < reference["p5"]:
            return "Acceptable"
        return "Good"

    raise ValueError(f"Unknown direction: {direction}")


def overall_verdict(verdicts):
    """Return the worst verdict in a list: QC concern > Acceptable > Good."""
    verdicts = list(verdicts)
    if "QC concern" in verdicts:
        return "QC concern"
    if "Acceptable" in verdicts:
        return "Acceptable"
    return "Good"
