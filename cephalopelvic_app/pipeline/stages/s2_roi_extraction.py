"""
Stage 2 - ROI extraction with per-label fragment cleanup.

Cleans each label (largest component + components >= 30% of it), then crops a
dilated bounding box around the pelvis (labels 1-9) and the fetal head
(labels 10-15) and resamples each to a 128^3 grid.

Inputs (01_segmentation/):
    <id>-seg-15label.nii.gz, <id>-t2-256.nii.gz
Outputs (02_roi_extraction/):
    <id>-pelvis-roi-t2.nii.gz, <id>-pelvis-roi-labels.nii.gz
    <id>-head-roi-t2.nii.gz,   <id>-head-roi-labels.nii.gz
    <id>-roi-transforms.json

Ported from run_roi_extraction.py; processing unchanged.
"""

import json

import nibabel as nib
import numpy as np
from scipy import ndimage

from pipeline import config
from pipeline.common import CONNECTIVITY, clean_label
from pipeline.paths import SubjectPaths


GRID_SIZE = 128
DILATION = 7
MARGIN = 3


def clean_labels(labels, label_values):
    """Clean each anatomical label independently."""
    cleaned = np.zeros_like(labels, dtype=np.int16)
    for label in label_values:
        mask = labels == label
        if mask.any():
            cleaned[clean_label(mask)] = label
    return cleaned


def bounding_box(binary, margin, shape):
    coords = np.array(np.nonzero(binary))
    if coords.size == 0:
        raise ValueError("Mask is empty, cannot compute bounding box")
    lo = np.maximum(coords.min(axis=1) - margin, 0)
    hi = np.minimum(coords.max(axis=1) + margin, np.array(shape) - 1)
    return lo, hi


def crop(data, affine, lo, hi):
    cropped = data[lo[0]:hi[0] + 1, lo[1]:hi[1] + 1, lo[2]:hi[2] + 1]
    new_affine = affine.copy()
    new_affine[:3, 3] = (affine @ np.append(lo, 1.0))[:3]
    return cropped, new_affine


def resample_to_grid(data, affine, grid_size, order):
    scale = grid_size / max(data.shape)
    resampled = ndimage.zoom(data, scale, order=order, mode="nearest")

    out = np.zeros((grid_size,) * 3, dtype=resampled.dtype)
    offsets = [(grid_size - s) // 2 for s in resampled.shape]
    slices = tuple(slice(o, o + s) for o, s in zip(offsets, resampled.shape))
    out[slices] = resampled

    new_affine = affine.copy()
    new_affine[:3, :3] = affine[:3, :3] / scale
    new_affine[:3, 3] = affine[:3, 3] - new_affine[:3, :3] @ np.array(offsets, dtype=float)
    return out, new_affine


def extract_roi(t2, labels, affine, label_values):
    cleaned_labels = clean_labels(labels, label_values)
    union = cleaned_labels > 0
    dilated = ndimage.binary_dilation(union, structure=CONNECTIVITY, iterations=DILATION)
    lo, hi = bounding_box(dilated, MARGIN, labels.shape)

    cropped_t2, cropped_affine = crop(t2, affine, lo, hi)
    cropped_labels, _ = crop(cleaned_labels, affine, lo, hi)

    roi_t2, roi_affine = resample_to_grid(cropped_t2, cropped_affine, GRID_SIZE, order=1)
    roi_labels, _ = resample_to_grid(cropped_labels, cropped_affine, GRID_SIZE, order=0)
    return roi_t2, np.rint(roi_labels).astype(np.int16), roi_affine, (lo, hi)


def run(subject_id, paths=None):
    paths = paths or SubjectPaths(subject_id)
    paths.require(paths.seg, paths.t2_256)
    paths.make_stage_dir("roi_extraction")

    print(subject_id)
    seg_img = nib.load(str(paths.seg))
    labels = np.rint(seg_img.get_fdata()).astype(np.int16)
    t2 = nib.load(str(paths.t2_256)).get_fdata()
    transforms = {"source_affine": seg_img.affine.tolist()}

    p_t2, p_labels, p_affine, (p_lo, p_hi) = extract_roi(
        t2, labels, seg_img.affine, config.PELVIS_LABELS
    )
    nib.save(nib.Nifti1Image(p_t2.astype(np.float32), p_affine), str(paths.pelvis_roi_t2))
    nib.save(nib.Nifti1Image(p_labels, p_affine), str(paths.pelvis_roi_labels))
    print(f"  pelvis : box {(p_hi - p_lo + 1).tolist()} -> {GRID_SIZE}^3, "
          f"labels {np.unique(p_labels)[1:].tolist()}")
    transforms["pelvis"] = {
        "bbox_lo": p_lo.tolist(), "bbox_hi": p_hi.tolist(), "affine": p_affine.tolist()
    }

    h_t2, h_labels, h_affine, (h_lo, h_hi) = extract_roi(
        t2, labels, seg_img.affine, config.HEAD_LABELS
    )
    nib.save(nib.Nifti1Image(h_t2.astype(np.float32), h_affine), str(paths.head_roi_t2))
    nib.save(nib.Nifti1Image(h_labels, h_affine), str(paths.head_roi_labels))
    print(f"  head   : box {(h_hi - h_lo + 1).tolist()} -> {GRID_SIZE}^3, "
          f"labels {np.unique(h_labels)[1:].tolist()}")
    transforms["head"] = {
        "bbox_lo": h_lo.tolist(), "bbox_hi": h_hi.tolist(), "affine": h_affine.tolist()
    }

    with open(paths.roi_transforms, "w") as f:
        json.dump(transforms, f, indent=2)
    print()
