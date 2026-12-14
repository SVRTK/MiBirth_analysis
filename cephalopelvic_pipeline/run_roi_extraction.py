"""Stage 2 - ROI extraction with per-label fragment cleanup."""

import argparse
import json
import re
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

SEG_DIR = Path("outputs") / "step1_segmentation"
OUTPUT_DIR = Path("outputs") / "step2_roi_extraction"
GRID_SIZE = 128
DILATION = 7
MARGIN = 3
COMPONENT_KEEP_RATIO = 0.30
PELVIS_LABELS = list(range(1, 10))
HEAD_LABELS = list(range(10, 16))
CONNECTIVITY = np.ones((3, 3, 3), dtype=bool)


def clean_label(mask, keep_ratio=COMPONENT_KEEP_RATIO):
    """Keep the largest component and any others close enough in size."""
    components, n = ndimage.label(mask, structure=CONNECTIVITY)
    if n <= 1:
        return mask

    sizes = np.asarray(ndimage.sum(mask, components, range(1, n + 1)), dtype=float)
    largest = sizes.max()
    keep_ids = np.where(sizes >= largest * keep_ratio)[0] + 1
    return np.isin(components, keep_ids)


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


def subject_id_from(path):
    match = re.search(r"mibirth\d+", path.name)
    if not match:
        raise ValueError(f"No mibirth subject ID found in: {path.name}")
    return match.group(0)


def find_subjects(seg_dir, wanted=None):
    segs = sorted(seg_dir.glob("*-seg-15label.nii.gz"))
    if not wanted:
        return segs

    selected = []
    for subject in wanted:
        matches = [p for p in segs if subject_id_from(p) == subject]
        if not matches:
            raise FileNotFoundError(f"No segmentation found for {subject}")
        selected.extend(matches)
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("subjects", nargs="*", help="Subject IDs, or omit for all")
    parser.add_argument("--skip-existing", action="store_true",
                        help="Skip subjects whose Stage 2 ROI outputs already exist")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    seg_paths = find_subjects(SEG_DIR, args.subjects)

    print(f"Found {len(seg_paths)} subject(s)")
    print(f"Component keep ratio: {COMPONENT_KEEP_RATIO:.2f}\n")

    for seg_path in seg_paths:
        subject_id = subject_id_from(seg_path)
        expected_outputs = [
            OUTPUT_DIR / f"{subject_id}-pelvis-roi-t2.nii.gz",
            OUTPUT_DIR / f"{subject_id}-pelvis-roi-labels.nii.gz",
            OUTPUT_DIR / f"{subject_id}-head-roi-t2.nii.gz",
            OUTPUT_DIR / f"{subject_id}-head-roi-labels.nii.gz",
            OUTPUT_DIR / f"{subject_id}-roi-transforms.json",
        ]

        if args.skip_existing and all(p.exists() for p in expected_outputs):
            print(f"{subject_id} - already complete, skipping")
            continue

        print(subject_id)
        seg_img = nib.load(str(seg_path))
        labels = np.rint(seg_img.get_fdata()).astype(np.int16)
        t2 = nib.load(str(SEG_DIR / f"{subject_id}-t2-256.nii.gz")).get_fdata()
        transforms = {"source_affine": seg_img.affine.tolist()}

        p_t2, p_labels, p_affine, (p_lo, p_hi) = extract_roi(
            t2, labels, seg_img.affine, PELVIS_LABELS
        )
        nib.save(nib.Nifti1Image(p_t2.astype(np.float32), p_affine),
                 str(OUTPUT_DIR / f"{subject_id}-pelvis-roi-t2.nii.gz"))
        nib.save(nib.Nifti1Image(p_labels, p_affine),
                 str(OUTPUT_DIR / f"{subject_id}-pelvis-roi-labels.nii.gz"))
        print(f"  pelvis : box {(p_hi - p_lo + 1).tolist()} -> {GRID_SIZE}^3, "
              f"labels {np.unique(p_labels)[1:].tolist()}")
        transforms["pelvis"] = {
            "bbox_lo": p_lo.tolist(), "bbox_hi": p_hi.tolist(), "affine": p_affine.tolist()
        }

        h_t2, h_labels, h_affine, (h_lo, h_hi) = extract_roi(
            t2, labels, seg_img.affine, HEAD_LABELS
        )
        nib.save(nib.Nifti1Image(h_t2.astype(np.float32), h_affine),
                 str(OUTPUT_DIR / f"{subject_id}-head-roi-t2.nii.gz"))
        nib.save(nib.Nifti1Image(h_labels, h_affine),
                 str(OUTPUT_DIR / f"{subject_id}-head-roi-labels.nii.gz"))
        print(f"  head   : box {(h_hi - h_lo + 1).tolist()} -> {GRID_SIZE}^3, "
              f"labels {np.unique(h_labels)[1:].tolist()}")
        transforms["head"] = {
            "bbox_lo": h_lo.tolist(), "bbox_hi": h_hi.tolist(), "affine": h_affine.tolist()
        }

        with open(OUTPUT_DIR / f"{subject_id}-roi-transforms.json", "w") as f:
            json.dump(transforms, f, indent=2)
        print()

    print(f"Done. Outputs in {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
