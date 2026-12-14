#!/usr/bin/env python3
"""
Stage 2 ROI extraction QC.

Checks pelvis and fetal-head ROI extraction using fixed internal QC rules.

Outputs:
    outputs/qc_outputs/step2_qc_roi_extraction/<id>-roi-qc-summary.csv
    outputs/qc_outputs/step2_qc_roi_extraction/<id>-roi-qc-per-label.csv

Usage:
    python run_qc_roi_extraction.py mibirth999901
    python run_qc_roi_extraction.py
"""

import argparse
import json
import re
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage


BASE_DIR = Path(__file__).resolve().parent
SEG_DIR = BASE_DIR / "outputs_test" / "step1_segmentation"
ROI_DIR = BASE_DIR / "outputs_test" / "step2_roi_extraction"
OUTPUT_DIR = BASE_DIR / "outputs_test" / "qc_outputs" / "step2_qc_roi_extraction"

PELVIS_LABELS = list(range(1, 10))
HEAD_LABELS = list(range(10, 16))
GRID_SIZE = 128
COMPONENT_KEEP_RATIO = 0.30
CONNECTIVITY = np.ones((3, 3, 3), dtype=bool)


def subject_id_from_path(path):
    match = re.search(r"mibirth\d+", path.name)
    if not match:
        raise ValueError(f"No subject ID found in: {path.name}")
    return match.group(0)


def clean_label(mask):
    """Keep the largest component and components at least 30% as large."""
    components, n_components = ndimage.label(mask, structure=CONNECTIVITY)

    if n_components <= 1:
        return mask

    sizes = np.asarray(
        ndimage.sum(mask, components, range(1, n_components + 1)),
        dtype=float,
    )
    largest = sizes.max()
    keep_ids = np.where(sizes >= largest * COMPONENT_KEEP_RATIO)[0] + 1
    return np.isin(components, keep_ids)


def cleanup_stats(labels, label):
    """Return voxel counts before and after cleanup for one label."""
    mask = labels == label
    before = int(mask.sum())

    if before == 0:
        return before, 0, 0.0

    cleaned = clean_label(mask)
    after = int(cleaned.sum())
    removed_pct = 100.0 * (before - after) / before
    return before, after, removed_pct


def border_touch(labels):
    """Check whether any non-zero ROI label touches an ROI border."""
    return bool(
        np.any(labels[0, :, :]) or
        np.any(labels[-1, :, :]) or
        np.any(labels[:, 0, :]) or
        np.any(labels[:, -1, :]) or
        np.any(labels[:, :, 0]) or
        np.any(labels[:, :, -1])
    )


def roi_verdict(missing_labels, cleanup_removed_pct, touches_border, valid_bbox):
    """Apply the Stage 2 QC rules."""
    concern_reasons = []

    if not valid_bbox:
        concern_reasons.append("invalid or empty bounding box")
    if missing_labels:
        concern_reasons.append(f"missing labels: {', '.join(map(str, missing_labels))}")
    if touches_border:
        concern_reasons.append("anatomy touches ROI border")
    if cleanup_removed_pct > 10:
        concern_reasons.append("cleanup removed >10%")

    if concern_reasons:
        return "QC concern", "; ".join(concern_reasons)

    if cleanup_removed_pct > 5:
        return "Acceptable", "cleanup removed 5-10%"

    return "Good", ""


def overall_verdict(verdicts):
    if "QC concern" in verdicts:
        return "QC concern"
    if "Acceptable" in verdicts:
        return "Acceptable"
    return "Good"


def analyse_roi(subject, roi_name, expected_labels, source_labels, transforms):
    roi_path = ROI_DIR / f"{subject}-{roi_name}-roi-labels.nii.gz"

    if not roi_path.exists():
        raise FileNotFoundError(f"Missing ROI labels: {roi_path}")

    roi_img = nib.load(str(roi_path))
    roi_labels = np.rint(np.asanyarray(roi_img.dataobj)).astype(np.int16)

    present_labels = [label for label in expected_labels if np.any(roi_labels == label)]
    missing_labels = [label for label in expected_labels if label not in present_labels]

    cleanup_labels = []
    per_label_rows = []
    before_total = 0
    after_total = 0

    for label in expected_labels:
        before, after, removed_pct = cleanup_stats(source_labels, label)
        before_total += before
        after_total += after

        if after < before:
            cleanup_labels.append(label)

        per_label_rows.append({
            "subject": subject,
            "roi": roi_name,
            "label": label,
            "voxels_before_cleanup": before,
            "voxels_after_cleanup": after,
            "cleanup_removed_pct": removed_pct,
            "present_after_cleanup": after > 0,
            "present_in_roi": label in present_labels,
        })

    cleanup_removed_pct = (
        100.0 * (before_total - after_total) / before_total
        if before_total > 0 else 0.0
    )

    roi_transform = transforms[roi_name]
    bbox_lo = np.asarray(roi_transform["bbox_lo"], dtype=int)
    bbox_hi = np.asarray(roi_transform["bbox_hi"], dtype=int)
    bbox_size = bbox_hi - bbox_lo + 1

    valid_bbox = bool(np.all(bbox_size > 0))
    scale_factor = GRID_SIZE / float(np.max(bbox_size)) if valid_bbox else np.nan
    touches_border = border_touch(roi_labels)

    verdict, reason = roi_verdict(
        missing_labels,
        cleanup_removed_pct,
        touches_border,
        valid_bbox,
    )

    summary = {
        "subject": subject,
        "roi": roi_name,
        "expected_labels": len(expected_labels),
        "labels_present": len(present_labels),
        "missing_labels": ", ".join(map(str, missing_labels)),
        "cleanup_labels": ", ".join(map(str, cleanup_labels)),
        "cleanup_removed_pct": cleanup_removed_pct,
        "bbox_x": int(bbox_size[0]),
        "bbox_y": int(bbox_size[1]),
        "bbox_z": int(bbox_size[2]),
        "scale_factor": scale_factor,
        "border_touch": touches_border,
        "verdict": verdict,
        "reason": reason,
    }

    return summary, per_label_rows


def analyse_subject(subject):
    seg_path = SEG_DIR / f"{subject}-seg-15label.nii.gz"
    transform_path = ROI_DIR / f"{subject}-roi-transforms.json"

    if not seg_path.exists():
        raise FileNotFoundError(f"Missing Stage 1 segmentation: {seg_path}")
    if not transform_path.exists():
        raise FileNotFoundError(f"Missing ROI transform file: {transform_path}")

    seg_img = nib.load(str(seg_path))
    source_labels = np.rint(np.asanyarray(seg_img.dataobj)).astype(np.int16)

    with open(transform_path) as file:
        transforms = json.load(file)

    pelvis_summary, pelvis_rows = analyse_roi(
        subject, "pelvis", PELVIS_LABELS, source_labels, transforms
    )
    head_summary, head_rows = analyse_roi(
        subject, "head", HEAD_LABELS, source_labels, transforms
    )

    summaries = [pelvis_summary, head_summary]
    overall = overall_verdict([row["verdict"] for row in summaries])

    for row in summaries:
        row["overall_verdict"] = overall

    return pd.DataFrame(summaries), pd.DataFrame(pelvis_rows + head_rows)


def find_subjects(wanted=None):
    paths = sorted(ROI_DIR.glob("*-roi-transforms.json"))
    subjects = [subject_id_from_path(path) for path in paths]

    if not wanted:
        return subjects

    wanted = set(wanted)
    missing = sorted(wanted - set(subjects))

    if missing:
        raise FileNotFoundError(f"No Stage 2 ROI outputs found for: {missing}")

    return [subject for subject in subjects if subject in wanted]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "subjects",
        nargs="*",
        help="Subject IDs, or omit to process all Stage 2 subjects",
    )
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    subjects = find_subjects(args.subjects)

    if not subjects:
        raise FileNotFoundError(f"No Stage 2 ROI outputs found in {ROI_DIR}")

    for subject in subjects:
        print(subject)

        summary_df, per_label_df = analyse_subject(subject)

        summary_path = OUTPUT_DIR / f"{subject}-roi-qc-summary.csv"
        per_label_path = OUTPUT_DIR / f"{subject}-roi-qc-per-label.csv"

        summary_df.to_csv(summary_path, index=False)
        per_label_df.to_csv(per_label_path, index=False)

        overall = summary_df["overall_verdict"].iloc[0]

        print(f"  pelvis: {summary_df.loc[summary_df['roi'] == 'pelvis', 'verdict'].iloc[0]}")
        print(f"  head:   {summary_df.loc[summary_df['roi'] == 'head', 'verdict'].iloc[0]}")
        print(f"  overall: {overall}")
        print(f"  saved: {summary_path.name}")
        print(f"         {per_label_path.name}\n")


if __name__ == "__main__":
    main()
