"""
QC 2 - ROI extraction.

Checks the pelvis and fetal-head ROIs with fixed internal rules: missing
labels, anatomy touching the ROI border, and how much the fragment cleanup
removed.

Outputs (qc/02_roi_extraction/):
    <id>-roi-qc-summary.csv
    <id>-roi-qc-per-label.csv

Ported from run_qc_roi_extraction.py; rules unchanged.
"""

import json

import nibabel as nib
import numpy as np
import pandas as pd

from pipeline import config
from pipeline.common import clean_label, overall_verdict
from pipeline.paths import SubjectPaths


GRID_SIZE = 128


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


def analyse_roi(subject, roi_name, roi_path, expected_labels, source_labels, transforms):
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


def run(subject_id, paths=None):
    paths = paths or SubjectPaths(subject_id)
    paths.require(paths.seg, paths.roi_transforms, paths.pelvis_roi_labels, paths.head_roi_labels)
    paths.make_qc_dir("roi_extraction")

    print(subject_id)
    seg_img = nib.load(str(paths.seg))
    source_labels = np.rint(np.asanyarray(seg_img.dataobj)).astype(np.int16)

    with open(paths.roi_transforms) as file:
        transforms = json.load(file)

    pelvis_summary, pelvis_rows = analyse_roi(
        subject_id, "pelvis", paths.pelvis_roi_labels, config.PELVIS_LABELS, source_labels, transforms
    )
    head_summary, head_rows = analyse_roi(
        subject_id, "head", paths.head_roi_labels, config.HEAD_LABELS, source_labels, transforms
    )

    summaries = [pelvis_summary, head_summary]
    overall = overall_verdict([row["verdict"] for row in summaries])

    for row in summaries:
        row["overall_verdict"] = overall

    summary_df = pd.DataFrame(summaries)
    per_label_df = pd.DataFrame(pelvis_rows + head_rows)
    summary_df.to_csv(paths.qc_roi_summary, index=False)
    per_label_df.to_csv(paths.qc_roi_per_label, index=False)

    print(f"  pelvis: {pelvis_summary['verdict']}")
    print(f"  head:   {head_summary['verdict']}")
    print(f"  overall: {overall}")
    return overall
