#!/usr/bin/env python3
"""
Stage 1 inference segmentation QC.

QC uses:
- cohort comparison for label volume
- fixed structural rules for fragmentation

Outputs:
    outputs/qc_outputs/step1_qc_segmentation/<id>-segmentation-qc-per-label.csv
    outputs/qc_outputs/step1_qc_segmentation/<id>-segmentation-qc-summary.csv

Usage:
    python run_qc_segmentation.py mibirth999901
    python run_qc_segmentation.py
"""

import argparse
import re
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage


# -------------------------------------------------------------------------
# Paths and settings
# -------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
SEG_DIR = BASE_DIR / "outputs" / "step1_segmentation"
QC_DIR = BASE_DIR / "cohort_level_qc"
OUTPUT_DIR = BASE_DIR / "outputs" / "qc_outputs" / "step1_qc_segmentation"

REFERENCE_PATH = QC_DIR / "segmentation_qc_cohort_reference.csv"

LABELS = list(range(1, 16))
MAJOR_COMPONENT_RATIO = 0.30
CONNECTIVITY = np.ones((3, 3, 3), dtype=bool)

LABEL_NAMES = {
    1: "Sacrum",
    2: "Coccyx",
    3: "R Ilium",
    4: "R Ischium",
    5: "R Pubis",
    6: "L Ilium",
    7: "L Ischium",
    8: "L Pubis",
    9: "Sacrum S1",
    10: "fetal_head_surface",
    11: "eyes",
    12: "parietal_reference",
    13: "frontal_reference",
    14: "temporal_lobe_and_cerebellum_reference",
    15: "occipital_reference",
}


# -------------------------------------------------------------------------
# Small feature functions
# -------------------------------------------------------------------------

def subject_id_from_path(path):
    match = re.search(r"mibirth\d+", path.name)
    if not match:
        raise ValueError(f"No subject ID found in: {path.name}")
    return match.group(0)


def crop_to_label(data, label):
    positions = np.where(data == label)
    if len(positions[0]) == 0:
        return None

    slices = tuple(slice(axis.min(), axis.max() + 1) for axis in positions)
    return data[slices] == label


def component_sizes(mask):
    if mask is None or not mask.any():
        return np.array([], dtype=np.int64)

    components, n_components = ndimage.label(mask, structure=CONNECTIVITY)
    sizes = ndimage.sum(mask, components, range(1, n_components + 1))
    return np.sort(np.asarray(sizes, dtype=np.int64))[::-1]


def number_of_major_components(sizes):
    if len(sizes) == 0:
        return 0
    return int(np.sum(sizes >= sizes[0] * MAJOR_COMPONENT_RATIO))


def largest_component_pct(sizes, total_voxels):
    if len(sizes) == 0 or total_voxels == 0:
        return 0.0
    return 100.0 * sizes[0] / total_voxels


def second_component_pct(sizes, total_voxels):
    if len(sizes) < 2 or total_voxels == 0:
        return 0.0
    return 100.0 * sizes[1] / total_voxels


def second_to_largest_ratio(sizes):
    if len(sizes) < 2 or sizes[0] == 0:
        return 0.0
    return sizes[1] / sizes[0]


def top2_component_pct(sizes, total_voxels):
    if len(sizes) == 0 or total_voxels == 0:
        return 0.0
    return 100.0 * sizes[:2].sum() / total_voxels


def small_fragments_pct(sizes, total_voxels):
    if len(sizes) == 0 or total_voxels == 0:
        return 0.0

    major_voxels = sizes[sizes >= sizes[0] * MAJOR_COMPONENT_RATIO].sum()
    return 100.0 * (total_voxels - major_voxels) / total_voxels


# -------------------------------------------------------------------------
# Cohort volume helpers
# -------------------------------------------------------------------------

def get_volume_reference(reference_df, label, statistic):
    row = reference_df[
        (reference_df["label"] == label) &
        (reference_df["metric"] == "volume_mm3")
    ]

    if row.empty:
        raise ValueError(f"Missing cohort volume reference for label {label}")

    return float(row.iloc[0][statistic])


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


def volume_cohort_range(reference_df, label, volume_mm3):
    row = reference_df[
        (reference_df["label"] == label) &
        (reference_df["metric"] == "volume_mm3")
    ]

    if row.empty:
        raise ValueError(f"Missing cohort volume reference for label {label}")

    return cohort_range(volume_mm3, row.iloc[0])


# -------------------------------------------------------------------------
# Analyse one segmentation
# -------------------------------------------------------------------------

def analyse_segmentation(seg_path, reference_df):
    img = nib.load(str(seg_path))
    data = np.rint(np.asanyarray(img.dataobj)).astype(np.int16)

    voxel_volume_mm3 = float(np.prod(nib.affines.voxel_sizes(img.affine)))
    counts = np.bincount(data.ravel(), minlength=16)
    rows = []

    for label in LABELS:
        voxel_count = int(counts[label])
        present = voxel_count > 0
        volume_mm3 = voxel_count * voxel_volume_mm3
        sizes = component_sizes(crop_to_label(data, label))

        rows.append({
            "label": label,
            "label_name": LABEL_NAMES[label],
            "present": present,
            "voxel_count": voxel_count,
            "volume_mm3": volume_mm3,
            "volume_cohort_range": volume_cohort_range(reference_df, label, volume_mm3) if present else np.nan,
            "n_components": int(len(sizes)),
            "n_major_components": number_of_major_components(sizes),
            "expected_major_components": 2 if label == 11 else 1,
            "largest_component_pct": largest_component_pct(sizes, voxel_count),
            "second_component_pct": second_component_pct(sizes, voxel_count),
            "second_to_largest_ratio": second_to_largest_ratio(sizes),
            "top2_component_pct": top2_component_pct(sizes, voxel_count),
            "small_fragments_pct": small_fragments_pct(sizes, voxel_count),
        })

    return pd.DataFrame(rows)


# -------------------------------------------------------------------------
# QC rules
# -------------------------------------------------------------------------

def label_verdict(row, reference_df):
    label = int(row["label"])

    if not row["present"]:
        return "QC concern", "label absent"

    review_reasons = []
    concern_reasons = []

    # Label 11 is the fetal eyes. Extra tiny components are allowed.
    # QC focuses on whether the two largest components dominate the label
    # and are reasonably similar in size.
    if label == 11:
        if (
            row["top2_component_pct"] < 80 or
            row["second_to_largest_ratio"] < 0.50
        ):
            concern_reasons.append(
                "two largest eye components are not similar in size"
            )
        elif (
            row["top2_component_pct"] < 90 or
            row["second_to_largest_ratio"] < 0.70
        ):
            review_reasons.append(
                "two largest eye components are less balanced than expected"
            )

    # Volume is the only cohort-based QC feature.
    volume_low = get_volume_reference(reference_df, label, "p2_5")
    volume_high = get_volume_reference(reference_df, label, "p97_5")

    if row["volume_mm3"] < volume_low or row["volume_mm3"] > volume_high:
        review_reasons.append("volume outside cohort P2.5-P97.5")

    # Fixed fragmentation rules for non-eye labels.
    if label != 11:
        if row["n_major_components"] >= 3:
            concern_reasons.append(f"{row['n_major_components']} major components")
        elif row["n_major_components"] == 2:
            review_reasons.append("2 major components; expected 1")

        if row["largest_component_pct"] < 50:
            concern_reasons.append("largest component <50%")
        elif row["largest_component_pct"] < 70:
            review_reasons.append("largest component 50-70%")

        if row["second_component_pct"] > 30:
            concern_reasons.append("second component >30%")
        elif row["second_component_pct"] >= 20:
            review_reasons.append("second component 20-30%")

    # Small-fragment thresholds are used for non-eye labels only.
    # For the eyes, the top-two dominance rule above handles extra fragments.
    if label != 11:
        if row["small_fragments_pct"] > 10:
            concern_reasons.append("small fragments >10%")
        elif row["small_fragments_pct"] > 5:
            review_reasons.append("small fragments 5-10%")

    if concern_reasons:
        return "QC concern", "; ".join(concern_reasons + review_reasons)

    if review_reasons:
        return "Acceptable", "; ".join(review_reasons)

    return "Good", ""


def add_qc_verdicts(patient_df, reference_df):
    verdicts = []
    reasons = []

    for _, row in patient_df.iterrows():
        verdict, reason = label_verdict(row, reference_df)
        verdicts.append(verdict)
        reasons.append(reason)

    patient_df["verdict"] = verdicts
    patient_df["reason"] = reasons
    return patient_df


def overall_verdict(patient_df):
    if (patient_df["verdict"] == "QC concern").any():
        return "QC concern"

    if (patient_df["verdict"] == "Acceptable").any():
        return "Acceptable"

    return "Good"


# -------------------------------------------------------------------------
# File handling
# -------------------------------------------------------------------------

def find_segmentations(subjects=None):
    paths = sorted(SEG_DIR.glob("*-seg-15label.nii.gz"))

    if not subjects:
        return paths

    wanted = set(subjects)
    selected = [path for path in paths if subject_id_from_path(path) in wanted]
    missing = wanted - {subject_id_from_path(path) for path in selected}

    if missing:
        raise FileNotFoundError(f"No Stage 1 segmentation found for: {sorted(missing)}")

    return selected


# -------------------------------------------------------------------------
# Main
# -------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "subjects",
        nargs="*",
        help="Subject IDs, or omit to process all Stage 1 segmentations",
    )
    args = parser.parse_args()

    if not REFERENCE_PATH.exists():
        raise FileNotFoundError(f"Missing cohort reference: {REFERENCE_PATH}")

    reference_df = pd.read_csv(REFERENCE_PATH)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    segmentations = find_segmentations(args.subjects)

    if not segmentations:
        raise FileNotFoundError(f"No Stage 1 segmentations found in {SEG_DIR}")

    for seg_path in segmentations:
        subject = subject_id_from_path(seg_path)
        print(subject)

        patient_df = analyse_segmentation(seg_path, reference_df)
        patient_df = add_qc_verdicts(patient_df, reference_df)
        patient_df.insert(0, "subject", subject)

        overall = overall_verdict(patient_df)

        summary_df = pd.DataFrame([{
            "subject": subject,
            "labels_present": int(patient_df["present"].sum()),
            "n_good": int((patient_df["verdict"] == "Good").sum()),
            "n_acceptable": int((patient_df["verdict"] == "Acceptable").sum()),
            "n_qc_concern": int((patient_df["verdict"] == "QC concern").sum()),
            "overall_verdict": overall,
        }])

        per_label_path = OUTPUT_DIR / f"{subject}-segmentation-qc-per-label.csv"
        summary_path = OUTPUT_DIR / f"{subject}-segmentation-qc-summary.csv"

        patient_df.to_csv(per_label_path, index=False)
        summary_df.to_csv(summary_path, index=False)

        print(f"  overall: {overall}")
        print(
            f"  good: {summary_df.loc[0, 'n_good']}, "
            f"acceptable: {summary_df.loc[0, 'n_acceptable']}, "
            f"QC concern: {summary_df.loc[0, 'n_qc_concern']}"
        )
        print(f"  saved: {per_label_path.name}")
        print(f"         {summary_path.name}\n")


if __name__ == "__main__":
    main()
