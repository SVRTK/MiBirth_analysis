#!/usr/bin/env python3
"""Stage 3 fetal-head reorientation QC.

Usage:
    python run_qc_reorientation.py mibirth999901
    python run_qc_reorientation.py mibirth999901 mibirth999902
    python run_qc_reorientation.py

If no subject IDs are given, all Stage 3 subjects are processed.
"""

from pathlib import Path
import argparse

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.spatial.transform import Rotation


# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent

ROI_DIR = PROJECT_ROOT / "outputs_test" / "step2_roi_extraction"
REOR_DIR = PROJECT_ROOT / "outputs_test" / "step3_reorientation"
TEMPLATE_PATH = PROJECT_ROOT / "templates" / "reorientation_template_head_labels.nii.gz"

COHORT_DIR = PROJECT_ROOT / "cohort_level_qc"
COHORT_REFERENCE_PATH = COHORT_DIR / "reorientation_qc_cohort_reference.csv"

OUTPUT_DIR = PROJECT_ROOT / "outputs_test" / "qc_outputs" / "step3_qc_reorientation"


# ---------------------------------------------------------------------
# Labels and QC thresholds
# ---------------------------------------------------------------------

PARIETAL = 12
FRONTAL = 13
TEMPORAL = 14
OCCIPITAL = 15
EYE_LABEL = 11

BRAIN_LABELS = [PARIETAL, FRONTAL, TEMPORAL, OCCIPITAL]  # kept in label order 12-15
HEAD_LABELS = list(range(10, 16))

LABEL_NAMES = {
    10: "fetal_head_surface",
    11: "eyes",
    12: "parietal",
    13: "frontal",
    14: "temporal",
    15: "occipital",
}

ANGLE_REVIEW_DEG = 5.0
ANGLE_CONCERN_DEG = 10.0


# ---------------------------------------------------------------------
# Basic helpers
# ---------------------------------------------------------------------

def worst_verdict(verdicts):
    """Return the worst verdict in the list."""
    if "QC concern" in verdicts:
        return "QC concern"
    if "Acceptable" in verdicts:
        return "Acceptable"
    return "Good"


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


def angle_verdict(value):
    """Apply the fixed residual-angle rules."""
    if not np.isfinite(value):
        return "QC concern"
    if value > ANGLE_CONCERN_DEG:
        return "QC concern"
    if value > ANGLE_REVIEW_DEG:
        return "Acceptable"
    return "Good"


def cohort_verdict(value, reference_row, direction):
    """Apply one-sided cohort reference rules."""
    if not np.isfinite(value):
        return "QC concern"

    if direction == "high_bad":
        if value > reference_row["p97_5"]:
            return "QC concern"
        if value > reference_row["p95"]:
            return "Acceptable"
        return "Good"

    if direction == "low_bad":
        if value < reference_row["p2_5"]:
            return "QC concern"
        if value < reference_row["p5"]:
            return "Acceptable"
        return "Good"

    raise ValueError(f"Unknown direction: {direction}")


# ---------------------------------------------------------------------
# Landmark functions
# ---------------------------------------------------------------------

def largest_component(mask):
    """Keep only the largest 26-connected component."""
    components, n_components = ndimage.label(mask, structure=np.ones((3, 3, 3), dtype=bool))

    if n_components <= 1:
        return mask

    sizes = ndimage.sum(mask, components, range(1, n_components + 1))
    return components == (np.argmax(sizes) + 1)


def centroid_world(labels, value, affine):
    """Return the world-space centroid of the largest component."""
    mask = labels == value

    if not mask.any():
        return None

    voxels = np.array(np.nonzero(largest_component(mask)))
    centre_voxel = voxels.mean(axis=1)
    return (affine @ np.append(centre_voxel, 1.0))[:3]


def eye_components(labels):
    """Return the two largest eye components."""
    mask = labels == EYE_LABEL
    components, n_components = ndimage.label(mask, structure=np.ones((3, 3, 3), dtype=bool))

    if n_components < 2:
        return None, None

    sizes = ndimage.sum(mask, components, range(1, n_components + 1))
    two_largest = np.argsort(sizes)[-2:] + 1
    return components, two_largest


def assign_eye_sides(labels, affine, brain):
    """Order the two eyes using the same anatomical logic as reorientation."""
    components, two_largest = eye_components(labels)

    if components is None:
        return None

    eyes = []

    for component in two_largest:
        voxels = np.array(np.nonzero(components == component))
        centre_voxel = voxels.mean(axis=1)
        eyes.append((affine @ np.append(centre_voxel, 1.0))[:3])

    forward = brain[FRONTAL] - brain[OCCIPITAL]   # occipital -> frontal (15 -> 13)
    up = brain[PARIETAL] - brain[TEMPORAL]        # temporal -> parietal (14 -> 12)
    sideways = np.cross(forward, up)              # points to the fetal right

    centre = np.mean(list(brain.values()), axis=0)
    eyes.sort(key=lambda point: np.dot(point - centre, sideways))
    return eyes


def count_landmarks(labels):
    """Count the four brain landmarks plus up to two eye components."""
    count = sum(np.any(labels == label) for label in BRAIN_LABELS)

    components, two_largest = eye_components(labels)

    if components is not None:
        count += len(two_largest)

    return int(count)


def landmark_points(labels, affine):
    """Return the six ordered landmarks needed for QC."""
    brain = {}

    for value in BRAIN_LABELS:
        point = centroid_world(labels, value, affine)

        if point is None:
            raise ValueError(f"Brain label {value} is absent")

        brain[value] = point

    eyes = assign_eye_sides(labels, affine, brain)

    if eyes is None:
        raise ValueError("Eye label did not produce two eye components")

    return {
        "frontal": brain[FRONTAL],
        "parietal": brain[PARIETAL],
        "occipital": brain[OCCIPITAL],
        "temporal": brain[TEMPORAL],
        "eye_1": eyes[0],
        "eye_2": eyes[1],
    }


LANDMARK_ORDER = ["frontal", "parietal", "occipital", "temporal", "eye_1", "eye_2"]


def landmark_residuals(subject_points, template_points, transform):
    """Measure residual landmark distances in millimetres."""
    errors = []

    for name in LANDMARK_ORDER:
        template_point = np.append(template_points[name], 1.0)
        moved = (transform @ template_point)[:3]
        errors.append(np.linalg.norm(moved - subject_points[name]))

    return np.asarray(errors, dtype=float)


# ---------------------------------------------------------------------
# Residual orientation
# ---------------------------------------------------------------------

def normalise(vector):
    """Return a unit vector."""
    norm = np.linalg.norm(vector)

    if norm < 1e-8:
        raise ValueError("Cannot normalise a zero-length vector")

    return vector / norm


def anatomical_frame(points):
    """Build LR, AP and SI anatomical axes from landmarks."""
    lr = normalise(points["eye_2"] - points["eye_1"])
    ap = normalise(points["frontal"] - points["occipital"])
    si = normalise(np.cross(lr, ap))
    ap = normalise(np.cross(si, lr))
    return np.column_stack([lr, ap, si])


def residual_orientation(subject_points, template_points):
    """Return absolute residual roll, pitch and yaw in degrees."""
    subject_frame = anatomical_frame(subject_points)
    template_frame = anatomical_frame(template_points)

    relative_rotation = template_frame.T @ subject_frame
    angles = Rotation.from_matrix(relative_rotation).as_euler("xyz", degrees=True)

    pitch = abs(float(angles[0]))  # around LR
    roll = abs(float(angles[1]))   # around AP
    yaw = abs(float(angles[2]))    # around SI
    return roll, pitch, yaw


# ---------------------------------------------------------------------
# Left-right symmetry
# ---------------------------------------------------------------------

def lr_axis_and_code(affine):
    """Find which image axis is left-right."""
    axcodes = nib.aff2axcodes(affine)

    for axis, code in enumerate(axcodes):
        if code in ("L", "R"):
            return axis, code

    raise ValueError("Could not identify a left-right image axis")


def split_left_right(array, affine):
    """Split an image into anatomical left and right halves."""
    axis, code = lr_axis_and_code(affine)
    size = array.shape[axis]
    half = size // 2

    low = np.take(array, np.arange(0, half), axis=axis)
    high = np.take(array, np.arange(size - half, size), axis=axis)

    if code == "R":
        left = low
        right = high
    else:
        right = low
        left = high

    right_mirrored = np.flip(right, axis=axis)
    return left, right, right_mirrored


def symmetry_dice(left_mask, right_mirrored_mask):
    """Dice between one half and the mirrored opposite half."""
    denominator = left_mask.sum() + right_mirrored_mask.sum()

    if denominator == 0:
        return np.nan

    intersection = np.logical_and(left_mask, right_mirrored_mask).sum()
    return 2.0 * intersection / denominator


def eye_component_ratio(labels):
    """Return smaller/larger volume ratio for the two largest eye components."""
    components, two_largest = eye_components(labels)

    if components is None:
        return np.nan

    sizes = [np.sum(components == component) for component in two_largest]
    return min(sizes) / max(sizes)


def label_symmetry_metrics(labels, affine, label):
    """Calculate left-right symmetry metrics for one label."""
    voxel_volume_mm3 = float(np.prod(nib.affines.voxel_sizes(affine)))
    mask = labels == label

    left, right, right_mirrored = split_left_right(mask, affine)

    left_volume = float(left.sum() * voxel_volume_mm3)
    right_volume = float(right.sum() * voxel_volume_mm3)
    larger = max(left_volume, right_volume)
    smaller = min(left_volume, right_volume)
    total = left_volume + right_volume

    return {
        "left_volume_mm3": left_volume,
        "right_volume_mm3": right_volume,
        "lr_volume_ratio": smaller / larger if larger > 0 else np.nan,
        "lr_asymmetry_pct": 100.0 * abs(left_volume - right_volume) / total if total > 0 else np.nan,
        "lr_symmetry_dice": symmetry_dice(left, right_mirrored),
    }


# ---------------------------------------------------------------------
# T2 left-right intensity symmetry
# ---------------------------------------------------------------------

def normalise_t2(t2, mask):
    """Normalise T2 intensities to 0-1 inside the head."""
    values = t2[mask]

    if len(values) == 0:
        return np.zeros_like(t2, dtype=np.float32)

    low, high = np.percentile(values, [1, 99])

    if high <= low:
        return np.zeros_like(t2, dtype=np.float32)

    return np.clip((t2 - low) / (high - low), 0.0, 1.0).astype(np.float32)


def t2_lr_symmetry(t2, head_mask, affine):
    """Calculate mirrored left-right T2 NCC and MAE."""
    t2 = normalise_t2(t2, head_mask)

    left_t2, _, right_t2_mirrored = split_left_right(t2, affine)
    left_mask, _, right_mask_mirrored = split_left_right(head_mask, affine)

    overlap = left_mask & right_mask_mirrored

    if overlap.sum() < 10:
        return np.nan, np.nan

    left_values = left_t2[overlap]
    right_values = right_t2_mirrored[overlap]

    if left_values.std() < 1e-8 or right_values.std() < 1e-8:
        ncc = np.nan
    else:
        ncc = np.corrcoef(left_values, right_values)[0, 1]

    mae = np.mean(np.abs(left_values - right_values))
    return float(ncc), float(mae)


# ---------------------------------------------------------------------
# Structural checks
# ---------------------------------------------------------------------

def touches_border(mask):
    """Return True if head labels touch any image border."""
    return bool(
        np.any(mask[0, :, :]) or
        np.any(mask[-1, :, :]) or
        np.any(mask[:, 0, :]) or
        np.any(mask[:, -1, :]) or
        np.any(mask[:, :, 0]) or
        np.any(mask[:, :, -1])
    )


def labels_present(labels):
    """Return present and missing head labels."""
    present = [label for label in HEAD_LABELS if np.any(labels == label)]
    missing = [label for label in HEAD_LABELS if label not in present]
    return present, missing


# ---------------------------------------------------------------------
# Cohort reference helpers
# ---------------------------------------------------------------------

def get_reference(reference_df, scope, metric, label=None):
    """Return one row from the combined cohort reference table."""
    rows = reference_df[
        (reference_df["scope"] == scope) &
        (reference_df["metric"] == metric)
    ]

    if label is not None:
        rows = rows[rows["label"] == label]

    if len(rows) != 1:
        raise ValueError(f"Reference row not found: scope={scope}, label={label}, metric={metric}")

    return rows.iloc[0]


def label_cohort_range(value, reference_df, label, metric):
    """Cohort range of one per-label metric."""
    return cohort_range(value, get_reference(reference_df, "label", metric, label))


# ---------------------------------------------------------------------
# Per-label QC
# ---------------------------------------------------------------------

def build_per_label_qc(subject, labels, affine, reference_df):
    """Create the detailed per-label QC table."""
    rows = []

    for label in HEAD_LABELS:
        metrics = label_symmetry_metrics(labels, affine, label)
        eye_ratio = eye_component_ratio(labels) if label == EYE_LABEL else np.nan

        ratio_range = label_cohort_range(metrics["lr_volume_ratio"], reference_df, label, "lr_volume_ratio")
        asymmetry_range = label_cohort_range(metrics["lr_asymmetry_pct"], reference_df, label, "lr_asymmetry_pct")
        dice_range = label_cohort_range(metrics["lr_symmetry_dice"], reference_df, label, "lr_symmetry_dice")

        verdicts = []
        reasons = []

        if not np.any(labels == label):
            verdicts.append("QC concern")
            reasons.append("label missing")
        else:
            checks = [
                ("lr_volume_ratio", metrics["lr_volume_ratio"], "low_bad", "low LR volume ratio"),
                ("lr_asymmetry_pct", metrics["lr_asymmetry_pct"], "high_bad", "high LR asymmetry"),
                ("lr_symmetry_dice", metrics["lr_symmetry_dice"], "low_bad", "low symmetry Dice"),
            ]

            for metric, value, direction, reason in checks:
                ref = get_reference(reference_df, "label", metric, label)
                verdict = cohort_verdict(value, ref, direction)
                verdicts.append(verdict)

                if verdict != "Good":
                    reasons.append(reason)

        eye_range = np.nan

        if label == EYE_LABEL:
            eye_range = label_cohort_range(eye_ratio, reference_df, label, "eye_component_ratio")
            ref = get_reference(reference_df, "label", "eye_component_ratio", label)
            eye_verdict = cohort_verdict(eye_ratio, ref, "low_bad")
            verdicts.append(eye_verdict)

            if eye_verdict != "Good":
                reasons.append("low eye component ratio")

        rows.append({
            "subject": subject,
            "label": label,
            "label_name": LABEL_NAMES[label],
            "left_volume_mm3": metrics["left_volume_mm3"],
            "right_volume_mm3": metrics["right_volume_mm3"],
            "lr_volume_ratio": metrics["lr_volume_ratio"],
            "ratio_cohort_range": ratio_range,
            "lr_asymmetry_pct": metrics["lr_asymmetry_pct"],
            "asymmetry_cohort_range": asymmetry_range,
            "lr_symmetry_dice": metrics["lr_symmetry_dice"],
            "dice_cohort_range": dice_range,
            "eye_component_ratio": eye_ratio,
            "eye_ratio_cohort_range": eye_range,
            "verdict": worst_verdict(verdicts),
            "reason": "; ".join(reasons),
        })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# One-subject QC
# ---------------------------------------------------------------------

def analyse_subject(subject, template_points, reference_df):
    """Run all Stage 3 QC checks for one subject."""
    source_path = ROI_DIR / f"{subject}-head-roi-labels.nii.gz"
    reor_labels_path = REOR_DIR / f"{subject}-head-reoriented-labels.nii.gz"
    reor_t2_path = REOR_DIR / f"{subject}-head-reoriented-t2-masked.nii.gz"
    transform_path = REOR_DIR / f"{subject}-reorientation-transform.npy"

    required_paths = [source_path, reor_labels_path, reor_t2_path, transform_path]
    missing_files = [path.name for path in required_paths if not path.exists()]

    if missing_files:
        raise FileNotFoundError("Missing files: " + ", ".join(missing_files))

    source_img = nib.load(str(source_path))
    source_labels = np.rint(np.asanyarray(source_img.dataobj)).astype(np.int16)

    reor_img = nib.load(str(reor_labels_path))
    reor_labels = np.rint(np.asanyarray(reor_img.dataobj)).astype(np.int16)

    t2_img = nib.load(str(reor_t2_path))
    reor_t2 = np.asanyarray(t2_img.dataobj).astype(np.float32)

    transform = np.load(transform_path)

    landmarks_found = count_landmarks(source_labels)

    mean_error = np.nan
    max_error = np.nan
    roll = np.nan
    pitch = np.nan
    yaw = np.nan

    if landmarks_found == 6:
        source_points = landmark_points(source_labels, source_img.affine)
        errors = landmark_residuals(source_points, template_points, transform)
        mean_error = float(errors.mean())
        max_error = float(errors.max())

    try:
        reor_points = landmark_points(reor_labels, reor_img.affine)
        roll, pitch, yaw = residual_orientation(reor_points, template_points)
    except ValueError:
        pass

    head_mask = reor_labels > 0
    ncc, mae = t2_lr_symmetry(reor_t2, head_mask, reor_img.affine)

    present, missing = labels_present(reor_labels)
    border_touch = touches_border(head_mask)

    per_label_df = build_per_label_qc(
        subject,
        reor_labels,
        reor_img.affine,
        reference_df,
    )

    mean_ratio = float(per_label_df["lr_volume_ratio"].mean(skipna=True))
    mean_dice = float(per_label_df["lr_symmetry_dice"].mean(skipna=True))

    def overall_range(value, metric):
        return cohort_range(value, get_reference(reference_df, "overall", metric))

    ranges = {
        "mean_error_cohort_range": overall_range(mean_error, "mean_landmark_error_mm"),
        "max_error_cohort_range": overall_range(max_error, "max_landmark_error_mm"),
        "ncc_cohort_range": overall_range(ncc, "t2_lr_ncc"),
        "mae_cohort_range": overall_range(mae, "t2_lr_mae"),
        "volume_ratio_cohort_range": overall_range(mean_ratio, "mean_lr_volume_ratio"),
        "symmetry_dice_cohort_range": overall_range(mean_dice, "mean_lr_symmetry_dice"),
    }

    verdicts = []
    reasons = []

    # Hard structural checks.
    if landmarks_found < 6:
        verdicts.append("QC concern")
        reasons.append(f"{landmarks_found}/6 landmarks found")

    if missing:
        verdicts.append("QC concern")
        reasons.append("missing labels: " + ",".join(map(str, missing)))

    if border_touch:
        verdicts.append("QC concern")
        reasons.append("head touches image border")

    # Fixed residual-angle checks.
    for name, value in [
        ("roll", roll),
        ("pitch", pitch),
        ("yaw", yaw),
    ]:
        verdict = angle_verdict(value)
        verdicts.append(verdict)

        if verdict != "Good":
            reasons.append(f"{name} {value:.1f} deg" if np.isfinite(value) else f"{name} unavailable")

    # Cohort-based subject-level checks.
    overall_checks = [
        ("mean_landmark_error_mm", mean_error, "high_bad", "high mean landmark error"),
        ("max_landmark_error_mm", max_error, "high_bad", "high max landmark error"),
        ("t2_lr_ncc", ncc, "low_bad", "low T2 LR NCC"),
        ("t2_lr_mae", mae, "high_bad", "high T2 LR MAE"),
        ("mean_lr_volume_ratio", mean_ratio, "low_bad", "low mean LR volume ratio"),
        ("mean_lr_symmetry_dice", mean_dice, "low_bad", "low mean symmetry Dice"),
    ]

    for metric, value, direction, reason in overall_checks:
        ref = get_reference(reference_df, "overall", metric)
        verdict = cohort_verdict(value, ref, direction)
        verdicts.append(verdict)

        if verdict != "Good":
            reasons.append(reason)

    # Detailed label QC also contributes to the final verdict.
    label_verdicts = per_label_df["verdict"].tolist()
    verdicts.extend(label_verdicts)

    if "QC concern" in label_verdicts:
        bad_labels = per_label_df.loc[per_label_df["verdict"] == "QC concern", "label"].astype(str).tolist()
        reasons.append("label symmetry (QC concern): " + ",".join(bad_labels))
    elif "Acceptable" in label_verdicts:
        review_labels = per_label_df.loc[per_label_df["verdict"] == "Acceptable", "label"].astype(str).tolist()
        reasons.append("label symmetry (Acceptable): " + ",".join(review_labels))

    summary_row = {
        "subject": subject,
        "landmarks_found": landmarks_found,
        "mean_landmark_error_mm": mean_error,
        "mean_error_cohort_range": ranges["mean_error_cohort_range"],
        "max_landmark_error_mm": max_error,
        "max_error_cohort_range": ranges["max_error_cohort_range"],
        "residual_roll_deg": roll,
        "residual_pitch_deg": pitch,
        "residual_yaw_deg": yaw,
        "t2_lr_ncc": ncc,
        "ncc_cohort_range": ranges["ncc_cohort_range"],
        "t2_lr_mae": mae,
        "mae_cohort_range": ranges["mae_cohort_range"],
        "mean_lr_volume_ratio": mean_ratio,
        "volume_ratio_cohort_range": ranges["volume_ratio_cohort_range"],
        "mean_lr_symmetry_dice": mean_dice,
        "symmetry_dice_cohort_range": ranges["symmetry_dice_cohort_range"],
        "labels_present": len(present),
        "missing_labels": ",".join(map(str, missing)),
        "border_touch": border_touch,
        "verdict": worst_verdict(verdicts),
        "reason": "; ".join(dict.fromkeys(reasons)),
    }

    return pd.DataFrame([summary_row]), per_label_df


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Stage 3 fetal-head reorientation QC")
    parser.add_argument("subjects", nargs="*", help="Subject IDs. If omitted, process all Stage 3 subjects.")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not TEMPLATE_PATH.exists():
        raise FileNotFoundError(
            f"Missing {TEMPLATE_PATH}. The reorientation template contains participant data "
            "and is not distributed with the code; see templates/README.md.")
    template_img = nib.load(str(TEMPLATE_PATH))
    template_labels = np.rint(np.asanyarray(template_img.dataobj)).astype(np.int16)
    template_points = landmark_points(template_labels, template_img.affine)

    reference_df = pd.read_csv(COHORT_REFERENCE_PATH)

    if args.subjects:
        subjects = args.subjects
    else:
        transform_paths = sorted(REOR_DIR.glob("*-reorientation-transform.npy"))
        subjects = [path.name.replace("-reorientation-transform.npy", "") for path in transform_paths]

    print(f"Processing {len(subjects)} subject(s)")

    for i, subject in enumerate(subjects, start=1):
        print(f"[{i}/{len(subjects)}] {subject}")

        try:
            summary_df, per_label_df = analyse_subject(
                subject,
                template_points,
                reference_df,
            )

            summary_path = OUTPUT_DIR / f"{subject}-reorientation-qc-summary.csv"
            per_label_path = OUTPUT_DIR / f"{subject}-reorientation-qc-per-label.csv"

            summary_df.to_csv(summary_path, index=False)
            per_label_df.to_csv(per_label_path, index=False)

            print("  verdict:", summary_df.loc[0, "verdict"])
            print("  saved:", summary_path.name)
            print("  saved:", per_label_path.name)

        except Exception as error:
            print("  ERROR:", error)


if __name__ == "__main__":
    main()
