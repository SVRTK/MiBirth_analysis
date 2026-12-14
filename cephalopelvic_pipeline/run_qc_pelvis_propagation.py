#!/usr/bin/env python3
"""QC for pelvis multi-atlas landmark propagation."""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent
PELVIS_DIR = PROJECT_ROOT / "outputs_test" / "step3_pelvis_landmark_propagation"
COHORT_DIR = PROJECT_ROOT / "cohort_level_qc"
REFERENCE_PATH = COHORT_DIR / "pelvis_propagation_qc_cohort_reference.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs_test" / "qc_outputs" / "step3_qc_pelvis_propagation"

# QC rules
EXPECTED_LANDMARKS = 32
FOLD_REVIEW_PCT = 0.1
FOLD_CONCERN_PCT = 1.0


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


def get_reference(reference_df, metric):
    """Get one metric row from the cohort reference table."""
    rows = reference_df[reference_df["metric"] == metric]
    if len(rows) != 1:
        raise ValueError(f"Reference not found for: {metric}")
    return rows.iloc[0]


def cohort_verdict(value, reference, direction):
    """Apply cohort-reference thresholds."""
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


def folding_verdict(value):
    """Apply fixed Jacobian folding thresholds."""
    if not np.isfinite(value):
        return "QC concern"
    if value > FOLD_CONCERN_PCT:
        return "QC concern"
    if value >= FOLD_REVIEW_PCT:
        return "Acceptable"
    return "Good"


def overall_verdict(verdicts):
    """Return the worst verdict."""
    if "QC concern" in verdicts:
        return "QC concern"
    if "Acceptable" in verdicts:
        return "Acceptable"
    return "Good"


def load_subject_metrics(subject):
    """Read raw QC files and calculate subject-level metrics."""
    landmark_path = PELVIS_DIR / f"{subject}-pelvis-qc-landmarks.csv"
    registration_path = PELVIS_DIR / f"{subject}-pelvis-qc-registration.csv"

    if not landmark_path.exists():
        raise FileNotFoundError(f"Missing: {landmark_path.name}")
    if not registration_path.exists():
        raise FileNotFoundError(f"Missing: {registration_path.name}")

    landmarks = pd.read_csv(landmark_path)
    registration = pd.read_csv(registration_path)

    expected_labels = {label for label in range(10, 43) if label != 40}
    found_labels = set(landmarks["label"].astype(int))

    return {
        "landmarks_found": len(expected_labels & found_labels),
        "mean_spread_rms_mm": landmarks["spread_rms_mm"].mean(),
        "max_spread_max_mm": landmarks["spread_max_mm"].max(),
        "mean_registration_dice": registration["mean_dice"].mean(),
        "worst_registration_dice": registration["mean_dice"].min(),
        "mean_surface_distance_mm": registration["mean_surface_distance_mm"].mean(),
        "worst_surface_distance_mm": registration["mean_surface_distance_mm"].max(),
        "mean_folded_voxels_pct": registration["folded_voxels_pct"].mean(),
        "worst_folded_voxels_pct": registration["folded_voxels_pct"].max(),
    }


def run_qc(subject, reference_df):
    """Create one QC row per feature."""
    metrics = load_subject_metrics(subject)
    rows = []
    verdicts = []

    landmark_verdict = "Good" if metrics["landmarks_found"] == EXPECTED_LANDMARKS else "QC concern"
    landmark_reason = "" if landmark_verdict == "Good" else f"{metrics['landmarks_found']}/{EXPECTED_LANDMARKS} landmarks found"

    rows.append({
        "subject": subject,
        "feature": "landmarks_found",
        "value": metrics["landmarks_found"],
        "cohort_range": np.nan,
        "verdict": landmark_verdict,
        "reason": landmark_reason,
    })
    verdicts.append(landmark_verdict)

    checks = [
        ("mean_spread_rms_mm", "high_bad", "high mean landmark spread"),
        ("max_spread_max_mm", "high_bad", "high maximum landmark spread"),
        ("mean_registration_dice", "low_bad", "low mean registration Dice"),
        ("worst_registration_dice", "low_bad", "low worst registration Dice"),
        ("mean_surface_distance_mm", "high_bad", "high mean surface distance"),
        ("worst_surface_distance_mm", "high_bad", "high worst surface distance"),
    ]

    for metric, direction, reason_text in checks:
        value = metrics[metric]
        reference = get_reference(reference_df, metric)
        band = cohort_range(value, reference)
        verdict = cohort_verdict(value, reference, direction)
        reason = reason_text if verdict != "Good" else ""

        rows.append({
            "subject": subject,
            "feature": metric,
            "value": value,
            "cohort_range": band,
            "verdict": verdict,
            "reason": reason,
        })
        verdicts.append(verdict)

    for metric in ["mean_folded_voxels_pct", "worst_folded_voxels_pct"]:
        value = metrics[metric]
        verdict = folding_verdict(value)
        reason = f"folded voxels {value:.3f}%" if verdict != "Good" else ""

        rows.append({
            "subject": subject,
            "feature": metric,
            "value": value,
            "cohort_range": np.nan,
            "verdict": verdict,
            "reason": reason,
        })
        verdicts.append(verdict)

    final_verdict = overall_verdict(verdicts)
    flagged = [row["feature"] for row in rows if row["verdict"] != "Good"]

    rows.append({
        "subject": subject,
        "feature": "overall",
        "value": np.nan,
        "cohort_range": np.nan,
        "verdict": final_verdict,
        "reason": "; ".join(flagged),
    })

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="QC for pelvis landmark propagation")
    parser.add_argument("subjects", nargs="*", help="Subject IDs. If omitted, process all subjects.")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    reference_df = pd.read_csv(REFERENCE_PATH)

    if args.subjects:
        subjects = args.subjects
    else:
        files = sorted(PELVIS_DIR.glob("*-pelvis-qc-landmarks.csv"))
        subjects = [path.name.replace("-pelvis-qc-landmarks.csv", "") for path in files]

    for subject in subjects:
        print(f"Processing {subject}")

        try:
            qc_df = run_qc(subject, reference_df)
            output_path = OUTPUT_DIR / f"{subject}-pelvis-propagation-qc-summary.csv"
            qc_df.to_csv(output_path, index=False)

            overall = qc_df.loc[qc_df["feature"] == "overall", "verdict"].iloc[0]
            print("  verdict:", overall)
            print("  saved:", output_path)

        except Exception as error:
            print("  ERROR:", error)


if __name__ == "__main__":
    main()