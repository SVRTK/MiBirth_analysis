#!/usr/bin/env python3
"""QC for fetal-head landmark propagation.

Usage:
    python run_qc_head_propagation.py mibirth999901
    python run_qc_head_propagation.py mibirth999901 mibirth999902
    python run_qc_head_propagation.py

If no subject IDs are given, all head propagation subjects are processed.
"""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent
HEAD_DIR = PROJECT_ROOT / "outputs_test" / "step4_head_landmark_propagation"
COHORT_DIR = PROJECT_ROOT / "cohort_level_qc"
REFERENCE_PATH = COHORT_DIR / "head_propagation_qc_cohort_reference.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs_test" / "qc_outputs" / "step4_qc_head_propagation"

# QC rules
EXPECTED_LANDMARK_LABELS = [16, 17, 18, 19, 20, 21, 22, 23, 25, 26]
EXPECTED_LANDMARKS = len(EXPECTED_LANDMARK_LABELS)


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


def overall_verdict(verdicts):
    """Return the worst verdict."""
    if "QC concern" in verdicts:
        return "QC concern"
    if "Acceptable" in verdicts:
        return "Acceptable"
    return "Good"


def load_subject_metrics(subject):
    """Read raw QC files and calculate subject-level metrics."""
    landmark_path = HEAD_DIR / f"{subject}-head-qc-landmarks.csv"
    registration_path = HEAD_DIR / f"{subject}-head-qc-registration.csv"

    if not landmark_path.exists():
        raise FileNotFoundError(f"Missing: {landmark_path.name}")
    if not registration_path.exists():
        raise FileNotFoundError(f"Missing: {registration_path.name}")

    landmarks = pd.read_csv(landmark_path)
    registration = pd.read_csv(registration_path)

    required_landmark_columns = {"label", "spread_rms_mm", "spread_max_mm"}
    required_registration_columns = {"local_ncc"}

    if not required_landmark_columns.issubset(landmarks.columns):
        missing = sorted(required_landmark_columns - set(landmarks.columns))
        raise ValueError(f"{landmark_path.name} missing columns: {missing}")
    if not required_registration_columns.issubset(registration.columns):
        missing = sorted(required_registration_columns - set(registration.columns))
        raise ValueError(f"{registration_path.name} missing columns: {missing}")

    found_labels = set(landmarks["label"].astype(int))
    landmarks_found = len(set(EXPECTED_LANDMARK_LABELS) & found_labels)

    return {
        "landmarks_found": landmarks_found,
        "mean_spread_rms_mm": landmarks["spread_rms_mm"].mean(),
        "max_spread_max_mm": landmarks["spread_max_mm"].max(),
        "mean_local_ncc": registration["local_ncc"].mean(),
        "worst_local_ncc": registration["local_ncc"].min(),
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
        ("mean_local_ncc", "low_bad", "low mean local NCC"),
        ("worst_local_ncc", "low_bad", "low worst local NCC"),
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
    parser = argparse.ArgumentParser(description="QC for fetal-head landmark propagation")
    parser.add_argument("subjects", nargs="*", help="Subject IDs. If omitted, process all subjects.")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not REFERENCE_PATH.exists():
        raise FileNotFoundError(f"Missing cohort reference: {REFERENCE_PATH}")

    reference_df = pd.read_csv(REFERENCE_PATH)

    if args.subjects:
        subjects = args.subjects
    else:
        files = sorted(HEAD_DIR.glob("*-head-qc-landmarks.csv"))
        subjects = [path.name.replace("-head-qc-landmarks.csv", "") for path in files]

    print(f"Processing {len(subjects)} subject(s)")

    for subject in subjects:
        print(f"Processing {subject}")

        try:
            qc_df = run_qc(subject, reference_df)
            output_path = OUTPUT_DIR / f"{subject}-head-propagation-qc-summary.csv"
            qc_df.to_csv(output_path, index=False)

            overall = qc_df.loc[qc_df["feature"] == "overall", "verdict"].iloc[0]
            print("  verdict:", overall)
            print("  saved:", output_path)

        except Exception as error:
            print("  ERROR:", error)


if __name__ == "__main__":
    main()
