"""
QC 5 - fetal-head multi-atlas landmark propagation.

Outputs (qc/05_head_landmarks/):
    <id>-head-propagation-qc-summary.csv   one row per feature + "overall"

Ported from run_qc_head_propagation.py. Rules unchanged; errors now raise
instead of being printed and skipped.
"""

from functools import lru_cache

import numpy as np
import pandas as pd

from pipeline import config
from pipeline.common import cohort_range, cohort_verdict, overall_verdict
from pipeline.paths import SubjectPaths


EXPECTED_LANDMARK_LABELS = config.HEAD_LANDMARKS
EXPECTED_LANDMARKS = len(EXPECTED_LANDMARK_LABELS)


@lru_cache(maxsize=1)
def load_cohort():
    """Cohort reference percentiles (read once)."""
    if not config.HEAD_QC_REFERENCE.exists():
        raise FileNotFoundError(f"Missing cohort table: {config.HEAD_QC_REFERENCE}")
    return pd.read_csv(config.HEAD_QC_REFERENCE)


def get_reference(reference_df, metric):
    """Get one metric row from the cohort reference table."""
    rows = reference_df[reference_df["metric"] == metric]
    if len(rows) != 1:
        raise ValueError(f"Reference not found for: {metric}")
    return rows.iloc[0]


def load_subject_metrics(paths):
    """Read raw QC files and calculate subject-level metrics."""
    landmark_path = paths.head_qc_landmarks
    registration_path = paths.head_qc_registration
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


def build_qc(subject, paths, reference_df):
    """Create one QC row per feature."""
    metrics = load_subject_metrics(paths)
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


def run(subject_id, paths=None):
    paths = paths or SubjectPaths(subject_id)
    paths.require(paths.head_qc_landmarks, paths.head_qc_registration)
    paths.make_qc_dir("head_landmarks")
    reference_df = load_cohort()

    print(subject_id)
    qc_df = build_qc(subject_id, paths, reference_df)
    qc_df.to_csv(paths.qc_head_propagation_summary, index=False)

    overall = qc_df.loc[qc_df["feature"] == "overall", "verdict"].iloc[0]
    print("  verdict:", overall)
    return overall
