"""
QC 4 - pelvis multi-atlas landmark propagation.

Outputs (qc/04_pelvis_landmarks/):
    <id>-pelvis-propagation-qc-summary.csv   one row per feature + "overall"

Ported from run_qc_pelvis_propagation.py. Rules unchanged; errors now raise
instead of being printed and skipped.
"""

from functools import lru_cache

import numpy as np
import pandas as pd

from pipeline import config
from pipeline.common import cohort_range, cohort_verdict, overall_verdict
from pipeline.paths import SubjectPaths


EXPECTED_LANDMARKS = len(config.PELVIS_LANDMARKS)   # 32
FOLD_REVIEW_PCT = 0.1
FOLD_CONCERN_PCT = 1.0


@lru_cache(maxsize=1)
def load_cohort():
    """Cohort reference percentiles (read once)."""
    if not config.PELVIS_QC_REFERENCE.exists():
        raise FileNotFoundError(f"Missing cohort table: {config.PELVIS_QC_REFERENCE}")
    return pd.read_csv(config.PELVIS_QC_REFERENCE)


def get_reference(reference_df, metric):
    """Get one metric row from the cohort reference table."""
    rows = reference_df[reference_df["metric"] == metric]
    if len(rows) != 1:
        raise ValueError(f"Reference not found for: {metric}")
    return rows.iloc[0]


def folding_verdict(value):
    """Apply fixed Jacobian folding thresholds."""
    if not np.isfinite(value):
        return "QC concern"
    if value > FOLD_CONCERN_PCT:
        return "QC concern"
    if value >= FOLD_REVIEW_PCT:
        return "Acceptable"
    return "Good"


def load_subject_metrics(paths):
    """Read raw QC files and calculate subject-level metrics."""
    landmarks = pd.read_csv(paths.pelvis_qc_landmarks)
    registration = pd.read_csv(paths.pelvis_qc_registration)

    expected_labels = set(config.PELVIS_LANDMARKS)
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


def run(subject_id, paths=None):
    paths = paths or SubjectPaths(subject_id)
    paths.require(paths.pelvis_qc_landmarks, paths.pelvis_qc_registration)
    paths.make_qc_dir("pelvis_landmarks")
    reference_df = load_cohort()

    print(subject_id)
    qc_df = build_qc(subject_id, paths, reference_df)
    qc_df.to_csv(paths.qc_pelvis_propagation_summary, index=False)

    overall = qc_df.loc[qc_df["feature"] == "overall", "verdict"].iloc[0]
    print("  verdict:", overall)
    return overall
