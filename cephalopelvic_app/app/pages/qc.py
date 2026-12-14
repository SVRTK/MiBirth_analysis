"""
Quality control: the stage-wise QC results the pipeline produces (metrics and
Good / Acceptable / QC concern verdicts). Individual measurements are not
mapped to upstream stages.
"""

import dash
import pandas as pd
from dash import html

from app import state
from app.components import ui
from pipeline.paths import SubjectPaths
from pipeline.runner import STAGES, read_status

dash.register_page(__name__, path="/qc", name="Quality control", order=4)

STAGE_NOTES = {
    "segmentation": "Label volumes against the cohort (P2.5-P97.5) and fragmentation rules per label.",
    "roi_extraction": "Missing labels, anatomy touching the ROI border, and how much fragment cleanup removed.",
    "reorientation": "Rigid-fit landmark residuals, residual roll/pitch/yaw, and left-right symmetry after reorientation.",
    "pelvis_landmarks": "Agreement between the five atlases, registration overlap and surface distance, deformation folding.",
    "head_landmarks": "Agreement between the five atlases and registration similarity (local NCC).",
    "biometry": "Normative scoring of every measurement (see the analysis views for details).",
}


def _read(path):
    return pd.read_csv(path) if path.exists() else None


def _columns(df, columns):
    """Keep the listed columns that exist (QC files from older runs may lack some)."""
    return df[[c for c in columns if c in df.columns]]


def _stage_tables(stage, paths):
    if stage == "segmentation":
        df = _read(paths.qc_segmentation_per_label)
        return [ui.simple_table(_columns(df, ["label", "label_name", "present", "volume_mm3", "volume_cohort_range",
                                              "n_major_components", "small_fragments_pct", "verdict", "reason"]),
                                numeric_decimals=1)] if df is not None else []
    if stage == "roi_extraction":
        df = _read(paths.qc_roi_summary)
        return [ui.simple_table(df[["roi", "labels_present", "missing_labels", "cleanup_removed_pct",
                                    "border_touch", "verdict", "reason"]])] if df is not None else []
    if stage == "reorientation":
        summary, per_label = _read(paths.qc_reorientation_summary), _read(paths.qc_reorientation_per_label)
        if summary is None:
            return []
        row = summary.iloc[0]
        metrics = [
            ("Landmarks found", row["landmarks_found"], None),
            ("Mean landmark error (mm)", row["mean_landmark_error_mm"], row.get("mean_error_cohort_range")),
            ("Max landmark error (mm)", row["max_landmark_error_mm"], row.get("max_error_cohort_range")),
            ("Residual roll (deg)", row["residual_roll_deg"], None),
            ("Residual pitch (deg)", row["residual_pitch_deg"], None),
            ("Residual yaw (deg)", row["residual_yaw_deg"], None),
            ("T2 left-right NCC", row["t2_lr_ncc"], row.get("ncc_cohort_range")),
            ("T2 left-right MAE", row["t2_lr_mae"], row.get("mae_cohort_range")),
            ("Mean LR volume ratio", row["mean_lr_volume_ratio"], row.get("volume_ratio_cohort_range")),
            ("Mean LR symmetry Dice", row["mean_lr_symmetry_dice"], row.get("symmetry_dice_cohort_range")),
        ]
        table = pd.DataFrame(metrics, columns=["metric", "value", "cohort_range"])
        out = [ui.simple_table(table)]
        if isinstance(row["reason"], str) and row["reason"]:
            out.append(html.P(f"Reasons: {row['reason']}", className="hint"))
        if per_label is not None:
            out.append(html.H4("Per label"))
            out.append(ui.simple_table(per_label[["label", "label_name", "lr_volume_ratio", "lr_symmetry_dice",
                                                  "eye_component_ratio", "verdict", "reason"]]))
        return out
    if stage in ("pelvis_landmarks", "head_landmarks"):
        path = paths.qc_pelvis_propagation_summary if stage == "pelvis_landmarks" else paths.qc_head_propagation_summary
        df = _read(path)
        if df is None:
            return []
        df = df[df["feature"] != "overall"]
        return [ui.simple_table(_columns(df, ["feature", "value", "cohort_range", "verdict", "reason"]), numeric_decimals=3)]
    if stage == "biometry":
        df = _read(paths.qc_biometry)
        if df is None:
            return []
        counts = df["verdict"].value_counts()
        return [html.Div([ui.verdict_badge(v, f"{v}: {n}") for v, n in counts.items()], className="badge-row")]
    return []


def layout(subject=None, **_):
    if not subject:
        return ui.message("No subject selected: upload a scan on the Home page.")
    paths = SubjectPaths(subject)
    status = read_status(paths)
    if status is None:
        return ui.message(f"{subject} has not been run yet.")

    overview = pd.DataFrame([{
        "stage": label,
        "state": status["stages"][key]["state"],
        "duration_s": status["stages"][key]["duration_s"],
        "verdict": status["stages"][key]["qc_verdict"] or (
            "see normative scores" if status["stages"][key]["qc_summary"] else ""),
        "error": status["stages"][key]["error"] or "",
    } for key, (label, _, _) in STAGES.items()])
    overview = state.stage_table_with_total(overview, status)

    sections = []
    for key, (label, _, _) in STAGES.items():
        stage_status = status["stages"][key]
        verdict = stage_status.get("qc_verdict")
        heading = html.Div([html.H3(f"{label}"), ui.verdict_badge(verdict) if verdict else None], className="qc-heading")
        sections.append(html.Section([heading, html.P(STAGE_NOTES[key], className="hint"),
                                      *_stage_tables(key, paths)], className="card"))

    return html.Div([
        html.Div([html.H2(f"Quality control - {subject}"),
                  html.P(f"Run state: {state.run_state(paths)}. Height {status['predictors'].get('height_cm')} cm, "
                         f"GA {status['predictors'].get('ga_weeks')} weeks (from metadata.json).", className="intro")],
                 className="view-header"),
        ui.card("Stages", ui.simple_table(overview, numeric_decimals=1)),
        *sections,
    ])
