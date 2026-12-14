"""
QC 6 - normative scoring of Stage 6 biometry.

Outputs (qc/06_biometry/):
    <id>-biometry-qc.csv                    normative scoring
    <id>-biometry-literature-indices.csv    literature-index interpretation

Normative scoring uses the exported normative models
(config.NORMATIVE_MODELS, normative_models_v1_n367.json): one OLS model per
measurement, fitted on the earliest MRI of 367 MiBirth women.

- Predictors are measurement-specific (selected by AIC): none, maternal
  height, GA at MRI, or both.
- "normal" models: centile from the residual SD (Gaussian).
- "empirical" models (skewed presenting-section measurements): centile from
  the empirical residual quantiles (1st-99th), clipped to that range.
- Occiput rotation (circular) and occiput position (categorical) are reported
  without a centile.
- Presenting-section measurements that are undefined (fetal head does not
  intersect the inlet) are reported as not applicable, with the reason.
- Height or GA outside the range the model was fitted on is still scored but
  flagged in "range_warning" (centile is extrapolated).

Predictors (maternal height, GA at MRI) come only from input/metadata.json.
If one is missing, every measurement whose model needs it is reported as
"Not assessed" with reason "Missing <predictor>"; measurements whose model
does not use it are still scored.

The time-to-delivery model is retrospective and is not used for inference QC.

Ported from run_qc_biometry.py. Scoring unchanged; predictors read from
metadata.json instead of the cohort workbook; errors raise instead of being
printed and skipped.
"""

import json
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.stats import norm

from pipeline import config
from pipeline.paths import SubjectPaths


HEIGHT = "Height (cm)"
GA = "GA at MRI (weeks)"

# Rows of <id>-biometry.csv that are reported without a normative centile.
NOT_SCORED = {
    "Occiput rotation": "Circular angle: reported without normative centile",
    "Occiput position": "Categorical: reported without normative centile",
}
# Status row written by Stage 6; used as the reason, not output as a row.
PRESENTING_STATUS_ROW = "Presenting section status"
PRESENTING_OK = "Head intersects inlet"

LITERATURE_INDICES = ["FPI", "Magnin index", "HC/OC ratio", "CPD index", "CID"]


# =============================================================================
# Inputs
# =============================================================================

def load_predictors(paths):
    """
    Maternal height and GA at MRI from input/metadata.json.

    Returns {HEIGHT: value or None, GA: value or None}; a missing file, key or
    null value gives None.
    """
    data = {}
    if paths.metadata_json.exists():
        with open(paths.metadata_json) as file:
            data = json.load(file)

    def number(key):
        value = data.get(key)
        return None if value is None else float(value)

    return {HEIGHT: number(config.METADATA_HEIGHT_KEY), GA: number(config.METADATA_GA_KEY)}


@lru_cache(maxsize=1)
def load_models(path=config.NORMATIVE_MODELS):
    """Load and check the exported normative models (JSON)."""
    if not path.exists():
        raise FileNotFoundError(f"Missing: {path}")
    with open(path) as file:
        content = json.load(file)

    models = content["models"]
    for name, model in models.items():
        if model["method"] not in {"normal", "empirical"}:
            raise ValueError(f"{name}: unknown method {model['method']!r}")
        if model["method"] == "empirical" and "residual_quantiles" not in model:
            raise ValueError(f"{name}: empirical model without residual_quantiles")
        missing = [p for p in model["predictors"] if p not in model["coefficients"]]
        if missing:
            raise ValueError(f"{name}: no coefficient for {missing}")

        # Pre-sort the empirical residual quantiles once: (centile, residual).
        if model["method"] == "empirical":
            q = sorted((float(k), float(v)) for k, v in model["residual_quantiles"].items())
            model["_centiles"] = np.array([c for c, _ in q])
            model["_residuals"] = np.array([r for _, r in q])

    return {"name": path.name, "meta": content.get("meta", {}), "models": models}


# =============================================================================
# Scoring
# =============================================================================

def percentile_verdict(percentile):
    """Convert a normative percentile into the agreed reference-range verdict."""
    if percentile < 2.5 or percentile > 97.5:
        return "Outside reference range"
    if percentile < 5 or percentile > 95:
        return "Near reference limit"
    return "Within reference range"


def percentile_reason(percentile):
    """Short explanation of the percentile band."""
    if percentile < 2.5:
        return "Below 2.5th percentile"
    if percentile < 5:
        return "2.5th-5th percentile"
    if percentile <= 95:
        return "5th-95th percentile"
    if percentile <= 97.5:
        return "95th-97.5th percentile"
    return "Above 97.5th percentile"


def model_centile(model, residual):
    """Return (z-score, percentile, note) for one residual."""
    if model["method"] == "normal":
        z_score = residual / model["residual_sd"]
        return z_score, 100.0 * norm.cdf(z_score), ""

    centiles, residuals = model["_centiles"], model["_residuals"]
    percentile = float(np.interp(residual, residuals, centiles))
    note = ""
    if residual < residuals[0]:
        note = f"Below empirical {centiles[0]:g}st centile"
    elif residual > residuals[-1]:
        note = f"Above empirical {centiles[-1]:g}th centile"
    return float(norm.ppf(percentile / 100.0)), percentile, note


def model_expected(model, predictors):
    """Expected (mean) value of a measurement for given predictor values."""
    return model["coefficients"]["const"] + sum(
        model["coefficients"][p] * float(predictors[p]) for p in model["predictors"])


def range_warning(model, predictors):
    """Flag predictor values outside the range the model was fitted on."""
    warnings = []
    for name, (low, high) in model.get("predictor_range", {}).items():
        value = predictors[name]
        if value < low or value > high:
            warnings.append(f"{name} {value:g} outside fitted range {low:g}-{high:g} (extrapolated)")
    return "; ".join(warnings)


def score_measurement(subject, row, models, predictors, presenting_status):
    """Score one Stage 6 measurement against its normative model."""
    measurement = row["measurement"]
    unit = row["unit"] if pd.notna(row["unit"]) else ""
    value = pd.to_numeric(row["value"], errors="coerce")
    model = models["models"].get(measurement)

    result = {
        "subject": subject,
        "section": row["section"],
        "measurement": measurement,
        "value": row["value"],
        "unit": unit,
        "reference": "",
        "height_cm": predictors[HEIGHT],
        "ga_weeks": predictors[GA],
        "method": "",
        "expected": np.nan,
        "z_score": np.nan,
        "percentile": np.nan,
        "verdict": "Not assessed",
        "reason": "",
        "range_warning": "",
        "normative_model": models["name"],
    }

    if measurement in NOT_SCORED:
        result["verdict"] = "Reported only"
        result["reason"] = NOT_SCORED[measurement]
        return result
    if model is None:
        result["reason"] = "Normative model not found"
        return result

    result["reference"] = " + ".join(model["predictors"]) or "None (cohort mean)"
    result["method"] = model["method"]

    if not np.isfinite(value):
        if model["method"] == "empirical" and presenting_status != PRESENTING_OK:
            result["verdict"] = "Not applicable"
            result["reason"] = presenting_status or "Presenting section undefined"
        else:
            result["reason"] = "Missing or non-numeric value"
        return result

    missing = [p for p in model["predictors"]
               if predictors[p] is None or not np.isfinite(predictors[p])]
    if missing:
        result["reason"] = "Missing " + " and ".join(missing)
        return result

    expected = model_expected(model, predictors)
    z_score, percentile, note = model_centile(model, float(value) - expected)

    result.update({
        "value": float(value),
        "expected": expected,
        "z_score": z_score,
        "percentile": percentile,
        "verdict": percentile_verdict(percentile),
        "reason": "; ".join(x for x in [percentile_reason(percentile), note] if x),
        "range_warning": range_warning(model, predictors),
    })
    return result


def presenting_section_status(biometry):
    """Read the presenting-section status row written by Stage 6."""
    rows = biometry[biometry["measurement"] == PRESENTING_STATUS_ROW]
    if rows.empty or pd.isna(rows.iloc[0]["value"]):
        return ""
    return str(rows.iloc[0]["value"])


def build_main_qc(subject, biometry, models, predictors):
    """Create the main long-format normative QC table (incl. literature indices)."""
    status = presenting_section_status(biometry)
    rows = [
        score_measurement(subject, row, models, predictors, status)
        for _, row in biometry.iterrows()
        if row["measurement"] != PRESENTING_STATUS_ROW
    ]
    return pd.DataFrame(rows)


# =============================================================================
# Literature indices (published cut-offs; independent of the normative models)
# =============================================================================

def interpret_literature_index(name, value):
    """Apply the agreed literature-index interpretation rules."""
    if not np.isfinite(value):
        return "", "Not assessed", "Missing or non-numeric value"

    if name == "FPI":
        if value <= 0:
            return "<= 0", "Favourable", "Head-based fetal size does not exceed estimated pelvic capacity"
        return "> 0", "Unfavourable", "Head-based fetal size exceeds estimated pelvic capacity"

    if name == "Magnin index":
        if value > 230:
            return "> 230 mm", "Normal", "Pelvic dimensions are considered adequate"
        if value > 220:
            return "> 220-230 mm", "Favourable", "Pelvic dimensions are generally favourable for vaginal delivery"
        if value >= 210:
            return "210-220 mm", "Uncertain", "Pelvic dimensions are borderline"
        if value >= 200:
            return "200-<210 mm", "Unfavourable", "Pelvic dimensions are reduced"
        return "< 200 mm", "Very unfavourable", "Pelvic dimensions are markedly reduced"

    if name == "HC/OC ratio":
        if value < 3.1:
            return "< 3.1", "Favourable", "Lower reported risk of labour arrest"
        if value < 3.3:
            return "3.1-<3.3", "Unfavourable", "Increased reported risk of labour arrest"
        return ">= 3.3", "Very unfavourable", "Very high reported risk of labour arrest in the source study"

    if name == "CPD index":
        if value < 9:
            return "< 9 mm", "Unfavourable", "Pelvic clearance relative to BPD is below 9 mm"
        return ">= 9 mm", "Favourable", "Pelvic clearance relative to BPD is at least 9 mm"

    if name == "CID":
        if value <= 19.8:
            return "<= 19.8 mm", "Unfavourable", "Smaller fetal-pelvic clearance, associated with higher cesarean risk"
        return "> 19.8 mm", "Favourable", "Larger fetal-pelvic clearance, associated with lower cesarean risk"

    return "", "Not assessed", "Interpretation rule not defined"


def build_literature_table(subject, biometry):
    """Create the separate literature-indices interpretation table."""
    literature = biometry[biometry["section"] == "Literature indices"].copy()
    rows = []
    for index_name in LITERATURE_INDICES:
        matches = literature[literature["measurement"] == index_name]
        if matches.empty:
            value, unit = np.nan, ""
        else:
            row = matches.iloc[0]
            value = pd.to_numeric(row["value"], errors="coerce")
            unit = row["unit"] if pd.notna(row["unit"]) else ""
        threshold, vaginal_delivery, interpretation = interpret_literature_index(index_name, value)
        rows.append({
            "subject": subject,
            "index": index_name,
            "value": value,
            "unit": unit,
            "threshold": threshold,
            "Vaginal delivery": vaginal_delivery,
            "interpretation": interpretation,
        })
    return pd.DataFrame(rows)


# =============================================================================
# Run
# =============================================================================

def run(subject_id, paths=None):
    """Run both biometry QC outputs for one subject."""
    paths = paths or SubjectPaths(subject_id)
    paths.require(paths.biometry_csv)
    paths.make_qc_dir("biometry")
    models = load_models()

    biometry = pd.read_csv(paths.biometry_csv)
    required = {"section", "measurement", "value", "unit"}
    if not required.issubset(biometry.columns):
        raise ValueError(f"{paths.biometry_csv.name} missing columns: {sorted(required - set(biometry.columns))}")

    print(subject_id)
    predictors = load_predictors(paths)
    main_qc = build_main_qc(subject_id, biometry, models, predictors)
    literature_qc = build_literature_table(subject_id, biometry)

    main_qc.to_csv(paths.qc_biometry, index=False)
    literature_qc.to_csv(paths.qc_biometry_literature_indices, index=False)

    counts = main_qc["verdict"].value_counts().to_dict()
    print(f"  height {predictors[HEIGHT]} cm, GA {predictors[GA]} weeks (from metadata.json)")
    print("  verdicts:", counts)
    if main_qc["range_warning"].astype(bool).any():
        print("  WARNING: predictor outside fitted range (see range_warning)")
    return {"height_cm": predictors[HEIGHT], "ga_weeks": predictors[GA], "verdicts": counts}
