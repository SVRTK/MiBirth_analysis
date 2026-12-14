#!/usr/bin/env python3
"""Inference QC for Stage 5 biometry.

Outputs per subject:
1. <id>-biometry-qc.csv                    normative scoring
2. <id>-biometry-literature-indices.csv    literature-index interpretation

Normative scoring uses the exported ISMRM normative models
(normative_models/normative_models_v1_n367.json): one OLS model per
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

Maternal height and GA at MRI are given by the user:
- several subjects: a CSV with columns subject_id, height_cm, ga_weeks
  (--metadata cases.csv). GA may be decimal weeks (37.4) or weeks+days (37+3).
- one subject: --height <cm> --ga <weeks> (these override the CSV).
If a subject has no values, measurements whose model needs them are not
scored (reason "Missing ..."); all other measurements are scored as usual.

The time-to-delivery model is retrospective and is not used for inference QC.
"""

from functools import lru_cache
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from scipy.stats import norm

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent
BIOMETRY_DIR = PROJECT_ROOT / "outputs_test" / "step5_biometry"
MODEL_PATH = PROJECT_ROOT / "normative_models" / "normative_models_v1_n367.json"
OUTPUT_DIR = PROJECT_ROOT / "outputs_test" / "qc_outputs" / "step5_qc_biometry"
METADATA_COLUMNS = ["subject_id", "height_cm", "ga_weeks"]

# Plausible input ranges, to catch wrong units (e.g. height in metres, GA in days).
# Values inside these limits but outside the fitted range are scored and flagged.
HEIGHT_LIMITS_CM = (100.0, 230.0)
GA_LIMITS_WEEKS = (20.0, 45.0)

HEIGHT = "Height (cm)"
GA = "GA at MRI (weeks)"

# Rows of <id>-biometry.csv that are reported without a normative centile.
NOT_SCORED = {
    "Occiput rotation": "Circular angle: reported without normative centile",
    "Occiput position": "Categorical: reported without normative centile",
}
# Status row written by run_biometry.py; used as the reason, not output as a row.
PRESENTING_STATUS_ROW = "Presenting section status"
PRESENTING_OK = "Head intersects inlet"

LITERATURE_INDICES = ["FPI", "Magnin index", "HC/OC ratio", "CPD index", "CID"]


# =============================================================================
# Inputs
# =============================================================================

def parse_ga(value):
    """GA in weeks from decimal weeks (37.4) or weeks+days (37+3). Blank -> NaN."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    text = str(value).strip()
    if text == "":
        return np.nan
    if "+" in text:
        weeks, days = text.split("+", 1)
        try:
            weeks, days = int(weeks), int(days)
        except ValueError:
            raise ValueError(f"GA '{text}' not understood: use decimal weeks (37.4) or weeks+days (37+3)") from None
        if not 0 <= days <= 6:
            raise ValueError(f"GA '{text}': days must be 0-6")
        return weeks + days / 7.0
    try:
        return float(text)
    except ValueError:
        raise ValueError(f"GA '{text}' not understood: use decimal weeks (37.4) or weeks+days (37+3)") from None


def check_predictors(height, ga, where=""):
    """Stop with a clear message if a value looks like the wrong unit."""
    where = f" ({where})" if where else ""
    low, high = HEIGHT_LIMITS_CM
    if height is not None and np.isfinite(height) and not low <= height <= high:
        raise ValueError(f"Maternal height {height:g}{where} is outside {low:g}-{high:g}: "
                         f"height must be in cm (e.g. 165, not 1.65)")
    low, high = GA_LIMITS_WEEKS
    if ga is not None and np.isfinite(ga) and not low <= ga <= high:
        raise ValueError(f"GA at MRI {ga:g}{where} is outside {low:g}-{high:g}: "
                         f"GA must be in weeks (e.g. 37.4 or 37+3)")


def load_metadata(path):
    """
    Read and check the subject metadata CSV (columns subject_id, height_cm,
    ga_weeks). Returns {subject_id: {HEIGHT: cm, GA: weeks}}; blanks become NaN.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Metadata CSV not found: {path}")
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    table.columns = [c.strip() for c in table.columns]

    missing = [c for c in METADATA_COLUMNS if c not in table.columns]
    if missing:
        raise ValueError(f"{path.name} is missing column(s) {missing}; "
                         f"expected columns: {', '.join(METADATA_COLUMNS)}")

    table["subject_id"] = table["subject_id"].str.strip()
    duplicated = sorted(set(table.loc[table["subject_id"].duplicated(), "subject_id"]))
    if duplicated:
        raise ValueError(f"{path.name}: subject(s) listed more than once: {duplicated}")

    metadata = {}
    for line, row in enumerate(table.itertuples(index=False), start=2):
        if row.subject_id == "":
            continue
        text = row.height_cm.strip()
        try:
            height = float(text) if text else np.nan
        except ValueError:
            raise ValueError(f"{path.name} line {line}: height_cm '{text}' is not a number") from None
        try:
            ga = parse_ga(row.ga_weeks)
        except ValueError as error:
            raise ValueError(f"{path.name} line {line}: {error}") from None
        check_predictors(height, ga, f"{path.name} line {line}, {row.subject_id}")
        metadata[row.subject_id] = {HEIGHT: height, GA: ga}
    return metadata


def load_predictors(subject, metadata=None, height_override=None, ga_override=None):
    """Maternal height and GA at MRI: command-line values first, then the metadata CSV."""
    row = (metadata or {}).get(subject, {})
    height = height_override if height_override is not None else row.get(HEIGHT, np.nan)
    ga = ga_override if ga_override is not None else row.get(GA, np.nan)
    return {HEIGHT: height, GA: ga}


def describe_predictors(predictors):
    """One-line summary of the predictors used, for the console."""
    def show(value, unit):
        return f"{value:g} {unit}" if value is not None and np.isfinite(value) else "missing"
    return f"height {show(predictors[HEIGHT], 'cm')}, GA {show(predictors[GA], 'weeks')}"


def load_models(path=MODEL_PATH):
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


def range_warning(model, predictors):
    """Flag predictor values outside the range the model was fitted on."""
    warnings = []
    for name, (low, high) in model.get("predictor_range", {}).items():
        value = predictors[name]
        if value < low or value > high:
            warnings.append(f"{name} {value:g} outside fitted range {low:g}-{high:g} (extrapolated)")
    return "; ".join(warnings)


def score_measurement(subject, row, models, predictors, presenting_status):
    """Score one Stage 5 measurement against its normative model."""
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

    expected = model["coefficients"]["const"] + sum(
        model["coefficients"][p] * float(predictors[p]) for p in model["predictors"])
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
    """Read the presenting-section status row written by run_biometry.py."""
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
# Main
# =============================================================================

def run_qc(subject, models, metadata=None, height_override=None, ga_override=None):
    """Run both biometry QC outputs for one subject."""
    biometry_path = BIOMETRY_DIR / f"{subject}-biometry.csv"
    if not biometry_path.exists():
        raise FileNotFoundError(f"Missing: {biometry_path}")

    biometry = pd.read_csv(biometry_path)
    required = {"section", "measurement", "value", "unit"}
    if not required.issubset(biometry.columns):
        raise ValueError(f"{biometry_path.name} missing columns: {sorted(required - set(biometry.columns))}")

    predictors = load_predictors(subject, metadata, height_override, ga_override)
    print("  predictors:", describe_predictors(predictors))
    main_qc = build_main_qc(subject, biometry, models, predictors)
    literature_qc = build_literature_table(subject, biometry)
    return main_qc, literature_qc


def main():
    parser = argparse.ArgumentParser(description="Inference QC for Stage 5 biometry")
    parser.add_argument("subjects", nargs="*", help="Subject IDs. If omitted, process all Stage 5 biometry files.")
    parser.add_argument("--metadata", type=Path,
                        help="CSV with columns subject_id, height_cm, ga_weeks (GA as 37.4 or 37+3).")
    parser.add_argument("--height", type=float, help="Maternal height in cm (one subject only; overrides --metadata).")
    parser.add_argument("--ga", type=parse_ga, help="GA at MRI in weeks, e.g. 37.4 or 37+3 (one subject only; overrides --metadata).")
    parser.add_argument("--models", type=Path, default=MODEL_PATH, help="Normative model JSON.")
    args = parser.parse_args()

    models = load_models(args.models)
    meta = models["meta"]
    print(f"Normative models: {models['name']} ({len(models['models'])} measurements, "
          f"n={meta.get('n_women', '?')}, created {meta.get('created', '?')})")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.subjects:
        subjects = args.subjects
    else:
        subjects = [path.name.replace("-biometry.csv", "") for path in sorted(BIOMETRY_DIR.glob("*-biometry.csv"))]

    if (args.height is not None or args.ga is not None) and len(subjects) != 1:
        raise ValueError("--height and --ga can only be used when processing one subject; "
                         "use --metadata for several subjects")
    check_predictors(args.height, args.ga, "command line")
    metadata = load_metadata(args.metadata) if args.metadata else {}
    no_values = [s for s in subjects if s not in metadata] if args.height is None and args.ga is None else []
    if no_values:
        print(f"WARNING: no height/GA given for {len(no_values)} subject(s): {', '.join(no_values)}")
        print("         measurements whose model needs them will not be scored")

    print(f"Processing {len(subjects)} subject(s)")
    for subject in subjects:
        print(f"Processing {subject}")
        try:
            main_qc, literature_qc = run_qc(subject, models, metadata, args.height, args.ga)
            main_path = OUTPUT_DIR / f"{subject}-biometry-qc.csv"
            literature_path = OUTPUT_DIR / f"{subject}-biometry-literature-indices.csv"
            main_qc.to_csv(main_path, index=False)
            literature_qc.to_csv(literature_path, index=False)
            counts = main_qc["verdict"].value_counts().to_dict()
            print("  verdicts:", counts)
            if main_qc["range_warning"].astype(bool).any():
                print("  WARNING: predictor outside fitted range (see range_warning)")
            print("  saved:", main_path)
            print("  saved:", literature_path)
        except Exception as error:
            print("  ERROR:", error)


if __name__ == "__main__":
    main()
