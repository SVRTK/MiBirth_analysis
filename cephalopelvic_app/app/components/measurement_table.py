"""
Measurement table: value, expected value, z-score, centile and reference-range
verdict from <id>-biometry-qc.csv. Selecting a row shows that measurement's
overlay in the 3-D view and highlights its reference chart; the "Chart ↓"
cell also scrolls to that chart.
"""

import pandas as pd
from dash import dash_table

from app.components import ui

UNIT_DISPLAY = {"mm": "mm", "mm^2": "mm²", "deg": "°", "%": "%", "ratio": ""}


def load_rows(paths, sections):
    """QC-6 rows (dicts) for the given biometry sections, in CSV order."""
    paths.require(paths.qc_biometry)
    df = pd.read_csv(paths.qc_biometry, keep_default_na=False)
    return df[df["section"].isin(sections)].to_dict("records")


def _value(row):
    unit = UNIT_DISPLAY.get(row["unit"], row["unit"])
    try:
        decimals = 2 if row["unit"] == "ratio" else 1
        return f"{float(row['value']):.{decimals}f} {unit}".strip()
    except (TypeError, ValueError):
        return str(row["value"]) if row["value"] != "" else "n/a"


def _note(row):
    parts = [row.get("reason", ""), row.get("range_warning", "")]
    return "; ".join(p for p in parts if p)


CHART_LINK = "Chart ↓"


def table(id, rows, charted=()):
    """charted: measurements with a reference chart; their rows get a "Chart ↓" link cell."""
    data = [{
        "measurement": r["measurement"],
        "value": _value(r),
        "expected": ui.fmt(r["expected"], 1),
        "z": ui.fmt(r["z_score"], 2),
        "centile": ui.fmt(r["percentile"], 0),
        "verdict": ui.verdict_text(r["verdict"]),
        "verdict_raw": r["verdict"],
        "note": _note(r),
        "chart": CHART_LINK if r["measurement"] in charted else "",
    } for r in rows]
    columns = [
        {"name": "Measurement", "id": "measurement"},
        {"name": "Value", "id": "value"},
        {"name": "Expected", "id": "expected"},
        {"name": "z", "id": "z"},
        {"name": "Centile", "id": "centile"},
        {"name": "Reference range", "id": "verdict"},
        {"name": "Note", "id": "note"},
        {"name": "", "id": "chart"},
    ]
    return dash_table.DataTable(
        id=id, data=data, columns=columns, page_size=len(data) or 1,
        style_data_conditional=ui.verdict_styles("verdict_raw", "verdict") + [
            {"if": {"state": "active"}, "backgroundColor": "#e8f0fb", "border": "none",
             "borderBottom": "1px solid #e1e0d9"},
        ],
        style_cell_conditional=[
            {"if": {"column_id": "note"}, "color": "#52514e", "fontSize": "12px", "minWidth": "160px"},
            {"if": {"column_id": "value"}, "whiteSpace": "nowrap"},
            {"if": {"column_id": "verdict"}, "whiteSpace": "nowrap"},
            {"if": {"column_id": "chart"}, "whiteSpace": "nowrap", "color": "#2a78d6", "textDecoration": "underline",
             "cursor": "pointer", "fontSize": "12px"},
        ],
        tooltip_header={"z": "z-score against the normative model",
                        "centile": "Normative centile (MiBirth cohort, n=367)"},
        **ui.TABLE_STYLE,
    )
