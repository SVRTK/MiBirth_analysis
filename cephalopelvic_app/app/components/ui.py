"""
Small shared UI pieces: verdict display, cards, table styling, number formatting.

Verdicts always show an icon + text label; the status colour is a third cue
(a coloured left border), never the only one. Status colours are reserved for
verdicts and never used for data series.
"""

import math

import pandas as pd
from dash import dash_table, html

GOOD, WARNING, SERIOUS, CRITICAL, MUTED = "#0ca30c", "#fab219", "#ec835a", "#d03b3b", "#898781"

# verdict text -> (icon, status colour)
VERDICTS = {
    # Stage QC
    "Good": ("✓", GOOD),
    "Acceptable": ("!", WARNING),
    "QC concern": ("✕", CRITICAL),
    # Normative scoring
    "Within reference range": ("✓", GOOD),
    "Near reference limit": ("!", WARNING),
    "Outside reference range": ("✕", CRITICAL),
    "Not assessed": ("–", MUTED),
    "Not applicable": ("–", MUTED),
    "Reported only": ("–", MUTED),
    # Literature indices
    "Normal": ("✓", GOOD),
    "Favourable": ("✓", GOOD),
    "Uncertain": ("!", WARNING),
    "Unfavourable": ("▲", SERIOUS),
    "Very unfavourable": ("✕", CRITICAL),
    # Run states
    "completed": ("✓", GOOD),
    "done": ("✓", GOOD),
    "skipped": ("✓", MUTED),
    "running": ("●", "#2a78d6"),
    "qc": ("●", "#2a78d6"),
    "pending": ("○", MUTED),
    "new": ("○", MUTED),
    "failed": ("✕", CRITICAL),
    "interrupted": ("!", WARNING),
}


def verdict_text(verdict):
    if verdict is None or (isinstance(verdict, float) and math.isnan(verdict)) or verdict == "":
        return ""
    icon, _ = VERDICTS.get(str(verdict), ("", MUTED))
    return f"{icon} {verdict}".strip()


def verdict_badge(verdict, label=None):
    """Inline badge: icon + text with a coloured left border."""
    icon, colour = VERDICTS.get(str(verdict), ("", MUTED))
    return html.Span(f"{icon} {label or verdict}".strip(), className="badge",
                     style={"borderLeftColor": colour})


def verdict_styles(column="verdict_raw", target="verdict"):
    """DataTable conditional styles: coloured left border on the verdict cell."""
    return [
        {"if": {"filter_query": f'{{{column}}} = "{name}"', "column_id": target},
         "borderLeft": f"4px solid {colour}"}
        for name, (_, colour) in VERDICTS.items()
    ]


def fmt(value, decimals=1):
    """Number for display ('' for missing)."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return "" if value is None or (isinstance(value, float) and math.isnan(value)) else str(value)
    if math.isnan(value):
        return ""
    return f"{value:.{decimals}f}"


TABLE_STYLE = dict(
    style_table={"overflowX": "auto"},
    style_cell={"fontFamily": 'system-ui, -apple-system, "Segoe UI", sans-serif', "fontSize": "13px",
                "padding": "4px 8px", "textAlign": "left", "whiteSpace": "normal", "height": "auto",
                "border": "none", "borderBottom": "1px solid #e1e0d9"},
    style_header={"fontWeight": "600", "backgroundColor": "#f9f9f7", "borderBottom": "1px solid #c3c2b7"},
    css=[{"selector": ".dash-spreadsheet td.focused", "rule": "background-color: #e8f0fb !important;"}],
)


def simple_table(df, id=None, numeric_decimals=2, verdict_column="verdict", page_size=None, labels=None, **kwargs):
    """DataTable from a DataFrame: numbers rounded, verdict column with icon + border.

    labels: optional {column id: header text}.
    """
    labels = labels or {}
    df = df.copy()
    for column in df.columns:
        if pd.api.types.is_float_dtype(df[column]):
            df[column] = df[column].map(lambda v: fmt(v, numeric_decimals))
        elif pd.api.types.is_bool_dtype(df[column]):
            df[column] = df[column].map({True: "yes", False: "no"})
    styles = []
    if verdict_column in df.columns:
        df["verdict_raw"] = df[verdict_column].fillna("")
        df[verdict_column] = df[verdict_column].map(verdict_text)
        styles = verdict_styles("verdict_raw", verdict_column)
    df = df.fillna("")
    columns = [{"name": labels.get(c, c.replace("_", " ")), "id": c} for c in df.columns if c != "verdict_raw"]
    table_kwargs = dict(TABLE_STYLE)
    table_kwargs.update(kwargs)
    if id is not None:
        table_kwargs["id"] = id
    return dash_table.DataTable(
        data=df.to_dict("records"), columns=columns, style_data_conditional=styles,
        page_size=page_size or max(len(df), 1), **table_kwargs,
    )


def card(title, *children, className=""):
    return html.Section([html.H3(title) if title else None, *children], className=f"card {className}".strip())


def message(text, kind="info"):
    return html.Div(text, className=f"message message-{kind}")
