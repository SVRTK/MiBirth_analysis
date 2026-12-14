"""
Normative reference charts: one panel per scored measurement of a category,
in the style of the ISMRM reference-centile figure.

    fig, panels = reference_charts("Pelvis", paths)

- Centile lines 3rd-97th (dark grey, told apart by line style; 50th thick
  black), 25th-75th shaded, labels at the right end nudged apart.
- x-axis: the model's predictor over its fitted predictor_range. GA + height
  models are drawn against height with GA fixed at this patient's GA; models
  without predictors as flat lines across GA.
- Only this patient's point is shown (hover: value and centile). Measurements
  that are not assessed keep their panel and show the reason instead.

Centiles use the same models and arithmetic as QC 6 (pipeline.qc.qc6_biometry):
normal models expected + z * residual_sd, empirical models expected + the
residual quantile (interpolated if not stored).
"""

import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import norm

from pipeline.qc import qc6_biometry as q6
from visualisation import style

HEIGHT, GA = q6.HEIGHT, q6.GA
SECTIONS = {"Pelvis": ["Pelvis"], "Fetal head": ["Fetal head"], "Relative": ["Relative", "Literature indices"]}
X_LABELS = {HEIGHT: "Maternal height (cm)", GA: "GA at MRI (weeks)"}
UNITS = {"mm": "mm", "mm^2": "mm²", "deg": "°", "%": "%", "ratio": "Ratio"}

CENTILES = [3, 10, 25, 50, 75, 90, 97]
LINE = "#2B2B2B"
STYLE = {   # matplotlib widths x ~1.2 for screen; ":" -> dot, "--" -> dash
    3: dict(color=LINE, width=1.3, dash="dot"),
    10: dict(color=LINE, width=1.3, dash="dash"),
    25: dict(color=LINE, width=1.5, dash="solid"),
    50: dict(color="black", width=3, dash="solid"),
    75: dict(color=LINE, width=1.5, dash="solid"),
    90: dict(color=LINE, width=1.3, dash="dash"),
    97: dict(color=LINE, width=1.3, dash="dot"),
}
SUFFIX = {3: "rd", 10: "th", 25: "th", 50: "th", 75: "th", 90: "th", 97: "th"}
BAND = "rgba(158,158,158,0.12)"     # 25th-75th
ACCENT = style.SLOT[1]              # this patient's point and the selected-panel highlight
GRID = "rgba(0,0,0,0.08)"

COLUMNS = 4
ROW_HEIGHT = 300                    # px per panel row
GAP = 95                            # px between rows (x title + next panel title)


def centile_value(model, predictors, centile):
    """Measurement value at a centile for given predictor values."""
    expected = q6.model_expected(model, predictors)
    if model["method"] == "normal":
        return expected + norm.ppf(centile / 100.0) * model["residual_sd"]
    return expected + float(np.interp(centile, model["_centiles"], model["_residuals"]))


def _number(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(value) else value


def _x_axis(model, models):
    """Predictor on the x-axis and its fitted range (no predictors: GA, as in the ISMRM figure)."""
    predictor = HEIGHT if HEIGHT in model["predictors"] else GA
    ranges = model.get("predictor_range") or next(m["predictor_range"] for m in models.values()
                                                   if GA in m.get("predictor_range", {}))
    return predictor, ranges[predictor]


def reference_charts(category, paths):
    """
    One figure with a panel per scored measurement of category ("Pelvis",
    "Fetal head" or "Relative"; Relative includes the literature indices).
    Returns (figure, {measurement: panel index}); panel i has border shape i
    and title annotation i (used to highlight the selected measurement).
    """
    models = q6.load_models()["models"]
    df = pd.read_csv(paths.qc_biometry, keep_default_na=False)
    rows = [r for r in df.to_dict("records")
            if r["section"] in SECTIONS[category] and r["measurement"] in models]
    patient = {HEIGHT: _number(rows[0]["height_cm"]), GA: _number(rows[0]["ga_weeks"])} if rows else {}

    titles = []
    for r in rows:
        title = f"<b>{r['measurement']}</b>"
        if len(models[r["measurement"]]["predictors"]) == 2:
            ga = patient[GA]
            title += f"<br>(GA fixed at {ga:.1f} wk)" if ga is not None else "<br>(GA not provided)"
        titles.append(title)

    n_rows = max(1, math.ceil(len(rows) / COLUMNS))
    height = n_rows * ROW_HEIGHT + (n_rows - 1) * GAP + 60
    fig = make_subplots(rows=n_rows, cols=COLUMNS, subplot_titles=titles or None,
                        vertical_spacing=GAP / height if n_rows > 1 else 0.1, horizontal_spacing=0.07)
    for title in fig.layout.annotations:
        title.font = dict(size=13, color=style.INK)

    panels = {}
    for i, r in enumerate(rows):
        panels[r["measurement"]] = i
        _panel(fig, i // COLUMNS + 1, i % COLUMNS + 1, r, models[r["measurement"]], models, patient)
        # Highlight border (hidden until the measurement is selected in the table)
        axis = fig.get_subplot(i // COLUMNS + 1, i % COLUMNS + 1)
        fig.add_shape(type="rect", xref="paper", yref="paper",
                      x0=axis.xaxis.domain[0] - 0.035, x1=axis.xaxis.domain[1] + 0.01,
                      y0=axis.yaxis.domain[0] - 50 / height, y1=axis.yaxis.domain[1] + 45 / height,
                      line=dict(color=ACCENT, width=2.5), visible=False)

    fig.update_layout(height=height, font=style.FONT, showlegend=False, hovermode="closest",
                      paper_bgcolor=style.SURFACE, plot_bgcolor=style.SURFACE,
                      margin=dict(l=50, r=20, t=50, b=50))
    return fig, panels


def _panel(fig, row, col, r, model, models, patient):
    measurement = r["measurement"]
    x_name, (x_lo, x_hi) = _x_axis(model, models)
    fixed = {p: patient[p] for p in model["predictors"] if p != x_name}
    value, percentile = _number(r["value"]), _number(r["percentile"])
    unit = UNITS.get(r["unit"], r["unit"])

    fig.update_xaxes(title_text=X_LABELS[x_name], showline=True, linecolor=style.INK_SECONDARY, mirror=False,
                     gridcolor=GRID, zeroline=False, ticks="outside", row=row, col=col)
    fig.update_yaxes(title_text=unit, showline=True, linecolor=style.INK_SECONDARY, mirror=False,
                     gridcolor=GRID, zeroline=False, ticks="outside", row=row, col=col)

    if any(v is None for v in fixed.values()):
        _message(fig, row, col, r.get("reason") or "Predictor not provided")
        return

    grid = np.linspace(x_lo, x_hi, 100)
    lines = {c: np.array([centile_value(model, {**fixed, x_name: x}, c) for x in grid]) for c in CENTILES}

    # 25th-75th band, then the centile lines
    fig.add_trace(go.Scatter(x=np.r_[grid, grid[::-1]], y=np.r_[lines[25], lines[75][::-1]], fill="toself",
                             fillcolor=BAND, line=dict(width=0), hoverinfo="skip"), row=row, col=col)
    for c in CENTILES:
        fig.add_trace(go.Scatter(x=grid, y=lines[c], mode="lines", line=STYLE[c],
                                 hovertemplate=f"{c}{SUFFIX[c]} centile: %{{y:.4g}} {unit}<extra></extra>"),
                      row=row, col=col)

    # This patient (or the reason there is no point)
    x_patient = patient.get(x_name)
    show_point = value is not None and percentile is not None and x_patient is not None
    if show_point:
        fig.add_trace(go.Scatter(
            x=[x_patient], y=[value], mode="markers",
            marker=dict(size=12, color=ACCENT, line=dict(color="white", width=2)),
            hovertemplate=(f"<b>This patient</b><br>{measurement}: {value:.4g} {unit}<br>"
                           f"Centile: {percentile:.0f}<br>{r['verdict']}<extra></extra>"),
        ), row=row, col=col)
    else:
        _message(fig, row, col, f"{r['verdict']}: {r.get('reason') or 'no value'}")

    # y-axis fitted to the 3rd-97th band and the patient's point
    y_lo, y_hi = lines[3].min(), lines[97].max()
    if show_point:
        y_lo, y_hi = min(y_lo, value), max(y_hi, value)
    pad = 0.08 * (y_hi - y_lo)
    fig.update_yaxes(range=[y_lo - pad, y_hi + pad], row=row, col=col)

    # x-axis: fitted range (widened to the patient if outside it) + room for the labels
    left, right = x_lo, x_hi
    if show_point:
        left, right = min(left, x_patient), max(right, x_patient)
    span = right - left
    fig.update_xaxes(range=[left - 0.02 * span, right + 0.18 * span], row=row, col=col)

    # Centile labels at the right-hand end, nudged apart (50th kept at its line)
    min_gap = 0.075 * (y_hi - y_lo)
    ends = [lines[c][-1] for c in CENTILES]
    pos = list(ends)
    for k in range(1, len(pos)):
        pos[k] = max(pos[k], pos[k - 1] + min_gap)
    shift = pos[CENTILES.index(50)] - ends[CENTILES.index(50)]
    for c, y in zip(CENTILES, pos):
        bold = c == 50
        fig.add_annotation(x=grid[-1] + 0.015 * span, y=y - shift, text=f"<b>{c}{SUFFIX[c]}</b>" if bold else f"{c}{SUFFIX[c]}",
                           showarrow=False, xanchor="left", yanchor="middle",
                           font=dict(size=11 if bold else 10, color="black" if bold else LINE), row=row, col=col)


def _message(fig, row, col, text):
    """Reason text in the middle of a panel (no patient point)."""
    axis = fig.get_subplot(row, col)
    fig.add_annotation(x=sum(axis.xaxis.domain) / 2, y=sum(axis.yaxis.domain) / 2, xref="paper", yref="paper",
                       text=text, showarrow=False, font=dict(size=11, color=style.INK_SECONDARY),
                       bgcolor="rgba(252,252,251,0.85)", width=int(ROW_HEIGHT * 1.1))
