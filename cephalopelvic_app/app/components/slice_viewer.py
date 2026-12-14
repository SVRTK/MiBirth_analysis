"""
Linked orthogonal slice viewer: three panels (axial, coronal, sagittal), each
with its own slider. Moving a slider changes that panel's slice; clicking in a
panel moves the other two panels (and the 3-D cursor) to that point; clicking
anything in the 3-D view moves all three panels there. The callbacks live in
app.components.analysis_view, which owns the shared position store.
"""

import numpy as np
from dash import dcc, html

from pipeline import config
from visualisation import slices, style

PANEL_TITLES = {"axial": "Axial", "coronal": "Coronal", "sagittal": "Sagittal"}


def ids(prefix):
    return {
        "graph": {p: f"{prefix}-slice-{p}" for p in slices.PANELS},
        "slider": {p: f"{prefix}-slider-{p}" for p in slices.PANELS},
        "caption": {p: f"{prefix}-caption-{p}" for p in slices.PANELS},
        "ijk": f"{prefix}-ijk",
    }


def caption(vol, panel, ijk):
    fixed = slices.PANEL_AXES[panel][0]
    return f"{PANEL_TITLES[panel]}  {ijk[fixed] + 1} / {vol.shape[fixed]}"


def layout(prefix, vol, ijk):
    """Three panels with sliders, plus the label colour key."""
    i = ids(prefix)
    panels = []
    for panel in slices.PANELS:
        fixed = slices.PANEL_AXES[panel][0]
        panels.append(html.Div([
            html.Div(caption(vol, panel, ijk), id=i["caption"][panel], className="slice-caption"),
            dcc.Graph(id=i["graph"][panel], figure=slices.panel_figure(vol, panel, ijk),
                      config={"displayModeBar": False, "scrollZoom": True}, className="slice-graph"),
            dcc.Slider(id=i["slider"][panel], min=0, max=vol.shape[fixed] - 1, step=1, value=ijk[fixed],
                       marks=None, updatemode="drag", tooltip={"placement": "bottom", "always_visible": False}),
        ], className="slice-panel"))
    return html.Div([
        html.Div(panels, className="slice-row"),
        label_key(vol),
        dcc.Store(id=i["ijk"], data=list(ijk)),
    ])


def label_key(vol):
    """Colour key for the segmentation overlay (groups present in this volume)."""
    present = set(int(v) for v in np.unique(vol.labels) if v)
    names = {**config.PELVIS_LABEL_NAMES, **config.HEAD_LABEL_NAMES}
    items = []
    for labels, colour in style.LABEL_GROUP_COLOURS.items():
        shown = [l for l in labels if l in present]
        if shown:
            items.append(html.Span([
                html.Span(className="swatch", style={"backgroundColor": colour}),
                ", ".join(f"{names[l]} ({l})" for l in shown),
            ], className="key-item"))
    kinds = {kind for _, _, kind in vol.landmarks}
    if "pelvis" in kinds:
        items.append(html.Span([html.Span("○", className="key-symbol"), "pelvis landmark"], className="key-item"))
    if "head" in kinds:
        items.append(html.Span([html.Span("◇", className="key-symbol"), "head landmark"], className="key-item"))
    items.append(html.Span("Landmarks are shown on slices within 6 mm of them. Click a panel to move the others there; "
                           "scroll to zoom, drag to pan.", className="key-hint"))
    return html.Div(items, className="label-key")
