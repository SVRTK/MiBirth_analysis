"""
Maternal pelvimetry view (ported from pelvis_roi_landmarks_pelvimetry_planes_3d_visualisation.ipynb).

Original subject space: cleaned pelvis bones 1-9, final pelvis landmarks,
the inlet and midpelvic planes, the outlet plane as a visual reference only,
and every pelvic measurement as a toggleable overlay, incl. the inlet-area
contour (added; previously only in the relative notebook).
"""

import plotly.graph_objects as go

from pipeline import geometry
from visualisation import data, style, traces

# (CSV measurement name, landmark a, landmark b)
DISTANCES = [
    ("Inlet AP diameter", 14, 20),
    ("Inlet transverse diameter", 18, 19),
    ("Obstetric conjugate", 13, 20),
    ("Interspinous diameter", 15, 16),
    ("Midpelvic AP diameter", 12, 17),
    ("Intertuberous diameter", 10, 11),
    ("Sacral straight length", 20, 41),
    ("Sacrococcygeal straight length", 20, 33),
    ("Coccygeal straight length", 41, 33),
]

# (CSV measurement name, ordered landmark chain) - same chains as Stage 6.
CURVES = [
    ("Right iliopectineal length", geometry.RIGHT_ILIOPECTINEAL_LABELS),
    ("Left iliopectineal length", geometry.LEFT_ILIOPECTINEAL_LABELS),
    ("Inlet circumference", geometry.INLET_CIRCUMFERENCE_LABELS),
    ("Midpelvic circumference", geometry.MIDPELVIC_CIRCUMFERENCE_LABELS),
    ("Sacral curved length", geometry.SACRAL_CURVE_LABELS),
    ("Sacrococcygeal curved length", geometry.SACROCOCCYGEAL_CURVE_LABELS),
]

# (CSV measurement name, arm, vertex, arm)
ANGLES = [
    ("Sacrococcygeal angle", 20, 41, 33),
    ("Subpubic angle", 11, 12, 10),
]


def build(paths, cursor_world=None, title=None):
    """Pelvimetry figure for one subject."""
    space = data.original_space(paths)
    points = space["pelvis_landmarks"]
    biometry = data.Biometry(paths)
    fig = go.Figure()

    # ----- Anatomy and landmarks -----
    traces.add(fig,
        traces.mesh(paths, "pelvis", "Pelvis bones", style.BONE, style.BONE_OPACITY, 1),
        traces.landmarks(points, lambda l: f"Pelvis landmark {l}", "Pelvis landmarks", style.PELVIS_LANDMARK, 2),
    )

    # ----- Planes -----
    planes = geometry.pelvic_planes(points)
    traces.add(fig,
        traces.plane_disc(planes["inlet"], "Inlet plane (PIC)", style.INLET_PLANE, 10),
        traces.plane_disc(planes["midpelvis"], "Midpelvic plane (MPC)", style.MIDPELVIS_PLANE, 11),
        traces.plane_disc(planes["outlet_reference"], "Outlet plane (visual reference)",
                          style.OUTLET_PLANE, 12, visible=False),
    )

    # ----- Measurements -----
    rank = 20
    for name, a, b in DISTANCES:
        traces.add(fig, traces.line(points[a], points[b], name, biometry.label(name), style.DIAMETER, rank))
        rank += 1
    for name, labels in CURVES:
        traces.add(fig, traces.spline(points, labels, name, biometry.label(name), style.CURVE, rank))
        rank += 1
    for name, a, vertex, b in ANGLES:
        traces.add(fig, traces.angle(points[a], points[vertex], points[b], name, biometry.label(name), style.ANGLE, rank))
        rank += 1

    inlet_area = geometry.pelvic_inlet_area_geometry(points)
    traces.add(fig, traces.polyline(inlet_area["contour"], "Inlet area", biometry.label("Inlet area", 0),
                                    style.AREA, rank, closed=True))

    if cursor_world is not None:
        traces.add(fig, traces.cursor(cursor_world))

    fig.update_layout(**style.scene_layout(title))
    return fig
