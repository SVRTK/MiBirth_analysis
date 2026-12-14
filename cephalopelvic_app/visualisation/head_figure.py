"""
Fetal-head biometry view (ported from fetal_head_roi_landmarks_biometry_3d_visualisation.ipynb).

Reoriented head ROI space (template orientation): head regions, eyes, the ten
final head landmarks, OFD, BPD, mentovertical and suboccipitobregmatic
diameters, and the HC ellipse. Distances are identical in reoriented and
original space (rigid transform), so the values from <id>-biometry.csv apply.

Change from the notebook: the HC ellipse is centred on the OFD midpoint
(frontal 16 - occipital 17), not on landmark 21.
"""

import numpy as np
import plotly.graph_objects as go

from pipeline import config
from visualisation import data, style, traces

HEAD_LANDMARK_DISPLAY = {
    16: "Frontal", 17: "Occipital", 18: "Parietal R", 19: "Highest vertex", 20: "Chin",
    21: "Head centre", 22: "Nape of neck", 23: "Parietal L", 25: "Bregma", 26: "Subocciput",
}

DISTANCES = [
    ("OFD", 16, 17),
    ("BPD", 18, 23),
    ("Mentovertical diameter", 20, 19),
    ("Suboccipitobregmatic diameter", 25, 26),
]


def landmark_name(label):
    return f"{HEAD_LANDMARK_DISPLAY.get(label, 'Landmark')} ({label})"


def hc_ellipse(points, n_samples=160):
    """
    Ellipse with OFD and BPD as its diameters, centred on the OFD midpoint, in
    the plane spanned by the OFD direction and the BPD direction made
    orthogonal to it. Its Ramanujan circumference is the reported HC.
    """
    ofd_vec = points[17] - points[16]
    ofd = np.linalg.norm(ofd_vec)
    bpd_vec = points[23] - points[18]
    bpd = np.linalg.norm(bpd_vec)

    axis1 = ofd_vec / ofd
    axis2 = bpd_vec - np.dot(bpd_vec, axis1) * axis1
    axis2 /= np.linalg.norm(axis2)
    centre = (points[16] + points[17]) / 2.0

    t = np.linspace(0, 2 * np.pi, n_samples)
    return centre + np.outer((ofd / 2) * np.cos(t), axis1) + np.outer((bpd / 2) * np.sin(t), axis2)


def build(paths, cursor_world=None, title=None):
    """Fetal-head figure for one subject (reoriented head space)."""
    head = data.reoriented_head(paths)
    points = head["head_landmarks"]
    biometry = data.Biometry(paths)
    colours = style.HEAD_MEASUREMENT_COLOURS
    fig = go.Figure()

    traces.add(fig,
        traces.mesh(paths, "head_reoriented", "Head regions", style.HEAD, style.HEAD_OPACITY, 1),
        traces.mesh(paths, "eyes_reoriented", "Eyes", style.EYES, style.EYES_OPACITY, 2),
        traces.landmarks({l: points[l] for l in config.HEAD_LANDMARKS}, landmark_name,
                         "Head landmarks", style.HEAD_LANDMARK, 3),
    )

    rank = 20
    for name, a, b in DISTANCES:
        traces.add(fig, traces.line(points[a], points[b], name, biometry.label(name), colours[name], rank))
        rank += 1
    traces.add(fig, traces.polyline(hc_ellipse(points), "HC", biometry.label("HC") + " (Ramanujan)",
                                    colours["HC"], rank, closed=False))

    if cursor_world is not None:
        traces.add(fig, traces.cursor(cursor_world))

    fig.update_layout(**style.scene_layout(title))
    return fig
