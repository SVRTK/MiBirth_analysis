"""
Plotly trace builders shared by the three 3-D views.

Every measurement overlay is a separate trace whose legend entry is the
measurement name and value (from <id>-biometry.csv), hidden by default
(visible="legendonly") so the user toggles what to see. Each overlay trace
carries meta={"measurement": <name>} so the app can toggle it from a table.
"""

import numpy as np
import plotly.graph_objects as go

from pipeline import geometry
from visualisation import style
from visualisation.meshes import get_mesh


def _xyz(points):
    points = np.atleast_2d(np.asarray(points, dtype=float))
    return dict(x=points[:, 0], y=points[:, 1], z=points[:, 2])


def mesh(paths, name, label, colour, opacity, rank):
    """Anatomy surface from the mesh cache (None if the structure is absent)."""
    m = get_mesh(paths, name)
    if m is None:
        return None
    verts, faces = m
    return go.Mesh3d(
        **_xyz(verts), i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
        color=colour, opacity=opacity, name=label, showlegend=True,
        legendrank=rank, hoverinfo="name", flatshading=False,
        lighting=dict(ambient=0.55, diffuse=0.7, specular=0.1, roughness=0.9),
    )


def landmarks(points, names, label, marker, rank, legendgroup=None):
    """Landmark markers with hover name and world coordinates."""
    labels = sorted(points)
    return go.Scatter3d(
        **_xyz([points[l] for l in labels]), mode="markers",
        marker=dict(size=marker["size"], color=marker["color"], symbol=marker["symbol"]),
        text=[names(l) for l in labels], customdata=labels,
        name=label, legendrank=rank, legendgroup=legendgroup,
        hovertemplate="%{text}<br>x %{x:.1f}, y %{y:.1f}, z %{z:.1f} mm<extra></extra>",
    )


def _overlay(trace_kwargs, measurement, legend_label, rank, visible):
    return dict(
        name=legend_label, legendrank=rank, meta={"measurement": measurement},
        visible=True if visible else "legendonly",
        hovertemplate=f"{legend_label}<extra></extra>", **trace_kwargs,
    )


def line(p1, p2, measurement, legend_label, colour, rank, dash="solid", visible=False):
    """Straight distance between two points."""
    return go.Scatter3d(**_overlay(dict(
        **_xyz([p1, p2]), mode="lines+markers",
        line=dict(color=colour, width=style.LINE_WIDTH, dash=dash),
        marker=dict(size=3, color=colour),
    ), measurement, legend_label, rank, visible))


def polyline(points, measurement, legend_label, colour, rank, closed=False, dash="solid", visible=False):
    """Polyline / closed contour through world points."""
    points = np.asarray(points, dtype=float)
    if closed:
        points = np.vstack([points, points[:1]])
    return go.Scatter3d(**_overlay(dict(
        **_xyz(points), mode="lines",
        line=dict(color=colour, width=style.LINE_WIDTH, dash=dash),
    ), measurement, legend_label, rank, visible))


def spline(points_by_label, labels, measurement, legend_label, colour, rank, visible=False):
    """The same spline Stage 6 measured (pipeline.geometry.spline_curve)."""
    curve = geometry.spline_curve(points_by_label, labels)
    return polyline(curve, measurement, legend_label, colour, rank, dash="dot", visible=visible)


def angle(p1, vertex, p2, measurement, legend_label, colour, rank, visible=False):
    """Two arms meeting at the vertex."""
    return go.Scatter3d(**_overlay(dict(
        **_xyz([p1, vertex, p2]), mode="lines+markers",
        line=dict(color=colour, width=style.LINE_WIDTH, dash="dash"),
        marker=dict(size=3, color=colour),
    ), measurement, legend_label, rank, visible))


def plane_disc(plane, label, colour, rank, margin=5.0, visible=True, segments=60):
    """
    Translucent disc in a fitted pelvic plane (pipeline.geometry.pelvic_planes),
    centred on the plane centre and just covering its defining landmarks.
    """
    centre, normal = plane["centre"], plane["normal"]
    axis1, axis2 = geometry.plane_basis(normal)
    rel = plane["points"] - centre
    radius = np.linalg.norm(np.column_stack([rel @ axis1, rel @ axis2]), axis=1).max() + margin
    theta = np.linspace(0, 2 * np.pi, segments, endpoint=False)
    ring = centre + radius * (np.outer(np.cos(theta), axis1) + np.outer(np.sin(theta), axis2))
    vertices = np.vstack([centre, ring])
    j = np.arange(1, segments + 1)
    return go.Mesh3d(
        **_xyz(vertices), i=np.zeros(segments, dtype=int), j=j, k=np.roll(j, -1),
        color=colour, opacity=style.PLANE_OPACITY, name=label, showlegend=True,
        legendrank=rank, hoverinfo="name", visible=True if visible else "legendonly",
        meta={"plane": label},
    )


def note(text, rank):
    """Legend-only entry with no geometry (e.g. 'Presenting section: head above inlet')."""
    return go.Scatter3d(
        x=[None], y=[None], z=[None], mode="markers", marker=dict(size=1, color=style.MUTED),
        name=text, legendrank=rank, visible="legendonly", hoverinfo="skip",
    )


def cursor(point_world, label="Slice position"):
    """Marker for the slice viewer's current position (links 3-D and 2-D views)."""
    return go.Scatter3d(
        **_xyz([point_world]), mode="markers",
        marker=dict(size=style.CURSOR["size"], color=style.CURSOR["color"], symbol=style.CURSOR["symbol"]),
        name=label, legendrank=999, hovertemplate=f"{label}<extra></extra>",
        meta={"cursor": True},
    )


def add(fig, *traces):
    for trace in traces:
        if trace is not None:
            fig.add_trace(trace)
