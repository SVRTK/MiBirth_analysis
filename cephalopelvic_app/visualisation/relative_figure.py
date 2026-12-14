"""
Relative cephalopelvic view (ported from full_roi_relative_cephalopelvic_visualisation_updated.ipynb).

Original subject space: cleaned pelvis, fetal head and eyes, both landmark
sets, the inlet and midpelvic planes, the leading point, progression depths,
pubic distance, angle of progression, the presenting cross-section at the
inlet (contour, centred AP/transverse chords, largest diameter), the inlet
area contour and the occiput rotation.

Changes from the notebook:
- Leading point from the cleaned fetal-head labels 10-15 (as Stage 6), not label 10.
- All geometry from pipeline.geometry; values from <id>-biometry.csv.
- Occiput rotation: zero-length axes are guarded (shown as "n/a"), as in Stage 6.
- An undefined presenting section is shown as a legend note with its status.
"""

import plotly.graph_objects as go

from pipeline import geometry
from visualisation import data, style, traces
from visualisation.head_figure import landmark_name

OCCIPUT_ARROW_MM = 35.0


def build(paths, cursor_world=None, title=None):
    """Relative cephalopelvic figure for one subject."""
    space = data.original_space(paths)
    pelvis = space["pelvis_landmarks"]
    head = space["head_landmarks"]
    head_points = space["head_points"]
    biometry = data.Biometry(paths)
    fig = go.Figure()

    # ----- Anatomy and landmarks -----
    traces.add(fig,
        traces.mesh(paths, "pelvis", "Pelvis bones", style.BONE, style.BONE_OPACITY, 1),
        traces.mesh(paths, "head", "Fetal head", style.HEAD, style.HEAD_OPACITY, 2),
        traces.mesh(paths, "eyes", "Eyes", style.EYES, style.EYES_OPACITY, 3),
        traces.landmarks(pelvis, lambda l: f"Pelvis landmark {l}", "Pelvis landmarks", style.PELVIS_LANDMARK, 4),
        traces.landmarks(head, landmark_name, "Fetal head landmarks", style.HEAD_LANDMARK, 5),
    )

    # ----- Planes -----
    planes = geometry.pelvic_planes(pelvis)
    inlet, midpelvis = planes["inlet"], planes["midpelvis"]
    traces.add(fig,
        traces.plane_disc(inlet, "Inlet plane (PIC)", style.INLET_PLANE, 10, visible=False),
        traces.plane_disc(midpelvis, "Midpelvic plane (MPC)", style.MIDPELVIS_PLANE, 11, visible=False),
    )

    # ----- Leading point and progression -----
    inferior = pelvis[geometry.INFERIOR_REFERENCE_LABEL]
    lead = geometry.leading_point(head_points, inlet["points"], inferior)
    fig.add_trace(go.Scatter3d(
        x=[lead[0]], y=[lead[1]], z=[lead[2]], mode="markers",
        marker=dict(size=style.LEADING_POINT["size"], color=style.LEADING_POINT["color"],
                    symbol=style.LEADING_POINT["symbol"]),
        name="Leading point (head labels 10-15)", legendrank=20, visible="legendonly",
        hovertemplate="Leading point<extra></extra>",
    ))

    for name, plane, colour, rank in [
        ("Inlet progression", inlet, style.INLET_PLANE, 21),
        ("Midpelvic progression", midpelvis, style.MIDPELVIS_PLANE, 22),
    ]:
        signed = float((lead - plane["centre"]) @ plane["normal"])
        projected = lead - signed * plane["normal"]
        traces.add(fig, traces.line(lead, projected, name, biometry.label(name), colour, rank, dash="dash"))

    traces.add(fig,
        traces.line(lead, pelvis[12], "Pubic distance", biometry.label("Pubic distance"), style.DIAMETER, 23),
        traces.angle(pelvis[14], pelvis[12], lead, "Angle of progression",
                     biometry.label("Angle of progression"), style.ANGLE, 24),
    )

    # ----- Presenting cross-section at the inlet -----
    section = geometry.presenting_diameters_geometry(head_points, inlet["points"], inferior, pelvis)
    status = biometry.text("Presenting section status")
    if section["contour"] is not None and status == geometry.STATUS_OK:
        traces.add(fig,
            traces.polyline(section["contour"], "Presenting head area",
                            biometry.label("Presenting head area", 0), style.AREA, 30, closed=True),
            traces.line(*section["ap_endpoints"], "Presenting AP diameter",
                        biometry.label("Presenting AP diameter"), style.DIAMETER, 31),
            traces.line(*section["transverse_endpoints"], "Presenting transverse diameter",
                        biometry.label("Presenting transverse diameter"), style.DIAMETER, 32, dash="dash"),
            traces.line(*section["max_endpoints"], "Presenting max diameter",
                        biometry.label("Presenting max diameter"), style.DIAMETER, 33, dash="dot"),
        )
    else:
        traces.add(fig, traces.note(f"Presenting section: {status or 'undefined'}", 30))

    inlet_area = geometry.pelvic_inlet_area_geometry(pelvis)
    traces.add(fig, traces.polyline(inlet_area["contour"], "Inlet area", biometry.label("Inlet area", 0),
                                    style.AREA, 34, closed=True, dash="dash"))

    # ----- Occiput rotation -----
    occiput = geometry.occiput_rotation_geometry(head, pelvis, inlet["points"], inferior)
    position = biometry.text("Occiput position")
    label = f"{biometry.label('Occiput rotation')} ({position})"
    if occiput["occiput_axis"] is None:
        traces.add(fig, traces.note(f"Occiput rotation: n/a ({position or 'Unknown'})", 40))
    else:
        centre = occiput["plane_centre"]
        pelvic_end = centre + OCCIPUT_ARROW_MM * occiput["pelvic_ap"]
        occiput_end = centre + OCCIPUT_ARROW_MM * occiput["occiput_axis"]
        traces.add(fig, traces.angle(pelvic_end, centre, occiput_end, "Occiput rotation", label, style.ROTATION, 40))

    if cursor_world is not None:
        traces.add(fig, traces.cursor(cursor_world))

    fig.update_layout(**style.scene_layout(title))
    return fig
