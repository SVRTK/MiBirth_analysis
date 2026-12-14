"""Maternal pelvimetry view."""

import dash

from app.components.analysis_view import make_view
from pipeline import geometry
from visualisation import data, pelvis_figure

dash.register_page(__name__, path="/pelvimetry", name="Pelvimetry", order=1)


def _start(paths):
    return geometry.pelvic_planes(data.original_space(paths)["pelvis_landmarks"])["inlet"]["centre"]


layout = make_view(
    prefix="pelv",
    title="Maternal pelvimetry",
    intro="Pelvic bones and landmarks in the subject's scanner space. The inlet (PIC) and midpelvic (MPC) planes are "
          "shown; the outlet plane is a visual reference only, not a measurement.",
    figure_module=pelvis_figure,
    space="original",
    sections=["Pelvis"],
    start_point=_start,
    overlay="pelvis",
)
