"""Fetal-head biometry view (reoriented head space)."""

import dash

from app.components.analysis_view import first_present, make_view
from visualisation import data, head_figure

dash.register_page(__name__, path="/head", name="Fetal head", order=2)


def _start(paths):
    return first_present(data.reoriented_head(paths)["head_landmarks"], 21, 16)


layout = make_view(
    prefix="head",
    title="Fetal-head biometry",
    intro="Fetal head in the template orientation (rigidly reoriented, so distances are unchanged). HC is the Ramanujan "
          "circumference of the ellipse with OFD and BPD as diameters, centred on the OFD midpoint.",
    figure_module=head_figure,
    space="reoriented",
    sections=["Fetal head"],
    start_point=_start,
    overlay="head",
)
