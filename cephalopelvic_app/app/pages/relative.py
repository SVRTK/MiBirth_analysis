"""Relative cephalopelvic assessment, including literature indices."""

import dash
import pandas as pd
from dash import html

from app.components import ui
from app.components.analysis_view import make_view
from pipeline import geometry
from visualisation import data, relative_figure

dash.register_page(__name__, path="/relative", name="Relative", order=3)


def _start(paths):
    space = data.original_space(paths)
    pelvis = space["pelvis_landmarks"]
    inlet = [pelvis[label] for label in geometry.INLET_PLANE_LABELS]
    return geometry.leading_point(space["head_points"], inlet, pelvis[geometry.INFERIOR_REFERENCE_LABEL])


def _extra(paths, rows):
    biometry = data.Biometry(paths)
    status = biometry.text("Presenting section status")
    out = []
    if status and status != geometry.STATUS_OK:
        out.append(ui.message(f"Presenting section: {status}. The presenting cross-section measurements are "
                              "undefined (not 0) and are not scored.", "warning"))

    lit = pd.read_csv(paths.qc_biometry_literature_indices, keep_default_na=False)
    qc = pd.read_csv(paths.qc_biometry, keep_default_na=False).set_index("measurement")
    table = pd.DataFrame({
        "index": lit["index"],
        "value": [f"{ui.fmt(v, 2)} {u}".strip() for v, u in zip(lit["value"], lit["unit"])],
        "cut-off": lit["threshold"],
        "verdict": lit["Vaginal delivery"],
        "interpretation": lit["interpretation"],
        "cohort centile": [ui.fmt(qc["percentile"].get(i, ""), 0) for i in lit["index"]],
    })
    out.append(html.H4("Literature indices"))
    out.append(html.P("Published cut-offs, shown for research comparison only. They were derived in other "
                      "populations and with other measurement methods; they are not validated for this pipeline "
                      "and must not be used for clinical decisions.", className="hint"))
    out.append(ui.simple_table(table, id="rel-literature"))
    return out


layout = make_view(
    prefix="rel",
    title="Relative cephalopelvic assessment",
    intro="Fetal head and maternal pelvis together. The leading point is the most descended point of the fetal head "
          "(labels 10-15) relative to the inlet plane; progression is positive below a plane.",
    figure_module=relative_figure,
    space="original",
    sections=["Relative"],
    start_point=_start,
    extra=_extra,
    overlay="all",
)
