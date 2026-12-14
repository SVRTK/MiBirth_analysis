"""
Home: upload a T2 + metadata, start the pipeline in the background, follow
its progress, and open the views. Only the subject uploaded in this session is
shown (no list of earlier subjects).
"""

import base64
import re
import tempfile
from pathlib import Path

import dash
import pandas as pd
from dash import Input, Output, State, callback, dcc, html, no_update

from app import state
from app.components import ui
from pipeline import config, intake
from pipeline.paths import SubjectPaths
from pipeline.runner import STAGES, read_status

dash.register_page(__name__, path="/", name="Home", order=0)

HEIGHT_RANGE = (120.0, 220.0)   # cm, plausibility check only
GA_RANGE = (20.0, 45.0)         # weeks, plausibility check only


def layout(subject=None, **_):
    return html.Div([
        html.Div([html.H2("Cephalopelvic biometry"),
                  html.P("Upload a reconstructed 3-D T2 NIfTI with maternal height and GA at MRI. The pipeline runs "
                         "in the background (about 1-2 minutes); follow its progress below, then open the views.",
                         className="intro")], className="view-header"),
        html.Div([
            ui.card("New subject", upload_form()),
            ui.card("Progress", html.Div(id="home-progress")),
        ], className="home-top"),
        dcc.Store(id="home-selected", data=subject),
        dcc.Interval(id="home-interval", interval=2000),
    ])


def upload_form():
    return html.Div([
        dcc.Upload(id="home-upload", children=html.Div(["Drop a T2 NIfTI here or ", html.A("choose a file")]),
                   className="upload-box", multiple=False, accept=".nii,.gz"),
        html.Div(id="home-filename", className="hint"),
        html.Label(["Subject ID", dcc.Input(id="home-subject-id", type="text", placeholder="mibirth######",
                                            debounce=True)]),
        html.P("Taken from the file name when it contains mibirth######; otherwise enter it here.", className="hint"),
        html.Div([
            html.Label(["Maternal height (cm)", dcc.Input(id="home-height", type="number", min=HEIGHT_RANGE[0],
                                                           max=HEIGHT_RANGE[1], step=0.1)]),
            html.Label(["GA at MRI (weeks)", dcc.Input(id="home-ga", type="number", min=GA_RANGE[0],
                                                        max=GA_RANGE[1], step=0.01)]),
        ], className="form-row"),
        html.P("Height and GA are the predictors of the normative models; a measurement whose model needs a missing "
               "value is reported as not assessed.", className="hint"),
        html.Button("Upload and run", id="home-start", className="button-primary"),
        dcc.Loading(html.Div(id="home-upload-message"), type="dot"),
    ])


# -----------------------------------------------------------------------------
# Upload
# -----------------------------------------------------------------------------

@callback(Output("home-filename", "children"), Output("home-subject-id", "value"),
          Input("home-upload", "filename"), State("home-subject-id", "value"))
def show_filename(filename, current_id):
    if not filename:
        return "", no_update
    found = intake.subject_id_from_name(filename)
    return f"Selected: {filename}", found or current_id


@callback(Output("home-upload-message", "children"), Output("url", "search", allow_duplicate=True),
          Input("home-start", "n_clicks"),
          State("home-upload", "contents"), State("home-upload", "filename"),
          State("home-subject-id", "value"), State("home-height", "value"), State("home-ga", "value"),
          prevent_initial_call=True)
def upload_and_run(_, contents, filename, subject_id, height, ga):
    if not contents or not filename:
        return ui.message("Choose a T2 NIfTI file first.", "warning"), no_update
    if not filename.endswith((".nii", ".nii.gz")):
        return ui.message("The file must be a NIfTI (.nii or .nii.gz).", "warning"), no_update
    subject_id = (subject_id or "").strip()
    if not re.fullmatch(config.SUBJECT_ID_PATTERN, subject_id):
        return ui.message("Enter a subject ID of the form mibirth###### (digits).", "warning"), no_update
    for value, (low, high), name in ((height, HEIGHT_RANGE, "Height"), (ga, GA_RANGE, "GA")):
        if value is not None and not low <= float(value) <= high:
            return ui.message(f"{name} {value} is outside the plausible range {low:g}-{high:g}.", "warning"), no_update
    if SubjectPaths(subject_id).input_t2.exists():
        return ui.message(f"{subject_id} has already been processed (subjects/{subject_id}/). "
                          "Use a different ID, or delete that folder to process it again.", "warning"), no_update

    try:
        payload = base64.b64decode(contents.split(",", 1)[1])
        with tempfile.TemporaryDirectory() as tmp:
            upload = Path(tmp) / Path(filename).name
            upload.write_bytes(payload)
            paths = intake.create_subject(upload, subject_id, height, ga)
        state.start_run(paths.subject_id)
    except Exception as error:   # noqa: BLE001 - shown to the user
        return ui.message(f"Could not start: {error}", "error"), no_update

    missing = [n for n, v in (("height", height), ("GA", ga)) if v is None]
    note = f" Note: no {' or '.join(missing)} given." if missing else ""
    return ui.message(f"{subject_id}: upload saved, pipeline started.{note}", "success"), f"?subject={subject_id}"


# -----------------------------------------------------------------------------
# Progress of the current subject
# -----------------------------------------------------------------------------

@callback(Output("home-progress", "children"),
          Input("home-interval", "n_intervals"), Input("home-selected", "data"))
def refresh(_, selected):
    if not selected:
        return html.P("Upload a scan to see its progress here.", className="hint")
    return _progress(selected)


def _progress(subject_id):
    paths = SubjectPaths(subject_id)
    if not paths.input_t2.exists():
        return ui.message(f"{subject_id} not found.", "warning")
    run_state = state.run_state(paths)
    status = read_status(paths)

    header = [html.H3(f"{subject_id}"), ui.verdict_badge(run_state)]
    if status is None:
        body = [html.P("Not run yet.", className="hint")]
    else:
        done = sum(s["state"] in ("done", "skipped") for s in status["stages"].values())
        stages = pd.DataFrame([{
            "stage": label,
            "state": ui.verdict_text(status["stages"][key]["state"]),
            "duration_s": status["stages"][key]["duration_s"],
            "verdict": status["stages"][key]["qc_verdict"] or "",
        } for key, (label, _, _) in STAGES.items()])
        stages = state.stage_table_with_total(stages, status)
        body = [
            html.Div(html.Div(style={"width": f"{100 * done / len(STAGES):.0f}%"}, className="progress-fill"),
                     className="progress-bar", title=f"{done}/{len(STAGES)} stages"),
            ui.simple_table(stages, numeric_decimals=1, labels={"verdict": "QC verdict", "duration_s": "time (s)"}),
        ]
        if status.get("error"):
            body.append(ui.message(f"Failed - {status['error']}", "error"))
        if run_state == "interrupted":
            body.append(ui.message("The run stopped without finishing (the process is gone). Run it again to "
                                   "resume.", "warning"))

    actions = []
    if run_state in ("new", "failed", "interrupted"):
        actions.append(html.Button("Run / resume", id={"type": "home-run", "subject": subject_id},
                                   className="button-primary"))
    if run_state == "completed":
        actions += [dcc.Link(name, href=f"{path}?subject={subject_id}", className="button-link")
                    for name, path in (("Pelvimetry", "/pelvimetry"), ("Fetal head", "/head"),
                                       ("Relative", "/relative"), ("Quality control", "/qc"))]

    log = state.log_tail(paths)
    return html.Div([
        html.Div(header, className="qc-heading"),
        *body,
        html.Div(actions, className="actions"),
        html.Details([html.Summary("Pipeline log (last lines)"), html.Pre(log or "(empty)", className="log")],
                     open=run_state in ("running", "failed")),
    ])


@callback(Output("home-upload-message", "children", allow_duplicate=True),
          Input({"type": "home-run", "subject": dash.ALL}, "n_clicks"), prevent_initial_call=True)
def run_again(clicks):
    if not any(clicks or []):
        return no_update
    subject_id = dash.ctx.triggered_id["subject"]
    try:
        state.start_run(subject_id, skip_existing=True)
    except Exception as error:   # noqa: BLE001
        return ui.message(f"Could not start {subject_id}: {error}", "error")
    return ui.message(f"{subject_id}: pipeline started (completed stages are skipped).", "success")
