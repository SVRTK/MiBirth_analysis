"""
One analysis view (pelvimetry, fetal head or relative), top to bottom:
1. the linked slice viewer (labels and landmarks limited to the page's overlay)
2. 3-D anatomy with toggleable measurement overlays, beside the measurement
   table with normative scores
3. the reference charts of every scored measurement of the page
   (centile_chart.reference_charts, category = sections[0])

make_view(...) registers the page's callbacks once (ids prefixed per page) and
returns the page's layout function.

Linking:
- slider of a panel        -> that panel's slice
- click in a slice panel   -> the other two panels move to that point
- click in the 3-D view    -> all three panels move to the clicked point
- every move               -> 3-D cursor marker follows
- table row                -> that measurement's overlay is shown in 3-D and its reference panel highlighted
- "Chart ↓" cell of a row  -> also scrolls the page to that panel (clientside)

Updates are partial where possible (dash.Patch): a panel whose slice index is
unchanged only gets its crosshair moved; the 3-D view only gets its cursor
moved, so the meshes are never resent.
"""

import numpy as np
from dash import Input, Output, Patch, State, callback, clientside_callback, ctx, dcc, html, no_update

from app import state
from app.components import centile_chart, measurement_table, slice_viewer, ui
from pipeline.paths import SubjectPaths
from visualisation import slices, style


def _trace_map(fig):
    """{measurement: [trace indices]} and the cursor trace index."""
    measurements, cursor = {}, None
    for index, trace in enumerate(fig.data):
        meta = trace.meta or {}
        if "measurement" in meta:
            measurements.setdefault(meta["measurement"], []).append(index)
        if meta.get("cursor"):
            cursor = index
    return measurements, cursor


def make_view(prefix, title, intro, figure_module, space, sections, start_point, extra=None, overlay="all"):
    """
    prefix:        id prefix (unique per page)
    figure_module: visualisation.pelvis_figure / head_figure / relative_figure
    space:         "original" or "reoriented" (slice viewer + 3-D share it)
    overlay:       labels/landmarks drawn on the slices: "pelvis", "head" or "all"
    sections:      biometry sections listed in the table
    start_point:   f(paths) -> world point for the initial slice position
    extra:         optional f(paths, rows) -> components shown under the table
    """
    sv = slice_viewer.ids(prefix)
    id_3d, id_table, id_chart = f"{prefix}-3d", f"{prefix}-table", f"{prefix}-chart"
    id_subject, id_traces, id_scroll = f"{prefix}-subject", f"{prefix}-traces", f"{prefix}-scroll"

    # ------------------------------------------------------------------ layout
    def layout(subject=None, **_):
        if not subject:
            return ui.message("No subject selected: upload a scan on the Home page.")
        paths = SubjectPaths(subject)
        if state.run_state(paths) != "completed":
            return ui.message(f"{subject} has no completed pipeline run yet - see its progress on the Home page.")

        vol = state.slice_volume(subject, space, overlay)
        ijk = vol.world_to_ijk(start_point(paths))
        fig = figure_module.build(paths, cursor_world=vol.ijk_to_world(ijk))
        measurements, cursor = _trace_map(fig)
        rows = measurement_table.load_rows(paths, sections)

        charts, panels = centile_chart.reference_charts(sections[0], paths)

        return html.Div([
            html.Div([html.H2(f"{title} - {subject}"), html.P(intro, className="intro")], className="view-header"),
            ui.card("Slices", slice_viewer.layout(prefix, vol, ijk)),
            html.Div([
                ui.card(None, dcc.Graph(id=id_3d, figure=fig, className="graph-3d",
                                        config={"displaylogo": False})),
                html.Div([
                    ui.card("Measurements", html.P("Select a row to show its geometry in 3-D and highlight its "
                                                   "reference chart below. Toggle overlays in the 3-D legend.",
                                                   className="hint"),
                            measurement_table.table(id_table, rows, charted=panels),
                            *(extra(paths, rows) if extra else [])),
                ], className="side-column"),
            ], className="view-top"),
            ui.card("Reference charts",
                    html.P("Normative centiles (MiBirth cohort, n=367) over each model's fitted predictor range; "
                           "the dot is this patient.", className="hint"),
                    dcc.Graph(id=id_chart, figure=charts, config={"displaylogo": False, "displayModeBar": False})),
            dcc.Store(id=id_subject, data=subject),
            dcc.Store(id=id_traces, data={"measurements": measurements, "cursor": cursor, "panels": panels}),
            dcc.Store(id=id_scroll),
        ])

    # --------------------------------------------------------------- callbacks
    panels = slices.PANELS

    @callback(
        [Output(sv["graph"][p], "figure") for p in panels]
        + [Output(sv["slider"][p], "value") for p in panels]
        + [Output(sv["caption"][p], "children") for p in panels]
        + [Output(sv["ijk"], "data"), Output(id_3d, "figure", allow_duplicate=True)],
        [Input(sv["slider"][p], "value") for p in panels]
        + [Input(sv["graph"][p], "clickData") for p in panels]
        + [Input(id_3d, "clickData")],
        State(sv["ijk"], "data"), State(id_subject, "data"), State(id_traces, "data"),
        prevent_initial_call=True,
    )
    def navigate(*args):
        n = len(panels)
        slider_values, slice_clicks, click_3d = args[:n], args[n:2 * n], args[2 * n]
        old_ijk, subject, trace_info = args[2 * n + 1:]
        vol = state.slice_volume(subject, space, overlay)
        old = tuple(old_ijk)
        new = list(old)
        trigger = ctx.triggered_id

        for p, value, click in zip(panels, slider_values, slice_clicks):
            if trigger == sv["slider"][p] and value is not None:
                new[slices.PANEL_AXES[p][0]] = int(value)
            elif trigger == sv["graph"][p] and click:
                point = click["points"][0]
                new = list(vol.click_to_ijk(p, point["x"], point["y"], old))
        if trigger == id_3d and click_3d:
            point = click_3d["points"][0]
            if all(k in point for k in ("x", "y", "z")):
                new = list(vol.world_to_ijk([point["x"], point["y"], point["z"]]))
        new = tuple(new)
        if new == old:
            return [no_update] * (3 * n + 2)

        figures, sliders, captions = [], [], []
        v_index, h_index = slices.crosshair_traces()
        for p in panels:
            fixed = slices.PANEL_AXES[p][0]
            if new[fixed] != old[fixed]:
                figures.append(slices.panel_figure(vol, p, new))
            else:
                cx, cy = slices.crosshair_xy(vol, p, new)
                patch = Patch()
                patch["data"][v_index]["x"] = [cx, cx]
                patch["data"][h_index]["y"] = [cy, cy]
                figures.append(patch)
            sliders.append(new[fixed] if trigger != sv["slider"][p] else no_update)
            captions.append(slice_viewer.caption(vol, p, new))

        cursor = Patch()
        if trace_info.get("cursor") is not None:
            world = vol.ijk_to_world(new)
            index = trace_info["cursor"]
            cursor["data"][index]["x"] = [float(world[0])]
            cursor["data"][index]["y"] = [float(world[1])]
            cursor["data"][index]["z"] = [float(world[2])]
        return figures + sliders + captions + [list(new), cursor]

    @callback(
        Output(id_chart, "figure"), Output(id_3d, "figure", allow_duplicate=True),
        Input(id_table, "active_cell"),
        State(id_table, "data"), State(id_subject, "data"), State(id_traces, "data"),
        prevent_initial_call=True,
    )
    def select_measurement(active_cell, table_data, subject, trace_info):
        if not active_cell:
            return no_update, no_update
        measurement = table_data[active_cell["row"]]["measurement"]

        # Highlight the measurement's panel: border shape i and title annotation i
        selected = trace_info["panels"].get(measurement)
        charts = Patch()
        for name, i in trace_info["panels"].items():
            charts["layout"]["shapes"][i]["visible"] = i == selected
            charts["layout"]["annotations"][i]["font"]["color"] = centile_chart.ACCENT if i == selected else style.INK

        patch = Patch()
        for index in trace_info["measurements"].get(measurement, []):
            patch["data"][index]["visible"] = True
        return charts, patch

    # "Chart ↓" cell: scroll the page to that measurement's panel (in the browser).
    # Panel i is subplot i + 1 (row-major), so its y-axis is "yaxis" / "yaxis<i+1>".
    clientside_callback(
        f"""
        function(active, data, info) {{
            const no = window.dash_clientside.no_update;
            if (!active || active.column_id !== "chart" || !data[active.row].chart) return no;
            const i = info.panels[data[active.row].measurement];
            const gd = document.querySelector("#{id_chart} .js-plotly-plot");
            if (i === undefined || !gd || !gd._fullLayout) return no;
            const axis = gd._fullLayout[i === 0 ? "yaxis" : "yaxis" + (i + 1)];
            const top = gd.getBoundingClientRect().top + window.scrollY + axis._offset - 120;
            window.scrollTo({{top: top, behavior: "smooth"}});
            return i;
        }}
        """,
        Output(id_scroll, "data"),
        Input(id_table, "active_cell"), State(id_table, "data"), State(id_traces, "data"),
        prevent_initial_call=True,
    )

    return layout


def first_present(points, *labels):
    """First landmark of labels that exists (helper for start points)."""
    for label in labels:
        if label in points:
            return np.asarray(points[label])
    raise KeyError(labels)
