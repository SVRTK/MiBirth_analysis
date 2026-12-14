"""
Dash app shell: header, footer with the research-prototype note, navigation that
keeps the current subject in the URL (?subject=mibirth######), and the pages
in app/pages/.

There is deliberately no list of previously processed subjects: the app shows
only the subject uploaded in the current session (carried in the URL).
"""

from pathlib import Path
from urllib.parse import parse_qs

import dash
from dash import Input, Output, callback, dcc, html

HERE = Path(__file__).resolve().parent

NAV = [("Home", "/"), ("Pelvimetry", "/pelvimetry"), ("Fetal head", "/head"),
       ("Relative", "/relative"), ("Quality control", "/qc")]


def create_app():
    app = dash.Dash(
        __name__, use_pages=True, pages_folder=str(HERE / "pages"), assets_folder=str(HERE / "assets"),
        title="Cephalopelvic biometry (research prototype)", suppress_callback_exceptions=True,
        update_title=None,
    )
    app.layout = html.Div([
        dcc.Location(id="url", refresh="callback-nav"),
        html.Header([
            html.Div([
                html.Span("Cephalopelvic biometry", className="brand"),
                html.Nav([dcc.Link(name, href=path, id=f"nav-{i}", className="nav-link")
                          for i, (name, path) in enumerate(NAV)], className="nav"),
                html.Span(id="current-subject", className="current-subject"),
            ], className="header-row"),
        ]),
        html.Main(dash.page_container),
        html.Footer("Research prototype - not for clinical use.", className="footer", role="note"),
    ])
    return app


@callback(
    [Output(f"nav-{i}", "href") for i in range(len(NAV))]
    + [Output(f"nav-{i}", "className") for i in range(len(NAV))]
    + [Output("current-subject", "children")],
    Input("url", "pathname"), Input("url", "search"),
)
def navigation(pathname, search):
    subject = parse_qs((search or "").lstrip("?")).get("subject", [None])[0]
    query = f"?subject={subject}" if subject else ""
    hrefs = [f"{path}{query}" for _, path in NAV]
    classes = ["nav-link active" if path == pathname else "nav-link" for _, path in NAV]
    return hrefs + classes + [f"Subject: {subject}" if subject else ""]
