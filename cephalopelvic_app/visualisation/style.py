"""
Colours and shared figure styling.

Measurement overlays use the reference categorical palette slots in their
fixed, validated order (light mode). In the pelvis and relative views colour
encodes the measurement *type*; every trace also carries its name and value in
the legend and hover, so identity never relies on colour alone. The head view
has five measurements and gives each its own slot, in order.
"""

# Reference categorical palette, fixed order (light mode).
SLOT = {
    1: "#2a78d6",  # blue
    2: "#eb6834",  # orange
    3: "#1baf7a",  # aqua
    4: "#eda100",  # yellow
    5: "#e87ba4",  # magenta
    6: "#008300",  # green
    7: "#6250d6",  # violet
    8: "#e34948",  # red
}

# Chart chrome & ink.
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
MUTED = "#898781"

# Anatomy (not data series).
BONE = "#E8E0D4"
HEAD = "#CCAB8B"
EYES = "#d192b1"
BONE_OPACITY = 0.4
HEAD_OPACITY = 0.35
EYES_OPACITY = 0.9

# Landmarks: neutral ink, told apart by marker symbol and legend.
PELVIS_LANDMARK = dict(color=INK_SECONDARY, symbol="circle", size=5)
HEAD_LANDMARK = dict(color=INK, symbol="diamond", size=6)
LEADING_POINT = dict(color=INK, symbol="x", size=4)
CURSOR = dict(color=SLOT[8], symbol="cross", size=8)

# Measurement types (pelvis and relative views).
DIAMETER = SLOT[1]
CURVE = SLOT[2]
INLET_PLANE = SLOT[3]
AREA = SLOT[4]
ANGLE = SLOT[5]
MIDPELVIS_PLANE = SLOT[7]     # violet: clearly distinct from the aqua inlet plane
ROTATION = SLOT[6]
OUTLET_PLANE = MUTED          # visual reference only, not a measurement

PLANE_OPACITY = 0.25
LINE_WIDTH = 6

# Head view: one slot per measurement, in order.
HEAD_MEASUREMENT_COLOURS = {
    "OFD": SLOT[1],
    "BPD": SLOT[2],
    "Mentovertical diameter": SLOT[3],
    "Suboccipitobregmatic diameter": SLOT[4],
    "HC": SLOT[5],
}

# Segmentation overlay in the slice viewer: anatomical groups, fixed slot order.
LABEL_GROUP_COLOURS = {
    (1, 2, 9): SLOT[1],     # sacrum, coccyx, sacrum S1
    (3, 6): SLOT[2],        # ilium R/L
    (4, 7): SLOT[3],        # ischium R/L
    (5, 8): SLOT[4],        # pubis R/L
    (10,): SLOT[5],         # fetal head surface
    (11,): SLOT[6],         # eyes
    (12, 13, 14, 15): SLOT[7],  # brain regions
}
LABEL_COLOURS = {label: colour for labels, colour in LABEL_GROUP_COLOURS.items() for label in labels}

FONT = dict(family='system-ui, -apple-system, "Segoe UI", sans-serif', size=12, color=INK)


def scene_layout(title=None, height=750):
    """Common layout for the 3-D views."""
    return dict(
        title=dict(text=title, font=dict(size=15)) if title else None,
        font=FONT,
        paper_bgcolor=SURFACE,
        scene=dict(
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False),
            aspectmode="data",
            bgcolor=SURFACE,
        ),
        height=height,
        margin=dict(l=0, r=0, t=40 if title else 10, b=0),
        showlegend=True,
        legend=dict(itemsizing="constant", groupclick="toggleitem", bgcolor="rgba(252,252,251,0.85)"),
        uirevision="keep",   # keep camera / legend toggles across Dash updates
    )
