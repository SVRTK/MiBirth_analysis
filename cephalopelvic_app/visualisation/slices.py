"""
Orthogonal 2-D slice viewer: T2 with segmentation and landmarks overlaid.

    vol = slices.load(paths, "original")         # or "reoriented" (head view)
    ijk = vol.world_to_ijk(point_world)          # e.g. a landmark clicked in 3-D
    fig = slices.figure(vol, ijk)
    ijk = vol.click_to_ijk("axial", x, y, ijk)   # a click in a 2-D panel
    world = vol.ijk_to_world(ijk)                # -> traces.cursor(world) in 3-D

The volume is shown in the closest canonical (RAS) orientation of its own
grid, radiological convention (patient right on screen left; sagittal with
anterior on the left). Panel axes are in mm from the volume corner, so pixels
are square whatever the voxel size.

Spaces:
- "original": input T2, cleaned segmentation (as measured in Stage 6), pelvis
  and head landmarks in original world coordinates.
- "reoriented": Stage 3 reoriented head T2 and labels, reoriented head landmarks.
"""

from dataclasses import dataclass, field

import nibabel as nib
import numpy as np
from plotly.subplots import make_subplots
import plotly.graph_objects as go

from pipeline import config
from visualisation import data, style
from visualisation.head_figure import landmark_name

PANELS = ("axial", "coronal", "sagittal")
# panel -> (fixed axis, horizontal axis, vertical axis) in canonical RAS voxel axes
PANEL_AXES = {"axial": (2, 0, 1), "coronal": (1, 0, 2), "sagittal": (0, 1, 2)}

LANDMARK_TOLERANCE_MM = config.LANDMARK_DIAMETER_MM / 2.0   # show a landmark within its sphere radius


@dataclass
class SliceVolume:
    t2: np.ndarray                 # uint8 0-255, canonical orientation
    labels: np.ndarray             # int16, canonical orientation
    affine: np.ndarray             # canonical affine (voxel -> world mm)
    landmarks: list = field(default_factory=list)   # [(name, world xyz, kind)]

    @property
    def spacing(self):
        return nib.affines.voxel_sizes(self.affine)

    @property
    def shape(self):
        return self.t2.shape

    def world_to_ijk(self, world):
        ijk = nib.affines.apply_affine(np.linalg.inv(self.affine), np.asarray(world, dtype=float))
        return tuple(int(np.clip(np.rint(v), 0, n - 1)) for v, n in zip(ijk, self.shape))

    def ijk_to_world(self, ijk):
        return nib.affines.apply_affine(self.affine, np.asarray(ijk, dtype=float))

    def centre_ijk(self):
        return tuple(n // 2 for n in self.shape)

    def click_to_ijk(self, panel, x_mm, y_mm, ijk):
        """New (i, j, k) after a click at (x_mm, y_mm) in one panel."""
        fixed, h, v = PANEL_AXES[panel]
        new = list(ijk)
        new[h] = int(np.clip(np.rint(x_mm / self.spacing[h]), 0, self.shape[h] - 1))
        new[v] = int(np.clip(np.rint(y_mm / self.spacing[v]), 0, self.shape[v] - 1))
        return tuple(new)


def _canonical(array, affine):
    img = nib.as_closest_canonical(nib.Nifti1Image(array, affine))
    return np.asanyarray(img.dataobj), img.affine


def _to_uint8(t2, mask=None):
    values = t2[mask] if mask is not None and mask.any() else t2[t2 > 0]
    lo, hi = np.percentile(values, [1, 99]) if values.size else (0.0, 1.0)
    scaled = np.clip((t2 - lo) / max(hi - lo, 1e-6), 0, 1)
    return np.rint(scaled * 255).astype(np.uint8)


def load(paths, space="original"):
    """SliceVolume for the original subject space or the reoriented head space."""
    if space == "original":
        orig = data.original_space(paths)
        t2_img = nib.load(str(paths.input_t2))
        t2 = t2_img.get_fdata(dtype=np.float32)
        labels = orig["segmentation"]
        affine = orig["affine"]
        landmarks = (
            [(f"Pelvis landmark {l}", p, "pelvis") for l, p in sorted(orig["pelvis_landmarks"].items())]
            + [(landmark_name(l), p, "head") for l, p in sorted(orig["head_landmarks"].items())]
        )
    elif space == "reoriented":
        head = data.reoriented_head(paths)
        t2 = nib.load(str(paths.head_reoriented_t2)).get_fdata(dtype=np.float32)
        labels = head["segmentation"]
        affine = head["affine"]
        landmarks = [(landmark_name(l), p, "head") for l, p in sorted(head["head_landmarks"].items())]
    else:
        raise ValueError(f"Unknown space: {space!r}")

    if t2.shape[:3] != labels.shape:
        raise ValueError(f"T2 {t2.shape} and labels {labels.shape} grids differ")
    t2_c, affine_c = _canonical(t2, affine)
    labels_c, _ = _canonical(labels.astype(np.int16), affine)
    return SliceVolume(_to_uint8(t2_c), labels_c.astype(np.int16), affine_c, landmarks)


# Which labels and landmark kinds each analysis view overlays.
OVERLAYS = {
    "pelvis": (config.PELVIS_LABELS, {"pelvis"}),
    "head": (config.HEAD_LABELS, {"head"}),
    "all": (config.ALL_REGION_LABELS, {"pelvis", "head"}),
}


def restrict(vol, overlay="all"):
    """Copy of vol showing only the labels and landmarks of one overlay (OVERLAYS key)."""
    labels, kinds = OVERLAYS[overlay]
    if overlay == "all":
        return vol
    return SliceVolume(
        vol.t2, np.where(np.isin(vol.labels, labels), vol.labels, 0).astype(np.int16), vol.affine,
        [lm for lm in vol.landmarks if lm[2] in kinds],
    )


def _plane(volume, panel, ijk):
    """2-D slice as [row = vertical axis][col = horizontal axis]."""
    fixed, h, v = PANEL_AXES[panel]
    index = [slice(None)] * 3
    index[fixed] = ijk[fixed]
    sl = volume[tuple(index)]
    # Remaining axes keep their order (h < v in every panel), so transpose to rows = v.
    return sl.T


def _label_colourscale():
    """Discrete colourscale for labels 0-15 on a z range of -0.5-15.5; 0 is transparent."""
    scale = []
    n = 16
    for label in range(n):
        colour = "rgba(0,0,0,0)" if label == 0 else style.LABEL_COLOURS.get(label, style.MUTED)
        lo, hi = label / n, (label + 1) / n
        scale += [[lo, colour], [hi, colour]]
    return scale


LABEL_NAMES = {**config.PELVIS_LABEL_NAMES, **config.HEAD_LABEL_NAMES}


def _panel_traces(vol, panel, ijk, show_labels=True, show_landmarks=True, label_opacity=0.45):
    """Traces of one panel: T2, label overlay, nearby landmarks, crosshair."""
    spacing = vol.spacing
    colourscale = _label_colourscale()
    fixed, h, v = PANEL_AXES[panel]
    x = np.arange(vol.shape[h]) * spacing[h]
    y = np.arange(vol.shape[v]) * spacing[v]
    out = [go.Heatmap(
        z=_plane(vol.t2, panel, ijk), x=x, y=y, colorscale="gray", zmin=0, zmax=255,
        showscale=False, name=panel, meta={"panel": panel},
        hovertemplate=f"{panel}<br>%{{x:.0f}}, %{{y:.0f}} mm<extra></extra>",
    )]

    if show_labels:
        # uint8 with label 0 transparent keeps the payload compact (binary
        # encoded); hover shows the label number and the app shows a colour
        # key with names (LABEL_NAMES).
        out.append(go.Heatmap(
            z=_plane(vol.labels, panel, ijk).astype(np.uint8), x=x, y=y,
            colorscale=colourscale, zmin=-0.5, zmax=15.5, showscale=False,
            opacity=label_opacity, meta={"panel": panel},
            hovertemplate="label %{z}<extra></extra>",
        ))

    # Crosshair at the current position: always the two traces right after
    # the images (indices CROSSHAIR_TRACES), so the app can move it cheaply.
    cx, cy = ijk[h] * spacing[h], ijk[v] * spacing[v]
    for xs, ys in (([cx, cx], [y[0], y[-1]]), ([x[0], x[-1]], [cy, cy])):
        out.append(go.Scatter(
            x=xs, y=ys, mode="lines", line=dict(color=style.CURSOR["color"], width=1, dash="dot"),
            hoverinfo="skip", showlegend=False,
        ))

    if show_landmarks:
        inv = np.linalg.inv(vol.affine)
        near = []
        for name, world, kind in vol.landmarks:
            p = nib.affines.apply_affine(inv, world)
            if abs(p[fixed] - ijk[fixed]) * spacing[fixed] <= LANDMARK_TOLERANCE_MM:
                near.append((name, p, kind))
        for kind, symbol in (("pelvis", "circle"), ("head", "diamond")):
            pts = [(name, p) for name, p, k in near if k == kind]
            if pts:
                out.append(go.Scatter(
                    x=[p[h] * spacing[h] for _, p in pts], y=[p[v] * spacing[v] for _, p in pts],
                    mode="markers", text=[name for name, _ in pts],
                    marker=dict(symbol=symbol, size=9, color="white", line=dict(color=style.INK, width=1.5)),
                    hovertemplate="%{text}<extra></extra>", showlegend=False, meta={"panel": panel},
                ))
    return out


def crosshair_traces(show_labels=True):
    """Indices of the (vertical, horizontal) crosshair traces in a panel figure."""
    first = 2 if show_labels else 1
    return first, first + 1


def crosshair_xy(vol, panel, ijk):
    """(x of the vertical line, y of the horizontal line) in panel mm."""
    _, h, v = PANEL_AXES[panel]
    return ijk[h] * vol.spacing[h], ijk[v] * vol.spacing[v]


def panel_figure(vol, panel, ijk, show_labels=True, show_landmarks=True, label_opacity=0.45, height=330):
    """One panel as its own figure (the app shows three, each with a slider)."""
    fig = go.Figure(_panel_traces(vol, panel, ijk, show_labels, show_landmarks, label_opacity))
    fig.update_layout(
        height=height, margin=dict(l=0, r=0, t=0, b=0), showlegend=False,
        paper_bgcolor="black", plot_bgcolor="black", font=style.FONT,
        xaxis=dict(visible=False, autorange="reversed", constrain="domain"),
        yaxis=dict(visible=False, scaleanchor="x", scaleratio=1, constrain="domain"),
        uirevision=panel, clickmode="event", dragmode="pan",
    )
    return fig


def figure(vol, ijk=None, show_labels=True, show_landmarks=True, label_opacity=0.45, height=380):
    """Three orthogonal panels at voxel position ijk (default: volume centre)."""
    ijk = tuple(ijk) if ijk is not None else vol.centre_ijk()
    fig = make_subplots(
        rows=1, cols=3, horizontal_spacing=0.02,
        subplot_titles=[f"{p.capitalize()} {ijk[PANEL_AXES[p][0]]}" for p in PANELS],
    )
    for col, panel in enumerate(PANELS, start=1):
        for trace in _panel_traces(vol, panel, ijk, show_labels, show_landmarks, label_opacity):
            fig.add_trace(trace, row=1, col=col)
        axis = "" if col == 1 else str(col)
        fig.update_layout(**{
            f"xaxis{axis}": dict(visible=False, autorange="reversed", constrain="domain"),
            f"yaxis{axis}": dict(visible=False, scaleanchor=f"x{axis}", scaleratio=1, constrain="domain"),
        })
    fig.update_layout(
        height=height, margin=dict(l=0, r=0, t=28, b=0), showlegend=False,
        paper_bgcolor=style.SURFACE, plot_bgcolor="black", font=style.FONT,
        uirevision="keep",
    )
    return fig
