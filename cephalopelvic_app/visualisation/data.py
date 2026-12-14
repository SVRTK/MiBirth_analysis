"""
Load what the views draw, cached per process.

- Original space (pelvimetry, relative views, original slice viewer): exactly the
  data Stage 6 measured, via pipeline.stages.s6_biometry.load_inputs.
- Reoriented head space (head view, head slice viewer): Stage 3 reoriented
  labels/T2 and the reoriented landmark coordinates from the head landmark CSV.
- Measurement values: <id>-biometry.csv (never recomputed here).

Caches are keyed on the source files' modification times, so a rerun of the
pipeline is picked up automatically.
"""

from functools import lru_cache

import nibabel as nib
import numpy as np
import pandas as pd

from pipeline.paths import SubjectPaths
from pipeline.stages import s6_biometry


def _mtimes(*paths):
    return tuple(p.stat().st_mtime_ns for p in paths)


# =============================================================================
# Original space
# =============================================================================

@lru_cache(maxsize=4)
def _original(root, subject_id, _stamp):
    paths = SubjectPaths(subject_id, root.parent)
    pelvis, head, seg_img, cleaned, head_points = s6_biometry.load_inputs(paths)
    return {
        "pelvis_landmarks": pelvis,
        "head_landmarks": head,
        "affine": seg_img.affine,
        "segmentation": cleaned,
        "head_points": head_points,
    }


def original_space(paths):
    """Landmarks (world mm), cleaned segmentation, affine and head points 10-15."""
    stamp = _mtimes(paths.seg_orig, paths.pelvis_qc_landmarks, paths.head_qc_landmarks)
    return _original(paths.root, paths.subject_id, stamp)


# =============================================================================
# Reoriented head space
# =============================================================================

@lru_cache(maxsize=4)
def _reoriented(root, subject_id, _stamp):
    paths = SubjectPaths(subject_id, root.parent)
    img = nib.load(str(paths.head_reoriented_labels))
    labels = np.rint(np.asanyarray(img.dataobj)).astype(np.int16)
    df = pd.read_csv(paths.head_qc_landmarks)
    landmarks = {
        int(row["label"]): np.array([
            row["head_roi_reoriented_world_x_mm"],
            row["head_roi_reoriented_world_y_mm"],
            row["head_roi_reoriented_world_z_mm"],
        ], dtype=float)
        for _, row in df.iterrows()
    }
    return {"head_landmarks": landmarks, "affine": img.affine, "segmentation": labels}


def reoriented_head(paths):
    """Reoriented head labels 10-15, affine and landmarks (reoriented world mm)."""
    paths.require(paths.head_reoriented_labels, paths.head_qc_landmarks)
    stamp = _mtimes(paths.head_reoriented_labels, paths.head_qc_landmarks)
    return _reoriented(paths.root, paths.subject_id, stamp)


# =============================================================================
# Measurement values
# =============================================================================

UNIT_DISPLAY = {"mm": " mm", "mm^2": " mm²", "deg": "°", "%": "%", "ratio": ""}


class Biometry:
    """Values from <id>-biometry.csv, with display formatting."""

    def __init__(self, paths):
        paths.require(paths.biometry_csv)
        df = pd.read_csv(paths.biometry_csv, keep_default_na=False)
        self.rows = {row["measurement"]: row for _, row in df.iterrows()}

    def value(self, name):
        """Float value, NaN if empty/undefined, KeyError if not in the CSV."""
        raw = self.rows[name]["value"]
        try:
            return float(raw)
        except (TypeError, ValueError):
            return np.nan

    def text(self, name):
        """Non-numeric value (e.g. Occiput position, Presenting section status)."""
        return str(self.rows[name]["value"]) if name in self.rows else ""

    def label(self, name, decimals=1):
        """'Name: 123.4 mm' (or 'Name: n/a' when undefined)."""
        value = self.value(name)
        if np.isnan(value):
            return f"{name}: n/a"
        unit = UNIT_DISPLAY.get(self.rows[name]["unit"], "")
        decimals = 2 if self.rows[name]["unit"] == "ratio" else decimals
        return f"{name}: {value:.{decimals}f}{unit}"
