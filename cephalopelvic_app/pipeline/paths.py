"""
Every file path for one patient.

    paths = SubjectPaths("mibirth999902")
    paths.seg_orig        -> subjects/mibirth999902/01_segmentation/mibirth999902-seg-15label-orig.nii.gz

File names are unchanged from the original pipeline outputs; only the folders
changed (stages renumbered 1-6 in run order, QC under qc/<stage>/).

Layout:
    <SUBJECTS_DIR>/<id>/
        input/                 <id>-t2.nii.gz, metadata.json
        01_segmentation/ ... 06_biometry/
        qc/01_segmentation/ ... qc/06_biometry/
        visualisation/
        status.json
        pipeline.log
"""

import re
from pathlib import Path

from pipeline import config


class SubjectPaths:
    """All input, output and QC paths for one subject."""

    # Output attributes per stage (used for existence checks and the runner).
    STAGE_OUTPUTS = {
        "segmentation": ["t2_256", "seg", "seg_orig", "preprocess_json"],
        "roi_extraction": [
            "pelvis_roi_t2", "pelvis_roi_labels",
            "head_roi_t2", "head_roi_labels", "roi_transforms",
        ],
        "reorientation": [
            "head_reoriented_t2", "head_reoriented_labels",
            "head_reoriented_t2_masked", "reorientation_transform",
        ],
        "pelvis_landmarks": [
            "pelvis_landmarks_roi_t2", "pelvis_roi_bones_landmarks",
            "pelvis_landmarks_original", "pelvis_qc_landmarks",
            "pelvis_qc_landmarks_per_atlas", "pelvis_qc_registration",
        ],
        "head_landmarks": [
            "head_landmarks_reoriented_t2_masked", "head_roi_reoriented_regions_landmarks",
            "head_landmarks_original", "head_qc_landmarks",
            "head_qc_landmarks_per_atlas", "head_qc_registration",
        ],
        "biometry": ["biometry_csv", "all_annotations", "all_annotations_label_map"],
    }

    QC_OUTPUTS = {
        "segmentation": ["qc_segmentation_per_label", "qc_segmentation_summary"],
        "roi_extraction": ["qc_roi_summary", "qc_roi_per_label"],
        "reorientation": ["qc_reorientation_summary", "qc_reorientation_per_label"],
        "pelvis_landmarks": ["qc_pelvis_propagation_summary"],
        "head_landmarks": ["qc_head_propagation_summary"],
        "biometry": ["qc_biometry", "qc_biometry_literature_indices"],
    }

    def __init__(self, subject_id, subjects_dir=None):
        if not re.fullmatch(config.SUBJECT_ID_PATTERN, subject_id):
            raise ValueError(f"Not a valid subject ID: {subject_id!r} (expected mibirth######)")

        self.subject_id = subject_id
        self.root = Path(subjects_dir or config.SUBJECTS_DIR) / subject_id

        # ----- Folders -----
        self.input_dir = self.root / "input"
        self.stage_dirs = {key: self.root / name for key, name in config.STAGES.items()}
        self.qc_dirs = {key: self.root / "qc" / name for key, name in config.STAGES.items()}
        self.visualisation_dir = self.root / "visualisation"

        self.status_json = self.root / "status.json"
        self.pipeline_log = self.root / "pipeline.log"
        self.launcher_log = self.root / "launcher.log"   # console of an app-launched run (crashes before the runner starts)

        # ----- Input -----
        self.input_t2 = self.input_dir / f"{subject_id}-t2.nii.gz"
        self.metadata_json = self.input_dir / "metadata.json"

        # ----- Stage 1: segmentation -----
        d = self.stage_dirs["segmentation"]
        self.t2_256 = self._f(d, "t2-256.nii.gz")
        self.seg = self._f(d, "seg-15label.nii.gz")
        self.seg_orig = self._f(d, "seg-15label-orig.nii.gz")
        self.preprocess_json = self._f(d, "preprocess.json")

        # ----- Stage 2: ROI extraction -----
        d = self.stage_dirs["roi_extraction"]
        self.pelvis_roi_t2 = self._f(d, "pelvis-roi-t2.nii.gz")
        self.pelvis_roi_labels = self._f(d, "pelvis-roi-labels.nii.gz")
        self.head_roi_t2 = self._f(d, "head-roi-t2.nii.gz")
        self.head_roi_labels = self._f(d, "head-roi-labels.nii.gz")
        self.roi_transforms = self._f(d, "roi-transforms.json")

        # ----- Stage 3: head reorientation -----
        d = self.stage_dirs["reorientation"]
        self.head_reoriented_t2 = self._f(d, "head-reoriented-t2.nii.gz")
        self.head_reoriented_labels = self._f(d, "head-reoriented-labels.nii.gz")
        self.head_reoriented_t2_masked = self._f(d, "head-reoriented-t2-masked.nii.gz")
        self.reorientation_transform = self._f(d, "reorientation-transform.npy")

        # ----- Stage 4: pelvis landmark propagation -----
        d = self.stage_dirs["pelvis_landmarks"]
        self.pelvis_landmarks_roi_t2 = self._f(d, "pelvis-roi-t2.nii.gz")  # copy of Stage 2 T2
        self.pelvis_roi_bones_landmarks = self._f(d, "pelvis-roi-bones-landmarks.nii.gz")
        self.pelvis_landmarks_original = self._f(d, "pelvis-landmarks-original.nii.gz")
        self.pelvis_qc_landmarks = self._f(d, "pelvis-qc-landmarks.csv")
        self.pelvis_qc_landmarks_per_atlas = self._f(d, "pelvis-qc-landmarks-per-atlas.csv")
        self.pelvis_qc_registration = self._f(d, "pelvis-qc-registration.csv")

        # ----- Stage 5: fetal-head landmark propagation -----
        d = self.stage_dirs["head_landmarks"]
        self.head_landmarks_reoriented_t2_masked = self._f(d, "head-roi-reoriented-t2-masked.nii.gz")  # copy of Stage 3 T2
        self.head_roi_reoriented_regions_landmarks = self._f(d, "head-roi-reoriented-regions-landmarks.nii.gz")
        self.head_landmarks_original = self._f(d, "head-landmarks-original.nii.gz")
        self.head_qc_landmarks = self._f(d, "head-qc-landmarks.csv")
        self.head_qc_landmarks_per_atlas = self._f(d, "head-qc-landmarks-per-atlas.csv")
        self.head_qc_registration = self._f(d, "head-qc-registration.csv")

        # ----- Stage 6: biometry -----
        d = self.stage_dirs["biometry"]
        self.biometry_csv = self._f(d, "biometry.csv")
        self.all_annotations = self._f(d, "all-annotations-original.nii.gz")
        self.all_annotations_label_map = self._f(d, "all-annotations-label-map.csv")

        # ----- QC -----
        q = self.qc_dirs
        self.qc_segmentation_per_label = self._f(q["segmentation"], "segmentation-qc-per-label.csv")
        self.qc_segmentation_summary = self._f(q["segmentation"], "segmentation-qc-summary.csv")
        self.qc_roi_summary = self._f(q["roi_extraction"], "roi-qc-summary.csv")
        self.qc_roi_per_label = self._f(q["roi_extraction"], "roi-qc-per-label.csv")
        self.qc_reorientation_summary = self._f(q["reorientation"], "reorientation-qc-summary.csv")
        self.qc_reorientation_per_label = self._f(q["reorientation"], "reorientation-qc-per-label.csv")
        self.qc_pelvis_propagation_summary = self._f(q["pelvis_landmarks"], "pelvis-propagation-qc-summary.csv")
        self.qc_head_propagation_summary = self._f(q["head_landmarks"], "head-propagation-qc-summary.csv")
        self.qc_biometry = self._f(q["biometry"], "biometry-qc.csv")
        self.qc_biometry_literature_indices = self._f(q["biometry"], "biometry-literature-indices.csv")

    def _f(self, directory, suffix):
        return directory / f"{self.subject_id}-{suffix}"

    # ----- Helpers -----

    def stage_outputs(self, stage):
        """Output paths of one stage."""
        return [getattr(self, name) for name in self.STAGE_OUTPUTS[stage]]

    def qc_outputs(self, stage):
        """QC output paths of one stage."""
        return [getattr(self, name) for name in self.QC_OUTPUTS[stage]]

    def stage_complete(self, stage):
        return all(p.exists() for p in self.stage_outputs(stage))

    def qc_complete(self, stage):
        return all(p.exists() for p in self.qc_outputs(stage))

    def require(self, *paths):
        """Raise FileNotFoundError listing every missing input."""
        missing = [str(p) for p in paths if not Path(p).exists()]
        if missing:
            raise FileNotFoundError("Missing input(s):\n  " + "\n  ".join(missing))

    def make_stage_dir(self, stage):
        self.stage_dirs[stage].mkdir(parents=True, exist_ok=True)
        return self.stage_dirs[stage]

    def make_qc_dir(self, stage):
        self.qc_dirs[stage].mkdir(parents=True, exist_ok=True)
        return self.qc_dirs[stage]

    def __repr__(self):
        return f"SubjectPaths({self.subject_id!r}, root={str(self.root)!r})"
