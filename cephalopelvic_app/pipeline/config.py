"""
Single source of resource paths, devices, label maps and shared constants.

Stage-specific tuning parameters (grid sizes, dilation, snap rules, ...) stay
in the stage module that uses them, next to the code they control.

This module deliberately imports nothing heavy (no numpy/torch) so the app can
import it cheaply.
"""

from pathlib import Path


# =============================================================================
# Locations
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Where per-patient folders live. Change this one line to move them.
SUBJECTS_DIR = PROJECT_ROOT / "subjects"

RESOURCES_DIR = PROJECT_ROOT / "resources"
WEIGHTS_DIR = RESOURCES_DIR / "network_weights"
TEMPLATES_DIR = RESOURCES_DIR / "templates"
COHORT_QC_DIR = RESOURCES_DIR / "cohort_qc_reference"
NORMATIVE_DIR = RESOURCES_DIR / "normative_models"


# =============================================================================
# Network weights
# =============================================================================

SEGMENTATION_WEIGHTS = WEIGHTS_DIR / "red_at_unet_pelvis_head_red_082026_15_lab_best_metric_model.pth"
PELVIS_REGISTRATION_WEIGHTS = WEIGHTS_DIR / "voxelmorph_pelvis_mia_surface_best.pt"
HEAD_REGISTRATION_WEIGHTS = WEIGHTS_DIR / "fetal_head_registration_model_paired_best.pth"


# =============================================================================
# Templates and atlases
# =============================================================================

# Stage 3: reorientation target (defines landmarks and the output grid).
REORIENTATION_TEMPLATE = TEMPLATES_DIR / "reorientation_template_head_labels.nii.gz"

# Stage 4: five pelvis atlases, {atlas_id: (bone labels, bones + landmarks)}.
# Order matters: it is the registration order and the per-atlas CSV order.
PELVIS_ATLAS_DIR = TEMPLATES_DIR / "pelvis_atlases"
PELVIS_ATLASES = {
    "atlas01": (
        PELVIS_ATLAS_DIR / "atlas01_pelvis_labels.nii.gz",
        PELVIS_ATLAS_DIR / "atlas01_pelvis_landmarks.nii.gz",
    ),
    "atlas02": (
        PELVIS_ATLAS_DIR / "atlas02_pelvis_labels.nii.gz",
        PELVIS_ATLAS_DIR / "atlas02_pelvis_landmarks.nii.gz",
    ),
    "atlas03": (
        PELVIS_ATLAS_DIR / "atlas03_pelvis_labels.nii.gz",
        PELVIS_ATLAS_DIR / "atlas03_pelvis_landmarks.nii.gz",
    ),
    "atlas04": (
        PELVIS_ATLAS_DIR / "atlas04_pelvis_labels.nii.gz",
        PELVIS_ATLAS_DIR / "atlas04_pelvis_landmarks.nii.gz",
    ),
    "atlas05": (
        PELVIS_ATLAS_DIR / "atlas05_pelvis_labels.nii.gz",
        PELVIS_ATLAS_DIR / "atlas05_pelvis_landmarks.nii.gz",
    ),
}

# Stage 5: five fetal-head atlases, {atlas_id: (masked reoriented T2, landmarks)}.
HEAD_ATLAS_DIR = TEMPLATES_DIR / "head_atlases"
HEAD_ATLASES = {
    "atlas01": (
        HEAD_ATLAS_DIR / "atlas01_head_t2.nii.gz",
        HEAD_ATLAS_DIR / "atlas01_head_landmarks.nii.gz",
    ),
    "atlas02": (
        HEAD_ATLAS_DIR / "atlas02_head_t2.nii.gz",
        HEAD_ATLAS_DIR / "atlas02_head_landmarks.nii.gz",
    ),
    "atlas03": (
        HEAD_ATLAS_DIR / "atlas03_head_t2.nii.gz",
        HEAD_ATLAS_DIR / "atlas03_head_landmarks.nii.gz",
    ),
    "atlas04": (
        HEAD_ATLAS_DIR / "atlas04_head_t2.nii.gz",
        HEAD_ATLAS_DIR / "atlas04_head_landmarks.nii.gz",
    ),
    "atlas05": (
        HEAD_ATLAS_DIR / "atlas05_head_t2.nii.gz",
        HEAD_ATLAS_DIR / "atlas05_head_landmarks.nii.gz",
    ),
}


# =============================================================================
# Cohort QC references, normative models, metadata
# =============================================================================

SEGMENTATION_QC_REFERENCE = COHORT_QC_DIR / "segmentation_qc_cohort_reference.csv"

REORIENTATION_QC_REFERENCE = COHORT_QC_DIR / "reorientation_qc_cohort_reference.csv"

PELVIS_QC_REFERENCE = COHORT_QC_DIR / "pelvis_propagation_qc_cohort_reference.csv"

HEAD_QC_REFERENCE = COHORT_QC_DIR / "head_propagation_qc_cohort_reference.csv"

NORMATIVE_MODELS = NORMATIVE_DIR / "normative_models_v1_n367.json"

# Per-subject input/metadata.json (written at upload) is the only source of
# the normative-model predictors, e.g.
#   {"subject_id": "mibirth999902", "maternal_height_cm": 165.0,
#    "ga_at_mri_weeks": 36.4, "uploaded_at": "2026-11-03T14:05:00"}
# A missing/null value leaves the measurements that need it "Not assessed".
METADATA_HEIGHT_KEY = "maternal_height_cm"
METADATA_GA_KEY = "ga_at_mri_weeks"


# =============================================================================
# Devices
# =============================================================================
# "cpu", "cuda", or "auto" (= cuda if available, else cpu).
# Resolved by pipeline.common.resolve_device so torch is imported lazily.

SEGMENTATION_DEVICE = "cpu"
PELVIS_PROPAGATION_DEVICE = "auto"
HEAD_PROPAGATION_DEVICE = "auto"


# =============================================================================
# Subject IDs
# =============================================================================

SUBJECT_ID_PATTERN = r"mibirth\d+"


# =============================================================================
# Label maps (authoritative)
# =============================================================================

PELVIS_LABEL_NAMES = {
    1: "Sacrum",
    2: "Coccyx",
    3: "R Ilium",
    4: "R Ischium",
    5: "R Pubis",
    6: "L Ilium",
    7: "L Ischium",
    8: "L Pubis",
    9: "Sacrum S1",
}

HEAD_LABEL_NAMES = {
    10: "Fetal head surface",
    11: "Eyes",
    12: "Parietal",
    13: "Frontal",
    14: "Temporal lobe + cerebellum",
    15: "Occipital",
}

PELVIS_LABELS = list(range(1, 10))
HEAD_LABELS = list(range(10, 16))
ALL_REGION_LABELS = list(range(1, 16))

# Final landmarks. Pelvis 40 and head 24 are not used.
PELVIS_LANDMARKS = [x for x in range(10, 43) if x != 40]
HEAD_LANDMARKS = [16, 17, 18, 19, 20, 21, 22, 23, 25, 26]

HEAD_LANDMARK_NAMES = {
    16: "frontal_landmark",
    17: "occipital_landmark",
    18: "parietal_right_landmark",
    19: "highest_vertex_landmark",
    20: "chin_landmark",
    21: "head_centre_landmark",
    22: "nape_of_neck_landmark",
    23: "parietal_left_landmark",
    25: "bregma_landmark",
    26: "subocciput_landmark",
}


# =============================================================================
# Shared constants
# =============================================================================

# Connected-component cleanup: keep the largest component plus any component
# at least this fraction of the largest (Stage 2 ROI extraction and Stage 6).
COMPONENT_KEEP_RATIO = 0.30

# Diameter of rasterised landmark spheres in NIfTI outputs.
LANDMARK_DIAMETER_MM = 12.0


# =============================================================================
# Pipeline stages (run order)
# =============================================================================
# key -> folder name inside a subject folder (same name under qc/).

STAGES = {
    "segmentation": "01_segmentation",
    "roi_extraction": "02_roi_extraction",
    "reorientation": "03_reorientation",
    "pelvis_landmarks": "04_pelvis_landmarks",
    "head_landmarks": "05_head_landmarks",
    "biometry": "06_biometry",
}
