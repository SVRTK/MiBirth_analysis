"""
Stage 6 - pelvis, fetal-head and relative cephalopelvic biometry.

Combines the final pelvis landmarks, final fetal-head landmarks and the
original-space segmentation to compute:

1. Pelvic biometry
2. Fetal-head biometry
3. Relative cephalopelvic measurements
4. Literature indices

Landmark-based measurements use the final landmark world coordinates from the
landmark QC CSVs. Surface-based measurements use the cleaned original-space
segmentation: the leading point, progression and the presenting inlet
cross-section all use the combined fetal-head labels 10-15. Label 10 (fetal
head surface) must be present; the stage stops if it is missing.

Before any region use, labels 1-15 are cleaned independently with the Stage 2
rule: keep the largest connected component and any additional component at
least 30% of the largest.

Also writes one cleaned original-space NIfTI containing all regions and
landmarks with a unified label numbering, for QC/visualisation.

Inputs:
    01_segmentation/<id>-seg-15label-orig.nii.gz
    04_pelvis_landmarks/<id>-pelvis-qc-landmarks.csv
    05_head_landmarks/<id>-head-qc-landmarks.csv
Outputs (06_biometry/):
    <id>-biometry.csv
    <id>-all-annotations-original.nii.gz
    <id>-all-annotations-label-map.csv

Conventions (see pipeline.geometry):
- All geometry in original subject/scanner world coordinates (mm).
- PIC plane: pelvis landmarks 18, 14, 19, 20. MPC plane: 15, 12, 16, 17.
- Plane normals are oriented toward pelvis landmark 33 (coccyx tip).
- Progression is positive below/past the plane toward the outlet.
- Landmark 40 is not used in the current pelvis protocol.
- Presenting inlet cross-section measurements (7) are undefined when the fetal
  head does not intersect the inlet plane. They are written as empty (NaN),
  never 0, and the reason is saved as "Presenting section status".

Ported from run_biometry.py. Calculations unchanged; geometry moved to
pipeline.geometry; the unused label-10 surface argument removed (label 10 is
still required).
"""

import csv

import nibabel as nib
import numpy as np

from pipeline import config
from pipeline.common import add_sphere, clean_label
from pipeline.geometry import (
    STATUS_FAILED, STATUS_OK,
    angle_between_vectors, distance, landmark_angle, leading_point, occiput_rotation,
    pelvic_inlet_area, presenting_diameters, presenting_head_area,
    presenting_section_status, ramanujan_ellipse_circumference, signed_plane_distance,
    spline_length,
)
from pipeline.paths import SubjectPaths


HEAD_SURFACE_LABEL = 10
HEAD_LABELS = config.HEAD_LABELS            # 10-15: leading point and presenting section
REGION_LABELS = config.ALL_REGION_LABELS    # 1-15: cleaned independently

PELVIS_LANDMARKS = config.PELVIS_LANDMARKS
HEAD_LANDMARKS = config.HEAD_LANDMARKS


# =============================================================================
# Unified annotation numbering
# =============================================================================
# Pelvis regions remain 1-9. Pelvis landmarks become 10-41.
# Head regions become 42-47. Head landmarks become 48-57.

PELVIS_REGION_MAP = {label: label for label in range(1, 10)}
PELVIS_LANDMARK_MAP = {
    source_label: new_label
    for new_label, source_label in enumerate(PELVIS_LANDMARKS, start=10)
}
HEAD_REGION_MAP = {
    source_label: new_label
    for new_label, source_label in enumerate(range(10, 16), start=42)
}
HEAD_LANDMARK_MAP = {
    source_label: new_label
    for new_label, source_label in enumerate(HEAD_LANDMARKS, start=48)
}

# Names as written to the label-map CSV (consistent with the authoritative map).
HEAD_REGION_NAMES = {
    10: "fetal_head_surface",
    11: "eyes",
    12: "parietal_lobe",
    13: "frontal_lobe",
    14: "temporal_lobe_and_cerebellum",
    15: "occipital_lobe",
}
HEAD_LANDMARK_NAMES = config.HEAD_LANDMARK_NAMES


# =============================================================================
# Loading
# =============================================================================

def load_landmark_world_coordinates(path, expected_labels):
    """
    Load final landmark world coordinates from a QC CSV.

    Returns {label: np.array([x_mm, y_mm, z_mm])}.
    """
    coordinates = {}

    with open(path, newline="") as file:
        reader = csv.DictReader(file)
        required = {
            "label",
            "original_world_x_mm",
            "original_world_y_mm",
            "original_world_z_mm",
        }

        missing_columns = required - set(reader.fieldnames or [])
        if missing_columns:
            raise ValueError(
                f"{path.name}: missing columns {sorted(missing_columns)}"
            )

        for row in reader:
            label = int(row["label"])
            coordinates[label] = np.array([
                float(row["original_world_x_mm"]),
                float(row["original_world_y_mm"]),
                float(row["original_world_z_mm"]),
            ])

    missing_labels = [
        label for label in expected_labels
        if label not in coordinates
    ]

    if missing_labels:
        raise ValueError(
            f"{path.name}: missing landmarks {missing_labels}"
        )

    return coordinates


def load_original_segmentation(path):
    """Load the original-space 15-label segmentation."""
    img = nib.load(str(path))
    data = np.rint(img.get_fdata()).astype(np.int16)
    return img, data


def clean_segmentation_regions(segmentation):
    """Clean labels 1-15 independently using the Stage-2 30% rule."""
    cleaned = np.zeros_like(segmentation, dtype=np.int16)

    for label in REGION_LABELS:
        mask = segmentation == label

        if mask.any():
            cleaned[clean_label(mask)] = label

    return cleaned


def head_world_points(segmentation, affine):
    """
    World coordinates of the combined fetal-head labels 10-15.

    Label 10 (fetal head surface) must be present.
    """
    if not (segmentation == HEAD_SURFACE_LABEL).any():
        raise ValueError(f"Fetal-head surface label {HEAD_SURFACE_LABEL} is missing")
    voxels = np.argwhere(np.isin(segmentation, HEAD_LABELS))
    return nib.affines.apply_affine(affine, voxels)


# =============================================================================
# Pelvis measurements
# =============================================================================

def compute_pelvis_biometry(pelvis_landmarks):
    """Compute all agreed pelvic measurements."""
    inlet_ap = distance(pelvis_landmarks[14], pelvis_landmarks[20])
    inlet_transverse = distance(pelvis_landmarks[18], pelvis_landmarks[19])

    return {
        "Inlet AP diameter": inlet_ap,
        "Inlet transverse diameter": inlet_transverse,
        "Midpelvic AP diameter": distance(pelvis_landmarks[12], pelvis_landmarks[17]),
        "Interspinous diameter": distance(pelvis_landmarks[15], pelvis_landmarks[16]),
        "Obstetric conjugate": distance(pelvis_landmarks[13], pelvis_landmarks[20]),
        "Intertuberous diameter": distance(pelvis_landmarks[10], pelvis_landmarks[11]),
        "Right iliopectineal length": spline_length(pelvis_landmarks, [23, 18, 25, 27, 29]),
        "Left iliopectineal length": spline_length(pelvis_landmarks, [24, 19, 26, 28, 30]),
        "Sacral straight length": distance(pelvis_landmarks[20], pelvis_landmarks[41]),
        "Sacrococcygeal straight length": distance(pelvis_landmarks[20], pelvis_landmarks[33]),
        "Coccygeal straight length": distance(pelvis_landmarks[41], pelvis_landmarks[33]),
        "Sacral curved length": spline_length(pelvis_landmarks, [20, 31, 32, 17, 41]),
        "Sacrococcygeal curved length": spline_length(pelvis_landmarks, [20, 31, 32, 17, 41, 42, 33]),
        "Sacrococcygeal angle": landmark_angle(pelvis_landmarks, 20, 41, 33),
        "Subpubic angle": landmark_angle(pelvis_landmarks, 11, 12, 10),
        "Inlet circumference": spline_length(pelvis_landmarks, [23, 18, 25, 27, 29, 30, 28, 26, 19, 24, 31, 23]),
        "Midpelvic circumference": spline_length(pelvis_landmarks, [12, 15, 17, 16, 12]),
        "Inlet AP/TR ratio": inlet_ap / inlet_transverse if inlet_transverse > 0 else np.nan,
        "Inlet area": pelvic_inlet_area(pelvis_landmarks),
    }


# =============================================================================
# Fetal-head measurements
# =============================================================================

def compute_head_biometry(head_landmarks):
    """Compute fetal-head measurements using the updated landmark protocol."""
    ofd = distance(head_landmarks[16], head_landmarks[17])
    bpd = distance(head_landmarks[18], head_landmarks[23])

    return {
        "OFD": ofd,
        "BPD": bpd,
        "Mentovertical diameter": distance(head_landmarks[20], head_landmarks[19]),
        "Suboccipitobregmatic diameter": distance(head_landmarks[25], head_landmarks[26]),
        "HC": ramanujan_ellipse_circumference(ofd, bpd),
        "Cephalic index (CI)": 100.0 * bpd / ofd if ofd > 0 else np.nan,
    }


# =============================================================================
# Relative cephalopelvic measurements
# =============================================================================

PRESENTING_MEASUREMENTS = [
    "Presenting max diameter",
    "Presenting AP diameter",
    "Presenting transverse diameter",
    "Presenting head area",
    "Inlet-head area difference",
    "Head/inlet area ratio",
    "Presenting max/BPD ratio",
]


def compute_relative_biometry(pelvis_landmarks, head_landmarks, head_points, pelvis_biometry, head_biometry):
    """
    Compute relative fetal-head / maternal-pelvis measurements.

    head_points: world coordinates of the cleaned fetal-head labels 10-15, used
    for the leading point and the presenting inlet cross-section.
    """
    inferior_reference = pelvis_landmarks[33]
    inlet_plane = [pelvis_landmarks[18], pelvis_landmarks[14], pelvis_landmarks[19], pelvis_landmarks[20]]
    midpelvis_plane = [pelvis_landmarks[15], pelvis_landmarks[12], pelvis_landmarks[16], pelvis_landmarks[17]]

    lead = leading_point(head_points, inlet_plane, inferior_reference)
    inlet_progression = signed_plane_distance(lead, inlet_plane, inferior_reference)
    midpelvic_progression = signed_plane_distance(lead, midpelvis_plane, inferior_reference)
    presenting_max, presenting_ap, presenting_transverse = presenting_diameters(head_points, inlet_plane, inferior_reference, pelvis_landmarks)
    rotation_angle, rotation_position = occiput_rotation(head_landmarks, pelvis_landmarks, inlet_plane, inferior_reference)
    sacrococcygeal_straight = pelvis_biometry["Sacrococcygeal straight length"]
    angle_of_progression = angle_between_vectors(pelvis_landmarks[14] - pelvis_landmarks[12], lead - pelvis_landmarks[12])
    head_area = presenting_head_area(head_points, inlet_plane, inferior_reference)
    presenting_status = presenting_section_status(head_points, inlet_plane, inferior_reference)
    inlet_area = pelvis_biometry["Inlet area"]
    inlet_circumference = pelvis_biometry["Inlet circumference"]
    midpelvic_circumference = pelvis_biometry["Midpelvic circumference"]
    hc = head_biometry["HC"]
    bpd = head_biometry["BPD"]

    relative = {
        "Inlet progression": inlet_progression,
        "Midpelvic progression": midpelvic_progression,
        "Pubic distance": distance(lead, pelvis_landmarks[12]),
        "Angle of progression": angle_of_progression,
        "Occiput rotation": rotation_angle,
        "Normalised inlet progression": 100.0 * inlet_progression / sacrococcygeal_straight if sacrococcygeal_straight > 0 else np.nan,
        "Presenting max diameter": presenting_max,
        "Presenting AP diameter": presenting_ap,
        "Presenting transverse diameter": presenting_transverse,
        "Presenting head area": head_area,
        "Inlet-head area difference": inlet_area - head_area,
        "Head/inlet area ratio": head_area / inlet_area if inlet_area > 0 else np.nan,
        "Presenting max/BPD ratio": presenting_max / bpd if bpd > 0 else np.nan,
        "HC/inlet circumference ratio": hc / inlet_circumference if inlet_circumference > 0 else np.nan,
        "HC/midpelvic circumference ratio": hc / midpelvic_circumference if midpelvic_circumference > 0 else np.nan,
    }

    # Undefined presenting section: all 7 presenting measurements are NaN
    # together (NaN propagates through the difference and ratios above).
    if presenting_status != STATUS_OK or any(np.isnan(relative[m]) for m in PRESENTING_MEASUREMENTS):
        for m in PRESENTING_MEASUREMENTS:
            relative[m] = np.nan
        if presenting_status == STATUS_OK:
            presenting_status = STATUS_FAILED

    extras = {
        "Occiput position": rotation_position,
        "Presenting section status": presenting_status,
        "leading_point_world": lead,
    }
    return relative, extras


# =============================================================================
# Literature indices
# =============================================================================

def compute_literature_indices(pelvis_biometry, head_biometry):
    """Compute literature-derived cephalopelvic indices."""
    hc = head_biometry["HC"]
    bpd = head_biometry["BPD"]
    inlet_circumference = pelvis_biometry["Inlet circumference"]
    midpelvic_circumference = pelvis_biometry["Midpelvic circumference"]
    obstetric_conjugate = pelvis_biometry["Obstetric conjugate"]
    inlet_transverse = pelvis_biometry["Inlet transverse diameter"]
    interspinous = pelvis_biometry["Interspinous diameter"]

    return {
        # Abdominal circumference is not currently available, so FPI retains
        # the existing head-circumference based calculation used by this pipeline.
        "FPI": (hc - inlet_circumference) + (hc - midpelvic_circumference),
        "Magnin index": obstetric_conjugate + inlet_transverse,
        "HC/OC ratio": hc / obstetric_conjugate if obstetric_conjugate > 0 else np.nan,
        "CPD index": min(pelvis_biometry["Inlet AP diameter"], interspinous) - bpd,
        "CID": (obstetric_conjugate + interspinous) / 2.0 - bpd,
    }


# =============================================================================
# Biometry CSV output
# =============================================================================

def measurement_unit(name):
    """Return the output unit for one measurement."""
    if name in {"Occiput position", "Presenting section status"}:
        return ""
    if name in {"Sacrococcygeal angle", "Subpubic angle", "Angle of progression", "Occiput rotation"}:
        return "deg"
    if name in {"Inlet AP/TR ratio", "Head/inlet area ratio", "Presenting max/BPD ratio", "HC/inlet circumference ratio", "HC/midpelvic circumference ratio", "HC/OC ratio"}:
        return "ratio"
    if name in {"Cephalic index (CI)", "Normalised inlet progression"}:
        return "%"
    if name in {"Inlet area", "Presenting head area", "Inlet-head area difference"}:
        return "mm^2"
    return "mm"


def save_biometry_csv(path, pelvis, head, relative, literature_indices, occiput_position, presenting_status):
    """Save all measurements in one simple long-format CSV."""
    rows = []
    sections = [
        ("Pelvis", pelvis),
        ("Fetal head", head),
        ("Relative", relative),
        ("Literature indices", literature_indices),
    ]

    for section, measurements in sections:
        for name, value in measurements.items():
            rows.append({
                "section": section,
                "measurement": name,
                "value": value,
                "unit": measurement_unit(name),
            })

    rows.append({
        "section": "Relative",
        "measurement": "Occiput position",
        "value": occiput_position,
        "unit": "",
    })
    rows.append({
        "section": "Relative",
        "measurement": "Presenting section status",
        "value": presenting_status,
        "unit": "",
    })

    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["section", "measurement", "value", "unit"])
        writer.writeheader()
        for row in rows:
            value = row["value"]
            if isinstance(value, (float, np.floating)):
                row["value"] = "" if np.isnan(value) else round(float(value), 3)
            writer.writerow(row)


# =============================================================================
# Combined original-space annotation NIfTI
# =============================================================================

def build_all_annotations(segmentation, affine, pelvis_landmarks, head_landmarks):
    """Create the unified cleaned original-space region + landmark volume."""
    output = np.zeros(segmentation.shape, dtype=np.int16)

    # 1-9: pelvis regions.
    for source_label, new_label in PELVIS_REGION_MAP.items():
        output[segmentation == source_label] = new_label

    # 42-47: fetal-head regions from the Stage-1 segmentation.
    for source_label, new_label in HEAD_REGION_MAP.items():
        output[segmentation == source_label] = new_label

    # Landmark spheres overwrite the region labels locally for visibility.
    for source_label, new_label in PELVIS_LANDMARK_MAP.items():
        add_sphere(output, pelvis_landmarks[source_label], affine, new_label)

    for source_label, new_label in HEAD_LANDMARK_MAP.items():
        add_sphere(output, head_landmarks[source_label], affine, new_label)

    return output


def save_all_annotations(path, segmentation_img, segmentation, pelvis_landmarks, head_landmarks):
    """Save cleaned regions + landmarks on the original input grid."""
    output = build_all_annotations(
        segmentation,
        segmentation_img.affine,
        pelvis_landmarks,
        head_landmarks,
    )

    header = segmentation_img.header.copy()
    header.set_data_dtype(np.int16)

    nib.save(nib.Nifti1Image(output, segmentation_img.affine, header), str(path))


def annotation_label_rows():
    """Create rows describing the unified label numbering."""
    rows = []

    for source_label, unified_label in PELVIS_REGION_MAP.items():
        rows.append({
            "unified_label": unified_label,
            "group": "pelvis_region",
            "source_label": source_label,
            "name": f"pelvis_region_{source_label}",
        })

    for source_label, unified_label in PELVIS_LANDMARK_MAP.items():
        rows.append({
            "unified_label": unified_label,
            "group": "pelvis_landmark",
            "source_label": source_label,
            "name": f"pelvis_landmark_{source_label}",
        })

    for source_label, unified_label in HEAD_REGION_MAP.items():
        rows.append({
            "unified_label": unified_label,
            "group": "head_region",
            "source_label": source_label,
            "name": HEAD_REGION_NAMES[source_label],
        })

    for source_label, unified_label in HEAD_LANDMARK_MAP.items():
        rows.append({
            "unified_label": unified_label,
            "group": "head_landmark",
            "source_label": source_label,
            "name": HEAD_LANDMARK_NAMES[source_label],
        })

    return rows


def save_annotation_label_map(path):
    """Save the unified annotation numbering as a small CSV."""
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["unified_label", "group", "source_label", "name"],
        )
        writer.writeheader()
        writer.writerows(annotation_label_rows())


# =============================================================================
# Run
# =============================================================================

def load_inputs(paths):
    """
    Landmarks and cleaned segmentation for one subject.

    Shared with the visualisation, so the app draws on exactly the data that
    was measured. Returns (pelvis_landmarks, head_landmarks, segmentation_img,
    cleaned_segmentation, head_points).
    """
    paths.require(paths.pelvis_qc_landmarks, paths.head_qc_landmarks, paths.seg_orig)

    pelvis_landmarks = load_landmark_world_coordinates(paths.pelvis_qc_landmarks, PELVIS_LANDMARKS)
    head_landmarks = load_landmark_world_coordinates(paths.head_qc_landmarks, HEAD_LANDMARKS)
    segmentation_img, segmentation = load_original_segmentation(paths.seg_orig)

    # Same per-label fragment cleanup as Stage 2.
    cleaned_segmentation = clean_segmentation_regions(segmentation)

    # Labels 10-15: leading point, progression and presenting cross-section.
    head_points = head_world_points(cleaned_segmentation, segmentation_img.affine)
    return pelvis_landmarks, head_landmarks, segmentation_img, cleaned_segmentation, head_points


def run(subject_id, paths=None):
    paths = paths or SubjectPaths(subject_id)
    print(subject_id)

    pelvis_landmarks, head_landmarks, segmentation_img, cleaned_segmentation, head_points = load_inputs(paths)
    paths.make_stage_dir("biometry")

    # ----- 1. Pelvic biometry -----
    pelvis = compute_pelvis_biometry(pelvis_landmarks)

    # ----- 2. Fetal-head biometry -----
    head = compute_head_biometry(head_landmarks)

    # ----- 3. Relative cephalopelvic measurements -----
    relative, extras = compute_relative_biometry(
        pelvis_landmarks,
        head_landmarks,
        head_points,
        pelvis,
        head,
    )

    # ----- 4. Literature indices -----
    literature_indices = compute_literature_indices(pelvis, head)

    # ----- 5. Save outputs -----
    save_biometry_csv(
        paths.biometry_csv,
        pelvis,
        head,
        relative,
        literature_indices,
        extras["Occiput position"],
        extras["Presenting section status"],
    )
    save_all_annotations(
        paths.all_annotations,
        segmentation_img,
        cleaned_segmentation,
        pelvis_landmarks,
        head_landmarks,
    )
    save_annotation_label_map(paths.all_annotations_label_map)

    print("  leading point / presenting section: cleaned fetal-head labels 10-15")
    print(f"  presenting section: {extras['Presenting section status']}")
    print("  saved\n")
