"""
Stage 5 - pelvis, fetal-head and relative cephalopelvic biometry.

Summary
-------
This stage combines the final pelvis landmarks, final fetal-head landmarks and
original-space segmentation to compute:

1. Pelvic biometry
2. Fetal-head biometry
3. Relative cephalopelvic measurements
4. Literature indices

Landmark-based measurements use the final landmark world coordinates directly
from the QC CSV files. Segmentation-based measurements use the cleaned
original-space segmentation: the leading point, progression and presenting
inlet cross-section measurements all use the combined fetal-head labels 10-15.

Before any region/surface use, labels 1-15 are cleaned independently using the
same rule as Stage 2: keep the largest connected component and any additional
component at least 30% of the largest component.

The script also creates one cleaned original-space NIfTI containing all regions
and landmarks with a unified label numbering for convenient QC/visualisation.

Inputs
------
outputs/step1_segmentation/<id>-seg-15label-orig.nii.gz
outputs/step3_pelvis_landmark_propagation/<id>-pelvis-qc-landmarks.csv
outputs/step4_head_landmark_propagation/<id>-head-qc-landmarks.csv

Outputs
-------
outputs/step5_biometry/
    <id>-biometry.csv
    <id>-all-annotations-original.nii.gz
    <id>-all-annotations-label-map.csv

Important conventions
---------------------
- All geometry is computed in original subject/scanner world coordinates (mm).
- PIC plane: pelvis landmarks 18, 14, 19, 20.
- MPC plane: pelvis landmarks 15, 12, 16, 17.
- Plane normals are oriented toward pelvis landmark 33 (coccyx tip).
- Progression is positive below/past the plane toward the outlet and negative
  above the plane.
- Leading-point, progression and presenting inlet cross-section measurements
  all use the combined fetal-head labels 10-15.
- Landmark 40 is not used in the current pelvis protocol.
- Presenting inlet cross-section measurements (7) are undefined when the
  fetal head does not intersect the inlet plane. They are written as empty
  (NaN), never 0, and the reason is saved as "Presenting section status".
"""

import argparse
import csv
import re
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage
from scipy.integrate import quad
from scipy.interpolate import splprep, splev
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.distance import pdist


# =============================================================================
# Configuration
# =============================================================================

SEG_DIR = Path("outputs/step1_segmentation")
PELVIS_DIR = Path("outputs/step3_pelvis_landmark_propagation")
HEAD_DIR = Path("outputs/step4_head_landmark_propagation")
OUTPUT_DIR = Path("outputs/step5_biometry")

HEAD_SURFACE_LABEL = 10
HEAD_CROSS_SECTION_LABELS = list(range(10, 16))
LANDMARK_DIAMETER_MM = 12.0
PRESENTING_PLANE_TOLERANCE_MM = 3.0

# Same connected-component cleanup used in Stage 2 ROI extraction.
REGION_LABELS = list(range(1, 16))
COMPONENT_KEEP_RATIO = 0.30
CONNECTIVITY = np.ones((3, 3, 3), dtype=bool)

PELVIS_LANDMARKS = [x for x in range(10, 43) if x != 40]
HEAD_LANDMARKS = [16, 17, 18, 19, 20, 21, 22, 23, 25, 26]


# =============================================================================
# Unified annotation numbering
# =============================================================================
# Order requested for the final combined NIfTI:
#   1. pelvis regions
#   2. pelvis landmarks
#   3. fetal-head regions
#   4. fetal-head landmarks
#
# Pelvis regions remain 1-9.
# Pelvis landmarks become 10-41.
# Head regions become 42-47.
# Head landmarks become 48-57.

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

HEAD_REGION_NAMES = {
    10: "fetal_head_surface",
    11: "eyes",
    12: "parietal_lobe",
    13: "frontal_lobe",
    14: "temporal_lobe_and_cerebellum",
    15: "occipital_lobe",
}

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
# File and landmark loading
# =============================================================================

def subject_id(path):
    """Extract mibirth###### from a filename."""
    match = re.search(r"mibirth\d+", path.name)
    if not match:
        raise ValueError(f"No subject ID found in {path.name}")
    return match.group(0)


def load_landmark_world_coordinates(path, expected_labels):
    """
    Load final landmark world coordinates from a QC CSV.

    Returns
    -------
    dict
        {label: np.array([x_mm, y_mm, z_mm])}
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


# =============================================================================
# Region cleanup
# =============================================================================

def clean_label(mask, keep_ratio=COMPONENT_KEEP_RATIO):
    """Keep the largest component and similarly sized valid components."""
    components, n_components = ndimage.label(
        mask,
        structure=CONNECTIVITY,
    )

    if n_components <= 1:
        return mask

    sizes = np.asarray(
        ndimage.sum(
            mask,
            components,
            range(1, n_components + 1),
        ),
        dtype=float,
    )

    largest = sizes.max()
    keep_ids = np.where(
        sizes >= largest * keep_ratio
    )[0] + 1

    return np.isin(components, keep_ids)


def clean_segmentation_regions(segmentation):
    """Clean labels 1-15 independently using the Stage-2 30% rule."""
    cleaned = np.zeros_like(segmentation, dtype=np.int16)

    for label in REGION_LABELS:
        mask = segmentation == label

        if mask.any():
            cleaned[clean_label(mask)] = label

    return cleaned


# =============================================================================
# Basic geometry
# =============================================================================

def distance(point1, point2):
    """Euclidean distance between two 3-D points in mm."""
    return float(np.linalg.norm(point1 - point2))


def angle_between_vectors(vector1, vector2):
    """Unsigned angle between two vectors in degrees."""
    denominator = np.linalg.norm(vector1) * np.linalg.norm(vector2)

    if denominator < 1e-12:
        return np.nan

    cosine = np.clip(
        np.dot(vector1, vector2) / denominator,
        -1.0,
        1.0,
    )
    return float(np.degrees(np.arccos(cosine)))


def landmark_angle(points, label1, vertex_label, label3):
    """Angle at vertex_label defined by label1 - vertex - label3."""
    vertex = points[vertex_label]
    vector1 = points[label1] - vertex
    vector2 = points[label3] - vertex
    return angle_between_vectors(vector1, vector2)


def spline_length(points, labels):
    """Arc length of a smooth 3-D spline through an ordered landmark chain."""
    xyz = np.array([points[label] for label in labels], dtype=float)

    if len(xyz) < 2:
        return 0.0

    tck, _ = splprep(
        [xyz[:, 0], xyz[:, 1], xyz[:, 2]],
        s=0,
        k=min(3, len(xyz) - 1),
    )

    def speed(t):
        dx, dy, dz = splev(t, tck, der=1)
        return np.sqrt(dx ** 2 + dy ** 2 + dz ** 2)

    length, _ = quad(speed, 0.0, 1.0)
    return float(length)


# =============================================================================
# Pelvic planes and progression
# =============================================================================

def fit_plane(plane_points, inferior_reference):
    """
    Fit one flat best-fit SVD plane through the supplied landmarks.

    The normal is oriented toward the inferior reference point (landmark 33).
    """
    points = np.asarray(plane_points, dtype=float)
    centre = points.mean(axis=0)

    _, _, vt = np.linalg.svd(points - centre)
    normal = vt[-1]
    normal /= np.linalg.norm(normal)

    if np.dot(normal, inferior_reference - centre) < 0:
        normal = -normal

    return normal, centre


def signed_plane_distance(point, plane_points, inferior_reference):
    """
    Signed perpendicular distance to a pelvic plane in mm.

    Positive = toward the outlet/coccyx side.
    Negative = above the plane.
    """
    normal, centre = fit_plane(
        plane_points,
        inferior_reference,
    )
    return float(np.dot(point - centre, normal))


def head_surface_world_points(segmentation, affine):
    """Return fetal-head surface label-10 voxels in world coordinates."""
    voxels = np.argwhere(segmentation == HEAD_SURFACE_LABEL)
    if len(voxels) == 0:
        raise ValueError(f"Fetal-head surface label {HEAD_SURFACE_LABEL} is missing")
    return nib.affines.apply_affine(affine, voxels)


def head_cross_section_world_points(segmentation, affine):
    """Return combined fetal-head labels 10-15 in world coordinates."""
    voxels = np.argwhere(np.isin(segmentation, HEAD_CROSS_SECTION_LABELS))
    if len(voxels) == 0:
        raise ValueError("Fetal-head labels 10-15 are missing")
    return nib.affines.apply_affine(affine, voxels)


def leading_point(surface_points, inlet_plane_points, inferior_reference):
    """Most descended fetal-head surface point relative to the inlet plane."""
    normal, centre = fit_plane(
        inlet_plane_points,
        inferior_reference,
    )
    signed = (surface_points - centre) @ normal
    return surface_points[np.argmax(signed)]


# =============================================================================
# Fetal-head orientation
# =============================================================================

def occiput_rotation(
    head_landmarks,
    pelvis_landmarks,
    inlet_plane_points,
    inferior_reference,
):
    """
    Signed fetal occiput rotation within the pelvic inlet plane.

    0 degrees = OA.
    Positive angles follow the existing ROA/ROT/ROP convention.
    """
    frontal = head_landmarks[16]
    occipital = head_landmarks[17]

    inferior_normal, _ = fit_plane(
        inlet_plane_points,
        inferior_reference,
    )
    superior_normal = -inferior_normal

    # Frontal -> occiput direction.
    occiput_axis = occipital - frontal
    occiput_axis -= np.dot(occiput_axis, superior_normal) * superior_normal

    # Posterior -> anterior pelvic AP direction: promontory 20 -> pubic 14.
    pelvic_ap = pelvis_landmarks[14] - pelvis_landmarks[20]
    pelvic_ap -= np.dot(pelvic_ap, superior_normal) * superior_normal

    if np.linalg.norm(occiput_axis) < 1e-12:
        return np.nan, "Unknown"

    if np.linalg.norm(pelvic_ap) < 1e-12:
        return np.nan, "Unknown"

    occiput_axis /= np.linalg.norm(occiput_axis)
    pelvic_ap /= np.linalg.norm(pelvic_ap)

    cross = np.cross(pelvic_ap, occiput_axis)
    sine = np.dot(cross, superior_normal)
    cosine = np.dot(pelvic_ap, occiput_axis)

    angle = float(-np.degrees(np.arctan2(sine, cosine)))
    angle = ((angle + 180.0) % 360.0) - 180.0

    if -22.5 <= angle < 22.5:
        position = "OA"
    elif 22.5 <= angle < 67.5:
        position = "ROA"
    elif 67.5 <= angle < 112.5:
        position = "ROT"
    elif 112.5 <= angle < 157.5:
        position = "ROP"
    elif angle >= 157.5 or angle < -157.5:
        position = "OP"
    elif -157.5 <= angle < -112.5:
        position = "LOP"
    elif -112.5 <= angle < -67.5:
        position = "LOT"
    elif -67.5 <= angle < -22.5:
        position = "LOA"
    else:
        position = "Unknown"

    return angle, position


# =============================================================================
# Presenting fetal-head diameters at the inlet
# =============================================================================

def plane_basis(normal):
    """Create two orthonormal basis vectors lying within a plane."""
    helper = np.array([1.0, 0.0, 0.0])

    if abs(np.dot(helper, normal)) > 0.9:
        helper = np.array([0.0, 1.0, 0.0])

    axis1 = np.cross(normal, helper)
    axis1 /= np.linalg.norm(axis1)

    axis2 = np.cross(normal, axis1)
    axis2 /= np.linalg.norm(axis2)

    return axis1, axis2


def largest_planar_diameter(points, normal):
    """Largest distance across a set of points lying on a plane."""
    if len(points) < 2:
        return np.nan

    axis1, axis2 = plane_basis(normal)
    origin = points.mean(axis=0)
    relative = points - origin

    points_2d = np.column_stack([
        relative @ axis1,
        relative @ axis2,
    ])

    if len(points_2d) <= 3:
        candidates = points_2d
    else:
        try:
            hull = ConvexHull(points_2d)
            candidates = points_2d[hull.vertices]
        except QhullError:
            candidates = points_2d

    if len(candidates) < 2:
        return np.nan

    return float(pdist(candidates).max())


def polygon_area(points):
    """Shoelace area of an ordered 2-D polygon in mm^2."""
    x, y = points[:, 0], points[:, 1]
    return 0.5 * abs(np.sum(x * np.roll(y, -1) - y * np.roll(x, -1)))


PRESENTING_MEASUREMENTS = [
    "Presenting max diameter",
    "Presenting AP diameter",
    "Presenting transverse diameter",
    "Presenting head area",
    "Inlet-head area difference",
    "Head/inlet area ratio",
    "Presenting max/BPD ratio",
]

STATUS_OK = "Head intersects inlet"
STATUS_ABOVE = "Head entirely above inlet"
STATUS_BELOW = "Head entirely below inlet"
STATUS_FAILED = "Cross-section could not be computed"


def presenting_section_status(
    head_points,
    inlet_plane_points,
    inferior_reference,
    tolerance_mm=PRESENTING_PLANE_TOLERANCE_MM,
):
    """
    Describe whether the fetal head intersects the inlet plane.

    Positive signed distance = below the plane (toward the outlet).
    """
    normal, centre = fit_plane(inlet_plane_points, inferior_reference)
    signed = (head_points - centre) @ normal

    if signed.max() < 0.0:
        return STATUS_ABOVE
    if signed.min() > 0.0:
        return STATUS_BELOW
    if (np.abs(signed) <= tolerance_mm).sum() < 3:
        return STATUS_FAILED
    return STATUS_OK


def presenting_diameters(
    head_points,
    inlet_plane_points,
    inferior_reference,
    pelvis_landmarks,
    tolerance_mm=PRESENTING_PLANE_TOLERANCE_MM,
):
    """
    Largest and centred AP/transverse diameters at the inlet plane.

    Returns NaN for all three when the head does not intersect the inlet
    plane (the measurement is undefined, not zero).
    """
    undefined = (np.nan, np.nan, np.nan)
    normal, plane_centre = fit_plane(inlet_plane_points, inferior_reference)
    signed = (head_points - plane_centre) @ normal

    # No true intersection between the fetal head and inlet plane.
    if signed.min() > 0.0 or signed.max() < 0.0:
        return undefined

    # Project nearby head points exactly onto the inlet plane.
    near_plane = np.abs(signed) <= tolerance_mm
    if near_plane.sum() < 3:
        return undefined
    projected = head_points[near_plane] - np.outer(signed[near_plane], normal)

    # Build the 2-D presenting cross-section boundary.
    axis1, axis2 = plane_basis(normal)
    origin = projected.mean(axis=0)
    relative = projected - origin
    points_2d = np.column_stack([relative @ axis1, relative @ axis2])
    try:
        hull = ConvexHull(points_2d)
        contour = points_2d[hull.vertices]
    except QhullError:
        return undefined

    # Area centroid of the cross-section.
    x, y = contour[:, 0], contour[:, 1]
    x2, y2 = np.roll(x, -1), np.roll(y, -1)
    cross = x * y2 - x2 * y
    area2 = cross.sum()
    if abs(area2) < 1e-12:
        return undefined
    centre = np.array([
        ((x + x2) * cross).sum() / (3.0 * area2),
        ((y + y2) * cross).sum() / (3.0 * area2),
    ])

    # Pelvic AP/transverse directions determine orientation only.
    ap_3d = pelvis_landmarks[20] - pelvis_landmarks[14]
    ap_3d -= np.dot(ap_3d, normal) * normal
    tr_3d = pelvis_landmarks[19] - pelvis_landmarks[18]
    tr_3d -= np.dot(tr_3d, normal) * normal
    if np.linalg.norm(ap_3d) < 1e-12 or np.linalg.norm(tr_3d) < 1e-12:
        return undefined
    ap_3d /= np.linalg.norm(ap_3d)
    tr_3d /= np.linalg.norm(tr_3d)
    ap_dir = np.array([ap_3d @ axis1, ap_3d @ axis2])
    tr_dir = np.array([tr_3d @ axis1, tr_3d @ axis2])

    # Measure the centred chord in a chosen direction.
    def chord_length(direction):
        direction = direction / np.linalg.norm(direction)
        t_values = []
        for i in range(len(contour)):
            p1 = contour[i]
            p2 = contour[(i + 1) % len(contour)]
            edge = p2 - p1
            denom = direction[0] * edge[1] - direction[1] * edge[0]
            if abs(denom) < 1e-12:
                continue
            delta = p1 - centre
            t = (delta[0] * edge[1] - delta[1] * edge[0]) / denom
            u = (delta[0] * direction[1] - delta[1] * direction[0]) / denom
            if -1e-9 <= u <= 1.0 + 1e-9:
                t_values.append(t)
        return float(max(t_values) - min(t_values)) if len(t_values) >= 2 else np.nan

    largest = largest_planar_diameter(projected, normal)
    return largest, chord_length(ap_dir), chord_length(tr_dir)


def pelvic_inlet_area(pelvis_landmarks):
    """Area enclosed by the projected PIC circumference spline in mm^2."""
    plane = [
        pelvis_landmarks[18], pelvis_landmarks[14],
        pelvis_landmarks[19], pelvis_landmarks[20],
    ]
    normal, centre = fit_plane(plane, pelvis_landmarks[33])
    axis1, axis2 = plane_basis(normal)

    # Project the existing inlet-circumference landmarks onto the PIC plane.
    labels = [23, 18, 25, 27, 29, 30, 28, 26, 19, 24, 31]
    xyz = np.array([pelvis_landmarks[label] for label in labels], dtype=float)
    xyz = xyz - np.outer((xyz - centre) @ normal, normal)
    uv = np.column_stack([(xyz - centre) @ axis1, (xyz - centre) @ axis2])

    # Fit the same closed smooth contour and calculate its enclosed area.
    tck, _ = splprep([uv[:, 0], uv[:, 1]], s=0, per=True)
    u = np.linspace(0.0, 1.0, 300, endpoint=False)
    x, y = splev(u, tck)
    return polygon_area(np.column_stack([x, y]))


def presenting_head_area(
    head_points,
    inlet_plane_points,
    inferior_reference,
    tolerance_mm=PRESENTING_PLANE_TOLERANCE_MM,
):
    """Area of the fetal-head cross-section at the inlet plane in mm^2 (NaN if undefined)."""
    normal, centre = fit_plane(inlet_plane_points, inferior_reference)
    signed = (head_points - centre) @ normal

    # No true intersection between the fetal head and inlet plane.
    if signed.min() > 0.0 or signed.max() < 0.0:
        return np.nan

    near_plane = np.abs(signed) <= tolerance_mm
    if near_plane.sum() < 3:
        return np.nan
    projected = head_points[near_plane] - np.outer(signed[near_plane], normal)
    axis1, axis2 = plane_basis(normal)
    uv = np.column_stack([
        (projected - centre) @ axis1,
        (projected - centre) @ axis2,
    ])
    try:
        hull = ConvexHull(uv)
        contour = uv[hull.vertices]
    except QhullError:
        return np.nan
    return polygon_area(contour)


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

def ramanujan_ellipse_circumference(diameter1, diameter2):
    """Ramanujan ellipse circumference from two orthogonal diameters."""
    a = diameter1 / 2.0
    b = diameter2 / 2.0

    return float(
        np.pi * (
            3.0 * (a + b)
            - np.sqrt((3.0 * a + b) * (a + 3.0 * b))
        )
    )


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

def compute_relative_biometry(pelvis_landmarks, head_landmarks, surface_points, cross_section_points, pelvis_biometry, head_biometry):
    """Compute relative fetal-head / maternal-pelvis measurements."""
    inferior_reference = pelvis_landmarks[33]
    inlet_plane = [pelvis_landmarks[18], pelvis_landmarks[14], pelvis_landmarks[19], pelvis_landmarks[20]]
    midpelvis_plane = [pelvis_landmarks[15], pelvis_landmarks[12], pelvis_landmarks[16], pelvis_landmarks[17]]

    lead = leading_point(cross_section_points, inlet_plane, inferior_reference)
    inlet_progression = signed_plane_distance(lead, inlet_plane, inferior_reference)
    midpelvic_progression = signed_plane_distance(lead, midpelvis_plane, inferior_reference)
    presenting_max, presenting_ap, presenting_transverse = presenting_diameters(cross_section_points, inlet_plane, inferior_reference, pelvis_landmarks)
    rotation_angle, rotation_position = occiput_rotation(head_landmarks, pelvis_landmarks, inlet_plane, inferior_reference)
    sacrococcygeal_straight = pelvis_biometry["Sacrococcygeal straight length"]
    angle_of_progression = angle_between_vectors(pelvis_landmarks[14] - pelvis_landmarks[12], lead - pelvis_landmarks[12])
    head_area = presenting_head_area(cross_section_points, inlet_plane, inferior_reference)
    presenting_status = presenting_section_status(cross_section_points, inlet_plane, inferior_reference)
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

def add_sphere(volume, centre_world, affine, label):
    """Draw one labelled landmark sphere in world coordinates."""
    radius = LANDMARK_DIAMETER_MM / 2.0

    centre_voxel = nib.affines.apply_affine(
        np.linalg.inv(affine),
        centre_world,
    )
    radius_voxel = np.ceil(
        radius / nib.affines.voxel_sizes(affine)
    ).astype(int)

    lo = np.maximum(
        np.floor(centre_voxel).astype(int) - radius_voxel,
        0,
    )
    hi = np.minimum(
        np.ceil(centre_voxel).astype(int) + radius_voxel,
        np.array(volume.shape) - 1,
    )

    i, j, k = np.meshgrid(
        np.arange(lo[0], hi[0] + 1),
        np.arange(lo[1], hi[1] + 1),
        np.arange(lo[2], hi[2] + 1),
        indexing="ij",
    )

    voxels = np.stack([i, j, k], axis=-1)
    world = nib.affines.apply_affine(affine, voxels)
    inside = np.linalg.norm(world - centre_world, axis=-1) <= radius

    region = volume[
        lo[0]:hi[0] + 1,
        lo[1]:hi[1] + 1,
        lo[2]:hi[2] + 1,
    ]
    region[inside] = label


def build_all_annotations(
    segmentation,
    affine,
    pelvis_landmarks,
    head_landmarks,
):
    """Create the unified cleaned original-space region + landmark volume."""
    output = np.zeros(segmentation.shape, dtype=np.int16)

    # 1-9: pelvis regions.
    for source_label, new_label in PELVIS_REGION_MAP.items():
        output[segmentation == source_label] = new_label

    # 42-47: fetal-head regions from the Step-1 segmentation.
    for source_label, new_label in HEAD_REGION_MAP.items():
        output[segmentation == source_label] = new_label

    # Landmark spheres overwrite the region labels locally for visibility.
    for source_label, new_label in PELVIS_LANDMARK_MAP.items():
        add_sphere(
            output,
            pelvis_landmarks[source_label],
            affine,
            new_label,
        )

    for source_label, new_label in HEAD_LANDMARK_MAP.items():
        add_sphere(
            output,
            head_landmarks[source_label],
            affine,
            new_label,
        )

    return output


def save_all_annotations(
    path,
    segmentation_img,
    segmentation,
    pelvis_landmarks,
    head_landmarks,
):
    """Save cleaned regions + landmarks on the original input grid."""
    output = build_all_annotations(
        segmentation,
        segmentation_img.affine,
        pelvis_landmarks,
        head_landmarks,
    )

    header = segmentation_img.header.copy()
    header.set_data_dtype(np.int16)

    nib.save(
        nib.Nifti1Image(
            output,
            segmentation_img.affine,
            header,
        ),
        str(path),
    )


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
            fieldnames=[
                "unified_label",
                "group",
                "source_label",
                "name",
            ],
        )
        writer.writeheader()
        writer.writerows(annotation_label_rows())


# =============================================================================
# Process one subject
# =============================================================================

def process(subject, skip_existing=False):
    print(subject)

    pelvis_csv = PELVIS_DIR / f"{subject}-pelvis-qc-landmarks.csv"
    head_csv = HEAD_DIR / f"{subject}-head-qc-landmarks.csv"
    segmentation_path = SEG_DIR / f"{subject}-seg-15label-orig.nii.gz"

    biometry_path = OUTPUT_DIR / f"{subject}-biometry.csv"
    annotations_path = OUTPUT_DIR / f"{subject}-all-annotations-original.nii.gz"
    label_map_path = OUTPUT_DIR / f"{subject}-all-annotations-label-map.csv"

    inputs = [pelvis_csv, head_csv, segmentation_path]
    missing = [path for path in inputs if not path.exists()]

    if missing:
        print("  skipped: missing input")
        for path in missing:
            print(f"    {path}")
        print()
        return False

    outputs = [biometry_path, annotations_path, label_map_path]

    if skip_existing and all(path.exists() for path in outputs):
        print("  skipped: outputs already exist\n")
        return False

    # Keep the final landmark coordinates in clear dictionaries.
    pelvis_landmarks_world_coordinates = load_landmark_world_coordinates(
        pelvis_csv,
        PELVIS_LANDMARKS,
    )
    head_landmarks_world_coordinates = load_landmark_world_coordinates(
        head_csv,
        HEAD_LANDMARKS,
    )

    segmentation_img, segmentation = load_original_segmentation(
        segmentation_path
    )

    # Apply the same per-label fragment cleanup used during Stage 2.
    cleaned_segmentation = clean_segmentation_regions(segmentation)

    # Label 10 only. Currently not used by any measurement; kept so the
    # compute_relative_biometry() signature stays unchanged.
    surface_points = head_surface_world_points(
        cleaned_segmentation,
        segmentation_img.affine,
    )

    # Labels 10-15: used for the leading point, progression and the
    # presenting cross-section measurements.
    cross_section_points = head_cross_section_world_points(
        cleaned_segmentation,
        segmentation_img.affine,
    )

    # ----- 1. Pelvic biometry -----
    pelvis = compute_pelvis_biometry(
        pelvis_landmarks_world_coordinates
    )

    # ----- 2. Fetal-head biometry -----
    head = compute_head_biometry(
        head_landmarks_world_coordinates
    )

    # ----- 3. Relative cephalopelvic measurements -----
    relative, extras = compute_relative_biometry(
        pelvis_landmarks_world_coordinates,
        head_landmarks_world_coordinates,
        surface_points,
        cross_section_points,
        pelvis,
        head,
    )

    # ----- 4. Literature indices -----
    literature_indices = compute_literature_indices(pelvis, head)

    # ----- 5. Save outputs -----
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    save_biometry_csv(
        biometry_path,
        pelvis,
        head,
        relative,
        literature_indices,
        extras["Occiput position"],
        extras["Presenting section status"],
    )

    save_all_annotations(
        annotations_path,
        segmentation_img,
        cleaned_segmentation,
        pelvis_landmarks_world_coordinates,
        head_landmarks_world_coordinates,
    )

    save_annotation_label_map(label_map_path)

    print(f"  presenting section: {extras['Presenting section status']}")
    print(f"  biometry: {biometry_path.name}")
    print(f"  annotations: {annotations_path.name}")
    print(f"  label map: {label_map_path.name}")
    print("  saved\n")
    return True


# =============================================================================
# Main
# =============================================================================

def find_subjects(wanted=None):
    """Find subjects from the available Stage-5 input files."""
    if wanted:
        return list(dict.fromkeys(wanted))

    paths = []
    paths += list(SEG_DIR.glob("*-seg-15label-orig.nii.gz"))
    paths += list(PELVIS_DIR.glob("*-pelvis-qc-landmarks.csv"))
    paths += list(HEAD_DIR.glob("*-head-qc-landmarks.csv"))

    return sorted({subject_id(path) for path in paths})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "subjects",
        nargs="*",
        help="Subject IDs, or omit to process all subjects.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip a subject when all three Stage-5 outputs already exist.",
    )
    args = parser.parse_args()

    subjects = find_subjects(args.subjects)

    if not subjects:
        raise FileNotFoundError(
            "No Stage-5 input files found."
        )

    print(f"Subjects: {len(subjects)}")
    print("Landmark geometry: original world coordinates from QC CSVs")
    print("Fetal head: cleaned Step-1 segmentation labels 10-15 "
          "(leading point, progression, presenting cross-section)")
    print(
        f"Region cleanup: keep largest component + components >= "
        f"{COMPONENT_KEEP_RATIO:.0%} of largest"
    )
    print("Plane sign: positive toward pelvis landmark 33 / outlet\n")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    processed = 0
    skipped = 0

    for subject in subjects:
        if process(subject, skip_existing=args.skip_existing):
            processed += 1
        else:
            skipped += 1

    print(f"Done. Processed: {processed}, skipped: {skipped}")
    print(f"Outputs in {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
