"""
Measurement geometry shared by Stage 6 (biometry) and the app's visualisation.

All functions work in world coordinates (mm). Moved from run_biometry.py with
the calculations unchanged.

Each measurement with non-trivial geometry has two forms:
    xxx_geometry(...)  -> dict with the value AND the points it was measured on
                          (chord endpoints, largest-diameter endpoints, plane
                          centre and normal, contours), for drawing;
    xxx(...)           -> the original return value, used by Stage 6.
The plain form always calls the _geometry form, so both share one calculation.

Conventions
-----------
- PIC (inlet) plane: pelvis landmarks 18, 14, 19, 20.
- MPC (midpelvic) plane: pelvis landmarks 15, 12, 16, 17.
- Plane normals are oriented toward pelvis landmark 33 (coccyx tip).
- Signed distances are positive below/past the plane toward the outlet.
"""

import numpy as np
from scipy.integrate import quad
from scipy.interpolate import splprep, splev
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.distance import pdist


PRESENTING_PLANE_TOLERANCE_MM = 3.0

INLET_PLANE_LABELS = [18, 14, 19, 20]
MIDPELVIS_PLANE_LABELS = [15, 12, 16, 17]
INFERIOR_REFERENCE_LABEL = 33
OUTLET_REFERENCE_LABELS = [10, 12, 11, 33]   # visual reference only, not a measurement

# Ordered landmark chains used by spline measurements.
INLET_CIRCUMFERENCE_LABELS = [23, 18, 25, 27, 29, 30, 28, 26, 19, 24, 31, 23]
INLET_AREA_LABELS = [23, 18, 25, 27, 29, 30, 28, 26, 19, 24, 31]
MIDPELVIC_CIRCUMFERENCE_LABELS = [12, 15, 17, 16, 12]
RIGHT_ILIOPECTINEAL_LABELS = [23, 18, 25, 27, 29]
LEFT_ILIOPECTINEAL_LABELS = [24, 19, 26, 28, 30]
SACRAL_CURVE_LABELS = [20, 31, 32, 17, 41]
SACROCOCCYGEAL_CURVE_LABELS = [20, 31, 32, 17, 41, 42, 33]

STATUS_OK = "Head intersects inlet"
STATUS_ABOVE = "Head entirely above inlet"
STATUS_BELOW = "Head entirely below inlet"
STATUS_FAILED = "Cross-section could not be computed"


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


def _fit_spline(xyz):
    return splprep(
        [xyz[:, 0], xyz[:, 1], xyz[:, 2]],
        s=0,
        k=min(3, len(xyz) - 1),
    )[0]


def spline_length(points, labels):
    """Arc length of a smooth 3-D spline through an ordered landmark chain."""
    xyz = np.array([points[label] for label in labels], dtype=float)

    if len(xyz) < 2:
        return 0.0

    tck = _fit_spline(xyz)

    def speed(t):
        dx, dy, dz = splev(t, tck, der=1)
        return np.sqrt(dx ** 2 + dy ** 2 + dz ** 2)

    length, _ = quad(speed, 0.0, 1.0)
    return float(length)


def spline_curve(points, labels, n_samples=200):
    """The same spline as spline_length, sampled as an (n, 3) polyline for drawing."""
    xyz = np.array([points[label] for label in labels], dtype=float)
    if len(xyz) < 2:
        return xyz
    tck = _fit_spline(xyz)
    x, y, z = splev(np.linspace(0.0, 1.0, n_samples), tck)
    return np.column_stack([x, y, z])


# =============================================================================
# Planes
# =============================================================================

def fit_plane(plane_points, inferior_reference):
    """
    Fit one flat best-fit SVD plane through the supplied landmarks.

    The normal is oriented toward the inferior reference point (landmark 33).
    Returns (normal, centre).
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

    Positive = toward the outlet/coccyx side. Negative = above the plane.
    """
    normal, centre = fit_plane(
        plane_points,
        inferior_reference,
    )
    return float(np.dot(point - centre, normal))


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


def _to_world(origin, axis1, axis2, uv):
    """Map in-plane 2-D coordinates back to 3-D world coordinates."""
    uv = np.atleast_2d(np.asarray(uv, dtype=float))
    return origin + np.outer(uv[:, 0], axis1) + np.outer(uv[:, 1], axis2)


def pelvic_planes(pelvis_landmarks):
    """
    Named pelvic planes with centre and normal, for measurement and drawing.

    Returns {"inlet": {...}, "midpelvis": {...}, "outlet_reference": {...}}, each
    with "labels", "points", "centre", "normal". The outlet plane is a visual
    reference only.
    """
    inferior = pelvis_landmarks[INFERIOR_REFERENCE_LABEL]
    planes = {}
    for name, labels in [
        ("inlet", INLET_PLANE_LABELS),
        ("midpelvis", MIDPELVIS_PLANE_LABELS),
        ("outlet_reference", OUTLET_REFERENCE_LABELS),
    ]:
        points = [pelvis_landmarks[label] for label in labels]
        normal, centre = fit_plane(points, inferior)
        planes[name] = {
            "labels": labels,
            "points": np.asarray(points, dtype=float),
            "centre": centre,
            "normal": normal,
        }
    return planes


# =============================================================================
# Leading point and progression
# =============================================================================

def leading_point(head_points, inlet_plane_points, inferior_reference):
    """
    Most descended fetal-head point relative to the inlet plane.

    head_points: world coordinates of the cleaned fetal-head labels 10-15.
    """
    normal, centre = fit_plane(
        inlet_plane_points,
        inferior_reference,
    )
    signed = (head_points - centre) @ normal
    return head_points[np.argmax(signed)]


# =============================================================================
# Fetal-head orientation
# =============================================================================

def _occiput_position(angle):
    if -22.5 <= angle < 22.5:
        return "OA"
    if 22.5 <= angle < 67.5:
        return "ROA"
    if 67.5 <= angle < 112.5:
        return "ROT"
    if 112.5 <= angle < 157.5:
        return "ROP"
    if angle >= 157.5 or angle < -157.5:
        return "OP"
    if -157.5 <= angle < -112.5:
        return "LOP"
    if -112.5 <= angle < -67.5:
        return "LOT"
    if -67.5 <= angle < -22.5:
        return "LOA"
    return "Unknown"


def occiput_rotation_geometry(
    head_landmarks,
    pelvis_landmarks,
    inlet_plane_points,
    inferior_reference,
):
    """
    Signed fetal occiput rotation within the pelvic inlet plane.

    0 degrees = OA. Positive angles follow the ROA/ROT/ROP convention.

    Returns dict: angle, position, plane_centre, superior_normal,
    occiput_axis (unit, in-plane, frontal 16 -> occipital 17) and
    pelvic_ap (unit, in-plane, promontory 20 -> pubic 14); the two axes are
    None when either has zero length (angle NaN, position "Unknown").
    """
    frontal = head_landmarks[16]
    occipital = head_landmarks[17]

    inferior_normal, plane_centre = fit_plane(
        inlet_plane_points,
        inferior_reference,
    )
    superior_normal = -inferior_normal

    result = {
        "angle": np.nan,
        "position": "Unknown",
        "plane_centre": plane_centre,
        "superior_normal": superior_normal,
        "occiput_axis": None,
        "pelvic_ap": None,
    }

    # Frontal -> occiput direction.
    occiput_axis = occipital - frontal
    occiput_axis -= np.dot(occiput_axis, superior_normal) * superior_normal

    # Posterior -> anterior pelvic AP direction: promontory 20 -> pubic 14.
    pelvic_ap = pelvis_landmarks[14] - pelvis_landmarks[20]
    pelvic_ap -= np.dot(pelvic_ap, superior_normal) * superior_normal

    if np.linalg.norm(occiput_axis) < 1e-12:
        return result

    if np.linalg.norm(pelvic_ap) < 1e-12:
        return result

    occiput_axis /= np.linalg.norm(occiput_axis)
    pelvic_ap /= np.linalg.norm(pelvic_ap)

    cross = np.cross(pelvic_ap, occiput_axis)
    sine = np.dot(cross, superior_normal)
    cosine = np.dot(pelvic_ap, occiput_axis)

    angle = float(-np.degrees(np.arctan2(sine, cosine)))
    angle = ((angle + 180.0) % 360.0) - 180.0

    result.update({
        "angle": angle,
        "position": _occiput_position(angle),
        "occiput_axis": occiput_axis,
        "pelvic_ap": pelvic_ap,
    })
    return result


def occiput_rotation(head_landmarks, pelvis_landmarks, inlet_plane_points, inferior_reference):
    """(angle in degrees, position code). NaN / "Unknown" for zero-length axes."""
    g = occiput_rotation_geometry(head_landmarks, pelvis_landmarks, inlet_plane_points, inferior_reference)
    return g["angle"], g["position"]


# =============================================================================
# Presenting fetal-head cross-section at the inlet
# =============================================================================

def largest_planar_diameter_geometry(points, normal):
    """
    Largest distance across a set of points lying on a plane.

    Returns dict: value, endpoints ((2, 3) world points, or None).
    """
    if len(points) < 2:
        return {"value": np.nan, "endpoints": None}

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
        return {"value": np.nan, "endpoints": None}

    distances = pdist(candidates)
    best = int(np.argmax(distances))
    i, j = np.triu_indices(len(candidates), k=1)
    endpoints = _to_world(origin, axis1, axis2, candidates[[i[best], j[best]]])
    return {"value": float(distances.max()), "endpoints": endpoints}


def largest_planar_diameter(points, normal):
    """Largest distance across a set of points lying on a plane."""
    return largest_planar_diameter_geometry(points, normal)["value"]


def polygon_area(points):
    """Shoelace area of an ordered 2-D polygon in mm^2."""
    x, y = points[:, 0], points[:, 1]
    return 0.5 * abs(np.sum(x * np.roll(y, -1) - y * np.roll(x, -1)))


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


def presenting_diameters_geometry(
    head_points,
    inlet_plane_points,
    inferior_reference,
    pelvis_landmarks,
    tolerance_mm=PRESENTING_PLANE_TOLERANCE_MM,
):
    """
    Largest and centred AP/transverse diameters of the fetal-head cross-section
    at the inlet plane.

    Returns dict:
        max, ap, transverse            values (NaN when undefined: the head does
                                       not intersect the inlet plane)
        max_endpoints, ap_endpoints,
        transverse_endpoints           (2, 3) world points or None
        contour                        (n, 3) world convex-hull contour or None
        centre                         world area centroid of the section or None
        plane_centre, normal           the inlet plane
    """
    normal, plane_centre = fit_plane(inlet_plane_points, inferior_reference)
    result = {
        "max": np.nan, "ap": np.nan, "transverse": np.nan,
        "max_endpoints": None, "ap_endpoints": None, "transverse_endpoints": None,
        "contour": None, "centre": None,
        "plane_centre": plane_centre, "normal": normal,
    }
    signed = (head_points - plane_centre) @ normal

    # No true intersection between the fetal head and inlet plane.
    if signed.min() > 0.0 or signed.max() < 0.0:
        return result

    # Project nearby head points exactly onto the inlet plane.
    near_plane = np.abs(signed) <= tolerance_mm
    if near_plane.sum() < 3:
        return result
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
        return result

    # Area centroid of the cross-section.
    x, y = contour[:, 0], contour[:, 1]
    x2, y2 = np.roll(x, -1), np.roll(y, -1)
    cross = x * y2 - x2 * y
    area2 = cross.sum()
    if abs(area2) < 1e-12:
        return result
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
        return result
    ap_3d /= np.linalg.norm(ap_3d)
    tr_3d /= np.linalg.norm(tr_3d)
    ap_dir = np.array([ap_3d @ axis1, ap_3d @ axis2])
    tr_dir = np.array([tr_3d @ axis1, tr_3d @ axis2])

    # Measure the centred chord in a chosen direction.
    def chord(direction):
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
        if len(t_values) < 2:
            return np.nan, None
        t_min, t_max = min(t_values), max(t_values)
        ends = _to_world(origin, axis1, axis2, [centre + t_min * direction, centre + t_max * direction])
        return float(t_max - t_min), ends

    largest = largest_planar_diameter_geometry(projected, normal)
    ap, ap_ends = chord(ap_dir)
    transverse, tr_ends = chord(tr_dir)

    result.update({
        "max": largest["value"], "ap": ap, "transverse": transverse,
        "max_endpoints": largest["endpoints"], "ap_endpoints": ap_ends, "transverse_endpoints": tr_ends,
        "contour": _to_world(origin, axis1, axis2, contour),
        "centre": _to_world(origin, axis1, axis2, centre)[0],
    })
    return result


def presenting_diameters(head_points, inlet_plane_points, inferior_reference, pelvis_landmarks,
                         tolerance_mm=PRESENTING_PLANE_TOLERANCE_MM):
    """(largest, AP, transverse) presenting diameters; NaN when undefined."""
    g = presenting_diameters_geometry(head_points, inlet_plane_points, inferior_reference,
                                      pelvis_landmarks, tolerance_mm)
    return g["max"], g["ap"], g["transverse"]


def presenting_head_area_geometry(
    head_points,
    inlet_plane_points,
    inferior_reference,
    tolerance_mm=PRESENTING_PLANE_TOLERANCE_MM,
):
    """
    Area of the fetal-head cross-section at the inlet plane in mm^2.

    Returns dict: value (NaN if undefined), contour ((n, 3) world or None).
    """
    normal, centre = fit_plane(inlet_plane_points, inferior_reference)
    undefined = {"value": np.nan, "contour": None}
    signed = (head_points - centre) @ normal

    # No true intersection between the fetal head and inlet plane.
    if signed.min() > 0.0 or signed.max() < 0.0:
        return undefined

    near_plane = np.abs(signed) <= tolerance_mm
    if near_plane.sum() < 3:
        return undefined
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
        return undefined
    return {"value": polygon_area(contour), "contour": _to_world(centre, axis1, axis2, contour)}


def presenting_head_area(head_points, inlet_plane_points, inferior_reference,
                         tolerance_mm=PRESENTING_PLANE_TOLERANCE_MM):
    """Area of the fetal-head cross-section at the inlet plane in mm^2 (NaN if undefined)."""
    return presenting_head_area_geometry(head_points, inlet_plane_points, inferior_reference, tolerance_mm)["value"]


# =============================================================================
# Pelvic inlet area
# =============================================================================

def pelvic_inlet_area_geometry(pelvis_landmarks, n_samples=300):
    """
    Area enclosed by the projected PIC circumference spline in mm^2.

    Returns dict: value, contour ((n_samples, 3) world points on the inlet plane),
    plane_centre, normal.
    """
    plane = [
        pelvis_landmarks[18], pelvis_landmarks[14],
        pelvis_landmarks[19], pelvis_landmarks[20],
    ]
    normal, centre = fit_plane(plane, pelvis_landmarks[33])
    axis1, axis2 = plane_basis(normal)

    # Project the existing inlet-circumference landmarks onto the PIC plane.
    xyz = np.array([pelvis_landmarks[label] for label in INLET_AREA_LABELS], dtype=float)
    xyz = xyz - np.outer((xyz - centre) @ normal, normal)
    uv = np.column_stack([(xyz - centre) @ axis1, (xyz - centre) @ axis2])

    # Fit the same closed smooth contour and calculate its enclosed area.
    tck, _ = splprep([uv[:, 0], uv[:, 1]], s=0, per=True)
    u = np.linspace(0.0, 1.0, n_samples, endpoint=False)
    x, y = splev(u, tck)
    contour_2d = np.column_stack([x, y])
    return {
        "value": polygon_area(contour_2d),
        "contour": _to_world(centre, axis1, axis2, contour_2d),
        "plane_centre": centre,
        "normal": normal,
    }


def pelvic_inlet_area(pelvis_landmarks):
    """Area enclosed by the projected PIC circumference spline in mm^2."""
    return pelvic_inlet_area_geometry(pelvis_landmarks)["value"]


# =============================================================================
# Fetal head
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
