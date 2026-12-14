"""
Stage 3 - fetal head reorientation.

Aligns the subject's fetal head to the template's orientation using rigid
(Kabsch) registration of anatomical landmarks, then masks the reoriented T2
ready for registration.

Landmarks are the centroids of the four brain labels (12, 13, 14, 15) plus the
two eyes taken separately. The brain labels alone are not enough: their
centroids lie close to the mid-sagittal plane, so rotation about the plane
normal is poorly constrained. The eyes break that symmetry.

Left and right eyes are assigned from the head's own anatomy rather than from
scanner axes, so the assignment cannot flip for a subject lying at an unusual
angle. See assign_eye_sides.

Inputs (02_roi_extraction/):
    <id>-head-roi-labels.nii.gz, <id>-head-roi-t2.nii.gz
Outputs (03_reorientation/):
    <id>-head-reoriented-t2.nii.gz         reoriented T2
    <id>-head-reoriented-labels.nii.gz     reoriented labels 10-15
    <id>-head-reoriented-t2-masked.nii.gz  masked T2, input to registration
    <id>-reorientation-transform.npy       4x4, maps reoriented world -> subject world

Ported from run_reorientation.py. Processing unchanged; label names corrected
to the authoritative map (the label arithmetic is identical), and a landmark
failure now raises instead of skipping the subject.
"""

from functools import lru_cache

import nibabel as nib
import numpy as np
from scipy import ndimage

from pipeline import config
from pipeline.common import largest_component_centroid_world
from pipeline.paths import SubjectPaths


# Authoritative head label map (see config.HEAD_LABEL_NAMES).
PARIETAL, FRONTAL, TEMPORAL_CEREBELLUM, OCCIPITAL = 12, 13, 14, 15
BRAIN_LABELS = [PARIETAL, FRONTAL, TEMPORAL_CEREBELLUM, OCCIPITAL]   # landmark order: labels 12, 13, 14, 15
EYE_LABEL = 11

ERROR_WARN_MM = 5.0     # warn above this mean landmark error
MASK_DILATION = 2       # iterations, so the mask does not clip the outer skull


# ── Landmarks ──────────────────────────────────────────────────────────────
def assign_eye_sides(labels, affine, brain):
    """
    Split the paired eye label into two centroids, ordered consistently.

    The side is decided by projecting each eye onto a 'sideways' axis built
    from the brain labels themselves:

        forward  = frontal (13)  - occipital (15)                    (15 -> 13)
        up       = parietal (12) - temporal lobe + cerebellum (14)   (14 -> 12)
        sideways = forward x up                                      (points to the fetal right)

    Both vectors lie roughly in the mid-sagittal plane and are close to
    perpendicular, so their cross product points left-right. Because all three
    come from the subject's own anatomy, they rotate with the head, so the
    ordering is the same no matter how the subject is lying. Sorting by a
    scanner axis instead could flip for a strongly rotated head, which Kabsch
    would then fit as a 180 degree error while reporting a good residual.
    """
    binary = labels == EYE_LABEL
    if not binary.any():
        return None

    components, n = ndimage.label(binary, structure=np.ones((3, 3, 3)))
    if n < 2:
        return None

    sizes = ndimage.sum(binary, components, range(1, n + 1))
    two_largest = np.argsort(sizes)[-2:] + 1

    points = []
    for c in two_largest:
        voxel = np.array(np.nonzero(components == c)).mean(axis=1)
        points.append((affine @ np.append(voxel, 1.0))[:3])

    forward = brain[FRONTAL] - brain[OCCIPITAL]               # occipital -> frontal (15 -> 13)
    up = brain[PARIETAL] - brain[TEMPORAL_CEREBELLUM]         # temporal -> parietal (14 -> 12)
    sideways = np.cross(forward, up)                          # points to the fetal right
    # Sorted along "sideways": first = left eye, second = right eye

    centre = np.mean(list(brain.values()), axis=0)
    points.sort(key=lambda p: np.dot(p - centre, sideways))
    return points


def landmark_points(labels, affine):
    """Six ordered landmarks: brain centroids of labels 12-15, then the two eyes."""
    brain = {}
    for value in BRAIN_LABELS:
        c = largest_component_centroid_world(labels, value, affine)
        if c is None:
            raise ValueError(f"Brain label {value} is absent")
        brain[value] = c

    eyes = assign_eye_sides(labels, affine, brain)
    if eyes is None:
        raise ValueError("Eye label absent or did not separate into two components")

    return np.array([brain[v] for v in BRAIN_LABELS] + eyes)


@lru_cache(maxsize=1)
def load_template():
    """Template image and its six landmarks (the target of the rigid fit)."""
    if not config.REORIENTATION_TEMPLATE.exists():
        raise FileNotFoundError(
            f"Missing {config.REORIENTATION_TEMPLATE}. The reorientation template contains participant "
            "data and is not distributed with the code; see resources/templates/README.md.")
    template_img = nib.load(str(config.REORIENTATION_TEMPLATE))
    template_labels = np.rint(template_img.get_fdata()).astype(np.int16)
    return template_img, landmark_points(template_labels, template_img.affine)


# ── Rigid registration ─────────────────────────────────────────────────────
def kabsch(source, target):
    """
    Rigid transform superimposing target onto source, as a 4x4 matrix.

    Returned in the direction target_world -> source_world, which is what
    resampling needs: for each voxel of the output grid, find where to sample
    in the input. Biometry uses this same matrix directly to bring reoriented
    coordinates back to subject space.
    """
    source_centre = source.mean(axis=0)
    target_centre = target.mean(axis=0)

    H = (target - target_centre).T @ (source - source_centre)
    U, _, Vt = np.linalg.svd(H)

    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:           # reflection, flip the smallest axis
        Vt[-1] *= -1
        R = Vt.T @ U.T

    transform = np.eye(4)
    transform[:3, :3] = R
    transform[:3, 3] = source_centre - R @ target_centre
    return transform


def landmark_error(source, target, transform):
    """Per-landmark distance after applying the transform to target."""
    moved = (transform @ np.hstack([target, np.ones((len(target), 1))]).T).T
    return np.linalg.norm(moved[:, :3] - source, axis=1)


# ── Resampling ─────────────────────────────────────────────────────────────
def resample(data, source_affine, transform, target_shape, target_affine, order):
    """
    Pull each output voxel from the input volume.

    target_voxel -> target_world -> transform -> source_world -> source_voxel
    """
    combined = np.linalg.inv(source_affine) @ transform @ target_affine
    return ndimage.affine_transform(
        data, combined[:3, :3], offset=combined[:3, 3],
        output_shape=target_shape, order=order, mode="constant", cval=0,
    )


def build_mask(reoriented_labels, dilation=MASK_DILATION):
    """
    Solid binary head from the reoriented labels.

    The skull label is a shell with gaps where brain labels reach the surface,
    so all head labels are unioned first; fill_holes then closes any fully
    enclosed cavity left over.

    The result is then dilated slightly. Masking with the segmentation exactly
    would shave the outer skull boundary, since the label ends where the
    segmentation decided it ends and nearest-neighbour resampling erodes it a
    little further. A small margin keeps the full skull edge in the masked T2,
    at the cost of a thin rim of surrounding tissue.
    """
    union = reoriented_labels > 0
    filled = ndimage.binary_fill_holes(union)

    if dilation > 0:
        filled = ndimage.binary_dilation(
            filled, structure=np.ones((3, 3, 3)), iterations=dilation
        )
    return union, filled


# ── Run ────────────────────────────────────────────────────────────────────
def run(subject_id, paths=None):
    paths = paths or SubjectPaths(subject_id)
    paths.require(paths.head_roi_labels, paths.head_roi_t2)
    paths.make_stage_dir("reorientation")

    # Template defines both the target landmarks and the output grid
    template_img, template_points = load_template()

    print(subject_id)
    labels_img = nib.load(str(paths.head_roi_labels))
    labels = np.rint(labels_img.get_fdata()).astype(np.int16)
    t2_img = nib.load(str(paths.head_roi_t2))

    # Raises ValueError if a brain label or the eye pair is missing.
    subject_points = landmark_points(labels, labels_img.affine)

    # Transform maps template space -> subject space
    transform = kabsch(subject_points, template_points)
    errors = landmark_error(subject_points, template_points, transform)

    print(f"  landmark error : mean {errors.mean():.2f} mm, "
          f"max {errors.max():.2f} mm")
    if errors.mean() > ERROR_WARN_MM:
        print(f"  WARNING: above {ERROR_WARN_MM} mm, check the segmentation")

    shape = template_img.shape
    affine = template_img.affine

    reor_t2 = resample(t2_img.get_fdata(), t2_img.affine, transform,
                       shape, affine, order=1)
    reor_labels = np.rint(
        resample(labels, labels_img.affine, transform, shape, affine, order=0)
    ).astype(np.int16)

    union, filled = build_mask(reor_labels)
    masked_t2 = reor_t2 * filled

    nib.save(nib.Nifti1Image(reor_t2.astype(np.float32), affine), str(paths.head_reoriented_t2))
    nib.save(nib.Nifti1Image(reor_labels, affine), str(paths.head_reoriented_labels))
    nib.save(nib.Nifti1Image(masked_t2.astype(np.float32), affine), str(paths.head_reoriented_t2_masked))
    np.save(paths.reorientation_transform, transform)

    print(f"  labels kept    : {np.unique(reor_labels)[1:].tolist()}")
    print(f"  mask           : {int(union.sum())} -> {int(filled.sum())} voxels "
          f"(fill + {MASK_DILATION} dilation)\n")
