"""
Stage 3 — Fetal head reorientation.

Aligns each subject's fetal head to the template's orientation using rigid
registration of anatomical landmarks, then masks the reoriented T2 ready for
registration.

Landmarks are the centroids of the four brain labels plus the two eyes taken
separately. The brain labels alone are not enough: they are all midline or
bilateral structures, so their centroids lie in the mid-sagittal plane and
rotation about the plane normal is unconstrained. The eyes break that symmetry.

Left and right eyes are assigned from the head's own anatomy rather than from
scanner axes, so the assignment cannot flip for a subject lying at an unusual
angle. See assign_eye_sides.

Usage:
    python run_reorientation.py                    # all subjects
    python run_reorientation.py mibirth999901      # one subject

Outputs, per subject, into outputs/step3_reorientation/:
    <id>-head-reoriented-t2.nii.gz         reoriented T2
    <id>-head-reoriented-labels.nii.gz     reoriented labels 10-15
    <id>-head-reoriented-t2-masked.nii.gz  masked T2, input to registration
    <id>-reorientation-transform.npy       4x4, maps reoriented world -> subject world
"""

import argparse
import re
from pathlib import Path

import numpy as np
import nibabel as nib
from scipy import ndimage


# ── Configuration ──────────────────────────────────────────────────────────
ROI_DIR    = Path("outputs_test") / "step2_roi_extraction"
OUTPUT_DIR = Path("outputs_test") / "step3_reorientation"
TEMPLATE   = Path("templates") / "reorientation_template_head_labels.nii.gz"

PARIETAL, FRONTAL, TEMPORAL, OCCIPITAL = 12, 13, 14, 15
BRAIN_LABELS = [PARIETAL, FRONTAL, TEMPORAL, OCCIPITAL]  # kept in label order 12-15
EYE_LABEL    = 11

ERROR_WARN_MM = 5.0     # warn above this mean landmark error
MASK_DILATION = 2       # iterations, so the mask does not clip the outer skull


# ── Landmarks ──────────────────────────────────────────────────────────────
def largest_component(binary):
    components, n = ndimage.label(binary, structure=np.ones((3, 3, 3)))
    if n <= 1:
        return binary
    sizes = ndimage.sum(binary, components, range(1, n + 1))
    return components == (np.argmax(sizes) + 1)


def centroid_world(labels, value, affine):
    """World centroid of the largest component of one label, or None."""
    binary = labels == value
    if not binary.any():
        return None
    voxel = np.array(np.nonzero(largest_component(binary))).mean(axis=1)
    return (affine @ np.append(voxel, 1.0))[:3]


def assign_eye_sides(labels, affine, brain):
    """
    Split the paired eye label into two centroids, ordered consistently.

    The side is decided by projecting each eye onto a 'sideways' axis built
    from the brain labels themselves:

        forward  = frontal - occipital   (15 -> 13)
        up       = parietal - temporal   (14 -> 12)
        sideways = forward x up          (points to the fetal right)

    Because all three come from the subject's own anatomy, they rotate with the
    head, so the ordering is the same no matter how the subject is lying.
    Sorting by a scanner axis instead could flip for a strongly rotated head,
    which Kabsch would then fit as a 180 degree error while reporting a good
    residual.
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

    forward  = brain[FRONTAL]  - brain[OCCIPITAL]   # occipital -> frontal (15 -> 13)
    up       = brain[PARIETAL] - brain[TEMPORAL]    # temporal -> parietal (14 -> 12)
    sideways = np.cross(forward, up)                # points to the fetal right
    # Sorted along "sideways": first = left eye, second = right eye

    centre = np.mean(list(brain.values()), axis=0)
    points.sort(key=lambda p: np.dot(p - centre, sideways))
    return points


def landmark_points(labels, affine):
    """Six ordered landmarks: four brain centroids then the two eyes."""
    brain = {}
    for value in BRAIN_LABELS:
        c = centroid_world(labels, value, affine)
        if c is None:
            raise ValueError(f"Brain label {value} is absent")
        brain[value] = c

    eyes = assign_eye_sides(labels, affine, brain)
    if eyes is None:
        raise ValueError("Eye label absent or did not separate into two components")

    return np.array([brain[v] for v in BRAIN_LABELS] + eyes)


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
    transform[:3, 3]  = source_centre - R @ target_centre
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
    union  = reoriented_labels > 0
    filled = ndimage.binary_fill_holes(union)

    if dilation > 0:
        filled = ndimage.binary_dilation(
            filled, structure=np.ones((3, 3, 3)), iterations=dilation
        )
    return union, filled


# ── Main ───────────────────────────────────────────────────────────────────
def subject_id_from(path):
    match = re.search(r"mibirth\d+", path.name)
    if not match:
        raise ValueError(f"No mibirth subject ID found in: {path.name}")
    return match.group(0)


def find_subjects(roi_dir, wanted=None):
    paths = sorted(roi_dir.glob("*-head-roi-labels.nii.gz"))
    if not wanted:
        return paths

    selected = []
    for subject in wanted:
        matches = [p for p in paths if subject_id_from(p) == subject]
        if not matches:
            raise FileNotFoundError(f"No head ROI found for {subject}")
        selected.extend(matches)
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("subjects", nargs="*", help="Subject IDs, or omit for all")
    parser.add_argument("--skip-existing", action="store_true",
                        help="Skip subjects whose Stage 3 reorientation outputs already exist")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Template defines both the target landmarks and the output grid
    if not TEMPLATE.exists():
        raise FileNotFoundError(
            f"Missing {TEMPLATE}. The reorientation template contains participant data "
            "and is not distributed with the code; see templates/README.md.")
    template_img    = nib.load(str(TEMPLATE))
    template_labels = np.rint(template_img.get_fdata()).astype(np.int16)
    template_points = landmark_points(template_labels, template_img.affine)
    print(f"Template: {TEMPLATE.name}  ({len(template_points)} landmarks)\n")

    for path in find_subjects(ROI_DIR, args.subjects):
        subject_id = subject_id_from(path)

        expected_outputs = [
            OUTPUT_DIR / f"{subject_id}-head-reoriented-t2.nii.gz",
            OUTPUT_DIR / f"{subject_id}-head-reoriented-labels.nii.gz",
            OUTPUT_DIR / f"{subject_id}-head-reoriented-t2-masked.nii.gz",
            OUTPUT_DIR / f"{subject_id}-reorientation-transform.npy",
        ]

        if args.skip_existing and all(p.exists() for p in expected_outputs):
            print(f"{subject_id} - already complete, skipping")
            continue

        print(subject_id)

        labels_img = nib.load(str(path))
        labels     = np.rint(labels_img.get_fdata()).astype(np.int16)
        t2_img     = nib.load(str(ROI_DIR / f"{subject_id}-head-roi-t2.nii.gz"))

        try:
            subject_points = landmark_points(labels, labels_img.affine)
        except ValueError as e:
            print(f"  SKIPPED: {e}\n")
            continue

        # Transform maps template space -> subject space
        transform = kabsch(subject_points, template_points)
        errors    = landmark_error(subject_points, template_points, transform)

        print(f"  landmark error : mean {errors.mean():.2f} mm, "
              f"max {errors.max():.2f} mm")
        if errors.mean() > ERROR_WARN_MM:
            print(f"  WARNING: above {ERROR_WARN_MM} mm, check the segmentation")

        shape  = template_img.shape
        affine = template_img.affine

        reor_t2 = resample(t2_img.get_fdata(), t2_img.affine, transform,
                           shape, affine, order=1)
        reor_labels = np.rint(
            resample(labels, labels_img.affine, transform, shape, affine, order=0)
        ).astype(np.int16)

        union, filled = build_mask(reor_labels)
        masked_t2 = reor_t2 * filled

        nib.save(nib.Nifti1Image(reor_t2.astype(np.float32), affine),
                 str(OUTPUT_DIR / f"{subject_id}-head-reoriented-t2.nii.gz"))
        nib.save(nib.Nifti1Image(reor_labels, affine),
                 str(OUTPUT_DIR / f"{subject_id}-head-reoriented-labels.nii.gz"))
        nib.save(nib.Nifti1Image(masked_t2.astype(np.float32), affine),
                 str(OUTPUT_DIR / f"{subject_id}-head-reoriented-t2-masked.nii.gz"))
        np.save(OUTPUT_DIR / f"{subject_id}-reorientation-transform.npy", transform)

        print(f"  labels kept    : {np.unique(reor_labels)[1:].tolist()}")
        print(f"  mask           : {int(union.sum())} -> {int(filled.sum())} voxels "
              f"(fill + {MASK_DILATION} dilation)\n")

    print(f"Done. Outputs in {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
