"""
Stage 3 - multi-atlas pelvis landmark propagation and anatomical refinement.
Summary
-------
Five pelvis atlases are registered to each target pelvis ROI with VoxelMorph.
Landmarks are propagated, selectively snapped to anatomy, fused by median, then
the sacrococcygeal landmarks are refined. Final landmarks are also rasterised
onto the original input image grid for downstream biometric measurements.
Inputs
------
outputs/step1_segmentation/
    <id>-seg-15label-orig.nii.gz
outputs/step2_roi_extraction/
    <id>-pelvis-roi-t2.nii.gz
    <id>-pelvis-roi-labels.nii.gz
templates/pelvis_atlases/
    Five pelvis bone + landmark atlases (atlas01-atlas05;
    not distributed, see templates/README.md).
network_weights/
    voxelmorph_pelvis_mia_surface_best.pt
Outputs
-------
<id>-pelvis-roi-t2.nii.gz
<id>-pelvis-roi-bones-landmarks.nii.gz
<id>-pelvis-landmarks-original.nii.gz
<id>-pelvis-qc-landmarks.csv
<id>-pelvis-qc-landmarks-per-atlas.csv
<id>-pelvis-qc-registration.csv
"""
import argparse
import csv
import os
import re
import shutil
from pathlib import Path
import nibabel as nib
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
os.environ["NEURITE_BACKEND"] = "pytorch"
os.environ["VXM_BACKEND"] = "pytorch"
import torch
import voxelmorph


# =============================================================================
# Configuration
# =============================================================================
SEG_DIR = Path("outputs_test/step1_segmentation")
ROI_DIR = Path("outputs_test/step2_roi_extraction")
OUTPUT_DIR = Path("outputs_test/step3_pelvis_landmark_propagation")
TEMPLATE_DIR = Path("templates/pelvis_atlases")
MODEL_PATH = Path("network_weights/voxelmorph_pelvis_mia_surface_best.pt")
TEMPLATES = {
    "atlas01": (
        "atlas01_pelvis_labels.nii.gz",
        "atlas01_pelvis_landmarks.nii.gz",
    ),
    "atlas02": (
        "atlas02_pelvis_labels.nii.gz",
        "atlas02_pelvis_landmarks.nii.gz",
    ),
    "atlas03": (
        "atlas03_pelvis_labels.nii.gz",
        "atlas03_pelvis_landmarks.nii.gz",
    ),
    "atlas04": (
        "atlas04_pelvis_labels.nii.gz",
        "atlas04_pelvis_landmarks.nii.gz",
    ),
    "atlas05": (
        "atlas05_pelvis_labels.nii.gz",
        "atlas05_pelvis_landmarks.nii.gz",
    ),
}
BONES = list(range(1, 10))
LANDMARKS = [x for x in range(10, 43) if x != 40]
LANDMARK_DIAMETER_MM = 12.0
LR_AXIS = 0
SACRAL_LINE_LABELS = [20, 31, 32, 17, 41, 42, 33]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =============================================================================
# Anatomical snapping rules
# =============================================================================
# No snapping is applied to: 12, 13, 14, 21, 22, 29, 30.
#
# "on"    -> nearest point on one bone surface
# "two"   -> midpoint between nearest points on two bone surfaces
# "three" -> mean of nearest points on three bone surfaces
SNAP_RULES = {
    10: ("on", 7), 11: ("on", 4),
    15: ("on", 4), 16: ("on", 7),
    17: ("on", 1), 18: ("on", 3), 19: ("on", 6), 20: ("on", 9),
    23: ("two", 3, 1), 24: ("two", 6, 1),
    25: ("two", 5, 3), 26: ("two", 8, 6),
    27: ("on", 5), 28: ("on", 8),
    31: ("on", 1), 32: ("on", 1), 33: ("on", 2),
    34: ("three", 6, 7, 8), 35: ("three", 3, 4, 5),
    36: ("two", 8, 7), 37: ("two", 5, 4),
    38: ("two", 6, 7), 39: ("two", 3, 4),
    41: ("two", 1, 2), 42: ("on", 2),
}


# =============================================================================
# Loading
# =============================================================================


def subject_id(path):
    """Extract mibirth###### from a filename."""
    match = re.search(r"mibirth\d+", path.name)
    if not match:
        raise ValueError(f"No subject ID found in {path.name}")
    return match.group(0)


def load_labels(path):
    """Load a label NIfTI and return image + int16 label array."""
    img = nib.load(str(path))
    labels = np.rint(img.get_fdata()).astype(np.int16)
    return img, labels


def onehot(labels):
    """Convert pelvis labels 1-9 to a 9-channel float32 one-hot array."""
    return np.stack([(labels == bone).astype(np.float32) for bone in BONES])


def load_model():
    """Load the trained pelvis VoxelMorph model."""
    model = voxelmorph.nn.models.VxmPairwise(
        ndim=3,
        source_channels=9,
        target_channels=9,
        nb_features=[16, 32, 32, 32, 32, 16, 16],
        integration_steps=7,
        device=str(DEVICE),
    ).to(DEVICE)
    model.load_state_dict(torch.load(str(MODEL_PATH), map_location=DEVICE))
    model.eval()
    return model


# =============================================================================
# Surface snapping
# =============================================================================


def surface_trees(labels, affine):
    """Build a world-coordinate KD-tree for each pelvis bone surface."""
    trees = {}
    for bone in BONES:
        mask = labels == bone
        surface = mask & ~ndimage.binary_erosion(mask)
        voxels = np.argwhere(surface)
        if len(voxels) == 0:
            raise ValueError(f"Bone {bone} has no surface")
        world = nib.affines.apply_affine(affine, voxels)
        trees[bone] = cKDTree(world)
    return trees


def nearest(point, tree):
    """Nearest surface point in world coordinates."""
    return tree.data[tree.query(point)[1]]


def constrain(label, point, trees):
    """Apply the configured anatomical rule to one landmark."""
    rule = SNAP_RULES.get(label)
    if rule is None:
        return np.asarray(point).copy()
    if rule[0] == "on":
        return nearest(point, trees[rule[1]])
    if rule[0] == "two":
        a = nearest(point, trees[rule[1]])
        b = nearest(point, trees[rule[2]])
        return (a + b) / 2.0
    if rule[0] == "three":
        a = nearest(point, trees[rule[1]])
        b = nearest(point, trees[rule[2]])
        c = nearest(point, trees[rule[3]])
        return (a + b + c) / 3.0
    raise ValueError(f"Unknown snap rule for landmark {label}: {rule}")


# =============================================================================
# Sacrococcygeal refinement
# =============================================================================


def sacral_slice_centres(labels, affine, inferior_only=True):
    """
    Compute the LR centre of sacrum label 1 on each SI slice.
    The 5th and 95th LR percentiles are used instead of absolute extremes to
    reduce sensitivity to small segmentation spurs.
    """
    voxels = np.argwhere(labels == 1)
    if len(voxels) == 0:
        raise ValueError("Sacrum label 1 is empty")
    si_min = voxels[:, 0].min()
    si_max = voxels[:, 0].max()
    inferior_start = si_min + 0.5 * (si_max - si_min)
    centres = []
    for si in np.unique(voxels[:, 0]):
        if inferior_only and si < inferior_start:
            continue
        slab = voxels[voxels[:, 0] == si]
        if len(slab) < 3:
            continue
        world = nib.affines.apply_affine(affine, slab)
        left, right = np.percentile(world[:, LR_AXIS], [5, 95])
        centres.append((float(si), float((left + right) / 2.0)))
    return np.asarray(centres)


def sacral_midline_model(labels, affine):
    """Fit world LR versus ROI SI using the inferior half of the sacrum."""
    centres = sacral_slice_centres(labels, affine, inferior_only=True)
    # Fallback to the full sacrum if the inferior half has too few usable slices.
    if len(centres) < 3:
        centres = sacral_slice_centres(labels, affine, inferior_only=False)
    if len(centres) < 2:
        raise ValueError("Not enough sacral slices to estimate LR midline")
    slope, intercept = np.polyfit(centres[:, 0], centres[:, 1], 1)
    return float(slope), float(intercept), centres


def centre_landmark41(points, labels, affine):
    """Keep landmark 41 SI/AP and replace only its LR using the sacral midline."""
    slope, intercept, centres = sacral_midline_model(labels, affine)
    voxel41 = nib.affines.apply_affine(np.linalg.inv(affine), points[41])
    points[41] = points[41].copy()
    points[41][LR_AXIS] = slope * voxel41[0] + intercept
    return slope, centres


def space_sacrococcygeal(points, trees):
    """
    Space 32 and 17 between 31 and 41.
    Place 42 halfway between 41 and 33.
    Then snap the moved landmarks back to their anatomy.
    """
    a, b = points[31].copy(), points[41].copy()
    #points[32] = constrain(32, a + (b - a) / 3.0, trees)
    #points[17] = constrain(17, a + 2.0 * (b - a) / 3.0, trees)
    points[32] = constrain(32, a + 0.4 * (b - a), trees)
    points[17] = constrain(17, a + 0.74 * (b - a), trees)
    a, b = points[41].copy(), points[33].copy()
    points[42] = constrain(42, (a + b) / 2.0, trees)


def correct_sacral_lr(points):
    """
    Fit the usual 3-D SVD line using all 7 sacrococcygeal landmarks.
    The line is forced through corrected landmark 41. Only LR is replaced;
    SI and AP are preserved.
    """
    anchor = points[41].copy()
    offsets = np.array([
        points[label] - anchor
        for label in SACRAL_LINE_LABELS
        if label != 41
    ])
    direction = np.linalg.svd(offsets, full_matrices=False)[2][0]
    for label in SACRAL_LINE_LABELS:
        t = np.dot(points[label] - anchor, direction)
        on_line = anchor + t * direction
        points[label] = points[label].copy()
        points[label][LR_AXIS] = on_line[LR_AXIS]


# =============================================================================
# Registration and landmark propagation
# =============================================================================


def centroid(mask):
    """Soft centroid of a warped landmark mask in voxel coordinates."""
    array = mask.detach().cpu().numpy()
    total = array.sum()
    if total < 1e-6:
        return None
    grid = np.indices(array.shape)
    return np.array([
        (grid[axis] * array).sum() / total
        for axis in range(3)
    ])


def mean_surface_distance(warped_bones, fixed_bones, spacing):
    """Mean symmetric surface distance across all 9 bones in mm."""
    warped = warped_bones[0].detach().cpu().numpy()
    fixed = fixed_bones[0].detach().cpu().numpy()
    distances = []
    for bone in range(len(BONES)):
        warped_mask = warped[bone] > 0.5
        fixed_mask = fixed[bone] > 0.5
        structure = np.ones((3, 3, 3), dtype=bool)
        warped_surface = warped_mask & ~ndimage.binary_erosion(warped_mask, structure=structure)
        fixed_surface = fixed_mask & ~ndimage.binary_erosion(fixed_mask, structure=structure)
        if not warped_surface.any() or not fixed_surface.any():
            continue
        fixed_distance = ndimage.distance_transform_edt(~fixed_surface, sampling=spacing)
        warped_distance = ndimage.distance_transform_edt(~warped_surface, sampling=spacing)
        forward = fixed_distance[warped_surface].mean()
        backward = warped_distance[fixed_surface].mean()
        distances.append(0.5 * (forward + backward))
    return float(np.mean(distances)) if distances else np.nan


def folded_voxels_percent(flow):
    """Percentage of voxels with non-positive deformation Jacobian determinant."""
    flow = flow[0].detach().cpu().numpy()
    grads = [np.gradient(flow[i], axis=(0, 1, 2)) for i in range(3)]
    jacobian = np.zeros(flow.shape[1:] + (3, 3), dtype=np.float32)
    for i in range(3):
        for j in range(3):
            jacobian[..., i, j] = grads[i][j] + (1.0 if i == j else 0.0)
    determinant = np.linalg.det(jacobian)
    return float(100.0 * (determinant <= 0).mean())


def propagate(model, atlas_bones, atlas_landmarks, target_bones, target_affine):
    """Register one atlas and propagate all landmarks into the target."""
    moving = torch.from_numpy(onehot(atlas_bones)).unsqueeze(0).to(DEVICE)
    fixed = torch.from_numpy(onehot(target_bones)).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        flow, warped_bones = model(moving, fixed, return_warped_source=True)
        points = {}
        for label in LANDMARKS:
            mask = (atlas_landmarks == label).astype(np.float32)
            mask = torch.from_numpy(mask)[None, None].to(DEVICE)
            warped = model.spatial_transformer(mask, flow)[0, 0]
            voxel = centroid(warped)
            if voxel is None:
                raise RuntimeError(f"Landmark {label} disappeared")
            points[label] = nib.affines.apply_affine(target_affine, voxel)
        dims = (2, 3, 4)
        intersection = (warped_bones * fixed).sum(dim=dims)
        union = warped_bones.sum(dim=dims) + fixed.sum(dim=dims)
        dice = ((2 * intersection + 1e-5) / (union + 1e-5)).mean().item()
        spacing = nib.affines.voxel_sizes(target_affine)
        surface_distance = mean_surface_distance(warped_bones, fixed, spacing)
        folded_pct = folded_voxels_percent(flow)
    return points, dice, surface_distance, folded_pct


# =============================================================================
# QC
# =============================================================================


def calculate_spread(raw):
    """
    Measure disagreement between the 5 raw atlas predictions.
    RMS = typical distance from the mean prediction.
    Max = largest distance from the mean prediction.
    """
    spread = {}
    for label, values in raw.items():
        points = np.asarray(values)
        distances = np.linalg.norm(points - points.mean(axis=0), axis=1)
        spread[label] = {
            "rms": float(np.sqrt((distances ** 2).mean())),
            "max": float(distances.max()),
        }
    return spread


# =============================================================================
# Landmark rasterisation
# =============================================================================


def add_sphere(volume, centre_world, affine, label):
    """Draw one labelled 12 mm landmark sphere into a volume."""
    radius = LANDMARK_DIAMETER_MM / 2.0
    centre_voxel = nib.affines.apply_affine(np.linalg.inv(affine), centre_world)
    radius_voxel = np.ceil(radius / nib.affines.voxel_sizes(affine)).astype(int)
    lo = np.maximum(np.floor(centre_voxel).astype(int) - radius_voxel, 0)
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


# =============================================================================
# CSV outputs
# =============================================================================


def save_landmark_qc_csv(path, points, spread, roi_affine, original_affine):
    """Save final landmarks in original space plus pelvis ROI voxel coordinates."""
    fields = [
        "label",
        "original_world_x_mm", "original_world_y_mm", "original_world_z_mm",
        "original_i", "original_j", "original_k",
        "pelvis_roi_128_i", "pelvis_roi_128_j", "pelvis_roi_128_k",
        "spread_rms_mm", "spread_max_mm",
    ]
    inv_original = np.linalg.inv(original_affine)
    inv_roi = np.linalg.inv(roi_affine)
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for label in LANDMARKS:
            world = points[label]
            original = nib.affines.apply_affine(inv_original, world)
            roi = nib.affines.apply_affine(inv_roi, world)
            writer.writerow({
                "label": label,
                "original_world_x_mm": world[0],
                "original_world_y_mm": world[1],
                "original_world_z_mm": world[2],
                "original_i": original[0],
                "original_j": original[1],
                "original_k": original[2],
                "pelvis_roi_128_i": roi[0],
                "pelvis_roi_128_j": roi[1],
                "pelvis_roi_128_k": roi[2],
                "spread_rms_mm": spread[label]["rms"],
                "spread_max_mm": spread[label]["max"],
            })


def save_per_atlas_qc_csv(path, raw_by_atlas, roi_affine):
    """Save every raw atlas prediction before fusion/refinement."""
    fields = [
        "atlas", "label",
        "original_world_x_mm", "original_world_y_mm", "original_world_z_mm",
        "pelvis_roi_128_i", "pelvis_roi_128_j", "pelvis_roi_128_k",
    ]
    inv_roi = np.linalg.inv(roi_affine)
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for atlas_id, points in raw_by_atlas.items():
            for label in LANDMARKS:
                world = points[label]
                roi = nib.affines.apply_affine(inv_roi, world)
                writer.writerow({
                    "atlas": atlas_id,
                    "label": label,
                    "original_world_x_mm": world[0],
                    "original_world_y_mm": world[1],
                    "original_world_z_mm": world[2],
                    "pelvis_roi_128_i": roi[0],
                    "pelvis_roi_128_j": roi[1],
                    "pelvis_roi_128_k": roi[2],
                })


def save_registration_qc_csv(path, qc):
    """Save registration QC metrics for each atlas."""
    fields = [
        "atlas", "mean_dice", "mean_surface_distance_mm", "folded_voxels_pct",
    ]
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(qc)


# =============================================================================
# NIfTI outputs
# =============================================================================


def save_original_landmarks(subject, points):
    """Save landmark spheres only, on the original input image grid."""
    reference_path = SEG_DIR / f"{subject}-seg-15label-orig.nii.gz"
    if not reference_path.exists():
        raise FileNotFoundError(
            f"Missing original-space reference: {reference_path}"
        )
    reference = nib.load(str(reference_path))
    output = np.zeros(reference.shape[:3], dtype=np.int16)
    for label in LANDMARKS:
        add_sphere(output, points[label], reference.affine, label)
    header = reference.header.copy()
    header.set_data_dtype(np.int16)
    path = OUTPUT_DIR / f"{subject}-pelvis-landmarks-original.nii.gz"
    nib.save(nib.Nifti1Image(output, reference.affine, header), str(path))
    return reference.affine


def save_roi_landmarks(subject, target_img, target_labels, points):
    """Save pelvis bones plus final landmarks in pelvis ROI space."""
    output = target_labels.copy()
    for label in LANDMARKS:
        add_sphere(output, points[label], target_img.affine, label)
    header = target_img.header.copy()
    header.set_data_dtype(np.int16)
    name = (
        f"{subject}-pelvis-roi-bones-landmarks"
        ".nii.gz"
    )
    nib.save(
        nib.Nifti1Image(output, target_img.affine, header),
        str(OUTPUT_DIR / name),
    )


# =============================================================================
# Atlas loading
# =============================================================================


def load_templates():
    """Load and validate all five pelvis atlases."""
    templates = {}
    for atlas_id, (bone_name, landmark_name) in TEMPLATES.items():
        bone_path = TEMPLATE_DIR / bone_name
        landmark_path = TEMPLATE_DIR / landmark_name
        if not bone_path.exists() or not landmark_path.exists():
            raise FileNotFoundError(
                f"Missing pelvis atlas {atlas_id} in {TEMPLATE_DIR}. The atlases contain "
                "participant data and are not distributed with the code; see templates/README.md.")
        bone_img, bones = load_labels(bone_path)
        landmark_img, landmarks = load_labels(landmark_path)
        if bones.shape != landmarks.shape:
            raise ValueError(f"{atlas_id}: bone and landmark shapes do not match")
        if not np.allclose(bone_img.affine, landmark_img.affine):
            raise ValueError(f"{atlas_id}: bone and landmark affines do not match")
        templates[atlas_id] = {
            "bones": bones,
            "landmarks": landmarks,
        }
    return templates


# =============================================================================
# Process one subject
# =============================================================================


def process(target_path, model, templates, skip_existing=False):
    subject = subject_id(target_path)
    print(subject)
    outputs = [
        OUTPUT_DIR / f"{subject}-pelvis-roi-t2.nii.gz",
        OUTPUT_DIR / f"{subject}-pelvis-roi-bones-landmarks.nii.gz",
        OUTPUT_DIR / f"{subject}-pelvis-landmarks-original.nii.gz",
        OUTPUT_DIR / f"{subject}-pelvis-qc-landmarks.csv",
        OUTPUT_DIR / f"{subject}-pelvis-qc-landmarks-per-atlas.csv",
        OUTPUT_DIR / f"{subject}-pelvis-qc-registration.csv",
    ]
    if skip_existing and all(path.exists() for path in outputs):
        print("  skipped: outputs already exist\n")
        return False
    target_img, target_labels = load_labels(target_path)
    trees = surface_trees(target_labels, target_img.affine)
    raw = {label: [] for label in LANDMARKS}
    corrected = {label: [] for label in LANDMARKS}
    raw_by_atlas = {}
    registration_qc = []
    # ----- 1. Register each atlas and propagate its landmarks -----
    for atlas_id, atlas in templates.items():
        points, dice, surface_distance, folded_pct = propagate(
            model,
            atlas["bones"],
            atlas["landmarks"],
            target_labels,
            target_img.affine,
        )
        raw_by_atlas[atlas_id] = points
        for label in LANDMARKS:
            raw[label].append(points[label])
            corrected[label].append(constrain(label, points[label], trees))
        registration_qc.append({
            "atlas": atlas_id,
            "mean_dice": dice,
            "mean_surface_distance_mm": surface_distance,
            "folded_voxels_pct": folded_pct,
        })
        print(f"  {atlas_id} -> Dice {dice:.4f}")
    # ----- 2. Inter-atlas QC -----
    spread = calculate_spread(raw)
    median_spread = np.median([spread[label]["rms"] for label in LANDMARKS])
    worst = max(spread, key=lambda label: spread[label]["rms"])
    print(
        f"  spread: median {median_spread:.2f} mm, "
        f"worst label {worst} at {spread[worst]['rms']:.2f} mm"
    )
    # ----- 3. Median fusion + final snapping -----
    final = {}
    for label in LANDMARKS:
        median_point = np.median(corrected[label], axis=0)
        final[label] = constrain(label, median_point, trees)
    # ----- 4. Sacrococcygeal refinement -----
    before_41 = final[41].copy()
    midline_slope, midline_points = centre_landmark41(
        final,
        target_labels,
        target_img.affine,
    )
    space_sacrococcygeal(final, trees)
    before_lr = {
        label: final[label].copy()
        for label in SACRAL_LINE_LABELS
    }
    correct_sacral_lr(final)
    # ----- 5. Console QC for sacral corrections -----
    inv_roi = np.linalg.inv(target_img.affine)
    before_41_voxel = nib.affines.apply_affine(inv_roi, before_41)
    after_41_voxel = nib.affines.apply_affine(inv_roi, final[41])
    print(
        "  landmark 41 sacral midline: "
        f"ROI {np.round(before_41_voxel, 2)} -> "
        f"{np.round(after_41_voxel, 2)}; "
        f"slices={len(midline_points)}, slope={midline_slope:.4f}"
    )
    for label in SACRAL_LINE_LABELS:
        before = nib.affines.apply_affine(inv_roi, before_lr[label])
        after = nib.affines.apply_affine(inv_roi, final[label])
        print(
            f"  sacral {label}: "
            f"before LR {np.round(before, 2)} -> "
            f"final {np.round(after, 2)}"
        )
    # ----- 6. Save NIfTI outputs -----
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    t2_path = ROI_DIR / f"{subject}-pelvis-roi-t2.nii.gz"
    shutil.copy2(t2_path, OUTPUT_DIR / t2_path.name)
    save_roi_landmarks(subject, target_img, target_labels, final)
    original_affine = save_original_landmarks(subject, final)
    # ----- 7. Save QC CSV outputs -----
    save_landmark_qc_csv(
        OUTPUT_DIR / f"{subject}-pelvis-qc-landmarks.csv",
        final,
        spread,
        target_img.affine,
        original_affine,
    )
    save_per_atlas_qc_csv(
        OUTPUT_DIR / f"{subject}-pelvis-qc-landmarks-per-atlas.csv",
        raw_by_atlas,
        target_img.affine,
    )
    save_registration_qc_csv(
        OUTPUT_DIR / f"{subject}-pelvis-qc-registration.csv",
        registration_qc,
    )
    print("  saved\n")
    return True


# =============================================================================
# Main
# =============================================================================


def find_targets(wanted=None):
    """Find pelvis ROI segmentations, optionally restricted to subject IDs."""
    targets = sorted(ROI_DIR.glob("*-pelvis-roi-labels.nii.gz"))
    if wanted:
        targets = [
            path for path in targets
            if subject_id(path) in wanted
        ]
    return targets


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
        help="Skip a subject when all six Stage-3 outputs already exist.",
    )
    args = parser.parse_args()
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
    templates = load_templates()
    model = load_model()
    targets = find_targets(args.subjects)
    if not targets:
        raise FileNotFoundError(
            f"No pelvis ROI segmentations found in {ROI_DIR}"
        )
    print(f"Device: {DEVICE}")
    print(f"Atlases: {len(templates)}")
    print("No snapping: 12,13,14,21,22,29,30")
    print("Landmark 41 LR: inferior-sacrum slice-wise centreline")
    print("Sacral spacing: 32/17 between 31/41; 42 between 41/33")
    print("Sacral LR correction: anchored 3-D SVD, LR only")
    print("Label 40: excluded\n")
    processed = 0
    skipped = 0
    for target in targets:
        if process(
            target,
            model,
            templates,
            skip_existing=args.skip_existing,
        ):
            processed += 1
        else:
            skipped += 1
    print(f"Done. Processed: {processed}, skipped: {skipped}")
    print(f"Outputs in {OUTPUT_DIR}/")
if __name__ == "__main__":
    main()
