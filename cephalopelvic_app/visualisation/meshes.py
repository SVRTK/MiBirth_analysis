"""
Surface meshes for the 3-D views: marching cubes, cached per subject.

Decimation is done by marching cubes' own step size (sampling every 2nd voxel
for the large structures): the pelvis drops from ~160k to ~40k faces and the
head from ~60k to ~15k, enough for smooth interaction in the browser without
an extra mesh library. Small structures (eyes) use full resolution.

Meshes are cached as <subject>/visualisation/<id>-mesh-<name>.npz and rebuilt
when the source image is newer than the cache.
"""

import numpy as np
import nibabel as nib
from skimage import measure

from visualisation import data


# name -> (space, labels, step size)
MESHES = {
    "pelvis": ("original", list(range(1, 10)), 2),
    "head": ("original", [10, 12, 13, 14, 15], 2),
    "eyes": ("original", [11], 1),
    "head_reoriented": ("reoriented", [10, 12, 13, 14, 15], 2),
    "eyes_reoriented": ("reoriented", [11], 1),
}


def mask_to_world_mesh(mask, affine, step_size=1):
    """Marching cubes on a binary mask, vertices in world mm. None if the mask is empty."""
    if not mask.any():
        return None
    # Pad so structures touching the border still give closed surfaces.
    verts, faces, _, _ = measure.marching_cubes(
        np.pad(mask, 1).astype(np.uint8), level=0.5, step_size=step_size
    )
    verts = nib.affines.apply_affine(affine, verts - 1.0)
    return verts.astype(np.float32), faces.astype(np.int32)


def _source(paths, space):
    return paths.seg_orig if space == "original" else paths.head_reoriented_labels


def get_mesh(paths, name):
    """(verts, faces) for one named mesh, from the cache when up to date."""
    space, labels, step = MESHES[name]
    cache = paths.visualisation_dir / f"{paths.subject_id}-mesh-{name}.npz"
    source = _source(paths, space)

    if cache.exists() and cache.stat().st_mtime_ns >= source.stat().st_mtime_ns:
        with np.load(cache) as npz:
            if npz["verts"].size == 0:
                return None
            return npz["verts"], npz["faces"]

    volume = data.original_space(paths) if space == "original" else data.reoriented_head(paths)
    mesh = mask_to_world_mesh(np.isin(volume["segmentation"], labels), volume["affine"], step)

    paths.visualisation_dir.mkdir(parents=True, exist_ok=True)
    verts, faces = mesh if mesh is not None else (np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int32))
    np.savez_compressed(cache, verts=verts, faces=faces)
    return mesh


def build_all(paths):
    """Precompute every mesh (e.g. right after the pipeline finishes)."""
    return {name: get_mesh(paths, name) for name in MESHES}
