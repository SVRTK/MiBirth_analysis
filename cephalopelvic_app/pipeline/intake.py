"""
Create a subject folder from an uploaded / given T2 and its metadata.

Used by run_pipeline.py (--input) and by the app's upload page.

    paths = intake.create_subject("scan-mibirth999902.nii.gz", height_cm=168, ga_weeks=39.43)

- The subject ID must be in the file name (mibirth######) or given explicitly.
- The T2 is stored as input/<id>-t2.nii.gz: a .nii.gz is copied byte-for-byte,
  a .nii is gzip-compressed (same bytes inside).
- input/metadata.json holds maternal height and GA at MRI (either may be None).
"""

import gzip
import json
import re
import shutil
from datetime import datetime
from pathlib import Path

from pipeline import config
from pipeline.paths import SubjectPaths


def subject_id_from_name(name):
    """mibirth###### from a file name, or None."""
    match = re.search(config.SUBJECT_ID_PATTERN, Path(name).name)
    return match.group(0) if match else None


def write_metadata(paths, height_cm=None, ga_weeks=None, **extra):
    """Write input/metadata.json. None means 'not provided'."""
    paths.input_dir.mkdir(parents=True, exist_ok=True)
    data = {
        "subject_id": paths.subject_id,
        config.METADATA_HEIGHT_KEY: None if height_cm is None else float(height_cm),
        config.METADATA_GA_KEY: None if ga_weeks is None else float(ga_weeks),
        "uploaded_at": datetime.now().isoformat(timespec="seconds"),
        **extra,
    }
    with open(paths.metadata_json, "w") as file:
        json.dump(data, file, indent=2)
    return data


def create_subject(t2_path, subject_id=None, height_cm=None, ga_weeks=None,
                   subjects_dir=None, overwrite=False):
    """
    Copy a T2 into a new subject folder and write its metadata.

    Raises ValueError if no subject ID can be determined, FileExistsError if
    the subject already has an input T2 and overwrite is False.
    """
    t2_path = Path(t2_path)
    if not t2_path.exists():
        raise FileNotFoundError(t2_path)
    if not t2_path.name.endswith((".nii", ".nii.gz")):
        raise ValueError(f"Expected a NIfTI file (.nii or .nii.gz): {t2_path.name}")

    subject_id = subject_id or subject_id_from_name(t2_path.name)
    if not subject_id:
        raise ValueError(f"No mibirth###### subject ID in {t2_path.name!r}; please provide one")

    paths = SubjectPaths(subject_id, subjects_dir)
    if paths.input_t2.exists() and not overwrite:
        raise FileExistsError(f"{subject_id} already has an input T2: {paths.input_t2}")
    paths.input_dir.mkdir(parents=True, exist_ok=True)

    if t2_path.name.endswith(".nii.gz"):
        shutil.copy2(t2_path, paths.input_t2)
    else:
        with open(t2_path, "rb") as src, gzip.open(paths.input_t2, "wb") as dst:
            shutil.copyfileobj(src, dst)

    write_metadata(paths, height_cm, ga_weeks, original_filename=t2_path.name)
    return paths
