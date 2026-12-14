# Templates and atlases

The reorientation template and the multi-atlas templates are derived from
MiBirth participants' MRI and are **not distributed** with this repository.

Without these files, Stages 1-2 (segmentation, ROI extraction) and their QC
run as normal. Stage 3 (reorientation, pelvis landmark propagation),
Stage 4 (fetal head landmark propagation), Stage 5 (biometry) and their QC
need the files below and stop with a "Missing ..." message if they are absent.

## Expected layout

Place the files here with exactly these names:

```
templates/
├── reorientation_template_head_labels.nii.gz
├── pelvis_atlases/
│   ├── atlas01_pelvis_labels.nii.gz
│   ├── atlas01_pelvis_landmarks.nii.gz
│   ├── ...
│   ├── atlas05_pelvis_labels.nii.gz
│   └── atlas05_pelvis_landmarks.nii.gz
└── head_atlases/
    ├── atlas01_head_t2.nii.gz
    ├── atlas01_head_landmarks.nii.gz
    ├── ...
    ├── atlas05_head_t2.nii.gz
    └── atlas05_head_landmarks.nii.gz
```

| File | Content | Used by |
|---|---|---|
| `reorientation_template_head_labels.nii.gz` | Fetal head region labels in the standard (reoriented) space | `run_reorientation.py`, `run_qc_reorientation.py` |
| `pelvis_atlases/atlasNN_pelvis_labels.nii.gz` | Maternal pelvis bone labels of the pelvis ROI | `run_pelvis_landmark_propagation.py` |
| `pelvis_atlases/atlasNN_pelvis_landmarks.nii.gz` | Pelvis landmark labels on the same grid | `run_pelvis_landmark_propagation.py` |
| `head_atlases/atlasNN_head_t2.nii.gz` | Reoriented, masked fetal head T2 | `run_fetal_head_landmark_propagation.py` |
| `head_atlases/atlasNN_head_landmarks.nii.gz` | Fetal head landmark labels on the same grid | `run_fetal_head_landmark_propagation.py` |

The atlases are numbered independently (pelvis `atlas01` and head `atlas01`
are not necessarily the same participant).
