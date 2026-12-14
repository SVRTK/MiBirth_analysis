# Templates and atlases

The reorientation template and the multi-atlas templates are derived from
MiBirth participants' MRI and are **not distributed** with this repository.

Without these files, the segmentation and ROI extraction stages and their QC
run as normal. Reorientation, pelvis and fetal head landmark propagation,
biometry and their QC need the files below and stop with a "Missing ..."
message if they are absent.

## Expected layout

Place the files here with exactly these names:

```
resources/templates/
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
| `reorientation_template_head_labels.nii.gz` | Fetal head region labels in the standard (reoriented) space | `pipeline/stages/s3_reorientation.py`, `pipeline/qc/qc3_reorientation.py` |
| `pelvis_atlases/atlasNN_pelvis_labels.nii.gz` | Maternal pelvis bone labels of the pelvis ROI | `pipeline/stages/s4_pelvis_landmarks.py` |
| `pelvis_atlases/atlasNN_pelvis_landmarks.nii.gz` | Pelvis landmark labels on the same grid | `pipeline/stages/s4_pelvis_landmarks.py` |
| `head_atlases/atlasNN_head_t2.nii.gz` | Reoriented, masked fetal head T2 | `pipeline/stages/s5_head_landmarks.py` |
| `head_atlases/atlasNN_head_landmarks.nii.gz` | Fetal head landmark labels on the same grid | `pipeline/stages/s5_head_landmarks.py` |

The atlases are numbered independently (pelvis `atlas01` and head `atlas01`
are not necessarily the same participant).

File locations are set in `pipeline/config.py`.
