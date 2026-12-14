# MiBirth Analysis: Automated 3D Cephalopelvic Biometry from 0.55T Fetal MRI

Code for the paper **"Automated 3D cephalopelvic biometry at term from 0.55T fetal MRI"**
(Gerek, Uus et al., submitted to *Medical Image Analysis*).

> **Research prototype – not for clinical use.**

## Overview

Cephalopelvic disproportion (CPD) depends on the three-dimensional relationship between
the fetal head and the maternal pelvis, which conventional, mostly manual pelvimetry does
not capture. This repository contains a fully automated framework that takes a single
reconstructed 3D T2-weighted 0.55T fetal MRI volume at term and returns a
consensus-defined protocol of **45 measurements** describing the maternal pelvis, the fetal
head, and their relative position and orientation.

The framework combines:

1. **Multi-label segmentation** of 15 maternal and fetal structures (3D Attention U-Net).
2. **Pelvic landmark localisation** by multi-atlas, surface-aware label-based registration
   (VoxelMorph) with anatomy-constrained refinement.
3. **Fetal head landmark localisation** by rigid pose normalisation followed by multi-atlas
   intensity-based registration.
4. **Biometry** of the pelvis, the fetal head and their relative position, computed in the
   original image space.
5. **Quality control** after every stage, with **normative centiles** from 367 subjects.

Processing takes about one minute per case on a laptop. A GPU is optional.

<p align="center">
  <img src="docs/pipeline_workflow.png" alt="Workflow of the automated cephalopelvic biometry pipeline" width="100%">
</p>

## Key Features

1. **3D cephalopelvic protocol**: 15 anatomical labels, 42 landmarks and 45 measurements,
   including fetal head station, rotation and presenting cross-section relative to the
   maternal pelvis.
2. **Fully automated**: one command, or one upload, from the reconstructed T2 volume to the
   final measurements.
3. **Stage-wise quality control**: every stage reports metrics and a
   Good / Acceptable / QC concern verdict from fixed rules and cohort reference ranges.
4. **Normative reference**: z-scores and centiles for each measurement, adjusted for maternal
   height and/or gestational age at MRI.
5. **Two ways to run it**: a command-line pipeline for batch processing, and an interactive
   web interface for inspecting individual cases.

## Repository Structure

```
MiBirth_analysis/
├── cephalopelvic_pipeline/        # Option 1: command-line pipeline
│   ├── run_pipeline.py            # runs all stages + QC (entry point)
│   ├── run_segmentation.py        # Stage 1  - 15-label segmentation
│   ├── run_roi_extraction.py      # Stage 2  - pelvis and fetal head ROIs
│   ├── run_reorientation.py       # Stage 3a - fetal head pose normalisation
│   ├── run_pelvis_landmark_propagation.py      # Stage 3b - pelvic landmarks
│   ├── run_fetal_head_landmark_propagation.py  # Stage 4  - fetal head landmarks
│   ├── run_biometry.py            # Stage 5  - 45 measurements
│   ├── run_qc_*.py                # quality control for each stage
│   ├── network_weights/           # trained segmentation and registration networks
│   ├── cohort_level_qc/           # cohort reference ranges used by the QC
│   ├── normative_models/          # normative models (n = 367) used for centiles
│   ├── templates/                 # atlases - not distributed (see templates/README.md)
│   └── requirements.txt
│
└── cephalopelvic_app/             # Option 2: interactive web interface (Plotly Dash)
    ├── run_app.py                 # starts the interface (entry point)
    ├── run_pipeline.py            # same pipeline, run from the command line
    ├── app/                       # pages and components of the interface
    ├── pipeline/                  # pipeline stages and QC used by the app
    ├── visualisation/             # 2D slice and 3D views
    ├── resources/                 # network weights, QC references, normative models,
    │                              # templates (not distributed, see resources/templates/README.md)
    └── requirements.txt
```

Both folders implement the same method and give identical results; they only differ in how
they are run.

## Data and Atlases

The MRI data used in this study are not publicly available.

The trained **network weights**, **QC reference ranges** and **normative models** are included.
The **reorientation template and the multi-atlas templates** are derived from participant
MRI and are **not distributed**. The expected file names and locations are listed in
[`cephalopelvic_pipeline/templates/README.md`](cephalopelvic_pipeline/templates/README.md)
and [`cephalopelvic_app/resources/templates/README.md`](cephalopelvic_app/resources/templates/README.md).

Without the atlases, segmentation and ROI extraction (with their QC) run as normal. The later
stages stop with a message explaining which files are missing.

## Installation

Tested with **Python 3.14** on Windows 11. Each folder has its own `requirements.txt`; the
app's file includes everything the pipeline needs plus the interface packages, so one
environment created from it can run both.

```bash
git clone https://github.com/SVRTK/MiBirth_analysis.git
cd MiBirth_analysis/cephalopelvic_app        # or cephalopelvic_pipeline

python -m venv venv
venv\Scripts\activate                         # Windows
# source venv/bin/activate                    # Linux / macOS

pip install -r requirements.txt
```

**GPU (optional).** PyPI installs a CPU-only PyTorch on Windows. To use an NVIDIA GPU,
install the CUDA build first (the paper used PyTorch 2.13.0 with CUDA 13.0), then install
the requirements:

```bash
pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
```

Segmentation runs on the CPU; registration uses a CUDA GPU when available and falls back to
the CPU otherwise.

## Input

- One **reconstructed 3D T2-weighted volume** per subject (NIfTI, `.nii` or `.nii.gz`),
  covering the maternal pelvis and the fetal head. The method was developed on 0.55T
  acquisitions reconstructed to 1.5 mm isotropic resolution with deformable slice-to-volume
  reconstruction (DSVR) in [SVRTK](https://github.com/SVRTK/SVRTK).
- The subject ID must appear in the file name as `mibirth` followed by digits, e.g.
  `t2-mibirth999901.nii.gz`.
- Optional, for normative centiles: **maternal height** (cm) and **gestational age at MRI**
  (weeks). Measurements whose normative model needs a missing value are reported as not
  scored; everything else runs as normal.

## Usage

### Option 1: Command-line pipeline

Run from `cephalopelvic_pipeline/`. `--data` is the folder containing the T2 volumes.

```bash
# All stages and QC for every subject in the folder
python run_pipeline.py --data data

# One subject, with maternal height (cm) and GA at MRI (weeks)
python run_pipeline.py --data data --subjects mibirth999901 --height 165 --ga 37.4

# Several subjects, with height and GA from a CSV file
python run_pipeline.py --data data --metadata cases.csv

# Selected steps only, or resume an interrupted run
python run_pipeline.py --data data --steps qc
python run_pipeline.py --data data --skip-existing

# Show what would run, without running anything
python run_pipeline.py --data data --dry-run
```

The metadata CSV has one row per subject. GA can be given as decimal weeks (`37.4`) or
weeks+days (`37+3`):

```
subject_id,height_cm,ga_weeks
mibirth999901,165,37.4
mibirth999902,158,38+1
```

Run `python run_pipeline.py --help` for all options.

### Option 2: Interactive interface

Run from `cephalopelvic_app/`:

```bash
python run_app.py
```

Then open <http://127.0.0.1:8050> in a browser. On the **Home** page, upload a T2 volume
and enter the maternal height and GA at MRI. The pipeline runs in the background while
the page shows the progress, QC verdict and log of each stage. When it finishes, the
results are shown in four views:

- **Pelvimetry**: maternal pelvic measurements
- **Fetal head**: fetal head biometry
- **Relative**: position and orientation of the fetal head relative to the pelvis
- **Quality control**: metrics and verdicts of every stage

Each analysis view combines an orthogonal slice viewer with the segmentation and landmarks,
an interactive 3D view, a measurement table (value, z-score, centile, reference-range
category) and normative charts.

The same pipeline can also be run without the interface:

```bash
python run_pipeline.py --input path/to/t2-mibirth999901.nii.gz --height 165 --ga 37.4
```

## Output Format

### Command-line pipeline

Outputs are written to `outputs/` (or `outputs_<name>/` for a `data_<name>/` input folder):

```
outputs/
├── step1_segmentation/                  # 15-label segmentation
├── step2_roi_extraction/                # pelvis and fetal head ROIs
├── step3_reorientation/                 # pose-normalised fetal head
├── step3_pelvis_landmark_propagation/   # pelvic landmarks
├── step4_head_landmark_propagation/     # fetal head landmarks
├── step5_biometry/
│   ├── <id>-biometry.csv                       # the 45 measurements
│   └── <id>-all-annotations-original.nii.gz    # labels + landmarks on the input grid
├── qc_outputs/
│   ├── step1_qc_segmentation/ ... step4_qc_head_propagation/   # QC metrics and verdicts
│   └── step5_qc_biometry/
│       └── <id>-biometry-qc.csv         # z-scores, centiles and reference-range verdicts
└── runtime_logs/                        # per-step timings and machine details
```

### Interactive interface

Each subject is stored in `cephalopelvic_app/subjects/<id>/`, with one folder per stage
(`01_segmentation/` … `06_biometry/`), a `qc/` folder, the run status and the pipeline log.

## Citation

If you use this code, please cite:

<!-- TODO: update with the published reference -->
```bibtex
@article{gerek2026cephalopelvic,
  title   = {Automated {3D} cephalopelvic biometry at term from 0.55{T} fetal {MRI}},
  author  = {Gerek, Yagmur and Uus, Alena and Bansal, Simi and Waheed, Hadi and
             Kyriakopoulou, Vanessa and St Clair, Kamilah and Neves Silva, Sara and
             Aviles Verdera, Jordina and Siasakos, Dimitris and David, Anna and
             Hajnal, Joseph V. and Story, Lisa and Hutter, Jana and Rutherford, Mary A.},
  journal = {Medical Image Analysis},
  year    = {2026},
  note    = {Under review}
}
```

## Contact

<!-- TODO: confirm the contact person and email -->
Yagmur Gerek, Research Department of Early Life Imaging, King's College London.
Corresponding author: Mary A. Rutherford (mary.rutherford@kcl.ac.uk).
