#!/usr/bin/env python3
"""
Run the cephalopelvic pipeline (Stages 1-5) and its QC, with per-subject timing.

The runner calls each existing script's main() unchanged. Before each call it
points the script's folder settings (DATA_DIR, SEG_DIR, OUTPUT_DIR, ...) at the
--data and --outputs folders you choose, so the same scripts run on the test
set or the full cohort without editing any of them.

Every step is run once per subject and timed. A step counts as successful only
if it wrote its expected output file during this run.

Examples
--------
    # Everything (pipeline + QC) on the 40 test cases
    python run_pipeline.py --data data_test

    # One subject, or several
    python run_pipeline.py --data data_test --subjects mibirth999901
    python run_pipeline.py --data data_test --subjects mibirth999901 mibirth999902

    # Selected steps (always run in pipeline order)
    python run_pipeline.py --data data_test --steps biometry qc_biometry
    python run_pipeline.py --data data_test --steps qc          # all six QC steps
    python run_pipeline.py --data data_test --steps steps       # Stages 1-5 only, no QC

    # A range of steps
    python run_pipeline.py --data data_test --from head_landmarks --to qc_biometry

    # Save the timings of a partial run as well (full runs are always saved)
    python run_pipeline.py --data data_test --steps biometry --log

    # Skip subject/step pairs whose output already exists (resume an interrupted run)
    python run_pipeline.py --data data_test --skip-existing

    # Show what would run, without running anything
    python run_pipeline.py --data data_test --dry-run

Maternal height and GA at MRI (used by qc_biometry for the normative centiles)
-----------------------------------------------------------------------------
    # Several subjects: a CSV with columns subject_id, height_cm, ga_weeks
    #   subject_id,height_cm,ga_weeks
    #   mibirth999901,165,37.4
    #   mibirth999902,158,38+1
    python run_pipeline.py --data data_test --metadata cases.csv

    # One subject: give the values directly (height in cm, GA in weeks)
    python run_pipeline.py --data data_test --subjects mibirth999901 --height 165 --ga 37.4

    Without values the pipeline still runs; only the measurements whose
    normative model needs height or GA are left unscored.

Step names (default order)
--------------------------
    segmentation       qc_segmentation
    roi                qc_roi
    reorientation      qc_reorientation
    pelvis_landmarks   qc_pelvis
    head_landmarks     qc_head
    biometry           qc_biometry

Outputs
-------
    Saved for full runs (all steps + QC); for a partial run only with --log
    (its folder name then ends in _partial).

    <outputs>/runtime_logs/run_<date-time>_<subject or N subjects>[_partial]/
        runtime_log.csv      one row per subject x step: time (s), status, message
        runtime_info.json    machine and software details for this run (for the paper)
"""

import argparse
import csv
import importlib
import json
import os
import platform
import re
import statistics
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path


# Project root = the folder this file is in. All scripts are imported from here,
# and the working directory is set here so their relative paths (templates/,
# network_weights/) resolve as usual.
PROJECT_ROOT = Path(__file__).resolve().parent


# =============================================================================
# Step definitions
# =============================================================================
# For each step:
#   module    the script to run (its main() is called)
#   paths     the script's folder settings, as {constant: folder under --outputs}
#             ("DATA" means the --data folder itself)
#   output    the file each subject must produce, relative to --outputs
#   needs     steps whose output this step reads; if one failed for a subject
#             in this run, this step is skipped for that subject

STEPS = {
    "segmentation": {
        "module": "run_segmentation",
        "paths": {"DATA_DIR": "DATA",
                  "OUTPUT_DIR": "step1_segmentation"},
        "output": "step1_segmentation/{s}-seg-15label-orig.nii.gz",
        "needs": [],
    },
    "qc_segmentation": {
        "module": "run_qc_segmentation",
        "paths": {"SEG_DIR": "step1_segmentation",
                  "OUTPUT_DIR": "qc_outputs/step1_qc_segmentation"},
        "output": "qc_outputs/step1_qc_segmentation/{s}-segmentation-qc-summary.csv",
        "needs": ["segmentation"],
    },
    "roi": {
        "module": "run_roi_extraction",
        "paths": {"SEG_DIR": "step1_segmentation",
                  "OUTPUT_DIR": "step2_roi_extraction"},
        "output": "step2_roi_extraction/{s}-roi-transforms.json",
        "needs": ["segmentation"],
    },
    "qc_roi": {
        "module": "run_qc_roi_extraction",
        "paths": {"SEG_DIR": "step1_segmentation",
                  "ROI_DIR": "step2_roi_extraction",
                  "OUTPUT_DIR": "qc_outputs/step2_qc_roi_extraction"},
        "output": "qc_outputs/step2_qc_roi_extraction/{s}-roi-qc-summary.csv",
        "needs": ["roi"],
    },
    "reorientation": {
        "module": "run_reorientation",
        "paths": {"ROI_DIR": "step2_roi_extraction",
                  "OUTPUT_DIR": "step3_reorientation"},
        "output": "step3_reorientation/{s}-reorientation-transform.npy",
        "needs": ["roi"],
    },
    "qc_reorientation": {
        "module": "run_qc_reorientation",
        "paths": {"ROI_DIR": "step2_roi_extraction",
                  "REOR_DIR": "step3_reorientation",
                  "OUTPUT_DIR": "qc_outputs/step3_qc_reorientation"},
        "output": "qc_outputs/step3_qc_reorientation/{s}-reorientation-qc-summary.csv",
        "needs": ["reorientation"],
    },
    "pelvis_landmarks": {
        "module": "run_pelvis_landmark_propagation",
        "paths": {"SEG_DIR": "step1_segmentation",
                  "ROI_DIR": "step2_roi_extraction",
                  "OUTPUT_DIR": "step3_pelvis_landmark_propagation"},
        "output": "step3_pelvis_landmark_propagation/{s}-pelvis-qc-landmarks.csv",
        "needs": ["roi"],
    },
    "qc_pelvis": {
        "module": "run_qc_pelvis_propagation",
        "paths": {"PELVIS_DIR": "step3_pelvis_landmark_propagation",
                  "OUTPUT_DIR": "qc_outputs/step3_qc_pelvis_propagation"},
        "output": "qc_outputs/step3_qc_pelvis_propagation/{s}-pelvis-propagation-qc-summary.csv",
        "needs": ["pelvis_landmarks"],
    },
    "head_landmarks": {
        "module": "run_fetal_head_landmark_propagation",
        "paths": {"SEG_DIR": "step1_segmentation",
                  "REOR_DIR": "step3_reorientation",
                  "OUTPUT_DIR": "step4_head_landmark_propagation"},
        "output": "step4_head_landmark_propagation/{s}-head-qc-landmarks.csv",
        "needs": ["reorientation"],
    },
    "qc_head": {
        "module": "run_qc_head_propagation",
        "paths": {"HEAD_DIR": "step4_head_landmark_propagation",
                  "OUTPUT_DIR": "qc_outputs/step4_qc_head_propagation"},
        "output": "qc_outputs/step4_qc_head_propagation/{s}-head-propagation-qc-summary.csv",
        "needs": ["head_landmarks"],
    },
    "biometry": {
        "module": "run_biometry",
        "paths": {"SEG_DIR": "step1_segmentation",
                  "PELVIS_DIR": "step3_pelvis_landmark_propagation",
                  "HEAD_DIR": "step4_head_landmark_propagation",
                  "OUTPUT_DIR": "step5_biometry"},
        "output": "step5_biometry/{s}-biometry.csv",
        "needs": ["pelvis_landmarks", "head_landmarks"],
    },
    "qc_biometry": {
        "module": "run_qc_biometry",
        "paths": {"BIOMETRY_DIR": "step5_biometry",
                  "OUTPUT_DIR": "qc_outputs/step5_qc_biometry"},
        "output": "qc_outputs/step5_qc_biometry/{s}-biometry-qc.csv",
        "needs": ["biometry"],
    },
}

ORDER = list(STEPS)  # default run order: each QC step straight after its stage
GROUPS = {
    "steps": [s for s in ORDER if not s.startswith("qc_")],     # Stages 1-5 only
    "pipeline": [s for s in ORDER if not s.startswith("qc_")],  # same as "steps"
    "qc": [s for s in ORDER if s.startswith("qc_")],            # all six QC steps
}

LOG_FIELDS = ["run_id", "timestamp", "subject", "step", "seconds", "status", "message"]


# =============================================================================
# Helpers
# =============================================================================

def find_subjects(data_dir):
    """All mibirth IDs in the --data folder (from the T2 file names)."""
    ids = {
        m.group(0)
        for p in data_dir.iterdir()
        if p.name.endswith((".nii", ".nii.gz"))
        for m in [re.search(r"mibirth\d+", p.name)] if m
    }
    return sorted(ids)


def default_outputs(data_dir):
    """
    Output folder matching the data folder, when --outputs is not given:
        data       -> outputs
        data_test  -> outputs_test
        data_<x>   -> outputs_<x>
    """
    name = data_dir.name
    if name == "data" or name.startswith("data_"):
        return "outputs" + name[len("data"):]
    raise SystemExit(f"Can't choose an output folder for --data {name}; "
                     f"give one with --outputs.")


def check_biometry_inputs(args, metadata_path, subjects, steps):
    """
    Check --metadata / --height / --ga before anything runs (so a typo is not
    found only at the last step) and return the arguments for qc_biometry.
    """
    given = args.height is not None or args.ga is not None
    if not (metadata_path or given):
        return []
    if "qc_biometry" not in steps:
        print("Note: --metadata/--height/--ga are only used by qc_biometry, which is not selected.")
        return []
    if given and len(subjects) != 1:
        raise SystemExit("--height and --ga can only be used with one subject; "
                         "use --metadata for several subjects.")

    import run_qc_biometry as qc
    try:
        ga = qc.parse_ga(args.ga) if args.ga is not None else None
        qc.check_predictors(args.height, ga, "command line")
        if metadata_path:
            metadata = qc.load_metadata(metadata_path)
            missing = [s for s in subjects if s not in metadata]
            if missing and not given:
                print(f"Note: {len(missing)} subject(s) not in {metadata_path.name}: "
                      f"{', '.join(missing)} (centiles needing height/GA not scored)")
    except (ValueError, FileNotFoundError) as error:
        raise SystemExit(f"Metadata problem: {error}")

    extra = []
    if metadata_path:
        extra += ["--metadata", str(metadata_path)]
    if args.height is not None:
        extra += ["--height", str(args.height)]
    if args.ga is not None:
        extra += ["--ga", str(args.ga)]
    return extra


def select_steps(args):
    """Turn --steps / --from / --to into an ordered list of step names."""
    if args.steps:
        wanted = set()
        for name in args.steps:
            if name in GROUPS:
                wanted.update(GROUPS[name])
            elif name in STEPS:
                wanted.add(name)
            else:
                raise SystemExit(f"Unknown step '{name}'. Choose from: "
                                 f"{', '.join(ORDER + list(GROUPS))}")
        steps = [s for s in ORDER if s in wanted]
    else:
        steps = list(ORDER)

    if args.from_step or args.to_step:
        start = ORDER.index(args.from_step) if args.from_step else 0
        stop = ORDER.index(args.to_step) if args.to_step else len(ORDER) - 1
        steps = [s for s in steps if start <= ORDER.index(s) <= stop]

    if not steps:
        raise SystemExit("No steps selected.")
    return steps


def load_step(step, data_dir, out_dir, cache):
    """Import a step's script once and point its folder settings at our folders."""
    spec = STEPS[step]
    if spec["module"] not in cache:
        cache[spec["module"]] = importlib.import_module(spec["module"])
    module = cache[spec["module"]]

    # Point the script's folder settings at --data / --outputs (reset on every
    # step, so a setting can never carry over from a previous step)
    for constant, folder in spec["paths"].items():
        if not hasattr(module, constant):
            raise SystemExit(
                f"{spec['module']}.py has no '{constant}' setting. The script's folder "
                f"names have changed; update STEPS in run_pipeline.py to match.")
        target = data_dir if folder == "DATA" else out_dir / folder
        setattr(module, constant, target)
    return module


def run_main(module, subject, extra_args=()):
    """Call the script's main() as if run from the command line for one subject."""
    saved_argv = sys.argv
    sys.argv = [f"{module.__name__}.py", subject, *extra_args]
    try:
        module.main()
    except SystemExit as exit_:
        # argparse or the script asked to exit; non-zero / message = failure
        if exit_.code not in (None, 0):
            raise RuntimeError(f"script exited: {exit_.code}") from None
    finally:
        sys.argv = saved_argv


def append_log(path, row):
    """Append one row, writing the header the first time. Flushed every row,
    so the log survives an interrupted run."""
    new = not path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if new:
            writer.writeheader()
        writer.writerow(row)


def machine_info():
    """Hardware and software details for reporting runtimes."""
    info = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count_logical": os.cpu_count(),
        "python": platform.python_version(),
    }
    try:
        import psutil
        info["ram_gb"] = round(psutil.virtual_memory().total / 1e9, 1)
        info["cpu_count_physical"] = psutil.cpu_count(logical=False)
    except ImportError:
        info["ram_gb"] = "install psutil to record"
    try:
        import torch
        info["torch"] = torch.__version__
        info["torch_threads"] = torch.get_num_threads()
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    return info


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True,
                        help="Folder with the input T2 volumes, e.g. data_test")
    parser.add_argument("--outputs",
                        help="Folder for all outputs. Optional: by default data -> outputs, "
                             "data_test -> outputs_test")
    parser.add_argument("--subjects", nargs="+",
                        help="Subject IDs (default: every subject in --data)")
    parser.add_argument("--steps", nargs="+",
                        help="Steps to run: step names, 'steps' (Stages 1-5) or 'qc' (all QC)")
    parser.add_argument("--from", dest="from_step", choices=ORDER,
                        help="First step of a range")
    parser.add_argument("--to", dest="to_step", choices=ORDER,
                        help="Last step of a range")
    parser.add_argument("--skip-existing", action="store_true",
                        help="Skip a subject/step if its output file already exists")
    parser.add_argument("--log", action="store_true",
                        help="Save the runtime log for a partial run too "
                             "(full runs are always saved)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print the plan without running anything")
    parser.add_argument("--metadata",
                        help="CSV with maternal height and GA at MRI for qc_biometry: "
                             "columns subject_id, height_cm, ga_weeks (GA as 37.4 or 37+3)")
    parser.add_argument("--height", type=float,
                        help="Maternal height in cm for qc_biometry (one subject only)")
    parser.add_argument("--ga",
                        help="GA at MRI in weeks for qc_biometry, e.g. 37.4 or 37+3 (one subject only)")
    args = parser.parse_args()

    # Relative --metadata paths are taken from where the command is run
    metadata_path = Path(args.metadata).resolve() if args.metadata else None

    os.chdir(PROJECT_ROOT)
    sys.path.insert(0, str(PROJECT_ROOT))

    data_dir = (PROJECT_ROOT / args.data).resolve()
    if not data_dir.is_dir():
        raise SystemExit(f"--data folder not found: {data_dir}")
    out_dir = (PROJECT_ROOT / (args.outputs or default_outputs(data_dir))).resolve()

    subjects = args.subjects or find_subjects(data_dir)
    if not subjects:
        raise SystemExit(f"No mibirth subjects found in {data_dir}")
    steps = select_steps(args)
    biometry_args = check_biometry_inputs(args, metadata_path, subjects, steps)

    print(f"Data     : {data_dir}")
    print(f"Outputs  : {out_dir}")
    print(f"Subjects : {len(subjects)}")
    print(f"Steps    : {', '.join(steps)}")
    if "qc_biometry" in steps:
        if metadata_path:
            print(f"Metadata : {metadata_path}")
        elif args.height is not None or args.ga is not None:
            print(f"Metadata : height {args.height} cm, GA {args.ga} weeks (command line)")
        else:
            print("Metadata : none -> centiles needing height/GA are not scored")

    # Timings are saved for full runs (all steps + QC); partial runs only if --log
    full_run = steps == ORDER
    save_log = full_run or args.log
    print(f"Run type : {'full' if full_run else 'partial'} -> runtime log "
          f"{'saved' if save_log else 'not saved (add --log to save)'}")
    if args.dry_run:
        print("\nDry run, nothing executed.")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")

    # One folder per saved run: runtime_logs/run_<date-time>_<subject or N subjects>[_partial]/
    log_path = None
    if save_log:
        label = subjects[0] if len(subjects) == 1 else f"{len(subjects)}subjects"
        suffix = "" if full_run else "_partial"
        log_dir = out_dir / "runtime_logs" / f"run_{run_id}_{label}{suffix}"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / "runtime_log.csv"
        with open(log_dir / "runtime_info.json", "w") as f:
            json.dump({"run_id": run_id, "full_run": full_run, "data": str(data_dir),
                       "outputs": str(out_dir), "subjects": subjects, "steps": steps,
                       **machine_info()}, f, indent=2)

    modules = {}
    failed = {s: set() for s in STEPS}   # subject IDs that failed each step in this run
    results = []

    for step in steps:
        print(f"\n{'=' * 70}\n{step}\n{'=' * 70}")
        module = load_step(step, data_dir, out_dir, modules)

        for i, subject in enumerate(subjects, 1):
            expected = out_dir / STEPS[step]["output"].format(s=subject)
            row = {"run_id": run_id, "timestamp": datetime.now().isoformat(timespec="seconds"),
                   "subject": subject, "step": step, "seconds": "", "message": ""}

            blocked = [n for n in STEPS[step]["needs"] if subject in failed[n]]
            if blocked:
                row.update(status="skipped", message=f"earlier step failed: {', '.join(blocked)}")
                failed[step].add(subject)
            elif args.skip_existing and expected.exists():
                row.update(status="skipped", message="output already exists")
            else:
                print(f"\n[{step} {i}/{len(subjects)}] {subject}")
                start_wall = time.time()
                start = time.perf_counter()
                try:
                    run_main(module, subject, biometry_args if step == "qc_biometry" else ())
                    seconds = time.perf_counter() - start
                    # Success = the expected output was written during this call
                    if expected.exists() and expected.stat().st_mtime >= start_wall - 1:
                        row.update(status="ok")
                    else:
                        row.update(status="failed", message=f"no new output: {expected.name}")
                        failed[step].add(subject)
                except KeyboardInterrupt:
                    raise
                except Exception as error:
                    seconds = time.perf_counter() - start
                    row.update(status="failed", message=f"{type(error).__name__}: {error}")
                    failed[step].add(subject)
                    traceback.print_exc()
                row["seconds"] = round(seconds, 1)
                if row["status"] != "ok":
                    print(f"  -> {row['status'].upper()}: {row['message']}")

            if log_path:
                append_log(log_path, row)
            results.append(row)

    # ----- Summary -----------------------------------------------------------
    print(f"\n{'=' * 70}\nSummary (run {run_id})\n{'=' * 70}")
    print(f"{'step':<18}{'ok':>5}{'failed':>8}{'skipped':>9}{'median s':>10}{'range s':>16}")
    for step in steps:
        rows = [r for r in results if r["step"] == step]
        times = [r["seconds"] for r in rows if r["status"] == "ok"]
        n = {k: sum(r["status"] == k for r in rows) for k in ("ok", "failed", "skipped")}
        median = f"{statistics.median(times):.1f}" if times else "-"
        span = f"{min(times):.1f}-{max(times):.1f}" if times else "-"
        print(f"{step:<18}{n['ok']:>5}{n['failed']:>8}{n['skipped']:>9}{median:>10}{span:>16}")

    failures = [r for r in results if r["status"] == "failed"]
    if failures:
        print("\nFailures:")
        for r in failures:
            print(f"  {r['subject']}  {r['step']}: {r['message']}")
    if log_path:
        print(f"\nTimings saved to {log_path}")
    else:
        print("\nPartial run: timings not saved (add --log to save them)")


if __name__ == "__main__":
    main()
