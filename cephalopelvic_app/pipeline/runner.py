"""
Run the pipeline for one subject: stages 1-6 in order, each followed by its QC.

    from pipeline.runner import run_subject
    status = run_subject("mibirth999902")

Progress is written to <subject>/status.json after every change (atomically,
so the app can poll it), and all console output of the stages is appended to
<subject>/pipeline.log.

status.json
-----------
{
  "subject_id": "...",
  "state": "pending" | "running" | "completed" | "failed",
  "current_stage": "<stage key>" | null,
  "started_at": ISO time, "finished_at": ISO time | null, "pid": int,
  "predictors": {"height_cm": float|null, "ga_weeks": float|null},
  "error": "message" | null,
  "stages": {
     "<stage key>": {
        "label": "Segmentation",
        "state": "pending" | "running" | "qc" | "done" | "skipped" | "failed",
        "started_at", "finished_at", "duration_s",
        "qc_verdict": "Good" | "Acceptable" | "QC concern" | null,   (stages 1-5)
        "qc_summary": {verdict: count} | null,                       (stage 6)
        "error": "message" | null
     }, ...
  }
}

A stage or QC that raises marks that stage "failed", stops the run and sets
the subject state to "failed". QC verdicts (Acceptable / QC concern) never stop the
run; they are recorded for the QC view.
"""

import contextlib
import importlib
import json
import os
import sys
import time
import traceback
from datetime import datetime

from pipeline import config
from pipeline.paths import SubjectPaths


# stage key -> (label, stage module, QC module)
STAGES = {
    "segmentation": ("Segmentation", "pipeline.stages.s1_segmentation", "pipeline.qc.qc1_segmentation"),
    "roi_extraction": ("ROI extraction", "pipeline.stages.s2_roi_extraction", "pipeline.qc.qc2_roi_extraction"),
    "reorientation": ("Head reorientation", "pipeline.stages.s3_reorientation", "pipeline.qc.qc3_reorientation"),
    "pelvis_landmarks": ("Pelvis landmarks", "pipeline.stages.s4_pelvis_landmarks", "pipeline.qc.qc4_pelvis_landmarks"),
    "head_landmarks": ("Fetal-head landmarks", "pipeline.stages.s5_head_landmarks", "pipeline.qc.qc5_head_landmarks"),
    "biometry": ("Biometry", "pipeline.stages.s6_biometry", "pipeline.qc.qc6_biometry"),
}
assert list(STAGES) == list(config.STAGES), "runner and config stage order differ"


def _now():
    return datetime.now().isoformat(timespec="seconds")


# =============================================================================
# status.json
# =============================================================================

def new_status(subject_id):
    return {
        "subject_id": subject_id,
        "state": "pending",
        "current_stage": None,
        "started_at": None,
        "finished_at": None,
        "pid": None,
        "predictors": {"height_cm": None, "ga_weeks": None},
        "error": None,
        "stages": {
            key: {
                "label": label,
                "state": "pending",
                "started_at": None,
                "finished_at": None,
                "duration_s": None,
                "qc_verdict": None,
                "qc_summary": None,
                "error": None,
            }
            for key, (label, _, _) in STAGES.items()
        },
    }


def write_status(paths, status):
    """Write status.json atomically (temp file + replace)."""
    paths.root.mkdir(parents=True, exist_ok=True)
    tmp = paths.status_json.with_suffix(".json.tmp")
    with open(tmp, "w") as file:
        json.dump(status, file, indent=2, default=str)
    for attempt in range(5):           # OneDrive/AV can hold the file briefly
        try:
            os.replace(tmp, paths.status_json)
            return
        except PermissionError:
            time.sleep(0.2 * (attempt + 1))
    os.replace(tmp, paths.status_json)


def read_status(paths):
    """Current status.json, or None if the subject has never been run."""
    if not paths.status_json.exists():
        return None
    with open(paths.status_json) as file:
        return json.load(file)


# =============================================================================
# Logging
# =============================================================================

class _Tee:
    """Write to several streams (console + pipeline.log)."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
            stream.flush()
        return len(text)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def _log(text):
    print(f"[{_now()}] {text}")


# =============================================================================
# Run
# =============================================================================

def _qc_result(stage, result, stage_status, status):
    """Record a QC module's return value in the status."""
    if stage == "biometry":
        stage_status["qc_summary"] = result["verdicts"]
        status["predictors"] = {"height_cm": result["height_cm"], "ga_weeks": result["ga_weeks"]}
    else:
        stage_status["qc_verdict"] = result


def run_subject(subject_id, paths=None, skip_existing=False, echo=True):
    """
    Run all stages and QC for one subject. Returns the final status dict.

    skip_existing: skip a stage (and its QC) whose outputs and QC outputs
    already exist; the previous QC verdict is kept from status.json if known.
    Never raises for a stage failure; the failure is in the returned status.
    """
    paths = paths or SubjectPaths(subject_id)
    paths.require(paths.input_t2)

    previous = read_status(paths) or {}
    status = new_status(subject_id)
    status.update(state="running", started_at=_now(), pid=os.getpid())
    write_status(paths, status)

    with open(paths.pipeline_log, "a", encoding="utf-8") as log_file:
        streams = (sys.__stdout__, log_file) if echo else (log_file,)
        tee = _Tee(*streams)
        with contextlib.redirect_stdout(tee), contextlib.redirect_stderr(tee):
            _log(f"===== {subject_id}: pipeline started (pid {os.getpid()}) =====")
            _log(f"subject folder: {paths.root}")
            _log_predictors(paths)
            _run_stages(paths, status, previous, skip_existing)
            _log(f"===== {subject_id}: pipeline {status['state']} =====\n")

    write_status(paths, status)
    return status


def _log_predictors(paths):
    """Log the height and GA that QC 6 will use (from input/metadata.json)."""
    from pipeline.qc.qc6_biometry import GA, HEIGHT, load_predictors

    predictors = load_predictors(paths)
    source = "input/metadata.json" if paths.metadata_json.exists() else "no metadata.json"
    _log(f"maternal height: {predictors[HEIGHT]} cm, GA at MRI: {predictors[GA]} weeks ({source})")
    missing = [name for name, value in predictors.items() if value is None]
    if missing:
        _log(f"WARNING: missing {', '.join(missing)}; normative scores that need it will be 'Not assessed'")


def _run_stages(paths, status, previous, skip_existing):
    for stage, (label, stage_module, qc_module) in STAGES.items():
        stage_status = status["stages"][stage]
        status["current_stage"] = stage

        if skip_existing and paths.stage_complete(stage) and paths.qc_complete(stage):
            old = previous.get("stages", {}).get(stage, {})
            stage_status.update(state="skipped", qc_verdict=old.get("qc_verdict"), qc_summary=old.get("qc_summary"))
            if stage == "biometry" and previous.get("predictors"):
                status["predictors"] = previous["predictors"]
            _log(f"--- {label}: outputs exist, skipped")
            write_status(paths, status)
            continue

        stage_status.update(state="running", started_at=_now())
        write_status(paths, status)
        _log(f"--- {label}: started")
        start = time.time()

        try:
            importlib.import_module(stage_module).run(paths.subject_id, paths)
            stage_status["state"] = "qc"
            write_status(paths, status)
            _log(f"--- {label}: QC")
            result = importlib.import_module(qc_module).run(paths.subject_id, paths)
            _qc_result(stage, result, stage_status, status)
        except Exception as error:   # noqa: BLE001 - recorded and reported
            message = f"{type(error).__name__}: {error}"
            traceback.print_exc()
            stage_status.update(state="failed", error=message, finished_at=_now(),
                                duration_s=round(time.time() - start, 1))
            status.update(state="failed", error=f"{label}: {message}", finished_at=_now())
            _log(f"--- {label}: FAILED - {message}")
            write_status(paths, status)
            return

        stage_status.update(state="done", finished_at=_now(), duration_s=round(time.time() - start, 1))
        verdict = stage_status["qc_verdict"] or stage_status["qc_summary"]
        _log(f"--- {label}: done in {stage_status['duration_s']} s; QC {verdict}")
        write_status(paths, status)

    status.update(state="completed", current_stage=None, finished_at=_now())
