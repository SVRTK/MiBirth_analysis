"""
Server-side helpers for the app: background runs, run state, cached volumes.

The pipeline runs as a separate process (run_pipeline.py --quiet), so the app
stays responsive and a run survives page reloads. Progress is read from each
subject's status.json; console output goes to pipeline.log.
"""

import subprocess
import sys
import threading
from functools import lru_cache

from pipeline import config
from pipeline.paths import SubjectPaths
from pipeline.runner import new_status, read_status, write_status

_start_lock = threading.Lock()   # the Dash server may handle requests in parallel threads
from visualisation import slices

PROJECT_ROOT = config.PROJECT_ROOT


# =============================================================================
# Processes
# =============================================================================

def pid_alive(pid):
    """True if a process with this PID is running (Windows-safe, never signals it)."""
    if not pid:
        return False
    if sys.platform == "win32":
        import ctypes
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(0x1000, False, int(pid))   # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        code = ctypes.c_ulong()
        ok = kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        kernel32.CloseHandle(handle)
        return bool(ok) and code.value == 259                    # STILL_ACTIVE
    import os
    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False


def run_state(paths):
    """
    'new' (input only), 'running', 'completed', 'failed', or 'interrupted'
    (status says running but the process is gone).
    """
    status = read_status(paths)
    if status is None:
        return "new"
    if status["state"] in ("running", "pending"):
        return "running" if pid_alive(status.get("pid")) else "interrupted"
    return status["state"]


def start_run(subject_id, skip_existing=False):
    """Launch run_pipeline.py for one subject in the background. Refuses a double start."""
    paths = SubjectPaths(subject_id)
    paths.require(paths.input_t2)
    if run_state(paths) == "running":
        raise RuntimeError(f"{subject_id} is already running")

    cmd = [sys.executable, str(PROJECT_ROOT / "run_pipeline.py"), subject_id, "--quiet"]
    if skip_existing:
        cmd.append("--skip-existing")
    with _start_lock:
        if run_state(paths) == "running":
            raise RuntimeError(f"{subject_id} is already running")
        paths.root.mkdir(parents=True, exist_ok=True)
        # Console output goes to its own file: sharing pipeline.log through a second
        # handle would overwrite the runner's lines on Windows.
        log = open(paths.launcher_log, "w", encoding="utf-8")
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        process = subprocess.Popen(cmd, cwd=PROJECT_ROOT, stdout=log, stderr=log, stdin=subprocess.DEVNULL,
                                   creationflags=flags, close_fds=True)
        log.close()
        # Mark the subject as running at once (the runner overwrites this with its
        # full status), so a second click or request cannot start a duplicate run.
        status = new_status(subject_id)
        status.update(state="pending", pid=process.pid)
        write_status(paths, status)
    return process.pid


# =============================================================================
# Subjects
# =============================================================================

def total_seconds(status):
    """Wall-clock run time: start to finish (or to now while running); None if not started."""
    from datetime import datetime
    if not status or not status.get("started_at"):
        return None
    end = datetime.fromisoformat(status["finished_at"]) if status.get("finished_at") else datetime.now()
    return (end - datetime.fromisoformat(status["started_at"])).total_seconds()


def stage_table_with_total(stages, status, label_column="stage", time_column="duration_s"):
    """Stage DataFrame plus a final "Total" row with the total run time."""
    import pandas as pd
    total = {column: "" for column in stages.columns}
    total.update({label_column: "Total", time_column: total_seconds(status)})
    return pd.concat([stages, pd.DataFrame([total])], ignore_index=True)


def log_tail(paths, n_lines=25):
    """Last lines of pipeline.log, plus launcher.log if the process wrote anything there (a crash)."""
    text = ""
    if paths.pipeline_log.exists():
        with open(paths.pipeline_log, encoding="utf-8", errors="replace") as file:
            text = "".join(file.readlines()[-n_lines:])
    if paths.launcher_log.exists() and paths.launcher_log.stat().st_size:
        with open(paths.launcher_log, encoding="utf-8", errors="replace") as file:
            text += "\n--- launcher.log ---\n" + "".join(file.readlines()[-n_lines:])
    return text


# =============================================================================
# Cached slice volumes
# =============================================================================

@lru_cache(maxsize=6)
def _volume(subject_id, space, _stamp):
    return slices.load(SubjectPaths(subject_id), space)


@lru_cache(maxsize=12)
def _restricted(subject_id, space, overlay, _stamp):
    return slices.restrict(_volume(subject_id, space, _stamp), overlay)


def slice_volume(subject_id, space, overlay="all"):
    """Cached slice volume; overlay ("pelvis", "head", "all") limits the labels and landmarks shown."""
    paths = SubjectPaths(subject_id)
    source = paths.seg_orig if space == "original" else paths.head_reoriented_labels
    return _restricted(subject_id, space, overlay, source.stat().st_mtime_ns)
