"""
Run the full cephalopelvic pipeline (stages 1-6 + QC) for one or more subjects.

Research prototype - not for clinical use.

Subjects already set up in subjects/<id>/input/:
    python run_pipeline.py mibirth999902
    python run_pipeline.py mibirth999902 mibirth999903 --skip-existing

Set up a new subject from a T2 and run it:
    python run_pipeline.py --input path/to/scan-mibirth999902.nii.gz --height 168 --ga 39.43
    python run_pipeline.py --input path/to/scan.nii.gz --subject mibirth999901 --height 160 --ga 37

Outputs, logs and status: subjects/<id>/ (see pipeline/paths.py).
Exit code 1 if any subject failed.
"""

import argparse
import sys
from pathlib import Path

from pipeline import intake
from pipeline.paths import SubjectPaths
from pipeline.runner import run_subject


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("subjects", nargs="*", help="Subject IDs with an existing subjects/<id>/input/ folder")
    parser.add_argument("--input", type=Path, help="T2 NIfTI to set up as a new subject first")
    parser.add_argument("--subject", help="Subject ID for --input if not in the file name")
    parser.add_argument("--height", type=float, help="Maternal height (cm), with --input")
    parser.add_argument("--ga", type=float, help="GA at MRI (weeks), with --input")
    parser.add_argument("--overwrite-input", action="store_true", help="Replace an existing input T2 with --input")
    parser.add_argument("--subjects-dir", type=Path, help="Override config.SUBJECTS_DIR")
    parser.add_argument("--skip-existing", action="store_true", help="Skip stages whose outputs and QC already exist")
    parser.add_argument("--quiet", action="store_true", help="Log to pipeline.log only (used by the app)")
    args = parser.parse_args()

    subjects = list(args.subjects)
    if args.input:
        paths = intake.create_subject(args.input, args.subject, args.height, args.ga,
                                      args.subjects_dir, overwrite=args.overwrite_input)
        print(f"Set up {paths.subject_id} in {paths.root}")
        subjects.append(paths.subject_id)
    elif args.height is not None or args.ga is not None:
        parser.error("--height/--ga are only used with --input (edit input/metadata.json otherwise)")
    if not subjects:
        parser.error("give subject IDs or --input")

    failed = []
    for subject in dict.fromkeys(subjects):
        status = run_subject(subject, SubjectPaths(subject, args.subjects_dir),
                             skip_existing=args.skip_existing, echo=not args.quiet)
        if status["state"] != "completed":
            failed.append(f"{subject}: {status['error']}")

    if not args.quiet:
        print("\nSummary:", f"{len(subjects) - len(failed)} completed, {len(failed)} failed")
        for line in failed:
            print("  FAILED", line)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
