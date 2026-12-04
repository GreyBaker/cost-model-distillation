"""Single-command external-teacher experiment, with automatic restart/reuse. Plan by default."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent

from external_workflow.sources import STUDENT_MODES


def main():
    from sftlib.model_verification import FLAG, policy
    selection = argparse.ArgumentParser(add_help=False)
    selection.add_argument(FLAG, action="store_true")
    selected, _ = selection.parse_known_args()
    with policy(selected.skip_model_verification):
        return _main()


def _main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-model-verification", action="store_true",
                        help="Trust completed model weight files by identity/size; metadata and new files still verified")
    parser.add_argument("--pod-disk", type=Path, default=os.environ.get("POD_DISK"))
    parser.add_argument("--work-dir", type=Path, default=Path(os.environ.get("EXTERNAL_WORK", "external-work")))
    parser.add_argument("--grid-work", type=Path, default=Path(os.environ.get("GKD_WORK", "external-grid")))
    parser.add_argument("--grid-recipe", choices=("auto", "independent320", "fork320", "fork320-v1", "legacy160"), default="auto",
                        help="Fresh auto uses independent320 (each cell from zero, off=1/on=1.2); "
                             "auto preserves bound fork320/legacy160 runs")
    parser.add_argument("--student", choices=STUDENT_MODES, default="restored",
                        help="Explicit initialization: restored, public T5-small, weak FLAN-XSum, or classic pki")
    parser.add_argument("--restored-root", type=Path, default=os.environ.get("RESTORED_SFT"))
    parser.add_argument("--reference-python", type=Path, default=ROOT / ".venv-reference/bin/python")
    parser.add_argument("--settings", type=Path, default=ROOT.parent / "runpod-gkd/settings.json")
    # Accept historical command lines, but do not enforce retired quality gates.
    parser.add_argument("--min-teacher-r2", type=float, help=argparse.SUPPRESS)
    parser.add_argument("--min-advantage", type=float, help=argparse.SUPPRESS)
    parser.add_argument("--min-ci-lower", type=float, help=argparse.SUPPRESS)
    parser.add_argument("--minimum-free-gib", type=float, default=100.)
    parser.add_argument("--json", action="store_true")
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("plan", help="Read-only; no ML/network/GPU work")
    execute = commands.add_parser("run", help="ON POD: run/resume imports, validation, automatic calibration, training and audit")
    execute.add_argument("--accept-pair", action="store_true", help=argparse.SUPPRESS)
    execute.add_argument("--override-quality", action="store_true",
                         help=argparse.SUPPRESS)  # Retired; retained as a no-op for old commands.
    execute.add_argument("--accept-grid-estimate", action="store_true", help=argparse.SUPPRESS)
    commands.add_parser("verify", help="Read-only full byte/provenance verification of an approved pair")
    commands.add_parser("dev-smoke", help="DEVELOPMENT ONLY, ON POD: disposable GKD updates and restart diagnostics; not part of run")
    worker = commands.add_parser("_worker", help=argparse.SUPPRESS)
    worker.add_argument("--stage", required=True, choices=[
        "native-runtime", "reference-runtime", "acquire", "corpus", "legacy-tokenizer", "tokenizers", "prepared", "legacy-probe",
        "student", "teacher", "student-validation", "teacher-validation", "quality", "smoke"])
    worker.add_argument("--batch-size", type=int)
    worker.add_argument("--attempt-result", type=Path, required=True)
    args = parser.parse_args()
    if args.command in (None, "plan"):
        from plan import build
        result = build(args.student, recipe=args.grid_recipe, grid_work=args.grid_work, settings_path=args.settings)
        print(json.dumps(result, indent=2) if args.json else
              "\n".join([result["status"], *result["stages"], result["warning"]]))
        return
    if args.command == "verify":
        from external_workflow.pair import inspect
        from sftlib.model_verification import policy
        # An explicit verify command remains a complete integrity audit.
        with policy(False):
            result = inspect(args.work_dir.expanduser().resolve() / "pair")
        print(json.dumps(result, indent=2))
        return
    if args.command in ("run", "dev-smoke"):
        if args.pod_disk is None:
            parser.error("Set POD_DISK or --pod-disk")
        from external_workflow.controller import development_smoke, run
        args.work_dir = args.work_dir.expanduser().resolve()
        args.grid_work = args.grid_work.expanduser().resolve()
        if args.restored_root:
            args.restored_root = args.restored_root.expanduser().resolve()
        if args.command == "dev-smoke":
            development_smoke(args)
        else:
            run(args)
        return
    from external_workflow.common import (OOM_EXIT, RunLock, atomic_json, digest,
        operational_paths, read_json)
    work = args.work_dir.expanduser().resolve()
    if os.environ.get("POD_DISK") is None:
        parser.error("Worker needs POD_DISK")
    run = read_json(work / "run.json")
    operational_paths(os.environ["POD_DISK"], work, run["definition"]["grid_work"])
    report = args.attempt_result.expanduser().resolve()
    if not report.is_relative_to(work / "attempts") or report.exists():
        raise ValueError("Explicit fresh role-local worker attempt report required")
    from sftlib.core import configure_local_storage
    configure_local_storage(work)
    with RunLock(work / ".worker.lock"):
        try:
            stage = args.stage
            if stage in ("native-runtime", "reference-runtime"):
                from external_workflow.common import runtime
                runtime(work, reference=stage == "reference-runtime", gpu=True)
            elif stage == "acquire":
                from external_workflow.acquire import acquire
                acquire(work)
            elif stage == "corpus":
                from external_workflow.data import corpus
                corpus(work)
            elif stage in ("legacy-tokenizer", "tokenizers"):
                from external_workflow.data import token_audit
                token_audit(work, reference=stage == "legacy-tokenizer")
            elif stage == "prepared":
                from external_workflow.data import prepare
                prepare(work)
            elif stage == "legacy-probe":
                from external_workflow.models import legacy_probe
                legacy_probe(work)
            elif stage in ("student", "teacher"):
                from external_workflow.models import export
                export(work, stage)
            elif stage.endswith("-validation"):
                from external_workflow.evaluation import evaluate
                evaluate(work, stage.split("-")[0], args.batch_size)
            elif stage == "quality":
                from external_workflow.evaluation import quality
                quality(work)
            elif stage == "smoke":
                from external_workflow.smoke import run as smoke
                smoke(work)
        except Exception as error:
            torch = sys.modules.get("torch")
            if torch is not None and isinstance(error, torch.cuda.OutOfMemoryError):
                atomic_json(report, {"status": "cuda_oom", "stage": args.stage,
                    "batch_size": args.batch_size, "definition_sha256": digest(run["definition"]), "error": str(error)})
                raise SystemExit(OOM_EXIT)
            raise


if __name__ == "__main__":
    main()
