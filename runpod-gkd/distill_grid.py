"""Opt-in, post-SFT XSum GKD grid. Default is a read-only plan, not execution."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from gridlib import policy, schedule
from gridlib.shared import RunLock, atomic_json, read_json
from sftlib.console import output as display


def main():
    from sftlib.model_verification import FLAG, policy as verification_policy
    selection = argparse.ArgumentParser(add_help=False)
    selection.add_argument(FLAG, action="store_true")
    selected, _ = selection.parse_known_args()
    with verification_policy(selected.skip_model_verification):
        return _main()


def _main():
    # Resolve recipe before importing controllers whose default endpoints depend
    # on it. Fresh roots use independent cells; bound roots keep their recipe.
    selection = argparse.ArgumentParser(add_help=False)
    selection.add_argument("--work-dir", type=Path, default=Path(os.environ.get("GKD_WORK", "work")))
    selection.add_argument("--recipe", choices=schedule.RECIPE_CHOICES, default="auto")
    requested, _ = selection.parse_known_args()
    schedule.configure(requested.recipe, requested.work_dir.expanduser().resolve())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-model-verification", action="store_true",
                        help="Trust completed canonical model weight files; training checkpoints remain fully verified")
    parser.add_argument("--recipe", choices=schedule.RECIPE_CHOICES, default="auto",
                        help="Fresh auto uses independent320 (each cell from zero, off=1/on=1.2); "
                             "auto preserves bound fork320/legacy160 runs")
    parser.add_argument("--work-dir", type=Path, default=Path(os.environ.get("GKD_WORK", "work")))
    parser.add_argument("--sft-work", type=Path, default=Path(os.environ.get("SFT_WORK", "../runpod-sft/work")))
    parser.add_argument("--settings", type=Path, default=policy.ROOT / "settings.json")
    parser.add_argument("--json", action="store_true", help="JSON for plan/summary/estimate/audit reports")
    parser.add_argument("--end-points", type=int, choices=schedule.EVALUATION_POINTS,
                        default=schedule.DEFAULT_END_POINTS,
                        help="Active endpoint within the selected immutable recipe")
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("plan", help="Read-only grid/count/runtime scenarios; no ML imports")
    commands.add_parser("estimate", help="DEPRECATED: read-only forecast for historical measured pilots only")
    run = commands.add_parser("run", help="ON POD: bind, use saved/fixed batches, validate, train/resume and audit; no pilots/forecast")
    run.add_argument("--accept-estimate", action="store_true", help=argparse.SUPPRESS)
    commands.add_parser("summary", help="Write JSON/CSV/Markdown summary without ML imports")
    commands.add_parser("audit", help="Offline final-grid hashes/counts/coverage audit; no ML imports")
    for name in ("_train", "_evaluate", "_pilot", "_evaluation_pilot", "_runtime"):
        worker = commands.add_parser(name, help=argparse.SUPPRESS)
        worker.add_argument("--cell")
        worker.add_argument("--microbatch", type=int)
        worker.add_argument("--online", type=int, choices=[0, 1])
        worker.add_argument("--output", type=Path)
        worker.add_argument("--session-updates", type=int)
        worker.add_argument("--until-points", type=int)
        worker.add_argument("--attempt-result", type=Path)
    args = parser.parse_args()
    operation = args.command or "plan"
    settings = policy.settings(args.settings)
    schedule.configure(schedule.recipe(), args.work_dir.expanduser().resolve(),
                       seed=None if operation == "summary" else settings["seed"])
    if operation == "plan":
        schedule.validate_root(args.work_dir.expanduser().resolve(), allow_new=True)
        display({**policy.plan(args.end_points), "settings": settings}, "Point-budget GKD plan", args.json)
        return
    root, sft_work = args.work_dir.resolve(), args.sft_work.resolve()
    schedule.validate_root(root, allow_new=operation == "run")
    if operation == "summary":
        from gridlib.reporting import summary
        if not root.is_dir():
            raise ValueError("No existing grid work directory")
        with RunLock(root / ".controller.lock"):
            display(summary(root, args.end_points), "Grid results", args.json)
        return
    from gridlib.inputs import binding, separate_work
    separate_work(root, sft_work)
    if operation == "estimate":
        from gridlib.controller import saved_pilot
        from gridlib.reporting import estimate
        # Read only: no locks/directories/files are created and no CUDA is touched.
        bound = binding(root, sft_work, settings, full=False)
        chosen = saved_pilot(root)
        from gridlib.batchpolicy import MODE
        if chosen.get("mode") == MODE:
            raise ValueError("Runtime estimator deprecated: fixed batch selections have no pilot timings. Use summary.")
        display(estimate(root, chosen, settings, args.end_points), "Historical grid runtime estimate (deprecated)", args.json)
        return
    lock_name = ".worker.lock" if operation.startswith("_") else ".controller.lock"
    with RunLock(root / lock_name):
        bound = binding(root, sft_work, settings, create=operation == "run", full=operation == "run")
        if operation.startswith("_"):
            from sftlib.core import configure_local_storage
            configure_local_storage(root)
        if operation == "audit":
            from gridlib.audit import audit
            result = audit(root, bound, args.end_points)
            atomic_json(root / "audit.json", result)
            display(result, "Grid integrity audit", args.json)
        elif operation == "run":
            from gridlib.controller import run
            from sftlib.core import configure_local_storage
            configure_local_storage(root)
            from sftlib.model_verification import enabled
            from gridlib.engine import append
            append(root / "verification_policy.jsonl", {
                "skip_model_verification": enabled(),
                "scope": "completed canonical model weights only; state, metadata and fresh artifacts fully verified"})
            if enabled():
                from sftlib.console import message
                message("WARNING: trusting cached model weights by identity/size; same-size changes are not detected.")
            try:
                run(root, bound, args.settings.resolve(), args.end_points)
            except BaseException as error:
                atomic_json(root / "status.json", {"status": "failed", "error": str(error)})
                raise
        elif operation == "_runtime":
            from gridlib.backend import runtime
            _, info = runtime(settings)
            atomic_json(root / "runtime.json", info)
        elif operation == "_pilot":
            from gridlib.engine import pilot_worker
            if args.microbatch not in settings["pilot_microbatches"] or args.online is None or args.output is None:
                raise ValueError("Explicit pilot worker arguments required")
            pilot_worker(root, bound, args.microbatch, bool(args.online), args.output.resolve())
        elif operation == "_evaluation_pilot":
            from gridlib.controller import saved_pilot
            from gridlib.evalpilot import worker
            if args.microbatch is None or args.output is None:
                raise ValueError("Explicit evaluation-pilot batch and output required")
            output = args.output.resolve()
            if not output.is_relative_to(root / "evaluation_pilots"):
                raise ValueError("Evaluation-pilot results must stay in this grid's evaluation_pilots directory")
            worker(root, bound, saved_pilot(root), args.microbatch, output)
        elif operation in ("_train", "_evaluate"):
            from gridlib.controller import saved_pilot
            from gridlib.recovery import (OOM_EXIT_CODE, evaluation_microbatch, training_microbatch)
            selected = saved_pilot(root)
            if operation == "_train" and schedule.is_forked():
                from gridlib.fork_schedule import tasks
                candidates = tasks()
            else:
                candidates = schedule.trajectories() if operation == "_train" else schedule.milestones()
            item = next((x for x in candidates if x["id"] == args.cell), None)
            if item is None and not (operation == "_evaluate" and args.cell == "baseline"):
                raise ValueError("Explicit grid cell required")
            if args.attempt_result is not None and not args.attempt_result.resolve().is_relative_to(root / "attempts"):
                raise ValueError("Attempt reports must stay inside this grid's attempts directory")
            actual_batch = (training_microbatch(root, selected) if operation == "_train"
                            else evaluation_microbatch(root, bound, item, selected))
            if args.microbatch is not None and args.microbatch != actual_batch:
                raise ValueError("Worker microbatch differs from the recorded active batching policy")
            import torch
            try:
                if operation == "_train":
                    from gridlib.engine import train
                    if args.session_updates is not None and args.session_updates < 1:
                        raise ValueError("Session pilot update cap must be positive")
                    target = args.until_points
                    if target is None:
                        if schedule.is_independent():
                            target = item["budget_points"]
                        elif schedule.is_forked():
                            target = (item["budget_points"] if item["kind"] == "cooldown"
                                      else schedule.campaign(args.end_points)["trunk_end_points"])
                        else:
                            target = args.end_points
                    train(root, bound, item, selected, args.session_updates, microbatch=actual_batch,
                          until_points=target)
                else:
                    from gridlib.evaluation import evaluate
                    if args.output is None:
                        raise ValueError("Explicit evaluation output required")
                    output = args.output.resolve()
                    owner = schedule.evaluation_directory(root, item)
                    if not output.is_relative_to(owner):
                        raise ValueError("Evaluation must stay within its own cell/baseline directory")
                    evaluate(root, bound, item, selected, output)
                    atomic_json(owner / "latest_evaluation.json", {"path": str(output)})
            except torch.cuda.OutOfMemoryError as error:
                if args.attempt_result is None:
                    raise
                atomic_json(args.attempt_result.resolve(),
                            {"status": "cuda_oom", "operation": operation[1:], "cell": args.cell,
                             "microbatch": actual_batch, "error": str(error)})
                raise SystemExit(OOM_EXIT_CODE)


if __name__ == "__main__":
    main()
