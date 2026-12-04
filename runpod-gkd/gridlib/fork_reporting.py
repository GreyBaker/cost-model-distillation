"""Model-free tick-task reporting for historical forks or independent cells.

Endpoint accounting describes a path; campaign accounting describes work actually
committed by each task. Historical fork endpoint paths must never be summed;
independent-cell paths have no inherited prefix and can be summed.
"""
from __future__ import annotations

import csv
import io
import json
import math
import os
from pathlib import Path
import uuid

from . import fork_schedule as schedule
from .reporting import records
from .shared import atomic_json, read_json, sha256


def _json(path):
    """A status read may race startup or an unfinished metadata write."""
    try:
        value = read_json(path)
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _validate_root(root):
    # This module is also callable directly, without the CLI's global recipe
    # dispatcher having been configured first.
    bound = _json(root / "binding.json")
    schedule.require_design(bound)
    if (root / "cells").exists():
        raise ValueError("Old independent-cell directories require a NEW grid directory")
    return bound


def _atomic_text(path, text):
    # sftlib.core exposes atomic_json, but no atomic text/bytes helper.
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("x", encoding="utf-8", newline="") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _evaluation(owner):
    pointer = _json(owner / "latest_evaluation.json")
    if not isinstance(pointer.get("path"), str) or not pointer["path"]:
        return {}, {}
    output = Path(pointer["path"])
    if not output.is_absolute():
        output = owner / output
    return _json(output / "metrics.json"), _json(output / "COMPLETE.json")


def _seconds(value):
    return value if isinstance(value, (int, float)) and math.isfinite(value) else 0.0


def _events(directory):
    return [event for path in sorted((directory / "sessions").glob("*.jsonl"))
            for event in records(path) if isinstance(event, dict)]


def summary(root, end_points=320_000, *, task_schedule=schedule):
    """Write display-only metadata reports; checkpoint audits belong elsewhere."""
    schedule = task_schedule
    independent = schedule.DESIGN["kind"] == "independent-batch-gkd-cooldown-320k-v2"
    root = Path(root)
    if independent:
        schedule.validate_root(root)
    else:
        _validate_root(root)
    scope = schedule.campaign(end_points)
    stages = [row for row in records(root / "stages.jsonl") if isinstance(row, dict)]
    baseline_metrics, _ = _evaluation(root / "baseline")
    baseline = {
        "status": baseline_metrics.get("status", "pending"),
        "training_seconds": 0,
        "training_time_scope": "No additional GKD; prior SFT preparation time is external.",
        "evaluation_seconds": baseline_metrics.get("evaluation_seconds"),
        "scores": baseline_metrics.get("scores", {}),
    }
    task_data = {}
    committed = 0.0
    for task in schedule.tasks():
        owner = schedule.training_directory(root, task)
        run = _json(owner / "run.json")
        training = _json(owner / "training_summary.json")
        task_data[task["id"]] = (run, training, _events(owner))
        # A worker can be killed after snapshot publication but before writing
        # its display summary. Completed DAG nodes are then skipped on resume,
        # so prefer the latest immutable accounting over a stale summary.
        accounting = [(training, False)]
        if task["kind"] == "trunk":
            owners = [schedule.fork_directory(root, task["on_policy_percent"], nominal)
                      for nominal in schedule.DESIGN["fork_points"]]
        else:
            owners = [schedule.evaluation_directory(
                root, schedule.milestone(task["on_policy_percent"], task["budget_points"]))]
        accounting += [(_json(path / "snapshot.json").get("accounting", {}), True) for path in owners]
        candidates = [(state, immutable) for state, immutable in accounting
                      if isinstance(state, dict) and "training_seconds" in state]
        if not candidates:
            continue
        latest, _ = max(candidates, key=lambda item: (item[0].get("step", -1), item[1]))
        parent = run.get("parent") or {}
        # A branch summary is cumulative. Without its parent metadata we cannot
        # safely turn it into an incremental campaign cost during startup.
        if task["kind"] == "cooldown" and not isinstance(parent.get("accounting"), dict):
            continue
        parent_seconds = (_seconds(parent.get("accounting", {}).get("training_seconds"))
                          if task["kind"] == "cooldown" else 0.0)
        committed += max(0.0, _seconds(latest["training_seconds"]) - parent_seconds)

    rows = []
    for item in schedule.active_milestones(end_points):
        owner = schedule.evaluation_directory(root, item)
        run, training_summary, branch_events = task_data[item["task_id"]]
        snapshot = _json(owner / "snapshot.json")
        accounting = snapshot.get("accounting")
        retained = isinstance(accounting, dict) and bool(accounting)
        training = accounting if retained else training_summary
        evaluation, evaluation_marker = _evaluation(owner)
        config = run.get("config") or {}
        metadata = _json(owner / "checkpoint" / "metadata.json")
        microbatch = (metadata.get("execution_config") or {}).get("microbatch",
                                                                 config.get("microbatch"))
        start_step = item["start_step"]
        trunk_events = [] if independent else task_data[item["trajectory_id"]][2]
        events = [event for event in trunk_events if event.get("step", 0) <= start_step]
        events += [event for event in branch_events
                   if event.get("step", 0) <= item["updates"]]
        sessions = [event["microbatch"]
                    for event in sorted(events, key=lambda event: event.get("unix_time", 0))
                    if event.get("event") == "initialized" and "microbatch" in event]
        own_stages = [event for event in stages
                      if event.get("cell") in (item["id"], item["task_id"])]
        train_wall = sum(_seconds(event.get("seconds")) for event in own_stages
                         if event.get("operation") == "train")
        eval_wall = sum(_seconds(event.get("seconds")) for event in own_stages
                        if event.get("operation") == "evaluate")
        if retained:
            status = ("complete" if evaluation.get("status") == "complete"
                      and evaluation_marker.get("n") == evaluation.get("n")
                      and evaluation_marker.get("identity") else "trained")
        elif training_summary.get("status") in ("complete", "trained"):
            # Trained is useful status, but never claim an evaluated endpoint
            # without its permanent snapshot, even if an evaluation pointer exists.
            status = "trained"
        else:
            status = training_summary.get("status", "pending")
        r2 = evaluation.get("scores", {}).get("rouge2")
        baseline_r2 = baseline["scores"].get("rouge2")
        row = {
            "cell": item["id"], "task_id": item["task_id"],
            "trajectory_id": item["trajectory_id"],
            "parent_fork_points": None if independent else item["start_points"],
            "on_policy_percent": item["on_policy_percent"],
            "budget_points": item["budget_points"], "planned_points": item["points"],
            "unspent_points": item["unspent_points"], "status": status,
            "points": training.get("points"), "points_ticks": training.get("points_ticks"),
            "on_policy_examples": training.get("on_policy_examples"),
            "off_policy_examples": training.get("off_policy_examples"),
            "updates": training.get("step"), "source_tokens": training.get("source_tokens"),
            "target_tokens": training.get("target_tokens"), "microbatch": microbatch,
            "session_microbatches": sessions,
            "training_seconds": training.get("training_seconds"),
            "recorded_update_seconds_including_replay": sum(
                _seconds(event.get("training_seconds")) for event in events
                if event.get("event") == "update"),
            "training_wall_seconds": train_wall,
            "evaluation_seconds": evaluation.get("evaluation_seconds"),
            "evaluation_batch_size": (evaluation_marker.get("identity") or {}).get("batch_size"),
            "evaluation_batching_recovery": _json(owner / "evaluation_batching.json") or None,
            "evaluation_wall_seconds": eval_wall,
            "total_stage_wall_seconds": train_wall + eval_wall,
            "rouge1": evaluation.get("scores", {}).get("rouge1"), "rouge2": r2,
            "rouge2_minus_sft": None if r2 is None or baseline_r2 is None else r2 - baseline_r2,
            "rougeL": evaluation.get("scores", {}).get("rougeL"),
        }
        if independent:
            row["online_batch_probability"] = item["on_policy_percent"] / 100
            on = training.get("on_policy_examples", 0)
            off = training.get("off_policy_examples", 0)
            row["realized_online_example_fraction"] = on / (on + off) if on + off else None
        rows.append(row)

    finished_logs = {event["log"] for event in stages if "log" in event}
    unmeasured = [event for event in records(root / "stage_starts.jsonl")
                  if isinstance(event, dict) and event.get("log") not in finished_logs]
    complete = sum(row["status"] == "complete" for row in rows)
    complete_trajectories = sum(
        all(row["status"] == "complete" for row in rows if row["on_policy_percent"] == percent)
        for percent in schedule.PERCENTAGES)
    if independent:
        complete_trajectories = complete
    result = {
        "rows": rows, "baseline": baseline,
        "training_design": schedule.DESIGN, "campaign": scope,
        "evaluation_pilot": _json(root / "evaluation_pilot.json") or None,
        "evaluation_pilot_provenance": [value for path in
                                      sorted((root / "evaluation_pilot_provenance").glob("*.json"))
                                      if (value := _json(path))],
        "evaluation_pilot_wall_seconds": sum(
            _seconds(event.get("seconds")) for event in stages
            if event.get("operation") == "evaluation_pilot"),
        "complete_cells": complete, "complete_milestones": complete,
        "complete_trajectories": complete_trajectories,
        "finished_trajectories": complete_trajectories,
        "campaign_complete": complete == len(rows),
        "pending_evaluations": [row["cell"] for row in rows if row["status"] == "trained"],
        "skipped_trajectories": [], "skipped_milestones": [],
        "unmeasured_interrupted_stages": unmeasured,
        "shared_stage_wall_seconds": sum(_seconds(event.get("seconds")) for event in stages
                                         if event.get("cell") == "shared"),
        "oom_training_recovery": _json(root / "training_batching.json") or None,
        "committed_training_seconds": committed,
        "recorded_training_stage_wall_seconds": sum(
            _seconds(event.get("seconds")) for event in stages
            if event.get("operation") == "train"),
        "time_accounting": (
            "Endpoint training_seconds and example/update/token counts describe the full path, "
            "including its shared trunk prefix and its own cooldown. DO NOT sum endpoint paths. "
            "committed_training_seconds uses each task's newest saved summary or permanent "
            "snapshot accounting, minus run.parent.accounting.training_seconds "
            "(zero parent for trunks), once, "
            "including any saved tasks outside the active endpoint scope. "
            "training_seconds is committed synchronized update time including generation/scoring/backward. "
            "Row training_wall_seconds covers the branch's stages only, NOT its trunk prefix. "
            "Stage wall includes initialization/checkpoint/evaluation and recorded failed attempts. "
            "Shared pilot/baseline/controller overhead is separate; evaluation_pilot_wall_seconds "
            "is part of shared_stage_wall_seconds, not an additional cost. Killed controllers may "
            "leave unmeasured stages. Status is a metadata display, not a checkpoint/hash audit."
        ),
    }
    if independent:
        result["time_accounting"] = (
            "Each endpoint is a separate zero-start training cell; no shared training prefixes. "
            "Online percentages are whole-update selection probabilities, not exact example quotas. "
            "Endpoint committed update times may be summed across distinct cells. "
            "committed_training_seconds counts each cell's newest summary or permanent snapshot once, "
            "including saved cells outside the active endpoint scope. "
            "training_seconds is synchronized committed update time including generation/scoring/backward; "
            "recorded_update_seconds_including_replay also includes logged uncommitted/replayed updates. "
            "Row training_wall_seconds covers that cell's recorded training attempts. Stage wall includes "
            "initialization/checkpoint/evaluation and failed attempts. Shared baseline/runtime overhead is "
            "separate; evaluation_pilot_wall_seconds is a component, not an additional cost. "
            "Killed controllers may leave unmeasured stages. None of these is actual billing. "
            "Status is a metadata display, not a checkpoint/hash audit."
        )
    atomic_json(root / "summary.json", result)
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    _atomic_text(root / "summary.csv", buffer.getvalue())

    def show(value, divisor=1):
        return "—" if value is None else f"{value / divisor:.3f}"

    lines = [
        "# Independent-cell GKD results" if independent else "# Forked-cooldown GKD results", "",
        f"Active endpoint: {end_points:,} nominal points; {complete}/{len(rows)} evaluations complete.",
        ("Every mixture × budget cell starts from the original student at step zero."
         if independent else
         "Each endpoint has an independent 40K cooldown from an immutable shared-trunk fork."), "",
        f"Common SFT baseline R2: **{show(baseline['scores'].get('rouge2'))}**; "
        f"validation minutes: {show(baseline['evaluation_seconds'], 60)}. "
        "Prior SFT training is not charged to GKD.", "",
        f"Campaign committed training minutes (no shared-prefix double counting): "
        f"**{show(committed, 60)}**.", "",
        ("| Cell | Status | R2 | Cell training min | Eval min | Cell/eval stage wall min |"
         if independent else
         "| Cell | Status | R2 | Path training min | Eval min | Branch/eval stage wall min |"),
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    lines.extend(
        f"| {row['cell']} | {row['status']} | {show(row['rouge2'])} | "
        f"{show(row['training_seconds'], 60)} | {show(row['evaluation_seconds'], 60)} | "
        f"{show(row['total_stage_wall_seconds'], 60)} |" for row in rows)
    lines.extend(["", result["time_accounting"], ""])
    _atomic_text(root / "SUMMARY.md", "\n".join(lines))
    return result


def _training_fit(task, start_step, end_step, microbatch, off_seconds, on_seconds):
    """Count homogeneous chunks for every actual update, including short tails."""
    seconds = 0.0
    for step in range(start_step, end_step):
        update = schedule.update(task, step)
        seconds += (math.ceil(update["off"] / microbatch) * off_seconds
                    + math.ceil(update["on"] / microbatch) * on_seconds)
    return seconds


def estimate(root, selected, settings, end_points=320_000):
    """Forecast one shared trunk per mixture plus all active cooldown tasks."""
    root = Path(root)
    _validate_root(root)
    scope = schedule.campaign(end_points)
    from .policy import VALIDATION_N

    baseline, _ = _evaluation(root / "baseline")
    if baseline.get("status") != "complete" or baseline.get("n") != VALIDATION_N:
        raise ValueError("Finish the pilot's full baseline evaluation before estimating the grid")
    mb = selected["microbatch"]
    if type(mb) is not int or mb < 1 or 32 % mb:
        raise ValueError("Pilot microbatch must divide the effective batch of 32")
    off = selected["off_policy"]["mean_update_seconds"] / (32 // mb)
    on = selected["on_policy"]["mean_update_seconds"] / (32 // mb)
    if not all(math.isfinite(value) and value > 0 for value in (off, on)):
        raise ValueError("Invalid saved pilot timing")
    save_time = max(selected[key]["checkpoint_seconds"] for key in ("off_policy", "on_policy"))
    startup = max(0.0, max(
        (selected[key]["wall_seconds"] - selected[key]["checkpoint_seconds"]
         - sum(update["training_seconds"] for update in selected[key]["updates"])
         - selected[key]["resumed_update"]["training_seconds"]) / 2
        for key in ("off_policy", "on_policy")))
    ends = scope["evaluation_points"]
    rows, endpoint_paths = [], []
    for percent in schedule.PERCENTAGES:
        trunk = schedule.trajectory(percent)
        trunk_end = scope["trunk_end_points"]
        trunk_step = schedule.boundary(percent, trunk_end)[2]
        shared_seconds = _training_fit(trunk, 0, trunk_step, mb, off, on)
        task_rows = [{
            "task_id": trunk["id"], "kind": "trunk", "start_step": 0,
            "end_step": trunk_step, "updates": trunk_step,
            "estimated_training_seconds": shared_seconds,
            "recovery_saves_including_initial": 1 + trunk_end // schedule.RECOVERY_POINTS,
            "retained_checkpoints": len(ends), "evaluations": 0,
            "initializations": len(ends),
        }]
        for end in ends:
            branch = schedule.branch(percent, end)
            branch_seconds = _training_fit(branch, branch["start_step"], branch["updates"],
                                           mb, off, on)
            task_rows.append({
                "task_id": branch["id"], "kind": "cooldown",
                "parent_fork_points": branch["start_points"],
                "start_step": branch["start_step"], "end_step": branch["updates"],
                "updates": branch["updates"] - branch["start_step"],
                "estimated_training_seconds": branch_seconds,
                "recovery_saves_including_initial": 1 + schedule.COOLDOWN_POINTS // schedule.RECOVERY_POINTS,
                "retained_checkpoints": 1, "evaluations": 1, "initializations": 1,
            })
            prefix_seconds = _training_fit(trunk, 0, branch["start_step"], mb, off, on)
            item = schedule.milestone(percent, end)
            endpoint_paths.append({
                "cell": item["id"], "task_id": branch["id"],
                "on_policy_percent": percent, "budget_points": end,
                "parent_fork_points": branch["start_points"],
                "points": item["points"], "points_ticks": item["points_ticks"],
                "updates": item["updates"],
                "estimated_shared_prefix_training_seconds": prefix_seconds,
                "estimated_branch_training_seconds": branch_seconds,
                "estimated_training_seconds": prefix_seconds + branch_seconds,
            })
        for task_row in task_rows:
            saves = task_row["recovery_saves_including_initial"] + task_row["retained_checkpoints"]
            evaluations = task_row["evaluations"]
            initialization_seconds = task_row["initializations"] * startup
            task_row["estimated_checkpoint_seconds"] = saves * save_time
            task_row["estimated_initialization_seconds"] = initialization_seconds
            task_row["estimated_evaluation_seconds"] = evaluations * baseline["evaluation_seconds"]
            task_row["estimated_total_seconds"] = (
                task_row["estimated_training_seconds"] + saves * save_time + initialization_seconds
                + evaluations * baseline.get("wall_seconds", baseline["evaluation_seconds"]))
        branch_seconds = sum(row["estimated_training_seconds"] for row in task_rows[1:])
        rows.append({
            "cell": trunk["id"], "trajectory": trunk["id"], "on_policy_percent": percent,
            "trunk_end_points": trunk_end, "tasks": task_rows,
            "estimated_shared_training_seconds": shared_seconds,
            "estimated_branch_training_seconds": branch_seconds,
            "estimated_training_seconds": shared_seconds + branch_seconds,
            "recovery_saves_including_initial": sum(
                row["recovery_saves_including_initial"] for row in task_rows),
            "retained_checkpoints": sum(row["retained_checkpoints"] for row in task_rows),
            "evaluations": len(ends),
            **{key: sum(row[key] for row in task_rows) for key in (
                "estimated_checkpoint_seconds", "estimated_initialization_seconds",
                "estimated_evaluation_seconds", "estimated_total_seconds")},
        })
    active = _json(root / "training_batching.json").get("microbatch", mb)
    evaluation_pilot = _json(root / "evaluation_pilot.json")
    training_hours = sum(row["estimated_training_seconds"] for row in rows) / 3600
    total_hours = sum(row["estimated_total_seconds"] for row in rows) / 3600
    return {
        "basis": "Saved fit-pilot homogeneous chunk timings and full baseline validation; "
                 "one trunk to the last active fork plus each independent 40K cooldown",
        "training_design": schedule.DESIGN, "campaign": scope, "trajectories": rows,
        "endpoint_paths": endpoint_paths,
        "training_tasks": len(schedule.PERCENTAGES) * (1 + len(ends)),
        "evaluations": len(endpoint_paths),
        "recovery_saves_including_initial": sum(
            row["recovery_saves_including_initial"] for row in rows),
        "retained_fork_checkpoints": len(endpoint_paths),
        "retained_evaluated_checkpoints": len(endpoint_paths),
        "pilot_sha256": sha256(root / "pilot.json") if (root / "pilot.json").is_file() else None,
        "pilot_microbatch": mb, "active_training_microbatch": active,
        "evaluation_pilot_batch": evaluation_pilot.get("batch_size"),
        "evaluation_pilot_sha256": sha256(root / "evaluation_pilot.json")
                                   if (root / "evaluation_pilot.json").is_file() else None,
        "forecast_stale_after_oom": active != mb,
        "training_hours": training_hours, "total_grid_training_hours": training_hours,
        "shared_training_hours": sum(row["estimated_shared_training_seconds"] for row in rows) / 3600,
        "branch_training_hours": sum(row["estimated_branch_training_seconds"] for row in rows) / 3600,
        "evaluation_hours": sum(row["estimated_evaluation_seconds"] for row in rows) / 3600,
        "total_grid_hours": total_hours,
        "estimated_cost_at_2_50_per_hour": total_hours * 2.50,
        "baseline_already_spent_hours": baseline.get("wall_seconds", baseline["evaluation_seconds"]) / 3600,
        "warning": "Full campaign projection, not remaining time, real billing or a mandatory cost cap. "
                   "Endpoint path times include shared prefixes; DO NOT sum endpoint_paths. "
                   "Retained checkpoints count permanent forks and endpoint snapshots; copy time uses "
                   "a pilot save-time proxy. Forced-length pilot and mixed overhead vary; failures, "
                   "replay, storage and pilot costs are excluded. After OOM, timings remain the "
                   "original pilot forecast. Source hashes are provenance only.",
    }
