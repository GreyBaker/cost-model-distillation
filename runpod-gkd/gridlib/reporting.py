"""Model-free reporting of independent cells and disjoint campaign costs."""
from __future__ import annotations

import csv
import io
import json
import math
import os
from pathlib import Path
import uuid

from . import schedule
from .shared import atomic_json, read_json


def records(path):
    if not path.exists():
        return []
    result = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            try:
                result.append(json.loads(line))
            except json.JSONDecodeError:
                if stream.read().strip():  # Only a torn final append is tolerated.
                    raise
    return result


def _json(path):
    try:
        value = read_json(path)
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _evaluation(owner):
    pointer = _json(owner / "latest_evaluation.json")
    if not pointer.get("path"):
        return {}, {}
    output = Path(pointer["path"])
    if not output.is_absolute():
        output = owner / output
    return _json(output / "metrics.json"), _json(output / "COMPLETE.json")


def _seconds(value):
    return value if isinstance(value, (int, float)) and math.isfinite(value) else 0.0


def _atomic_text(path, text):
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


def validation_results(root, bound):
    """Keep original external-pair measurements prominent beside grid outputs."""
    inputs = bound.get("inputs", {})
    if inputs.get("kind") == "validated-external-pair-v1":
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "runpod-external-teacher"))
        from external_workflow.evaluation import write_validation_results
        return write_validation_results(Path(inputs["sft_work"]).parent, output=root)


def summary(root, end_points=schedule.DEFAULT_END_POINTS):
    root = Path(root)
    schedule.configure(root)
    validation_results(root, _json(root / "binding.json"))
    stages = records(root / "stages.jsonl")
    baseline_metrics, _ = _evaluation(root / "baseline")
    baseline = {"status": baseline_metrics.get("status", "pending"), "scores": baseline_metrics.get("scores", {})}
    task_data, committed = {}, 0.0
    for task in schedule.tasks():
        owner = schedule.training_directory(root, task)
        item = schedule.milestone(task["on_policy_percent"], task["budget_points"])
        endpoint = schedule.evaluation_directory(root, item)
        saved = _json(owner / "training_summary.json")
        snapshot = _json(endpoint / "snapshot.json").get("accounting", {})
        latest = max((saved, snapshot), key=lambda state: (state.get("step", -1), state is snapshot))
        committed += _seconds(latest.get("training_seconds"))
        task_data[task["id"]] = (saved, snapshot)
    rows = []
    for item in schedule.active_milestones(end_points):
        owner = schedule.evaluation_directory(root, item)
        saved, snapshot = task_data[item["id"]]
        training = snapshot or saved
        metrics, marker = _evaluation(owner)
        status = saved.get("status", "pending")
        if snapshot:
            status = ("complete" if metrics.get("status") == "complete"
                      and marker.get("n") == metrics.get("n") and marker.get("identity") else "trained")
        elif status == "complete":
            status = "trained"  # No complete evaluation without a retained checkpoint.
        own = [event for event in stages if event.get("cell") == item["id"]]
        train_wall = sum(_seconds(event.get("seconds")) for event in own if event.get("operation") == "train")
        eval_wall = sum(_seconds(event.get("seconds")) for event in own if event.get("operation") == "evaluate")
        on, off = training.get("on_policy_examples", 0), training.get("off_policy_examples", 0)
        r2, base_r2 = metrics.get("scores", {}).get("rouge2"), baseline["scores"].get("rouge2")
        rows.append({
            "on_policy_percent": item["on_policy_percent"],
            "realized_online_example_fraction": on / (on + off) if on + off else None,
            "budget_points": item["budget_points"], "status": status,
            "points": training.get("points"), "points_ticks": training.get("points_ticks"),
            "on_policy_examples": training.get("on_policy_examples"),
            "off_policy_examples": training.get("off_policy_examples"), "updates": training.get("step"),
            "training_seconds": training.get("training_seconds"),
            "training_wall_seconds": train_wall, "total_stage_wall_seconds": train_wall + eval_wall,
            "rouge1": metrics.get("scores", {}).get("rouge1"), "rouge2": r2,
            "rouge2_minus_sft": None if r2 is None or base_r2 is None else r2 - base_r2,
            "rougeL": metrics.get("scores", {}).get("rougeL"),
        })
    complete = sum(row["status"] == "complete" for row in rows)
    finished_logs = {event.get("log") for event in stages}
    result = {
        "rows": rows, "baseline": baseline, "training_design": schedule.DESIGN,
        "campaign": schedule.campaign(end_points), "complete_cells": complete,
        "complete_milestones": complete, "complete_trajectories": complete,
        "campaign_complete": complete == len(rows), "committed_training_seconds": committed,
        "recorded_training_stage_wall_seconds": sum(_seconds(event.get("seconds")) for event in stages
                                                   if event.get("operation") == "train"),
        "shared_stage_wall_seconds": sum(_seconds(event.get("seconds")) for event in stages
                                         if event.get("cell") == "shared"),
        "unmeasured_interrupted_stages": [event for event in records(root / "stage_starts.jsonl")
                                         if event.get("log") not in finished_logs],
        "time_accounting": "Distinct zero-start cells' committed update times may be summed. "
                           "Each newest summary/permanent snapshot is counted once, including cells outside scope. "
                           "Online percentages are batch-selection probabilities, not exact example quotas. "
                           "Update time includes synchronized generation/scoring/backward and timed host preparation. "
                           "Logged replay, stage wall and shared baseline/runtime overhead are separate. "
                           "None of these is actual billing. Status is metadata display, not a hash audit.",
    }
    atomic_json(root / "summary.json", result)
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    _atomic_text(root / "summary.csv", buffer.getvalue())
    lines = ["# Independent GKD results", "", f"Complete evaluations: {complete}/{len(rows)}", "",
             "| Online % | Budget points | Status | R2 | Update hours |",
             "| ---: | ---: | --- | ---: | ---: |"]
    for row in rows:
        score = "—" if row["rouge2"] is None else f"{row['rouge2']:.4f}"
        hours = "—" if row["training_seconds"] is None else f"{row['training_seconds'] / 3600:.4f}"
        lines.append(f"| {row['on_policy_percent']} | {row['budget_points']} | {row['status']} | {score} | {hours} |")
    _atomic_text(root / "SUMMARY.md", "\n".join([*lines, "", result["time_accounting"], ""]))
    return result
