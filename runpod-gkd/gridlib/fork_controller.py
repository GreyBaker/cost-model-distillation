"""Serial DAG traversal; cooldowns cannot replace or mutate trunk parents."""
from . import fork_schedule as fs
from .shared import atomic_json
from sftlib.console import message


def run_trajectories(root, bound, selected, runner, stop, end_points=fs.DEFAULT_END_POINTS):
    from .controller import check_completed_training, ensure_evaluation
    from .fork_engine import verify_fork
    from .recovery import train_with_recovery
    from .reporting import summary
    fs.require_design(bound)
    for percent in fs.PERCENTAGES:
        for endpoint in fs.evaluation_points(end_points):
            if stop.requested:
                break
            fork = endpoint - fs.COOLDOWN_POINTS
            owner = fs.fork_directory(root, percent, fork)
            if not (owner / "snapshot.json").exists():
                message(f"on{percent:03d}: advance UNCOOLED trunk to {fork:,} points")
                if not train_with_recovery(root, fs.trajectory(percent), selected, runner, until_points=fork):
                    break
            verify_fork(root, bound, percent, fork, selected)
            item = fs.milestone(percent, endpoint)
            if not check_completed_training(root, bound, item, selected):
                message(f"{item['id']}: restore {fork:,} trunk fork; independent 40K cooldown")
                if not train_with_recovery(root, fs.branch(percent, endpoint), selected, runner,
                                           until_points=endpoint):
                    break
                if not check_completed_training(root, bound, item, selected):
                    break
            if not ensure_evaluation(root, bound, item, selected, runner):
                break
            summary(root, end_points)
        else:
            continue
        break
    result = summary(root, end_points)
    atomic_json(root / "status.json", {
        "status": "complete" if result["campaign_complete"] else "paused",
        "campaign": fs.campaign(end_points), "training_design": fs.DESIGN,
        "complete_cells": result["complete_cells"], "complete_milestones": result["complete_cells"],
        "complete_trajectories": result["complete_trajectories"], "skipped_trajectories": []})
