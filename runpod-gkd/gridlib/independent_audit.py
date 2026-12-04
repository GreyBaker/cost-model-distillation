"""Full independent-cell checkpoint ownership and complete validation coverage."""
from pathlib import Path

from . import independent_schedule as schedule, evaluation
from .audit import prediction_audit
from .shared import read_json


def audit(root, bound, end_points=schedule.DEFAULT_END_POINTS):
    from .controller import saved_pilot
    from .fork_engine import latest_restart, verify_snapshot
    from .policy import VALIDATION_N
    schedule.validate_root(root)
    schedule.require_design(bound)
    selected = saved_pilot(root)
    baseline = Path(read_json(root / "baseline/latest_evaluation.json")["path"])
    evaluation.verify(baseline, evaluation.identity(root, bound, None, selected))
    expected = prediction_audit(baseline)
    verified = []
    for item in schedule.active_milestones(end_points):
        task = schedule.trajectory(item["on_policy_percent"], item["budget_points"])
        latest_restart(root, bound, task, selected)
        verify_snapshot(root, bound, item, selected)
        owner = schedule.evaluation_directory(root, item)
        output = Path(read_json(owner / "latest_evaluation.json")["path"])
        evaluation.verify(output, evaluation.identity(root, bound, item, selected))
        prediction_audit(output, expected)
        verified.append(item["id"])
    return {
        "status": "pass", "cells": verified, "validation_n": VALIDATION_N,
        "campaign": schedule.campaign(end_points), "training_design": schedule.DESIGN,
        "skipped": [], "skipped_trajectories": [],
        "checks": ["original student initialization with no trained parent",
                   "cell-owned complete full-state restart and endpoint hashes",
                   "seeded whole-batch Bernoulli selection and actual tick/cursor accounting",
                   "complete validation ID/reference agreement",
                   "no duplicates", "reaggregated saved score means/counters", "EOS/cap/empty flags"],
        "limitations": "Does not recompute ROUGE from text or establish GPU restart equivalence/seed robustness. "
                      "Cells reset the same configured seed; they are not seed replications.",
    }
