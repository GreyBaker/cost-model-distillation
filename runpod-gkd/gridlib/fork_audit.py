"""Full endpoint coverage and immutable trunk lineage, independent of quality."""
from pathlib import Path

from . import fork_schedule as fs, evaluation
from .audit import prediction_audit
from .shared import read_json


def audit(root, bound, end_points=fs.DEFAULT_END_POINTS):
    from .controller import saved_pilot
    from .fork_engine import verify_fork, verify_snapshot, latest_restart
    fs.require_design(bound)
    selected = saved_pilot(root)
    output = Path(read_json(root / "baseline/latest_evaluation.json")["path"])
    evaluation.verify(output, evaluation.identity(root, bound, None, selected))
    expected = prediction_audit(output)
    forks, cells = [], []
    for percent in fs.PERCENTAGES:
        latest_restart(root, bound, fs.trajectory(percent), selected)
        for endpoint in fs.evaluation_points(end_points):
            nominal = endpoint - fs.COOLDOWN_POINTS
            _, record = verify_fork(root, bound, percent, nominal, selected)
            forks.append({"mixture": percent, "nominal_points": nominal,
                          "checkpoint_complete_sha256": record["checkpoint_complete_sha256"]})
            item = fs.milestone(percent, endpoint)
            verify_snapshot(root, bound, item, selected)
            owner = fs.evaluation_directory(root, item)
            output = Path(read_json(owner / "latest_evaluation.json")["path"])
            evaluation.verify(output, evaluation.identity(root, bound, item, selected))
            prediction_audit(output, expected)
            cells.append(item["id"])
    return {"status": "pass", "cells": cells, "forks": forks, "validation_n": len(expected),
            "campaign": fs.campaign(end_points), "training_design": fs.DESIGN, "skipped": [],
            "checks": ["full endpoint coverage without skips", "immutable trunk fork hashes",
                       "branch parent identity", "exact integer ticks/mixtures/cursors",
                       "full-state checkpoint hashes", "common validation IDs/references",
                       "saved score and EOS/cap/empty accounting"],
            "limitations": "No ROUGE recomputation, cross-seed robustness or bitwise CUDA restart claim."}
