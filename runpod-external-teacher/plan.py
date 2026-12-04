"""Read-only plan for the single supported whole-batch GKD experiment."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "runpod-gkd"))
from gridlib import policy, schedule
from external_workflow.sources import STUDENT_MODES, specifications, student_label


def build(student="restored", *, grid_work=None):
    if grid_work is not None:
        schedule.configure(Path(grid_work).expanduser().resolve())
        schedule.validate_root(Path(grid_work).expanduser().resolve(), allow_new=True)
    sources = specifications(student)
    grid = policy.plan()
    label = student_label(student)
    stages = ["verify_existing_native_environment", "verify_pinned_sources_and_native_model_compatibility",
              "verify_official_data_and_exact_tokenizer_mapping", "verify_fp32_student_bf16_teacher_reload",
              "reuse_or_measure_complete_11332_teacher_and_student_validation",
              "publish_or_verify_approved_pair", "record_grid_runtime_and_fixed_batches_32_600",
              "evaluate_common_baseline", "train_15_zero_start_whole_batch_gkd_cells",
              "evaluate_all_endpoints_and_audit_hashes_counts_predictions"]
    if student == "restored":
        stages.insert(1, "verify_copied_student_and_cross_version_reference_environment")
    return {
        "status": "implemented_gpu_validation_required",
        "operation": "read-only plan; no downloads, ML imports, CUDA or writes",
        "student_mode": student, "student": sources["models"][label] if label else {
            "origin": "verified copied local SFT student", "local_sft_updates": 0},
        "teacher": sources["models"]["teacher"], "native_transformers": "5.20.2",
        "local_sft_updates": 0, "periodic_greedy_monitor": False,
        "settings": policy.settings(), "training_design": schedule.DESIGN,
        "stages": stages, "grid_cells": grid["milestones"], "grid_training_tasks": grid["trajectories"],
        "grid_totals": grid["totals"], "campaign": grid["campaign"], "batch_policy": grid["batch_policy"],
        "execution": {"command": f"external_teacher.py --student {student} run",
                      "manual_stage_or_pilot_commands": False, "manual_approval_pauses": False,
                      "automatic_calibration": False, "runtime_forecast": False},
        "storage": {"permanent_full_state_snapshots": 15, "rolling_full_state_checkpoints_max": 30,
                    "minimum_free_gib_default": 100},
        "warning": f"Use external_teacher.py --student {student} run. "
                   "Explicit run authorizes Pod compute. Reuse the approved pair and a current or fresh grid. "
                   "Old forked/legacy recipes are archives, not supported resume paths. "
                   "The plan makes no GPU fit, throughput or quality claim.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student", choices=STUDENT_MODES, default="restored")
    parser.add_argument("--grid-work", type=Path, default=Path(os.environ.get("GKD_WORK", "external-grid")))
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    result = build(args.student, grid_work=args.grid_work)
    print(json.dumps(result, indent=2) if args.json else "\n".join([*result["stages"], result["warning"]]))


if __name__ == "__main__":
    main()
