"""Read-only planner for the implemented external_teacher.py workflow."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path, PurePosixPath
import re
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "runpod-gkd"))
from gridlib import schedule
from external_workflow.sources import STUDENT_MODES, lock_path, student_label, weight_file


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate(scheme, locked):
    require(scheme["status"] == "implemented", "Invalid workflow implementation status")
    require(scheme["default_student"] == "restored", "Our student is the default; alternate mode must be explicit")
    require(scheme["accounting"]["local_sft_updates"] == 0, "This scheme must not perform local SFT")
    require(scheme["validation"]["periodic_greedy_monitor"] is False, "No periodic greedy monitor")
    require(scheme["compatibility"]["grid_smoke_update_and_resume_required"] is False,
            "Disposable GKD smoke/restart checks are development-only")
    require(scheme["validation"]["operator_approval_before_binding"] is False
            and scheme["grid"]["estimate_approval_required"] is False,
            "The explicit run command must execute without manual approval pauses")
    grid = scheme["grid"]
    # scheme.json describes the frozen external-pair workflow, including its
    # historical grid metadata. A different operational grid must not rewrite it.
    design = schedule.LEGACY_DESIGN
    require(grid["training_design"] == design["kind"], "Grid/LR recipe changed")
    for key in ("lr_horizon", "lr_warmup_points", "lr_cooldown_begin_points", "lr_cooldown_end_points"):
        require(grid[key] == design[key], "Grid LR schedule changed")
    require(grid["evaluation_points"] == design["evaluation_points"], "Grid milestones changed")
    require(grid["default_end_points"] == design["final_points"], "Default campaign endpoint changed")
    require(grid["final_points"] == design["final_points"]
            and grid["recovery_every_points"] == schedule.RECOVERY_POINTS,
            "Continuous trajectory/recovery horizon changed")
    require(grid["on_policy_percentages"] == [0, 25, 50, 75, 100], "Grid mixture axis changed")
    require(grid["effective_batch"] == 32, "Grid batch must stay 32, not teacher SFT batch128")
    require(grid["off_policy_point_cost"] == 1 and grid["on_policy_point_cost"] == 2, "Point costs changed")
    require(grid["training_temperature"] == grid["loss_temperature"] == 1, "Temperatures must remain 1")
    require(grid["loss"] == "forward_kl_teacher_to_student", "Grid objective changed")
    require(scheme["validation"]["count"] == locked["evaluation_data"]["counts"]["validation"] == 11332,
            "Validation coverage changed")
    require(locked["evaluation_data"]["counts"]["train"] == 204045, "Training coverage changed")
    for label, source in [*locked["models"].items(), ("data", locked["evaluation_data"])]:
        require(re.fullmatch(r"[a-f0-9]{40}", source["revision"]) is not None,
                f"{label}: immutable commit required, not a branch")
        seen = set()
        for item in source["files"]:
            name = item["path"]
            path = PurePosixPath(name)
            require(not path.is_absolute() and ".." not in path.parts and "\\" not in name
                    and ":" not in name and name not in ("", ".") and name not in seen,
                    f"{label}: unsafe or repeated file name")
            seen.add(name)
            require(type(item["bytes"]) is int and item["bytes"] > 0, f"{label}: invalid byte count")
            keys = [key for key in ("sha256", "git_blob_sha1") if key in item]
            require(len(keys) == 1, f"{label}: declare exactly one known source hash")
            key = keys[0]
            require(re.fullmatch(r"[a-f0-9]{" + str(64 if key == "sha256" else 40) + "}", item[key]) is not None,
                    f"{label}: invalid {key}")
        if label != "data":
            # Existing locks retain their exact bytes and safetensors-only meaning.
            # Alternate formats must explicitly name both the format and file;
            # never infer a .bin source or fall back to another remote artifact.
            weight_filename = weight_file(source)
            weight_files = {name for name in seen if name.endswith((".safetensors", ".bin"))
                            or name.endswith((".safetensors.index.json", ".bin.index.json"))}
            require(weight_files == {weight_filename}, f"{label}: ambiguous or missing weight source")
            tokenizer_files = source.get("tokenizer_files", ["tokenizer.json"])
            require(isinstance(tokenizer_files, list) and tokenizer_files
                    and all(isinstance(name, str) for name in tokenizer_files),
                    f"{label}: invalid tokenizer asset declaration")
            require(len(set(tokenizer_files)) == len(tokenizer_files) and "tokenizer.json" in tokenizer_files,
                    f"{label}: incomplete or repeated tokenizer asset declaration")
            require({"config.json", weight_filename, *tokenizer_files} <= seen,
                    f"{label}: incomplete model source manifest")
    require(scheme["runtime"]["grid_transformers"] == locked["models"]["teacher"]["saved_transformers_version"],
            "Default native environment must match the public teacher export")
    return scheme, locked


def grid_cells(grid):
    return schedule.active_milestones(grid["default_end_points"])


def build(student="restored", *, recipe="legacy160", grid_work=None, settings_path=None):
    """Direct callers retain the legacy plan; CLI callers explicitly request auto."""
    previous = schedule.recipe()
    from gridlib import policy
    previous_seed = (schedule.trajectory(0)["selection_seed"] - 3) if schedule.is_independent() else None
    try:
        seed = policy.settings(settings_path)["seed"] if settings_path is not None else None
        schedule.configure(recipe, None if grid_work is None else Path(grid_work).expanduser().resolve(), seed=seed)
        if grid_work is not None:
            schedule.validate_root(Path(grid_work).expanduser().resolve(), allow_new=True)
        return _build(student)
    finally:
        schedule.configure(previous, seed=previous_seed)


def _build(student):
    label = student_label(student)
    scheme, locked = validate(read(ROOT / "scheme.json"), read(lock_path(student, ROOT)))
    stages = [
        "preflight_owned_one_disk_paths_and_peak_space",
        "verify_existing_isolated_native_5_20_2_environment",
    ]
    if student == "restored":
        stages += ["verify_copied_complete_100k_student_read_only",
                   "verify_existing_isolated_4_57_6_student_reference_environment"]
    stages += ["download_and_verify_locked_teacher_sources"]
    if student == "public":
        stages += ["download_and_verify_locked_public_student_sources"]
    if student == "weak":
        stages += ["download_and_verify_locked_weak_student_sources"]
    if student == "pki":
        stages += ["download_and_verify_locked_pki_student_sources"]
    stages += [
        "audit_native_tensor_aliases_scaling_and_loading_diagnostics",
        "audit_token_ids_normalization_and_data_tokenization",
        "verify_or_prepare_full_official_train_and_validation",
    ]
    if student == "restored":
        stages += ["compare_legacy_and_native_student_logits_gradients_and_parameter_aliases"]
    stages += [
        "verify_native_fp32_student_and_bf16_teacher_serialization",
        "full_11332_teacher_and_student_validation_and_paired_difference",
        "display_informational_quality_and_verify_technical_integrity",
        "publish_honest_external_pair_manifest_atomically",
        "bind_new_grid_through_required_external_pair_adapter",
        "record_actual_runtime_and_use_saved_or_fixed_training_batch_32",
        "use_saved_or_fixed_evaluation_batch_600_and_full_baseline",
        "continue_without_pilots_or_runtime_forecast",
        "train_5_continuous_mixtures_through_160k_with_25_retained_evaluated_prefixes",
        "audit_hashes_points_predictions_and_download_outputs",
    ]
    cells = schedule.active_milestones() if schedule.uses_tick_tasks() else grid_cells(scheme["grid"])
    trajectories = (schedule.trajectories() if schedule.uses_tick_tasks() else
                    [schedule.milestone(percent, schedule.DEFAULT_END_POINTS) for percent in schedule.PERCENTAGES])
    selected = locked["models"][label] if label is not None else {
        "kind": "restored_local_sft", "source": scheme["storage"]["restored_student_source"],
        "pin": "verify the complete copied role, original run, checkpoint/export/data/evaluation hashes",
    }
    command = (f"external_teacher.py --student {student} run" if student in ("weak", "pki")
               else "external_teacher.py run")
    if schedule.is_forked():
        stages[-2] = "train_5_shared_trunks_and_15_isolated_40k_cooldowns_with_15_evaluated_endpoints"
        command = f"external_teacher.py --student {student} --grid-recipe {schedule.recipe()} run"
    elif schedule.is_independent():
        stages[-2] = "train_15_independent_mixture_budget_cells_from_original_student_at_step_zero"
        command = f"external_teacher.py --student {student} --grid-recipe independent320 run"
    result = {
        "status": "implemented_gpu_validation_required",
        "operation": "read-only plan; no downloads, ML imports, CUDA, training, setup or writes",
        "teacher": {key: locked["models"]["teacher"][key] for key in
                    ("repo_id", "revision", "publisher_reported_sft_steps", "publisher_reported_validation_rouge2")},
        "student_mode": student, "student": selected,
        "local_sft_updates": 0, "periodic_greedy_monitor": False,
        "native_transformers": scheme["runtime"]["grid_transformers"],
        "stages": stages, "grid_cells": cells, "training_design": schedule.DESIGN,
        "grid_trajectories": trajectories,
        "campaign": schedule.campaign(),
        "execution": {"command": command, "manual_stage_or_pilot_commands": False,
                       "manual_approval_pauses": False, "automatic_calibration": False,
                       "runtime_forecast": False},
        "development": {"smoke_command": "external_teacher.py dev-smoke", "included_in_standard_run": False},
        "grid_totals": {"cells": len(cells), "training_trajectories": len(trajectories), **{
            key: sum(item[key] for item in trajectories) for key in
            ("points", "examples", "on_policy_examples", "off_policy_examples", "updates", "unspent_points")}},
        "implementation_required": [],
        "warning": f"Use {command} in the isolated native environment, not the local-SFT pipeline. "
                   "No GPU compatibility/quality claim is made by this plan: the real run enforces validation "
                    "and technical integrity checks before training. Explicit run authorizes the full experiment.",
    }
    from gridlib.batchpolicy import plan as batch_plan
    result["batch_policy"] = batch_plan()
    if schedule.uses_tick_tasks():
        if schedule.is_independent():
            runtime_tasks = schedule.trajectories()
        else:
            from gridlib.fork_schedule import tasks
            runtime_tasks = tasks()
        # Endpoint counters include the inherited prefix. Count only work
        # actually executed by each task, never the prefix again per branch.
        totals = {key: 0 for key in ("points_ticks", "examples", "on_policy_examples",
                                    "off_policy_examples", "updates")}
        for item in runtime_tasks:
            start = schedule.accounting(item, item["start_step"])
            end = schedule.accounting(item, item["updates"])
            totals["points_ticks"] += end["points_ticks"] - start["points_ticks"]
            totals["examples"] += end["cursor"] - start["cursor"]
            totals["updates"] += end["step"] - start["step"]
            for key in ("on_policy_examples", "off_policy_examples"):
                totals[key] += end[key] - start[key]
        totals["points"] = totals["points_ticks"] / schedule.DESIGN["point_ticks"]["per_point"]
        result["grid_recipe"] = schedule.recipe()
        result["grid_training_tasks"] = runtime_tasks
        if schedule.is_independent():
            result["batch_selection"] = {
                "unit": "entire optimizer update including all accumulation microbatches",
                "policy": "one independent Bernoulli draw per update",
                "count_basis": schedule.plan()["count_basis"],
                "warning": "Percentages are selection probabilities, not exact finite-run example fractions.",
            }
        result["grid_totals"] = {
            "cells": len(cells), "training_trajectories": len(trajectories),
            "training_tasks": len(runtime_tasks), **totals,
            "executed_nominal_points": schedule.plan()["total_executed_nominal_points"],
        }
        fork_count = len(schedule.PERCENTAGES) * len(schedule.DESIGN.get("fork_points", []))
        result["storage"] = {
            "permanent_full_state_trunk_forks": fork_count,
            "permanent_full_state_evaluated_endpoints": len(cells),
            "permanent_full_state_snapshots": fork_count + len(cells),
            "rolling_full_state_checkpoints_max": 2 * len(runtime_tasks),
            "full_state_bytes_allowance_per_student_weight_byte": 2,
            "checkpoint_bytes_per_student_weight_byte": 2 * (
                fork_count + len(cells) + 2 * len(runtime_tasks)) + 10,
            "prepared_tables_and_data_caches_allowance_bytes": 10 * 1024 ** 3,
            "reports_and_miscellaneous_reserve_bytes": 5 * 1024 ** 3,
            "minimum_free_gib_default": 100,
            "basis": "Checkpoint allowance includes model plus optimizer per full state and 10 student-weight "
                     "copies for pilot/transient saves. Sources and canonical models are additional; run computes "
                     "pinned/actual byte sizes and requires max(projected remaining bytes, minimum free space). "
                     "Not a fit guarantee; stage-specific free-space guards still apply.",
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student", choices=STUDENT_MODES, default="restored")
    parser.add_argument("--grid-recipe", choices=schedule.RECIPE_CHOICES, default="auto")
    parser.add_argument("--grid-work", type=Path, default=Path(os.environ.get("GKD_WORK", "external-grid")))
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    result = build(args.student, recipe=args.grid_recipe, grid_work=args.grid_work)
    if args.json:
        print(json.dumps(result, indent=2))
        return
    print("EXTERNAL TEACHER - READ-ONLY PLAN, NOT EXECUTION")
    print(f"Teacher: {result['teacher']['repo_id']} @ {result['teacher']['revision']}")
    print(f"Student: {result['student_mode']} | local SFT updates: 0 | periodic monitor: off")
    print(f"Proposed native Transformers: {result['native_transformers']}")
    for index, stage in enumerate(result["stages"], 1):
        print(f"{index:2}. {stage}")
    print("Grid totals:", json.dumps(result["grid_totals"]))
    print(f"Operational entry point: {result['execution']['command']} (explicit opt-in after setup).")
    print(result["warning"])


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    main()
