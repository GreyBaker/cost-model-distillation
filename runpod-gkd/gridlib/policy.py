"""Fixed experiment constants; importing this module never loads ML or writes files."""
from __future__ import annotations

import copy
from pathlib import Path

from .shared import SFT_CODE, sha256

ROOT = Path(__file__).resolve().parents[1]
VALIDATION_N = 11332
TRAIN_N = 204045
SETTINGS = {
    "seed": 17, "data_seed": 104746, "effective_batch_size": 32, "learning_rate": .001,
    # Retained in immutable settings receipts for existing approved pairs/grids.
    # No pilot/search code consumes these historical fields.
    "pilot_microbatches": [1, 2, 4, 8, 16, 32], "pilot_updates": 3,
    "allocator_fraction": .9, "pilot_reserved_fraction_limit": .85,
    "evaluation_batch_cap": 11332, "evaluation_batch_safety_fraction": .9,
}
# Pair/data identities predate grid allocation. Preserve their exact protocol so
# existing validated inputs remain reusable without rewriting any frozen records.
PAIR_PROTOCOL = {
    "training_generation": "categorical", "training_temperature": 1.0,
    "top_k": 0, "top_p": 1.0, "evaluation_generation": "greedy",
    "loss": "forward_kl_teacher_to_student", "loss_temperature": 1.0,
    "loss_normalization": "token_mean_per_sequence_then_mean_examples",
    "off_policy_prefixes": "human_xsum_references", "dropout": 0.0,
    "prefix": "summarize: ", "max_source_tokens": 1024, "max_target_tokens": 64,
    "point_costs": {"off_policy_example": 1, "on_policy_example": 2},
    "mixture": "exact_fraction_each_update", "budget_policy": "never_exceed",
    "lr_schedule": "5_percent_warmup_75_percent_cooldown_update_point_midpoint",
}
PROTOCOL = {
    **copy.deepcopy(PAIR_PROTOCOL),
    "point_costs": {"off_policy_example": 1, "on_policy_example": 1.2},
    "mixture": "bernoulli_whole_batch_each_optimizer_update",
    "lr_schedule": "independent_cell_16k_warmup_plateau_then_40k_linear_cooldown",
}


def settings():
    return copy.deepcopy(SETTINGS)


def code_signature():
    paths = [ROOT / "distill_grid.py", *sorted((ROOT / "gridlib").glob("*.py")),
             *sorted((SFT_CODE / "sftlib").glob("*.py"))]
    external = ROOT.parent / "runpod-external-teacher"
    paths += [external / "external_teacher.py", *sorted((external / "external_workflow").glob("*.py"))]
    return {p.relative_to(ROOT.parent).as_posix(): sha256(p) for p in paths}


def plan(end_points=None):
    from .schedule import plan as grid_plan
    from .batchpolicy import plan as batch_plan
    return {**grid_plan(**({} if end_points is None else {"end_points": end_points})),
            "batch_policy": batch_plan()}
