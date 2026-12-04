"""Zero-start cells with GKD Algorithm 1's Bernoulli choice per whole update."""
from __future__ import annotations

from functools import lru_cache
import random

FINAL_POINTS = DEFAULT_END_POINTS = 320_000
EVALUATION_POINTS = (80_000, 160_000, FINAL_POINTS)
PERCENTAGES = (0, 25, 50, 75, 100)
RECOVERY_POINTS = 5_000
TICKS_PER_POINT = 10
COOLDOWN_POINTS = 40_000
DESIGN = {
    "kind": "independent-batch-gkd-cooldown-320k-v2",
    "final_points": FINAL_POINTS, "evaluation_points": list(EVALUATION_POINTS),
    "point_ticks": {"per_point": 10, "off_policy_example": 10, "on_policy_example": 12},
    "warmup_points": 16_000, "cooldown_points": COOLDOWN_POINTS,
    "recovery_every_points": RECOVERY_POINTS, "recovery_retention": 2,
    "boundary_policy": "shorten_selected_route_at_or_below_nominal_ticks_without_redrawing",
    "update_policy": "batch_32_except_short_update_at_recovery_boundary",
    "mixture_policy": "one_bernoulli_draw_per_optimizer_update_entire_batch_same_route",
    "selection_rng": "python_random_settings_seed_plus_3_separate_from_chunk_and_generation_rng",
    "initialization_policy": "original_student_fresh_optimizer_cursor_and_rng_at_zero_for_every_cell",
    "resume_policy": "only_this_cells_owned_complete_full_state_including_selection_rng",
}
_selection_seed = 20  # Default settings seed 17 + 3; configure before making tasks.


def set_seed(seed):
    global _selection_seed
    if type(seed) is not int or seed < 0:
        raise ValueError("Invalid GKD selection seed")
    _selection_seed = seed + 3


def require_design(bound):
    if bound.get("training_design") != DESIGN:
        raise ValueError("Whole-batch GKD with off=1/on=1.2 requires a NEW grid directory. Prior 1.3, "
                         "within-update mixture, forked and legacy checkpoints cannot be relabeled.")


def example_ticks(online):
    return DESIGN["point_ticks"]["on_policy_example" if online else "off_policy_example"]


def validate_root(root, *, allow_new=False):
    from .shared import read_json
    path = root / "binding.json"
    if path.is_file():
        bound = read_json(path)
        require_design(bound)
        if any((root / name).exists() for name in ("trajectories", "forks", "cooldowns")):
            raise ValueError("Independent-cell roots cannot contain shared-trunk work; use a NEW grid directory.")
        return bound
    if not allow_new:
        raise ValueError("No independent-cell binding; use run in a NEW grid directory.")
    if root.exists() and any(p.name not in (".controller.lock", ".worker.lock") for p in root.iterdir()):
        raise ValueError("Nonempty work directory without an independent-cell binding; use a NEW grid directory.")
    return None


@lru_cache(maxsize=64)
def _path(percent, endpoint, seed):
    """Model-free replay of actual seeded draws, not expected mixture counts.

    A boundary can leave <12 ticks unspent. If the chosen route cannot fit any
    example there, carry that SAME draw into the next interval (or stop at the
    endpoint). Never redraw to make the cheaper route fit.
    """
    if type(percent) is not int or percent not in PERCENTAGES:
        raise ValueError("Unknown on-policy percentage")
    rng = random.Random(seed)
    state = {"step": 0, "cursor": 0, "points_ticks": 0, "points": 0,
             "on_policy_examples": 0, "off_policy_examples": 0}
    states, specs, bounds = [dict(state)], [], []
    target = RECOVERY_POINTS * TICKS_PER_POINT
    limit = endpoint * TICKS_PER_POINT
    while target <= limit:
        online = rng.random() < percent / 100
        price = example_ticks(online)
        count = min(32, (target - state["points_ticks"]) // price)
        while count == 0 and target <= limit:
            bounds.append((target // TICKS_PER_POINT, state["cursor"], state["step"]))
            target += RECOVERY_POINTS * TICKS_PER_POINT
            count = min(32, (target - state["points_ticks"]) // price)
        if target > limit:
            break
        ticks = count * price
        specs.append({"online": online, "examples": count, "on": count if online else 0,
                      "off": 0 if online else count, "points_ticks": ticks, "points": ticks / TICKS_PER_POINT})
        state = {"step": state["step"] + 1, "cursor": state["cursor"] + count,
                 "points_ticks": state["points_ticks"] + ticks,
                 "points": (state["points_ticks"] + ticks) / TICKS_PER_POINT,
                 "on_policy_examples": state["on_policy_examples"] + (count if online else 0),
                 "off_policy_examples": state["off_policy_examples"] + (0 if online else count)}
        states.append(state)
    return tuple(specs), tuple(states), tuple(bounds)


def trajectory(percent, endpoint=FINAL_POINTS):
    if type(percent) is not int or percent not in PERCENTAGES:
        raise ValueError("Unknown on-policy percentage")
    if type(endpoint) is not int or endpoint not in EVALUATION_POINTS:
        raise ValueError("Independent-cell endpoint must be 80K, 160K or 320K")
    specs, states, _ = _path(percent, endpoint, _selection_seed)
    final = states[-1]
    return {
        "id": f"p{endpoint:07d}_on{percent:03d}",
        "training_design": DESIGN["kind"], "kind": "cell",
        "on_policy_percent": percent, "budget_points": endpoint, "start_points": 0, "start_step": 0,
        "selection_seed": _selection_seed, "updates": len(specs), "examples": final["cursor"],
        **{key: final[key] for key in ("on_policy_examples", "off_policy_examples", "points_ticks", "points")},
        "unspent_points": (endpoint * TICKS_PER_POINT - final["points_ticks"]) / TICKS_PER_POINT,
    }


def branch(percent, endpoint):
    """Endpoint-task adapter for shared checkpoint utilities; never a fork."""
    return trajectory(percent, endpoint)


def tasks():
    return [trajectory(p, end) for p in PERCENTAGES for end in EVALUATION_POINTS]


def trajectories():
    return tasks()


def require_trajectory(item):
    if item != trajectory(item.get("on_policy_percent"), item.get("budget_points")):
        raise ValueError("Foreign/modified whole-batch GKD cell or selection seed")


def accounting(item, step):
    if type(step) is not int or not 0 <= step <= item["updates"]:
        raise ValueError("Invalid batch-selection update count")
    return dict(_path(item["on_policy_percent"], item["budget_points"], item["selection_seed"])[1][step])


def update(item, step):
    if type(step) is not int or not 0 <= step < item["updates"]:
        raise ValueError("No next batch-selection update")
    return dict(_path(item["on_policy_percent"], item["budget_points"], item["selection_seed"])[0][step])


def selection_state(item, step):
    """Verify restored RNG against the task's recorded seed and committed draws."""
    if type(step) is not int or not 0 <= step <= item["updates"]:
        raise ValueError("Invalid selection RNG update count")
    rng = random.Random(item["selection_seed"])
    for _ in range(step):
        rng.random()
    return rng.getstate()


def boundaries(percent):
    return _path(percent, FINAL_POINTS, _selection_seed)[2]


def boundary(percent, nominal):
    if nominal not in range(RECOVERY_POINTS, FINAL_POINTS + 1, RECOVERY_POINTS):
        raise ValueError("Requested point is not a recovery boundary")
    return boundaries(percent)[nominal // RECOVERY_POINTS - 1]


def boundary_steps(percent):
    return tuple(row[2] for row in boundaries(percent))


def groups_after(item, step):
    raise ValueError("Whole-batch GKD has no exact within-update mixture groups; use accounting")


def milestone(percent, nominal):
    task = trajectory(percent, nominal)
    return {**task, "task_id": task["id"], "trajectory_id": task["id"]}


def require_milestone(item):
    if item != milestone(item.get("on_policy_percent"), item.get("budget_points")):
        raise ValueError("Foreign/modified independent endpoint")


def milestones():
    return [milestone(p, end) for p in PERCENTAGES for end in EVALUATION_POINTS]


def evaluation_points(end_points=DEFAULT_END_POINTS):
    if type(end_points) is not int or end_points not in EVALUATION_POINTS:
        raise ValueError("Endpoint must be 80K, 160K or 320K")
    return tuple(end for end in EVALUATION_POINTS if end <= end_points)


def active_milestones(end_points=DEFAULT_END_POINTS):
    return [milestone(p, end) for p in PERCENTAGES for end in evaluation_points(end_points)]


def campaign(end_points=DEFAULT_END_POINTS):
    ends = evaluation_points(end_points)
    return {
        "end_points": end_points, "evaluation_points": list(ends),
        "lr_horizon_nominal_points": "each_cells_own_endpoint",
        "lr_warmup_points": DESIGN["warmup_points"], "cooldown_points": COOLDOWN_POINTS,
        "executed_nominal_points_per_mixture": sum(ends),
        "extension_policy": "train newly requested cells from original student; never continue another cell",
        "resume_policy": DESIGN["resume_policy"], "shared_training_prefixes": False,
    }


def training_directory(root, item):
    require_trajectory(item)
    return root / "cells" / item["id"]


def evaluation_directory(root, item):
    if item is None:
        return root / "baseline"
    require_milestone(item)
    return root / "milestones" / item["id"]


def lr_factor(item, completed_ticks, next_ticks):
    require_trajectory(item)
    if (completed_ticks < 0 or next_ticks <= 0
            or completed_ticks + next_ticks > item["budget_points"] * TICKS_PER_POINT):
        raise ValueError("Learning-rate position outside the cell budget")
    midpoint = (completed_ticks + next_ticks / 2) / TICKS_PER_POINT
    return max(0.0, min(1.0, midpoint / DESIGN["warmup_points"],
                        (item["budget_points"] - midpoint) / COOLDOWN_POINTS))


def plan(end_points=DEFAULT_END_POINTS):
    from .policy import PROTOCOL, VALIDATION_N
    scope = campaign(end_points)
    selected = active_milestones(end_points)
    runs = [trajectory(p, end) for p in PERCENTAGES for end in evaluation_points(end_points)]
    totals = {key: sum(row[key] for row in runs) for key in (
        "points_ticks", "points", "examples", "on_policy_examples", "off_policy_examples", "updates",
        "unspent_points")}
    return {
        "operation": "read-only plan; no ML, network or GPU",
        "protocol": PROTOCOL, "training_design": DESIGN, "campaign": scope,
        "mixtures": list(PERCENTAGES), "milestones": selected, "trajectories": runs,
        "training_tasks": len(runs), "training_trajectories": len(runs),
        "retained_evaluated_checkpoints": len(selected), "retained_fork_checkpoints": 0,
        "validation_generations_including_baseline": VALIDATION_N * (len(selected) + 1),
        "total_executed_nominal_points": len(PERCENTAGES) * scope["executed_nominal_points_per_mixture"],
        "totals": totals, "count_basis": "exact replay of configured seeded whole-batch Bernoulli draws",
        "warning": "Each cell starts from zero. Online percentage is a per-update selection probability, "
                    "not an exact per-update or finite-run example fraction. Actual examples pay 10/12 ticks. "
                   "No shared training/forks. Seeded planned counts are not measured timing or quality.",
    }
