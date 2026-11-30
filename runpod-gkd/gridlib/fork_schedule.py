"""Versioned exact-tick accounting for a shared trunk and isolated cooldown forks."""
from __future__ import annotations

from bisect import bisect_left
from fractions import Fraction
from functools import lru_cache
import math

FINAL_POINTS = DEFAULT_END_POINTS = 320_000
EVALUATION_POINTS = (80_000, 160_000, FINAL_POINTS)
RECOVERY_POINTS = 5_000
PERCENTAGES = (0, 25, 50, 75, 100)
TICKS_PER_POINT = 100
COOLDOWN_POINTS = 40_000
TRUNK_POINTS = 280_000
V1_DESIGN = {
    "kind": "shared-trunk-forked-cooldown-320k-v1",
    "final_points": FINAL_POINTS, "evaluation_points": list(EVALUATION_POINTS),
    "point_ticks": {"per_point": 10, "off_policy_example": 10, "on_policy_example": 13},
    "warmup_points": 16_000, "cooldown_points": COOLDOWN_POINTS,
    "trunk_points": TRUNK_POINTS, "fork_points": [40_000, 120_000, 280_000],
    "recovery_every_points": RECOVERY_POINTS, "recovery_retention": 2,
    "boundary_policy": "complete_exact_mixture_groups_at_or_below_nominal_ticks",
    "update_policy": "batch_32_except_short_update_at_recovery_boundary",
    "fork_policy": "restore_model_optimizer_cursor_and_all_rng_from_immutable_trunk_fork",
}
V2_DESIGN = {**V1_DESIGN, "kind": "shared-trunk-forked-cooldown-320k-v2",
             "point_ticks": {"per_point": 100, "off_policy_example": 100, "on_policy_example": 122}}
DESIGN = V2_DESIGN


def configure_version(version):
    """Switch process-local accounting, never reinterpret an existing binding."""
    global DESIGN, TICKS_PER_POINT
    designs = {1: V1_DESIGN, 2: V2_DESIGN}
    if version not in designs:
        raise ValueError("Unknown fork320 point-policy version")
    DESIGN = designs[version]
    TICKS_PER_POINT = DESIGN["point_ticks"]["per_point"]
    # Percent-only caches must not leak a previous version's counts/steps.
    boundaries.cache_clear()
    boundary_steps.cache_clear()


def require_design(bound):
    if bound.get("training_design") != DESIGN:
        ratio = DESIGN["point_ticks"]["on_policy_example"] / TICKS_PER_POINT
        raise ValueError(f"This is {DESIGN['kind']} (off=1/on={ratio}, 16K warmup, 40K cooldown). "
                         "Use a NEW grid directory; historical checkpoints cannot be relabeled. "
                         "Use auto to resume an existing grid under its original point policy.")


def validate_root(root, *, allow_new=False):
    from . import schedule
    return schedule._legacy_functions["validate_root"](root, allow_new=allow_new)


def mixture(percent):
    if percent not in PERCENTAGES:
        raise ValueError("Unknown on-policy percentage")
    f = Fraction(percent, 100)
    extra_ticks = DESIGN["point_ticks"]["on_policy_example"] - TICKS_PER_POINT
    return (f.numerator, f.denominator,
            TICKS_PER_POINT * f.denominator + extra_ticks * f.numerator)


@lru_cache(maxsize=5)
def boundaries(percent):
    online, size, ticks = mixture(percent)
    previous, steps, rows = 0, 0, []
    for nominal in range(RECOVERY_POINTS, FINAL_POINTS + 1, RECOVERY_POINTS):
        groups = nominal * TICKS_PER_POINT // ticks
        steps += math.ceil((groups - previous) / (32 // size))
        rows.append((nominal, groups, steps))
        previous = groups
    return tuple(rows)


def boundary(percent, nominal):
    if nominal not in range(RECOVERY_POINTS, FINAL_POINTS + 1, RECOVERY_POINTS):
        raise ValueError("Requested point is not a recovery boundary")
    return boundaries(percent)[nominal // RECOVERY_POINTS - 1]


def _task(percent, endpoint=None):
    online, size, ticks = mixture(percent)
    end = TRUNK_POINTS if endpoint is None else endpoint
    if endpoint is not None and endpoint not in EVALUATION_POINTS:
        raise ValueError("Only declared cooldown endpoints are supported")
    _, groups, steps = boundary(percent, end)
    start = 0 if endpoint is None else end - COOLDOWN_POINTS
    start_step = 0 if start == 0 else boundary(percent, start)[2]
    return {
        "id": f"on{percent:03d}" + ("" if endpoint is None else f"_cool{endpoint:07d}"),
        "training_design": DESIGN["kind"], "kind": "trunk" if endpoint is None else "cooldown",
        "on_policy_percent": percent, "budget_points": end, "start_points": start,
        "start_step": start_step, "group_online": online, "group_size": size,
        "group_ticks": ticks, "groups_per_update": 32 // size,
        "groups": groups, "examples": groups * size, "updates": steps,
        "on_policy_examples": groups * online, "off_policy_examples": groups * (size - online),
        "points_ticks": groups * ticks, "points": groups * ticks / TICKS_PER_POINT,
        "unspent_points": (end * TICKS_PER_POINT - groups * ticks) / TICKS_PER_POINT,
    }


def trajectory(percent):
    return _task(percent)


def branch(percent, endpoint):
    return _task(percent, endpoint)


def trajectories():
    return [trajectory(p) for p in PERCENTAGES]


def tasks():
    return [item for p in PERCENTAGES
            for item in (trajectory(p), *(branch(p, end) for end in EVALUATION_POINTS))]


def require_trajectory(item):
    expected = (_task(item.get("on_policy_percent"))
                if item.get("kind") == "trunk"
                else _task(item.get("on_policy_percent"), item.get("budget_points")))
    if item != expected:
        raise ValueError("Foreign/modified trunk or cooldown task")


@lru_cache(maxsize=5)
def boundary_steps(percent):
    return tuple(row[2] for row in boundaries(percent))


def groups_after(item, step):
    if type(step) is not int or not 0 <= step <= item["updates"]:
        raise ValueError("Invalid path update count")
    if step == 0:
        return 0
    rows = boundaries(item["on_policy_percent"])
    index = bisect_left(boundary_steps(item["on_policy_percent"]), step)
    previous_groups, previous_step = rows[index - 1][1:] if index else (0, 0)
    return min(rows[index][1], previous_groups + (step - previous_step) * item["groups_per_update"])


def accounting(item, step):
    groups = groups_after(item, step)
    ticks = groups * item["group_ticks"]
    return {"step": step, "cursor": groups * item["group_size"],
            "points_ticks": ticks, "points": ticks / TICKS_PER_POINT,
            "on_policy_examples": groups * item["group_online"],
            "off_policy_examples": groups * (item["group_size"] - item["group_online"])}


def update(item, step):
    before, after = groups_after(item, step), groups_after(item, step + 1)
    groups = after - before
    on, examples = groups * item["group_online"], groups * item["group_size"]
    return {"groups": groups, "on": on, "off": examples - on, "examples": examples,
            "points_ticks": groups * item["group_ticks"],
            "points": groups * item["group_ticks"] / TICKS_PER_POINT}


def lr_factor(item, completed_ticks, next_ticks):
    midpoint = (completed_ticks + next_ticks / 2) / TICKS_PER_POINT
    warmup = min(1.0, midpoint / DESIGN["warmup_points"])
    if item["kind"] == "trunk":
        return warmup
    return max(0.0, min(warmup, (item["budget_points"] - midpoint) / COOLDOWN_POINTS))


def milestone(percent, nominal):
    item = branch(percent, nominal)
    return {**item, "id": f"p{nominal:07d}_on{percent:03d}",
            "task_id": item["id"], "trajectory_id": f"on{percent:03d}"}


def require_milestone(item):
    if item != milestone(item.get("on_policy_percent"), item.get("budget_points")):
        raise ValueError("Foreign/modified cooldown endpoint")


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
    return {"end_points": end_points, "evaluation_points": list(ends),
            "lr_horizon_nominal_points": FINAL_POINTS,
            "lr_warmup_points": DESIGN["warmup_points"], "cooldown_points": COOLDOWN_POINTS,
            "trunk_end_points": ends[-1] - COOLDOWN_POINTS,
            "fork_points": [end - COOLDOWN_POINTS for end in ends],
            "executed_nominal_points_per_mixture": ends[-1] + COOLDOWN_POINTS * (len(ends) - 1),
            "extension_policy": "fresh recipe; no import/relabeling of historical 160K training",
            "resume_policy": "independent full-state task recovery; permanent trunk forks"}


def training_directory(root, item):
    require_trajectory(item)
    return root / ("trajectories" if item["kind"] == "trunk" else "cooldowns") / item["id"]


def evaluation_directory(root, item):
    if item is None:
        return root / "baseline"
    require_milestone(item)
    return root / "milestones" / item["id"]


def fork_directory(root, percent, nominal):
    if nominal not in DESIGN["fork_points"]:
        raise ValueError("Only declared immutable trunk forks are retained")
    return root / "forks" / f"on{percent:03d}" / f"p{nominal:07d}"


def plan(end_points=DEFAULT_END_POINTS):
    from .policy import PROTOCOL, VALIDATION_N
    scope = campaign(end_points)
    totals = {key: 0 for key in ("points_ticks", "examples", "on_policy_examples",
                                 "off_policy_examples", "updates")}
    for percent in PERCENTAGES:
        trunk = trajectory(percent)
        active = [(trunk, 0, boundary(percent, scope["trunk_end_points"])[2])]
        active += [(branch(percent, end), branch(percent, end)["start_step"], branch(percent, end)["updates"])
                   for end in scope["evaluation_points"]]
        for task, start, end in active:
            before, after = accounting(task, start), accounting(task, end)
            for key in totals:
                source = "cursor" if key == "examples" else "step" if key == "updates" else key
                totals[key] += after[source] - before[source]
    totals["points"] = totals["points_ticks"] / TICKS_PER_POINT
    return {
        "operation": "read-only plan; no ML, network or GPU",
        "protocol": PROTOCOL, "training_design": DESIGN, "campaign": scope,
        "mixtures": list(PERCENTAGES), "milestones": active_milestones(end_points),
        "training_tasks": len(PERCENTAGES) * (1 + len(scope["evaluation_points"])),
        "retained_evaluated_checkpoints": len(active_milestones(end_points)),
        "validation_generations_including_baseline": VALIDATION_N * (1 + len(active_milestones(end_points))),
        "total_executed_nominal_points": len(PERCENTAGES) * scope["executed_nominal_points_per_mixture"],
        "totals": totals,
        "warning": "Endpoints share trunk prefixes but each has its own 40K cooldown. "
                   "Endpoint path cost differs from campaign cost. No 10K/20K/40K evaluations. "
                   "Historical 160K checkpoints are not prefixes of this recipe.",
    }
