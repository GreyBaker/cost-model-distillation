"""Full-state tick-task execution: historical forks or independent zero-start cells."""
from __future__ import annotations

import math
import os
from pathlib import Path
import random
import shutil
import time
import uuid

from . import fork_schedule as fs
from .engine import append, new_state
from .policy import PROTOCOL, chunks
from .shared import (Cursor, atomic_json, checkpoints, check_space, read_json, sha256,
                     sync_directory, sync_tree)
from sftlib.console import duration, message, progress


def layout(task):
    """Select immutable semantics from the task, not ambient process state."""
    if task.get("training_design") == "independent-batch-gkd-cooldown-320k-v2":
        from . import independent_schedule
        return independent_schedule
    return fs


def config(bound, task, selected):
    return {"cell": task, "microbatch": selected["microbatch"],
            "settings": bound["settings"], "protocol": bound["protocol"]}


def signatures(root):
    return {"binding_sha256": sha256(root / "binding.json"),
            "pilot_sha256": sha256(root / "pilot.json")}


def check_state(state, task):
    fs = layout(task)
    fs.require_trajectory(task)
    step = state.get("step")
    if type(step) is not int or not task["start_step"] <= step <= task["updates"]:
        raise ValueError("Saved update is outside this training task")
    if any(state.get(k) != value for k, value in fs.accounting(task, step).items()):
        raise ValueError("Saved tick/mixture/cursor accounting differs")
    for key in ("training_seconds", "source_tokens", "target_tokens"):
        value = state.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid cumulative {key}")


def verify_run(root, bound, task, selected):
    fs = layout(task)
    fs.require_design(bound)
    fs.require_trajectory(task)
    run = read_json(fs.training_directory(root, task) / "run.json")
    if (run["config"] != config(bound, task, selected) or run["signatures"] != signatures(root)
            or run["initial_student"] != bound["inputs"]["paths"]["student_checkpoint"]):
        raise ValueError("Task configuration/initialization/binding changed")
    expected = parent(root, bound, task, selected)
    if run.get("parent") != expected:
        raise ValueError("Task parent differs from its required initialization")
    return run


def verify_fork(root, bound, percent, nominal, selected):
    task = fs.trajectory(percent)
    owner = fs.fork_directory(root, percent, nominal)
    record = read_json(owner / "snapshot.json")
    # Trunk has no parent; avoid recursively asking it to verify this fork.
    run = read_json(fs.training_directory(root, task) / "run.json")
    if (run["config"] != config(bound, task, selected)
            or run["signatures"] != signatures(root) or run.get("parent") is not None
            or run["initial_student"] != bound["inputs"]["paths"]["student_checkpoint"]):
        raise ValueError("Trunk fork run provenance differs")
    return _verify_snapshot(root, task, selected, owner, record, run,
                            {"task": task, "fork_points": nominal},
                            fs.boundary(percent, nominal)[2])


def parent(root, bound, task, selected):
    if task["kind"] in ("trunk", "cell"):
        return None
    checkpoint, record = verify_fork(root, bound, task["on_policy_percent"], task["start_points"], selected)
    return {"snapshot": str(checkpoint.parent / "snapshot.json"),
            "checkpoint_complete_sha256": record["checkpoint_complete_sha256"],
            "accounting": record["accounting"], "run_id": record["run_id"],
            "step": record["accounting"]["step"]}


def _verify_snapshot(root, task, selected, owner, record, run, expected, step):
    if (any(record.get(k) != value for k, value in expected.items())
            or record["run_id"] != run["run_id"] or record["signatures"] != signatures(root)):
        raise ValueError("Foreign immutable snapshot")
    checkpoint = owner / "checkpoint"
    if record["checkpoint_complete_sha256"] != sha256(checkpoint / "COMPLETE.json"):
        raise ValueError("Immutable snapshot completion marker changed")
    marker = checkpoints.verify(checkpoint, run["run_id"])
    metadata = read_json(checkpoint / "metadata.json")
    check_state(record["accounting"], task)
    if (marker["step"] != step or record["accounting"]["step"] != step
            or metadata["config"] != run["config"] or metadata["signatures"] != run["signatures"]
            or "training_state.pt" not in marker["files"]):
        raise ValueError("Snapshot state/configuration disagrees")
    return checkpoint, record


def verify_snapshot(root, bound, item, selected):
    fs = layout(item)
    fs.require_milestone(item)
    task = fs.branch(item["on_policy_percent"], item["budget_points"])
    run = verify_run(root, bound, task, selected)
    owner = fs.evaluation_directory(root, item)
    return _verify_snapshot(root, task, selected, owner, read_json(owner / "snapshot.json"), run,
                            {"milestone": item}, item["updates"])


def latest_restart(root, bound, task, selected, *, full=True):
    fs = layout(task)
    run_dir = fs.training_directory(root, task)
    if not (run_dir / "run.json").exists():
        if run_dir.exists() and any(run_dir.iterdir()):
            raise ValueError("Nonempty task directory has no owner")
        return None, None
    run = verify_run(root, bound, task, selected)
    candidates = [(read_json(path / "COMPLETE.json")["step"], path, None)
                  for path in checkpoints.completed(run_dir)]
    if task["kind"] == "trunk":
        for nominal in fs.DESIGN["fork_points"]:
            owner = fs.fork_directory(root, task["on_policy_percent"], nominal)
            if (owner / "snapshot.json").exists():
                candidates.append((fs.boundary(task["on_policy_percent"], nominal)[2], owner / "checkpoint", nominal))
    else:
        item = fs.milestone(task["on_policy_percent"], task["budget_points"])
        owner = fs.evaluation_directory(root, item)
        if (owner / "snapshot.json").exists():
            candidates.append((item["updates"], owner / "checkpoint", item))
    if not candidates:
        if run["parent"] is not None:
            checkpoint = Path(run["parent"]["snapshot"]).parent / "checkpoint"
            return checkpoint, read_json(checkpoint / "COMPLETE.json")
        # A process can die after creating run.json but before saving update zero.
        # Never silently reconstruct history if any update was actually recorded.
        from .reporting import records
        if any(row.get("event") == "update" for path in (run_dir / "sessions").glob("*.jsonl")
               for row in records(path)):
            raise ValueError("Recorded training has no complete recovery state")
        return None, None
    step, checkpoint, kind = max(candidates, key=lambda row: row[0])
    if not task["start_step"] <= step <= task["updates"]:
        raise ValueError("Recovery checkpoint is outside its task")
    if full and kind is not None:
        if isinstance(kind, int):
            checkpoint, _ = verify_fork(root, bound, task["on_policy_percent"], kind, selected)
        else:
            checkpoint, _ = verify_snapshot(root, bound, kind, selected)
    marker = (checkpoints.verify(checkpoint, run["run_id"]) if full
              else read_json(checkpoint / "COMPLETE.json"))
    metadata = read_json(checkpoint / "metadata.json")
    if (marker["step"] != step or metadata["step"] != step
            or metadata["config"] != run["config"] or metadata["signatures"] != run["signatures"]
            or "training_state.pt" not in marker["files"]):
        raise ValueError("Recovery state differs from owned task")
    return checkpoint, marker


def _publish(root, bound, task, selected, checkpoint, state, owner, descriptor):
    fs = layout(task)
    if (owner / "snapshot.json").exists():
        if task["kind"] == "trunk":
            verify_fork(root, bound, task["on_policy_percent"], descriptor["fork_points"], selected)
        else:
            verify_snapshot(root, bound, descriptor["milestone"], selected)
        return
    if owner.exists():
        raise ValueError("Unowned permanent snapshot directory; no overwriting")
    marker = checkpoints.verify(checkpoint, read_json(fs.training_directory(root, task) / "run.json")["run_id"])
    owner.parent.mkdir(parents=True, exist_ok=True)
    check_space(owner.parent, sum(row["bytes"] for row in marker["files"].values()) + 1024 ** 3)
    scratch = owner.parent / ("." + owner.name + "-" + uuid.uuid4().hex + ".incomplete")
    scratch.mkdir()
    shutil.copytree(checkpoint, scratch / "checkpoint")
    atomic_json(scratch / "snapshot.json", {
        **descriptor, "run_id": marker["run_id"], "signatures": signatures(root),
        "accounting": dict(state), "checkpoint_complete_sha256": sha256(checkpoint / "COMPLETE.json")})
    checkpoints.verify(scratch / "checkpoint", marker["run_id"])
    sync_tree(scratch)
    os.replace(scratch, owner)
    sync_directory(owner.parent)


def retain(root, bound, task, selected, checkpoint, state):
    fs = layout(task)
    if task["kind"] == "trunk":
        for nominal in fs.DESIGN["fork_points"]:
            if state["step"] == fs.boundary(task["on_policy_percent"], nominal)[2]:
                _publish(root, bound, task, selected, checkpoint, state,
                         fs.fork_directory(root, task["on_policy_percent"], nominal),
                         {"task": task, "fork_points": nominal})
    elif state["step"] == task["updates"]:
        item = fs.milestone(task["on_policy_percent"], task["budget_points"])
        _publish(root, bound, task, selected, checkpoint, state,
                 fs.evaluation_directory(root, item), {"milestone": item})


def initialize_run(run_dir, run):
    """Publish task ownership as a directory, not a file in an unowned directory.

    A hard kill while atomic_json writes its temporary file leaves only a sibling
    staging directory. It can never make the real task directory unresumable.
    """
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    scratch = run_dir.parent / ("." + run_dir.name + "-bootstrap-" + uuid.uuid4().hex + ".incomplete")
    scratch.mkdir()
    atomic_json(scratch / "run.json", run)
    sync_tree(scratch)
    if run_dir.exists():
        if any(run_dir.iterdir()):
            raise ValueError("Refusing to replace an unowned nonempty task directory")
        run_dir.rmdir()  # Empty operational task directory only; no contents discarded.
    os.replace(scratch, run_dir)
    sync_directory(run_dir.parent)


def train(root, bound, task, selected, session_updates=None, microbatch=None, until_points=None):
    fs = layout(task)
    fs.require_design(bound)
    fs.require_trajectory(task)
    import torch
    from sftlib.training import StopRequest, seed, rng_state, restore_rng
    from . import backend
    settings = bound["settings"]
    whole_batch = task["training_design"] == "independent-batch-gkd-cooldown-320k-v2"
    if whole_batch and task["selection_seed"] != settings["seed"] + 3:
        raise ValueError("Cell selection seed differs from bound settings")
    mb = selected["microbatch"] if microbatch is None else microbatch
    if type(mb) is not int or not 1 <= mb <= selected["microbatch"] or 32 % mb:
        raise ValueError("Invalid recovery microbatch")
    nominal = task["budget_points"] if until_points is None else until_points
    target_step = fs.boundary(task["on_policy_percent"], nominal)[2]
    if not task["start_step"] <= target_step <= task["updates"]:
        raise ValueError("Training target is outside the task")
    if task["kind"] == "cell" and nominal != task["budget_points"]:
        raise ValueError("An independent cell trains only toward its own endpoint")
    if task["kind"] == "trunk" and nominal not in fs.DESIGN["fork_points"]:
        raise ValueError("Trunk stops only at immutable fork boundaries")
    run_dir = fs.training_directory(root, task)
    value, sig = config(bound, task, selected), signatures(root)
    parent_record = parent(root, bound, task, selected)
    run_file = run_dir / "run.json"
    if run_file.exists():
        run = verify_run(root, bound, task, selected)
        checkpoint, marker = latest_restart(root, bound, task, selected)
    else:
        if run_dir.exists() and any(run_dir.iterdir()):
            raise ValueError("Unowned task directory")
        checkpoint = None if parent_record is None else Path(parent_record["snapshot"]).parent / "checkpoint"
        marker = None if checkpoint is None else read_json(checkpoint / "COMPLETE.json")
        run = None
    if marker is not None and marker["step"] > target_step:
        # Its fork is permanent; never rewind or overwrite a progressed trunk.
        if task["kind"] == "trunk":
            verify_fork(root, bound, task["on_policy_percent"], nominal, selected)
            return
        raise ValueError("Cooldown checkpoint exceeds its endpoint")
    started = time.monotonic()
    device, runtime, tokenizer, student, teacher, datasets = backend.load_pair(bound, settings, checkpoint)
    if runtime != selected["runtime"] or (run is not None and runtime != run["runtime"]):
        raise ValueError("Runtime changed since calibration")
    if run is None:
        run = {"run_id": uuid.uuid4().hex, "config": value, "signatures": sig, "runtime": runtime,
               "initial_student": bound["inputs"]["paths"]["student_checkpoint"], "parent": parent_record}
        initialize_run(run_dir, run)
    seed(settings["seed"])
    opt = backend.optimizer(student, settings["learning_rate"])
    state = {**new_state(), "points_ticks": 0}
    cursor = Cursor(len(datasets["train"]), settings["data_seed"])
    branch_rng = random.Random(settings["seed"] + 2)
    selection_rng = random.Random(task["selection_seed"]) if whole_batch else None
    inherited = marker is not None and marker["run_id"] != run["run_id"]
    if checkpoint is not None:
        loaded = torch.load(checkpoint / "training_state.pt", map_location="cpu", weights_only=True)
        execution = loaded["execution_config"]
        expected = (read_json(checkpoint / "metadata.json")["config"] if inherited else value)
        if ({k: v for k, v in execution.items() if k != "microbatch"}
                != {k: v for k, v in expected.items() if k != "microbatch"}
                or type(execution.get("microbatch")) is not int
                or not 1 <= execution["microbatch"] <= selected["microbatch"] or 32 % execution["microbatch"]):
            raise ValueError("Recovery execution recipe/batching differs")
        opt.load_state_dict(loaded["optimizer"])
        state = loaded["accounting"]
        check_state(state, task)
        if loaded["step"] != state["step"] or marker["step"] != state["step"]:
            raise ValueError("Optimizer/model/accounting checkpoint steps differ")
        if inherited and (parent_record is None or state != parent_record["accounting"]
                          or marker["run_id"] != parent_record["run_id"]):
            raise ValueError("Cooldown did not inherit its exact recorded trunk state")
        cursor.position = state["cursor"]
        branch_rng.setstate(loaded["branch_rng"])
        if whole_batch:
            if loaded.get("selection_rng") != fs.selection_state(task, state["step"]):
                raise ValueError("Saved whole-batch selection RNG differs from committed update count")
            selection_rng.setstate(loaded["selection_rng"])
        # Restore AFTER model/optimizer loading and seed setup.
        restore_rng(loaded["rng"])
        del loaded
    check_state(state, task)
    session = run_dir / "sessions" / (uuid.uuid4().hex + ".jsonl")
    append(session, {"event": "initialized", "seconds": time.monotonic() - started,
                     "step": state["step"], "from_checkpoint": str(checkpoint) if checkpoint else None,
                     "inherited_trunk": inherited, "microbatch": mb, "effective_batch_size": 32})
    # An inherited fork must be saved under the child's OWN run identity before
    # any update, so an OOM on its first update has an unambiguous restart.
    last_saved = state["step"] if checkpoint is not None and not inherited else -1
    start_step = state["step"]
    bar = progress(nominal, initial=state["points"], desc=f"GKD {task['id']}", unit="pt")

    def save(reason):
        nonlocal checkpoint, last_saved
        if last_saved != state["step"]:
            before = time.monotonic()
            checkpoint = checkpoints.save(run_dir, student, tokenizer, {
                "step": state["step"], "accounting": dict(state), "optimizer": opt.state_dict(),
                "rng": rng_state(), "branch_rng": branch_rng.getstate(),
                **({"selection_rng": selection_rng.getstate()} if whole_batch else {}),
                "execution_config": {**value, "microbatch": mb}}, reason)
            last_saved = state["step"]
            append(session, {"event": "checkpoint", "step": last_saved, "seconds": time.monotonic() - before})
        retain(root, bound, task, selected, checkpoint, state)
        atomic_json(run_dir / "training_summary.json", {
            "status": "complete" if state["step"] == task["updates"] else "paused",
            "cell": task, **state, "checkpoint": str(checkpoint), "microbatch": mb,
            "parent": parent_record, "target_reached": state["step"] == target_step})

    try:
        torch.cuda.reset_peak_memory_stats(device)
        with StopRequest() as stop:
            save("initial fork state" if inherited else "initial/recovered state")
            recovery_steps = set(fs.boundary_steps(task["on_policy_percent"]))
            while state["step"] < target_step and not stop.requested:
                spec = fs.update(task, state["step"])
                torch.cuda.synchronize(device)
                before = time.monotonic()
                rows = [datasets["train"][i] for i in cursor.take(spec["examples"])]
                if whole_batch:
                    online = selection_rng.random() < task["on_policy_percent"] / 100
                    if online != spec["online"]:
                        raise ValueError("Whole-batch draw differs from the seeded accounting schedule")
                    batches = [(online, rows[i:i + mb]) for i in range(0, len(rows), mb)]
                else:
                    flags = [True] * spec["on"] + [False] * spec["off"]
                    branch_rng.shuffle(flags)
                    batches = chunks(rows, flags, mb, branch_rng)
                rate = settings["learning_rate"] * fs.lr_factor(task, state["points_ticks"], spec["points_ticks"])
                for group in opt.param_groups:
                    group["lr"] = rate
                result = backend.update(student, teacher, tokenizer, opt, batches, len(rows), device)
                torch.cuda.synchronize(device)
                result["training_seconds"] = time.monotonic() - before
                if whole_batch:
                    # Charge the batch actually executed, not the expected
                    # mixture price. check_state then independently replays the
                    # seeded schedule to verify these cumulative counters.
                    ticks = len(rows) * fs.example_ticks(online)
                    state.update(
                        step=state["step"] + 1, cursor=state["cursor"] + len(rows),
                        points_ticks=state["points_ticks"] + ticks,
                        points=(state["points_ticks"] + ticks) / fs.TICKS_PER_POINT,
                        on_policy_examples=state["on_policy_examples"] + (len(rows) if online else 0),
                        off_policy_examples=state["off_policy_examples"] + (0 if online else len(rows)))
                else:
                    state.update(fs.accounting(task, state["step"] + 1))
                for key in ("training_seconds", "source_tokens", "target_tokens"):
                    state[key] += result[key]
                check_state(state, task)
                append(session, {"event": "update", "step": state["step"], "points": state["points"],
                                 "points_ticks": state["points_ticks"], "on": spec["on"], "off": spec["off"],
                                 **({"online": spec["online"]} if whole_batch else {}),
                                 "learning_rate": rate, "microbatch": mb, "microbatches": len(batches), **result})
                bar.set_postfix(loss=f"{result['loss']:.4f}", lr=f"{rate:.2g}",
                                train=duration(state["training_seconds"]), refresh=False)
                bar.update(state["points"] - bar.n)
                # Cosmetic only: the authoritative counter is integer ticks.
                bar.n = state["points"]
                stopping = stop.requested or (session_updates is not None
                                             and state["step"] - start_step >= session_updates)
                if stopping or state["step"] == target_step or state["step"] in recovery_steps:
                    save("pause/final" if stopping or state["step"] == target_step else "periodic")
                if stopping:
                    break
            save("session end")
    except BaseException as error:
        atomic_json(run_dir / "failure.json", {"error": str(error), "last_saved_step": last_saved,
                                              "recovery": "restore only this task's complete full state"})
        raise
    finally:
        bar.close()
        append(session, {"event": "session_end", "seconds": time.monotonic() - started})
