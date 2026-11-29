"""Model-free DAG/accounting/recovery tests; synthetic state exists only in fixtures."""
from __future__ import annotations

import contextlib
import copy
import io
from pathlib import Path
import pickle
import random
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import shutil
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gridlib import schedule, policy, engine, controller, recovery, inputs
from gridlib import fork_schedule as fs, fork_engine as fe
from gridlib.shared import atomic_json, checkpoints, read_json, sha256, tree_manifest
from test_trajectories import fake_training, Model, Optimizer
import distill_grid


def seed_trunk(root, bound, selected, percent, nominal):
    """Development fixture only; the production engine never synthesizes state."""
    task = fs.trajectory(percent)
    owner = fs.training_directory(root, task)
    value = fe.config(bound, task, selected)
    if not (owner / "run.json").exists():
        atomic_json(owner / "run.json", {
            "run_id": f"fixture-trunk-{percent}", "config": value, "signatures": fe.signatures(root),
            "runtime": selected["runtime"], "parent": None, "initial_student": "original-fp32"})
    step = fs.boundary(percent, nominal)[2]
    state = {**engine.new_state(), **fs.accounting(task, step)}
    checkpoint = checkpoints.save(owner, Model(step), SimpleNamespace(save_pretrained=lambda p: None), {
        "step": step, "accounting": state, "optimizer": {"count": step},
        "rng": random.Random(17).getstate(), "branch_rng": random.Random(19).getstate(),
        "execution_config": value}, "synthetic development fixture")
    fe.retain(root, bound, task, selected, checkpoint, state)
    return checkpoint


class ForkCase(unittest.TestCase):
    def setUp(self):
        schedule.configure("fork320")

    def tearDown(self):
        schedule.configure("legacy160")


class ExactScheduleTests(ForkCase):
    def test_plan_has_only_three_endpoints_and_counts_the_dag(self):
        plan = policy.plan()
        self.assertEqual(fs.EVALUATION_POINTS, (80000, 160000, 320000))
        self.assertEqual(len(plan["milestones"]), 15)
        self.assertEqual(plan["total_executed_nominal_points"], 2000000)
        self.assertEqual(plan["training_tasks"], 20)
        self.assertEqual(plan["validation_generations_including_baseline"], 16 * 11332)
        self.assertEqual(policy.PROTOCOL["point_costs"], {"off_policy_example": 1, "on_policy_example": 1.3})
        for endpoint in (10000, 20000, 40000):
            with self.assertRaises(ValueError):
                fs.milestone(0, endpoint)

    def test_exhaustive_exact_ticks_mixture_and_recovery_boundaries(self):
        for pct in fs.PERCENTAGES:
            task = fs.branch(pct, 320000)
            previous = 0
            for nominal, groups, step in fs.boundaries(pct):
                row = fs.accounting(task, step)
                self.assertEqual(row["points_ticks"], row["off_policy_examples"] * 10
                                 + row["on_policy_examples"] * 13)
                self.assertEqual(row["on_policy_examples"] * 100, row["cursor"] * pct)
                self.assertLessEqual(row["points_ticks"], nominal * 10)
                self.assertLess(nominal * 10 - row["points_ticks"], task["group_ticks"])
                self.assertEqual(fs.groups_after(task, step), groups)
                self.assertGreater(step, previous)
                previous = step
            totals = {"on": 0, "off": 0, "points_ticks": 0}
            for step in range(task["updates"]):
                spec = fs.update(task, step)
                self.assertTrue(0 < spec["examples"] <= 32)
                for key in totals:
                    totals[key] += spec[key]
            self.assertEqual(totals["points_ticks"], task["points_ticks"])
            self.assertEqual(totals["on"], task["on_policy_examples"])
            self.assertEqual(totals["off"], task["off_policy_examples"])

    def test_common_warmup_and_fixed_cooldown_lr(self):
        for pct in fs.PERCENTAGES:
            trunk = fs.trajectory(pct)
            self.assertEqual(fs.lr_factor(trunk, 79990, 20), .5)
            self.assertEqual(fs.lr_factor(trunk, 159990, 20), 1.)
            self.assertEqual(fs.lr_factor(trunk, 2399990, 20), 1.)
            for end in fs.EVALUATION_POINTS:
                branch = fs.branch(pct, end)
                middle = (end - 20000) * 10
                self.assertEqual(fs.lr_factor(branch, middle - 10, 20), .5)
                self.assertAlmostEqual(fs.lr_factor(branch, end * 10 - 20, 20), .000025)
                self.assertEqual(branch["start_points"], end - 40000)

    def test_auto_selection_and_explicit_incompatibility_preserve_old_work(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.assertEqual(schedule.configure("auto", root), "fork320")
            atomic_json(root / "binding.json", {"training_design": schedule.LEGACY_DESIGN})
            before = tree_manifest(root)
            self.assertEqual(schedule.configure("auto", root), "legacy160")
            self.assertEqual(policy.PROTOCOL["point_costs"]["on_policy_example"], 2)
            schedule.configure("fork320")
            with self.assertRaises(ValueError):
                schedule.validate_root(root)
            self.assertEqual(tree_manifest(root), before)

    def test_fresh_cli_defaults_to_320k_and_no_ml_import(self):
        with tempfile.TemporaryDirectory() as d:
            output = subprocess.check_output(
                [sys.executable, "-B", str(Path(__file__).parent / "distill_grid.py"),
                 "--work-dir", str(Path(d) / "absent"), "--json", "plan"], text=True)
            import json
            plan = json.loads(output)
            self.assertEqual(plan["campaign"]["end_points"], 320000)
            self.assertEqual(len(plan["milestones"]), 15)
            self.assertFalse((Path(d) / "absent").exists())

    def test_worker_command_pins_recipe_and_endpoint(self):
        command = controller.command(Path("grid"), Path("pair"), Path("settings.json"), "_train",
                                     "--cell", "on000", end_points=320000)
        self.assertEqual(command[command.index("--recipe") + 1], "fork320")
        self.assertEqual(command[command.index("--end-points") + 1], "320000")


class ForkRestoreTests(ForkCase):
    def test_cooldown_cannot_perturb_trunk_future(self):
        results = []
        for do_branch in (False, True):
            with tempfile.TemporaryDirectory() as d:
                root = Path(d)
                with fake_training(root) as (bound, selected, calls, loads):
                    seed_trunk(root, bound, selected, 25, 40000)
                    fork = fs.fork_directory(root, 25, 40000)
                    fingerprint = tree_manifest(fork)
                    if do_branch:
                        fe.train(root, bound, fs.branch(25, 80000), selected, session_updates=5)
                        run = read_json(fs.training_directory(root, fs.branch(25, 80000)) / "run.json")
                        self.assertEqual(run["parent"]["step"], fs.boundary(25, 40000)[2])
                        calls.clear()
                    fe.train(root, bound, fs.trajectory(25), selected, session_updates=3, until_points=120000)
                    results.append(copy.deepcopy(calls))
                    self.assertEqual(tree_manifest(fork), fingerprint)
        self.assertEqual(results[0], results[1])

    def test_branch_resume_restores_optimizer_rng_cursor_and_own_lr(self):
        results = []
        for split in (False, True):
            with tempfile.TemporaryDirectory() as d:
                root = Path(d)
                with fake_training(root) as (bound, selected, calls, loads):
                    seed_trunk(root, bound, selected, 75, 120000)
                    task = fs.branch(75, 160000)
                    if split:
                        fe.train(root, bound, task, selected, session_updates=2)
                        fe.train(root, bound, task, selected, session_updates=3)
                    else:
                        fe.train(root, bound, task, selected, session_updates=5)
                    results.append(copy.deepcopy(calls))
                    self.assertLess(calls[0]["rate"], .001)
                    checkpoint, marker = fe.latest_restart(root, bound, task, selected)
                    loaded = pickle.loads((checkpoint / "training_state.pt").read_bytes())
                    self.assertEqual(marker["step"], loaded["optimizer"]["count"])
                    self.assertEqual(marker["step"], loaded["step"])
        self.assertEqual(results[0], results[1])

    def test_first_branch_update_oom_has_child_owned_restart(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            with fake_training(root) as (bound, selected, calls, loads):
                seed_trunk(root, bound, selected, 0, 40000)
                task = fs.branch(0, 80000)
                from gridlib import backend
                with patch.object(backend, "update", side_effect=RuntimeError("simulated OOM")):
                    with self.assertRaisesRegex(RuntimeError, "simulated OOM"):
                        fe.train(root, bound, task, selected, session_updates=1)
                checkpoint, marker = fe.latest_restart(root, bound, task, selected)
                run = read_json(fs.training_directory(root, task) / "run.json")
                self.assertEqual(marker["run_id"], run["run_id"])
                self.assertEqual(marker["step"], task["start_step"])
                fe.train(root, bound, task, selected, session_updates=1)
                self.assertEqual(calls[0]["optimizer"], task["start_step"] + 1)

    def test_cooldown_requires_exact_parent_and_rejects_mutated_fork(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            with fake_training(root) as (bound, selected, calls, loads):
                with self.assertRaises(FileNotFoundError):
                    fe.train(root, bound, fs.branch(0, 80000), selected, session_updates=1)
                seed_trunk(root, bound, selected, 0, 40000)
                fork = fs.fork_directory(root, 0, 40000)
                (fork / "checkpoint/model.safetensors").write_text("tampered")
                with self.assertRaises(ValueError):
                    fe.train(root, bound, fs.branch(0, 80000), selected, session_updates=1)
                self.assertFalse(fs.training_directory(root, fs.branch(0, 80000)).exists())

    def test_initialized_trunk_without_initial_checkpoint_can_bootstrap(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            with fake_training(root) as (bound, selected, calls, loads):
                task = fs.trajectory(0)
                atomic_json(fs.training_directory(root, task) / "run.json", {
                    "run_id": "interrupted-bootstrap", "config": fe.config(bound, task, selected),
                    "signatures": fe.signatures(root), "runtime": selected["runtime"], "parent": None,
                    "initial_student": "original-fp32"})
                fe.train(root, bound, task, selected, session_updates=1, until_points=40000)
                self.assertEqual(len(calls), 1)
                self.assertEqual(calls[0]["model"], 1)

    def test_permanent_fork_repairs_publication_without_retraining(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            with fake_training(root) as (bound, selected, calls, loads):
                with patch.object(fe, "retain", side_effect=RuntimeError("publication interrupted")):
                    with self.assertRaisesRegex(RuntimeError, "publication interrupted"):
                        seed_trunk(root, bound, selected, 50, 40000)
                self.assertFalse((fs.fork_directory(root, 50, 40000) / "snapshot.json").exists())
                fe.train(root, bound, fs.trajectory(50), selected, until_points=40000)
                fe.verify_fork(root, bound, 50, 40000, selected)
                self.assertEqual(calls, [])

    def test_permanent_fork_survives_rolling_namespace_loss(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            with fake_training(root) as (bound, selected, calls, loads):
                seed_trunk(root, bound, selected, 25, 40000)
                task = fs.trajectory(25)
                rolling = fs.training_directory(root, task) / "checkpoints"
                shutil.rmtree(rolling)  # Only assistant-created temporary fixture.
                checkpoint, marker = fe.latest_restart(root, bound, task, selected)
                self.assertEqual(checkpoint, fs.fork_directory(root, 25, 40000) / "checkpoint")
                fe.train(root, bound, task, selected, session_updates=1, until_points=120000)
                self.assertEqual(calls[0]["model"], marker["step"] + 1)

    def test_recorded_updates_without_any_restart_are_not_fabricated(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            with fake_training(root) as (bound, selected, calls, loads):
                task = fs.trajectory(0)
                owner = fs.training_directory(root, task)
                atomic_json(owner / "run.json", {
                    "run_id": "missing-state", "config": fe.config(bound, task, selected),
                    "signatures": fe.signatures(root), "runtime": selected["runtime"],
                    "initial_student": "original-fp32", "parent": None})
                engine.append(owner / "sessions/lost.jsonl", {"event": "update", "step": 1})
                with self.assertRaisesRegex(ValueError, "no complete recovery state"):
                    fe.train(root, bound, task, selected, session_updates=1, until_points=40000)
                self.assertEqual(loads, [])

    def test_interrupted_initial_owner_publication_retries_without_intervention(self):
        for cooldown in (False, True):
            with self.subTest(cooldown=cooldown), tempfile.TemporaryDirectory() as d:
                root = Path(d)
                with fake_training(root) as (bound, selected, calls, loads):
                    if cooldown:
                        seed_trunk(root, bound, selected, 0, 40000)
                    task = fs.branch(0, 80000) if cooldown else fs.trajectory(0)
                    owner = fs.training_directory(root, task)
                    original = fe.atomic_json

                    def interrupted(path, value):
                        if path.name == "run.json":
                            (path.parent / "run.json.interrupted.tmp").write_text("partial owner")
                            raise RuntimeError("killed during owner publication")
                        return original(path, value)

                    with patch.object(fe, "atomic_json", side_effect=interrupted):
                        with self.assertRaisesRegex(RuntimeError, "owner publication"):
                            fe.train(root, bound, task, selected, session_updates=1,
                                     until_points=80000 if cooldown else 40000)
                    self.assertFalse(owner.exists())
                    self.assertTrue(list(owner.parent.glob(".*-bootstrap-*.incomplete")))
                    fe.train(root, bound, task, selected, session_updates=1,
                             until_points=80000 if cooldown else 40000)
                    self.assertEqual(len(calls), 1)


class ForkControllerTests(ForkCase):
    def test_traversal_order_and_reentry_never_uses_cooled_parent(self):
        from gridlib import fork_controller
        from gridlib import reporting
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            trained, evaluated, snapshots = [], set(), set()
            bound = {"training_design": fs.DESIGN}

            def train(root, task, selected, runner, until_points=None):
                trained.append((task["id"], until_points))
                if task["kind"] == "trunk":
                    atomic_json(fs.fork_directory(root, task["on_policy_percent"], until_points)
                                / "snapshot.json", {"fixture": True})
                else:
                    snapshots.add(fs.milestone(task["on_policy_percent"], task["budget_points"])["id"])
                return True

            def evaluate(root, bound, item, selected, runner):
                self.assertIn(item["id"], snapshots)
                evaluated.add(item["id"])
                return True

            def summary(*args):
                return {"campaign_complete": len(evaluated) == 15, "complete_cells": len(evaluated),
                        "complete_trajectories": len(evaluated) // 3}

            with patch("gridlib.recovery.train_with_recovery", side_effect=train), \
                    patch.object(fe, "verify_fork", return_value=(None, {})), \
                    patch.object(controller, "check_completed_training",
                                 side_effect=lambda root, bound, item, selected: item["id"] in snapshots), \
                    patch.object(controller, "ensure_evaluation", side_effect=evaluate), \
                    patch.object(reporting, "summary", side_effect=summary), \
                    contextlib.redirect_stdout(io.StringIO()):
                fork_controller.run_trajectories(root, bound, {}, None, SimpleNamespace(requested=False), 320000)
                self.assertEqual(len(trained), 30)
                self.assertEqual(trained[:6], [
                    ("on000", 40000), ("on000_cool0080000", 80000),
                    ("on000", 120000), ("on000_cool0160000", 160000),
                    ("on000", 280000), ("on000_cool0320000", 320000)])
                self.assertEqual(read_json(root / "status.json")["status"], "complete")
                trained.clear()
                fork_controller.run_trajectories(root, bound, {}, None, SimpleNamespace(requested=False), 320000)
                self.assertEqual(trained, [])


class ForkReportTests(ForkCase):
    def test_published_snapshots_repair_stale_campaign_time_without_worker(self):
        from gridlib import fork_reporting as report
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            atomic_json(root / "binding.json", {"training_design": fs.DESIGN})
            trunk = fs.trajectory(0)
            branch = fs.branch(0, 80000)
            atomic_json(fs.training_directory(root, trunk) / "training_summary.json",
                        {"step": 1, "training_seconds": 1.})
            atomic_json(fs.fork_directory(root, 0, 280000) / "snapshot.json",
                        {"accounting": {"step": trunk["updates"], "training_seconds": 280.}})
            atomic_json(fs.training_directory(root, branch) / "run.json",
                        {"parent": {"accounting": {"training_seconds": 40.}}})
            atomic_json(fs.training_directory(root, branch) / "training_summary.json",
                        {"step": branch["start_step"], "training_seconds": 40.})
            atomic_json(fs.evaluation_directory(root, fs.milestone(0, 80000)) / "snapshot.json",
                        {"accounting": {"step": branch["updates"], "training_seconds": 80.}})
            self.assertEqual(report.summary(root)["committed_training_seconds"], 320.)

    def test_metrics_without_complete_marker_do_not_complete_campaign(self):
        from gridlib import fork_reporting as report
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            atomic_json(root / "binding.json", {"training_design": fs.DESIGN})
            item = fs.milestone(0, 80000)
            owner = fs.evaluation_directory(root, item)
            atomic_json(owner / "snapshot.json", {"accounting": {"step": item["updates"]}})
            output = owner / "evaluation"
            atomic_json(owner / "latest_evaluation.json", {"path": str(output)})
            atomic_json(output / "metrics.json", {"status": "complete", "n": 11332,
                                                 "scores": {"rouge2": 10.}})
            result = report.summary(root)
            self.assertEqual(result["rows"][0]["status"], "trained")
            self.assertEqual(result["complete_cells"], 0)

    def test_reporting_never_double_charges_parent_prefixes(self):
        from gridlib import fork_reporting as report
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            atomic_json(root / "binding.json", {"training_design": fs.DESIGN})
            trunk = fs.trajectory(0)
            task = fs.branch(0, 80000)
            atomic_json(fs.training_directory(root, trunk) / "training_summary.json",
                        {"training_seconds": 280.})
            atomic_json(fs.training_directory(root, task) / "run.json",
                        {"parent": {"accounting": {"training_seconds": 40.}}})
            atomic_json(fs.training_directory(root, task) / "training_summary.json",
                        {"training_seconds": 80., "status": "complete"})
            result = report.summary(root)
            self.assertEqual(result["committed_training_seconds"], 320.)
            self.assertFalse(result["campaign_complete"])
            self.assertEqual(result["complete_cells"], 0)

    def test_estimate_counts_trunk_once_and_all_cooldown_updates(self):
        from gridlib import fork_reporting as report
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            atomic_json(root / "binding.json", {"training_design": fs.DESIGN})
            evaluation = root / "baseline/evaluation"
            atomic_json(root / "baseline/latest_evaluation.json", {"path": str(evaluation)})
            atomic_json(evaluation / "metrics.json", {"status": "complete", "n": 11332,
                                                    "evaluation_seconds": 1., "wall_seconds": 2.})
            item = {"mean_update_seconds": 1., "checkpoint_seconds": .1,
                    "wall_seconds": 6., "updates": [{"training_seconds": 1.}] * 3,
                    "resumed_update": {"training_seconds": 1.}}
            selected = {"microbatch": 32, "off_policy": item, "on_policy": item}
            result = report.estimate(root, selected, policy.settings())
            self.assertEqual(result["training_tasks"], 20)
            self.assertEqual(result["evaluations"], 15)
            self.assertEqual(result["retained_fork_checkpoints"], 15)
            self.assertEqual(result["retained_evaluated_checkpoints"], 15)
            self.assertAlmostEqual(result["training_hours"],
                                   result["shared_training_hours"] + result["branch_training_hours"])
            expected = 0.
            for pct in fs.PERCENTAGES:
                for task in [fs.trajectory(pct), *(fs.branch(pct, e) for e in fs.EVALUATION_POINTS)]:
                    for step in range(task["start_step"], task["updates"]):
                        spec = fs.update(task, step)
                        expected += int(spec["off"] > 0) + int(spec["on"] > 0)
            self.assertEqual(result["training_hours"] * 3600, expected)


class ForkAuditTests(ForkCase):
    def test_all_endpoints_publish_and_audit_without_quality_admission(self):
        """Near-end states below are synthetic fixtures, never production imports."""
        import json
        from gridlib import fork_audit, evaluation
        from gridlib.audit import prediction_audit
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            with fake_training(root) as (bound, selected, calls, loads):
                for pct in fs.PERCENTAGES:
                    for endpoint in fs.EVALUATION_POINTS:
                        seed_trunk(root, bound, selected, pct, endpoint - fs.COOLDOWN_POINTS)
                        task = fs.branch(pct, endpoint)
                        owner = fs.training_directory(root, task)
                        parent = fe.parent(root, bound, task, selected)
                        atomic_json(owner / "run.json", {
                            "run_id": f"fixture-{task['id']}", "config": fe.config(bound, task, selected),
                            "signatures": fe.signatures(root), "parent": parent,
                            "initial_student": "original-fp32", "runtime": selected["runtime"]})
                        step = task["updates"] - 1
                        state = {**engine.new_state(), **fs.accounting(task, step)}
                        checkpoints.save(owner, Model(step), SimpleNamespace(save_pretrained=lambda p: None), {
                            "step": step, "accounting": state, "optimizer": {"count": step},
                            "rng": random.Random(17).getstate(), "branch_rng": random.Random(19).getstate(),
                            "execution_config": fe.config(bound, task, selected)}, "synthetic test endpoint")
                        fe.train(root, bound, task, selected)
                        item = fs.milestone(pct, endpoint)
                        fe.verify_snapshot(root, bound, item, selected)
                        calls.clear()

                def write_eval(owner):
                    output = owner / "evaluation"
                    output.mkdir(parents=True, exist_ok=True)
                    row = {"id": "0", "split": "validation", "reference": "reference",
                           "prediction": "summary", "generated_ids": [2, 1], "terminated_with_eos": True,
                           "hit_generation_cap": False, "empty_prediction": False,
                           "scores": {"rouge2": 0.}}
                    (output / "predictions.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
                    atomic_json(output / "metrics.json", {
                        "status": "complete", "split": "validation", "n": 1, "scores": {"rouge2": 0.},
                        "counts": {"hit_generation_cap": 0, "empty_prediction": 0},
                        "predictions_sha256": sha256(output / "predictions.jsonl")})
                    atomic_json(output / "COMPLETE.json", {"identity": {"fixture": True}, "n": 1,
                                                         "files": tree_manifest(output)})
                    atomic_json(owner / "latest_evaluation.json", {"path": str(output)})

                write_eval(root / "baseline")
                for item in fs.milestones():
                    write_eval(fs.evaluation_directory(root, item))
                with patch.object(controller, "saved_pilot", return_value=selected), \
                        patch.object(evaluation, "VALIDATION_N", 1), \
                        patch.object(evaluation, "identity", return_value={"fixture": True}), \
                        patch.object(fork_audit, "prediction_audit",
                                     side_effect=lambda output, expected=None:
                                     prediction_audit(output, expected, expected_n=1)):
                    result = fork_audit.audit(root, bound)
                    self.assertEqual(result["status"], "pass")
                    self.assertEqual(len(result["cells"]), 15)
                    self.assertEqual(len(result["forks"]), 15)
                    missing = fs.evaluation_directory(root, fs.milestone(100, 320000)) / "snapshot.json"
                    missing.unlink()  # Only this test-created temporary fixture.
                    with self.assertRaises(FileNotFoundError):
                        fork_audit.audit(root, bound)


if __name__ == "__main__":
    unittest.main()
