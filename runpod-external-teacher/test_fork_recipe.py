"""External fork320 selection, storage and pair-reuse wiring; no ML or network."""
from __future__ import annotations

import contextlib
import copy
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import external_teacher
import plan
from external_workflow import common, controller, evaluation, pair
from external_workflow.sources import weight_file
from gridlib import policy, schedule


class ExternalForkRecipeTests(unittest.TestCase):
    def setUp(self):
        schedule.configure("legacy160")
        self.addCleanup(schedule.configure, "legacy160")

    def binding(self, root, recipe):
        schedule.configure(recipe)
        common.atomic_json(root / "binding.json", {"training_design": schedule.DESIGN})
        schedule.configure("legacy160")

    def cli_plan(self, grid, *extra):
        argv = ["external_teacher.py", "--grid-work", str(grid), "--json", *extra, "plan"]
        with patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()) as output, \
                patch.object(Path, "write_text", side_effect=AssertionError("read-only plan")), \
                patch.object(Path, "write_bytes", side_effect=AssertionError("read-only plan")), \
                patch.object(Path, "mkdir", side_effect=AssertionError("read-only plan")):
            external_teacher.main()
        return json.loads(output.getvalue())

    def test_fresh_external_default_is_fork320_and_plan_has_real_task_and_storage_counts(self):
        before = set(sys.modules)
        with tempfile.TemporaryDirectory() as d:
            grid = Path(d) / "fresh"
            result = self.cli_plan(grid)
            self.assertFalse(grid.exists())
        self.assertEqual(result["grid_recipe"], "fork320")
        self.assertEqual(len(result["grid_cells"]), 15)
        self.assertEqual(len(result["grid_training_tasks"]), 20)
        self.assertEqual(sum(item["kind"] == "trunk" for item in result["grid_training_tasks"]), 5)
        self.assertEqual(result["campaign"]["evaluation_points"], [80_000, 160_000, 320_000])
        self.assertEqual(result["campaign"]["fork_points"], [40_000, 120_000, 280_000])
        self.assertEqual(result["grid_totals"]["executed_nominal_points"], 2_000_000)
        self.assertLessEqual(result["grid_totals"]["points"], 2_000_000)
        self.assertGreater(result["grid_totals"]["points"], 1_999_900)
        self.assertEqual(result["storage"]["permanent_full_state_snapshots"], 30)
        self.assertEqual(result["storage"]["rolling_full_state_checkpoints_max"], 40)
        self.assertEqual(result["storage"]["checkpoint_bytes_per_student_weight_byte"], 150)
        self.assertIn("--grid-recipe fork320", result["execution"]["command"])
        self.assertFalse({"torch", "transformers", "datasets", "huggingface_hub"} & (set(sys.modules) - before))

    def test_auto_existing_legacy_and_explicit_new_recipe_rejection(self):
        with tempfile.TemporaryDirectory() as d:
            grid = Path(d) / "old"
            self.binding(grid, "legacy160")
            before = (grid / "binding.json").read_bytes()
            result = self.cli_plan(grid)
            self.assertEqual(result["training_design"], schedule.LEGACY_DESIGN)
            self.assertEqual(len(result["grid_cells"]), 25)
            with self.assertRaisesRegex(ValueError, "NEW grid directory"):
                self.cli_plan(grid, "--grid-recipe", "fork320")
            self.assertEqual((grid / "binding.json").read_bytes(), before)

    def test_auto_existing_fork_and_explicit_legacy_fresh(self):
        with tempfile.TemporaryDirectory() as d:
            grid = Path(d) / "fork"
            self.binding(grid, "fork320")
            self.assertEqual(self.cli_plan(grid)["grid_recipe"], "fork320")
            result = self.cli_plan(Path(d) / "legacy", "--grid-recipe", "legacy160")
            self.assertEqual(result["training_design"], schedule.LEGACY_DESIGN)

    def test_direct_build_remains_legacy_and_does_not_leak_recipe_or_protocol(self):
        before = copy.deepcopy(policy.PROTOCOL)
        plan.build("public", recipe="fork320")
        self.assertEqual(schedule.recipe(), "legacy160")
        self.assertEqual(policy.PROTOCOL, before)
        self.assertEqual(len(plan.build()["grid_cells"]), 25)
        schedule.configure("fork320")
        result = plan.build()
        self.assertEqual(len(result["grid_cells"]), 25)
        self.assertEqual(schedule.recipe(), "fork320")

    def test_fork_storage_counts_all_tasks_forks_and_endpoints(self):
        locked = plan.read(common.ROOT / "models.lock.json")
        student = locked["models"]["public_student"]
        student_bytes = next(item["bytes"] for item in student["files"] if item["path"] == weight_file(student))
        for recipe, task_count, endpoint_count, fork_count in (
                ("legacy160", 5, 25, 0), ("fork320", 20, 15, 15)):
            schedule.configure(recipe)
            storage = controller.storage_projection({"student": "public"})
            parts = storage["components_bytes"]
            kind = "tasks" if fork_count else "trajectories"
            self.assertEqual(parts[f"grid_{task_count}_{kind}_two_rolling_restarts_each"],
                             task_count * 2 * 2 * student_bytes)
            self.assertEqual(parts[f"grid_{endpoint_count}_permanent_full_state_milestones"],
                             endpoint_count * 2 * student_bytes)
            self.assertEqual(sum(value for key, value in parts.items() if key.endswith("trunk_forks")),
                             fork_count * 2 * student_bytes)
            self.assertEqual(storage["projected_remaining_bytes"], sum(parts.values()))
            self.assertEqual(parts["prepared_tables_and_data_caches_allowance"], 10 * 1024 ** 3)
            self.assertEqual(parts["reports_and_miscellaneous_reserve"], 5 * 1024 ** 3)

    def test_grid_recipe_is_not_in_external_pair_definition(self):
        with tempfile.TemporaryDirectory() as d:
            args = SimpleNamespace(student="public", restored_root=None, reference_python=None,
                settings=common.REPO / "runpod-gkd/settings.json", grid_work=Path(d) / "grid")
            original = controller.definition(args)
            args.grid_recipe = "fork320"
            self.assertEqual(controller.definition(args), original)
            self.assertNotIn("grid_recipe", original)

    def test_fork_grid_binds_unchanged_approved_legacy_protocol_pair(self):
        from test_external import fixture, RUNTIME
        from gridlib import inputs
        with tempfile.TemporaryDirectory() as d:
            root, manifest = fixture(Path(d) / "work", mode="pki")
            before = common.sha256(root / "prepared_pair.json")
            schedule.configure("fork320")
            # Pair/data/validation identities keep their original protocol while
            # the new grid binds its distinct operational point/LR recipe.
            self.assertEqual(common.read_json(root / "prepared_pair.json")["protocol"]
                             ["point_costs"]["on_policy_example"], 2)
            self.assertEqual(policy.PROTOCOL["point_costs"]["on_policy_example"], 1.3)
            with patch.object(pair, "environment", return_value=RUNTIME["environment"]):
                bound = inputs.binding(Path(d) / "grid", root, policy.settings(), create=True, full=False)
            self.assertEqual(bound["training_design"]["kind"], "shared-trunk-forked-cooldown-320k-v1")
            self.assertEqual(bound["protocol"]["point_costs"]["on_policy_example"], 1.3)
            self.assertEqual(common.sha256(root / "prepared_pair.json"), before)

    def run_controller(self, disk, grid, requested=None):
        work = disk / "work"
        args = SimpleNamespace(pod_disk=disk, work_dir=work, grid_work=grid, student="public",
            restored_root=None, reference_python=None, minimum_free_gib=100.,
            settings=common.REPO / "runpod-gkd/settings.json")
        if requested is not None:
            args.grid_recipe = requested
        children = []
        legacy_protocol = copy.deepcopy(schedule._legacy_protocol)

        def worker(runner, stage, python=None, batch=None):
            self.assertEqual(policy.PROTOCOL, legacy_protocol)
            if stage == "quality":
                common.atomic_json(work / "pair/reports/quality/report.json", {"scores": {}})
            return True

        def call(runner, argv, name, **kwargs):
            children.append(argv)
            common.atomic_json(grid / "status.json", {"status": "complete"})
            return True

        def approve(work):
            self.assertEqual(schedule.recipe(), "legacy160")
            self.assertEqual(policy.PROTOCOL, legacy_protocol)

        with patch.object(controller, "operational_paths", return_value=(disk, work, grid)), \
                patch.object(controller, "configure_local_storage"), patch.object(controller, "runtime"), \
                patch.object(controller, "check_space") as space, \
                patch.object(controller.Runner, "worker", worker), patch.object(controller.Runner, "call", call), \
                patch.object(evaluation, "cached_validation", return_value={"cache": "approved"}), \
                patch.object(pair, "approve", side_effect=approve), \
                patch.dict(os.environ, {}, clear=False), contextlib.redirect_stdout(io.StringIO()):
            controller.run(args)
        return work, children, space

    def test_controller_forwards_explicit_recipe_reuses_pair_identity_and_keeps_guards(self):
        with tempfile.TemporaryDirectory() as d:
            disk = Path(d)
            old = disk / "old"
            self.binding(old, "legacy160")
            work, children, _ = self.run_controller(disk, old)
            self.assertEqual(children[-1][children[-1].index("--recipe") + 1], "legacy160")
            before = (work / "run.json").read_bytes()
            # Changed code is provenance/warning only; a new operational recipe
            # does not invalidate the immutable external run/pair definition.
            with patch.object(controller, "code", return_value={"changed": "source"}):
                _, children, _ = self.run_controller(disk, disk / "fresh")
            self.assertEqual(children[-1][children[-1].index("--recipe") + 1], "fork320")
            self.assertEqual((work / "run.json").read_bytes(), before)
            invocations = [json.loads(line) for line in (work / "experiment_invocations.jsonl").read_text().splitlines()]
            self.assertEqual([item["grid_recipe"] for item in invocations], ["legacy160", "fork320"])
        with tempfile.TemporaryDirectory() as d:
            work, children, space = self.run_controller(Path(d), Path(d) / "grid", "fork320")
            storage = common.read_json(work / "storage_plan.json")
            self.assertEqual(storage["required_initial_free_bytes"],
                             max(100 * 1024 ** 3, storage["projected_remaining_bytes"]))
            space.assert_called_once_with(work, storage["required_initial_free_bytes"])
            self.assertIn("grid_20_tasks_two_rolling_restarts_each", storage["components_bytes"])

    def test_controller_rejects_recipe_mismatch_before_runtime_or_work_writes(self):
        with tempfile.TemporaryDirectory() as d:
            disk, grid = Path(d), Path(d) / "old"
            self.binding(grid, "legacy160")
            args = SimpleNamespace(pod_disk=disk, work_dir=disk / "work", grid_work=grid,
                student="public", restored_root=None, reference_python=None, grid_recipe="fork320")
            with self.assertRaisesRegex(ValueError, "NEW grid directory"), \
                    patch.object(controller, "operational_paths", return_value=(disk, args.work_dir, grid)), \
                    patch.object(controller, "runtime", side_effect=AssertionError("too late")):
                controller.run(args)
            self.assertFalse((disk / "work").exists())

    def test_development_smoke_worker_does_not_inherit_auto_grid_selection(self):
        command = controller.worker_command(Path("work"), "smoke", attempt=Path("work/attempts/test.json"))
        self.assertNotIn("--grid-recipe", command)
        self.assertNotIn("--recipe", command)
        self.assertEqual(command[command.index("--stage") + 1], "smoke")

    def test_standalone_plan_cli_uses_auto_without_creating_grid(self):
        with tempfile.TemporaryDirectory() as d:
            grid = Path(d) / "fresh"
            with patch.object(sys, "argv", ["plan.py", "--grid-work", str(grid), "--json"]), \
                    contextlib.redirect_stdout(io.StringIO()) as output:
                plan.main()
            self.assertEqual(json.loads(output.getvalue())["grid_recipe"], "fork320")
            self.assertFalse(grid.exists())


if __name__ == "__main__":
    unittest.main()
