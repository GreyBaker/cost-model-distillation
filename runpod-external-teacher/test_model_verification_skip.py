"""Explicit cached-weight trust policy; no ML, network or weight deserialization."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from external_workflow import acquire, common, controller, pair
from gridlib import controller as grid_controller, policy as grid_policy, schedule
from sftlib import core
from sftlib import model_verification as mv
from test_external import artifact


class CachedModelTrustTests(unittest.TestCase):
    def setUp(self):
        schedule.configure("legacy160")
        self.addCleanup(schedule.configure, "legacy160")
        self.context = mv.policy(False)
        self.context.__enter__()
        self.addCleanup(self.context.__exit__, None, None, None)

    def model(self, root, stage="model"):
        ident = {"stage": stage, "role": "teacher"} if stage == "model" else {
            "stage": "source", "label": "teacher"}
        artifact(root, "sealed", ident, {
            "model.safetensors": b"original", "config.json": {"model_type": "t5"},
            "tokenizer.json": {"token": 0}})
        return root / "sealed", ident

    def test_default_checks_weight_hash_and_opt_in_trusts_same_size_bytes(self):
        with tempfile.TemporaryDirectory() as d:
            directory, expected = self.model(Path(d))
            (directory / "model.safetensors").write_bytes(b"tampered")
            with self.assertRaises(ValueError):
                common.cached(directory, expected)
            with mv.policy(True):
                self.assertTrue(common.cached(directory, expected))
            with self.assertRaises(ValueError):
                common.cached(directory, expected)

    def test_opt_in_does_not_read_weight_payload_but_hashes_metadata(self):
        with tempfile.TemporaryDirectory() as d:
            directory, expected = self.model(Path(d))
            actual = core.sha256
            hashed = []

            def guard(path):
                self.assertFalse(mv.weight_file(Path(path).name), "cached weight payload reread")
                hashed.append(Path(path).name)
                return actual(path)

            with mv.policy(True), patch.object(core, "sha256", side_effect=guard):
                self.assertTrue(common.cached(directory, expected))
            self.assertIn("config.json", hashed)
            self.assertIn("tokenizer.json", hashed)

    def test_sizes_files_identity_and_unmanifested_files_are_still_checked(self):
        for defect in ("size", "missing", "identity", "extra", "config", "tokenizer"):
            with self.subTest(defect=defect), tempfile.TemporaryDirectory() as d:
                directory, expected = self.model(Path(d))
                if defect == "size":
                    (directory / "model.safetensors").write_bytes(b"short")
                elif defect == "missing":
                    (directory / "model.safetensors").unlink()
                elif defect == "identity":
                    expected = {"stage": "foreign"}
                elif defect == "extra":
                    (directory / "unknown.bin").write_bytes(b"x")
                else:
                    (directory / f"{defect}.json").write_text('{"tampered":true}')
                with mv.policy(True), self.assertRaises(ValueError):
                    common.cached(directory, expected)

    def test_nonmodel_artifact_payloads_are_not_trusted(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            artifact(root, "data", {"stage": "source", "label": "xsum"},
                     {"model.safetensors": b"original"})
            (root / "data/model.safetensors").write_bytes(b"tampered")
            with mv.policy(True), self.assertRaises(ValueError):
                common.cached(root / "data", {"stage": "source", "label": "xsum"})

    def test_explicit_verify_and_new_publication_remain_full(self):
        with tempfile.TemporaryDirectory() as d:
            directory, expected = self.model(Path(d))
            (directory / "model.safetensors").write_bytes(b"tampered")
            with mv.policy(True), self.assertRaises(ValueError):
                common.verify(directory, expected)  # Caller did not opt into cached trust.
            final = Path(d) / "new-model"
            scratch = common.temporary(final)
            (scratch / "model.safetensors").write_bytes(b"new-model")
            with mv.policy(True), patch.object(common, "verify_tree", wraps=common.verify_tree) as verify:
                common.publish(scratch, final, {"stage": "model", "role": "teacher"})
            verify.assert_called_once()

    def test_downloads_and_unsealed_existing_files_are_always_hashed(self):
        class Response(io.BytesIO):
            status = 200
            headers = {}
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "model.safetensors"
            item = {"bytes": 6, "sha256": hashlib.sha256(b"abcdef").hexdigest()}
            with mv.policy(True), patch.object(acquire.urllib.request, "urlopen",
                                               return_value=Response(b"badbad")), \
                    contextlib.redirect_stderr(io.StringIO()), self.assertRaisesRegex(ValueError, "mismatch"):
                acquire.transfer("https://example.invalid/model", path, item)
            self.assertFalse(path.exists())
            path.write_bytes(b"badbad")
            with mv.policy(True), self.assertRaisesRegex(ValueError, "not overwritten"):
                acquire.transfer("https://example.invalid/model", path, item)

    def test_raw_cached_source_skip_and_small_file_verification(self):
        with tempfile.TemporaryDirectory() as d:
            work = Path(d)
            common.atomic_json(work / "run.json", {"definition": {"student": "public"}})
            payloads = {"model.safetensors": b"original", "config.json": b'{"x":1}'}
            spec = {"repo_id": "example/model", "revision": "a" * 40,
                    "files": [{"path": key, "bytes": len(value), "sha256": hashlib.sha256(value).hexdigest()}
                              for key, value in payloads.items()]}
            common.atomic_json(work / "models.lock.json", {"models": {"teacher": spec}})
            expected = common.identity(work, "source", label="teacher", source=spec)
            artifact(work / "pair", "sources/teacher", expected, payloads)
            directory = work / "pair/sources/teacher"
            (directory / "model.safetensors").write_bytes(b"tampered")
            with mv.policy(True):
                self.assertEqual(acquire.verified_model_source(work, "teacher"), directory)
                (directory / "config.json").write_bytes(b'{"x":2}')
                with self.assertRaises(ValueError):
                    acquire.verified_model_source(work, "teacher")

    def test_checkpoint_weights_and_optimizer_payloads_remain_fully_verified(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            student, _ = self.model(root / "student")
            teacher, _ = self.model(root / "teacher")
            trained, _ = self.model(root / "trained")
            bound = {"inputs": {"paths": {"student_checkpoint": str(student), "teacher_export": str(teacher)}}}
            for directory in (student, teacher, trained):
                (directory / "model.safetensors").write_bytes(b"tampered")
            with mv.policy(True):
                mv.verify_grid_model(student, bound)
                mv.verify_grid_model(teacher, bound)
                with self.assertRaises(ValueError):
                    mv.verify_grid_model(trained, bound)
                (student / "training_state.pt").write_bytes(b"original")
                marker = common.read_json(student / "COMPLETE.json")
                marker["files"]["training_state.pt"] = {
                    "bytes": 8, "sha256": hashlib.sha256(b"original").hexdigest()}
                common.atomic_json(student / "COMPLETE.json", marker)
                (student / "training_state.pt").write_bytes(b"tampered")
                with self.assertRaises(ValueError):
                    mv.verify_grid_model(student, bound)

    def test_symlink_and_path_escape_rejected_even_when_skipping(self):
        with tempfile.TemporaryDirectory() as d:
            directory, _ = self.model(Path(d))
            files = common.read_json(directory / "COMPLETE.json")["files"]
            with mv.policy(True), patch.object(Path, "is_symlink", return_value=True), self.assertRaises(ValueError):
                mv.verify_model_tree(directory, files)
            with mv.policy(True), self.assertRaises(ValueError):
                mv.verify_model_tree(directory, {"../model.safetensors": files["model.safetensors"]})

    def test_flag_forwarded_to_external_and_grid_workers_without_changing_recipe(self):
        with mv.policy(True):
            external = controller.worker_command(Path("work"), "teacher", attempt=Path("attempt"))
            grid = grid_controller.command(Path("grid"), Path("pair"), Path("settings"), "_runtime",
                                           end_points=160000)
            self.assertIn(mv.FLAG, external)
            self.assertLess(external.index(mv.FLAG), external.index("_worker"))
            self.assertIn(mv.FLAG, grid)
            self.assertLess(grid.index(mv.FLAG), grid.index("_runtime"))
        self.assertNotIn(mv.FLAG, controller.worker_command(Path("work"), "teacher"))
        self.assertEqual(grid_policy.PROTOCOL["point_costs"]["on_policy_example"], 2)

    def test_cli_flag_is_scoped_and_does_not_change_pair_definition(self):
        import external_teacher
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as d:
            args = SimpleNamespace(student="public", restored_root=None, reference_python=None,
                settings=common.REPO / "runpod-gkd/settings.json", grid_work=Path(d) / "grid")
            before = controller.definition(args)
            args.skip_model_verification = True
            self.assertEqual(controller.definition(args), before)
            with patch.object(sys, "argv", ["external_teacher.py", mv.FLAG, "--student", "pki", "plan"]), \
                    patch("plan.build", return_value={"status": "ok", "stages": [], "warning": ""}) as build, \
                    contextlib.redirect_stdout(io.StringIO()):
                build.side_effect = lambda *a, **kw: (
                    self.assertTrue(mv.enabled()) or {"status": "ok", "stages": [], "warning": ""})
                external_teacher.main()
            self.assertFalse(mv.enabled())

    def test_external_run_forwards_flag_to_grid_and_logs_without_rebinding(self):
        from test_fork_recipe import ExternalForkRecipeTests
        harness = ExternalForkRecipeTests()
        with tempfile.TemporaryDirectory() as d:
            disk, grid = Path(d), Path(d) / "grid"
            with mv.policy(True):
                work, children, _ = harness.run_controller(disk, grid, "fork320")
            self.assertIn(mv.FLAG, children[-1])
            before = (work / "run.json").read_bytes()
            events = [json.loads(line) for line in (work / "experiment_invocations.jsonl").read_text().splitlines()]
            self.assertTrue(events[-1]["skip_model_verification"])
            harness.run_controller(disk, disk / "other-grid", "fork320")
            self.assertEqual((work / "run.json").read_bytes(), before)
            events = [json.loads(line) for line in (work / "experiment_invocations.jsonl").read_text().splitlines()]
            self.assertFalse(events[-1]["skip_model_verification"])

    def test_explicit_external_verify_overrides_fast_flag(self):
        import external_teacher
        with patch.object(sys, "argv", ["external_teacher.py", mv.FLAG, "verify"]), \
                patch.object(pair, "inspect", side_effect=lambda *a, **kw:
                             self.assertFalse(mv.enabled()) or {"verified": True}), \
                contextlib.redirect_stdout(io.StringIO()):
            external_teacher.main()
        self.assertFalse(mv.enabled())

    def test_incomplete_weight_manifest_is_not_trusted(self):
        with tempfile.TemporaryDirectory() as d:
            directory, _ = self.model(Path(d))
            files = common.read_json(directory / "COMPLETE.json")["files"]
            files["model.safetensors"].pop("sha256")
            with mv.policy(True), self.assertRaisesRegex(ValueError, "original SHA256"):
                mv.verify_model_tree(directory, files)


if __name__ == "__main__":
    unittest.main()
