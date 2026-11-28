"""Weak-student selection, restricted import and immutable pair regressions."""
from __future__ import annotations

import contextlib
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import external_teacher
import test_external as external
from external_workflow import acquire, common, controller, models, pair, reporting
from external_workflow.sources import import_history, lock_path, student_label, weight_file
from sftlib.core import atomic_json, read_json, sha256, tree_manifest


class WeakStudentTests(unittest.TestCase):
    def test_selection_preserves_legacy_lock_and_uses_pinned_weak_source(self):
        self.assertEqual(lock_path("restored"), lock_path("public"))
        self.assertNotEqual(lock_path("weak"), lock_path("public"))
        locked = read_json(lock_path("weak"))
        spec = locked["models"][student_label("weak")]
        self.assertEqual(spec["repo_id"], "spacemanidol/flan-t5-small-xsum")
        self.assertEqual(spec["revision"], "2fbdf3057b6c67eb177268f25fc3fabb8d38a088")
        self.assertEqual(weight_file(spec), "pytorch_model.bin")
        original = read_json(lock_path("public"))
        self.assertEqual(locked["models"]["teacher"], original["models"]["teacher"])
        self.assertEqual(locked["evaluation_data"], original["evaluation_data"])
        self.assertEqual(weight_file(original["models"]["public_student"]), "model.safetensors")
        self.assertIsNone(student_label("restored"))
        with self.assertRaises(ValueError):
            student_label("automatic")

    def test_weak_plan_has_no_downloads_ml_imports_or_writes(self):
        with tempfile.TemporaryDirectory() as d:
            work = Path(d) / "absent"
            output = io.StringIO()
            with patch("sys.argv", ["external_teacher.py", "--student", "weak",
                    "--work-dir", str(work), "plan"]), contextlib.redirect_stdout(output):
                external_teacher.main()
            self.assertFalse(work.exists())
            for name in ("torch", "transformers", "datasets", "numpy"):
                self.assertNotIn(name, sys.modules)
            self.assertNotIn("legacy", output.getvalue())

    def test_weak_run_is_one_command_and_resumes_without_mutating_definition(self):
        harness = external.ControllerTests()
        with tempfile.TemporaryDirectory() as d:
            work, calls, _, approvals = harness.execute(Path(d), mode="weak")
            frozen = tree_manifest(work / "pair")
            definition = (work / "run.json").read_bytes()
            self.assertEqual(approvals, 1)
            self.assertNotIn("legacy-probe", calls)
            self.assertNotIn("reference-runtime", calls)
            self.assertNotIn("smoke", calls)
            self.assertEqual(calls[-1], "grid-run")
            self.assertEqual(read_json(work / "run.json")["definition"]["models_lock_sha256"],
                             sha256(lock_path("weak")))
            self.assertEqual((work / "models.lock.json").read_bytes(), lock_path("weak").read_bytes())
            self.assertEqual((work / "pair/models.lock.json").read_bytes(), lock_path("weak").read_bytes())
            # The mocked grid writes status/audit but not a real engine binding.
            with patch("gridlib.schedule.validate_root"):
                harness.execute(Path(d), mode="weak")
            self.assertEqual((work / "run.json").read_bytes(), definition)
            self.assertEqual(tree_manifest(work / "pair"), frozen)

    def test_changing_an_existing_public_run_to_weak_fails_without_rewriting_evidence(self):
        harness = external.ControllerTests()
        with tempfile.TemporaryDirectory() as d:
            work, _, _, _ = harness.execute(Path(d))
            before = tree_manifest(work)
            with self.assertRaisesRegex(ValueError, "Mode, source or settings changed"):
                harness.execute(Path(d), mode="weak", grid_name="fresh-weak-grid")
            self.assertEqual(tree_manifest(work), before)

    def test_storage_projection_counts_binary_source_and_retained_snapshots(self):
        locked = read_json(lock_path("weak"))
        spec = locked["models"]["weak_student"]
        weight_bytes = next(item["bytes"] for item in spec["files"] if item["path"] == weight_file(spec))
        projection = controller.storage_projection({"student": "weak"})
        parts = projection["components_bytes"]
        self.assertEqual(parts["grid_25_permanent_full_state_milestones"], 25 * 2 * weight_bytes)
        self.assertEqual(parts["locked_sources"], sum(
            item["bytes"] for source in (locked["models"]["teacher"], spec, locked["evaluation_data"])
            for item in source["files"]))

    def test_source_acquisition_uses_only_selected_pinned_files_and_reuses_them(self):
        with tempfile.TemporaryDirectory() as d:
            work = Path(d)
            external.fixture(work, mode="weak", full_rows=False)
            # Remove no artifacts: use a separate fresh acquisition destination.
            fresh = work / "fresh"
            atomic_json(fresh / "run.json", read_json(work / "run.json"))
            atomic_json(fresh / "models.lock.json", read_json(work / "models.lock.json"))
            locked = read_json(fresh / "models.lock.json")
            urls = []
            def transfer(url, target, item):
                label = target.relative_to(fresh / "pair/sources").parts[0].removesuffix(".download")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes((work / "pair/sources" / label / item["path"]).read_bytes())
                urls.append(url)
            with patch.object(acquire, "transfer", side_effect=transfer), patch.object(acquire, "check_space"):
                acquire.acquire(fresh)
                before = tree_manifest(fresh)
                acquire.acquire(fresh)
            self.assertEqual(tree_manifest(fresh), before)
            self.assertTrue(any("/2fbdf3057b6c67eb177268f25fc3fabb8d38a088/pytorch_model.bin" in url for url in urls))
            self.assertFalse(any("t5_small-xsum" in url for url in urls))
            selected = acquire.verified_model_source(fresh, "student")
            self.assertEqual(selected, acquire.source(fresh, "weak_student"))
            self.assertEqual(acquire.student_source(fresh), selected)
            weight = selected / weight_file(locked["models"]["weak_student"])
            weight.write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                acquire.verified_model_source(fresh, "student")

    def test_weak_pair_passes_grid_adapter_without_optimizer_or_invented_sft_history(self):
        with tempfile.TemporaryDirectory() as d:
            work = Path(d)
            root, _ = external.fixture(work, mode="weak")
            before = tree_manifest(root)
            with patch.object(pair, "environment", return_value=external.RUNTIME["environment"]):
                result = external.inputs.inspect_pair(root, full=True)
                grid = work / "new-grid"
                external.inputs.binding(grid, root, external.policy.settings(), create=True)
                frozen_binding = (grid / "binding.json").read_bytes()
                external.inputs.binding(grid, root, external.policy.settings(), full=True)
                self.assertEqual((grid / "binding.json").read_bytes(), frozen_binding)
            self.assertEqual(result["external_provenance"]["student_mode"], "weak")
            self.assertEqual(tree_manifest(root), before)
            history = read_json(root / "models/student_fp32/provenance.json")
            self.assertNotEqual(history["historical_steps"], 100000)
            self.assertEqual(history["historical_epochs"], 3.0)
            self.assertEqual(history["historical_steps"], 9561)
            self.assertEqual(history["historical_steps_source"], "trainer_state.json:global_step")
            self.assertEqual(history["historical_optimizer"], "Adam")
            self.assertEqual(history["historical_source"]["claimed_base_model"], "google/flan-t5-small")
            self.assertEqual(history["local_sft_updates"], 0)
            self.assertFalse((root / "models/student_fp32/training_state.pt").exists())

    def test_unknown_steps_stay_unknown_and_never_derive_from_epochs(self):
        locked = read_json(lock_path("weak"))
        locked["models"]["weak_student"]["publisher_reported_sft_steps"] = None
        history = import_history("weak", "student", locked)
        self.assertIsNone(history["historical_steps"])
        self.assertEqual(history["historical_steps_status"], "unknown-publisher-reports-epochs")
        self.assertEqual(history["historical_epochs"], 3.0)

    def test_fabricated_100k_history_is_rejected_even_when_resealed(self):
        with tempfile.TemporaryDirectory() as d:
            root, manifest = external.fixture(Path(d), mode="weak", full_rows=False)
            directory = root / "models/student_fp32"
            value = read_json(directory / "provenance.json")
            value["historical_steps"] = 100000
            atomic_json(directory / "provenance.json", value)
            marker = read_json(directory / "COMPLETE.json")
            marker["files"] = tree_manifest(directory, excluded=("COMPLETE.json",))
            atomic_json(directory / "COMPLETE.json", marker)
            manifest["artifacts"]["student"]["complete_sha256"] = sha256(directory / "COMPLETE.json")
            atomic_json(root / "prepared_pair.json", manifest)
            with self.assertRaisesRegex(ValueError, "must not masquerade"):
                pair.inspect(root, full=False, check_runtime=False)

    def test_weak_reference_score_is_labeled_unmatched_not_used_as_gate(self):
        with tempfile.TemporaryDirectory() as d:
            work = Path(d)
            external.fixture(work, mode="weak", full_rows=False)
            with patch.object(reporting, "message") as output:
                reporting.display_quality(work, {"scores": {"student": 0., "teacher": 0.}})
            text = "\n".join(call.args[0] for call in output.call_args_list)
            self.assertIn("11.086", text)
            self.assertIn("unmatched evaluation protocol", text)
            self.assertIn("11,332", text)
            self.assertIn("informational only", text)


class BinaryImportTests(unittest.TestCase):
    def test_binary_source_load_is_restricted_local_eager_fp32_and_exports_stay_safe(self):
        for binary in (False, True):
            with self.subTest(binary=binary), tempfile.TemporaryDirectory() as d:
                path = Path(d)
                if binary:
                    (path / "pytorch_model.bin").write_bytes(b"not deserialized by this test")
                cfg = SimpleNamespace(model_type="t5", is_encoder_decoder=True, tie_word_embeddings=False,
                    vocab_size=32128, decoder_start_token_id=0, pad_token_id=0, eos_token_id=1)
                model = SimpleNamespace(config=cfg, eval=lambda: None)
                factory = SimpleNamespace(from_pretrained=lambda *a, **k: (model, {}))
                with patch.dict(sys.modules, {
                        "torch": SimpleNamespace(float32="fp32", bfloat16="bf16"),
                        "transformers": SimpleNamespace(
                            AutoConfig=SimpleNamespace(from_pretrained=lambda *a, **k: cfg),
                            AutoModelForSeq2SeqLM=factory)}), \
                        patch.object(models, "inventory", return_value={"scale_decoder_outputs": False}), \
                        patch.object(factory, "from_pretrained", wraps=factory.from_pretrained) as load:
                    self.assertIs(models.load_model(path, "cuda"), model)
                options = load.call_args.kwargs
                self.assertIs(options["weights_only"], True)
                self.assertIs(options["local_files_only"], True)
                self.assertIs(options["trust_remote_code"], False)
                self.assertEqual(options["dtype"], "fp32")
                self.assertEqual(options["attn_implementation"], "eager")
                self.assertEqual(options.get("use_safetensors"), False if binary else None)
                self.assertFalse(cfg.tie_word_embeddings)

    def test_binary_safety_failure_is_not_retried_with_unrestricted_pickle(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            (path / "pytorch_model.bin").write_bytes(b"fake")
            cfg = SimpleNamespace(model_type="t5", is_encoder_decoder=True)
            factory = SimpleNamespace(from_pretrained=lambda *a, **k: None)
            with patch.dict(sys.modules, {
                    "torch": SimpleNamespace(float32="fp32"),
                    "transformers": SimpleNamespace(
                        AutoConfig=SimpleNamespace(from_pretrained=lambda *a, **k: cfg),
                        AutoModelForSeq2SeqLM=factory)}), \
                    patch.object(factory, "from_pretrained", side_effect=ValueError("restricted loader refused")) as load:
                with self.assertRaisesRegex(ValueError, "restricted loader refused"):
                    models.load_model(path, "cuda")
                self.assertEqual(load.call_count, 1)
                self.assertIs(load.call_args.kwargs["weights_only"], True)


if __name__ == "__main__":
    unittest.main()
