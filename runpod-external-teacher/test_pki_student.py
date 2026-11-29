"""Classic pki student orchestration and source/provenance integration."""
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
import external_teacher
import test_external as external
from external_workflow import acquire, common, controller, pair, reporting
from external_workflow.sources import import_history, lock_path, student_label, weight_file
from sftlib.core import atomic_json, read_json, sha256, tree_manifest
from sftlib.t5_contract import CLASSIC_PROFILE


class PkiStudentTests(unittest.TestCase):
    def test_selection_and_history_are_explicit_and_do_not_claim_known_base_or_local_sft(self):
        self.assertEqual(student_label("pki"), "pki_student")
        self.assertNotEqual(lock_path("pki"), lock_path("weak"))
        self.assertNotEqual(lock_path("pki"), lock_path("public"))
        locked = read_json(lock_path("pki"))
        spec = locked["models"]["pki_student"]
        self.assertEqual(spec["repo_id"], "pki/t5-small-finetuned_xsum")
        self.assertEqual(spec["revision"], "2239ec3bb627854d6287079ff116ee3c95ea5d5d")
        self.assertEqual(weight_file(spec), "model.safetensors")
        original = read_json(lock_path("public"))
        self.assertEqual(locked["models"]["teacher"], original["models"]["teacher"])
        self.assertEqual(locked["evaluation_data"], original["evaluation_data"])
        history = import_history("pki", "student", locked)
        self.assertEqual(history["historical_steps"], 637650)
        self.assertEqual(history["historical_epochs"], 50.0)
        self.assertEqual(history["historical_optimizer"], "Adam")
        self.assertEqual(history["historical_steps_status"], "publisher-reported")
        self.assertIsNone(history["historical_source"]["claimed_base_model"])
        self.assertTrue(history["historical_source"]["claimed_base_model_status"])
        self.assertEqual(import_history("pki", "teacher", locked)["historical_steps"], 8000)

    def test_plan_is_read_only_and_advertises_correct_student_command(self):
        with tempfile.TemporaryDirectory() as d:
            work = Path(d) / "absent"
            output = io.StringIO()
            with patch("sys.argv", ["external_teacher.py", "--student", "pki",
                    "--work-dir", str(work), "plan"]), contextlib.redirect_stdout(output):
                external_teacher.main()
            self.assertIn("external_teacher.py --student pki --grid-recipe fork320 run", output.getvalue())
            self.assertFalse(work.exists())
            for name in ("torch", "transformers", "datasets", "numpy"):
                self.assertNotIn(name, sys.modules)

    def test_single_run_selects_new_lock_and_uses_no_sft_or_reference_environment(self):
        harness = external.ControllerTests()
        with tempfile.TemporaryDirectory() as d:
            work, calls, _, approvals = harness.execute(Path(d), mode="pki")
            before = (work / "run.json").read_bytes()
            self.assertEqual(approvals, 1)
            self.assertEqual(calls[:2], ["native-runtime", "acquire"])
            self.assertEqual(calls[-1], "grid-run")
            self.assertFalse(set(calls) & {"reference-runtime", "legacy-probe", "legacy-tokenizer", "smoke"})
            self.assertEqual((work / "models.lock.json").read_bytes(), lock_path("pki").read_bytes())
            self.assertEqual((work / "pair/models.lock.json").read_bytes(), lock_path("pki").read_bytes())
            self.assertEqual(read_json(work / "run.json")["definition"]["models_lock_sha256"],
                             sha256(lock_path("pki")))
            with patch("gridlib.schedule.validate_root"):
                harness.execute(Path(d), mode="pki")
            self.assertEqual((work / "run.json").read_bytes(), before)

    def test_existing_other_student_work_cannot_be_reused_for_pki(self):
        harness = external.ControllerTests()
        for mode in ("public", "weak"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as d:
                work, _, _, _ = harness.execute(Path(d), mode=mode)
                before = tree_manifest(work)
                with self.assertRaisesRegex(ValueError, "Mode, source or settings changed"):
                    harness.execute(Path(d), mode="pki", grid_name="new-pki-grid")
                self.assertEqual(tree_manifest(work), before)

    def test_space_projection_uses_selected_safe_weights_and_same_25_snapshots(self):
        locked = read_json(lock_path("pki"))
        spec = locked["models"]["pki_student"]
        size = next(item["bytes"] for item in spec["files"] if item["path"] == weight_file(spec))
        parts = controller.storage_projection({"student": "pki"})["components_bytes"]
        self.assertEqual(parts["grid_25_permanent_full_state_milestones"], 25 * 2 * size)
        self.assertEqual(parts["locked_sources"], sum(
            item["bytes"] for source in (spec, locked["models"]["teacher"], locked["evaluation_data"])
            for item in source["files"]))

    def test_acquisition_uses_only_pinned_safe_source_and_rejects_unmanifested_binary(self):
        with tempfile.TemporaryDirectory() as d:
            work = Path(d)
            locked = read_json(lock_path("pki"))
            payloads = {}
            for label, spec in [*locked["models"].items(), ("xsum", locked["evaluation_data"])]:
                for item in spec["files"]:
                    value = f"tiny {label} {item['path']}".encode()
                    if label == "pki_student" and item["path"] == "trainer_state.json":
                        value = json.dumps({"global_step": spec["publisher_reported_sft_steps"],
                                            "epoch": spec["publisher_reported_sft_epochs"],
                                            "num_train_epochs": spec["publisher_reported_sft_epochs"]}).encode()
                    elif label == "pki_student" and item["path"] == "README.md":
                        value = (f"| Training Loss | Epoch | Step | Validation Loss | Rouge1 | Rouge2 |\n"
                                 f"| 1.9912 | 50.0 | 637650 | 2.0479 | 34.0559 | 12.7506 |\n").encode()
                    item["bytes"] = len(value)
                    if "sha256" in item:
                        item["sha256"] = hashlib.sha256(value).hexdigest()
                    else:
                        item["git_blob_sha1"] = hashlib.sha1(
                            f"blob {len(value)}\0".encode() + value).hexdigest()
                    payloads[label, item["path"]] = value
            atomic_json(work / "models.lock.json", locked)
            atomic_json(work / "run.json", {"definition": {
                "student": "pki", "models_lock_sha256": sha256(work / "models.lock.json")}})
            urls = []
            def transfer(url, target, item):
                label = target.relative_to(work / "pair/sources").parts[0].removesuffix(".download")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(payloads[label, item["path"]])
                urls.append(url)
            with patch.object(acquire, "transfer", side_effect=transfer), patch.object(acquire, "check_space"):
                acquire.acquire(work)
                before = tree_manifest(work)
                acquire.acquire(work)
            self.assertEqual(tree_manifest(work), before)
            self.assertTrue(any(
                "/2239ec3bb627854d6287079ff116ee3c95ea5d5d/model.safetensors" in url for url in urls))
            self.assertFalse(any(url.endswith(".bin") for url in urls))
            selected = acquire.verified_model_source(work, "student")
            self.assertEqual(selected, acquire.student_source(work))
            self.assertEqual(selected, acquire.source(work, "pki_student"))
            (selected / "pytorch_model.bin").write_bytes(b"unmanifested unsafe fallback")
            with self.assertRaisesRegex(ValueError, "unmanifested"):
                acquire.verified_model_source(work, "student")

    def test_reference_score_is_informational_and_does_not_imply_verified_coverage(self):
        with tempfile.TemporaryDirectory() as d:
            work = Path(d)
            atomic_json(work / "run.json", {"definition": {"student": "pki"}})
            atomic_json(work / "pair/models.lock.json", read_json(lock_path("pki")))
            with patch.object(reporting, "message") as output:
                reporting.display_quality(work, {"scores": {"student": 0., "teacher": 0.}})
            text = "\n".join(call.args[0] for call in output.call_args_list)
            self.assertIn("12.750", text)
            self.assertIn("unmatched evaluation protocol", text)
            self.assertIn("coverage/decoding", text)
            self.assertIn("11,332", text)
            self.assertIn("informational only", text)

    def test_scaled_student_and_unscaled_teacher_publish_bind_and_reuse_without_mutation(self):
        with tempfile.TemporaryDirectory() as d:
            work = Path(d)
            root, _ = external.fixture(work, mode="pki")
            before = tree_manifest(root)
            with patch.object(pair, "environment", return_value=external.RUNTIME["environment"]):
                result = pair.inspect(root, full=True)
                grid = work / "grid"
                external.inputs.binding(grid, root, external.policy.settings(), create=True)
                frozen = (grid / "binding.json").read_bytes()
                external.inputs.binding(grid, root, external.policy.settings(), full=True)
                pair.approve(work)
                self.assertEqual((grid / "binding.json").read_bytes(), frozen)
            self.assertEqual(tree_manifest(root), before)
            self.assertEqual(result["external_provenance"]["student_mode"], "pki")
            student = read_json(root / "models/student_fp32/provenance.json")
            teacher = read_json(root / "models/teacher_bf16/provenance.json")
            self.assertEqual(student["profile"], CLASSIC_PROFILE)
            self.assertEqual(teacher["profile"], common.PROFILE)
            self.assertTrue(student["inventory"]["scale_decoder_outputs"])
            self.assertFalse(teacher["inventory"]["scale_decoder_outputs"])
            self.assertEqual(student["historical_steps"], 637650)
            self.assertIsNone(student["historical_source"]["claimed_base_model"])
            self.assertEqual(student["local_sft_updates"], 0)
            self.assertFalse((root / "models/student_fp32/training_state.pt").exists())

    def test_wrong_scaling_aliases_profile_or_missing_observation_fail_closed(self):
        for kind in ("scaling", "aliases", "profile", "evidence", "observation"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as d:
                root, manifest = external.fixture(Path(d), mode="pki", full_rows=False)
                directory = root / "models/student_fp32"
                provenance = read_json(directory / "provenance.json")
                if kind == "scaling":
                    provenance["inventory"]["scale_decoder_outputs"] = False
                elif kind == "aliases":
                    provenance["inventory"]["parameter_aliases"] = []
                elif kind == "profile":
                    provenance["profile"] = common.PROFILE
                elif kind == "evidence":
                    provenance.pop("output_scaling")
                else:
                    provenance["config_observations"].pop("source_loaded")
                atomic_json(directory / "provenance.json", provenance)
                marker = read_json(directory / "COMPLETE.json")
                marker["files"] = tree_manifest(directory, excluded=("COMPLETE.json",))
                atomic_json(directory / "COMPLETE.json", marker)
                manifest["artifacts"]["student"]["complete_sha256"] = sha256(directory / "COMPLETE.json")
                atomic_json(root / "prepared_pair.json", manifest)
                with self.assertRaises(ValueError):
                    pair.inspect(root, full=False, check_runtime=False)

    def test_card_history_is_checked_without_claiming_optimizer_or_rng_state(self):
        spec = read_json(lock_path("pki"))["models"]["pki_student"]
        with tempfile.TemporaryDirectory() as d:
            source = Path(d)
            card = source / "README.md"
            card.write_text("| 1.9912 | 50.0 | 637650 | 2.0479 | 34.0559 | 12.7506 |\n")
            acquire.pki_history(source, spec)
            card.write_text("| 1.9912 | 50.0 | 100000 | 2.0479 | 34.0559 | 12.7506 |\n")
            with self.assertRaisesRegex(ValueError, "reported history"):
                acquire.pki_history(source, spec)
            card.write_text("No training-results table\n")
            with self.assertRaisesRegex(ValueError, "reported history"):
                acquire.pki_history(source, spec)


if __name__ == "__main__":
    unittest.main()
