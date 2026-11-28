"""Pinned source manifests and read-only plans; no ML, GPU or downloads."""
from __future__ import annotations

import copy
import hashlib
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan


class PlanTests(unittest.TestCase):
    def setUp(self):
        self.scheme = plan.read(plan.ROOT / "scheme.json")
        self.original = plan.read(plan.ROOT / "models.lock.json")
        self.weak = plan.read(plan.ROOT / "models.weak.lock.json")

    def validate(self, locked):
        return plan.validate(copy.deepcopy(self.scheme), locked)

    def test_existing_lock_bytes_and_existing_sources_are_preserved(self):
        # Existing requests bind this exact file hash, not just JSON equivalence.
        self.assertEqual(hashlib.sha256((plan.ROOT / "models.lock.json").read_bytes()).hexdigest(),
                         "bc2bc070fdfa0ae85b558f7c5d193f9ad3fc5f2a8b90362aec281c8c604a08aa")
        self.assertEqual(self.weak["schema"], self.original["schema"])
        self.assertEqual(self.weak["models"]["teacher"], self.original["models"]["teacher"])
        self.assertEqual(self.weak["evaluation_data"], self.original["evaluation_data"])
        self.assertEqual(set(self.original["models"]), {"teacher", "public_student"})
        self.assertEqual(set(self.weak["models"]), {"teacher", "weak_student"})
        self.validate(self.original)
        self.validate(self.weak)

    def test_weak_candidate_has_explicit_bin_and_honest_reported_history(self):
        spec = self.weak["models"]["weak_student"]
        self.assertEqual(spec["repo_id"], "spacemanidol/flan-t5-small-xsum")
        self.assertEqual(spec["revision"], "2fbdf3057b6c67eb177268f25fc3fabb8d38a088")
        self.assertEqual(spec["weights_file"], "pytorch_model.bin")
        self.assertEqual(spec["weights_format"], "pytorch-weights-only")
        self.assertEqual(spec["publisher_reported_sft_steps"], 9561)
        self.assertEqual(spec["publisher_reported_sft_steps_source"], "trainer_state.json:global_step")
        self.assertEqual(spec["publisher_reported_sft_epochs"], 3.0)
        self.assertEqual(spec["publisher_reported_optimizer"], "Adam")
        self.assertEqual(spec["publisher_reported_validation_count"], 11327)
        self.assertEqual(spec["publisher_reported_validation_rouge2"], 11.0862)
        self.assertFalse(spec["publisher_pinned_dataset_revision"])
        self.assertEqual(spec["saved_config"], {"tie_word_embeddings": False})
        files = {item["path"]: item for item in spec["files"]}
        self.assertEqual(files["pytorch_model.bin"], {
            "path": "pytorch_model.bin", "bytes": 307910149,
            "sha256": "460d95b3f16a943a78da1804912feab645cbf13e606678a03d4c5d1d45c65e1c"})
        self.assertNotIn("model.safetensors", files)
        self.assertNotIn("training_args.bin", files)
        self.assertTrue({"README.md", "eval_results.json", "trainer_state.json"} <= files.keys())
        self.assertEqual(files["trainer_state.json"], {
            "path": "trainer_state.json", "bytes": 2628,
            "git_blob_sha1": "6dd4e1b6537f70db2cf29274a1bcb22f1f7f3a54"})
        self.assertEqual(set(spec["tokenizer_files"]), {
            "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "spiece.model"})
        self.assertEqual(files["spiece.model"], {
            "path": "spiece.model", "bytes": 791656,
            "sha256": "d60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86"})

    def test_weak_plan_reads_only_its_separate_lock_and_never_requests_restoration(self):
        with patch.object(plan, "read", wraps=plan.read) as reads:
            result = plan.build("weak")
        self.assertEqual([call.args[0].name for call in reads.call_args_list],
                         ["scheme.json", "models.weak.lock.json"])
        self.assertEqual(result["student_mode"], "weak")
        self.assertEqual(result["student"], self.weak["models"]["weak_student"])
        self.assertIn("download_and_verify_locked_weak_student_sources", result["stages"])
        self.assertNotIn("download_and_verify_locked_public_student_sources", result["stages"])
        self.assertFalse(any("legacy" in stage or "restored" in stage for stage in result["stages"]))
        self.assertEqual(result["local_sft_updates"], 0)
        self.assertFalse(result["periodic_greedy_monitor"])
        self.assertEqual(result["execution"]["command"], "external_teacher.py --student weak run")
        self.assertIn("external_teacher.py --student weak run", result["warning"])

    def test_existing_modes_still_use_original_lock_and_default_remains_restored(self):
        for mode in ("restored", "public"):
            with self.subTest(mode=mode), patch.object(plan, "read", wraps=plan.read) as reads:
                result = plan.build(mode)
            self.assertEqual(reads.call_args_list[-1].args[0].name, "models.lock.json")
            self.assertFalse(any("weak" in stage for stage in result["stages"]))
            if mode == "public":
                self.assertEqual(result["student"], self.original["models"]["public_student"])
                self.assertIn("download_and_verify_locked_public_student_sources", result["stages"])
            else:
                self.assertEqual(result, plan.build())
                self.assertIn("verify_copied_complete_100k_student_read_only", result["stages"])
        with self.assertRaisesRegex(ValueError, "explicitly"):
            plan.build("automatic")

    def test_weight_selection_requires_matching_explicit_file_and_format(self):
        mutations = [
            lambda spec: spec.pop("weights_file"),
            lambda spec: spec.pop("weights_format"),
            lambda spec: spec.update(weights_file="model.safetensors"),
            lambda spec: spec.update(weights_format="safetensors"),
            lambda spec: spec.update(weights_format="pickle"),
            lambda spec: spec.update(weights_file="../pytorch_model.bin"),
            lambda spec: spec.update(weights_file="alternate.bin"),
        ]
        for change in mutations:
            locked = copy.deepcopy(self.weak)
            change(locked["models"]["weak_student"])
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.validate(locked)

    def test_missing_alternate_or_undeclared_weights_do_not_trigger_fallback(self):
        for mode in ("missing", "extra", "implicit_bin", "sharded"):
            locked = copy.deepcopy(self.weak)
            spec = locked["models"]["weak_student"]
            weights = next(item for item in spec["files"] if item["path"] == "pytorch_model.bin")
            if mode == "missing":
                spec["files"].remove(weights)
            elif mode == "implicit_bin":
                spec.pop("weights_file")
                spec.pop("weights_format")
            else:
                extra = dict(weights)
                extra["path"] = "model.safetensors" if mode == "extra" else "pytorch_model.bin.index.json"
                spec["files"].append(extra)
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "weight source"):
                self.validate(locked)

    def test_every_declared_candidate_tokenizer_asset_and_config_are_required(self):
        for name in ("config.json", *self.weak["models"]["weak_student"]["tokenizer_files"]):
            locked = copy.deepcopy(self.weak)
            spec = locked["models"]["weak_student"]
            spec["files"] = [item for item in spec["files"] if item["path"] != name]
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "incomplete model"):
                self.validate(locked)

    def test_invalid_tokenizer_asset_declarations_fail_closed(self):
        for names in (None, "", [], ["spiece.model"], ["tokenizer.json", "tokenizer.json"],
                      ["tokenizer.json", 1], ["tokenizer.json", "../outside"]):
            locked = copy.deepcopy(self.weak)
            locked["models"]["weak_student"]["tokenizer_files"] = names
            with self.subTest(names=names), self.assertRaises(ValueError):
                self.validate(locked)

    def test_existing_pin_hash_size_and_path_checks_apply_to_new_source(self):
        for kind in ("branch", "zero_size", "bool_size", "unsafe", "absolute", "windows",
                     "duplicate", "bad_hash", "two_hashes", "no_hash"):
            locked = copy.deepcopy(self.weak)
            spec = locked["models"]["weak_student"]
            item = spec["files"][0]
            if kind == "branch":
                spec["revision"] = "main"
            elif kind in ("zero_size", "bool_size"):
                item["bytes"] = 0 if kind == "zero_size" else True
            elif kind in ("unsafe", "absolute", "windows"):
                item["path"] = {"unsafe": "../outside", "absolute": "/outside",
                                "windows": "C:\\outside"}[kind]
            elif kind == "duplicate":
                spec["files"].append(dict(item))
            elif kind == "bad_hash":
                item["git_blob_sha1"] = "0" * 39
            elif kind == "two_hashes":
                item["sha256"] = "0" * 64
            else:
                item.pop("git_blob_sha1")
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                self.validate(locked)


if __name__ == "__main__":
    unittest.main()
