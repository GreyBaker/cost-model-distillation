"""Pinned source manifests and read-only plans; no ML, GPU or downloads."""
from __future__ import annotations

import copy
import hashlib
import io
import json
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
        self.pki = plan.read(plan.ROOT / "models.pki.lock.json")

    def validate(self, locked):
        return plan.validate(copy.deepcopy(self.scheme), locked)

    def test_existing_lock_bytes_and_existing_sources_are_preserved(self):
        # Existing requests bind this exact file hash, not just JSON equivalence.
        self.assertEqual(hashlib.sha256((plan.ROOT / "models.lock.json").read_bytes()).hexdigest(),
                          "bc2bc070fdfa0ae85b558f7c5d193f9ad3fc5f2a8b90362aec281c8c604a08aa")
        self.assertEqual(hashlib.sha256((plan.ROOT / "models.weak.lock.json").read_bytes()).hexdigest(),
                         "eb8a492039b1a8908e782b3696b940c32f78584ddb91d44feed2891803c903d5")
        self.assertEqual(self.weak["schema"], self.original["schema"])
        self.assertEqual(self.weak["models"]["teacher"], self.original["models"]["teacher"])
        self.assertEqual(self.weak["evaluation_data"], self.original["evaluation_data"])
        self.assertEqual(set(self.original["models"]), {"teacher", "public_student"})
        self.assertEqual(set(self.weak["models"]), {"teacher", "weak_student"})
        self.validate(self.original)
        self.validate(self.weak)

    def test_pki_lock_reuses_exact_teacher_and_evaluation_data_without_other_candidates(self):
        self.assertEqual(self.pki["schema"], self.original["schema"])
        self.assertEqual(self.pki["models"]["teacher"], self.original["models"]["teacher"])
        self.assertEqual(self.pki["evaluation_data"], self.original["evaluation_data"])
        self.assertEqual(set(self.pki["models"]), {"teacher", "pki_student"})
        self.assertTrue(self.pki["metadata_only"])
        self.assertFalse(self.pki["weights_downloaded_or_evaluated_here"])
        self.validate(self.pki)

    def test_pki_source_is_safetensors_only_with_exact_pins(self):
        spec = self.pki["models"]["pki_student"]
        self.assertEqual(spec["repo_id"], "pki/t5-small-finetuned_xsum")
        self.assertEqual(spec["revision"], "2239ec3bb627854d6287079ff116ee3c95ea5d5d")
        self.assertEqual(spec["weights_file"], "model.safetensors")
        self.assertEqual(spec["weights_format"], "safetensors")
        files = {item["path"]: item for item in spec["files"]}
        self.assertEqual(files, {
            "README.md": {"path": "README.md", "bytes": 6930,
                          "git_blob_sha1": "fdfb9bc9dc04f2d462c9a41654fecdb4202f15d0"},
            "config.json": {"path": "config.json", "bytes": 1404,
                            "git_blob_sha1": "a716d07bee233622761abe8b9a64698c6bdee61e"},
            "model.safetensors": {"path": "model.safetensors", "bytes": 242041896,
                                  "sha256": "f603140d21c983f508a8ba813cfa885b5cf64f40e38f02d32c59ba8ac30d9fdb"},
            "special_tokens_map.json": {"path": "special_tokens_map.json", "bytes": 1786,
                                        "git_blob_sha1": "881bdbffc06e471924ecea57f962bc5f8e2a9f21"},
            "spiece.model": {"path": "spiece.model", "bytes": 791656,
                             "sha256": "d60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86"},
            "tokenizer.json": {"path": "tokenizer.json", "bytes": 1387489,
                               "git_blob_sha1": "a61739a90ee368cbd354055e3b93c5634b04eab9"},
            "tokenizer_config.json": {"path": "tokenizer_config.json", "bytes": 1943,
                                      "git_blob_sha1": "9da50ef58e73efcfed752ffd1010fbd06eed4b88"},
        })
        self.assertEqual(set(spec["tokenizer_files"]), {
            "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "spiece.model"})
        self.assertNotIn("pytorch_model.bin", files)
        self.assertNotIn("training_args.bin", files)
        self.assertNotIn("trainer_state.json", files)

    def test_pki_history_uses_card_evidence_without_inventing_lineage_or_protocol(self):
        spec = self.pki["models"]["pki_student"]
        self.assertEqual(spec["publisher_reported_sft_steps"], 637650)
        self.assertEqual(spec["publisher_reported_sft_steps_source"], "README.md:training_results_final_row")
        self.assertEqual(spec["publisher_reported_sft_epochs"], 50.0)
        self.assertEqual(spec["publisher_reported_optimizer"], "Adam")
        self.assertEqual(spec["publisher_reported_validation_rouge2"], 12.7506)
        self.assertEqual(spec["publisher_reported_validation_rouge2_source"],
                         "README.md:training_results_final_row")
        self.assertIsNone(spec["publisher_reported_validation_count"])
        self.assertIsNone(spec["publisher_reported_training_split"])
        self.assertIsNone(spec["publisher_reported_decoding"])
        self.assertIsNone(spec["claimed_base_model"])
        self.assertEqual(spec["claimed_base_model_status"], "undocumented; card self-reference")
        self.assertFalse(spec["publisher_pinned_dataset_revision"])
        self.assertEqual(spec["saved_transformers_version"], "4.12.0.dev0")
        self.assertEqual(spec["hub_reported_parameter_count"], 60506624)
        cfg = spec["saved_config"]
        self.assertEqual((cfg["num_layers"], cfg["num_decoder_layers"], cfg["d_model"],
                          cfg["feed_forward_proj"], cfg["vocab_size"]), (6, 6, 512, "relu", 32128))
        self.assertNotIn("tie_word_embeddings", cfg)
        self.assertNotIn("scale_decoder_outputs", cfg)
        self.assertEqual(spec["source_config_defaults"],
                         {"tie_word_embeddings": True, "scale_decoder_outputs": True})

    def test_pki_plan_reads_only_selected_lock_and_requires_explicit_execution(self):
        with patch.object(plan, "read", wraps=plan.read) as reads:
            result = plan.build("pki")
        self.assertEqual([call.args[0].name for call in reads.call_args_list],
                         ["scheme.json", "models.pki.lock.json"])
        self.assertEqual(result["student_mode"], "pki")
        self.assertEqual(result["student"], self.pki["models"]["pki_student"])
        self.assertIn("download_and_verify_locked_pki_student_sources", result["stages"])
        self.assertFalse(any("legacy" in stage or "restored" in stage or "weak" in stage
                             or "public_student" in stage for stage in result["stages"]))
        self.assertEqual(result["local_sft_updates"], 0)
        self.assertFalse(result["periodic_greedy_monitor"])
        self.assertEqual(result["execution"]["command"], "external_teacher.py --student pki run")
        self.assertIn("external_teacher.py --student pki run", result["warning"])
        self.assertEqual(result["grid_totals"], plan.build()["grid_totals"])
        self.assertEqual(result["teacher"], plan.build()["teacher"])

    def test_pki_cli_plan_is_read_only_without_ml_imports(self):
        before = set(sys.modules)
        with patch.object(sys, "argv", ["plan.py", "--student", "pki", "--json"]), \
                patch.object(sys, "stdout", new_callable=io.StringIO) as output, \
                patch.object(Path, "write_text", side_effect=AssertionError("Plan must not write")), \
                patch.object(Path, "write_bytes", side_effect=AssertionError("Plan must not write")), \
                patch.object(Path, "mkdir", side_effect=AssertionError("Plan must not create directories")):
            plan.main()
        self.assertEqual(json.loads(output.getvalue())["student_mode"], "pki")
        self.assertFalse(any(name.split(".")[0] in ("torch", "transformers", "datasets",
                                                  "huggingface_hub", "external_teacher")
                             for name in set(sys.modules) - before))

    def test_legacy_plan_outputs_remain_identical(self):
        for mode, digest in {
            "restored": "120d9964eea1fabaab4446e9c8e49dc6cb7caf6a821d46345ab13066e4d6d8fa",
            "public": "1af775e3ce4d43a2e750340c741977db2776ac43a030103e485d5ef38c0c10c9",
            "weak": "0fc4fdfacb7c46165cc667ed29f8819b82fe7ea9d528c7a6fb62ff7c6de5ded6",
        }.items():
            with self.subTest(mode=mode):
                self.assertEqual(hashlib.sha256(json.dumps(plan.build(mode), sort_keys=True).encode()).hexdigest(),
                                 digest)

    def test_pki_missing_or_ambiguous_weights_and_missing_assets_fail_closed(self):
        spec = self.pki["models"]["pki_student"]
        for name in ("config.json", "model.safetensors", *spec["tokenizer_files"]):
            locked = copy.deepcopy(self.pki)
            candidate = locked["models"]["pki_student"]
            candidate["files"] = [item for item in candidate["files"] if item["path"] != name]
            with self.subTest(missing=name), self.assertRaises(ValueError):
                self.validate(locked)
        for name in ("pytorch_model.bin", "model.safetensors.index.json"):
            locked = copy.deepcopy(self.pki)
            candidate = locked["models"]["pki_student"]
            candidate["files"].append({"path": name, "bytes": 10, "sha256": "0" * 64})
            with self.subTest(extra=name), self.assertRaisesRegex(ValueError, "weight source"):
                self.validate(locked)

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
