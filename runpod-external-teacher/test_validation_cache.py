"""Trusted external-validation cache regressions; tiny files, no ML or network."""
from __future__ import annotations

import builtins
import contextlib
import json
from pathlib import Path
import socket
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_external as support
from external_workflow import common, controller, evaluation
from gridlib.policy import PROTOCOL
from sftlib.core import atomic_json, read_json, sha256, tree_manifest


@contextlib.contextmanager
def lightweight_only():
    """Even a cache hit must not import ML, probe runtime or read large payloads."""
    original_import, original_open = builtins.__import__, Path.open
    blocked = {"torch", "transformers", "datasets", "numpy", "accelerate", "pyarrow",
               "safetensors", "tokenizers", "rouge_score", "sentencepiece"}

    def guarded_import(name, *args, **kwargs):
        if name.split(".")[0] in blocked:
            raise AssertionError("Cache lookup imported ML: " + name)
        return original_import(name, *args, **kwargs)

    def guarded_open(path, *args, **kwargs):
        if (path.name == "predictions.jsonl"
                or path.suffix in {".safetensors", ".bin", ".arrow", ".parquet", ".pt"}):
            raise AssertionError("Cache lookup read a large payload: " + str(path))
        return original_open(path, *args, **kwargs)

    with contextlib.ExitStack() as stack:
        stack.enter_context(patch("builtins.__import__", side_effect=guarded_import))
        stack.enter_context(patch.object(Path, "open", guarded_open))
        stack.enter_context(patch.object(socket.socket, "connect",
                                        side_effect=AssertionError("Cache lookup used network")))
        for module, name in ((evaluation, "runtime"), (common, "runtime"),
                             (common, "environment"), (evaluation, "load_model"),
                             (evaluation, "load_tokenizer"), (evaluation, "load_data")):
            stack.enter_context(patch.object(module, name,
                                             side_effect=AssertionError("Cache lookup called " + name)))
        yield


def snapshot(directory):
    """Include file names, bytes and mtimes: no sidecar or identical-byte rewrite."""
    return (tree_manifest(directory),
            {path.relative_to(directory).as_posix(): path.stat().st_mtime_ns
             for path in directory.rglob("*") if path.is_file()})


@contextlib.contextmanager
def restore_files(*paths):
    saved = {path: path.read_bytes() for path in paths}
    try:
        yield
    finally:
        for path, value in saved.items():
            path.write_bytes(value)


def reseal(directory):
    """Only test-owned corruption fixtures are resealed, never a real cache."""
    marker = read_json(directory / "COMPLETE.json")
    marker["files"] = tree_manifest(directory, excluded=("COMPLETE.json",))
    atomic_json(directory / "COMPLETE.json", marker)


class ValidationCacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.work = Path(self.temp.name)
        self.root, self.manifest = support.fixture(self.work)
        self.validation = self.root / "validation/student"

    def assert_rejected_read_only(self):
        before = snapshot(self.work)
        with lightweight_only(), self.assertRaises(ValueError):
            evaluation.cached_validation(self.work, "student")
        self.assertEqual(snapshot(self.work), before)

    def test_existing_format_reused_read_only_in_all_four_modes_and_both_roles(self):
        for mode in ("public", "restored", "weak", "pki"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as d:
                work = Path(d)
                root, _ = support.fixture(work, mode)
                before = snapshot(work)
                for role in ("student", "teacher"):
                    directory = root / "validation" / role
                    metrics = read_json(directory / "metrics.json")
                    expected = common.identity(work, "validation", role=role,
                        model_complete_sha256=sha256(evaluation.model_path(work, role) / "COMPLETE.json"),
                        data_complete_sha256=sha256(root / "student/prepared/COMPLETE.json"),
                        protocol=PROTOCOL)
                    with lightweight_only(), patch.object(evaluation, "verify", wraps=common.verify) as verify:
                        self.assertEqual(evaluation.cached_validation(work, role), metrics)
                    verify.assert_called_once_with(directory, expected, full=False)
                self.assertEqual(snapshot(work), before)

    def test_direct_evaluate_hits_before_ml_imports_model_verification_and_batch_checks(self):
        before = snapshot(self.work)
        for role in ("student", "teacher"):
            with self.subTest(role=role), lightweight_only(), \
                    patch.object(evaluation, "temporary", side_effect=AssertionError("New attempt on cache hit")), \
                    patch.object(evaluation, "publish", side_effect=AssertionError("Republished cache")):
                evaluation.evaluate(self.work, role, 0)
        self.assertEqual(snapshot(self.work), before)

    def test_missing_cache_returns_none_and_preserves_unpublished_attempt(self):
        # An absent final directory is a miss, not a reason to inspect model weights.
        attempt = self.validation.with_name(".student-owned.incomplete")
        self.validation.rename(attempt)
        before = snapshot(self.work)
        with lightweight_only():
            self.assertIsNone(evaluation.cached_validation(self.work, "student"))
        self.assertEqual(snapshot(self.work), before)
        absent = self.work / "not-created"
        with lightweight_only():
            self.assertIsNone(evaluation.cached_validation(absent, "teacher"))
        self.assertFalse(absent.exists())

    def test_published_directory_without_completion_is_not_a_cache_miss_or_overwritten(self):
        (self.validation / "COMPLETE.json").unlink()
        self.assert_rejected_read_only()
        before = snapshot(self.work)
        with lightweight_only(), self.assertRaises(ValueError):
            evaluation.evaluate(self.work, "student", 16)
        self.assertEqual(snapshot(self.work), before)

    def test_incomplete_foreign_and_unmanifested_published_cache_fail_closed(self):
        marker_path = self.validation / "COMPLETE.json"
        original = read_json(marker_path)
        for field, value in (("status", "incomplete"), ("kind", "foreign"),
                             ("identity", {**original["identity"], "role": "teacher"})):
            with self.subTest(field=field), restore_files(marker_path):
                atomic_json(marker_path, {**original, field: value})
                self.assert_rejected_read_only()
        extra = self.validation / "unmanifested.txt"
        extra.write_text("test-only extra file", encoding="utf-8")
        self.assert_rejected_read_only()

    def test_missing_published_payloads_fail_closed(self):
        for name in ("metrics.json", "predictions.jsonl"):
            path = self.validation / name
            with self.subTest(name=name), restore_files(path):
                path.unlink()
                self.assert_rejected_read_only()

    def test_new_definition_model_data_or_protocol_cannot_reuse_wrong_evaluation(self):
        paths = [self.work / "run.json",
                 evaluation.model_path(self.work, "student") / "COMPLETE.json",
                 self.root / "student/prepared/COMPLETE.json",
                 self.validation / "COMPLETE.json"]
        for kind in ("mode", "source", "restored_checkpoint", "model", "data", "protocol"):
            with self.subTest(kind=kind), restore_files(*paths):
                if kind in ("mode", "source", "restored_checkpoint"):
                    request = read_json(paths[0])
                    key, value = {"mode": ("student", "pki"),
                                  "source": ("models_lock_sha256", "f" * 64),
                                  "restored_checkpoint": ("restored_checkpoint_complete_sha256", "d" * 64)}[kind]
                    request["definition"][key] = value
                    atomic_json(paths[0], request)
                elif kind in ("model", "data"):
                    path = paths[1 if kind == "model" else 2]
                    atomic_json(path, {**read_json(path), "test_new_artifact": True})
                else:
                    marker = read_json(paths[3])
                    marker["identity"]["protocol"] = {**PROTOCOL, "loss_temperature": 2.}
                    atomic_json(paths[3], marker)
                self.assert_rejected_read_only()

    def test_small_metrics_hash_and_prediction_size_and_published_hash_are_checked(self):
        metrics_path = self.validation / "metrics.json"
        prediction_path = self.validation / "predictions.jsonl"
        marker_path = self.validation / "COMPLETE.json"
        for kind in ("metrics_hash", "prediction_size", "prediction_hash", "published_hash"):
            with self.subTest(kind=kind), restore_files(metrics_path, prediction_path, marker_path):
                if kind == "metrics_hash":
                    metrics = read_json(metrics_path)
                    metrics["scores"]["rouge2"] = 12.
                    atomic_json(metrics_path, metrics)
                elif kind == "prediction_size":
                    with prediction_path.open("ab") as stream:
                        stream.write(b"\n")
                elif kind == "prediction_hash":
                    metrics = read_json(metrics_path)
                    metrics["predictions_sha256"] = "0" * 64
                    atomic_json(metrics_path, metrics)
                    reseal(self.validation)
                else:
                    marker = read_json(marker_path)
                    marker["files"]["predictions.jsonl"]["sha256"] = "0" * 64
                    atomic_json(marker_path, marker)
                self.assert_rejected_read_only()

    def test_completed_metadata_requires_validation_11332_bf16_and_finite_scores(self):
        metrics_path, marker_path = self.validation / "metrics.json", self.validation / "COMPLETE.json"
        original = read_json(metrics_path)
        changes = [{"status": "incomplete"}, {"split": "train"}, {"n": 11331},
                   {"precision": "float32"}, {"scores": {"rouge1": 10., "rougeL": 10.}}]
        changes += [{"scores": {**original["scores"], "rouge2": value}}
                    for value in (float("nan"), float("inf"), -float("inf"), "10")]
        for change in changes:
            with self.subTest(change=change), restore_files(metrics_path, marker_path):
                # Deliberately malformed JSON numbers cannot pass atomic_json's writer.
                metrics_path.write_text(json.dumps({**original, **change}), encoding="utf-8")
                reseal(self.validation)
                self.assert_rejected_read_only()

    def test_saved_runtime_mismatch_rejected_without_probing_current_runtime(self):
        runtime_path = self.work / "native_runtime.json"
        atomic_json(runtime_path, {**support.RUNTIME, "gpu": {"name": "another GPU"}})
        self.assert_rejected_read_only()

    def test_no_saved_runtime_needs_no_new_runtime_receipt(self):
        (self.work / "native_runtime.json").unlink()
        before = snapshot(self.work)
        expected = read_json(self.validation / "metrics.json")
        with lightweight_only():
            self.assertEqual(evaluation.cached_validation(self.work, "student"), expected)
        self.assertEqual(snapshot(self.work), before)

    def test_trusted_fast_path_does_not_replace_explicit_full_payload_verification(self):
        path = self.validation / "predictions.jsonl"
        original = path.read_bytes()
        # Same size, unlike the detectable truncated-file case. Sole directory
        # control is the trust boundary; explicit/full audits still hash payloads.
        path.write_bytes(original.replace(b"summary", b"changed", 1))
        expected = read_json(self.validation / "metrics.json")
        with lightweight_only():
            self.assertEqual(evaluation.cached_validation(self.work, "student"), expected)
        with self.assertRaises(ValueError):
            common.verify(self.validation, full=True)


class ControllerValidationCacheTests(unittest.TestCase):
    def execute(self, root, hits=(), **kwargs):
        metrics = {"status": "complete", "split": "validation", "n": 11332,
                   "precision": "bfloat16", "scores": {"rouge1": 10., "rouge2": 10., "rougeL": 10.}}
        with patch.object(evaluation, "cached_validation",
                          side_effect=lambda work, role: metrics if role in hits else None) as cache, \
                patch.object(controller, "message", wraps=controller.message) as messages:
            result = support.ControllerTests().execute(root, **kwargs)
        work = result[0]
        self.assertEqual(cache.call_args_list[0].args, (work, "student"))
        self.assertEqual({call.args[1] for call in cache.call_args_list}, {"student", "teacher"})
        return result, [str(call.args[0]) for call in messages.call_args_list]

    def test_roles_skip_independently_but_quality_pair_and_grid_still_run(self):
        for hits in ((), ("student",), ("teacher",), ("student", "teacher")):
            with self.subTest(hits=hits), tempfile.TemporaryDirectory() as d:
                (work, calls, batches, approvals), messages = self.execute(Path(d), hits, quality=False)
                expected = [(role + "-validation", batch)
                            for role, batch in (("student", 16), ("teacher", 4)) if role not in hits]
                self.assertEqual(batches, expected)
                for role in hits:
                    self.assertNotIn(role + "-validation", calls)
                    self.assertTrue(any(role in text.lower() and
                                        ("reus" in text.lower() or "cache" in text.lower()) for text in messages))
                self.assertEqual(calls[-2:], ["quality", "grid-run"])
                self.assertEqual(approvals, 1)
                self.assertEqual(read_json(work / "status.json")["phase"], "complete")
                records_path = work / "validation_cache_hits.jsonl"
                records = ([json.loads(line) for line in records_path.read_text().splitlines()]
                           if records_path.exists() else [])
                self.assertEqual([record["role"] for record in records], list(hits))

    def test_hit_precedes_stale_or_malformed_batch_records_and_appends_reuse_log(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (work, _, _, _), _ = self.execute(root, ("student", "teacher"))
            records_path = work / "validation_cache_hits.jsonl"
            first_records = records_path.read_bytes()
            paths = [work / f"{role}_validation_batch.json" for role in ("student", "teacher")]
            paths[0].write_text("not JSON: stale recovery state", encoding="utf-8")
            atomic_json(paths[1], {"definition_sha256": "foreign", "batch_size": 0})
            before = {path: path.read_bytes() for path in paths}
            (_, calls, batches, approvals), _ = self.execute(root, ("student", "teacher"),
                                                            grid_name="resumed-grid")
            self.assertEqual(batches, [])
            self.assertEqual(calls[-2:], ["quality", "grid-run"])
            self.assertEqual(approvals, 1)
            self.assertEqual({path: path.read_bytes() for path in paths}, before)
            self.assertTrue(records_path.read_bytes().startswith(first_records))
            self.assertEqual(len(records_path.read_text().splitlines()), 4)

    def test_cache_miss_keeps_typed_oom_halving_and_saved_batch_resume(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (work, _, batches, _), _ = self.execute(root, oom=True)
            self.assertEqual(batches, [("student-validation", 16), ("teacher-validation", 4),
                                       ("teacher-validation", 2)])
            self.assertEqual(read_json(work / "teacher_validation_batch.json")["batch_size"], 2)
            (_, _, resumed, _), _ = self.execute(root, grid_name="resumed-grid")
            self.assertEqual(resumed, [("student-validation", 16), ("teacher-validation", 2)])

    def test_uncached_role_still_rejects_foreign_recovery_record(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (work, _, _, _), _ = self.execute(root)
            atomic_json(work / "teacher_validation_batch.json",
                        {"definition_sha256": "foreign", "batch_size": 2})
            with patch.object(evaluation, "cached_validation",
                              side_effect=lambda work, role: {"n": 11332} if role == "student" else None), \
                    self.assertRaisesRegex(ValueError, "Foreign validation recovery batch"):
                support.ControllerTests().execute(root, grid_name="resumed-grid")


if __name__ == "__main__":
    unittest.main()
