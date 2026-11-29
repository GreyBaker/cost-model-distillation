"""Strict external-pair verification; no ML/model deserialization."""
from __future__ import annotations

from pathlib import Path
import math
import time

from .acquire import matches
from .common import (PAIR_KIND, PROFILE, ROOT, atomic_json, code, digest, environment, identity,
                     owned, pair_root, read_json, request, sha256, verify)
from gridlib.policy import PAIR_PROTOCOL as PROTOCOL
from . import quality_policy
from .sources import STUDENT_MODES, import_history, student_label
from sftlib.t5_contract import (CLASSIC_PROFILE, expected_profile, validate_config,
                                validate_inventory, validate_scaling_evidence)


def expected_artifacts(definition, quality_overridden=False, legacy_smoke=False):
    names = {
        "teacher_source": "sources/teacher", "xsum_source": "sources/xsum",
        "tokenizers": "reports/tokenizers", "corpus": "reports/corpus",
        "prepared": "student/prepared", "student": "models/student_fp32", "teacher": "models/teacher_bf16",
        "student_validation": "validation/student", "teacher_validation": "validation/teacher",
        "quality": "reports/quality",
    }
    label = student_label(definition["student"])
    if label is not None:
        names[label + "_source"] = "sources/" + label
    else:
        names.update(legacy_tokenizer="reports/legacy_tokenizer", legacy_probe="reports/legacy_probe",
                     restored_source="reports/restored_source")
    if quality_overridden:
        names["quality_override"] = quality_policy.RELATIVE
    if legacy_smoke:
        # Historical published pairs retain their exact recorded artifact set.
        # New approvals never include optional development diagnostics.
        names["smoke"] = "reports/smoke"
    return names


def stage_identity(definition, stage, **extra):
    return {"definition_sha256": digest(definition), "stage": stage, **extra}


def inspect(root, full=True, check_runtime=True, *, _candidate=None):
    root = Path(root).resolve()
    if any(p.name.lower() == "results_and_temp" for p in (root, *root.parents)):
        raise ValueError("Do not bind original uploaded results as external operational inputs")
    pair = read_json(root / "prepared_pair.json") if _candidate is None else _candidate
    definition = pair["definition"]
    if (pair.get("kind") != PAIR_KIND or pair.get("status") != "complete"
            or pair.get("protocol") != PROTOCOL or pair.get("local_sft_updates") != 0
            or definition.get("student") not in STUDENT_MODES):
        raise ValueError("Incomplete/foreign external-pair schema or protocol")
    lock_path = owned(root, "models.lock.json")
    if sha256(lock_path) != pair["models_lock_sha256"] or pair["models_lock_sha256"] != definition["models_lock_sha256"]:
        raise ValueError("Frozen external source lock changed")
    locked = read_json(lock_path)
    quality_overridden = "quality_override" in pair["artifacts"]
    legacy_smoke = "smoke" in pair["artifacts"]
    expected = expected_artifacts(definition, quality_overridden, legacy_smoke)
    if set(pair["artifacts"]) != set(expected):
        raise ValueError("External pair lacks required evidence")
    markers = {}
    for name, relative in expected.items():
        entry = pair["artifacts"][name]
        if entry.get("path") != relative:
            raise ValueError("External artifact path changed/escaped")
        path = owned(root, relative)
        if sha256(path / "COMPLETE.json") != entry["complete_sha256"]:
            raise ValueError("External artifact completion changed")
        markers[name] = verify(path, full=full, trust_models=True)
        if markers[name]["identity"]["definition_sha256"] != digest(definition):
            raise ValueError("Mixed external experiment evidence")
    label = student_label(definition["student"])
    source_labels = ["teacher", "xsum"] + ([label] if label is not None else [])
    for label in source_labels:
        spec = locked["evaluation_data"] if label == "xsum" else locked["models"][label]
        key = label + "_source"
        if markers[key]["identity"] != stage_identity(definition, "source", label=label, source=spec):
            raise ValueError("Source identity differs from frozen release lock")
        if full:
            for item in spec["files"]:
                if not matches(owned(root / "sources" / label, item["path"]), item, trust_model=label != "xsum"):
                    raise ValueError("Source bytes no longer match published immutable revision")
    for role in ("student", "teacher"):
        if markers[role]["identity"] != stage_identity(definition, "model", role=role):
            raise ValueError("Imported model identity changed")
        model_dir = owned(root, expected[role])
        cfg = read_json(model_dir / "config.json")
        profile = expected_profile(definition["student"], role)
        if cfg.get("external_pair_profile") != profile:
            raise ValueError("Native model profile/logit scaling changed")
        validate_config(cfg, profile)
        if (cfg.get("vocab_size") != 32128 or cfg.get("decoder_start_token_id") != 0
                or cfg.get("pad_token_id") != 0 or cfg.get("eos_token_id") != 1):
            raise ValueError("External model dimensions/special IDs changed")
        provenance = read_json(model_dir / "provenance.json")
        if (provenance.get("local_sft_updates") != 0 or provenance.get("profile") != profile
                or provenance.get("runtime") != pair["runtime"]):
            raise ValueError("External source provenance/runtime changed")
        history = import_history(definition["student"], role, locked)
        if any(key not in provenance or provenance[key] != value for key, value in history.items()):
            raise ValueError("External import history must not masquerade as locally measured SFT")
        inv = provenance.get("inventory", {})
        parity = provenance.get("reload_parity", {})
        if (inv.get("scale_decoder_outputs") is not (profile == CLASSIC_PROFILE) or not inv.get("shapes")
                or type(inv.get("unique_parameters")) is not int or inv["unique_parameters"] < 1
                or "parameter_aliases" not in inv or "storage_aliases" not in inv
                or parity.get("rtol") != 1e-4 or parity.get("atol") != 1e-4
                or not math.isfinite(parity.get("max_abs_error", float("nan")))):
            raise ValueError("Missing model alias/scaling/probability-reload evidence")
        if profile == CLASSIC_PROFILE:
            validate_inventory(inv, cfg, profile)
            validate_scaling_evidence(provenance.get("output_scaling"), cfg)
            observations = provenance.get("config_observations", {})
            for stage in ("source_loaded", "before_save", "reloaded"):
                observation = observations.get(stage, {})
                validate_config({**observation, "d_model": cfg["d_model"]}, profile)
                if ("tie_word_embeddings" not in observation
                        or observation.get("scale_decoder_outputs") is not True):
                    raise ValueError("Missing classic T5 config-preservation observation")
        if role == "teacher" and not provenance.get("fp32_bf16_drift"):
            raise ValueError("Missing teacher probability-drift report")
        origin_sha = (definition["restored_checkpoint_complete_sha256"] if role == "student" and
                      definition["student"] == "restored" else pair["artifacts"][
                           student_label(definition["student"]) + "_source" if role == "student"
                           else "teacher_source"]["complete_sha256"])
        if provenance.get("source_complete_sha256") != origin_sha:
            raise ValueError("Imported model no longer refers to its verified source")
        if (markers[role].get("role") != role
                or markers[role].get("precision") != ("float32" if role == "student" else "bfloat16")):
            raise ValueError("Incorrect common-initialization/teacher precision")
        if (model_dir / "training_state.pt").exists():
            raise ValueError("Imported models must not pretend to have local optimizer/RNG state")
        validation_name = role + "_validation"
        wanted = stage_identity(definition, "validation", role=role,
            model_complete_sha256=pair["artifacts"][role]["complete_sha256"],
            data_complete_sha256=pair["artifacts"]["prepared"]["complete_sha256"], protocol=PROTOCOL)
        if markers[validation_name]["identity"] != wanted:
            raise ValueError("Validation is not for the actual grid model/data")
        metrics = read_json(owned(root, expected[validation_name]) / "metrics.json")
        if (metrics.get("status") != "complete" or metrics.get("n") != 11332
                or metrics.get("split") != "validation" or metrics.get("precision") != "bfloat16"
                or metrics.get("runtime") != pair["runtime"]):
            raise ValueError("Missing full native BF16 validation")
    data = read_json(owned(root, expected["prepared"]) / "data.json")
    if data.get("counts") != {"train": 204045, "validation": 11332} or data.get("protocol") != PROTOCOL:
        raise ValueError("External prepared data coverage/protocol changed")
    if (data.get("source_complete_sha256") != pair["artifacts"]["xsum_source"]["complete_sha256"]
            or data.get("tokenizer_report_sha256") != pair["artifacts"]["tokenizers"]["complete_sha256"]
            or markers["prepared"]["identity"] != stage_identity(definition, "prepared")):
        raise ValueError("Data is not bound to the official source and audited canonical tokenizer")
    for name, stage in (("tokenizers", "tokenizers"), ("corpus", "corpus")):
        if markers[name]["identity"] != stage_identity(definition, stage):
            raise ValueError("Missing native tokenizer/corpus evidence")
    tokens = read_json(root / expected["tokenizers"] / "report.json")
    compare_keys = ("vocab_sha256", "encoding_sha256", "decoding_sha256", "special_ids", "counts")
    for role in ("student", "teacher"):
        report = tokens[role]
        if (report.get("counts") != {"edge": 8, "validation": 11332, "train": 2048}
                or report.get("special_ids") != {"pad_token_id": 0, "eos_token_id": 1, "unk_token_id": 2}
                or any(not isinstance(report.get(key), str) or len(report[key]) != 64
                       for key in ("vocab_sha256", "encoding_sha256", "decoding_sha256"))):
            raise ValueError("Incomplete tokenizer mapping/preprocessing evidence")
        entries, maximum = report.get("vocabulary_entries"), report.get("max_token_id")
        if (type(entries) is not int or type(maximum) is not int
                or not 0 < entries <= maximum + 1 <= 32128
                or report.get("padded_output_rows") != 32127 - maximum):
            raise ValueError("Missing tokenizer/output vocabulary and padded-row accounting")
    if any(tokens["student"][key] != tokens["teacher"][key] for key in compare_keys):
        raise ValueError("Student/teacher tokenization differs")
    if definition["student"] == "restored":
        for name, stage in (("legacy_tokenizer", "legacy_tokenizer"), ("legacy_probe", "legacy_probe")):
            if markers[name]["identity"] != stage_identity(definition, stage):
                raise ValueError("Restored student lacks its cross-version comparison")
        if markers["restored_source"]["identity"] != stage_identity(
                definition, "restored_source", checkpoint_complete_sha256=definition["restored_checkpoint_complete_sha256"]):
            raise ValueError("Restored student source completion changed")
        student_provenance = read_json(root / expected["student"] / "provenance.json")
        legacy = read_json(root / expected["legacy_probe"] / "report.json")
        legacy_tokens = read_json(root / expected["legacy_tokenizer"] / "report.json")["student"]
        if any(tokens["student"][key] != legacy_tokens[key] for key in compare_keys):
            raise ValueError("Restored tokenizer changed across native migration")
        migration = student_provenance.get("migration", {})
        if (legacy.get("source_complete_sha256") != definition["restored_checkpoint_complete_sha256"]
                or legacy.get("inventory") != student_provenance["inventory"]
                or migration.get("rtol") != 1e-4 or migration.get("atol") != 1e-4
                or not math.isfinite(migration.get("max_abs_error", float("nan")))
                or not (root / expected["legacy_probe"] / "probe.safetensors").is_file()):
            raise ValueError("Restored student did not pass native probability/gradient migration")
    quality_identity = stage_identity(definition, "quality", validation={
        role: pair["artifacts"][role + "_validation"]["complete_sha256"] for role in ("teacher", "student")})
    if markers["quality"]["identity"] != quality_identity:
        raise ValueError("Quality gate is not for this pair's actual evaluations")
    quality = read_json(root / expected["quality"] / "report.json")
    quality_policy.validate_report(quality)
    # Existing published override records are archived integrity/provenance only.
    # They are never required by new approvals or used to admit/reject quality.
    override = quality_policy.current_override(root, definition, full=full) if quality_overridden else None
    if full:
        from .evaluation import paired_rows
        paired_rows(root)  # Recheck real prediction coverage/reference hashes and aggregate scores, no ML import.
    approval = pair.get("approval", {})
    if (approval.get("accepted") is not True or approval.get("definition_sha256") != digest(definition)
            or approval.get("quality_complete_sha256") != pair["artifacts"]["quality"]["complete_sha256"]):
        raise ValueError("External-pair acceptance record is missing or stale")
    if legacy_smoke:
        if (markers["smoke"]["identity"] != stage_identity(definition, "smoke", models={
                role: pair["artifacts"][role]["complete_sha256"] for role in ("student", "teacher")})
                or approval.get("smoke_complete_sha256") != pair["artifacts"]["smoke"]["complete_sha256"]):
            raise ValueError("Historical smoke artifact no longer matches its archived pair approval")
    elif "smoke_complete_sha256" in approval:
        raise ValueError("Historical smoke approval refers to missing archived evidence")
    if quality_overridden:
        if (override is None or approval.get("quality_override_complete_sha256")
                != pair["artifacts"]["quality_override"]["complete_sha256"]):
            raise ValueError("Quality override is not bound to explicit pair approval")
    elif "quality_override_complete_sha256" in approval:
        raise ValueError("Pair approval refers to missing quality-override evidence")
    if pair["runtime"]["environment"]["packages"]["transformers"] != "5.20.2":
        raise ValueError("External pair was not validated with its native runtime")
    if check_runtime and environment() != pair["runtime"]["environment"]:
        raise ValueError("Use the exact validated native external environment, not the old SFT venv")
    result = {"kind": PAIR_KIND, "sft_work": str(root),
            "paths": {"student_checkpoint": str(root / expected["student"]),
                      "teacher_export": str(root / expected["teacher"])},
            "hashes": {"prepared_pair": sha256(root / "prepared_pair.json") if _candidate is None else digest(pair),
                       "student": {"checkpoint": pair["artifacts"]["student"]["complete_sha256"],
                                   "prepared": pair["artifacts"]["prepared"]["complete_sha256"]},
                       "teacher": {"export": pair["artifacts"]["teacher"]["complete_sha256"]}},
            "external_provenance": {"student_mode": definition["student"], "local_sft_updates": 0,
                                    "sources": locked, "approval": approval}}
    if override is not None:
        result["external_provenance"]["quality_override"] = override
    if "quality_policy" in pair:
        result["external_provenance"]["quality_policy"] = pair["quality_policy"]
    return result


def approve(work):
    root = pair_root(work)
    if (root / "prepared_pair.json").exists():
        return inspect(root)
    definition = request(work)["definition"]
    names = expected_artifacts(definition)
    artifacts = {}
    for name, relative in names.items():
        verify(owned(root, relative))
        artifacts[name] = {"path": relative, "complete_sha256": sha256(owned(root, relative) / "COMPLETE.json")}
    value = {"kind": PAIR_KIND, "status": "complete", "definition": definition,
             "quality_policy": "informational-only",
             "protocol": PROTOCOL, "local_sft_updates": 0, "artifacts": artifacts,
             "models_lock_sha256": sha256(root / "models.lock.json"),
             "runtime": read_json(Path(work) / "native_runtime.json"),
             "approval": {"accepted": True, "definition_sha256": digest(definition),
                          "quality_complete_sha256": artifacts["quality"]["complete_sha256"],
                          "authorization": "single-command run after technical verification; quality informational",
                          "unix_time": time.time(), "source_fingerprints": code()}}
    # Validate all backing evidence BEFORE publishing a complete pair.
    inspect(root, _candidate=value)
    atomic_json(root / "prepared_pair.json", value)
    return inspect(root)
