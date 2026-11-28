"""Read-only source selection and honest import history; no ML dependencies."""
from __future__ import annotations

import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUDENT_MODES = ("restored", "public", "weak", "pki")


def student_label(mode):
    if mode not in STUDENT_MODES:
        raise ValueError("Choose restored, public, weak or pki student explicitly")
    return {"restored": None, "public": "public_student", "weak": "weak_student",
            "pki": "pki_student"}[mode]


def lock_path(mode, root=ROOT):
    student_label(mode)
    return Path(root) / (f"models.{mode}.lock.json" if mode in ("weak", "pki") else "models.lock.json")


def weight_file(spec):
    """Legacy manifests imply safetensors; new formats must be explicit."""
    name = spec.get("weights_file", "model.safetensors")
    kind = spec.get("weights_format", "safetensors")
    if (name, kind) not in (("model.safetensors", "safetensors"),
                             ("pytorch_model.bin", "pytorch-weights-only")):
        raise ValueError("Unsupported pinned weight file/format")
    return name


def import_history(mode, role, locked=None):
    """Keep historical pair schemas valid; never infer steps from reported epochs."""
    student_label(mode)
    if role not in ("student", "teacher"):
        raise ValueError("Unknown imported model role")
    restored = role == "student" and mode == "restored"
    history = {"origin": "restored-local-sft" if restored else "external-public-sft",
               "historical_steps": 100000 if role == "student" else 8000,
               "historical_steps_status": "verified-local-completion" if restored else "publisher-reported"}
    if role == "student" and mode in ("weak", "pki"):
        spec = locked["models"][student_label(mode)]
        epochs = spec["publisher_reported_sft_epochs"]
        steps = spec.get("publisher_reported_sft_steps")
        if (type(epochs) not in (int, float) or not math.isfinite(epochs) or epochs <= 0
                or steps is not None and (type(steps) is not int or steps <= 0)):
            raise ValueError("Selected student source must preserve its reported training history")
        history.update(
            historical_steps=steps, historical_steps_status=(
                "publisher-reported" if steps is not None else "unknown-publisher-reports-epochs"),
            historical_epochs=epochs, historical_epochs_status="publisher-reported",
            historical_optimizer=spec["publisher_reported_optimizer"],
            historical_source={"repo_id": spec["repo_id"], "revision": spec["revision"],
                               "claimed_base_model": spec["claimed_base_model"]})
        if steps is not None:
            history["historical_steps_source"] = spec["publisher_reported_sft_steps_source"]
        if mode == "pki":
            history["historical_source"]["claimed_base_model_status"] = spec["claimed_base_model_status"]
    return history
