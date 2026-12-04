"""Read-only source selection and honest import history; no ML dependencies."""
from __future__ import annotations

import math
import copy
STUDENT_MODES = ("restored", "public", "weak", "pki")


def student_label(mode):
    if mode not in STUDENT_MODES:
        raise ValueError("Choose restored, public, weak or pki student explicitly")
    return {"restored": None, "public": "public_student", "weak": "weak_student",
            "pki": "pki_student"}[mode]


def specifications(mode="restored"):
    """A detached snapshot of the hardcoded pins; never read repository JSON."""
    from .pins import TEACHER, PUBLIC_STUDENT, WEAK_STUDENT, PKI_STUDENT, XSUM
    label = student_label(mode)
    models = {"teacher": TEACHER}
    if label is not None:
        models[label] = {"public": PUBLIC_STUDENT, "weak": WEAK_STUDENT, "pki": PKI_STUDENT}[mode]
    return copy.deepcopy({"schema": "external-xsum-sources-v1", "models": models, "evaluation_data": XSUM})


def manifest(definition, root):
    """Read embedded pins, or verify an existing immutable legacy receipt."""
    from .common import owned, read_json, sha256
    if "sources" in definition:
        value = definition["sources"]
    else:
        path = owned(root, "models.lock.json")
        if sha256(path) != definition["models_lock_sha256"]:
            raise ValueError("Frozen external source lock changed")
        return read_json(path)  # Historical identities bind these exact receipt bytes.
    expected = specifications(definition["student"])
    label = student_label(definition["student"])
    models = {key: value["models"][key] for key in ("teacher", *([label] if label else []))}
    if models != expected["models"] or value["evaluation_data"] != expected["evaluation_data"]:
        raise ValueError("Pinned source constants differ from frozen experiment sources")
    return value


def work_manifest(work):
    from .common import request
    return manifest(request(work)["definition"], work)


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
