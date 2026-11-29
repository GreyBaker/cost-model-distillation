"""Operational opt-in for trusting already completed model weight files.

Never changes immutable model/pair/grid identities. Checkpoint state, fresh
downloads/exports, configs, tokenizer files and data retain full verification.
"""
from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path

ENV = "GKD_SKIP_MODEL_VERIFICATION"
FLAG = "--skip-model-verification"


def enabled():
    return os.environ.get(ENV) == "1"


def arguments():
    return [FLAG] if enabled() else []


@contextmanager
def policy(skip):
    previous = os.environ.get(ENV)
    if skip:
        os.environ[ENV] = "1"
    else:
        os.environ.pop(ENV, None)
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(ENV, None)
        else:
            os.environ[ENV] = previous


def weight_file(name):
    name = Path(name).name
    return ((name.startswith("model") and name.endswith(".safetensors"))
            or (name.startswith("pytorch_model") and name.endswith(".bin")))


def model_artifact(marker):
    identity = marker.get("identity", {})
    return (identity.get("stage") == "model" or (
        identity.get("stage") == "source" and identity.get("label") not in (None, "xsum")))


def verify_model_tree(directory, files, *, allow_skip=True):
    from . import core
    if Path(directory).is_symlink():
        raise ValueError("Symlink model artifact")
    if not enabled() or not allow_skip:
        return core.verify_tree(directory, files)
    directory = Path(directory).resolve()
    if not files:
        raise ValueError("Empty model artifact manifest")
    for name, entry in files.items():
        digest = entry.get("sha256")
        if (not isinstance(digest, str) or len(digest) != 64
                or any(char not in "0123456789abcdef" for char in digest)):
            raise ValueError("Completed model manifest lacks its original SHA256")
        path = directory / name
        if not path.resolve().is_relative_to(directory) or path.is_symlink():
            raise ValueError("Unsafe model artifact path")
        if not path.is_file() or path.stat().st_size != entry["bytes"]:
            raise ValueError(f"Model artifact missing or size changed: {path}")
        if not weight_file(name) and core.sha256(path) != digest:
            raise ValueError(f"Model metadata integrity failure: {path}")


def verify_grid_model(directory, bound):
    """Only canonical pair weights are eligible, never trained/restart weights."""
    from .core import read_json
    directory = Path(directory)
    canonical = {Path(bound["inputs"]["paths"][key]).resolve()
                 for key in ("student_checkpoint", "teacher_export")}
    verify_model_tree(directory, read_json(directory / "COMPLETE.json")["files"],
                      allow_skip=directory.resolve() in canonical)
