"""Fixed, previously measured batch choices; no calibration or timing claims."""
from __future__ import annotations

from .shared import atomic_json, read_json, sha256

MODE = "fixed-measured-batches-v1"
TRAINING_MICROBATCH = 32
EVALUATION_BATCH = 600
PROVENANCE = {
    "training": "results_and_temp/160k 13 start/external-xsum-pki-grid/pilot.json:selected.microbatch",
    "evaluation": "results_and_temp/160k 13 start/external-xsum-pki-grid/evaluation_pilot.json:batch_size",
    "confirmation": "results_and_temp/320k/summary.csv:completed rows, microbatch=32, evaluation_batch_size=600",
    "measured_runtime": "NVIDIA A100-SXM4-80GB; Transformers 5.20.2",
}


def plan():
    return {"mode": MODE, "training_microbatch": TRAINING_MICROBATCH,
            "evaluation_batch_size": EVALUATION_BATCH, "provenance": PROVENANCE,
            "calibration": False, "runtime_forecast": False,
            "recovery": "Fresh subprocess on CUDA OOM; halve to batch 1, then stop. Effective batch stays 32.",
            "limitation": "Historical measurements select defaults, not a fit or speed guarantee on this invocation."}


def training_record(root, runtime):
    # Keep the historical filename/signature key so checkpoints can use the
    # existing immutable identity machinery. This is explicitly NOT a pilot.
    return {"mode": MODE, "binding_sha256": sha256(root / "binding.json"),
            "selected": {"mode": MODE, "microbatch": TRAINING_MICROBATCH,
                         "runtime": runtime, "batch_policy": plan()},
            "result_files": []}


def evaluation_request(root, selected):
    return {"mode": MODE, "binding_sha256": sha256(root / "binding.json"),
            "training_pilot_sha256": sha256(root / "pilot.json"),
            "runtime": selected["runtime"], "batch_size": EVALUATION_BATCH}


def saved_evaluation(root, selected):
    value = read_json(root / "evaluation_pilot.json")
    if (value.get("mode") != MODE or value.get("request") != evaluation_request(root, selected)
            or type(value.get("batch_size")) is not int or value["batch_size"] != EVALUATION_BATCH
            or value.get("result_files") != []):
        raise ValueError("Fixed evaluation selection differs from bound runtime/batch policy")
    return value


def ensure_evaluation(root, bound, selected):
    from . import evalpilot, schedule
    schedule.validate_root(root)
    path = root / "evaluation_pilot.json"
    if path.exists():
        # Legacy transcript validation and identities stay exactly as before.
        result = evalpilot.saved(root, bound, selected)
        if result.get("mode") != MODE:
            original = root / "evaluation_pilot_request.json"
            evalpilot.record_provenance(root, evalpilot.request(root, bound, selected),
                [read_json(original) if original.exists() else result["request"],
                 *[read_json(entry["path"])["request"] for entry in result["result_files"]]], "reuse")
        return
    # Never reidentify completed evaluations/recovery records with a new policy.
    artifacts = list((root / "baseline").glob("evaluation*/COMPLETE.json"))
    artifacts += list((root / "milestones").glob("*/evaluation*/COMPLETE.json"))
    artifacts += list((root / "baseline").glob("evaluation_batching.json"))
    artifacts += list((root / "milestones").glob("*/evaluation_batching.json"))
    if artifacts:
        raise ValueError("Evaluation artifacts have no matching selection; preserve their original identity")
    atomic_json(path, {"mode": MODE, "request": evaluation_request(root, selected),
                      "batch_size": EVALUATION_BATCH, "result_files": [],
                      "selection": "Previously measured batch; no probes or timings in this run",
                      "provenance": PROVENANCE})
