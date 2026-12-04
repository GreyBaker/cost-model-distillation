"""Full held-out validation; no periodic training monitor."""
from __future__ import annotations

import json
import math
from pathlib import Path
import time

from .common import (atomic_json, cached, digest, identity, pair_root, publish, read_json,
                     request, runtime, sha256, temporary, verify)
from .data import load as load_data, tokenizer as load_tokenizer
from .models import load_model
from sftlib.console import message, progress
from gridlib.policy import PAIR_PROTOCOL as PROTOCOL, VALIDATION_N
from sftlib.t5_contract import expected_profile


def model_path(work, role):
    return pair_root(work) / "models" / f"{role}_{'fp32' if role == 'student' else 'bf16'}"


def validation_identity(work, role):
    if role not in ("student", "teacher"):
        raise ValueError("Unknown external validation role")
    return identity(work, "validation", role=role,
        model_complete_sha256=sha256(model_path(work, role) / "COMPLETE.json"),
        data_complete_sha256=sha256(pair_root(work) / "student/prepared/COMPLETE.json"),
        protocol=PROTOCOL)


def cached_validation(work, role):
    """Reuse a published cache in our exclusively controlled directory.

    Completion/identity and small metadata are checked, not model weights or
    prediction contents. Initial publication already verified the complete
    artifact. Explicit pair verification/auditing retains full byte checks.
    """
    if role not in ("student", "teacher"):
        raise ValueError("Unknown external validation role")
    final = pair_root(work) / "validation" / role
    if not final.exists():
        return None
    if not (final / "COMPLETE.json").is_file():
        raise ValueError(f"Incomplete published validation cache; preserve and inspect {final}")
    marker = verify(final, validation_identity(work, role), full=False)
    files = marker.get("files", {})
    if not {"metrics.json", "predictions.jsonl"} <= files.keys():
        raise ValueError("Validation cache lacks saved metrics/predictions")
    if sha256(final / "metrics.json") != files["metrics.json"].get("sha256"):
        raise ValueError("Validation cache metrics changed")
    metrics = read_json(final / "metrics.json")
    if (metrics.get("status") != "complete" or metrics.get("split") != "validation"
            or metrics.get("n") != VALIDATION_N or metrics.get("precision") != "bfloat16"):
        raise ValueError("Validation cache is not a completed full native BF16 validation")
    scores = metrics.get("scores", {})
    if (not isinstance(scores, dict) or any(
            type(scores.get(key)) not in (int, float) or not math.isfinite(scores[key])
            for key in ("rouge1", "rouge2", "rougeL"))):
        raise ValueError("Validation cache has incomplete/nonfinite metrics")
    predictions = files["predictions.jsonl"]
    prediction_hash = predictions.get("sha256")
    if (not isinstance(prediction_hash, str) or len(prediction_hash) != 64
            or any(char not in "0123456789abcdef" for char in prediction_hash)
            or type(predictions.get("bytes")) is not int or predictions["bytes"] <= 0
            or metrics.get("predictions_sha256") != prediction_hash
            or (final / "predictions.jsonl").stat().st_size != predictions.get("bytes")):
        raise ValueError("Validation cache predictions are incomplete or refer to different saved results")
    if not isinstance(metrics.get("runtime"), dict) or not metrics["runtime"]:
        raise ValueError("Validation cache has no saved native runtime")
    saved_runtime = Path(work) / "native_runtime.json"
    if saved_runtime.is_file() and metrics.get("runtime") != read_json(saved_runtime):
        raise ValueError("Validation cache belongs to a different native runtime")
    return metrics


def write_validation_results(work, output=None):
    """Export measured original-pair scores; never modify the sealed evidence."""
    results = {}
    for role in ("student", "teacher"):
        metrics = cached_validation(work, role)
        if metrics is None:
            results[role] = {"status": "pending"}
            continue
        directory = pair_root(work) / "validation" / role
        results[role] = {
            key: metrics[key] for key in ("status", "split", "n", "precision", "scores", "counts")
            if key in metrics
        }
        results[role].update(
            metrics_file=str(directory / "metrics.json"),
            metrics_sha256=sha256(directory / "metrics.json"),
            complete_sha256=sha256(directory / "COMPLETE.json"))
    report = {
        "description": "Original student and frozen teacher full-validation measurements, before GKD. "
                       "Informational only; not publisher scores or admission gates.",
        **results,
    }
    path = Path(output if output is not None else work) / "VALIDATION_RESULTS.json"
    if not path.exists() or read_json(path) != report:
        atomic_json(path, report)
    return report


def evaluate(work, role, batch_size):
    if cached_validation(work, role) is not None:
        write_validation_results(work)
        message(f"External {role} validation cache hit; reusing {pair_root(work) / 'validation' / role}")
        return
    # Cache hits must not import ML libraries, load models or initialize CUDA.
    import torch
    from rouge_score import rouge_scorer
    from sftlib.data import batch
    from sftlib.modeling import generate
    final = pair_root(work) / "validation" / role
    model_dir = model_path(work, role)
    verify(model_dir, identity(work, "model", role=role), trust_models=True)
    expected = validation_identity(work, role)
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("Positive validation batch required")
    device, info = runtime(work, gpu=True)
    profile = expected_profile(request(work)["definition"]["student"], role)
    model = load_model(model_dir, device, precision="bfloat16", expected_profile=profile)
    tok = load_tokenizer(model_dir)
    dataset = load_data(work)["validation"]
    if len(dataset) != VALIDATION_N or len(set(map(str, dataset["id"]))) != VALIDATION_N:
        raise ValueError("Validation coverage/IDs changed")
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    sums = {key: 0. for key in ("rouge1", "rouge2", "rougeL")}
    counts = {key: 0 for key in ("empty_prediction", "hit_generation_cap",
                                 "source_truncated", "reference_over_cap")}
    scratch = temporary(final)
    started = time.monotonic()
    with (scratch / "predictions.jsonl").open("x", encoding="utf-8") as stream, progress(
            VALIDATION_N, desc=f"External {role} validation", unit="summary") as bar:
        for start in range(0, VALIDATION_N, batch_size):
            rows = [dataset[i] for i in range(start, min(start + batch_size, VALIDATION_N))]
            inputs, labels = batch(tok, rows, device)
            ids = generate(model, tok, inputs, 64).cpu().tolist()
            if len(ids) != len(rows):
                raise ValueError("Generation batch coverage mismatch")
            for row, tokens in zip(rows, ids):
                eos = tok.eos_token_id in tokens
                if eos:
                    tokens = tokens[:tokens.index(tok.eos_token_id) + 1]
                text = tok.decode(tokens, skip_special_tokens=True).strip()
                scores = {key: score.fmeasure * 100 for key, score in scorer.score(row["reference"], text).items()}
                if any(not math.isfinite(value) for value in scores.values()):
                    raise FloatingPointError("Nonfinite validation scores")
                flags = {"empty_prediction": not text, "hit_generation_cap": len(tokens) >= 64 and not eos,
                         "source_truncated": bool(row["source_truncated"]),
                         "reference_over_cap": bool(row["reference_over_cap"])}
                for key in sums:
                    sums[key] += scores[key]
                for key in counts:
                    counts[key] += int(flags[key])
                stream.write(json.dumps({"id": str(row["id"]), "reference": row["reference"], "prediction": text,
                                          "generated_ids": tokens, "terminated_with_eos": eos,
                                          "scores": scores, **flags}, ensure_ascii=False) + "\n")
            stream.flush()
            del inputs, labels
            bar.update(len(rows))
    torch.cuda.synchronize(device)
    atomic_json(scratch / "metrics.json", {
        "status": "complete", "split": "validation", "n": VALIDATION_N,
        "scores": {key: value / VALIDATION_N for key, value in sums.items()},
        "counts": counts, "seconds": time.monotonic() - started, "batch_size": batch_size,
        "rates": {key: count / VALIDATION_N for key, count in counts.items()},
        "precision": "bfloat16", "runtime": info,
        "generation": {"max_new_tokens": 64, "num_beams": 1, "do_sample": False,
                       "min_new_tokens": 0, "repetition_penalty": 1.0, "no_repeat_ngram_size": 0},
        "predictions_sha256": sha256(scratch / "predictions.jsonl")})
    publish(scratch, final, expected)
    write_validation_results(work)


def paired_rows(pair):
    metadata = read_json(pair / "student/prepared/data.json")
    outputs = {}
    for role in ("student", "teacher"):
        directory = pair / "validation" / role
        verify(directory)
        metrics = read_json(directory / "metrics.json")
        if (metrics.get("n") != VALIDATION_N or metrics.get("split") != "validation"
                or metrics.get("status") != "complete"
                or metrics.get("predictions_sha256") != sha256(directory / "predictions.jsonl")):
            raise ValueError("Incomplete/changed validation")
        rows = [json.loads(line) for line in (directory / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
        ids = [row["id"] for row in rows]
        references = [row["reference"] for row in rows]
        if (len(rows) != VALIDATION_N or len(set(ids)) != VALIDATION_N
                or digest(ids) != metadata["ids_sha256"]["validation"]
                or digest(references) != metadata["validation_references_sha256"]):
            raise ValueError("Validation IDs/references differ from official prepared data")
        for key in ("rouge1", "rouge2", "rougeL"):
            values = [row["scores"][key] for row in rows]
            if any(not math.isfinite(value) or not 0 <= value <= 100 for value in values):
                raise ValueError("Invalid per-example scores")
            aggregate = metrics["scores"][key]
            if type(aggregate) not in (int, float) or not math.isfinite(aggregate):
                raise ValueError("Nonfinite validation metrics")
        outputs[role] = rows
    if any(a["id"] != b["id"] or a["reference"] != b["reference"]
           for a, b in zip(outputs["student"], outputs["teacher"])):
        raise ValueError("Teacher/student evaluation pairing differs")
    return outputs


def bootstrap(differences):
    import numpy as np
    diffs = np.asarray(differences, dtype=np.float64)
    rng = np.random.default_rng(17)
    samples = []
    for _ in range(2000 // 20):
        indices = rng.integers(0, len(diffs), size=(20, len(diffs)))
        samples.extend(diffs[indices].mean(axis=1).tolist())
    return list(map(float, np.percentile(samples, [2.5, 97.5])))


def quality(work):
    final = pair_root(work) / "reports/quality"
    expected = identity(work, "quality", validation={
        role: sha256(pair_root(work) / "validation" / role / "COMPLETE.json") for role in ("teacher", "student")})
    if cached(final, expected):
        return
    rows = paired_rows(pair_root(work))
    low, high = bootstrap([t["scores"]["rouge2"] - s["scores"]["rouge2"]
                          for s, t in zip(rows["student"], rows["teacher"])])
    # Use persisted measurements, not another aggregate equality check.
    # Complete IDs/references, artifact integrity and finite values were checked
    # above; existing cached reports remain immutable and informational.
    scores = {role: read_json(pair_root(work) / "validation" / role / "metrics.json")["scores"]["rouge2"]
              for role in rows}
    advantage = scores["teacher"] - scores["student"]
    scratch = temporary(final)
    atomic_json(scratch / "report.json", {
        "status": "complete", "policy": "informational-only", "scores": scores, "advantage": advantage,
        "paired_bootstrap_95ci": [low, high], "bootstrap_samples": 2000, "seed": 17,
        "n": VALIDATION_N,
        "publisher_teacher_r2": 21.370101928710938,
        "teacher_minus_publisher_r2": scores["teacher"] - 21.370101928710938,
        "historical_our_student_r2": 15.450918275676054,
        "note": "Informational measurements, not admission gates. Publisher scores are not our measured scores.",
        "empty_and_capped": {role: read_json(pair_root(work) / "validation" / role / "metrics.json")["counts"]
                             for role in scores}})
    publish(scratch, final, expected)
