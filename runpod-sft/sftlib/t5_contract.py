"""Read-only native T5 contracts and passive probes; standard library only."""
from __future__ import annotations

from contextlib import contextmanager
import math

LEGACY_PROFILE = "native-t5-5.20.2-v1"
CLASSIC_PROFILE = "native-classic-t5-5.20.2-v1"
PROFILES = (LEGACY_PROFILE, CLASSIC_PROFILE)
TIED_NAMES = sorted(("shared.weight", "encoder.embed_tokens.weight",
                     "decoder.embed_tokens.weight", "lm_head.weight"))


def expected_profile(student_mode, role):
    if role not in ("student", "teacher"):
        raise ValueError("Unknown imported model role")
    return CLASSIC_PROFILE if student_mode == "pki" and role == "student" else LEGACY_PROFILE


def _get(config, key, default=None):
    return config.get(key, default) if isinstance(config, dict) else getattr(config, key, default)


def scaled(config):
    return _get(config, "scale_decoder_outputs", _get(config, "tie_word_embeddings", True))


def validate_config(config, profile):
    if profile not in PROFILES:
        raise ValueError("Unknown native T5 profile")
    if profile == LEGACY_PROFILE:
        if _get(config, "scale_decoder_outputs") is not False:
            raise ValueError("Imported teacher/student decoder scaling changed")
        return
    if scaled(config) is not True:
        raise ValueError("Classic T5 requires native scaled logits")
    dimension = _get(config, "d_model")
    if type(dimension) is not int or dimension <= 1:
        raise ValueError("Classic T5 requires a nontrivial d_model")


def validate_model(model, profile):
    """Check actual parameter identity, not just a possibly misleading config."""
    if profile == LEGACY_PROFILE:
        return
    validate_config(model.config, profile)
    parameters = dict(model.named_parameters(remove_duplicate=False))
    if (any(name not in parameters for name in TIED_NAMES)
            or any(parameters[name] is not parameters["shared.weight"] for name in TIED_NAMES)):
        raise ValueError("Classic T5 shared/encoder/decoder/LM-head weights are not actually tied")
    if tuple(parameters["shared.weight"].shape) != (32128, model.config.d_model):
        raise ValueError("Classic T5 tied embedding dimensions changed")
    if getattr(model, "model_dim", None) != model.config.d_model:
        raise ValueError("Classic T5 native output scaling dimension changed")


def validate_inventory(inventory, config, profile):
    if profile != CLASSIC_PROFILE:
        return
    validate_config(config, profile)
    if (inventory.get("scale_decoder_outputs") is not True
            or inventory.get("shapes", {}).get("shared.weight") != [32128, _get(config, "d_model")]
            or any(TIED_NAMES not in inventory.get(key, ())
                   for key in ("parameter_aliases", "storage_aliases"))):
        raise ValueError("Classic T5 canonical tied-parameter/scaling inventory changed")


@contextmanager
def output_scaling_probe(model, profile):
    """Observe raw decoder output and LM-head input without changing either.

    Checking source/reload parity alone could bless two identically wrong
    implementations. This independently verifies exactly one native scaling.
    Only one short, existing probability-probe forward needs these hooks.
    """
    validate_model(model, profile)
    factor = model.config.d_model ** -0.5 if profile == CLASSIC_PROFILE else 1.0
    report = {"factor": factor, "d_model": model.config.d_model, "calls": 0,
              "rtol": 1e-5, "atol": 1e-6, "max_abs_error": 0.0}
    pending = []

    def decoder_output(module, args, output):
        if pending:
            raise ValueError("Decoder ran twice without an output projection")
        pending.append(output[0].detach().clone())

    def head_input(module, args):
        if not pending or len(args) != 1:
            raise ValueError("LM head did not receive an observed decoder output")
        raw = pending.pop()
        actual = args[0].detach().float()
        expected = (raw * factor).float()
        if tuple(actual.shape) != tuple(expected.shape):
            raise ValueError("Native decoder/projection shape changed")
        # Do arithmetic in the decoder's dtype before comparing, just as HF
        # does (including BF16 rounding). No tensor is returned by either hook.
        error = (actual - expected).abs()
        maximum = float(error.max().item())
        signal = float(expected.abs().max().item())
        if (not math.isfinite(maximum) or not math.isfinite(signal) or signal == 0
                or not bool((error <= report["atol"] + report["rtol"] * expected.abs()).all().item())):
            raise ValueError("LM head input is not the raw decoder output times the native scaling factor")
        report["calls"] += 1
        report["max_abs_error"] = max(report["max_abs_error"], maximum)

    handles = []
    try:
        handles.append(model.decoder.register_forward_hook(decoder_output))
        handles.append(model.lm_head.register_forward_pre_hook(head_input))
        yield report
        if pending or report["calls"] < 1:
            raise ValueError("Missing native decoder/output-head scaling observation")
    finally:
        for handle in handles:
            handle.remove()


def validate_scaling_evidence(evidence, config):
    dimension = _get(config, "d_model")
    if type(dimension) is not int or dimension <= 1 or not isinstance(evidence, dict):
        raise ValueError("Missing classic T5 native scaling evidence")
    for stage in ("source", "reloaded"):
        report = evidence.get(stage, {})
        error = report.get("max_abs_error")
        if (report.get("factor") != dimension ** -0.5 or report.get("d_model") != dimension
                or type(report.get("calls")) is not int or report["calls"] < 1
                or report.get("rtol") != 1e-5 or report.get("atol") != 1e-6
                or type(error) not in (int, float) or not math.isfinite(error) or error < 0):
            raise ValueError("Invalid classic T5 raw-decoder/output-head scaling evidence")
