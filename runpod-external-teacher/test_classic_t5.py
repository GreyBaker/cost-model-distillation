"""Tiny model-free native classic-T5 contracts; no ML imports, weights or GPU."""
from __future__ import annotations

import copy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import warnings

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from external_workflow import models
from sftlib import modeling, t5_contract as contract


class Tensor:
    """Only the tensor operations used by the passive hook, without torch."""
    def __init__(self, values, shape=(1, 2, 4)):
        self.values, self.shape = tuple(values), shape

    def detach(self):
        return self

    def clone(self):
        return Tensor(self.values, self.shape)

    def float(self):
        return self

    def __mul__(self, other):
        return Tensor([x * other for x in self.values], self.shape)

    __rmul__ = __mul__

    def __add__(self, other):
        return Tensor([x + other for x in self.values], self.shape)

    __radd__ = __add__

    def __sub__(self, other):
        return Tensor([x - y for x, y in zip(self.values, other.values)], self.shape)

    def __le__(self, other):
        return Tensor([x <= y for x, y in zip(self.values, other.values)], self.shape)

    def abs(self):
        return Tensor([abs(x) for x in self.values], self.shape)

    def max(self):
        return SimpleNamespace(item=lambda: max(self.values))

    def all(self):
        return SimpleNamespace(item=lambda: all(self.values))


class Module:
    def __init__(self, forward):
        self.forward, self.pre, self.post = forward, [], []

    def _register(self, hooks, hook):
        hooks.append(hook)
        return SimpleNamespace(remove=lambda: hooks.remove(hook))

    def register_forward_hook(self, hook):
        return self._register(self.post, hook)

    def register_forward_pre_hook(self, hook):
        return self._register(self.pre, hook)

    def __call__(self, *args):
        for hook in self.pre:
            assert hook(self, args) is None, "A probe must not replace model inputs"
        output = self.forward(*args)
        for hook in self.post:
            assert hook(self, args, output) is None, "A probe must not replace model outputs"
        return output


class Parameter:
    shape, dtype = (32128, 4), "float32"

    def untyped_storage(self):
        return SimpleNamespace(data_ptr=lambda: id(self))

    def storage_offset(self):
        return 0

    def numel(self):
        return 32128 * 4


def config(**changes):
    values = dict(tie_word_embeddings=True, scale_decoder_outputs=True, d_model=4,
                  model_type="t5", is_encoder_decoder=True, vocab_size=32128,
                  decoder_start_token_id=0, pad_token_id=0, eos_token_id=1)
    values.update(changes)
    return SimpleNamespace(**values)


class Model:
    def __init__(self, cfg=None):
        self.config = cfg or config()
        self.model_dim = self.config.d_model
        self.shared = Parameter()
        self.parameters_by_name = dict.fromkeys(contract.TIED_NAMES, self.shared)
        self.decoder = Module(lambda: (Tensor([1., -2., 3., -4., 5., -6., 7., -8.]),))
        self.lm_head = Module(lambda hidden: hidden * 3.)
        self.conversions, self.training = [], False

    def named_parameters(self, remove_duplicate=True):
        return ([("shared.weight", self.shared)] if remove_duplicate
                else list(self.parameters_by_name.items()))

    def named_buffers(self):
        return []

    def forward(self, power=-0.5):
        raw = self.decoder()[0]
        return self.lm_head(raw * self.config.d_model ** power)

    def eval(self):
        self.training = False
        return self

    def train(self):
        self.training = True
        return self

    def to(self, dtype):
        self.conversions.append(dtype)
        return self

    def requires_grad_(self, value):
        self.trainable = value
        return self

    def gradient_checkpointing_enable(self, **kwargs):
        self.checkpointing = kwargs


class ClassicContractTests(unittest.TestCase):
    def test_role_profiles_leave_every_old_role_and_pki_teacher_unchanged(self):
        for mode in ("public", "weak", "restored", "pki"):
            for role in ("student", "teacher"):
                self.assertEqual(contract.expected_profile(mode, role),
                    contract.CLASSIC_PROFILE if (mode, role) == ("pki", "student")
                    else contract.LEGACY_PROFILE)
        with self.assertRaises(ValueError):
            contract.expected_profile("pki", "other")

    def test_config_defaults_are_read_only_and_legacy_flags_stay_strict(self):
        cfg = {"d_model": 4}
        before = copy.deepcopy(cfg)
        contract.validate_config(cfg, contract.CLASSIC_PROFILE)
        self.assertEqual(cfg, before)
        for changes in ({"tie_word_embeddings": False}, {"scale_decoder_outputs": False},
                        {"d_model": 1}, {"d_model": True}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                contract.validate_config({**cfg, **changes}, contract.CLASSIC_PROFILE)
        contract.validate_config({"scale_decoder_outputs": False}, contract.LEGACY_PROFILE)
        for cfg in ({}, {"scale_decoder_outputs": True}):
            with self.assertRaises(ValueError):
                contract.validate_config(cfg, contract.LEGACY_PROFILE)

    def test_tying_metadata_alone_never_overrules_actual_aliases_and_explicit_scaling(self):
        cfg = config(tie_word_embeddings=False)
        model = Model(cfg)
        before = vars(cfg).copy()
        contract.validate_config(cfg, contract.CLASSIC_PROFILE)
        contract.validate_model(model, contract.CLASSIC_PROFILE)
        contract.validate_inventory(models.inventory(model), cfg, contract.CLASSIC_PROFILE)
        with contract.output_scaling_probe(model, contract.CLASSIC_PROFILE):
            model.forward()
        self.assertEqual(vars(cfg), before)
        model.parameters_by_name["lm_head.weight"] = Parameter()
        with self.assertRaisesRegex(ValueError, "actually tied"):
            contract.validate_model(model, contract.CLASSIC_PROFILE)

    def test_classic_requires_actual_all_four_aliases_and_canonical_dimensions(self):
        model = Model()
        contract.validate_model(model, contract.CLASSIC_PROFILE)
        inv = models.inventory(model)
        contract.validate_inventory(inv, model.config, contract.CLASSIC_PROFILE)
        self.assertEqual(inv["parameter_aliases"], [contract.TIED_NAMES])
        self.assertEqual(inv["storage_aliases"], [contract.TIED_NAMES])
        for name in contract.TIED_NAMES:
            broken = Model()
            broken.parameters_by_name[name] = Parameter()
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "actually tied"):
                contract.validate_model(broken, contract.CLASSIC_PROFILE)
        for key in ("parameter_aliases", "storage_aliases"):
            broken = copy.deepcopy(inv)
            broken[key][0].remove("lm_head.weight")
            with self.assertRaises(ValueError):
                contract.validate_inventory(broken, model.config, contract.CLASSIC_PROFILE)
        model.model_dim = 8
        with self.assertRaisesRegex(ValueError, "dimension"):
            contract.validate_model(model, contract.CLASSIC_PROFILE)

    def test_hook_observes_exactly_one_native_scale_and_never_changes_outputs(self):
        model = Model()
        baseline = model.forward().values
        before = copy.deepcopy(vars(model.config))
        with contract.output_scaling_probe(model, contract.CLASSIC_PROFILE) as report:
            self.assertEqual(model.forward().values, baseline)
        self.assertEqual(baseline, (1.5, -3., 4.5, -6., 7.5, -9., 10.5, -12.))
        self.assertEqual(report, {"factor": .5, "d_model": 4, "calls": 1,
                                 "rtol": 1e-5, "atol": 1e-6, "max_abs_error": 0.})
        contract.validate_scaling_evidence({"source": report, "reloaded": report}, model.config)
        self.assertEqual(vars(model.config), before)
        self.assertFalse(model.decoder.post or model.lm_head.pre)

    def test_no_scale_double_scale_nonfinite_and_zero_signal_are_rejected(self):
        for power in (0., -1., float("nan"), float("inf")):
            model = Model()
            with self.subTest(power=power), self.assertRaisesRegex(ValueError, "native scaling factor"):
                with contract.output_scaling_probe(model, contract.CLASSIC_PROFILE):
                    model.forward(power=power)
            self.assertFalse(model.decoder.post or model.lm_head.pre)
        model = Model()
        model.decoder.forward = lambda: (Tensor([0.] * 8),)
        with self.assertRaises(ValueError):
            with contract.output_scaling_probe(model, contract.CLASSIC_PROFILE):
                model.forward()

    def test_hook_cleanup_on_missing_observation_or_forward_exception(self):
        for fail in (False, True):
            model = Model()
            with self.assertRaises((ValueError, RuntimeError)):
                with contract.output_scaling_probe(model, contract.CLASSIC_PROFILE):
                    if fail:
                        raise RuntimeError("source forward failed")
            self.assertFalse(model.decoder.post or model.lm_head.pre)
        self.assertEqual(model.forward().values[0], 1.5)

    def test_provenance_requires_both_measured_factors_not_source_reload_parity(self):
        report = {"factor": .5, "d_model": 4, "calls": 1, "rtol": 1e-5, "atol": 1e-6,
                  "max_abs_error": 0.}
        for changes in ({"factor": 1.}, {"factor": .25}, {"calls": 0}, {"d_model": 8},
                        {"max_abs_error": float("nan")}, {"rtol": 1.}):
            for stage in ("source", "reloaded"):
                evidence = {"source": report, "reloaded": report,
                            stage: {**report, **changes}}
                with self.subTest(changes=changes, stage=stage), self.assertRaises(ValueError):
                    contract.validate_scaling_evidence(evidence, config())
        with self.assertRaises(ValueError):
            contract.validate_scaling_evidence({"source": report}, config())

    def test_import_and_grid_loaders_preserve_native_ties_flags_and_diagnostics(self):
        for loader in ("import", "grid"):
            for trainable, tie_flag in ((True, True), (True, False), (False, True), (False, False)):
                cfg = config(external_pair_profile=contract.CLASSIC_PROFILE, tie_word_embeddings=tie_flag)
                model, options = Model(cfg), {}
                def load(*args, **kwargs):
                    options.update(kwargs)
                    self.assertIs(kwargs["config"], cfg)
                    warnings.warn("visible native source diagnostic", UserWarning)
                    return (model, {}) if loader == "import" else model
                transformers = SimpleNamespace(
                    AutoConfig=SimpleNamespace(from_pretrained=lambda *a, **k: cfg),
                    AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **k: object()),
                    AutoModelForSeq2SeqLM=SimpleNamespace(from_pretrained=load))
                with self.subTest(loader=loader, trainable=trainable, tie_flag=tie_flag), \
                        patch.dict(sys.modules, {
                            "torch": SimpleNamespace(float32="fp32", bfloat16="bf16"),
                            "transformers": transformers}), \
                        patch("importlib.metadata.version", return_value="5.20.2"), \
                        warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    if loader == "import":
                        result = models.load_model(Path("source"), "cuda",
                            precision="float32" if trainable else "bfloat16",
                            expected_profile=contract.CLASSIC_PROFILE)
                    else:
                        _, result = modeling.load(Path("source"), "cuda", trainable,
                            {"dropout": 0., "gradient_checkpointing": True})
                self.assertIs(result, model)
                self.assertTrue(caught)
                self.assertIs(cfg.tie_word_embeddings, tie_flag)
                self.assertTrue(cfg.scale_decoder_outputs)
                self.assertEqual(options["dtype"], "fp32" if trainable else "bf16")
                self.assertEqual(options["attn_implementation"], "eager")
                self.assertFalse(model.decoder.post or model.lm_head.pre)
                if not trainable:
                    self.assertEqual(model.conversions, ["bf16"])
                    self.assertFalse(model.trainable)

    def test_loaders_reject_actual_tie_mismatch_and_wrong_native_runtime(self):
        for loader in ("import", "grid"):
            cfg = config(external_pair_profile=contract.CLASSIC_PROFILE)
            model = Model(cfg)
            model.parameters_by_name["lm_head.weight"] = Parameter()
            transformers = SimpleNamespace(
                AutoConfig=SimpleNamespace(from_pretrained=lambda *a, **k: cfg),
                AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **k: object()),
                AutoModelForSeq2SeqLM=SimpleNamespace(from_pretrained=lambda *a, **k:
                    (model, {}) if loader == "import" else model))
            with patch.dict(sys.modules, {
                    "torch": SimpleNamespace(float32="fp32", bfloat16="bf16"),
                    "transformers": transformers}), \
                    patch("importlib.metadata.version", return_value="5.20.2"):
                with self.subTest(loader=loader), self.assertRaisesRegex(ValueError, "actually tied"):
                    if loader == "import":
                        models.load_model(Path("source"), "cuda", expected_profile=contract.CLASSIC_PROFILE)
                    else:
                        modeling.load(Path("source"), "cuda", True, {"dropout": 0.})
                if loader == "grid":
                    with patch("importlib.metadata.version", return_value="4.46.3"), \
                            self.assertRaisesRegex(ValueError, "5.20.2"):
                        modeling.load(Path("source"), "cuda", True, {"dropout": 0.})


if __name__ == "__main__":
    unittest.main()
