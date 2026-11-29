"""Optional real-tensor CPU restart checks; never calibrate or use a GPU.

Run this file with a disposable uv environment containing CPU PyTorch and NumPy.
No public weights, datasets or CUDA workloads are downloaded or executed.
"""
from __future__ import annotations

import contextlib
import copy
import io
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import numpy as np
    import torch
except ImportError:
    np = torch = None

from gridlib import backend, engine, policy, schedule
from gridlib import fork_engine as fe, fork_schedule as fs
from gridlib.shared import atomic_json
from sftlib import training


@unittest.skipUnless(torch is not None and np is not None, "optional CPU PyTorch + NumPy environment")
class CPUStateTests(unittest.TestCase):
    def setUp(self):
        schedule.configure("fork320")
        torch.set_num_threads(1)

    def tearDown(self):
        schedule.configure("legacy160")

    @contextlib.contextmanager
    def runtime(self, root):
        """A tiny development model, NOT a proxy for A100 speed, memory or T5."""
        class Toy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor([.3, -.2, .1]))

            def save_pretrained(self, directory, **kwargs):
                torch.save(self.state_dict(), directory / "toy_model.pt")

        bound = {"settings": policy.settings(), "protocol": copy.deepcopy(policy.PROTOCOL),
                 "training_design": fs.DESIGN,
                 "inputs": {"paths": {"student_checkpoint": "development-toy"}, "sft_work": "toy"}}
        selected = {"microbatch": 32, "runtime": {"development_cpu_only": True}}
        atomic_json(root / "binding.json", bound)
        atomic_json(root / "pilot.json", {"development_only": True})
        trace = []

        def load(bound, settings, checkpoint=None):
            model = Toy()
            if checkpoint is not None:
                model.load_state_dict(torch.load(checkpoint / "toy_model.pt",
                                                 map_location="cpu", weights_only=True))
            tokenizer = type("Tokenizer", (), {
                "save_pretrained": lambda self, directory: (directory / "tokenizer.json").write_text("{}")})()
            return "cpu", selected["runtime"], tokenizer, model, None, {"train": list(range(257))}

        def update(model, teacher, tokenizer, opt, batches, examples, device):
            noise = torch.rand(3) + float(np.random.random()) + random.random()
            rows = tuple((flag, tuple(batch)) for flag, batch in batches)
            target = noise + sum(sum(batch) for _, batch in batches) / (1000 * examples)
            opt.zero_grad(set_to_none=True)
            loss = (model.weight - target).square().mean()
            loss.backward()
            opt.step()
            trace.append((rows, noise.tolist(), opt.param_groups[0]["lr"], float(loss.detach())))
            return {"loss": float(loss.detach()), "source_tokens": examples, "target_tokens": examples}

        with patch.object(backend, "load_pair", load), \
                patch.object(backend, "optimizer", lambda model, rate: torch.optim.AdamW(
                    model.parameters(), lr=rate, weight_decay=0.)), \
                patch.object(backend, "update", update), \
                patch.object(torch.cuda, "synchronize", lambda *a: None), \
                patch.object(torch.cuda, "reset_peak_memory_stats", lambda *a: None), \
                contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            yield bound, selected, trace

    def assert_tree_equal(self, left, right):
        if isinstance(left, torch.Tensor):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
        elif isinstance(left, dict):
            self.assertEqual(left.keys(), right.keys())
            for key in left:
                self.assert_tree_equal(left[key], right[key])
        elif isinstance(left, (tuple, list)):
            self.assertEqual(len(left), len(right))
            for a, b in zip(left, right):
                self.assert_tree_equal(a, b)
        else:
            self.assertEqual(left, right)

    def test_real_optimizer_rng_and_weights_match_across_short_boundary(self):
        results = []
        boundary = fs.boundary(75, 5000)[2]
        for split in (False, True):
            with tempfile.TemporaryDirectory() as d:
                root = Path(d)
                with self.runtime(root) as (bound, selected, trace):
                    task = fs.trajectory(75)
                    if split:
                        fe.train(root, bound, task, selected, boundary - 1, until_points=40000)
                        fe.train(root, bound, task, selected, 4, until_points=40000)
                    else:
                        fe.train(root, bound, task, selected, boundary + 3, until_points=40000)
                    checkpoint, _ = fe.latest_restart(root, bound, task, selected)
                    saved = torch.load(checkpoint / "training_state.pt", map_location="cpu", weights_only=True)
                    saved["accounting"].pop("training_seconds")
                    results.append((copy.deepcopy(trace), saved,
                                    torch.load(checkpoint / "toy_model.pt", weights_only=True)))
        self.assert_tree_equal(results[0], results[1])

    def test_real_cooled_branch_does_not_change_resumed_trunk(self):
        results = []
        for cooled_first in (False, True):
            with tempfile.TemporaryDirectory() as d:
                root = Path(d)
                with self.runtime(root) as (bound, selected, trace):
                    task = fs.trajectory(100)
                    fe.train(root, bound, task, selected, until_points=40000)
                    if cooled_first:
                        fe.train(root, bound, fs.branch(100, 80000), selected, session_updates=3)
                    trace.clear()
                    fe.train(root, bound, task, selected, session_updates=4, until_points=120000)
                    checkpoint, _ = fe.latest_restart(root, bound, task, selected)
                    saved = torch.load(checkpoint / "training_state.pt", weights_only=True)
                    saved["accounting"].pop("training_seconds")
                    results.append((copy.deepcopy(trace), saved,
                                    torch.load(checkpoint / "toy_model.pt", weights_only=True)))
        self.assert_tree_equal(results[0], results[1])

    def test_uploaded_native_states_load_with_restricted_loader_when_available(self):
        root = Path(__file__).resolve().parents[1] / (
            "results_and_temp/160k 13 start/external-xsum-pki-grid/milestones")
        if not root.is_dir():
            self.skipTest("optional uploaded historical artifacts not present")
        found = 0
        for pct in fs.PERCENTAGES:
            directory = root / f"p0160000_on{pct:03d}" / "checkpoint"
            if not (directory / "training_state.pt").is_file():
                continue
            state = torch.load(directory / "training_state.pt", map_location="cpu", weights_only=True)
            metadata = json.loads((directory / "metadata.json").read_text())
            self.assertEqual(state["step"], metadata["step"])
            self.assertEqual(state["accounting"]["step"], state["step"])
            self.assertEqual(state["accounting"]["cursor"],
                             state["accounting"]["on_policy_examples"] + state["accounting"]["off_policy_examples"])
            self.assertTrue(state["optimizer"]["state"])
            for rng in ("python", "numpy", "torch", "cuda"):
                self.assertIn(rng, state["rng"])
            found += 1
        self.assertEqual(found, 5)


if __name__ == "__main__":
    unittest.main()
