"""Scientific continuation snapshots and isolated native driven diagnostics."""
import copy
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from rstlib.experiments import rnn_navigation as runtime
from rstlib.profiles import load_profile


class NavigationPersistenceTests(unittest.TestCase):
    def config(self):
        config = load_profile("smoke")
        config["navigation"].update(stage="pilot", response_updates=32,
            checkpoint_interval_updates=7, capture_persistence_checkpoints=True)
        return runtime.resolved_config(config)

    def test_native_diagnostic_isolates_rng_backends_and_model_and_reuses_receipt(self):
        torch = runtime.shared._torch()
        from rstlib.experiments import navigation_audit_lyapunov as module
        cfg = self.config()
        model = torch.nn.Linear(2, 1)
        state = dict(model=model, seed=123)
        network = dict(candidate_id="k000_e000", seed=123)
        calls = []

        def diagnostic(clone, settings, seed, job, *, spectrum_config):
            if "result" in job.state:
                return job.state["result"]
            calls.append(seed)
            self.assertIsNot(clone, model)
            self.assertFalse(torch.backends.cuda.matmul.allow_tf32)
            self.assertFalse(torch.backends.cudnn.allow_tf32)
            random.random()
            np.random.random(3)
            torch.randn(3)
            job.state["result"] = dict(status="measured", late_exponent=-.01,
                converged=True, matched_spectrum={"window_steps": 256})
            job.commit()
            return job.state["result"]

        with tempfile.TemporaryDirectory() as directory:
            journal = SimpleNamespace(out=Path(directory), identity={"test": "fixed"},
                data={"networks": [network]}, active={"network_index": 0})
            initial = runtime._rng_state()
            fingerprint = runtime.model_fingerprint(model)
            tf32 = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
            with patch.object(module, "run_lyapunov", side_effect=diagnostic):
                first = runtime.native_long_lyapunov(state, cfg, journal, "float32")
                second = runtime.native_long_lyapunov(state, cfg, journal, "float32")
            after = runtime._rng_state()
            self.assertEqual(calls, [90000123])
            self.assertEqual(first, second)
            self.assertEqual(fingerprint, runtime.model_fingerprint(model))
            self.assertEqual(initial["python"], after["python"])
            np.testing.assert_equal(initial["numpy"], after["numpy"])
            self.assertTrue(torch.equal(initial["torch"], after["torch"]))
            self.assertEqual(tf32, (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32))
            self.assertTrue((Path(directory) / first["diagnostic_job"] / "terminal.json.gz").exists())

    def test_mutated_diagnostic_clone_is_rejected_and_rng_restored_on_error(self):
        torch = runtime.shared._torch()
        from rstlib.experiments import navigation_audit_lyapunov as module
        cfg = self.config()
        model = torch.nn.Linear(2, 1)
        def bad_probe(clone, *_args, **_kwargs):
            with torch.no_grad():
                clone.weight.add_(1.)
            torch.randn(7)
            return dict(status="measured")
        with tempfile.TemporaryDirectory() as directory:
            journal = SimpleNamespace(out=Path(directory), identity={},
                data={"networks": [dict(candidate_id="a", seed=1)]}, active={"network_index": 0})
            before = runtime._rng_state()
            fingerprint = runtime.model_fingerprint(model)
            with patch.object(module, "run_lyapunov", side_effect=bad_probe):
                with self.assertRaisesRegex(RuntimeError, "frozen clone"):
                    runtime.native_long_lyapunov(dict(model=model, seed=1), cfg, journal, "float32")
            self.assertEqual(fingerprint, runtime.model_fingerprint(model))
            self.assertTrue(torch.equal(before["torch"], torch.get_rng_state()))
            with patch.object(module, "run_lyapunov", side_effect=AssertionError("unsafe receipt reused")):
                with self.assertRaisesRegex(runtime.storage.CheckpointIntegrityError, "terminal"):
                    runtime.native_long_lyapunov(dict(model=model, seed=1), cfg, journal, "float32")

    def test_midpoint_snapshot_survives_crash_before_capture_without_extra_training(self):
        torch = runtime.shared._torch()
        cfg = self.config()
        initial = dict(networks=[dict(seed=123, kappa_act=.0025, candidate_id="k000_e000", status="running")],
            active=dict(network_index=0, phase="responses", branch="center", branch_origin_step=80),
            elapsed_wall_seconds=0., timings={"training_seconds": 0.}, persistence_checkpoints=[])
        model = torch.nn.Linear(2, 1)
        updates = []
        def train(state, count, _cfg, budget):
            updates.append(count)
            budget.reserve(count)
            with torch.no_grad():
                state["model"].weight.add_(count)
            state["step"] += count
            budget.completed += count
            budget.attempted += count
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(runtime, "_pack_state", side_effect=copy.deepcopy), \
             patch.object(runtime, "_restore_state", side_effect=lambda value, *_: copy.deepcopy(value)), \
             patch.object(runtime.shared, "train", side_effect=train):
            root = Path(directory)
            budget = runtime.shared.Budget({"budget": {"maximum_optimizer_updates": 32}})
            journal = runtime._Journal(root, cfg, budget, "cpu", {"test": "fixed"}, initial)
            journal.state = dict(model=model, step=80)
            journal.commit()
            original = journal.seal_diagnostic
            def fail_capture(offset):
                if offset == 16:
                    raise RuntimeError("crash before midpoint capture")
                return original(offset)
            journal.seal_diagnostic = fail_capture
            with self.assertRaisesRegex(RuntimeError, "midpoint"):
                journal.train_to(104, cfg["shared"])
            cfg["navigation"]["resume"] = True
            restored_budget = runtime.shared.Budget({"budget": {"maximum_optimizer_updates": 32}})
            restored = runtime._Journal(root, cfg, restored_budget, "cpu", {"test": "fixed"}, {})
            self.assertEqual(restored.state["step"], 96)
            restored.train_to(104, cfg["shared"])
            row = restored.data["persistence_checkpoints"][0]
            self.assertEqual((row["offset_updates"], row["optimizer_step"]), (16, 96))
            path = root / row["artifact"]
            self.assertEqual(len(list(path.glob("generation-*.manifest.json.gz"))), 1)
            self.assertEqual(sum(updates), 24)
            self.assertEqual(restored_budget.completed, 24)
            self.assertEqual(len(restored.data["persistence_checkpoints"]), 1)

    def test_center_only_coverage_budget_and_scientific_identity(self):
        config = load_profile("full")
        config["navigation"].update(stage="pilot", kappa_values=[.01, .02],
            eta_values=[.003, .005196152423], pilot_response_branches=["center"],
            pilot_seed_offset=2600000)
        cfg = runtime.resolved_config(config)
        self.assertEqual(cfg["budget"]["by_stage"]["pilot"], 4 * (1864 + 800))
        self.assertEqual(runtime.planned_response_branches(cfg["navigation"]), ("center",))
        self.assertEqual(cfg["navigation"]["long_lyapunov_scored_steps"], 524288)
        self.assertEqual(cfg["navigation"]["long_lyapunov_precisions"], ["float32", "float64"])
        changed = copy.deepcopy(cfg)
        changed["navigation"]["long_lyapunov_scored_steps"] *= 2
        self.assertNotEqual(runtime._digest(runtime.scientific_config(cfg)),
                            runtime._digest(runtime.scientific_config(changed)))
        config["navigation"]["stage"] = "development"
        with self.assertRaisesRegex(ValueError, "restricted"):
            runtime.resolved_config(config)


if __name__ == "__main__":
    unittest.main()
