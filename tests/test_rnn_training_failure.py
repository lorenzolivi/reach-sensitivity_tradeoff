"""Numerical forensics must expose failures without changing healthy training."""

import gzip
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rstlib.core.io_utils import write_csv, write_json
from rstlib.experiments import rnn_command as shared, rnn_response as campaign
from test_rnn_response import tiny_campaign


class TrainingFailureTests(unittest.TestCase):
    def setUp(self):
        self.cfg = campaign.resolved_config(tiny_campaign())
        self.torch = shared._torch()
        self.torch.set_num_threads(1)
        self.state = shared.new_state(self.cfg, "cpu", .003, self.cfg["seed"])
        self.budget = shared.Budget(self.cfg)

    def test_finite_loss_nonfinite_gradient_halts_before_optimizer_and_archives(self):
        torch = self.torch
        original = {k: v.clone() for k, v in self.state["model"].state_dict().items()}
        self.state["model"].readout.weight.register_hook(lambda grad: torch.full_like(grad, float("nan")))
        with tempfile.TemporaryDirectory() as temp:
            self.state["failure_prefix"] = Path(temp)/"seed"
            with patch.object(self.state["optimizer"], "step") as step:
                with self.assertRaises(shared.TrainingNumericsError) as raised:
                    shared.train(self.state, 2, self.cfg, self.budget)
                step.assert_not_called()
            details = raised.exception.details
            self.assertEqual(details["stage"], "backward gradients")
            self.assertEqual(details["completed_updates"], 0)
            self.assertEqual(details["attempted_update"], 1)
            self.assertEqual(details["minibatch_seed"], self.cfg["seed"]+10000000)
            self.assertEqual(details["reserved_campaign_updates"], 2)
            self.assertTrue(torch.isfinite(torch.tensor(float(details["loss"]))))
            self.assertGreater(details["gradients"]["readout.weight"]["nonfinite"], 0)
            self.assertEqual(json.loads(Path(details["report_path"]).read_text()), details)
            with gzip.open(details["checkpoint_path"], "rb") as handle:
                saved = torch.load(handle, weights_only=False)
            self.assertEqual(saved["purpose"], "failure_forensics_not_a_restart_checkpoint")
            self.assertEqual(saved["seed"], self.cfg["seed"])
            self.assertIn("actuator_rng", saved)
            self.assertIn("optimizer", saved)
            self.assertTrue(torch.isnan(saved["gradients"]["readout.weight"]).all())
        self.assertTrue(all(torch.equal(v, self.state["model"].state_dict()[k]) for k, v in original.items()))

    def test_nonfinite_forward_loss_halts_without_retry(self):
        with self.torch.no_grad():
            self.state["model"].readout.weight.fill_(float("nan"))
        with patch.object(self.state["optimizer"], "step") as step:
            with self.assertRaises(shared.TrainingNumericsError) as raised:
                shared.train(self.state, 2, self.cfg, self.budget)
            step.assert_not_called()
        self.assertEqual(raised.exception.details["stage"], "training loss")
        self.assertEqual(self.state["step"], 0)

    def test_optimizer_overflow_is_distinguished_from_backward_failure(self):
        optimizer = self.state["optimizer"]
        original = optimizer.step

        def corrupt_moment():
            original()
            next(iter(optimizer.state.values()))["exp_avg_sq"].fill_(float("inf"))

        with patch.object(optimizer, "step", side_effect=corrupt_moment) as step:
            with self.assertRaises(shared.TrainingNumericsError) as raised:
                shared.train(self.state, 2, self.cfg, self.budget)
            self.assertEqual(step.call_count, 1)
        self.assertEqual(raised.exception.details["stage"], "optimizer state or parameters")
        self.assertEqual(self.state["step"], 0)

    def test_actuator_failure_is_distinguished_from_optimizer_failure(self):
        def corrupt_gate(actuator, step):
            with self.torch.no_grad():
                self.state["model"].gate_logit.fill_(float("nan"))

        with patch.object(type(self.state["actuator"]), "__call__", corrupt_gate):
            with self.assertRaises(shared.TrainingNumericsError) as raised:
                shared.train(self.state, 2, self.cfg, self.budget)
        self.assertEqual(raised.exception.details["stage"], "post-actuator gate")

    def test_checkpoint_write_failure_keeps_original_numerical_error(self):
        with self.torch.no_grad():
            self.state["model"].readout.weight.fill_(float("nan"))
        with tempfile.TemporaryDirectory() as temp:
            self.state["failure_prefix"] = Path(temp)/"seed"
            with patch.object(shared, "save_checkpoint", side_effect=OSError("disk full")):
                with self.assertRaises(shared.TrainingNumericsError) as raised:
                    shared.train(self.state, 1, self.cfg, self.budget)
            self.assertEqual(raised.exception.details["checkpoint_error"], "disk full")
            self.assertEqual(raised.exception.details["stage"], "training loss")

    def test_healthy_training_is_bitwise_equal_to_original_step_sequence(self):
        torch = self.torch
        reference = shared.clone_state(self.state, self.cfg)
        shared.train(self.state, 3, self.cfg, self.budget)
        for _ in range(3):
            x, y = shared.batch(self.cfg, "cpu", reference["seed"]+10000000+reference["step"])
            model, optimizer = reference["model"], reference["optimizer"]
            optimizer.zero_grad(set_to_none=True)
            burn = self.cfg["task_design"]["burnin_input_steps"]
            h = model.hidden_states(x)[:, burn:]
            prediction = torch.cat([model.readout(h), model.long_readout(h)], dim=-1)
            scale = prediction.new_tensor(self.cfg["task_design"]["reference_variances"])
            loss = ((prediction-y[:, burn:])**2/scale).mean()
            loss.backward()
            reference["actuator"].pre_optimizer_step(reference["step"])
            optimizer.step()
            reference["actuator"](reference["step"])
            reference["step"] += 1
        for key, value in reference["model"].state_dict().items():
            self.assertTrue(torch.equal(value, self.state["model"].state_dict()[key]), key)
        left = self.state["optimizer"].state_dict()["state"]
        for key, values in reference["optimizer"].state_dict()["state"].items():
            for name, value in values.items():
                self.assertTrue(torch.equal(value, left[key][name]), name)
        self.assertTrue(torch.equal(reference["actuator"].generator.get_state(),
                                    self.state["actuator"].generator.get_state()))

    def test_finite_guard_handles_empty_and_cpu_tensors(self):
        self.assertTrue(shared._all_finite([None]))
        self.assertTrue(shared._all_finite([self.torch.tensor(1.), self.torch.ones(2)]))
        self.assertFalse(shared._all_finite([self.torch.tensor(float("nan"))]))

    def test_mixed_device_optimizer_counters(self):
        if not self.torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        self.assertTrue(shared._all_finite([self.torch.tensor(1.), self.torch.ones(2, device="cuda")]))
        self.assertFalse(shared._all_finite([self.torch.tensor(1.), self.torch.full((2,), float("nan"), device="cuda")]))

    def test_inspection_is_bounded_logged_and_leaves_source_untouched(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp)
            write_json(source/"resolved_config.json", self.cfg)
            write_json(source/"run_metadata.json", dict(status="failed", error="FloatingPointError: nonfinite training loss; no silent retry"))
            write_json(source/"frozen_predictions.json", {"frozen_before_validation": True})
            write_csv(source/"validation_origins.csv", [dict(control_index=0, seed=self.cfg["seed"]+1000000)])
            hashes = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in source.iterdir()}
            with patch.object(campaign, "commands") as commands, patch.object(campaign, "observe") as observe:
                result = campaign.inspect_origin_failure(source, 0, 1)
                commands.assert_not_called()
                observe.assert_not_called()
            self.assertEqual(result["status"], "not_reproduced_within_origin_budget")
            self.assertEqual(result["completed_optimizer_updates"], self.cfg["train_steps"]+self.cfg["frozen_settle_steps"])
            self.assertEqual(result["seed"], self.cfg["seed"]+1000000+self.cfg["network_seed_stride"])
            self.assertEqual(hashes, {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in hashes})
            out = source/"failure_inspection"/f"validation_c0_s{result['seed']}"
            self.assertIn("not_reproduced", (out/"inspection.log").read_text())
            self.assertIn("rstlib/experiments/rnn_command.py", result["source_hashes"])
            with self.assertRaises(FileExistsError):
                campaign.inspect_origin_failure(source, 0, 1)
            with self.assertRaisesRegex(ValueError, "already completed"):
                campaign.inspect_origin_failure(source, 0, 0)

    def test_inspection_records_reproduction_not_successful_trial(self):
        original = shared.new_state

        def poison_gradient(*args):
            state = original(*args)
            state["model"].readout.weight.register_hook(lambda grad: self.torch.full_like(grad, float("nan")))
            return state

        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp)
            write_json(source/"resolved_config.json", self.cfg)
            write_json(source/"run_metadata.json", dict(status="failed", error="FloatingPointError: nonfinite training loss; no silent retry"))
            write_json(source/"frozen_predictions.json", {"frozen_before_validation": True})
            write_csv(source/"validation_origins.csv", [dict(control_index=0, seed=self.cfg["seed"]+1000000)])
            with patch.object(shared, "new_state", side_effect=poison_gradient):
                result = campaign.inspect_origin_failure(source, 0, 1)
            self.assertEqual(result["status"], "nonfinite_reproduced")
            self.assertEqual(result["training_failure"]["stage"], "backward gradients")
            self.assertEqual(result["completed_optimizer_updates"], 0)
            self.assertFalse((source/"summary.json").exists())
            self.assertFalse((source/"trials.csv").exists())


if __name__ == "__main__":
    unittest.main()
