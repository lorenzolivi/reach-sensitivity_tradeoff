"""Frozen readout sensitivity: paired streams, fixed objective, and recovery."""
from pathlib import Path
import copy
import math
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from rstlib.experiments import navigation_readout_sensitivity as diagnostic
from rstlib.experiments.navigation_audit_io import AuditJob
from rstlib.core import navigation_storage as storage

try:
    import torch
except ImportError:
    torch = None


if torch is not None:
    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.rates = torch.nn.Parameter(torch.tensor([.1, .5, .9]), requires_grad=False)
            self.calls = 0
            self.nonfinite = False

        def hidden_states(self, x, initial_state=None, return_state=False):
            self.calls += 1
            h = torch.zeros((x.shape[0], 3), dtype=x.dtype) if initial_state is None else initial_state
            rows = []
            for step in range(x.shape[1]):
                h = self.rates*h+(1-self.rates)*torch.tanh(x[:, step, :1])
                if self.nonfinite:
                    h = h*float("nan")
                rows.append(h)
            states = torch.stack(rows, dim=1)
            return (states, h) if return_state else states


def fixture():
    cfg = dict(input_dim=1, kernel_ridge=.001, kernel_threshold=.5, kernel_taus=[2., 4.])
    settings = dict(fitting_seeds=[1001, 1002], evaluation_seed=2001,
        train_samples=[12, 32], ridge=.001, taus=[2., 4.], test_replicates=3,
        test_samples=40, history_steps=16, warmup_input_steps=12, chunk_steps=7,
        primary_tau=4., threshold=.5, alpha=.05)
    return cfg, settings


class SettingsTests(unittest.TestCase):
    def test_reject_invalid_or_changed_measurement_contract(self):
        cfg, settings = fixture()
        for change in ({"fitting_seeds": [1]}, {"fitting_seeds": [1, 1]},
                       {"evaluation_seed": 1001}, {"train_samples": [32, 12]},
                       {"ridge": .01}, {"taus": [2., 8.]}, {"test_replicates": 1},
                       {"threshold": .6}, {"alpha": 1.}, {"history_steps": 8},
                       {"chunk_steps": 0}, {"primary_tau": 3.}, {"unrecognized": 1}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                diagnostic.measurement_settings(cfg, {**settings, **change})

    def test_stream_roles_separate_and_budget_prefixes_stable(self):
        fitting = diagnostic.input_rng(55, "fit", 0, 1).standard_normal((64, 2))
        short = diagnostic.input_rng(55, "fit", 0, 1).standard_normal((12, 2))
        evaluation = diagnostic.input_rng(55, "evaluation", 0, 1).standard_normal((64, 2))
        np.testing.assert_array_equal(fitting[:12], short)
        self.assertFalse(np.array_equal(fitting, evaluation))
        rng = diagnostic.input_rng(55, "fit", 0, 1)
        chunked = np.concatenate([rng.standard_normal((n, 2)) for n in [7, 7, 50]])
        np.testing.assert_array_equal(fitting, chunked)


@unittest.skipIf(torch is None, "torch unavailable")
class RuntimeTests(unittest.TestCase):
    def run_fixture(self, directory, *, network_seed=11, settings=None, reference=None):
        cfg, default = fixture()
        state = dict(model=TinyModel(), device="cpu", seed=network_seed)
        if reference is not None:
            state["reference_readout"] = reference
        job = AuditJob(directory, {"test": 1})
        result = diagnostic.run_readout_sensitivity(state, cfg, settings or default, job)
        return result, state, job

    def test_network_seed_does_not_change_any_probe_stream_or_result(self):
        with tempfile.TemporaryDirectory() as root:
            first, state, _ = self.run_fixture(Path(root)/"first", network_seed=11)
            second, _, _ = self.run_fixture(Path(root)/"second", network_seed=999)
            self.assertEqual(first, second)
            self.assertEqual(first["status"], "complete")
            self.assertEqual(first["optimizer_updates"], 0)
            self.assertEqual(first["origin_model_sha256"], first["model_sha256_after"])
            self.assertEqual(len(first["fits"]), 4)
            self.assertEqual(len(first["paired_sample_budget_effects"]), 2)
            self.assertTrue(state["model"].training)

    def test_all_readouts_share_one_evaluation_forward_pass(self):
        cfg, settings = fixture()
        with tempfile.TemporaryDirectory() as root:
            result, state, _ = self.run_fixture(root)
            per_fit = math.ceil(12/7)+math.ceil(32/7)
            per_test = math.ceil(12/7)+math.ceil(40/7)
            self.assertEqual(state["model"].calls, 2*per_fit+3*per_test)
            for fit in result["fits"]:
                self.assertEqual(fit["precision"]["n_test_streams"], 3)
            self.assertEqual(len(result["evaluation_state_statistics"]), 3)

    def test_nested_fit_matches_saved_prefix_and_fixed_ridge_objective(self):
        cfg, settings = fixture()
        with tempfile.TemporaryDirectory() as root:
            result, _, job = self.run_fixture(root)
            parts = [np.load(job.directory/name) for name in result["raw_training_chunks"] if name.startswith("fit000_")]
            x = np.concatenate([part["features"] for part in parts]).astype(float)
            y = np.concatenate([part["targets"] for part in parts])
            for part in parts:
                part.close()
            for n in [12, 32]:
                penalty = np.eye(x.shape[1])*.001*n
                penalty[-1, -1] = 0
                expected = np.linalg.solve(x[:n].T@x[:n]+penalty, x[:n].T@y[:n])
                row = next(f for f in result["fits"] if f["fitting_seed"] == 1001 and f["train_samples"] == n)
                with np.load(job.directory/row["statistics_artifact"]) as saved:
                    np.testing.assert_allclose(saved["weights"], expected, atol=1e-13, rtol=1e-13)
                    np.testing.assert_allclose(saved["feature_means"], x[:n, :-1].mean(axis=0))

    def test_effects_and_spreads_keep_fit_and_evaluation_axes_distinct(self):
        with tempfile.TemporaryDirectory() as root:
            result, _, _ = self.run_fixture(root)
            fits = result["fits"]
            for effect in result["paired_sample_budget_effects"]:
                selected = [f for f in fits if f["fitting_seed"] == effect["fitting_seed"]]
                difference = np.asarray(selected[1]["precision"]["replicate_scores"])-selected[0]["precision"]["replicate_scores"]
                np.testing.assert_allclose(effect["standard_error"], difference.std(axis=0, ddof=1)/np.sqrt(3))
                self.assertEqual(effect["n_test_streams"], 3)
            for spread in result["fitting_stream_spread"]:
                selected = [f for f in fits if f["train_samples"] == spread["train_samples"]]
                means = np.array([np.mean(f["precision"]["replicate_scores"], axis=0) for f in selected])
                np.testing.assert_allclose(spread["between_fitting_stream_standard_deviation"], means.std(axis=0, ddof=1))
                self.assertEqual(len(spread["fitting_seeds"]), 2)
            self.assertEqual(len(result["paired_fitting_stream_contrasts"]), 2)
            for contrast in result["paired_fitting_stream_contrasts"]:
                selected = [f for f in fits if f["train_samples"] == contrast["train_samples"]]
                difference = np.asarray(selected[1]["precision"]["replicate_scores"])-selected[0]["precision"]["replicate_scores"]
                np.testing.assert_allclose(contrast["mean"], difference.mean(axis=0))
                np.testing.assert_allclose(contrast["standard_error"], difference.std(axis=0, ddof=1)/np.sqrt(3))
                self.assertEqual(contrast["n_test_streams"], 3)

    def test_crash_recovery_matches_uninterrupted_measurement(self):
        cfg, settings = fixture()
        with tempfile.TemporaryDirectory() as root:
            baseline, _, _ = self.run_fixture(Path(root)/"baseline")
            path = Path(root)/"interrupted"
            job = AuditJob(path, {"test": 1})
            state = dict(model=TinyModel(), device="cpu", seed=11)
            original_commit = job.commit
            count = 0
            def interrupt():
                nonlocal count
                count += 1
                if count == 9:
                    raise InterruptedError("simulated interruption before committing a train chunk")
                original_commit()
            with patch.object(job, "commit", side_effect=interrupt), self.assertRaises(InterruptedError):
                diagnostic.run_readout_sensitivity(state, cfg, settings, job)
            restored = AuditJob(path, {"test": 1}, resume=True)
            resumed = diagnostic.run_readout_sensitivity(state, cfg, settings, restored)
            self.assertEqual(baseline, resumed)
            self.assertTrue((path/"resume_events.json.gz").exists())
            terminal = AuditJob(path, {"test": 1}, resume=True)
            calls = state["model"].calls
            self.assertEqual(resumed, diagnostic.run_readout_sensitivity(state, cfg, settings, terminal))
            self.assertEqual(state["model"].calls, calls)

    def test_terminal_numerical_failure_is_not_retried(self):
        cfg, settings = fixture()
        with tempfile.TemporaryDirectory() as root:
            state = dict(model=TinyModel(), device="cpu", seed=11)
            state["model"].nonfinite = True
            job = AuditJob(root, {"test": 1})
            failed = diagnostic.run_readout_sensitivity(state, cfg, settings, job)
            self.assertEqual(failed["status"], "numerical_failure")
            self.assertTrue(failed["no_retry"])
            self.assertTrue((Path(root)/"numerical_failure.npz").exists())
            state["model"].nonfinite = False
            calls = state["model"].calls
            restored = AuditJob(root, {"test": 1}, resume=True)
            self.assertEqual(failed, diagnostic.run_readout_sensitivity(state, cfg, settings, restored))
            self.assertEqual(state["model"].calls, calls)

    def test_failure_marker_blocks_retry_if_terminal_commit_is_interrupted(self):
        cfg, settings = fixture()
        with tempfile.TemporaryDirectory() as root:
            state = dict(model=TinyModel(), device="cpu", seed=11)
            state["model"].nonfinite = True
            job = AuditJob(root, {"test": 1})
            commit = job.commit
            def interrupt_failure_commit():
                if "result" in job.state:
                    raise InterruptedError("terminal commit interrupted")
                commit()
            with patch.object(job, "commit", side_effect=interrupt_failure_commit), self.assertRaises(InterruptedError):
                diagnostic.run_readout_sensitivity(state, cfg, settings, job)
            with self.assertRaisesRegex(storage.CheckpointIntegrityError, "failure evidence"):
                AuditJob(root, {"test": 1}, resume=True)

    def test_resume_rejects_changed_fitting_seed_or_model(self):
        cfg, settings = fixture()
        with tempfile.TemporaryDirectory() as root:
            _, state, job = self.run_fixture(root)
            with self.assertRaisesRegex(ValueError, "recipe or checkpoint"):
                diagnostic.run_readout_sensitivity(state, cfg, {**settings, "fitting_seeds": [3001, 3002]}, job)
            state["model"].rates.data[0] += .01
            with self.assertRaisesRegex(ValueError, "recipe or checkpoint"):
                diagnostic.run_readout_sensitivity(state, cfg, settings, job)

    def test_reference_readout_adds_no_forward_pass_and_stays_out_of_replication(self):
        reference = dict(weights=np.zeros((4, 2)), train_samples=12, ridge=.001, source_sha256="original archive")
        cfg, settings = fixture()
        with tempfile.TemporaryDirectory() as root:
            baseline, state0, _ = self.run_fixture(Path(root)/"without")
            result, state, job = self.run_fixture(Path(root)/"with", reference=reference)
            self.assertEqual(state["model"].calls, state0["model"].calls)
            self.assertEqual(result["fits"], baseline["fits"])
            self.assertEqual(result["fitting_stream_spread"], baseline["fitting_stream_spread"])
            self.assertEqual(result["reference_readout"]["precision"]["replicate_scores"], result["zero_predictor_replicate_scores"])
            state["reference_readout"]["weights"][0, 0] = .1
            with self.assertRaisesRegex(ValueError, "recipe or checkpoint"):
                diagnostic.run_readout_sensitivity(state, cfg, settings, job)


if __name__ == "__main__":
    unittest.main()
