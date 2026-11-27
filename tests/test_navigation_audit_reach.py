"""Saved-readout and incremental reach audit checks; no network training."""

import copy
import hashlib
import pickle
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from rstlib.core.rnn_reach import kernel_input_stream, kernel_targets
from rstlib.experiments import navigation_audit_reach as audit
from rstlib.experiments import rnn_response as original

try:
    import torch
except ImportError:
    torch = None


class Job:
    def __init__(self, directory, fail_at=None):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.state = {}
        self.commits = 0
        self.fail_at = fail_at
        self.checkpoint = self.directory / "checkpoint.pkl"

    def save_npz(self, name, **arrays):
        path = self.directory / name
        np.savez_compressed(path, **arrays)
        self.state.setdefault("_artifacts", {})[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        return path

    def commit(self):
        self.commits += 1
        if self.fail_at == self.commits:
            raise InterruptedError("simulated crash before committing the current chunk")
        self.checkpoint.write_bytes(pickle.dumps(self.state))

    def resume(self):
        self.state = pickle.loads(self.checkpoint.read_bytes())
        self.fail_at = None
        for name, digest in self.state.get("_artifacts", {}).items():
            if hashlib.sha256((self.directory / name).read_bytes()).hexdigest() != digest:
                raise ValueError("artifact digest differs")


if torch is not None:
    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_parameter("rates", torch.nn.Parameter(torch.tensor([.1, .5, .9]), requires_grad=False))
            self.calls = 0
            self.nonfinite = False

        def hidden_states(self, x, initial_state=None, return_state=False):
            self.calls += 1
            h = torch.zeros((x.shape[0], 3), dtype=x.dtype) if initial_state is None else initial_state
            rows = []
            for step in range(x.shape[1]):
                proposal = torch.tanh(x[:, step, :1])
                h = self.rates * h + (1 - self.rates) * proposal
                if self.nonfinite:
                    h = h * float("nan")
                rows.append(h)
            states = torch.stack(rows, dim=1)
            return (states, h) if return_state else states


class PrecisionTests(unittest.TestCase):
    def test_standard_error_uses_independent_streams_and_keeps_negative_scores(self):
        scores = np.array([[-1, .2], [-.5, .4], [0, .6], [.5, .8]])
        report = audit.summarize_scores([2, 4], scores, .5, primary_tau=4)
        self.assertAlmostEqual(report["scores"][0]["mean"], -.25)
        self.assertAlmostEqual(report["primary_score"]["standard_error"], np.std(scores[:, 1], ddof=1) / 2)
        self.assertEqual(report["degrees_of_freedom"], 3)
        self.assertIn("conditional", report["precision_scope"])
        self.assertEqual(report["uncertainty_horizon"]["status"], "unresolved_right_tail")

    def test_uncertain_crossing_is_not_reported_as_resolved_right_censoring(self):
        scores = np.array([[.95, .2], [.94, .8], [.96, .3], [.95, .9]])
        report = audit.summarize_scores([2, 4], scores, .5, primary_tau=4)
        self.assertEqual(report["mean_horizon"]["status"], "right_censored")
        self.assertEqual(report["uncertainty_horizon"]["status"], "unresolved_right_tail")
        self.assertEqual(report["uncertainty_horizon"]["lower"], 2)
        self.assertIsNone(report["uncertainty_horizon"]["upper"])
        self.assertIsNone(report["descriptive_log_tau_interpolation"])

    def test_interpolation_is_descriptive_and_only_for_a_monotone_crossing(self):
        report = audit.summarize_scores([2, 4], np.tile([.8, .2], (4, 1)), .5, primary_tau=4)
        self.assertAlmostEqual(report["descriptive_log_tau_interpolation"], np.sqrt(8))
        nonmonotone = audit.summarize_scores([2, 4, 8], np.tile([.8, .2, .8], (4, 1)), .5, primary_tau=4)
        self.assertTrue(nonmonotone["mean_horizon"]["nonmonotone"])
        self.assertIsNone(nonmonotone["descriptive_log_tau_interpolation"])

    def test_extended_history_preserves_original_suffix_and_scored_streams(self):
        history, inputs = kernel_input_stream(17, 2, 3, 16, 50)
        extended = audit._history(17, 2, 3, 16, 25)
        np.testing.assert_array_equal(extended[-16:], history)
        rng = audit._body_rng(17, 2)
        chunks = [rng.standard_normal((n, 3)).astype(np.float32) for n in (7, 7, 36)]
        np.testing.assert_array_equal(np.concatenate(chunks), inputs)

    def test_chunked_target_filter_matches_original_causal_target(self):
        _, inputs = kernel_input_stream(17, 2, 1, 16, 50)
        expected = kernel_targets(np.tanh(inputs[:, 0].astype(float)), [2, 4])
        first, carry = audit._targets(inputs[:17], [2, 4], np.zeros(2))
        rest, _ = audit._targets(inputs[17:], [2, 4], carry)
        np.testing.assert_allclose(np.concatenate([first, rest]), expected, atol=1e-15, rtol=1e-15)


@unittest.skipIf(torch is None, "torch unavailable")
class ReachAuditRuntimeTests(unittest.TestCase):
    def fixture(self, root):
        cfg = dict(kernel_taus=[2., 4.], kernel_warmup_times=2.,
                   kernel_train_samples=32, kernel_test_samples=40,
                   kernel_test_replicates=3, kernel_ridge=.001, readout_ridge=.001,
                   kernel_chunk_steps=7, kernel_history_steps=16,
                   kernel_threshold=.5, task_design={"burnin_input_steps": 1}, input_dim=1)
        state = dict(model=TinyModel(), device="cpu", seed=17)
        original.kernel_scan(state, cfg, Path(root) / "original")
        settings = dict(mode="retained_readout", primary_tau=4.,
                        saved_kernel_path=str(Path(root) / "original_kernel.npz"))
        return cfg, state, settings

    def test_multi_fit_archive_is_rejected_before_either_audit_mode_runs(self):
        with tempfile.TemporaryDirectory() as root:
            cfg, state, settings = self.fixture(root)
            path = Path(settings["saved_kernel_path"])
            with np.load(path) as saved:
                arrays = {name: saved[name] for name in saved.files}
            arrays["readout_weights"] = np.stack([arrays["readout_weights"]] * 3)
            arrays["fit_replicates"] = 3
            np.savez_compressed(path, **arrays)
            calls = state["model"].calls
            for mode in ("retained_readout", "refined_grid"):
                options = dict(settings, mode=mode, taus=[2., 4.])
                with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "single-fit archive"):
                    audit.run_reach(state, cfg, options, 17, Job(Path(root) / mode))
            self.assertEqual(state["model"].calls, calls)
            with self.assertRaisesRegex(ValueError, "single-fit archive"):
                audit._recipe(dict(cfg, kernel_fit_replicates=3), settings)

    def test_retained_readout_reproduces_saved_prefix_without_fitting_or_training(self):
        with tempfile.TemporaryDirectory() as root:
            cfg, state, settings = self.fixture(root)
            job = Job(Path(root) / "audit")
            with patch.object(audit.shared, "train", side_effect=AssertionError("trained")), \
                 patch.object(audit.np.linalg, "solve", side_effect=AssertionError("refit")):
                result = audit.run_reach(state, cfg, settings, 17, job)
            self.assertEqual(result["status"], "complete")
            self.assertEqual(result["recipe"]["test_samples"], 80)
            self.assertFalse(result["readout_refitted"])
            self.assertFalse(result["warmup_changed"])
            self.assertEqual(result["optimizer_updates"], 0)
            self.assertLess(result["original_prefix_comparison"]["maximum_absolute_score_difference"], 1e-12)
            with np.load(settings["saved_kernel_path"]) as old:
                np.testing.assert_array_equal(job.state["reach"]["weights"], old["readout_weights"])
                first_stream = []
                for name in result["raw_chunks"]:
                    if name.startswith("stream001_"):
                        with np.load(job.directory / name) as chunk:
                            first_stream.append(chunk["inputs"])
                np.testing.assert_array_equal(np.concatenate(first_stream)[:40], old["test_inputs"][0])
            # Completed jobs are idempotent, including when the model later changes.
            calls = state["model"].calls
            again = audit.run_reach(state, cfg, settings, 17, job)
            self.assertEqual(result, again)
            self.assertEqual(state["model"].calls, calls)

    def test_crash_replays_last_uncommitted_chunk_and_matches_uninterrupted_cpu_run(self):
        with tempfile.TemporaryDirectory() as root:
            cfg, state, settings = self.fixture(root)
            baseline = audit.run_reach(state, cfg, settings, 17, Job(Path(root) / "baseline"))
            for stop in (3, 5, 10, 18):
                with self.subTest(commit=stop):
                    job = Job(Path(root) / f"resume{stop}", fail_at=stop)
                    with self.assertRaises(InterruptedError):
                        audit.run_reach(state, cfg, settings, 17, job)
                    job.resume()
                    resumed = audit.run_reach(state, cfg, settings, 17, job)
                    self.assertEqual(resumed, baseline)
                    # Checkpoints carry only current hidden/filter state and aggregate errors.
                    self.assertNotIn("features", job.state["reach"])
                    self.assertNotIn("predictions", job.state["reach"])

    def test_nonfinite_network_is_terminal_and_never_retried(self):
        with tempfile.TemporaryDirectory() as root:
            cfg, state, settings = self.fixture(root)
            state["model"].nonfinite = True
            job = Job(Path(root) / "audit")
            failed = audit.run_reach(state, cfg, settings, 17, job)
            self.assertEqual(failed["status"], "numerical_failure")
            self.assertIn("nonfinite", failed["failure"])
            calls = state["model"].calls
            state["model"].nonfinite = False
            again = audit.run_reach(state, cfg, settings, 17, job)
            self.assertEqual(again, failed)
            self.assertEqual(calls, state["model"].calls)

    def test_refined_grid_refits_fixed_n_and_reports_changed_history_and_warmup(self):
        with tempfile.TemporaryDirectory() as root:
            cfg, state, settings = self.fixture(root)
            settings.update(mode="refined_grid", taus=[2., 3., 4., 8.])
            job = Job(Path(root) / "audit")
            with patch.object(audit.shared, "train", side_effect=AssertionError("trained")):
                result = audit.run_reach(state, cfg, settings, 17, job)
            self.assertEqual(result["status"], "complete")
            self.assertTrue(result["readout_refitted"])
            self.assertTrue(result["warmup_changed"])
            self.assertTrue(result["target_history_changed"])
            self.assertEqual(result["recipe"]["train_samples"], cfg["kernel_train_samples"])
            self.assertEqual(result["recipe"]["test_samples"], cfg["kernel_test_samples"])
            self.assertEqual(result["recipe"]["history_steps"], 17)
            self.assertEqual(result["recipe"]["warmup_input_steps"], 17)
            self.assertIsNotNone(result["original_grid_mean_horizon"])
            # Reconstruct the independently computed fixed-N solution from the chunks.
            chunks = sorted(job.directory.glob("stream000_scored*.npz"))
            features, targets = [], []
            for name in chunks:
                with np.load(name) as chunk:
                    features.append(chunk["features"])
                    targets.append(chunk["targets"])
            x, y = np.concatenate(features), np.concatenate(targets)
            self.assertEqual(len(x), 32)
            penalty = np.diag([.032, .032, .032, 0.])
            expected = np.linalg.solve(x.T @ x + penalty, x.T @ y)
            np.testing.assert_allclose(job.state["reach"]["weights"], expected, atol=1e-14)

    def test_refined_training_and_fit_are_resumable(self):
        with tempfile.TemporaryDirectory() as root:
            cfg, state, settings = self.fixture(root)
            settings.update(mode="refined_grid", taus=[2., 3., 4., 8.])
            expected = audit.run_reach(state, cfg, settings, 17, Job(Path(root) / "baseline"))
            for stop in (5, 9):
                job = Job(Path(root) / f"resume{stop}", fail_at=stop)
                with self.assertRaises(InterruptedError):
                    audit.run_reach(state, cfg, settings, 17, job)
                job.resume()
                self.assertEqual(audit.run_reach(state, cfg, settings, 17, job), expected)

    def test_recipe_changes_and_original_metadata_mismatch_are_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            cfg, state, settings = self.fixture(root)
            job = Job(Path(root) / "audit")
            audit.run_reach(state, cfg, settings, 17, job)
            modified = {**settings, "test_samples": 120}
            with self.assertRaisesRegex(ValueError, "resume recipe"):
                audit.run_reach(state, cfg, modified, 17, job)
            for key, value in (("taus", [2., 4., 8.]), ("warmup_input_steps", 10),
                               ("history_steps", 20), ("test_samples", 20)):
                with self.subTest(setting=key), self.assertRaises(ValueError):
                    audit.run_reach(state, cfg, {**settings, key: value}, 17, Job(Path(root) / key))
            bad_cfg = copy.deepcopy(cfg)
            bad_cfg["kernel_train_samples"] = 33
            with self.assertRaisesRegex(ValueError, "train_samples"):
                audit.run_reach(state, bad_cfg, settings, 17, Job(Path(root) / "metadata"))


if __name__ == "__main__":
    unittest.main()
