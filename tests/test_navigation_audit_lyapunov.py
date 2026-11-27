"""Tiny frozen analytic networks; no model is trained by these tests."""

import copy
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from rstlib.experiments import navigation_audit_lyapunov as audit


class InterruptedAudit(RuntimeError):
    pass


class MemoryJob:
    def __init__(self, directory, state=None, interrupt_at=None):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.state = copy.deepcopy(state) if state is not None else {}
        self.saved = copy.deepcopy(self.state)
        self.commits = 0
        self.interrupt_at = interrupt_at

    def commit(self):
        self.commits += 1
        self.saved = copy.deepcopy(self.state)
        if self.interrupt_at == self.commits:
            raise InterruptedAudit("simulated process interruption after a durable commit")

    def save_npz(self, name, **arrays):
        path = self.directory / name
        np.savez_compressed(path, **arrays)
        self.state.setdefault("_artifacts", {})[name] = hashlib.sha256(path.read_bytes()).hexdigest()


class NavigationAuditLyapunovTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.torch = audit.runtime.shared._torch()

    def model(self, rates=(.01, .02), dtype="float64", driven=False):
        torch = self.torch
        dtype = getattr(torch, dtype)
        rates = torch.tensor(rates, dtype=dtype)
        gates = -torch.expm1(-rates)
        width = len(rates)
        return SimpleNamespace(hidden_size=width, input_dim=1, gate_floor=0.,
            gate_logit=torch.logit(gates), w_gate=torch.zeros((width, 1), dtype=dtype),
            u_gate=torch.zeros((width, width), dtype=dtype),
            w_in=torch.full((width, 1), .2 if driven else 0., dtype=dtype),
            w_rec=torch.zeros((width, width), dtype=dtype), bias=torch.zeros(width, dtype=dtype))

    def settings(self, **updates):
        cfg = dict(dtype="float64", trajectories=3, tangent_orientations=2,
                   state_washout=7, tangent_warmup=11, scored_steps=128,
                   block_steps=16, chunk_steps=13, checkpoint_chunks=2,
                   absolute_tolerance=1e-8, relative_tolerance=.01,
                   checkpoints=[32, 64, 128])
        cfg.update(updates)
        return cfg

    def test_exact_diagonal_retention_matches_finite_time_prediction(self):
        settings, seed = self.settings(), 42
        rates = np.asarray([.01, .02])
        with tempfile.TemporaryDirectory() as directory:
            job = MemoryJob(directory)
            result = audit.run_lyapunov(self.model(), settings, seed, job)
            initial = np.stack([audit._rng(seed, 4096, i).standard_normal((2, 2)) for i in range(3)])
            initial /= np.linalg.norm(initial, axis=2, keepdims=True)
            initial = initial.astype(np.float32).astype(np.float64)
            warm, count = settings["tangent_warmup"], settings["scored_steps"]
            beginning = np.sum(initial ** 2 * np.exp(-2 * rates * warm), axis=2)
            end = np.sum(initial ** 2 * np.exp(-2 * rates * (warm + count)), axis=2)
            expected = .5 * np.log(end / beginning) / count
            np.testing.assert_allclose(result["trajectory_exponents"], expected.mean(axis=1), rtol=1e-12, atol=1e-14)
            self.assertEqual(result["optimizer_updates"], 0)
            self.assertFalse(result["converged"])
            self.assertEqual(result["sign_resolution"], "unresolved")
            self.assertEqual(result["replicate_unit"], "independent_input_trajectory_tangents_paired_within_trajectory")
            json.dumps(result, allow_nan=False)

    def test_equal_decay_rates_resolve_negative_with_independent_tangents(self):
        with tempfile.TemporaryDirectory() as directory:
            result = audit.run_lyapunov(self.model((.02, .02)), self.settings(), 42, MemoryJob(directory))
        self.assertTrue(result["converged"])
        self.assertEqual(result["sign_resolution"], "negative_diagnostic")
        self.assertAlmostEqual(result["exponent"], -.02, places=13)
        self.assertAlmostEqual(result["late_exponent"], -.02, places=13)
        self.assertEqual(len(result["blocks"]), 8)
        self.assertEqual(len(result["blocks"][-1]["orientation_exponents"]), 3)

    def test_dtype_modes_use_identical_input_and_initial_direction_draws(self):
        with tempfile.TemporaryDirectory() as directory:
            results = []
            observed_inputs = {}
            step = audit.runtime._diag_gate_step
            for dtype in ("float32", "float64"):
                observed_inputs[dtype] = []
                def observe(model, hidden, current, tangent, **kwargs):
                    observed_inputs[dtype].append(current.double().cpu().numpy().copy())
                    return step(model, hidden, current, tangent, **kwargs)
                with patch.object(audit.runtime, "_diag_gate_step", side_effect=observe):
                    results.append(audit.run_lyapunov(self.model(dtype=dtype, driven=True),
                        self.settings(dtype=dtype), 42, MemoryJob(Path(directory) / dtype)))
            self.assertEqual(results[0]["initial_tangent_sha256"], results[1]["initial_tangent_sha256"])
            self.assertEqual(results[0]["input_chunks"], results[1]["input_chunks"])
            np.testing.assert_array_equal(observed_inputs["float32"], observed_inputs["float64"])
            self.assertNotEqual(results[0]["exponent"], results[1]["exponent"])
            np.testing.assert_allclose(results[0]["trajectory_exponents"],
                                       results[1]["trajectory_exponents"], atol=1e-7)

    def test_interrupted_run_resumes_bitwise_on_cpu(self):
        with tempfile.TemporaryDirectory() as directory:
            full_job = MemoryJob(Path(directory) / "full")
            expected = audit.run_lyapunov(self.model(driven=True), self.settings(), 42, full_job)
            interrupted = MemoryJob(Path(directory) / "resume", interrupt_at=6)
            with self.assertRaises(InterruptedAudit):
                audit.run_lyapunov(self.model(driven=True), self.settings(), 42, interrupted)
            self.assertTrue(interrupted.saved["score_chunks"])
            resumed = MemoryJob(interrupted.directory, state=interrupted.saved)
            actual = audit.run_lyapunov(self.model(driven=True), self.settings(), 42, resumed)
            self.assertEqual(actual, expected)
            np.testing.assert_array_equal(resumed.state["hidden"], full_job.state["hidden"])
            np.testing.assert_array_equal(resumed.state["tangent"], full_job.state["tangent"])
            np.testing.assert_array_equal(resumed.state["log_sums"], full_job.state["log_sums"])
            np.testing.assert_array_equal(resumed.state["rate_sums"], full_job.state["rate_sums"])
            np.testing.assert_array_equal(resumed.state["gate_clip_counts"], full_job.state["gate_clip_counts"])

    def test_numerical_failure_is_terminal_and_not_retried(self):
        with tempfile.TemporaryDirectory() as directory:
            job = MemoryJob(directory)
            model = self.model()
            model.bias[0] = float("nan")
            result = audit.run_lyapunov(model, self.settings(), 42, job)
            self.assertEqual(result["status"], "numerical_failure")
            self.assertEqual(result["reason"], "nonfinite_hidden_state")
            self.assertFalse(result["converged"])
            self.assertIn("numerical_failure.npz", job.state["_artifacts"])
            commits = job.commits
            with patch.object(audit.runtime, "_diag_gate_step", side_effect=AssertionError("terminal failure replayed")):
                self.assertEqual(audit.run_lyapunov(self.model(), self.settings(), 42, job), result)
            self.assertEqual(commits, job.commits)
            json.dumps(result, allow_nan=False)

    def test_zero_tangent_is_retained_as_terminal_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            def zero_tangent(model, hidden, current, tangent):
                return hidden, self.torch.zeros_like(tangent)
            with patch.object(audit.runtime, "_diag_gate_step", side_effect=zero_tangent):
                result = audit.run_lyapunov(self.model(), self.settings(state_washout=0), 42, MemoryJob(directory))
            self.assertEqual(result["reason"], "nonfinite_or_zero_tangent")
            self.assertEqual(result["phase"], "tangent_warmup")

    def test_resume_rejects_changed_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            job = MemoryJob(directory, interrupt_at=1)
            with self.assertRaises(InterruptedAudit):
                audit.run_lyapunov(self.model(), self.settings(), 42, job)
            resumed = MemoryJob(directory, job.saved)
            with self.assertRaisesRegex(ValueError, "settings changed"):
                audit.run_lyapunov(self.model(), self.settings(scored_steps=256), 42, resumed)

    def test_precision_mismatch_and_single_direction_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "model dtype"):
                audit.run_lyapunov(self.model(), self.settings(dtype="float32"), 42, MemoryJob(directory))
            with self.assertRaisesRegex(ValueError, "two paired tangent"):
                audit.run_lyapunov(self.model(), self.settings(tangent_orientations=1), 42, MemoryJob(directory))
            mixed_precision = self.model()
            mixed_precision.w_rec = mixed_precision.w_rec.float()
            with self.assertRaisesRegex(ValueError, "inconsistent dtype"):
                audit.run_lyapunov(mixed_precision, self.settings(), 42, MemoryJob(directory))

    def test_few_blocks_do_not_claim_convergence_from_small_se(self):
        with tempfile.TemporaryDirectory() as directory:
            result = audit.run_lyapunov(self.model((.02, .02)), self.settings(scored_steps=32), 42, MemoryJob(directory))
            self.assertFalse(result["converged"])
            self.assertFalse(result["convergence"][-1]["convergence_checks"]["enough_late_blocks"])
            self.assertLess(result["standard_error"], 1e-14)

    def test_saved_log_chunks_detect_missing_scored_prefix(self):
        with tempfile.TemporaryDirectory() as directory:
            job = MemoryJob(directory)
            audit.run_lyapunov(self.model(), self.settings(), 42, job)
            del job.state["result"]
            job.state["score_chunks"] = job.state["score_chunks"][1:]
            with self.assertRaisesRegex(ValueError, "cursor gap"):
                audit.run_lyapunov(self.model(), self.settings(), 42, job)

    def test_matched_rates_use_exact_odd_late_windows_and_do_not_duplicate_tangents(self):
        settings = self.settings(scored_steps=129, checkpoints=[37, 91], tangent_orientations=3)
        # Keep repeated orientation rows aligned with CPU SIMD lanes. With
        # three neurons, scalar-tail sigmoid evaluation can differ from the
        # vector path by one ulp and trip the production exact-gate guard;
        # this test concerns window accounting, not libm lane rounding.
        model = self.model((.01, .03, .05, .07), driven=True)
        model.w_gate[:] = .7
        observed = []
        step = audit.runtime._diag_gate_step
        def observe(model, hidden, current, tangent, **kwargs):
            result = step(model, hidden, current, tangent, **kwargs)
            if kwargs.get("return_gate"):
                observed.append(result[2].reshape(3, 3, 4)[:, 0].cpu().numpy().copy())
            return result
        with tempfile.TemporaryDirectory() as directory:
            job = MemoryJob(directory)
            with patch.object(audit.runtime, "_diag_gate_step", side_effect=observe):
                result = audit.run_lyapunov(model, settings, 42, job)
            self.assertEqual(result["status"], "measured", result)
            for point in result["convergence"]:
                stop = point["scored_steps"]
                expected = -np.log1p(-np.asarray(observed)[stop // 2:stop]).mean(axis=0)
                report = point["matched_spectrum"]
                self.assertEqual(report["trajectory_count"], 3)
                self.assertEqual(report["window_start"], stop // 2)
                self.assertEqual(report["window_steps"], stop - stop // 2)
                self.assertFalse(report["tangent_orientations_pooled"])
                with np.load(Path(directory) / report["arrays_file"]) as arrays:
                    self.assertEqual(arrays["mu_by_trajectory"].shape, (3, 4))
                    np.testing.assert_allclose(arrays["mu_by_trajectory"], expected, rtol=1e-14)
                    np.testing.assert_allclose(arrays["tau_q99"],
                        np.quantile(1 / expected, .99, axis=1, method="linear"), rtol=1e-14)
                for index, trajectory in enumerate(report["trajectories"]):
                    self.assertAlmostEqual(trajectory["retention_exponent"], -expected[index].min())
                    self.assertAlmostEqual(trajectory["exponent_retention_ratio"],
                        point["late_trajectory_exponents"][index] / -expected[index].min())

    def test_gate_stats_corruption_fails_before_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            job = MemoryJob(directory)
            audit.run_lyapunov(self.model(), self.settings(), 42, job)
            del job.state["result"]
            path = Path(directory) / job.state["score_chunks"][0]["name"]
            with np.load(path) as saved:
                arrays = {key: saved[key] for key in saved.files}
            arrays["rate_sums"][0, 0] *= 2
            np.savez_compressed(path, **arrays)
            with self.assertRaisesRegex(ValueError, "matched rate archive disagrees"):
                audit.run_lyapunov(self.model(), self.settings(), 42, job)

    def test_out_of_range_gate_is_not_silently_clipped(self):
        with tempfile.TemporaryDirectory() as directory:
            step = audit.runtime._diag_gate_step
            def invalid(model, hidden, current, tangent, **kwargs):
                result = step(model, hidden, current, tangent, **kwargs)
                if kwargs.get("return_gate"):
                    result[2][0, 0] = 1.1
                return result
            with patch.object(audit.runtime, "_diag_gate_step", side_effect=invalid):
                result = audit.run_lyapunov(self.model(), self.settings(), 42, MemoryJob(directory))
            self.assertEqual(result["status"], "numerical_failure")
            self.assertEqual(result["reason"], "nonfinite_or_out_of_range_gate")

    def test_changed_spectrum_support_rejects_resume(self):
        cfg = dict(tau_min=1., tau_max=1000., minimum_active_units=2,
                   beta_resolution_floor=.001, beta_fit_upper=10., family_ks_tolerance=.5,
                   population_estimand="all_neurons")
        with tempfile.TemporaryDirectory() as directory:
            job = MemoryJob(directory, interrupt_at=1)
            with self.assertRaises(InterruptedAudit):
                audit.run_lyapunov(self.model(), self.settings(), 42, job, spectrum_config=cfg)
            with self.assertRaisesRegex(ValueError, "settings changed"):
                audit.run_lyapunov(self.model(), self.settings(), 42, MemoryJob(directory, job.saved),
                                   spectrum_config={**cfg, "tau_max": 2000.})


if __name__ == "__main__":
    unittest.main()
