"""Nested frozen-readout budgets, matched gate windows and crash recovery."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from rstlib.core import navigation_storage as storage
from rstlib.experiments import navigation_scaling_probe as probe
from rstlib.experiments import rnn_navigation_scaling as runner
from rstlib.experiments.navigation_audit_io import AuditJob
from rstlib.experiments.emergent import _build_free_gate_rnn, _torch
from rstlib.experiments.rnn_navigation import model_fingerprint


def config():
    return dict(input_dim=2, hidden_size=6, kernel_ridge=.001, kernel_threshold=.5,
        kernel_taus=[2., 4.], tau_min=1., tau_max=1000., minimum_active_units=3,
        beta_resolution_floor=.001, beta_fit_upper=10., family_ks_tolerance=.5,
        population_estimand="all_neurons", kernel_history_steps=16,
        task_design=dict(burnin_input_steps=4), kernel_warmup_times=2.)


def settings():
    return dict(fitting_seeds=[1001, 1002, 1003], evaluation_seed=2001,
        train_samples=[8, 16, 32, 64], ridge=.001, taus=[2., 4.],
        test_replicates=3, test_samples=40, history_steps=16,
        warmup_input_steps=12, chunk_steps=7, primary_tau=4., threshold=.5, alpha=.05)


def model():
    return _build_free_gate_rnn(2, 6, .4, 1., "cpu", 31, tau_init_max=30.,
        gate_tau_max=1000.).eval().requires_grad_(False)


class ScalingPlanTests(unittest.TestCase):
    def test_contract_defaults_and_forward_budget(self):
        cfg = config()
        cfg["kernel_taus"] = [30., 100., 3000., 10000.]
        cfg["kernel_history_steps"] = 300300
        cfg["kernel_warmup_times"] = 10
        cfg["task_design"]["burnin_input_steps"] = 300
        recipe = runner.scaling_settings("full", cfg)
        self.assertEqual(recipe["readout"]["train_samples"], [4096, 8192, 16384, 32768])
        self.assertEqual(recipe["readout"]["test_replicates"], 8)
        self.assertEqual(runner.forward_budget(recipe, 3)["per_checkpoint_forward_input_steps"], 2801604)
        for key in ("ridge", "taus", "history_steps", "fitting_seeds"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                runner.scaling_settings("full", cfg, {key: 2})

    def test_physical_selection_keeps_all_seeds_including_unavailable(self):
        rows = [dict(candidate_id=f"k{k}_e{e}", kappa_act=x, eta_G=y, seed=s,
            origin_model_sha256=None) for s in (3, 7) for k, x in enumerate((.00125, .0025, .005))
            for e, y in enumerate((.003, .009, .027))]
        cfg = runner.scaling_settings("smoke", config())
        selected = runner.selected_records(rows, cfg)
        self.assertEqual(len(selected), 6)
        self.assertEqual({r["seed"] for r in selected}, {3, 7})
        self.assertTrue(all(r["origin_model_sha256"] is None for r in selected))
        cfg["selection"]["candidate_ids"] = ["k1_e0"]
        self.assertEqual(len(runner.selected_records(rows, cfg)), 2)
        cfg["selection"]["candidate_ids"] = ["missing"]
        with self.assertRaises(ValueError):
            runner.selected_records(rows, cfg)

    def test_plan_does_not_load_torch_or_write(self):
        rows = [dict(candidate_id="a", seed=3, kappa_act=.001, eta_G=.003)]
        with tempfile.TemporaryDirectory() as root, \
             patch.object(runner, "verify_parent", return_value=({"shared": config()}, {"stage": "development"}, rows, {})), \
             patch.object(runner.navigation.shared, "_torch", side_effect=AssertionError("torch in plan")):
            output = Path(root)/"output"
            result = runner.run(Path(root)/"parent", output, "smoke", overrides={"all_candidates": True}, plan_only=True)
            self.assertEqual(result["optimizer_updates"], 0)
            self.assertFalse(output.exists())


class ScalingRuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = _torch().get_num_threads()
        _torch().set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        _torch().set_num_threads(cls.threads)

    def run_probe(self, directory, *, job=None, frozen=None):
        state = dict(model=frozen if frozen is not None else model(), device="cpu", seed=19)
        return probe.run_scaling(state, config(), settings(), job or AuditJob(directory, {"test": "scaling"}))

    def test_features_and_matched_rates_use_exact_same_trained_map(self):
        torch = _torch()
        frozen = model()
        inputs = np.random.default_rng(7).standard_normal((13, 2)).astype(np.float32)
        x, h, rates = probe._features(dict(model=frozen, device="cpu"), inputs, None, collect_rates=True)
        with torch.no_grad():
            expected = frozen.transport_diagnostics(torch.from_numpy(inputs)[None])
        np.testing.assert_array_equal(x[:, :-1], expected["states"][0].numpy())
        np.testing.assert_array_equal(h, expected["states"][:, -1].numpy())
        np.testing.assert_allclose(rates, -torch.log1p(-expected["gates"].double()).sum(dim=1)[0].numpy(), rtol=1e-15)

    def test_nested_fits_and_heldout_arrays_recompute_from_saved_chunks(self):
        with tempfile.TemporaryDirectory() as directory:
            frozen = model()
            before = model_fingerprint(frozen)
            report = self.run_probe(directory, frozen=frozen)
            self.assertEqual(before, model_fingerprint(frozen))
            self.assertEqual(report["status"], "complete")
            self.assertEqual(len(report["mean_over_fits"]), 4)
            self.assertEqual(report["optimizer_updates"], 0)
            parts = []
            for name in report["raw_training_chunks"]:
                if name.startswith("fit000"):
                    with np.load(Path(directory)/name) as chunk:
                        parts.append((chunk["features"], chunk["targets"]))
            x, y = np.concatenate([p[0] for p in parts]).astype(float), np.concatenate([p[1] for p in parts])
            for fit in report["fits"][:4]:
                n = fit["train_samples"]
                penalty = np.eye(7)*n*.001
                penalty[-1, -1] = 0
                expected = np.linalg.solve(x[:n].T@x[:n]+penalty, x[:n].T@y[:n])
                with np.load(Path(directory)/fit["statistics_artifact"]) as saved:
                    np.testing.assert_allclose(saved["weights"], expected)
            with np.load(Path(directory)/"scores.npz") as saved:
                self.assertEqual(saved["fit_scores"].shape, (3, 4, 3, 2))
                np.testing.assert_allclose(saved["matched_tau"], 40/saved["matched_rate_sums"])
                for j, row in enumerate(report["mean_over_fits"]):
                    np.testing.assert_allclose(row["precision"]["replicate_scores"], saved["fit_scores"][:, j].mean(axis=0))
                self.assertEqual(saved["training_scores"].shape, (3, 4, 2))
            # Match archived raw inputs and targets to all twelve fitted maps.
            observed_sse = sum(np.load(Path(directory)/name)["squared_error_sum"] for name in report["evaluation_chunk_summaries"] if name.startswith("evaluation000"))
            expected_scores = 1-observed_sse/40/np.asarray(probe.kernel_reference_variances([2., 4.]))
            with np.load(Path(directory)/"scores.npz") as saved:
                np.testing.assert_allclose(expected_scores.reshape(3, 4, 2), saved["fit_scores"][:, :, 0])

    def test_one_shared_evaluation_pass_independent_of_number_of_N(self):
        count = []
        implementation = probe._features
        def track(state, values, hidden, **kwargs):
            if kwargs.get("collect_rates"):
                count.append(len(values))
            return implementation(state, values, hidden, **kwargs)
        with tempfile.TemporaryDirectory() as directory, patch.object(probe, "_features", side_effect=track):
            self.run_probe(directory)
        self.assertEqual(sum(count), 3*40)

    def test_interruption_resumes_identically_and_terminal_noop_does_no_forward(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            expected = self.run_probe(root/"full")
            job = AuditJob(root/"resume", {"test": "scaling"})
            original = job.commit
            def interrupt():
                original()
                progress = job.state.get("progress", {})
                if progress.get("mode") == "evaluation" and progress.get("cursor") == 14:
                    raise RuntimeError("simulated crash")
            job.commit = interrupt
            with self.assertRaisesRegex(RuntimeError, "simulated crash"):
                self.run_probe(root/"resume", job=job)
            restored = AuditJob(root/"resume", {"test": "scaling"}, resume=True)
            self.assertEqual(expected, self.run_probe(root/"resume", job=restored))
            terminal = AuditJob(root/"resume", {"test": "scaling"}, resume=True)
            with patch.object(probe, "_features", side_effect=AssertionError("replayed terminal")):
                self.assertEqual(expected, self.run_probe(root/"resume", job=terminal))

    def test_numerical_failure_is_terminal_but_IO_errors_propagate(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            with patch.object(probe, "_plain_features", side_effect=FloatingPointError("nonfinite")):
                result = self.run_probe(path/"numeric")
            self.assertEqual(result["status"], "numerical_failure")
            self.assertTrue((path/"numeric"/"terminal.json.gz").exists())
            job = AuditJob(path/"numeric", {"test": "scaling"}, resume=True)
            with patch.object(probe, "_plain_features", side_effect=AssertionError("retry")):
                self.assertEqual(result, self.run_probe(path/"numeric", job=job))
            with patch.object(probe, "_plain_features", side_effect=OSError("disk failure")), self.assertRaises(OSError):
                self.run_probe(path/"io")


if __name__ == "__main__":
    unittest.main()
