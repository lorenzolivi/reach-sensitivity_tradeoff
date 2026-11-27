"""The Exp2 mean-of-fits endpoint, shared-forward budget and checkpoint replay."""
import copy
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from rstlib.experiments import rnn_navigation as runtime
from rstlib.profiles import load_profile


class TripleFitRuntimeTests(unittest.TestCase):
    def test_exp2_default_budget_does_not_change_exp1(self):
        full = load_profile("full")
        full["navigation"]["stage"] = "development"
        cfg = runtime.resolved_config(full)
        self.assertEqual(cfg["shared"]["kernel_train_samples"], 16384)
        self.assertEqual(cfg["shared"]["kernel_fit_replicates"], 3)
        self.assertEqual(cfg["shared"]["kernel_fit_stream_ids"], [0, 1001, 1002])
        budget = cfg["budget"]["forward_only_per_network"]
        self.assertEqual(budget["kernel_input_steps"], 2752452)
        self.assertEqual(budget["kernel_total_fitting_samples"], 49152)
        self.assertEqual(budget["kernel_evaluation_forward_passes"], 8)
        exp1 = runtime.response.resolved_config(load_profile("full"))
        self.assertEqual(exp1["kernel_train_samples"], 4096)
        self.assertNotIn("kernel_fit_replicates", exp1)
        self.assertEqual(cfg["budget"]["by_stage"]["development"], 1231440)

    def setup_toy(self):
        torch = runtime.shared._torch()

        class FrozenToy:
            def state_dict(self):
                return {}

            def hidden_states(self, values, initial_state=None, return_state=False):
                hidden = torch.zeros((1, 2)) if initial_state is None else initial_state
                rows = []
                for index in range(values.shape[1]):
                    current = values[:, index, :1]
                    hidden = .4 * hidden + torch.cat((current, torch.tanh(current)), dim=1)
                    rows.append(hidden)
                states = torch.stack(rows, dim=1)
                return (states, hidden) if return_state else states

        source = load_profile("smoke")
        source["navigation"] = dict(stage="development", development_seeds=3,
            response_updates=32, lyapunov_enabled=False, capture_persistence_checkpoints=False)
        cfg = runtime.resolved_config(source)
        base = {**cfg["shared"], "kernel_taus": [2, 3], "kernel_warmup_times": 1,
            "kernel_history_steps": 8, "kernel_train_samples": 7, "kernel_test_samples": 9,
            "kernel_test_replicates": 2, "kernel_chunk_steps": 2, "kernel_ridge": .01,
            "task_design": {**cfg["shared"]["task_design"], "burnin_input_steps": 1}}
        cfg["shared"] = base
        cfg["navigation"]["checkpoint_interval_forward_chunks"] = 1
        state = dict(seed=123, device="cpu", model=FrozenToy())
        initial = dict(networks=[dict(seed=123, kappa_act=.0025)], active=dict(network_index=0, phase="kernel"),
            elapsed_wall_seconds=0., kernel_forward_steps=0, timings={"kernel_seconds": 0.})
        return cfg, base, state, initial

    def test_mean_scores_is_not_ensemble_and_test_forward_passes_are_shared(self):
        cfg, base, state, initial = self.setup_toy()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            budget = runtime.shared.Budget({"budget": {"maximum_optimizer_updates": 0}})
            journal = runtime._Journal(root, cfg, budget, "cpu", {"contract": "triple"}, initial)
            scores, _, details = runtime.resumable_kernel_scan(state, base, root / "actual", journal)
            with np.load(root / "actual_kernel.npz", allow_pickle=False) as saved:
                predictions, targets, variances = saved["predictions"], saved["targets"], saved["reference_variances"]
                independent = 1 - ((predictions - targets[None]) ** 2).mean(axis=2) / variances
                np.testing.assert_allclose(saved["fit_scores"], independent, rtol=0, atol=0)
                np.testing.assert_allclose(scores, independent.mean(axis=0).mean(axis=0), rtol=0, atol=0)
                ensemble_scores = 1 - ((predictions.mean(axis=0) - targets) ** 2).mean(axis=1) / variances
                self.assertGreater(float(np.max(ensemble_scores.mean(axis=0) - scores)), .001)
                self.assertEqual(saved["readout_weights"].shape, (3, 3, 2))
                self.assertEqual(int(saved["total_fitting_samples"]), 21)
                np.testing.assert_array_equal(saved["fit_stream_ids"], [0, 1001, 1002])
                for index in range(2):
                    _, expected_inputs = runtime.response.kernel_input_stream(123, index + 1,
                        base["input_dim"], 8, 9)
                    np.testing.assert_array_equal(saved["test_inputs"][index], expected_inputs)
            self.assertEqual(journal.data["kernel_forward_steps"], 5 * 4 + 3 * 7 + 2 * 9)
            self.assertEqual(budget.completed, 0)
            self.assertEqual(details["precision"]["n_fits"], 3)
            self.assertEqual(details["precision"]["n_test_streams"], 2)

    def test_resume_during_second_fit_and_shared_test_matches_uninterrupted(self):
        for crash_stream in (1, 4):
            with self.subTest(crash_stream=crash_stream), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                cfg, base, state, initial = self.setup_toy()
                budget = runtime.shared.Budget({"budget": {"maximum_optimizer_updates": 0}})
                expected_journal = runtime._Journal(root / "reference", cfg, budget, "cpu", {"contract": "triple"}, copy.deepcopy(initial))
                expected = runtime.resumable_kernel_scan(state, base, root / "expected", expected_journal)
                journal = runtime._Journal(root / "restart", cfg, budget, "cpu", {"contract": "triple"}, initial)
                original_commit = journal.commit
                def crash_commit():
                    original_commit()
                    work = journal.active["kernel"]
                    if work["stream"] == crash_stream and work["part"] == "scored" and work["offset"] == 2:
                        raise RuntimeError("simulated forward crash")
                journal.commit = crash_commit
                with self.assertRaisesRegex(RuntimeError, "forward crash"):
                    runtime.resumable_kernel_scan(state, base, root / "actual", journal)
                cfg["navigation"]["resume"] = True
                restored = runtime._Journal(root / "restart", cfg, budget, "cpu", {"contract": "triple"}, {})
                actual = runtime.resumable_kernel_scan(state, base, root / "actual", restored)
                np.testing.assert_array_equal(actual[0], expected[0])
                np.testing.assert_array_equal(actual[2]["fit_scores"], expected[2]["fit_scores"])
                self.assertEqual(restored.data["kernel_forward_steps"], 59)
                with np.load(root / "actual_kernel.npz") as a, np.load(root / "expected_kernel.npz") as b:
                    for name in a.files:
                        np.testing.assert_array_equal(a[name], b[name], err_msg=name)

    def test_numerical_receipt_prevents_retry_after_rolling_checkpoint_fallback(self):
        cfg, base, state, initial = self.setup_toy()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            budget = runtime.shared.Budget({"budget": {"maximum_optimizer_updates": 0}})
            journal = runtime._Journal(root, cfg, budget, "cpu", {"contract": "triple"}, initial)
            with patch.object(np.linalg, "solve", side_effect=np.linalg.LinAlgError("singular test solve")):
                result = runtime.resumable_kernel_scan(state, base, root / "actual", journal)
            self.assertTrue(np.isnan(result[0]).all())
            self.assertEqual(result[1]["status"], "unresolved")
            self.assertIn("kernel_numerical_failure", result[2])
            receipt = root / "actual_kernel_failure.json.gz"
            self.assertTrue(receipt.exists())
            cfg["navigation"]["resume"] = True
            restored = runtime._Journal(root, cfg, budget, "cpu", {"contract": "triple"}, {})
            with patch.object(runtime, "_resumable_kernel_scan_impl", side_effect=AssertionError("retried terminal probe")):
                again = runtime.resumable_kernel_scan(state, base, root / "actual", restored)
            self.assertEqual(result[2], again[2])
            changed = dict(base, kernel_ridge=.02)
            with self.assertRaisesRegex(runtime.storage.CheckpointIntegrityError, "identity or digest"):
                runtime.resumable_kernel_scan(state, changed, root / "actual", restored)

    def test_io_and_configuration_errors_are_not_numerical_receipts(self):
        cfg, base, state, initial = self.setup_toy()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            journal = SimpleNamespace(active=initial["active"])
            for error in (OSError("disk error"), ValueError("configuration error"), KeyboardInterrupt()):
                with self.subTest(error=type(error).__name__), \
                     patch.object(runtime, "_resumable_kernel_scan_impl", side_effect=error), \
                     self.assertRaises(type(error)):
                    runtime.resumable_kernel_scan(state, base, root / "actual", journal)
                self.assertFalse((root / "actual_kernel_failure.json.gz").exists())

    def test_unavailable_kernel_keeps_origin_and_continues_responses(self):
        source = load_profile("smoke")
        source["navigation"].update(stage="pilot", capture_persistence_checkpoints=False,
            lyapunov_enabled=False, save_origin_checkpoints=False,
            kappa_values=[.00125, .0025, .005], eta_values=[.003, .009, .027])
        fixed = dict(beta_hat=.4, fitted_fisher_information=3., fisher_information=99.,
            empirical_tilt_information=99., valid=True, optimizer_state_complete=True,
            transport_cap_violation_fraction=0., family_adequate=True, model_sha256="same-origin",
            transport_boundary_fraction=0., transport_ceiling_fraction=0., family_ks=.1)
        def origin(local, device, eta, seed, budget, prefix, journal):
            journal.state = dict(model=object(), seed=seed, step=80)
            journal.active["original"] = dict(beta_hat=.4, task_score=.95,
                reach_task_score=.9, within_window_ks=.01, between_window_ks=.01)
            return journal.state, journal.active["original"]
        response_calls = []
        def probes(initial, record, local, nav, budget, prefix, progress, journal):
            response_calls.append(record["candidate_id"])
            for branch, beta in (("center", .4), ("kappa_minus", .38), ("kappa_plus", .42),
                                 ("eta_minus", .42), ("eta_plus", .38)):
                progress.append(dict(candidate_id=record["candidate_id"], seed=record["seed"], branch=branch,
                    status="complete", numerical_resolved=True, beta=beta, task_score=.95,
                    long_task_score=.95, within_window_stationary=True))
        def kernel(state, local, prefix, journal):
            return np.full(len(local["kernel_taus"]), np.nan), dict(status="unresolved", lower=None, upper=None), dict(
                kernel_numerical_failure=dict(reason="nonfinite test scores"),
                failure_receipt=str(prefix.with_name(prefix.name + "_kernel_failure.json.gz")))
        fake_torch = SimpleNamespace(set_num_threads=lambda _: None, __version__="mock")
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(runtime.shared, "_torch", return_value=fake_torch), \
                 patch.object(runtime.shared, "_select_device", return_value="mock"), \
                 patch.object(runtime, "source_hashes", return_value={"test": "fixed"}), \
                 patch.object(runtime, "_check_no_seed_reuse"), \
                 patch.object(runtime, "_pack_state", side_effect=copy.deepcopy), \
                 patch.object(runtime, "_restore_state", side_effect=lambda payload, *_: copy.deepcopy(payload)), \
                 patch.object(runtime, "_rng_state", return_value={}), \
                 patch.object(runtime, "_restore_rng"), \
                 patch.object(runtime, "resumable_origin", side_effect=origin), \
                 patch.object(runtime, "frozen_spectrum", return_value=(fixed, {})), \
                 patch.object(runtime, "model_fingerprint", return_value="same-origin"), \
                 patch.object(runtime, "resumable_kernel_scan", side_effect=kernel), \
                 patch.object(runtime, "response_branches", side_effect=probes):
                summary = runtime.run(source, directory)
                source["navigation"]["resume"] = True
                repeated = runtime.run(source, directory)
            records = runtime._read(Path(directory) / "bank_records.json")
            self.assertEqual(len(response_calls), 9)
            self.assertEqual(summary["completed_networks"], 9)
            self.assertEqual(summary["numerical_failures"], 0)
            self.assertEqual(summary["kernel_numerical_failures"], 9)
            self.assertEqual(repeated["kernel_numerical_failures"], 9)
            for record in records:
                self.assertEqual(record["information"], 3.)
                self.assertEqual(record["origin_task_score"], .95)
                self.assertTrue(record["origin_numerical_resolved"])
                self.assertEqual(record["kernel_measurement_status"], "numerical_failure")
                self.assertFalse(record["kernel_numerical_resolved"])
                self.assertIsNotNone(record["gain_eta"])
                self.assertEqual(record["horizon"]["status"], "unresolved")


if __name__ == "__main__":
    unittest.main()
