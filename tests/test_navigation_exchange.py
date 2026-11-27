"""Pooled nested-budget algebra, raw evidence, crash recovery and scope."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from rstlib.core import navigation_storage as storage
from rstlib.experiments import navigation_exchange_probe as probe
from rstlib.experiments import rnn_navigation_exchange as runner
from rstlib.experiments import rnn_navigation as nav
from rstlib.analysis import navigation_exchange as analysis
from rstlib.experiments.navigation_audit_io import AuditJob
from tests.test_navigation_readout_comparison import state
from rstlib.profiles import load_profile


def recipe():
    return dict(contract=probe.CONTRACT, rng_namespace=probe.RNG_NAMESPACE, input_dim=1,
        samples_per_block=[8, 16], fitting_blocks=3, ridge=.0001, intercept_penalized=False,
        taus=[2., 4., 8.], threshold=.5, alpha=.05, primary_tau=4., test_replicates=3,
        test_samples=24, warmup_steps=8, history_steps=40, chunk_steps=7)


def config():
    return dict(input_dim=1, hidden_size=4, tau_min=1., tau_max=1000., minimum_active_units=3,
        beta_resolution_floor=.001, beta_fit_upper=10., family_ks_tolerance=.5,
        population_estimand="all_neurons")


class ExchangeRuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = nav.shared._torch().get_num_threads()
        nav.shared._torch().set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        nav.shared._torch().set_num_threads(cls.threads)

    def measure(self, directory, job=None, seed=123):
        return probe.run_probe(state(), recipe(), seed, config(), job or AuditJob(directory, {"test": 1}))

    def direct_stream(self, role, stream):
        r = recipe()
        history = probe.stream_rng(r, 123, role, stream, 0).standard_normal((40, 1)).astype(np.float32)
        count = 16 if role == "fit" else 24
        inputs = probe.stream_rng(r, 123, role, stream, 1).standard_normal((count, 1)).astype(np.float32)
        _, carry = probe._targets(history, r["taus"], np.zeros(3))
        y, _ = probe._targets(inputs, r["taus"], carry)
        s = state()
        _, hidden = probe.plain_features(s, history[-8:], None, keep=False)
        x, _, rates = probe.measured_features(s, inputs, hidden, collect_rates=True)
        return x, y, rates

    def test_nested_pooled_fits_against_direct_rows_and_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            count = []
            original = probe.measured_features
            def measured(*args, **kwargs):
                count.append(len(args[1]))
                return original(*args, **kwargs)
            with patch.object(probe, "measured_features", side_effect=measured):
                result = self.measure(root)
            self.assertEqual(result["status"], "complete")
            self.assertEqual(sum(count), 3*24)  # Evaluation forwards are not repeated for each N.
            self.assertEqual(result["model_sha256_before"], result["model_sha256_after"])
            self.assertEqual(result["recipe"]["total_fitting_samples"], [24, 48])
            blocks = [self.direct_stream("fit", j) for j in range(3)]
            with np.load(root/"pooled_readouts.npz") as z:
                weights = z["weights"]
                for j, n in enumerate((8, 16)):
                    x = np.concatenate([b[0][:n] for b in blocks])
                    y = np.concatenate([b[1][:n] for b in blocks])
                    penalty = np.eye(5)*(3*n)*.0001
                    penalty[-1, -1] = 0
                    expected = np.linalg.solve(x.T@x+penalty, x.T@y)
                    np.testing.assert_allclose(weights[j], expected, atol=1e-10)
            variance = probe.kernel_reference_variances(recipe()["taus"])
            for stream in range(3):
                x, y, rates = self.direct_stream("test", stream)
                for j, w in enumerate(weights):
                    score = 1-((x@w-y)**2).mean(0)/variance
                    np.testing.assert_allclose(score, result["evaluations"][stream]["scores"][j], atol=1e-11)
                np.testing.assert_allclose(rates, result["evaluations"][stream]["rate_sum"], rtol=1e-14)
                chunks = [name for name in result["evaluation_chunks"] if name.startswith(f"test{stream:03d}_")]
                sums = []
                for name in chunks:
                    with np.load(root/name) as z:
                        sums.append(z["squared_error_sum"])
                        self.assertFalse({"features", "predictions", "inputs", "targets"} & set(z.files))
                np.testing.assert_allclose(1-sum(sums)/24/variance, result["evaluations"][stream]["scores"])
            with np.load(root/"matched_spectrum.npz") as z:
                np.testing.assert_allclose(z["tau_by_stream"], 24/z["rate_sums"])
            self.assertEqual(len(result["fit_statistics"]), 6)

    def test_committed_fit_test_recovery_terminal_resume_and_model_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            expected = self.measure(root/"expected")
            for role in ("fit", "test"):
                directory = root/role
                job = AuditJob(directory, {"test": 1})
                commit = job.commit
                def interrupt():
                    commit()
                    p = job.state.get("progress", {})
                    if p.get("role") == role and p.get("phase") == "score" and p.get("cursor") == 7:
                        raise InterruptedError("power loss after committed chunk")
                job.commit = interrupt
                with self.assertRaises(InterruptedError):
                    self.measure(directory, job)
                actual = self.measure(directory, AuditJob(directory, {"test": 1}, resume=True))
                self.assertEqual(actual, expected)
                with patch.object(probe, "plain_features", side_effect=AssertionError("terminal forward")):
                    self.assertEqual(self.measure(directory, AuditJob(directory, {"test": 1}, resume=True)), expected)
                with self.assertRaises(storage.IdentityMismatch):
                    self.measure(directory, AuditJob(directory, {"test": 1}, resume=True), seed=124)

    def test_failure_is_terminal_and_raw_corruption_is_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(probe, "plain_features", side_effect=FloatingPointError("bad carry")):
                result = self.measure(tmp)
            self.assertEqual(result["status"], "numerical_failure")
            with patch.object(probe, "plain_features", side_effect=AssertionError("retry")):
                self.assertEqual(self.measure(tmp, AuditJob(tmp, {"test": 1}, resume=True)), result)
            (Path(tmp)/"numerical_failure.npz").write_bytes(b"tampered")
            with self.assertRaises(storage.CheckpointIntegrityError):
                AuditJob(tmp, {"test": 1}, resume=True)

    def test_campaign_receipts_resume_without_forward_and_saved_analysis(self):
        cfg = nav.resolved_config(load_profile("smoke"))
        cfg["shared"].update(config(), kernel_taus=[2., 4., 8., 12.], kernel_train_samples=16,
            kernel_history_steps=40, kernel_warmup_times=1., task_design=dict(burnin_input_steps=4))
        rows = [dict(candidate_id=c, seed=s, kappa_act=.005, eta_G=.003,
            origin_model_sha256=nav.model_fingerprint(state()["model"]))
            for c in ("a", "b") for s in (123, 124)]
        overrides = dict(candidate_ids=["a", "b"], seed_count=2, samples_per_block=[8, 16],
            test_samples=24, test_replicates=3, chunk_steps=7)
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(runner, "verify_parent", return_value=(cfg, {"stage": "development"}, rows, {})), \
             patch.object(runner, "origin_payload", return_value=({}, {})), \
             patch.object(runner, "restore_model", side_effect=lambda *args: state()["model"]):
            parent, out = Path(tmp)/"parent", Path(tmp)/"out"
            storage.atomic_write_json_gz(parent/"network_manifest.json.gz", {"test": "parent"})
            original = (parent/"network_manifest.json.gz").read_bytes()
            result = runner.run(parent, out, "smoke", overrides=overrides)
            self.assertEqual(result["status_counts"], {"complete": 4})
            self.assertEqual(result["optimizer_updates"], 0)
            with patch.object(runner, "restore_model", side_effect=AssertionError("terminal model restoration")):
                resumed = runner.run(parent, out, "smoke", overrides=overrides, resume=True)
            self.assertEqual(resumed["results_sha256"], result["results_sha256"])
            report = analysis.analyze_exchange(out)
            self.assertTrue(all(isinstance(path, Path) for path in report))
            scientific = storage.read_json(report[0])
            self.assertEqual(scientific["planned_origins"],4)
            self.assertEqual(len(scientific["sample_budget_slopes"]), 4)
            self.assertEqual(len(scientific["paired_exchange_intervals"]), 4)
            self.assertEqual(len(scientific["scores"]), 4*2*6)
            self.assertEqual((parent/"network_manifest.json.gz").read_bytes(), original)


class ExchangePlanAnalysisTests(unittest.TestCase):
    def test_selection_and_fixed_recipe_have_no_outcome_filter(self):
        cfg = nav.resolved_config(load_profile("full"))["shared"]
        settings = runner.settings("full", cfg)
        self.assertEqual(settings["readout"]["total_fitting_samples"], [12288, 24576, 49152, 98304])
        rows = [dict(candidate_id=c, seed=s, kappa_act=.005, eta_G=.003,
            origin_model_sha256=None, family_adequate=False) for c in settings["selection"]["candidate_ids"]
            for s in range(10)]
        selected = runner.selected_records(rows, settings)
        self.assertEqual(len(selected), 9)
        self.assertEqual({r["seed"] for r in selected}, {0, 5, 9})
        self.assertTrue(all(r["origin_model_sha256"] is None for r in selected))
        for key in ("ridge", "taus", "history_steps", "rng_namespace", "threshold"):
            with self.assertRaises(ValueError):
                runner.settings("full", cfg, {key: 1})
        self.assertEqual(runner.forward_budget(settings["readout"], 9)["total_forward_steps"], 9*2801604)

    def test_plan_only_is_read_only_and_does_not_load_torch(self):
        cfg = nav.resolved_config(load_profile("smoke"))
        ids = runner.settings("smoke", cfg["shared"])["selection"]["candidate_ids"]
        rows = [dict(candidate_id=c, seed=s, kappa_act=.005, eta_G=.003) for c in ids for s in (1, 2, 3)]
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(runner, "verify_parent", return_value=(cfg, {"stage": "development"}, rows, {})), \
             patch.object(runner.nav.shared, "_torch", side_effect=AssertionError("torch in plan")):
            out = Path(tmp)/"out"
            plan = runner.run(Path(tmp)/"parent", out, "smoke", plan_only=True)
            self.assertFalse(out.exists())
            self.assertEqual(len(plan["planned_origins"]), 9)
            self.assertEqual(plan["budget"]["optimizer_updates"], 0)

    def test_exchange_uses_log_log_h_and_preserves_censoring(self):
        actual = analysis.exchange_interval(dict(lower=100, upper=100), dict(lower=10000, upper=10000), 4., 1.)
        self.assertAlmostEqual(actual["lower"], -.5)
        self.assertAlmostEqual(actual["upper"], -.5)
        censored = analysis.exchange_interval(dict(lower=100, upper=None), dict(lower=10000, upper=None), 4., 1.)
        self.assertEqual(censored["status"], "open")
        self.assertIsNone(censored["lower"])
        self.assertIsNone(censored["upper"])
        self.assertEqual(analysis.exchange_interval({}, {}, 1., 1.)["status"], "unresolved_equal_stability")

    def test_missing_pair_prevents_closed_seed_summary(self):
        summary = analysis._bootstrap_mean_intervals([dict(lower=-.6, upper=-.4), dict(lower=None, upper=None)])
        self.assertEqual(summary["planned_pairs"], 2)
        self.assertEqual(summary["unknown_pairs"], 1)
        self.assertIsNone(summary["mean_interval"])

    def test_manifest_checked_saved_analysis_and_no_torch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            planned = [dict(candidate_id=c, seed=s) for c in ("a", "b") for s in (1, 2, 3)]
            plan = dict(contract=probe.CONTRACT, planned_origins=planned,
                spectral_support=dict(tau_min=1, tau_max=1000),
                settings=dict(selection=dict(candidate_ids=["a", "b"]),
                    readout=dict(total_fitting_samples=[24, 48])))
            results = [dict(row, status="unavailable_parent_origin", elapsed_seconds=0.) for row in planned]
            identity = {"plan": plan}
            for row in results:
                terminal = {k: v for k, v in row.items() if k != "candidate_id"}
                elapsed = terminal.pop("elapsed_seconds")
                state = dict(result=terminal, _elapsed_seconds=elapsed, _artifacts={})
                job_identity = dict(exchange=identity, candidate_id=row["candidate_id"], seed=row["seed"], model_sha256=None)
                storage.atomic_write_json_gz(root/"measurements"/f"{row['candidate_id']}_s{row['seed']}"/"terminal.json.gz",
                    dict(identity_sha256=nav._digest(job_identity), state=state, state_sha256=nav._digest(state)))
            summary = dict(status="complete", results_sha256=nav._digest(results),
                plan_sha256=nav._digest(plan), identity_sha256=nav._digest(identity))
            for name, value in (("results", results), ("plan", plan), ("exchange_identity", identity), ("summary", summary)):
                storage.atomic_write_json_gz(root/f"{name}.json.gz", value)
            with patch.object(nav.shared, "_torch", side_effect=AssertionError("analysis torch")):
                reported = analysis.analyze_exchange(root)
            self.assertTrue(all(isinstance(path,Path) for path in reported))
            self.assertEqual(storage.read_json(reported[0])["planned_origins"],6)
            self.assertTrue((root/"exp3_exchange_calibration.png").is_file())
            storage.atomic_write_json_gz(root/"results.json.gz", results[:-1])
            with self.assertRaises(storage.CheckpointIntegrityError):
                analysis.analyze_exchange(root)


if __name__ == "__main__":
    unittest.main()
