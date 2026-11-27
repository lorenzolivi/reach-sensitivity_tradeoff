"""Kernel-memory probe helpers, sham floors and the acquisition endpoint."""

import copy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from rstlib.core.rnn_reach import acquisition_contrast, exact_binomial_two_sided, horizon_geometric_midpoint, input_variance, kernel_horizon, kernel_reference_variances, kernel_targets, kernel_input_stream, zero_score_reference_se

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_rnn_response import tiny_campaign  # noqa: E402


class KernelProbeTests(unittest.TestCase):
    def test_stream_prefixes_and_independent_roles(self):
        history, short = kernel_input_stream(42, 0, 2, 90, 12)
        same_history, long = kernel_input_stream(42, 0, 2, 90, 27)
        np.testing.assert_array_equal(history, same_history)
        np.testing.assert_array_equal(short, long[:12])
        _, different_history = kernel_input_stream(42, 0, 2, 140, 12)
        np.testing.assert_array_equal(short, different_history)
        _, test = kernel_input_stream(42, 1, 2, 90, 12)
        self.assertFalse(np.array_equal(short, test))
        with self.assertRaises(ValueError):
            kernel_input_stream(42, -1, 1, 90, 12)


    def test_zero_baseline_precision_accounts_for_temporal_dependence(self):
        tau, n, count = 3, 17, 4
        nodes, weights = np.polynomial.hermite.hermgauss(128)
        u = np.tanh(np.sqrt(2)*nodes)
        v, fourth = [weights @ u**power / np.sqrt(np.pi) for power in (2,4)]
        r = np.exp(-2/tau)
        covariance = (2+(fourth/v**2-3)*(1-r)/(1+r))*r**np.abs(np.arange(n)[:,None]-np.arange(n))
        expected = np.sqrt(covariance.sum()/(n*n*count))
        self.assertAlmostEqual(zero_score_reference_se(tau,n,count),expected,places=12)
        reference = zero_score_reference_se(10000,100000,8)
        self.assertAlmostEqual(reference,.1541,delta=.001)
        self.assertLess(reference,.25)
        self.assertGreater(zero_score_reference_se(10000,100000,4),.1)

    def test_reference_variance_matches_long_stationary_simulation(self):
        rng = np.random.default_rng(0)
        u = np.tanh(rng.standard_normal(400000))
        taus = [3.0, 30.0]
        y = kernel_targets(u, taus)[20000:]
        for tau, reference in zip(taus, kernel_reference_variances(taus)):
            self.assertAlmostEqual(float(np.var(y[:, taus.index(tau)])), reference, delta=0.05 * reference)
        self.assertAlmostEqual(input_variance(), float(np.mean(u * u)), delta=0.01)

    def test_kernel_targets_are_causal_and_reject_bad_inputs(self):
        u = np.zeros(50)
        u[10] = 1.0
        y = kernel_targets(u, [4.0])[:, 0]
        self.assertTrue(np.all(y[:10] == 0))
        self.assertGreater(y[10], 0)
        self.assertTrue(np.all(np.diff(y[10:]) < 0))
        with self.assertRaises(ValueError):
            kernel_targets(u, [0.0])
        with self.assertRaises(ValueError):
            kernel_reference_variances([-1.0])

    def test_horizon_bracket_and_censoring(self):
        taus = [3, 10, 30, 100]
        self.assertEqual(kernel_horizon(taus, [0.9, 0.8, 0.4, 0.1], 0.5),
                         {"status": "interval", "lower": 10, "upper": 30, "nonmonotone": False})
        self.assertEqual(kernel_horizon(taus, [0.9, 0.4, 0.8, 0.1], 0.5)["nonmonotone"], True)
        self.assertEqual(kernel_horizon(taus, [0.9, 0.8, 0.7, 0.6], 0.5)["status"], "right_censored")
        self.assertEqual(kernel_horizon(taus, [0.1, 0.8, 0.7, 0.6], 0.5)["status"], "left_censored")
        self.assertEqual(kernel_horizon(taus, [0.9, float("nan"), 0.7, 0.6], 0.5)["status"], "unresolved")
        self.assertAlmostEqual(horizon_geometric_midpoint({"status": "interval", "lower": 10, "upper": 40}), 20.0)
        self.assertIsNone(horizon_geometric_midpoint({"status": "right_censored", "lower": 100, "upper": None}))
        with self.assertRaises(ValueError):
            kernel_horizon([10, 3], [0.5, 0.5], 0.5)


class AcquisitionEndpointTests(unittest.TestCase):
    def test_exact_binomial_and_discordant_contrast(self):
        self.assertAlmostEqual(exact_binomial_two_sided(6, 6), 2 / 64)
        self.assertEqual(exact_binomial_two_sided(3, 6), 1.0)
        pairs = [dict(rsb_event=True, fisher_event=False, rsb_time=8, fisher_time=12) for _ in range(5)]
        pairs.append(dict(rsb_event=None, fisher_event=False, rsb_time=None, fisher_time=12))
        result = acquisition_contrast(pairs)
        self.assertEqual((result["n_planned"], result["n_resolved"], result["rsb_only"]), (6, 5, 5))
        self.assertAlmostEqual(result["event_exact_two_sided_p"], 2 / 32)
        self.assertEqual(result["rsb_faster"], 5)
        tie = acquisition_contrast([dict(rsb_event=False, fisher_event=False, rsb_time=12, fisher_time=12)])
        self.assertIsNone(tie["event_exact_two_sided_p"])
        self.assertIsNone(tie["time_exact_two_sided_p"])


class CampaignIntegrationTests(unittest.TestCase):
    def test_chunked_rollout_and_matched_probe_do_not_mutate_the_learner(self):
        from rstlib.experiments import rnn_response as campaign, rnn_command as shared
        cfg = campaign.resolved_config(tiny_campaign())
        cfg.update(kernel_history_steps=400, kernel_chunk_steps=16, kernel_test_samples=32,
                   kernel_test_replicates=3)
        state = shared.new_state(cfg, "cpu", cfg["control_values"][0], 27)
        before = {k:v.detach().clone() for k,v in state["model"].state_dict().items()}
        optimizer_before = copy.deepcopy(state["optimizer"].state_dict())
        history, x = kernel_input_stream(27, 0, cfg["input_dim"], 400, 32)
        torch = shared._torch()
        rng_before = torch.get_rng_state().clone()
        actuator_rng = state["actuator"].generator.get_state().clone()
        warmup = 72
        with torch.no_grad():
            all_states = state["model"].hidden_states(torch.from_numpy(np.concatenate([history[-warmup:],x]))[None])
        chunked = np.concatenate(list(campaign._kernel_features(state, history, x, warmup, 11)))[:,:-1]
        np.testing.assert_allclose(chunked, all_states[0,warmup:].numpy(), atol=2e-7)
        with tempfile.TemporaryDirectory() as temp:
            prefix = Path(temp)/"probe"
            campaign.kernel_scan(state, cfg, prefix, warmup_times=2, train_samples=16, tag="short")
            campaign.kernel_scan(state, cfg, prefix, warmup_times=10, train_samples=32, tag="long")
            with np.load(Path(temp)/"probe_short.npz") as a, np.load(Path(temp)/"probe_long.npz") as b:
                np.testing.assert_array_equal(a["test_inputs"], b["test_inputs"])
                np.testing.assert_array_equal(a["targets"], b["targets"])
                np.testing.assert_array_equal(a["train_inputs"], b["train_inputs"][:16])
                np.testing.assert_array_equal(a["train_targets"], b["train_targets"][:16])
                np.testing.assert_allclose(a["zero_scores"], 1-np.mean(a["targets"]**2,axis=1)/a["reference_variances"])
                np.testing.assert_allclose(a["training_mean_scores"], 1-np.mean((a["targets"]-a["train_targets"].mean(axis=0))**2,axis=1)/a["reference_variances"])
        for k,v in state["model"].state_dict().items():
            self.assertTrue(torch.equal(v,before[k]))
        self.assertEqual(state["step"], 0)
        self.assertEqual(optimizer_before, state["optimizer"].state_dict())
        self.assertTrue(torch.equal(rng_before,torch.get_rng_state()))
        self.assertTrue(torch.equal(actuator_rng,state["actuator"].generator.get_state()))

    def test_sham_and_kernel_artifacts_are_produced_and_reported(self):
        from rstlib.experiments import rnn_response as campaign
        from rstlib.analysis import plot_rnn_response as analysis

        def selected(candidates, cfg):
            return dict(status="injected_test_selection", fisher=candidates[3], rsb=candidates[0],
                        candidates=candidates, selection_certified=False)
        config = tiny_campaign()
        config["rnn_arm"].update(measurement_tau_min=0.1, measurement_tau_max=1e8, family_ks_tolerance=.99,
                                 max_lambda_central_ratio=1e9, max_boundary_hit_fraction=.99, command_block_steps=8)
        with tempfile.TemporaryDirectory() as temp, patch.object(campaign, "select_strategies", side_effect=selected):
            p = Path(temp)
            result = campaign.run(config, p)
            cfg = campaign.resolved_config(config)
            branches_validation = 3 + 1
            self.assertEqual(cfg["budget"]["by_stage"]["heldout_passive"],
                             2 * cfg["evaluation_seeds"] * branches_validation * max(cfg["response_times"]))
            self.assertEqual(result["n_sham_rows"], 2 * cfg["evaluation_seeds"] * len(cfg["response_times"]))
            floors = analysis.rows(p / "divergence_floors.csv")
            self.assertEqual(len(floors), result["n_sham_rows"])
            self.assertTrue(all(r["divergence_floor"] >= 0 for r in floors if r["valid"]))
            kernels = analysis.rows(p / "kernel_curves.csv")
            planned = len(cfg["control_values"]) * (cfg["selection_seeds"] + cfg["evaluation_seeds"]) * len(cfg["kernel_taus"])
            self.assertEqual(len(kernels), planned)
            self.assertTrue(all(np.isfinite(r["score"]) for r in kernels))
            origins = analysis.rows(p / "validation_origins.csv")
            self.assertTrue(all(r["kernel_horizon_status"] in ("interval", "right_censored", "left_censored", "unresolved")
                                for r in origins))
            # Sham branches never enter the signed response records.
            responses = analysis.rows(p / "validation_responses.csv")
            self.assertTrue(all(r["direction"] in (-1, 0, 1) for r in responses))
            analysis.plot(p, p, dpi=40)
            report = (p / "rnn_report.md").read_text()
            for section in ("Acquisition and Sustained Holding", "Forecast and Budget", "Secondary Outcomes"):
                self.assertIn(section, report)
            summary = analysis.analyze(p)
            self.assertEqual(summary["primary"]["n_planned"], cfg["evaluation_seeds"])


if __name__ == "__main__":
    unittest.main()


