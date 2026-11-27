"""Adaptive workflow mechanics; tiny and injected fixtures are not evidence."""

import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

from rstlib.core.rnn_response import (
    action, command_target, horizon_bounds,
    predict_outward, probability_interval, relaxation_fit, requirement_outcome,
)
from rstlib.core.rnn_command import fitted_law, window_law
from rstlib.experiments import rnn_command as shared, rnn_response as campaign
from test_rnn_command import tiny_config


def tiny_campaign():
    config = tiny_config()
    config["rnn_arm"].update(device="cpu", hidden_size=16, response_times=[4, 8, 12, 16],
                              command_block_steps=4, blocks_per_phase=2,
                              reach_lags=[1, 2, 4], reach_train_samples=32, reach_test_samples=32,
                              response_evaluation_seeds=3, bootstrap=20)
    config["rnn_arm"].update(command_hold_blocks=3, network_seed_stride=100000,
                              prediction_margin_blocks=1,
                              scientific_interpretation="offline_joint_review")
    return config


class ResponseCoreTests(unittest.TestCase):
    def setUp(self):
        self.cfg = campaign.resolved_config(tiny_campaign())

    def test_budget_counts_cumulative_not_independent_duration_restarts(self):
        c = self.cfg
        self.assertEqual(c["budget"]["by_stage"]["response_training"],
                         4*2*(2+2+8+3*16))
        self.assertEqual(c["evaluation_seeds"], 3)

    def test_target_is_seed_relative(self):
        a, b = command_target(.2, self.cfg), command_target(.4, self.cfg)
        self.assertNotEqual(a, b)

    def test_controller_sign_bounds_budget_and_no_gain_gate(self):
        z = np.log(.009)
        self.assertLess(action(.2, .4, z, 0, self.cfg), 0)
        self.assertGreater(action(.5, .2, z, 0, self.cfg), 0)
        self.assertEqual(action(.2, .4, z, self.cfg["energy_budget"], self.cfg), 0)
        self.assertEqual(action(.2, float("nan"), z, 0, self.cfg), 0)
        self.assertEqual(action(.2, .4, z, 0, self.cfg, False), 0)

    def test_relaxation_identification_can_fail_without_claiming_slowing(self):
        t = np.array([20, 40, 80, 160, 320])
        result = relaxation_fit(t, -.2*(1-np.exp(-t/40)))
        self.assertEqual(result["status"], "model_resolved")
        self.assertAlmostEqual(result["relaxation_time"], 40, delta=2)
        result = relaxation_fit(t, -.2*(1-np.exp(-t/4000)))
        self.assertEqual(result["status"], "unresolved")
        self.assertIsNone(result["relaxation_time"])
        self.assertEqual(relaxation_fit(t, np.zeros(5))["status"], "unresolved")

    def test_prediction_does_not_extrapolate_and_wrong_model_can_lose(self):
        c = {**self.cfg, "blocks_per_phase": 8}
        rows = predict_outward(.2, .4, .009, [4, 8], [-.2, -.3], [0, 0], c)
        self.assertEqual(len(rows), 2)
        off = predict_outward(.2, .4, .009, [4, 8], [-.2, -.3], [0, 0], c, False)
        self.assertTrue(all(r["beta"] == .2 for r in off))


    def test_censored_horizons_are_not_infeasible(self):
        b = horizon_bounds([1,4,16], [.9,.8,.7], .5)
        self.assertEqual(b["status"], "right_censored")
        r = dict(valid=True, task_score=.9, fitted_fisher_information=2,
                 horizon_lower=b["lower"], horizon_upper=b["upper"])
        req = dict(minimum_task_score=.5, minimum_stability=.3, minimum_horizon=32)
        self.assertIsNone(requirement_outcome(r, req))
        req["minimum_horizon"] = 4
        self.assertTrue(requirement_outcome(r, req))
        self.assertTrue(horizon_bounds([1,4,16], [.8,.2,.9], .5)["nonmonotone"])

    def test_probability_uncertainty_keeps_unknowns_in_denominator(self):
        self.assertEqual(probability_interval(0, 6, 6, .95), [0,1])
        lo, hi = probability_interval(6, 0, 6, .95)
        self.assertAlmostEqual(lo, .025**(1/6))
        self.assertEqual(hi, 1)

    def test_invalid_clocks_and_legacy_reuse_are_rejected(self):
        config = tiny_campaign()
        config["rnn_arm"]["response_times"] = [1,2,3,4]
        with self.assertRaises(ValueError): campaign.resolved_config(config)
        config = tiny_campaign()
        config["rnn_arm"]["adaptive_readouts"] = True
        with self.assertRaises(ValueError): shared.resolved_config(config)

    def test_family_misspecification_does_not_hide_numerical_resolution(self):
        row = fitted_law(np.full(64, np.exp(2)), self.cfg)
        self.assertTrue(row["numerical_resolved"])
        self.assertGreater(row["family_ks"], self.cfg["family_ks_tolerance"])
        self.assertFalse(row["family_adequate"])
        self.assertFalse(row["estimator_resolved"])
        self.assertEqual(row["failure"], "canonical_section_unresolved")
        self.assertEqual(row["numerical_failure"], "")

    def test_support_nonfinite_and_beta_bounds_still_block_resolution(self):
        valid = np.full(64, np.exp(2))
        for samples in (valid[:2], np.r_[valid, 0], np.r_[valid, np.nan],
                        np.r_[valid, np.inf], np.r_[valid, self.cfg["tau_max"]],
                        np.full(64, self.cfg["tau_max"]*.99), np.full(64, 1.00001)):
            with self.subTest(samples=samples[:2]):
                row = fitted_law(samples, self.cfg)
                self.assertFalse(row["numerical_resolved"])
                self.assertTrue(row["numerical_failure"])
                self.assertFalse(row["estimator_resolved"])
                self.assertIsNone(row["family_adequate"])

    def test_distinct_tail_units_still_block_numerical_resolution(self):
        cfg = {**self.cfg, "measurement_estimand": "active_tail_interval"}
        tau = np.tile(np.r_[np.full(4,np.exp(2)),np.ones(12)],(20,1))
        mask = np.ones(16,bool)
        row,_ = window_law(tau,np.ones(16),np.ones(16),mask,mask,cfg)
        self.assertEqual(row["numerical_failure"], "insufficient_distinct_tail_units")
        self.assertFalse(row["numerical_resolved"])
        self.assertFalse(row["estimator_resolved"])


class ResponseExecutionTests(unittest.TestCase):
    def test_both_heads_train_and_clones_preserve_optimizer_rng(self):
        cfg = campaign.resolved_config(tiny_campaign())
        torch = shared._torch()
        torch.set_num_threads(1)
        state = shared.new_state(cfg, "cpu", .009, cfg["seed"])
        original = {k:v.clone() for k,v in state["model"].state_dict().items() if "readout" in k}
        budget = shared.Budget(cfg)
        shared.train(state, 2, cfg, budget)
        self.assertTrue(all(not torch.equal(v,state["model"].state_dict()[k]) for k,v in original.items()))
        a, b = shared.clone_state(state, cfg), shared.clone_state(state, cfg)
        shared.train(a, 2, cfg, budget)
        shared.train(b, 2, cfg, budget)
        self.assertTrue(all(torch.equal(v,b["model"].state_dict()[k]) for k,v in a["model"].state_dict().items()))
        self.assertTrue(torch.equal(a["actuator"].generator.get_state(), b["actuator"].generator.get_state()))

    def test_drift_is_reported_not_used_as_response_validity(self):
        cfg = campaign.resolved_config(tiny_campaign())
        row = dict(within_window_ks=.8, estimator_resolved=False, numerical_resolved=True,
                   family_ks=.4, family_adequate=False, optimizer_state_complete=True, optimizer_amplitudes_resolved=True,
                   population_size=16, lambda_central_ratio=1, boundary_hit_fraction=0, valid=False)
        arrays = dict(tau_all=np.ones((4,16))*20, mask_active=np.ones(16,bool), mask_population=np.ones(16,bool))
        with patch.object(shared,"measure",return_value=(row,arrays)):
            measured,_ = campaign.observe(None,cfg,None,None)
        self.assertTrue(measured["valid"])
        self.assertFalse(measured["stationarity_screen_passed"])
        self.assertFalse(measured["family_adequate"])
        for field,value in (("numerical_resolved",False),("optimizer_state_complete",False),
                            ("population_size",1),("optimizer_amplitudes_resolved",False),
                            ("boundary_hit_fraction",1)):
            with self.subTest(field=field), patch.object(shared,"measure",return_value=({**row,field:value},arrays)):
                measured,_ = campaign.observe(None,cfg,None,None)
                self.assertFalse(measured["valid"])

    def test_reach_scan_does_not_change_model_or_optimizer(self):
        cfg = campaign.resolved_config(tiny_campaign())
        state = shared.new_state(cfg,"cpu",.009,cfg["seed"])
        previous = copy.deepcopy(state["model"].state_dict())
        with tempfile.TemporaryDirectory() as temp:
            scores,bounds = campaign.reach_scan(state,cfg,Path(temp)/"probe")
            self.assertEqual(len(scores),len(cfg["reach_lags"]))
            self.assertIn(bounds["status"],{"interval","left_censored","right_censored"})
        self.assertEqual(state["step"],0)
        self.assertTrue(all(shared._torch().equal(v,state["model"].state_dict()[k]) for k,v in previous.items()))


if __name__ == "__main__":
    unittest.main()
