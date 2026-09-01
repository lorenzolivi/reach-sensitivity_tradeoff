from __future__ import annotations

import csv
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from rstlib.profiles import load_profile
from rstlib.experiments.robustness import (
    resolved_config as resolved_canonical_config,
    run as run_canonical,
)
from rstlib.experiments.robustness_rnn import (
    _command_measurement_resolution,
    _measurement_offsets,
    _spectrum_archive_counts,
    resolved_config as resolved_rnn_config,
    run as run_rnn,
)
from rstlib.core.measurement import truncated_pareto_fisher
from rstlib.core.io_utils import experiment_run_name
from run import clear_generated_artifacts
from rstlib.core.strategy_comparison import (
    EXACT_LAW_ESTIMATOR,
    POOLED_LAW_ESTIMATOR,
    alternating_command_horizon,
    alternating_command_target,
    analyze_command_endpoints,
    analyze_co_primary_endpoints,
    assert_matching_estimator_class,
    calibrate_reference_schedule,
    calibrate_step_response_cadence,
    claim_status,
    command_phase_schedule,
    covariance_aware_power,
    equal_kl_beta_target,
    evaluation_reliability_gate,
    first_exit_time,
    first_reentry_time,
    interior_seeking_equal_kl_beta_target,
    law_space_bracketing_reference_control,
    linearized_actuator_reachability,
    normalized_auc,
    normalized_pareto_symmetric_kl,
    paired_command_differences,
    paired_seed_differences,
    restricted_mean_time,
    restricted_region_time,
    select_strategies,
    strategy_blind_reference_control,
    sustained_recovery_time,
    truncated_pareto_law_midpoint,
    truncated_pareto_symmetric_kl,
)


class StrategySelectionTests(unittest.TestCase):
    def _candidate(self, index, beta, fisher, task, gain, valid=True):
        return {
            "control_index": index,
            "control_value": float(index + 1),
            "beta": beta,
            "reach": 1.0 / beta,
            "fisher_information": fisher,
            "fisher_stability": 1.0 / fisher,
            "task_score_selection": task,
            "steerability": gain,
            "steerability_lcb": gain,
            "instrument_valid": valid,
        }

    def test_normalized_pareto_kl_is_symmetric_and_local(self):
        self.assertEqual(normalized_pareto_symmetric_kl(0.4, 0.4), 0.0)
        forward = normalized_pareto_symmetric_kl(0.2, 0.5)
        reverse = normalized_pareto_symmetric_kl(0.5, 0.2)
        self.assertAlmostEqual(forward, reverse)

    def test_truncated_pareto_kl_is_symmetric_and_has_finite_edge_limit(self):
        forward = truncated_pareto_symmetric_kl(0.2, 0.5, 1.0, 100.0)
        reverse = truncated_pareto_symmetric_kl(0.5, 0.2, 1.0, 100.0)
        edge = truncated_pareto_symmetric_kl(1.0e-12, 0.2, 1.0, 100.0)
        self.assertGreater(forward, 0.0)
        self.assertAlmostEqual(forward, reverse)
        self.assertTrue(np.isfinite(edge))
        self.assertEqual(
            truncated_pareto_symmetric_kl(0.4, 0.4, 1.0, 100.0), 0.0
        )
        beta = 0.4
        delta = 1.0e-4
        local_kl = truncated_pareto_symmetric_kl(
            beta, beta + delta, 1.0, 100.0
        )
        expected = 0.5 * truncated_pareto_fisher(
            beta, 1.0, 100.0
        ) * delta**2
        self.assertAlmostEqual(local_kl / expected, 1.0, places=3)

    def test_equal_kl_target_matches_registered_law_space_displacement(self):
        target = equal_kl_beta_target(
            0.2, 0.04, 1.0, 512.0, upper_beta=0.95
        )
        self.assertGreater(target, 0.2)
        self.assertAlmostEqual(
            truncated_pareto_symmetric_kl(0.2, target, 1.0, 512.0),
            0.04,
            places=10,
        )

    def test_interior_seeking_command_is_exact_and_geometry_symmetric(self):
        lower = 0.05
        upper = 0.95
        center = truncated_pareto_law_midpoint(lower, upper, 1.0, 512.0)
        self.assertAlmostEqual(
            truncated_pareto_symmetric_kl(lower, center, 1.0, 512.0),
            truncated_pareto_symmetric_kl(center, upper, 1.0, 512.0),
            places=10,
        )
        for origin, direction in (
            (0.10, "increasing_beta"),
            (0.78, "decreasing_beta"),
            (1.10, "decreasing_beta"),
            (1.0e-12, "increasing_beta"),
        ):
            command = interior_seeking_equal_kl_beta_target(
                origin,
                0.08,
                1.0,
                512.0,
                lower_beta=lower,
                upper_beta=upper,
            )
            self.assertEqual(command["direction"], direction)
            self.assertAlmostEqual(
                truncated_pareto_symmetric_kl(
                    origin, command["target_beta"], 1.0, 512.0
                ),
                0.08,
                places=10,
            )

    def test_kl_estimator_class_mismatch_fails_loudly(self):
        assert_matching_estimator_class(
            POOLED_LAW_ESTIMATOR,
            POOLED_LAW_ESTIMATOR,
            context="matched test",
        )
        with self.assertRaisesRegex(ValueError, "estimator-class mismatch"):
            assert_matching_estimator_class(
                POOLED_LAW_ESTIMATOR,
                EXACT_LAW_ESTIMATOR,
                context="regression guard",
            )

    def test_both_strategies_use_the_same_task_feasible_domain(self):
        candidates = [
            self._candidate(0, 0.10, 100.0, 0.40, 0.01),  # largest I, task-infeasible
            self._candidate(1, 0.20, 25.0, 0.80, 0.02),
            self._candidate(2, 0.40, 6.25, 0.82, 0.20),
        ]
        selection = select_strategies(candidates, {
            "task_min_score": 0.70,
            "fisher_information_cap": 10.0,
            "steerability_floor": 0.10,
            "upper_beta_margin": 0.05,
            "allow_diagnostic_selection": False,
        })
        self.assertEqual(selection["fisher"]["control_index"], 1)
        self.assertEqual(selection["rsb"]["control_index"], 2)
        self.assertTrue(selection["selection_certified"])
        self.assertFalse(selection["candidates"][0]["common_feasible"])

    def test_diagnostic_fallback_cannot_certify_rsb(self):
        candidates = [
            self._candidate(0, 0.20, 8.0, 0.80, 0.0),
            self._candidate(1, 0.40, 4.0, 0.82, 0.0),
        ]
        selection = select_strategies(candidates, {
            "task_min_score": 0.70,
            "fisher_information_cap": 10.0,
            "steerability_floor": 0.10,
            "upper_beta_margin": 0.05,
            "allow_diagnostic_selection": True,
        })
        self.assertEqual(selection["status"], "diagnostic_rsb_fallback")
        self.assertFalse(selection["selection_certified"])
        self.assertIsNotNone(selection["rsb"])

    def test_reference_control_is_a_noncandidate_log_midpoint(self):
        odd = strategy_blind_reference_control([0.003, 0.005, 0.008, 0.013, 0.021])
        self.assertAlmostEqual(odd["reference_control"], np.sqrt(0.008 * 0.013))
        self.assertNotIn(odd["reference_control"], [0.003, 0.005, 0.008, 0.013, 0.021])
        even = strategy_blind_reference_control([1.0, 2.0, 8.0, 16.0])
        self.assertAlmostEqual(even["reference_control"], 4.0)

    def test_rnn_reference_brackets_fixed_center_in_law_space(self):
        domain = [
            {
                "control_index": index,
                "control_value": control,
                "beta": beta,
                "instrument_valid": True,
            }
            for index, (control, beta) in enumerate(zip(
                [0.003, 0.005, 0.008, 0.013, 0.021],
                [0.80, 0.55, 0.35, 0.15, 0.05],
            ))
        ]
        reference = law_space_bracketing_reference_control(
            domain, target_beta=0.40, tau_min=1.0, tau_max=200.0
        )
        self.assertTrue(reference["ready"])
        self.assertEqual(reference["lower_control_index"], 1)
        self.assertEqual(reference["upper_control_index"], 2)
        self.assertAlmostEqual(
            reference["reference_control"], math.sqrt(0.005 * 0.008)
        )
        self.assertEqual(
            reference["rule"], "measured_law_space_bracketing_log_midpoint"
        )

    def test_rnn_reference_requires_an_instrument_valid_law_bracket(self):
        reference = law_space_bracketing_reference_control(
            [
                {
                    "control_index": 0,
                    "control_value": 0.003,
                    "beta": 0.60,
                    "instrument_valid": True,
                },
                {
                    "control_index": 1,
                    "control_value": 0.005,
                    "beta": 0.30,
                    "instrument_valid": False,
                },
                {
                    "control_index": 2,
                    "control_value": 0.008,
                    "beta": 0.10,
                    "instrument_valid": True,
                },
            ],
            target_beta=0.40,
            tau_min=1.0,
            tau_max=200.0,
        )
        self.assertFalse(reference["ready"])
        self.assertEqual(
            reference["status"], "no_instrument_valid_law_space_bracket"
        )

    def test_reference_schedule_rejects_floor_and_chooses_first_resolved_scale(self):
        calibration = calibrate_reference_schedule(
            {
                1.0: [None, None, 8.0, None],
                2.0: [1.0, 1.0, 2.0, 2.0],
                4.0: [3.0, 4.0, 5.0, None],
            },
            probe_horizon=8,
            target_exit_fraction=0.50,
            max_immediate_exit_fraction=0.25,
            minimum_horizon=3,
        )
        self.assertTrue(calibration["ready"])
        self.assertEqual(calibration["selected_scale"], 4.0)
        self.assertEqual(calibration["selected_horizon"], 4)

    def test_reference_schedule_fails_when_no_scale_resolves_exits(self):
        calibration = calibrate_reference_schedule(
            {1.0: [None, None], 2.0: [None, 8.0]},
            probe_horizon=6,
            target_exit_fraction=0.75,
            max_immediate_exit_fraction=0.25,
            minimum_horizon=2,
        )
        self.assertFalse(calibration["ready"])
        self.assertEqual(calibration["status"], "insufficient_reference_exits")

    def test_command_cadence_chooses_first_settled_step_response(self):
        calibration = calibrate_step_response_cadence(
            {
                0: [0.01, -0.01, 0.00],
                48: [0.07, 0.08, 0.06],
                96: [0.095, 0.105, 0.10],
                192: [0.10, 0.11, 0.09],
            },
            expected_response_sign=1,
            minimum_reference_response=0.02,
            minimum_sign_agreement=2.0 / 3.0,
            minimum_expected_sign_consistency=2.0 / 3.0,
            maximum_relative_error=0.15,
            minimum_valid_fraction=2.0 / 3.0,
        )
        self.assertTrue(calibration["ready"])
        self.assertEqual(calibration["selected_settle_steps"], 96)

    def test_command_cadence_rejects_weak_longest_response(self):
        calibration = calibrate_step_response_cadence(
            {0: [0.0, 0.0, 0.0], 48: [0.001, -0.001, 0.0]},
            expected_response_sign=1,
            minimum_reference_response=0.01,
            minimum_sign_agreement=2.0 / 3.0,
            minimum_expected_sign_consistency=2.0 / 3.0,
            maximum_relative_error=0.30,
            minimum_valid_fraction=2.0 / 3.0,
        )
        self.assertFalse(calibration["ready"])
        self.assertEqual(
            calibration["status"], "insufficient_resolved_reference_paths"
        )

    def test_command_cadence_rejects_wrong_registered_route_sign(self):
        calibration = calibrate_step_response_cadence(
            {
                300: [0.05, 0.04, 0.06],
                600: [0.08, 0.07, 0.09],
            },
            expected_response_sign=-1,
            minimum_reference_response=0.01,
            minimum_sign_agreement=2.0 / 3.0,
            minimum_expected_sign_consistency=2.0 / 3.0,
            maximum_relative_error=0.30,
            minimum_valid_fraction=2.0 / 3.0,
        )
        self.assertFalse(calibration["ready"])
        self.assertEqual(
            calibration["status"], "wrong_sign_reference_command_response"
        )

    def test_longest_cadence_cannot_certify_itself(self):
        calibration = calibrate_step_response_cadence(
            {
                300: [0.09, 0.08, 0.10],
                600: [-0.10, -0.11, -0.09],
            },
            expected_response_sign=-1,
            minimum_reference_response=0.02,
            minimum_sign_agreement=2.0 / 3.0,
            minimum_expected_sign_consistency=2.0 / 3.0,
            maximum_relative_error=0.30,
            minimum_valid_fraction=2.0 / 3.0,
        )
        self.assertFalse(calibration["ready"])
        self.assertEqual(
            calibration["status"],
            "unstable_long_horizon_command_response",
        )
        self.assertFalse(calibration["long_horizon_pair_stable"])

    def test_alternating_command_contains_complete_registered_cycles(self):
        self.assertEqual(alternating_command_horizon(2, 2), 8)
        states = [
            alternating_command_target(0.4, 0.6, block, 2)
            for block in range(9)
        ]
        self.assertEqual(
            [state["target_beta"] for state in states],
            [0.6, 0.6, 0.6, 0.4, 0.4, 0.6, 0.6, 0.4, 0.4],
        )
        self.assertEqual(
            [index for index, state in enumerate(states) if state["switch"]],
            [1, 3, 5, 7],
        )

    def test_phase_schedule_satisfies_settle_slew_and_cycle_energy(self):
        schedule = command_phase_schedule(
            settle_steps=2000,
            measurement_steps=300,
            settle_multiple=2.0,
            reference_log_displacement=0.6,
            maximum_log_action=0.1,
            energy_budget=0.12,
            cycles=2,
            cadence_ready=True,
        )
        self.assertTrue(schedule["ready"])
        self.assertEqual(schedule["settling_required_dwell_blocks"], 2)
        self.assertEqual(schedule["slew_required_dwell_blocks"], 6)
        self.assertEqual(schedule["energy_required_dwell_blocks"], 12)
        self.assertEqual(schedule["dwell_blocks"], 12)
        self.assertEqual(schedule["horizon_blocks"], 48)
        self.assertTrue(schedule["reference_slew_feasible"])
        self.assertTrue(schedule["reference_energy_feasible"])

    def test_phase_schedule_cannot_bypass_failed_cadence(self):
        schedule = command_phase_schedule(
            settle_steps=2000,
            measurement_steps=300,
            settle_multiple=2.0,
            reference_log_displacement=0.6,
            maximum_log_action=0.1,
            energy_budget=0.12,
            cycles=2,
            cadence_ready=False,
        )
        self.assertFalse(schedule["ready"])
        self.assertEqual(schedule["status"], "rejected_cadence_not_executed")

    def test_command_snapshot_offsets_match_baseline_late_window_rule(self):
        self.assertEqual(_measurement_offsets(300, 12), list(range(25, 301, 25)))
        full_offsets = _measurement_offsets(250, 20)
        self.assertEqual(len(full_offsets), 20)
        self.assertEqual(full_offsets[0], 24)
        self.assertEqual(full_offsets[-1], 250)

    def test_command_cadence_requires_resolved_branch_laws(self):
        cfg = {
            "command_beta_lower_bound": 0.05,
            "upper_beta_margin": 0.05,
            "command_cadence_maximum_estimator_floor_fraction": 0.20,
            "command_cadence_maximum_below_registered_fraction": 0.20,
        }
        diagnostics = {
            "pooled_beta": 0.40,
            "measurement_complete": 1,
            "beta_stationary_diagnostic": 1,
            "beta_estimator_floor_fraction": 0.10,
            "beta_below_registered_lower_fraction": 0.10,
        }
        ready, reasons = _command_measurement_resolution(diagnostics, cfg)
        self.assertTrue(ready)
        self.assertEqual(reasons, "")

        diagnostics["beta_estimator_floor_fraction"] = 0.25
        ready, reasons = _command_measurement_resolution(diagnostics, cfg)
        self.assertFalse(ready)
        self.assertIn("estimator_floor_fraction_exceeded", reasons)

        diagnostics["beta_estimator_floor_fraction"] = 0.10
        diagnostics["beta_stationary_diagnostic"] = 0
        ready, reasons = _command_measurement_resolution(diagnostics, cfg)
        self.assertFalse(ready)
        self.assertIn("nonstationary_branch_law", reasons)

    def test_actuator_reachability_is_checked_before_command_launch(self):
        blocked = linearized_actuator_reachability(
            operating_eta=0.003,
            operating_beta=0.315,
            displaced_beta=0.528,
            signed_log_gain=-0.444,
            actuator_eta_min=0.003,
            actuator_eta_max=0.021,
            log_margin=0.12,
            expected_gain_sign=-1,
        )
        expanded = linearized_actuator_reachability(
            operating_eta=0.003,
            operating_beta=0.315,
            displaced_beta=0.528,
            signed_log_gain=-0.444,
            actuator_eta_min=5.0e-4,
            actuator_eta_max=5.0e-2,
            log_margin=0.12,
            expected_gain_sign=-1,
        )
        self.assertFalse(blocked["reachable"])
        self.assertTrue(expanded["reachable"])
        self.assertGreater(expanded["predicted_displaced_eta"], 5.0e-4)


class OperationalEndpointTests(unittest.TestCase):
    def test_censoring_auc_and_recovery_contracts(self):
        self.assertEqual(first_exit_time([0.0, 0.01, 0.03], 0.02), 2.0)
        self.assertIsNone(first_exit_time([0.0, 0.01], 0.02))
        self.assertEqual(
            first_reentry_time([0.08, 0.03, 0.01, 0.015], 0.02, sustain=2),
            2.0,
        )
        self.assertIsNone(
            first_reentry_time([0.08, 0.01, 0.03], 0.02, sustain=2)
        )
        self.assertEqual(restricted_mean_time(None, 10), 10.0)
        self.assertEqual(restricted_mean_time(3, 10), 3.0)
        self.assertEqual(restricted_region_time([0.08, 0.01, 0.01], 0.02), 1.5)
        self.assertAlmostEqual(normalized_auc([0.0, 1.0, 1.0]), 0.75)
        self.assertEqual(sustained_recovery_time(
            [1.0, 0.2, 0.8, 0.95, 0.96], nominal=1.0,
            recovery_fraction=0.9, search_start=2, sustain=2,
        ), 3.0)

    def _trial(self, seed, trajectory, strategy, nominal, recovery_time, auc):
        return {
            "seed": seed,
            "trajectory": trajectory,
            "strategy": strategy,
            "condition": "native",
            "nominal_task_score": nominal,
            "restricted_recovery_time": recovery_time,
            "restricted_mean_time": 0.0,
            "robust_task_auc": auc,
        }

    def test_trajectories_are_averaged_before_seed_pairing(self):
        rows = [
            self._trial(1, 0, "fisher", 0.80, 8.0, 0.50),
            self._trial(1, 1, "fisher", 0.80, 10.0, 0.60),
            self._trial(1, 0, "rsb", 0.79, 2.0, 0.75),
            self._trial(1, 1, "rsb", 0.79, 4.0, 0.85),
        ]
        paired = paired_seed_differences(rows, condition="native")
        self.assertEqual(len(paired), 1)
        self.assertEqual(paired[0]["matched_trajectory_count"], 2)
        self.assertAlmostEqual(paired[0]["nominal_task_difference"], -0.01)
        self.assertAlmostEqual(paired[0]["active_recovery_advantage"], 6.0)
        self.assertAlmostEqual(paired[0]["disturbed_task_difference"], 0.25)

    def test_seed_contrasts_use_only_matched_trajectory_ids(self):
        rows = [
            self._trial(1, 0, "fisher", 0.10, 10.0, 0.10),
            self._trial(1, 1, "fisher", 0.80, 8.0, 0.50),
            self._trial(1, 1, "rsb", 0.79, 2.0, 0.75),
            self._trial(1, 2, "rsb", 0.99, 1.0, 0.99),
        ]
        paired = paired_seed_differences(rows, condition="native")
        self.assertEqual(len(paired), 1)
        self.assertEqual(paired[0]["fisher_trajectory_count"], 2)
        self.assertEqual(paired[0]["rsb_trajectory_count"], 2)
        self.assertEqual(paired[0]["matched_trajectory_count"], 1)
        self.assertAlmostEqual(paired[0]["nominal_task_difference"], -0.01)
        self.assertAlmostEqual(paired[0]["active_recovery_advantage"], 6.0)
        self.assertAlmostEqual(paired[0]["disturbed_task_difference"], 0.25)

    def test_identifiability_counts_finite_seed_pairs_per_endpoint(self):
        rows = []
        for seed in range(3):
            rows.extend([
                self._trial(seed, 0, "fisher", 0.80, 8.0, 0.55),
                self._trial(
                    seed, 0, "rsb", 0.79, 3.0,
                    0.56 if seed == 0 else float("nan"),
                ),
            ])
        analysis = analyze_co_primary_endpoints(
            rows,
            condition="native",
            config={
                "confidence": 0.90,
                "bootstrap": 100,
                "task_noninferiority_margin": 0.03,
                "disturbed_task_noninferiority_margin": 0.03,
                "minimum_evaluation_seeds": 3,
            },
            seed=13,
        )
        self.assertFalse(analysis["identifiable"])
        disturbed = analysis["endpoints"]["disturbed_task_difference"]
        self.assertEqual(disturbed["n_candidate_seed_pairs"], 3)
        self.assertEqual(disturbed["n_seed_pairs"], 1)

    def test_intersection_union_requires_all_three_endpoints(self):
        rows = []
        for seed in range(5):
            rows.extend([
                self._trial(seed, 0, "fisher", 0.80, 8.0, 0.55),
                self._trial(seed, 0, "rsb", 0.79, 3.0, 0.56),
            ])
        config = {
            "confidence": 0.90,
            "bootstrap": 200,
            "task_noninferiority_margin": 0.03,
            "disturbed_task_noninferiority_margin": 0.03,
            "minimum_evaluation_seeds": 3,
        }
        analysis = analyze_co_primary_endpoints(
            rows, condition="native", config=config, seed=11
        )
        self.assertTrue(analysis["nominal_task_noninferiority_supported"])
        self.assertTrue(analysis["active_recovery_superiority_supported"])
        self.assertTrue(analysis["disturbed_task_noninferiority_supported"])
        self.assertTrue(analysis["intersection_union_supported"])
        self.assertEqual(claim_status(
            analysis, selection_certified=True, confirmatory=True
        ), "supported")

        for row in rows:
            if row["strategy"] == "rsb":
                row["restricted_recovery_time"] = 8.0
        failed = analyze_co_primary_endpoints(
            rows, condition="native", config=config, seed=12
        )
        self.assertFalse(failed["intersection_union_supported"])
        self.assertEqual(claim_status(
            failed, selection_certified=True, confirmatory=True
        ), "not_supported")

    def test_command_authority_is_controller_benefit_difference_in_differences(self):
        rows = []
        for seed in range(4):
            for strategy, on_time, off_time, nominal, auc, on_loss, off_loss in (
                ("fisher", 3.0, 2.0, 0.80, 0.79, 0.07, 0.08),
                ("rsb", 9.0, 3.0, 0.79, 0.78, 0.02, 0.08),
            ):
                for mode, region_time, recovery_time, energy, loss in (
                    ("on", on_time, 2.0, 0.05, on_loss),
                    ("off", off_time, 8.0, 0.0, off_loss),
                ):
                    rows.append({
                        "seed": seed,
                        "trajectory": 0,
                        "strategy": strategy,
                        "condition": "spectral_command_tracking",
                        "controller_mode": mode,
                        "nominal_task_score": nominal,
                        "restricted_command_region_time": region_time,
                        "command_tracking_kl_auc": loss,
                        "restricted_recovery_time": recovery_time,
                        "spectral_recovery_right_censored": int(mode == "off"),
                        "robust_task_auc": auc,
                        "control_energy": energy,
                    })
        paired = paired_command_differences(
            rows, condition="spectral_command_tracking"
        )
        self.assertEqual(len(paired), 4)
        self.assertAlmostEqual(paired[0]["fisher_tracking_benefit"], 0.01)
        self.assertAlmostEqual(paired[0]["rsb_tracking_benefit"], 0.06)
        self.assertAlmostEqual(paired[0]["active_tracking_advantage"], 0.05)
        self.assertAlmostEqual(paired[0]["command_occupancy_advantage"], 5.0)
        analysis = analyze_command_endpoints(
            rows,
            condition="spectral_command_tracking",
            config={
                "confidence": 0.90,
                "bootstrap": 100,
                "task_noninferiority_margin": 0.03,
                "disturbed_task_noninferiority_margin": 0.03,
                "task_retention_margin": 0.03,
                "minimum_evaluation_seeds": 3,
            },
            seed=17,
        )
        self.assertTrue(analysis["intersection_union_supported"])

        for row in rows:
            row["robust_task_auc"] = (
                0.50 if row["strategy"] == "fisher" else 0.48
            )
        retention_failed = analyze_command_endpoints(
            rows,
            condition="spectral_command_tracking",
            config={
                "confidence": 0.90,
                "bootstrap": 100,
                "task_noninferiority_margin": 0.03,
                "disturbed_task_noninferiority_margin": 0.03,
                "task_retention_margin": 0.03,
                "minimum_evaluation_seeds": 3,
            },
            seed=18,
        )
        self.assertTrue(
            retention_failed["disturbed_task_noninferiority_supported"]
        )
        self.assertFalse(retention_failed["rsb_task_retention_supported"])
        self.assertFalse(retention_failed["intersection_union_supported"])

    def test_power_simulation_uses_all_four_confirmatory_endpoints(self):
        rows = [{
            "nominal_task_difference": 0.01 + 0.001 * seed,
            "active_tracking_advantage": 0.02 + 0.002 * seed,
            "disturbed_task_difference": -0.005 + 0.001 * seed,
            "rsb_task_retention": -0.01 + 0.0015 * seed,
        } for seed in range(6)]
        power = covariance_aware_power(
            rows,
            margin=0.03,
            disturbed_margin=0.03,
            retention_margin=0.03,
            confidence=0.90,
            target_power=0.80,
            max_pairs=12,
            simulations=100,
            seed=23,
        )
        self.assertEqual(power["status"], "estimated")
        self.assertEqual(power["endpoint_order"], [
            "nominal_task_difference",
            "active_tracking_advantage",
            "disturbed_task_difference",
            "rsb_task_retention",
        ])
        self.assertEqual(len(power["adjusted_effect_mean"]), 4)

    def test_nominal_task_cohort_is_independent_of_command_completion(self):
        baselines = []
        trials = []
        for seed in range(3):
            baselines.extend([
                {"seed": seed, "strategy": "fisher", "nominal_task_score": 0.80},
                {"seed": seed, "strategy": "rsb", "nominal_task_score": 0.81},
            ])
        for strategy, on_time, off_time in (
            ("fisher", 3.0, 2.0), ("rsb", 7.0, 2.0)
        ):
            for mode, region_time in (("on", on_time), ("off", off_time)):
                trials.append({
                    "seed": 0,
                    "trajectory": 0,
                    "strategy": strategy,
                    "condition": "spectral_command_tracking",
                    "controller_mode": mode,
                    "nominal_task_score": 0.80,
                    "restricted_command_region_time": region_time,
                    "command_tracking_kl_auc": (
                        0.06 if strategy == "fisher" else 0.03
                    ) if mode == "on" else 0.08,
                    "restricted_recovery_time": 2.0,
                    "spectral_recovery_right_censored": 0,
                    "robust_task_auc": 0.75,
                    "control_energy": 0.0,
                })
        analysis = analyze_command_endpoints(
            trials,
            condition="spectral_command_tracking",
            nominal_rows=baselines,
            planned_seed_pairs=3,
            config={
                "confidence": 0.90,
                "bootstrap": 50,
                "task_noninferiority_margin": 0.03,
                "disturbed_task_noninferiority_margin": 0.03,
                "task_retention_margin": 0.10,
                "minimum_evaluation_seeds": 2,
            },
            seed=19,
        )
        self.assertEqual(
            analysis["endpoints"]["nominal_task_difference"]["n_seed_pairs"],
            3,
        )
        self.assertEqual(
            analysis["endpoints"]["active_tracking_advantage"]["n_seed_pairs"],
            1,
        )
        self.assertFalse(analysis["identifiable"])
        self.assertTrue(
            analysis["identifiable_by_endpoint"]["nominal_task_difference"]
        )
        self.assertFalse(
            analysis["identifiable_by_endpoint"]["active_tracking_advantage"]
        )
        self.assertTrue(analysis["nominal_task_noninferiority_supported"])

    def test_reliability_gate_uses_the_planned_denominator(self):
        baselines = []
        command_pairs = []
        for seed in range(3):
            for strategy in ("fisher", "rsb"):
                geometry = not (seed == 2 and strategy == "rsb")
                baselines.append({
                    "seed": seed,
                    "strategy": strategy,
                    "nominal_task_score": 0.8,
                    "technical_eligible": 1,
                    "placement_certified": 1,
                    "command_geometry_feasible": int(geometry),
                    "command_actuator_reachable": 1,
                })
            if seed < 2:
                command_pairs.append({
                    "seed": seed,
                    "active_tracking_advantage": 0.01,
                    "disturbed_task_difference": 0.0,
                    "rsb_task_retention": -0.01,
                })
        reliability = evaluation_reliability_gate(
            baselines,
            command_pairs,
            planned_seed_pairs=3,
            minimum_fraction=0.90,
        )
        self.assertFalse(reliability["gate_passed"])
        self.assertEqual(
            reliability["fractions"]["rsb_command_geometry"], 2.0 / 3.0
        )
        self.assertEqual(
            claim_status(
                {"identifiable": True, "intersection_union_supported": True},
                selection_certified=True,
                confirmatory=True,
                reliability_certified=False,
            ),
            "unresolved",
        )
        self.assertEqual(
            claim_status(
                {"identifiable": True, "intersection_union_supported": True},
                selection_certified=True,
                confirmatory=False,
                reliability_certified=False,
            ),
            "unresolved",
        )


class RunRoleTests(unittest.TestCase):
    def test_run_roles_have_separate_artifact_directories(self):
        self.assertEqual(experiment_run_name("exp1", "full"), "exp1_full")
        self.assertEqual(
            experiment_run_name("exp1", "full", calibration_only=True),
            "exp1_calibration_full",
        )
        self.assertEqual(
            experiment_run_name("exp1", "full", power_pilot=True),
            "exp1_power_pilot_full",
        )

    def test_invalid_special_run_roles_fail(self):
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            experiment_run_name(
                "exp1", "full", calibration_only=True, power_pilot=True
            )
        with self.assertRaisesRegex(ValueError, "requires the full profile"):
            experiment_run_name("exp1", "smoke", power_pilot=True)
        with self.assertRaisesRegex(ValueError, "only for Experiment 1"):
            experiment_run_name("exp2", "full", power_pilot=True)

    def test_power_pilot_uses_disjoint_seed_namespace(self):
        standard = load_profile("full")
        standard["exp1"]["confirmatory"] = False
        pilot = load_profile("full")
        pilot["exp1"].update({"confirmatory": False, "power_pilot": True})

        canonical_standard = resolved_canonical_config(standard)
        canonical_pilot = resolved_canonical_config(pilot)
        rnn_standard = resolved_rnn_config(standard)
        rnn_pilot = resolved_rnn_config(pilot)
        offset = int(pilot["exp1"]["power_pilot_seed_offset"])

        self.assertEqual(
            canonical_pilot["seed"], canonical_standard["seed"] + offset
        )
        self.assertEqual(rnn_pilot["seed"], rnn_standard["seed"] + offset)
        self.assertEqual(canonical_pilot["seed_namespace"], "publication_power_pilot")
        self.assertEqual(rnn_pilot["seed_namespace"], "publication_power_pilot")

    def test_power_pilot_is_blocked_before_calibration_review(self):
        config = load_profile("full")
        config["exp1"].update({"confirmatory": False, "power_pilot": True})
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, "reviewed calibration"):
                run_canonical(config, Path(temporary))
            with self.assertRaisesRegex(ValueError, "reviewed calibration"):
                run_rnn(config, Path(temporary))

    def test_confirmatory_role_requires_publication_profile(self):
        config = load_profile("smoke")
        config["exp1"]["confirmatory"] = True
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, "full profile"):
                run_canonical(config, Path(temporary))
            with self.assertRaisesRegex(ValueError, "full profile"):
                run_rnn(config, Path(temporary))

    def test_final_freeze_blocks_recalibration(self):
        config = load_profile("full")
        config["exp1"].update({
            "confirmatory": False,
            "calibration_only": True,
            "calibration_schedule_frozen": False,
            "preregistration_frozen": True,
            "disturbance_calibration_mode": "calibrate",
            "command_cadence_calibration_mode": "calibrate",
        })
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, "freeze blocks recalibration"):
                run_canonical(config, Path(temporary))
            with self.assertRaisesRegex(ValueError, "freeze blocks recalibration"):
                run_rnn(config, Path(temporary))


class SpectrumArchiveContractTests(unittest.TestCase):
    def test_gate_blocked_run_is_consistent_without_block_spectra(self):
        counts = _spectrum_archive_counts(
            {"baseline/fisher/seed1": np.array([1.0, 2.0])},
            [],
        )
        self.assertEqual(counts["n_archived_baseline_laws"], 1)
        self.assertEqual(counts["n_archived_block_spectra"], 0)
        self.assertEqual(counts["n_expected_block_spectra"], 0)
        self.assertTrue(counts["archive_consistent"])

    def test_precommand_rows_do_not_expect_separate_block_spectra(self):
        archive = {
            "baseline/fisher/seed1": np.array([1.0]),
            "fisher/command/on/seed1/traj0/block0001": np.array([1.1]),
            "fisher/command/on/seed1/traj0/block0002": np.array([1.2]),
        }
        trajectories = [{"block": 0}, {"block": 1}, {"block": 2}]
        counts = _spectrum_archive_counts(archive, trajectories)
        self.assertEqual(counts["n_archived_block_spectra"], 2)
        self.assertEqual(counts["n_expected_block_spectra"], 2)
        self.assertTrue(counts["archive_consistent"])

        archive.pop("fisher/command/on/seed1/traj0/block0002")
        self.assertFalse(
            _spectrum_archive_counts(archive, trajectories)["archive_consistent"]
        )


class CanonicalPipelineTests(unittest.TestCase):
    def test_new_run_removes_stale_artifacts_but_preserves_logs(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            (output / "retired.csv").write_text("stale\n")
            (output / "old_plot.png").write_bytes(b"stale")
            (output / "run.log").write_text("keep\n")
            removed = clear_generated_artifacts(output)
            self.assertEqual(removed, ["old_plot.png", "retired.csv"])
            self.assertFalse((output / "retired.csv").exists())
            self.assertTrue((output / "run.log").exists())

    def test_small_canonical_run_writes_complete_contract(self):
        config = load_profile("smoke")
        config["exp1"].update({
            "disturbance_calibration_mode": "frozen",
            "canonical_num_controls": 5,
            "canonical_hidden_size": 16,
            "canonical_train_length": 192,
            "canonical_test_length": 128,
            "canonical_task_calibration_seeds": 2,
            "canonical_selection_seeds": 2,
            "canonical_evaluation_seeds": 3,
            "task_delay_candidates": [4, 8],
            "disturbance_trajectories": 1,
            "disturbance_horizon_blocks": 3,
            "disturbance_classes_canonical": [
                "spectral_displacement_recovery",
                "spectral_command_tracking",
            ],
            "primary_disturbance_canonical": "spectral_command_tracking",
            "bootstrap": 50,
            "power_simulations": 50,
        })
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            result = run_canonical(config, output)
            self.assertEqual(result["num_candidates"], 5)
            for name in (
                "summary.json",
                "disturbance_calibration.csv",
                "operating_domain.csv",
                "strategy_selection.csv",
                "strategy_trials.csv",
                "strategy_trajectories.csv",
                "paired_mechanism_endpoints.csv",
                "paired_mechanism_causal_endpoints.csv",
            ):
                self.assertTrue((output / name).exists(), name)
            with (output / "strategy_trials.csv").open() as handle:
                trials = list(csv.DictReader(handle))
            command = [
                row for row in trials
                if row["condition"] == "spectral_command_tracking"
            ]
            self.assertEqual(
                {row["controller_mode"] for row in command}, {"on", "off"}
            )
            self.assertTrue(all(
                float(row["control_energy"]) == 0.0
                for row in command if row["controller_mode"] == "off"
            ))
            self.assertTrue(all(
                abs(float(row["initial_command_kl"]) - 0.08) < 1.0e-10
                for row in command
            ))
            self.assertTrue(all(
                row["command_tracking_kl_auc"] != "" for row in command
            ))
            self.assertTrue(all(
                row["restricted_recovery_time"] == "" for row in command
            ))
            self.assertEqual(
                {int(row["command_horizon_blocks"]) for row in command}, {8}
            )
            self.assertEqual(
                {int(row["command_dwell_blocks"]) for row in command}, {2}
            )
            with (output / "strategy_trajectories.csv").open() as handle:
                trajectories = list(csv.DictReader(handle))
            command_phases = {
                row["command_phase"]
                for row in trajectories
                if row["condition"] == "spectral_command_tracking"
                and int(row["block"]) > 0
            }
            self.assertEqual(command_phases, {"displaced", "return"})
            summary = json.loads((output / "summary.json").read_text())
            self.assertEqual(summary["protocol_version"], 9)
            self.assertIn("confirmatory_analysis", summary)
            self.assertEqual(
                set(summary["confirmatory_analysis"]["endpoints"]),
                {
                    "nominal_task_difference",
                    "active_tracking_advantage",
                    "disturbed_task_difference",
                    "rsb_task_retention",
                },
            )
            self.assertEqual(
                summary["primary_disturbance"], "spectral_command_tracking"
            )

    def test_smoke_uses_strengthened_rnn_stationarity_schedule(self):
        config = load_profile("smoke")["exp1"]
        self.assertEqual(config["rnn_hidden_size"], 128)
        self.assertGreaterEqual(config["rnn_base_train_steps"], 2000)
        self.assertGreaterEqual(config["rnn_base_measurement_steps"], 600)
        self.assertGreaterEqual(config["rnn_measurement_snapshots"], 12)
        self.assertGreaterEqual(config["rnn_disturbance_measurement_snapshots"], 12)
        self.assertGreaterEqual(config["rnn_measurement_blocks"], 5)
        self.assertGreaterEqual(config["rnn_evaluation_seeds"], 6)
        self.assertEqual(config["seed"], 109)
        self.assertEqual(config["command_cadence_calibration_mode"], "calibrate")
        self.assertGreaterEqual(
            len(config["rnn_command_settle_relaxation_multipliers"]), 6
        )
        self.assertGreaterEqual(config["rnn_command_cadence_calibration_seeds"], 6)
        self.assertEqual(
            config["rnn_command_measurement_steps"],
            config["rnn_base_measurement_steps"]
            // config["rnn_baseline_native_windows"],
        )
        self.assertEqual(
            config["rnn_command_measurement_snapshots"],
            config["rnn_measurement_snapshots"],
        )
        resolved = resolved_rnn_config(load_profile("smoke"))
        relaxation_steps = (
            resolved["drift_width_act"] / resolved["kappa_act"]
        )
        self.assertEqual(
            resolved["command_settle_candidates"][-2:],
            [math.ceil(2.0 * relaxation_steps), math.ceil(3.0 * relaxation_steps)],
        )
        self.assertEqual(
            resolved["command_settle_relaxation_multipliers"][-2:],
            [2.0, 3.0],
        )
        self.assertEqual(
            config["rnn_command_target_rule"],
            "alternating_interior_seeking_equal_kl",
        )
        self.assertEqual(config["rnn_command_expected_route_sign"], -1)
        self.assertLess(
            config["rnn_actuator_eta_min"], min(config["rnn_control_values"])
        )
        self.assertGreater(
            config["rnn_actuator_eta_max"], max(config["rnn_control_values"])
        )

    def test_confirmatory_run_is_blocked_until_preregistration_is_frozen(self):
        config = load_profile("full")
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, "manuscript protocol"):
                run_canonical(config, Path(temporary))
            with self.assertRaisesRegex(ValueError, "manuscript protocol"):
                run_rnn(config, Path(temporary))


if __name__ == "__main__":
    unittest.main()
