import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

from rstlib.experiments.decoupling_rnn import (
    RESPONSE_PROTOCOL_VERSION,
    _actuator_calibration,
    _aggregate_operations,
    _beta_from_pooled_spectrum,
    _block_pooled_beta_estimates,
    _gamma_status,
    _bounded_probe_delta,
    _checkpoint_record,
    _checkpoint_probe_calibration,
    _centered_offsets,
    _decoupling_cfg,
    _direct_placement_validity_reasons,
    _edge_attenuation_certificate,
    _paired_kl,
    _paired_native_kl,
    _hierarchical_ci_identifiable_for,
    _placement_effort_validity_reasons,
    _pooled_checkpoint_probe_fit,
    _response_point_diagnostics,
    _same_control_response_floor,
    _selection_checkpoint_fingerprint,
    _load_selection_checkpoint,
    _save_selection_checkpoint,
    _select_probe_target,
    _slopes,
    _gain_validity_reasons,
    _gain_bound_validity_reasons,
    _center_fisher_validity_reasons,
    _sectional_fisher_validity_reasons,
    _fisher_validity_reasons,
    _spectral_window_diagnostics,
    _stationarity_diagnostics,
    _validity_reasons,
    resolved_config,
)
from rstlib.experiments.emergent import _build_free_gate_rnn, _torch
from rstlib.core.forced_spectrum import time_constants_for_beta
from rstlib.core.measurement import truncated_pareto_fisher
from rstlib.profiles import load_profile


class DecouplingOperationalTests(unittest.TestCase):
    def test_profiles_use_online_control(self) -> None:
        expected_pilot_relative_delta = {"smoke": 0.02, "full": 0.015}
        expected_pilot_ladders = {
            "smoke": [0.02, 0.05],
            "full": [0.015, 0.03, 0.06],
        }
        for name in ("smoke", "full"):
            cfg = _decoupling_cfg(load_profile(name))
            self.assertEqual(
                cfg["response_protocol_version"], RESPONSE_PROTOCOL_VERSION
            )
            self.assertEqual(cfg["broadening_control"], "eta_g")
            self.assertGreater(cfg["knob_min"], 2.0 * cfg["maintenance_control_std"])
            self.assertLess(cfg["probe_max_relative_delta"], 0.5)
            self.assertAlmostEqual(
                cfg["probe_initial_relative_delta"],
                expected_pilot_relative_delta[name],
            )
            self.assertEqual(
                cfg["probe_pilot_relative_deltas"],
                expected_pilot_ladders[name],
            )
            self.assertTrue(cfg["persist_selection_checkpoints"])
            self.assertTrue(cfg["reuse_selection_checkpoints"])
            self.assertGreaterEqual(
                cfg["edge_attenuation_eta_points_per_endpoint"], 1
            )
            self.assertGreater(
                cfg["edge_attenuation_min_valid_checkpoint_fraction"], 0.0
            )

    def test_full_calibration_ladder_spans_the_reconnaissance_band(self) -> None:
        profile = load_profile("full")
        eta = np.asarray(profile["stationarity"]["eta_values"], dtype=float)
        decoupling = profile["decoupling"]
        self.assertEqual(eta.size, 12)
        self.assertAlmostEqual(float(eta[0]), 1.25e-3)
        self.assertAlmostEqual(float(eta[-1]), 1.0e-2)
        self.assertTrue(np.allclose(eta[1:] / eta[:-1], eta[1] / eta[0]))
        self.assertAlmostEqual(decoupling["knob_min"], float(eta[0]))
        self.assertAlmostEqual(decoupling["knob_max"], float(eta[-1]))
        self.assertEqual(decoupling["num_knob"], eta.size)

    def test_adaptive_probe_step_is_bounded_in_raw_control_units(self) -> None:
        cfg = _decoupling_cfg(load_profile("smoke"))
        eta = 1.0e-3
        self.assertAlmostEqual(
            _bounded_probe_delta(eta, 1.0e-9, cfg),
            eta * cfg["probe_min_relative_delta"],
        )
        self.assertAlmostEqual(
            _bounded_probe_delta(eta, 1.0, cfg),
            eta * cfg["probe_max_relative_delta"],
        )

    def test_probe_target_ladder_selects_smallest_resolved_reachable_step(self) -> None:
        cfg = _decoupling_cfg(load_profile("smoke"))
        selected, candidates, delta = _select_probe_target(
            eta=1.0e-2,
            shared_gain=20.0,
            noise_se=1.0e-2,
            pilot_delta=3.0e-4,
            cfg=cfg,
        )
        self.assertEqual(selected["target_delta_beta"], 3.0e-2)
        self.assertFalse(candidates[0]["resolved_against_pilot_noise"])
        self.assertTrue(selected["resolved_against_pilot_noise"])
        self.assertTrue(selected["inferential_scales_self_certified"])
        self.assertTrue(selected["reachable_in_control_budget"])
        self.assertAlmostEqual(delta, 3.0e-2 / 40.0)

    def test_center_and_same_control_noise_do_not_redefine_paired_target(self) -> None:
        cfg = _decoupling_cfg(load_profile("smoke"))
        selected, candidates, _ = _select_probe_target(
            eta=1.0e-2,
            shared_gain=20.0,
            noise_se=1.0e-2,
            pilot_delta=3.0e-4,
            cfg=cfg,
            center_beta_se=1.8e-2,
            same_control_beta_floor=4.5e-2,
        )
        self.assertEqual(selected["target_delta_beta"], 3.0e-2)
        self.assertFalse(candidates[1]["resolved_against_center_noise"])
        self.assertFalse(candidates[1]["clears_same_control_floor"])
        self.assertFalse(selected["resolved_against_center_noise"])
        self.assertFalse(selected["clears_same_control_floor"])

    def test_inferential_step_is_not_raised_to_the_pilot_scale(self) -> None:
        cfg = _decoupling_cfg(load_profile("smoke"))
        pilot_delta = 5.0e-5
        selected, _, delta = _select_probe_target(
            eta=1.0e-3,
            shared_gain=100.0,
            noise_se=1.0e-3,
            pilot_delta=pilot_delta,
            cfg=cfg,
        )
        expected = selected["target_delta_beta"] / (2.0 * 100.0)
        self.assertTrue(selected["inferential_scales_self_certified"])
        self.assertTrue(selected["predicted_target_ratio_supported"])
        self.assertTrue(selected["reachable_in_control_budget"])
        self.assertAlmostEqual(delta, expected)
        self.assertLess(
            min(cfg["fisher_probe_scales"]) * delta,
            pilot_delta,
        )

    def test_inferential_budget_clips_without_a_pilot_floor(self) -> None:
        cfg = _decoupling_cfg(load_profile("smoke"))
        selected, _, _ = _select_probe_target(
            eta=1.0e-3,
            shared_gain=5000.0,
            noise_se=1.0e-3,
            pilot_delta=5.0e-5,
            cfg=cfg,
        )
        self.assertTrue(selected["control_delta_clipped_to_inferential_budget"])
        self.assertTrue(selected["predicted_target_ratio_supported"])
        self.assertEqual(selected["target_delta_beta"], 3.0e-2)

    def test_unresolved_pilot_selects_registered_fallback(self) -> None:
        cfg = _decoupling_cfg(load_profile("smoke"))
        eta = 1.0e-3
        selected, _, delta = _select_probe_target(
            eta=eta,
            shared_gain=float("nan"),
            noise_se=float("inf"),
            pilot_delta=cfg["probe_pilot_relative_deltas"][-1] * eta,
            cfg=cfg,
            pilot_response_resolved=False,
        )
        self.assertTrue(selected["inferential_fallback_used"])
        self.assertTrue(selected["reachable_in_control_budget"])
        self.assertAlmostEqual(
            delta, cfg["probe_fallback_primary_relative_delta"] * eta
        )

    def test_pilot_escalates_past_zero_signal_and_stops_when_resolved(self) -> None:
        cfg = _decoupling_cfg(load_profile("smoke"))
        eta = 1.0e-3
        state = {
            "eta_g": eta,
            "tau_measurement_samples": [
                np.asarray(time_constants_for_beta(
                    0.5, 256, cfg["tau_min"], cfg["tau_max"]
                ))
                for _ in range(cfg["measurement_blocks"])
            ],
        }

        def fake_probe(_state, _cfg, _device, _eta, delta, _seed):
            resolved = delta > 0.03 * eta
            beta_minus = 0.52 if resolved else 0.5
            beta_plus = 0.48 if resolved else 0.5
            def branch(beta):
                return {
                    "beta_hat": beta,
                    "tau_gelr": np.asarray(time_constants_for_beta(
                        beta, 512, cfg["tau_min"], cfg["tau_max"]
                    )),
                    "measurement_stationary": True,
                }
            return {
                "minus": branch(beta_minus),
                "center": branch(0.5),
                "plus": branch(beta_plus),
                "delta_beta": beta_plus - beta_minus,
                "symmetric_kl": 0.0,
            }

        with patch(
            "rstlib.experiments.decoupling_rnn._central_probe", side_effect=fake_probe
        ) as central_probe:
            plan = _checkpoint_probe_calibration(
                state, cfg, None, [11, 13, 17]
            )
        self.assertTrue(plan["pilot_response_resolved"])
        self.assertEqual(plan["pilot_selected_scale_index"], 1)
        self.assertEqual(plan["pilot_num_scales_attempted"], 2)
        self.assertEqual(central_probe.call_count, 6)
        self.assertTrue(plan["outcome_neutral_response_execution"])

    def test_control_offsets_have_fixed_variance_and_zero_mean(self) -> None:
        offsets = _centered_offsets(8, 0.03)
        self.assertAlmostEqual(float(np.mean(offsets)), 0.0, places=12)
        self.assertAlmostEqual(float(np.sqrt(np.mean(offsets**2))), 0.03, places=12)

    def test_same_control_floor_diagnoses_fixed_placement_target(self) -> None:
        cfg = _decoupling_cfg(load_profile("smoke"))
        cfg["measurement_blocks"] = 4
        beta_windows = (
            [0.400] * 3 + [0.415] * 3 + [0.385] * 3 + [0.405] * 3
        )
        state = {
            "tau_measurement_samples": [
                np.asarray(time_constants_for_beta(
                    beta, 256, cfg["tau_min"], cfg["tau_max"]
                ))
                for beta in beta_windows
            ]
        }
        diagnostic = _same_control_response_floor(state, cfg)
        self.assertGreater(diagnostic["beta_floor"], 0.0)
        self.assertEqual(
            diagnostic["probe_target"], cfg["fisher_probe_target_delta_beta"]
        )
        self.assertEqual(
            diagnostic["placement_target"], cfg["placement_target_delta_beta"]
        )
        self.assertAlmostEqual(
            diagnostic["placement_resolution_floor"],
            cfg["response_beta_floor_multiplier"] * diagnostic["beta_floor"],
        )
        self.assertFalse(diagnostic["placement_target_resolved"])
        self.assertGreater(diagnostic["num_block_pairs"], 0)

    def test_beta_and_uncertainty_use_pooled_stationary_spectra(self) -> None:
        cfg = _decoupling_cfg(load_profile("smoke"))
        cfg["measurement_blocks"] = 4
        snapshots = [
            np.asarray(time_constants_for_beta(
                beta, 512, cfg["tau_min"], cfg["tau_max"]
            ))
            for beta in (0.42, 0.42, 0.40, 0.40, 0.38, 0.38, 0.36, 0.36)
        ]
        pooled = _beta_from_pooled_spectrum(np.concatenate(snapshots), cfg)
        blocks = _block_pooled_beta_estimates(snapshots, cfg)
        self.assertEqual(blocks.size, 4)
        self.assertTrue(np.isfinite(pooled))
        self.assertTrue(np.all(np.isfinite(blocks)))
        self.assertGreater(float(np.std(blocks)), 0.0)

    def test_stationarity_separates_fluctuation_from_resolved_drift(self) -> None:
        fluctuating = np.array([0.34, 0.38, 0.32, 0.37, 0.33, 0.36])
        diagnostic = _stationarity_diagnostics(fluctuating, 0.10, 2.5)
        self.assertTrue(diagnostic["stationary"])
        self.assertGreater(diagnostic["relative_span"], 0.10)

        drifting = np.linspace(0.50, 0.35, 8) + np.array(
            [0.0, 0.002, -0.001, 0.001, -0.002, 0.001, 0.0, -0.001]
        )
        diagnostic = _stationarity_diagnostics(drifting, 0.10, 2.5)
        self.assertFalse(diagnostic["stationary"])
        self.assertGreater(diagnostic["relative_fitted_drift"], 0.10)

    def test_slope_identity_recovers_gamma(self) -> None:
        p, gamma = 1.2, 2.6
        rows = []
        for beta in (0.2, 0.3, 0.45, 0.7):
            rows.append({
                "valid_point": 1,
                "beta_hat": beta,
                "directional_gain": beta**p,
                "directional_gain_log_eta": beta**p,
                "fisher_direct": beta ** (-gamma),
                "maintenance_load": beta ** (2.0 * p - gamma),
                "tail_scaling_valid": 1,
            })
        out = _slopes(rows)
        self.assertAlmostEqual(out["p"], p, places=10)
        self.assertAlmostEqual(out["gamma_direct"], gamma, places=10)
        self.assertAlmostEqual(out["gamma_indirect"], gamma, places=10)

    def test_gamma_fit_excludes_finite_support_points(self) -> None:
        rows = []
        for beta in (0.2, 0.3, 0.45, 0.7):
            rows.append({
                "valid_point": 1,
                "tail_scaling_valid": 0,
                "beta_hat": beta,
                "directional_gain": beta,
                "directional_gain_log_eta": beta,
                "fisher_sectional": beta ** -2.0,
                "fisher_direct": beta ** -2.0,
                "maintenance_load": 1.0,
            })
        out = _slopes(rows)
        self.assertTrue(np.isfinite(out["sectional_fisher_slope"]))
        self.assertTrue(np.isnan(out["gamma_direct"]))
        self.assertTrue(np.isnan(out["gamma_indirect"]))
        self.assertEqual(out["n_tail_valid"], 0)

    def test_center_tail_gamma_does_not_require_a_valid_eta_section(self) -> None:
        rows = []
        for beta in (0.2, 0.3, 0.45, 0.7):
            rows.append({
                "beta_hat": beta,
                "center_fisher_valid": 1,
                "sectional_fisher_valid": 0,
                "fisher_center_tail": beta ** -2.5,
                "fisher_sectional": 100.0,
                "tail_scaling_valid": 1,
                "sectional_tail_scaling_valid": 0,
            })
        out = _slopes(rows)
        self.assertAlmostEqual(out["gamma_center"], 2.5, places=10)
        self.assertTrue(np.isnan(out["gamma_sectional"]))
        self.assertEqual(out["n_center_fisher_valid"], 4)
        self.assertEqual(out["n_sectional_fisher_valid"], 0)

    def test_fisher_probe_is_separate_from_maintenance_perturbations(self) -> None:
        cfg = _decoupling_cfg(load_profile("smoke"))
        fisher, db = 12.0, 5.0e-3
        secondary_db = 0.5 * db
        control_deltas = np.asarray([2.0e-4, 3.0e-4, 4.0e-4, 5.0e-4])
        planted_gain = 20.0
        fisher_probe_pairs = []
        for delta in control_deltas:
            beta_minus = 0.4 + planted_gain * delta
            beta_plus = 0.4 - planted_gain * delta
            center = {"tau_gelr": np.asarray(time_constants_for_beta(
                0.4, 512, cfg["tau_min"], cfg["tau_max"]
            ))}
            fisher_probe_pairs.append({
                "delta_control": float(delta),
                "minus": {"tau_gelr": np.asarray(time_constants_for_beta(
                    beta_minus, 512, cfg["tau_min"], cfg["tau_max"]
                ))},
                "center": center,
                "plus": {"tau_gelr": np.asarray(time_constants_for_beta(
                    beta_plus, 512, cfg["tau_min"], cfg["tau_max"]
                ))},
            })
        operation = {
            "eta_g": 1.0e-3,
            "baseline_beta": 0.4,
            "probe_precision_calibrated": True,
            "pilot_gain": planted_gain,
            "pilot_delta_beta_standard_error": 1.0e-3,
            "pilot_broadening_fraction": 1.0,
            "shared_primary_control_delta": control_deltas[-1],
            "directional_derivative": -3.0,
            "directional_gain": 3.0,
            "directional_gain_log_eta": 0.03,
            "gain_rms": 3.0,
            "placement_effort": 1.0e-4,
            "placement_effort_log_eta": 1.0e-2,
            "placement_success": 1.0,
            "response_asymmetry": 0.0,
            "response_asymmetry_ratio": 0.0,
            "probe_linearity_error": 0.1,
            "probe_control_delta": 2.0e-5,
            "probe_relative_delta": 0.05,
            "probe_delta_beta": db,
            "probe_target_ratio": 1.0,
            "same_control_beta_floor": 1.0e-3,
            "fisher_probe_target_delta_beta": db,
            "placement_target_delta_beta": 7.5e-3,
            "placement_target_within_local_probe_budget": True,
            "placement_probe_control_delta": 2.5e-3,
            "placement_probe_relative_delta": 0.05,
            "placement_probe_delta_beta": -1.5e-2,
            "fisher_quadraticity_error": 0.0,
            "secondary_to_primary_kl_ratio": 0.25,
            "expected_secondary_to_primary_kl_ratio": 0.25,
            "fisher_delta_betas": np.array([0.002, 0.003, 0.004, db]),
            "fisher_symmetric_kls": 0.5 * fisher * np.array([
                0.002, 0.003, 0.004, db
            ]) ** 2,
            "response_control_spans": np.array([0.001, 0.002, 0.003, 0.004]),
            "response_delta_betas": np.array([-0.003, -0.006, -0.009, -0.012]),
            "fisher_probe_pairs": fisher_probe_pairs,
            "operational_center": fisher_probe_pairs[0]["center"],
            "fisher_direct": fisher,
            "fisher_secondary": fisher,
            "fisher_fit_intercept": 0.0,
            "fisher_fit_r_squared": 1.0,
            "fisher_fit_noise_fraction": 0.0,
            "fisher_fit_num_scales": 4,
            "secondary_fisher_delta_betas": np.array([secondary_db]),
            "secondary_fisher_symmetric_kls": np.array([
                0.5 * fisher * secondary_db**2
            ]),
            # Deliberately unrelated maintenance response: it must affect the load,
            # not the dedicated Fisher estimate.
            "maintenance_delta_betas": np.array([1.0e-6, -1.0e-6]),
            "maintenance_symmetric_kls": np.array([0.1, 0.1]),
            "maintenance_control_offsets": np.array([-5.0e-6, 5.0e-6]),
            "maintenance_load": 5.0,
            "native_maintenance_load": 0.2,
            "n_resolved_fisher_pairs": 4,
            "n_resolved_secondary_fisher_pairs": 1,
            "n_resolved_maintenance_pairs": 0,
            "min_branch_support_fraction": 0.95,
            "max_branch_boundary_hit_fraction": 0.0,
            "max_branch_lambda_ratio": 2.0,
            "max_branch_frozen_fraction": 0.1,
            "branch_active_mask_fallback": False,
            "branch_stationary_fraction": 1.0,
            "probe_branches_stationary": True,
            "branch_censoring_fraction": 0.0,
            "median_branch_equilibration_steps": 300.0,
            "median_branch_censoring_steps": float("nan"),
            "max_branch_stationarity_rel_drift": 0.0,
            "max_branch_stationarity_trend_t": 0.0,
            "n_branch_diagnostics": 1,
        }
        expected = _pooled_checkpoint_probe_fit(
            [operation, operation, operation], cfg
        )
        result = _aggregate_operations([operation, operation, operation], cfg)
        self.assertTrue(np.isfinite(result["fisher_direct"]))
        self.assertGreater(result["fisher_direct"], 0.0)
        self.assertAlmostEqual(
            result["fisher_direct"], expected["fisher"]["fisher"], places=12
        )
        self.assertAlmostEqual(
            result["directional_gain"], expected["gain"]["gain"], places=12
        )
        self.assertAlmostEqual(result["fisher_secondary"], fisher, places=12)
        self.assertNotAlmostEqual(result["fisher_direct"], 0.2, places=6)
        self.assertEqual(result["n_resolved_fisher_pairs"], 12)
        self.assertEqual(result["n_resolved_secondary_fisher_pairs"], 3)
        self.assertEqual(result["n_resolved_maintenance_pairs"], 0)
        self.assertAlmostEqual(result["fisher_sectional_probe_std"], 0.0)
        self.assertEqual(result["probe_replicates_used"], 3)
        self.assertAlmostEqual(result["fisher_sectional_probe_fold_range"], 1.0)
        self.assertTrue(result["center_law_reproducible"])
        self.assertAlmostEqual(result["center_to_center_kl_load_max"], 0.0)
        self.assertTrue(np.isfinite(result["operational_beta"]))

    def test_censored_pair_is_structurally_excluded_from_pooled_fit(self) -> None:
        cfg = _decoupling_cfg(load_profile("smoke"))
        operations = []
        for replica in range(3):
            pairs = []
            for index, delta in enumerate((1.0e-4, 2.0e-4, 3.0e-4, 4.0e-4)):
                minus = {
                    "tau_gelr": np.asarray(time_constants_for_beta(
                        0.45 + 10.0 * delta,
                        256,
                        cfg["tau_min"],
                        cfg["tau_max"],
                    )),
                    "measurement_stationary": True,
                    "equilibration_censored": False,
                }
                center = {
                    "tau_gelr": np.asarray(time_constants_for_beta(
                        0.45, 256, cfg["tau_min"], cfg["tau_max"]
                    )),
                    "measurement_stationary": True,
                    "equilibration_censored": False,
                }
                plus = {
                    "tau_gelr": np.asarray(time_constants_for_beta(
                        0.45 - 10.0 * delta,
                        256,
                        cfg["tau_min"],
                        cfg["tau_max"],
                    )),
                    "measurement_stationary": True,
                    "equilibration_censored": replica == 1 and index == 2,
                }
                pairs.append({
                    "delta_control": delta,
                    "minus": minus,
                    "center": center,
                    "plus": plus,
                })
            operations.append({"fisher_probe_pairs": pairs})

        fit = _pooled_checkpoint_probe_fit(operations, cfg)
        self.assertFalse(fit["gain"]["resolved"])
        self.assertFalse(fit["fisher"]["resolved"])
        self.assertTrue(np.isnan(fit["fisher"]["fisher"]))

    def test_gamma_status_distinguishes_response_and_support_failures(self) -> None:
        self.assertEqual(
            _gamma_status({"n_valid": 0, "n_tail_valid": 0, "gamma_direct": np.nan}, 3),
            "blocked_by_insufficient_center_fisher_points",
        )
        self.assertEqual(
            _gamma_status({"n_valid": 4, "n_tail_valid": 0, "gamma_direct": np.nan}, 3),
            "blocked_by_finite_support",
        )
        self.assertEqual(
            _gamma_status({"n_valid": 4, "n_tail_valid": 4, "gamma_direct": np.nan}, 3),
            "unresolved",
        )
        self.assertEqual(
            _gamma_status({"n_valid": 4, "n_tail_valid": 4, "gamma_direct": 2.4}, 3),
            "estimable",
        )

    def test_actuator_calibration_requires_span_stationarity_and_no_clipping(self) -> None:
        cfg = _decoupling_cfg(load_profile("smoke"))
        rows = []
        for eta, beta in zip(np.geomspace(2e-5, 2e-3, 5), np.linspace(0.8, 0.3, 5)):
            rows.append({
                "eta_g": eta,
                "beta_hat": beta,
                "beta_stationary_fraction": 1.0,
                "branch_stationary_fraction": 1.0,
                "boundary_hit_fraction": 0.0,
                "max_branch_boundary_hit_fraction": 0.0,
            })
        diagnostic = _actuator_calibration(rows, cfg)
        self.assertTrue(diagnostic["calibrated"])
        self.assertEqual(diagnostic["status"], "calibrated")
        self.assertEqual(diagnostic["candidate_interior_window"]["num_points"], 5)

        rows[-1]["boundary_hit_fraction"] = 0.5
        diagnostic = _actuator_calibration(rows, cfg)
        self.assertFalse(diagnostic["calibrated"])
        self.assertEqual(diagnostic["status"], "support_limited")

    def test_actuator_calibration_requires_stationary_response_branches(self) -> None:
        cfg = _decoupling_cfg(load_profile("smoke"))
        rows = []
        for eta, beta in zip(np.geomspace(2e-5, 2e-3, 5), np.linspace(0.8, 0.3, 5)):
            rows.append({
                "eta_g": eta,
                "beta_hat": beta,
                "beta_stationary_fraction": 1.0,
                "branch_stationary_fraction": 1.0,
                "boundary_hit_fraction": 0.0,
                "max_branch_boundary_hit_fraction": 0.0,
            })
        rows[0]["branch_stationary_fraction"] = 0.0
        rows[1]["branch_stationary_fraction"] = 0.0
        diagnostic = _actuator_calibration(rows, cfg)
        self.assertFalse(diagnostic["calibrated"])
        self.assertEqual(diagnostic["status"], "nonstationary")

    def test_precalibrated_controls_use_realized_beta_span_not_raw_eta_width(self) -> None:
        cfg = _decoupling_cfg(load_profile("smoke"))
        cfg["stationarity_calibration"] = "certified-summary.json"
        cfg["knob_values"] = [1.2e-3, 1.5e-3, 1.8e-3]
        rows = []
        for eta, beta in zip(cfg["knob_values"], (0.82, 0.70, 0.56)):
            rows.append({
                "eta_g": eta,
                "beta_hat": beta,
                "beta_stationary_fraction": 1.0,
                "branch_stationary_fraction": 1.0,
                "boundary_hit_fraction": 0.0,
                "max_branch_boundary_hit_fraction": 0.0,
            })
        diagnostic = _actuator_calibration(rows, cfg)
        self.assertTrue(diagnostic["calibrated"])
        self.assertFalse(diagnostic["eta_span_gate_applied"])
        self.assertEqual(
            diagnostic["control_span_basis"], "realized_beta_span_and_ordering"
        )

    def test_spectral_stationarity_detects_transverse_drift(self) -> None:
        cfg = _decoupling_cfg(load_profile("smoke"))
        stable = [np.geomspace(1.0, 100.0, 64) for _ in range(12)]
        stable_result = _spectral_window_diagnostics(stable, cfg)
        self.assertTrue(stable_result["stationary"])

        drifting = [
            np.geomspace(1.0, 100.0 * (1.0 + 0.25 * index), 64)
            for index in range(12)
        ]
        drift_result = _spectral_window_diagnostics(drifting, cfg)
        self.assertFalse(drift_result["stationary"])
        self.assertGreater(drift_result["max_relative_fitted_drift"], 0.03)

    def test_response_averages_windows_but_native_load_keeps_blocks(self) -> None:
        cfg = _decoupling_cfg(load_profile("smoke"))
        cfg["kl_method"] = "histogram"
        cfg["kl_bins"] = 8
        cfg["measurement_blocks"] = 2
        slow = np.geomspace(20.0, 100.0, 32)
        fast = np.geomspace(1.0, 5.0, 32)
        a = {
            "tau_gelr": np.concatenate([slow, fast]),
            "tau_measurement_samples": [slow, fast],
            "beta_measurement_samples": np.asarray([0.4, 0.4]),
        }
        b = {
            "tau_gelr": np.concatenate([fast, slow]),
            "tau_measurement_samples": [fast, slow],
            "beta_measurement_samples": np.asarray([0.4, 0.4]),
        }
        self.assertAlmostEqual(_paired_kl(cfg, a, b), 0.0, places=12)
        self.assertGreater(_paired_native_kl(cfg, a, b), 0.1)

    def test_checkpoint_record_uses_its_own_measured_beta(self) -> None:
        cfg = _decoupling_cfg(load_profile("smoke"))
        baseline = {
            "beta_hat": 0.37,
            "tau_gelr": np.asarray([1.2, 2.0, 4.0, 8.0]),
            "effective_rank": 5.0,
            "base_final_loss": 0.1,
            "lambda_ratio": 2.0,
            "lambda_ratio_raw": 2.0,
            "frozen_fraction": 0.1,
            "active_mask_fallback": False,
            "support_fraction": 0.95,
            "boundary_hit_fraction": 0.0,
            "beta_stationary": True,
            "beta_stationarity_rel_span": 0.01,
            "beta_stationarity_rel_drift": 0.01,
            "beta_stationarity_trend_t": 0.2,
        }
        record = _checkpoint_record(
            baseline, {}, cfg, eta_g=1e-3, eta_index=2,
            checkpoint_index=1, seed=123,
        )
        self.assertEqual(record["beta_hat"], baseline["beta_hat"])
        self.assertEqual(record["checkpoint_seed"], 123)

    def test_checkpoint_record_uses_the_inferential_center_coordinate(self) -> None:
        cfg = _decoupling_cfg(load_profile("smoke"))
        baseline_tau = np.asarray(time_constants_for_beta(
            0.55, 512, cfg["tau_min"], cfg["tau_max"]
        ))
        center_tau = np.asarray(time_constants_for_beta(
            0.35, 1536, cfg["tau_min"], cfg["tau_max"]
        ))
        baseline = {
            "beta_hat": _beta_from_pooled_spectrum(baseline_tau, cfg),
            "tau_gelr": baseline_tau,
            "effective_rank": 5.0,
            "base_final_loss": 0.1,
            "lambda_ratio": 2.0,
            "lambda_ratio_raw": 2.0,
            "frozen_fraction": 0.1,
            "active_mask_fallback": False,
            "support_fraction": 0.95,
            "boundary_hit_fraction": 0.0,
            "beta_stationary": True,
            "beta_stationarity_rel_span": 0.01,
            "beta_stationarity_rel_drift": 0.01,
            "beta_stationarity_trend_t": 0.2,
        }
        operation = {
            "operational_tau": center_tau,
            "operational_beta": _beta_from_pooled_spectrum(center_tau, cfg),
            "operational_beta_resolved": True,
            "center_law_reproducible": True,
        }
        record = _checkpoint_record(
            baseline, operation, cfg, eta_g=1e-3, eta_index=2,
            checkpoint_index=1, seed=123,
        )
        self.assertAlmostEqual(record["beta_hat"], operation["operational_beta"])
        self.assertAlmostEqual(record["baseline_beta_hat"], baseline["beta_hat"])
        self.assertEqual(
            record["beta_estimator_scope"], "pooled_inferential_center_laws"
        )
        self.assertNotEqual(record["baseline_to_operational_beta_shift"], 0.0)

    def test_checkpoint_record_reports_canonical_section_alignment(self) -> None:
        cfg = _decoupling_cfg(load_profile("smoke"))
        center_tau = np.asarray(time_constants_for_beta(
            0.4, 4096, cfg["tau_min"], cfg["tau_max"]
        ))
        beta = _beta_from_pooled_spectrum(center_tau, cfg)
        baseline = {
            "beta_hat": beta,
            "tau_gelr": center_tau,
            "effective_rank": 5.0,
            "base_final_loss": 0.1,
            "lambda_ratio": 2.0,
            "lambda_ratio_raw": 2.0,
            "frozen_fraction": 0.1,
            "active_mask_fallback": False,
            "support_fraction": 0.95,
            "boundary_hit_fraction": 0.0,
            "beta_stationary": True,
            "beta_stationarity_rel_span": 0.01,
            "beta_stationarity_rel_drift": 0.01,
            "beta_stationarity_trend_t": 0.2,
        }
        operation = {
            "operational_tau": center_tau,
            "operational_beta": beta,
            "operational_beta_replicates": 3,
            "center_law_reproducible": True,
            "center_stationary_fraction": 1.0,
            "center_min_support_fraction": 0.95,
            "center_max_boundary_hit_fraction": 0.0,
            "center_max_lambda_ratio": 2.0,
            "center_max_frozen_fraction": 0.1,
            "center_active_mask_fallback": False,
            "fisher_direct": truncated_pareto_fisher(
                beta, cfg["tau_min"], cfg["tau_max"]
            ),
            "n_resolved_fisher_pairs": 4,
            "probe_target_ratio": 1.0,
            "min_fisher_fit_num_scales": 4,
            "fisher_fit_replicates": 3,
            "max_fisher_quadraticity_error": 0.1,
            "fisher_sectional_probe_fold_range": 1.2,
            "response_branches_executed": True,
            "probe_scale_ladder_within_control_budget": True,
            "inferential_probe_ladder_complete": True,
            "probe_stationary_fraction": 1.0,
            "min_branch_support_fraction": 0.95,
            "max_branch_boundary_hit_fraction": 0.0,
            "max_branch_lambda_ratio": 2.0,
            "max_branch_frozen_fraction": 0.1,
            "branch_active_mask_fallback": False,
            "branch_stationary_fraction": 1.0,
        }
        record = _checkpoint_record(
            baseline, operation, cfg, eta_g=1e-3, eta_index=0,
            checkpoint_index=0, seed=11,
        )
        self.assertTrue(record["canonical_center_family_aligned"])
        self.assertTrue(record["canonical_center_information_aligned"])
        self.assertTrue(record["canonical_section_aligned"])
        self.assertTrue(record["center_fisher_valid"])
        self.assertTrue(record["sectional_fisher_valid"])
        self.assertTrue(record["canonical_section_valid"])
        self.assertAlmostEqual(
            record["sectional_to_canonical_information_ratio"], 1.0
        )

    def test_resolved_config_contains_runtime_defaults(self) -> None:
        config = resolved_config(load_profile("smoke"))
        self.assertEqual(config["kl_method"], "kde")
        self.assertGreaterEqual(config["probe_replicates_per_checkpoint"], 3)
        self.assertGreater(config["base_train_steps"], 1200)
        self.assertGreaterEqual(config["measurement_snapshots"], 12)
        self.assertGreaterEqual(config["measurement_blocks"], 4)
        self.assertEqual(
            config["fisher_probe_target_ladder"], [0.015, 0.03, 0.05, 0.075]
        )
        self.assertGreater(config["bootstrap"], 0)

    def test_selection_checkpoint_fingerprint_ignores_response_only_changes(self) -> None:
        cfg = _decoupling_cfg(load_profile("smoke"))
        base = _selection_checkpoint_fingerprint(cfg, 1.0e-3, 17)
        response_changed = dict(cfg)
        response_changed["probe_fallback_primary_relative_delta"] = 0.08
        self.assertEqual(
            base,
            _selection_checkpoint_fingerprint(
                response_changed, 1.0e-3, 17
            ),
        )
        state_changed = dict(cfg)
        state_changed["learning_rate"] *= 0.5
        self.assertNotEqual(
            base,
            _selection_checkpoint_fingerprint(state_changed, 1.0e-3, 17),
        )

    def test_selection_checkpoint_round_trip_restores_model_and_optimizer(self) -> None:
        cfg = _decoupling_cfg(load_profile("smoke"))
        cfg.update({"hidden_size": 8, "input_dim": 2})
        seed = 17
        torch = _torch()
        device = torch.device("cpu")
        model = _build_free_gate_rnn(
            cfg["input_dim"], cfg["hidden_size"], cfg["recurrent_scale"],
            cfg["gate_bias_spread"], device, seed,
            gate_init=cfg["gate_init"], tau_init_max=cfg["tau_init_max"],
            gate_input_scale=cfg["gate_input_scale"],
            gate_recurrent_scale=cfg["gate_recurrent_scale"],
        )
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=cfg["learning_rate"],
            weight_decay=cfg["weight_decay"],
        )
        baseline = {
            "model": model,
            "optimizer": optimizer,
            "active_mask": np.ones(cfg["hidden_size"], dtype=bool),
            "beta_hat": 0.4,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            fingerprint = _save_selection_checkpoint(
                path, baseline, cfg, 1.0e-3, seed
            )
            restored, status, restored_fingerprint = _load_selection_checkpoint(
                path, cfg, device, 1.0e-3, seed
            )
        self.assertEqual(status, "reused")
        self.assertEqual(restored_fingerprint, fingerprint)
        self.assertAlmostEqual(restored["beta_hat"], 0.4)
        np.testing.assert_array_equal(restored["active_mask"], True)
        for expected, actual in zip(
            model.parameters(), restored["model"].parameters()
        ):
            self.assertTrue(torch.equal(expected, actual))

    def test_validity_gates_reject_support_and_sandwich_failures(self) -> None:
        cfg = _decoupling_cfg(load_profile("smoke"))
        row = {
            "beta_hat": 0.5,
            "base_final_loss": 0.1,
            "effective_rank": 5.0,
            "beta_stationary_fraction": 1.0,
            "support_fraction": 0.95,
            "min_branch_support_fraction": 0.95,
            "boundary_hit_fraction": 0.0,
            "max_branch_boundary_hit_fraction": 0.0,
            "lambda_ratio": 2.0,
            "max_branch_lambda_ratio": 3.0,
            "frozen_fraction": 0.1,
            "max_branch_frozen_fraction": 0.2,
            "active_mask_fallback": 0,
            "branch_active_mask_fallback": 0,
            "branch_stationary_fraction": 1.0,
            "probe_stationary_fraction": 1.0,
            "probe_precision_calibrated": True,
            "n_resolved_fisher_pairs": 2,
            "n_resolved_secondary_fisher_pairs": 2,
            "probe_linearity_error": 0.1,
            "probe_target_ratio": 1.0,
            "directional_gain": 0.2,
            "fisher_direct": 8.0,
            "fisher_secondary": 8.5,
            "max_fisher_quadraticity_error": 0.1,
            "directional_gain_probe_fold_range": 1.2,
            "fisher_sectional_probe_fold_range": 1.3,
            "center_law_reproducible": True,
            "operational_beta_replicates": 3,
            "center_stationary_fraction": 1.0,
            "center_min_support_fraction": 0.95,
            "center_max_boundary_hit_fraction": 0.0,
            "center_max_lambda_ratio": 3.0,
            "center_max_frozen_fraction": 0.2,
            "center_active_mask_fallback": 0,
            "fisher_center_tail": 8.0,
            "canonical_center_family_aligned": True,
        }
        self.assertEqual(_validity_reasons(row, cfg), [])
        row["operational_beta_resolved"] = False
        row["baseline_center_law_reproducible"] = False
        row["center_law_reproducible"] = False
        center_reasons = _validity_reasons(row, cfg)
        self.assertNotIn("operational_beta_unresolved", center_reasons)
        self.assertIn(
            "baseline_to_center_law_shift_exceeds_tolerance", center_reasons
        )
        self.assertIn("center_law_not_reproducible", center_reasons)
        row["operational_beta_resolved"] = True
        row["baseline_center_law_reproducible"] = True
        row["center_law_reproducible"] = True
        row["support_fraction"] = 0.2
        row["lambda_ratio"] = 100.0
        reasons = _validity_reasons(row, cfg)
        self.assertIn("baseline_support_low", reasons)
        self.assertIn("baseline_lambda_ratio_high", reasons)

    def test_fisher_failure_does_not_invalidate_directional_gain(self) -> None:
        cfg = _decoupling_cfg(load_profile("smoke"))
        row = {
            "beta_hat": 0.5,
            "base_final_loss": 0.1,
            "effective_rank": 5.0,
            "beta_stationary_fraction": 1.0,
            "support_fraction": 0.95,
            "min_branch_support_fraction": 0.95,
            "boundary_hit_fraction": 0.0,
            "max_branch_boundary_hit_fraction": 0.0,
            "lambda_ratio": 2.0,
            "max_branch_lambda_ratio": 3.0,
            "frozen_fraction": 0.1,
            "max_branch_frozen_fraction": 0.2,
            "active_mask_fallback": 0,
            "branch_active_mask_fallback": 0,
            "branch_stationary_fraction": 1.0,
            "probe_stationary_fraction": 1.0,
            "probe_precision_calibrated": True,
            "n_resolved_fisher_pairs": 4,
            "probe_linearity_error": 0.1,
            "probe_target_ratio": 1.0,
            "directional_gain": 0.2,
            "directional_gain_probe_fold_range": 1.2,
            "fisher_direct": 8.0,
            "min_fisher_fit_num_scales": 4,
            "min_fisher_fit_r_squared": 0.1,
            "max_fisher_fit_noise_fraction": 0.1,
            "fisher_sectional_probe_fold_range": 1.3,
        }
        self.assertEqual(_gain_validity_reasons(row, cfg), [])
        self.assertIn(
            "fisher_quadratic_fit_poor",
            _sectional_fisher_validity_reasons(row, cfg),
        )
        row.update({
            "center_law_reproducible": True,
            "operational_beta_replicates": 3,
            "center_stationary_fraction": 1.0,
            "center_min_support_fraction": 0.95,
            "center_max_boundary_hit_fraction": 0.0,
            "center_max_lambda_ratio": 3.0,
            "center_max_frozen_fraction": 0.2,
            "center_active_mask_fallback": 0,
            "fisher_center_tail": 8.0,
            "canonical_center_family_aligned": True,
        })
        self.assertEqual(_center_fisher_validity_reasons(row, cfg), [])
        self.assertEqual(_fisher_validity_reasons(row, cfg), [])

    def test_linearized_effort_is_separate_from_direct_placement(self) -> None:
        cfg = _decoupling_cfg(load_profile("smoke"))
        row = {
            "beta_hat": 0.5,
            "base_final_loss": 0.1,
            "effective_rank": 5.0,
            "beta_stationary_fraction": 1.0,
            "support_fraction": 0.95,
            "min_branch_support_fraction": 0.95,
            "boundary_hit_fraction": 0.0,
            "max_branch_boundary_hit_fraction": 0.0,
            "lambda_ratio": 2.0,
            "max_branch_lambda_ratio": 3.0,
            "frozen_fraction": 0.1,
            "max_branch_frozen_fraction": 0.2,
            "active_mask_fallback": 0,
            "branch_active_mask_fallback": 0,
            "branch_stationary_fraction": 1.0,
            "probe_stationary_fraction": 1.0,
            "probe_precision_calibrated": True,
            "probe_linearity_error": 0.1,
            "probe_target_ratio": 1.0,
            "directional_gain": 0.2,
            "directional_gain_probe_fold_range": 1.2,
            "placement_effort": 0.0375,
            "placement_effort_log_eta": 37.5,
            "placement_target_within_local_probe_budget": True,
            "placement_branches_executed": False,
            "placement_target_resolved_against_native_floor": False,
            "placement_probe_executed": False,
            "placement_success": float("nan"),
        }
        self.assertEqual(_placement_effort_validity_reasons(row, cfg), [])
        direct_reasons = _direct_placement_validity_reasons(row, cfg)
        self.assertIn("placement_branches_not_executed", direct_reasons)
        self.assertIn("fixed_placement_target_below_native_floor", direct_reasons)

    def test_preflight_stub_is_excluded_from_point_response_diagnostics(self) -> None:
        diagnostics = _response_point_diagnostics([
            {
                "response_branches_executed": 1,
                "response_max_branch_boundary_hit_fraction": 0.01,
                "response_branch_stationary_fraction": 1.0,
                "response_branch_censoring_fraction": 0.0,
                "median_branch_equilibration_steps": 300.0,
            },
            {
                "response_branches_executed": 0,
                "response_max_branch_boundary_hit_fraction": float("inf"),
                "response_branch_stationary_fraction": 0.0,
                "response_branch_censoring_fraction": 1.0,
                "median_branch_equilibration_steps": float("nan"),
            },
        ])
        self.assertEqual(diagnostics["num_response_executed_checkpoints"], 1)
        self.assertAlmostEqual(
            diagnostics["max_branch_boundary_hit_fraction"], 0.01
        )
        self.assertAlmostEqual(diagnostics["branch_stationary_fraction"], 1.0)

    def test_ci_identifiability_is_scoped_to_contributing_controls(self) -> None:
        rows = [
            {"eta_index": 0, "beta_hat": 0.8, "gain_valid": 1, "fisher_valid": 0},
            {"eta_index": 1, "beta_hat": 0.6, "gain_valid": 1, "fisher_valid": 0},
            {"eta_index": 2, "beta_hat": 0.4, "gain_valid": 1, "fisher_valid": 0},
            {"eta_index": 3, "beta_hat": 0.3, "gain_valid": 0, "fisher_valid": 1},
        ]
        complete = lambda: {"operations": [{}, {}, {}]}
        groups = [
            [complete(), complete()],
            [complete(), complete()],
            [complete(), complete()],
            [complete(), {"operations": []}],
        ]
        self.assertTrue(_hierarchical_ci_identifiable_for(
            rows, groups, 3, lambda row: row["gain_valid"]
        ))
        self.assertFalse(_hierarchical_ci_identifiable_for(
            rows, groups, 3, lambda row: row["fisher_valid"]
        ))

        two_control_rows = rows[:2]
        self.assertFalse(_hierarchical_ci_identifiable_for(
            two_control_rows, groups, 3, lambda row: row["gain_valid"]
        ))

    def test_multiscale_fit_supersedes_legacy_secondary_stencil_gate(self) -> None:
        cfg = _decoupling_cfg(load_profile("smoke"))
        row = {
            "beta_hat": 0.5,
            "base_final_loss": 0.1,
            "effective_rank": 5.0,
            "beta_stationary_fraction": 1.0,
            "support_fraction": 0.95,
            "min_branch_support_fraction": 0.95,
            "boundary_hit_fraction": 0.0,
            "max_branch_boundary_hit_fraction": 0.0,
            "lambda_ratio": 2.0,
            "max_branch_lambda_ratio": 3.0,
            "frozen_fraction": 0.1,
            "max_branch_frozen_fraction": 0.2,
            "active_mask_fallback": 0,
            "branch_active_mask_fallback": 0,
            "branch_stationary_fraction": 1.0,
            "probe_stationary_fraction": 1.0,
            "probe_precision_calibrated": True,
            "n_resolved_fisher_pairs": 4,
            "n_resolved_secondary_fisher_pairs": 0,
            "probe_linearity_error": 0.1,
            "probe_target_ratio": 1.0,
            "directional_gain": 0.2,
            "fisher_direct": 8.0,
            "fisher_secondary": float("nan"),
            "max_fisher_quadraticity_error": 0.1,
            "min_fisher_fit_num_scales": 4,
            "min_fisher_fit_r_squared": 0.99,
            "max_fisher_fit_noise_fraction": 0.05,
            "directional_gain_probe_fold_range": 1.2,
            "fisher_sectional_probe_fold_range": 1.3,
        }
        self.assertEqual(_sectional_fisher_validity_reasons(row, cfg), [])

    def test_native_baseline_gate_supersedes_legacy_trend_flags(self) -> None:
        cfg = _decoupling_cfg(load_profile("smoke"))
        row = {
            "beta_hat": 0.5,
            "base_final_loss": 0.1,
            "effective_rank": 5.0,
            "baseline_stationary_fraction": 1.0,
            "beta_stationary_fraction": 0.0,
            "spectral_stationary_fraction": 0.0,
            "support_fraction": 0.95,
            "min_branch_support_fraction": 0.95,
            "boundary_hit_fraction": 0.0,
            "max_branch_boundary_hit_fraction": 0.0,
            "lambda_ratio": 2.0,
            "max_branch_lambda_ratio": 3.0,
            "frozen_fraction": 0.1,
            "max_branch_frozen_fraction": 0.2,
            "active_mask_fallback": 0,
            "branch_active_mask_fallback": 0,
            "branch_stationary_fraction": 1.0,
            "probe_stationary_fraction": 1.0,
            "probe_precision_calibrated": True,
            "n_resolved_fisher_pairs": 2,
            "n_resolved_secondary_fisher_pairs": 2,
            "probe_linearity_error": 0.1,
            "probe_target_ratio": 1.0,
            "directional_gain": 0.2,
            "fisher_direct": 8.0,
            "fisher_secondary": 8.5,
            "max_fisher_quadraticity_error": 0.1,
            "directional_gain_probe_fold_range": 1.2,
            "fisher_sectional_probe_fold_range": 1.3,
            "center_law_reproducible": True,
            "operational_beta_replicates": 3,
            "center_stationary_fraction": 1.0,
            "center_min_support_fraction": 0.95,
            "center_max_boundary_hit_fraction": 0.0,
            "center_max_lambda_ratio": 3.0,
            "center_max_frozen_fraction": 0.2,
            "center_active_mask_fallback": 0,
            "fisher_center_tail": 8.0,
            "canonical_center_family_aligned": True,
        }
        self.assertEqual(_validity_reasons(row, cfg), [])
        row["baseline_stationary_fraction"] = 0.0
        self.assertIn(
            "baseline_spectral_law_not_stationary",
            _validity_reasons(row, cfg),
        )

    def test_validity_gate_rejects_poor_multiscale_fisher_fit(self) -> None:
        cfg = _decoupling_cfg(load_profile("smoke"))
        row = {
            "beta_hat": 0.5,
            "base_final_loss": 0.1,
            "effective_rank": 5.0,
            "beta_stationary_fraction": 1.0,
            "support_fraction": 0.95,
            "min_branch_support_fraction": 0.95,
            "boundary_hit_fraction": 0.0,
            "max_branch_boundary_hit_fraction": 0.0,
            "lambda_ratio": 2.0,
            "max_branch_lambda_ratio": 3.0,
            "frozen_fraction": 0.1,
            "max_branch_frozen_fraction": 0.2,
            "active_mask_fallback": 0,
            "branch_active_mask_fallback": 0,
            "branch_stationary_fraction": 1.0,
            "probe_stationary_fraction": 1.0,
            "probe_precision_calibrated": True,
            "n_resolved_fisher_pairs": 2,
            "n_resolved_secondary_fisher_pairs": 2,
            "probe_linearity_error": 0.1,
            "probe_target_ratio": 1.0,
            "directional_gain": 0.2,
            "fisher_direct": 8.0,
            "fisher_secondary": 80.0,
            "max_fisher_quadraticity_error": 0.9,
            "min_fisher_fit_num_scales": 4,
            "min_fisher_fit_r_squared": 0.2,
            "max_fisher_fit_noise_fraction": 0.1,
            "directional_gain_probe_fold_range": 1.2,
            "fisher_sectional_probe_fold_range": 1.3,
        }
        self.assertIn(
            "fisher_quadratic_fit_poor",
            _sectional_fisher_validity_reasons(row, cfg),
        )

    def test_validity_gate_rejects_irreproducible_probe_replicates(self) -> None:
        cfg = _decoupling_cfg(load_profile("smoke"))
        row = {
            "beta_hat": 0.5,
            "base_final_loss": 0.1,
            "effective_rank": 5.0,
            "beta_stationary_fraction": 1.0,
            "support_fraction": 0.95,
            "min_branch_support_fraction": 0.95,
            "boundary_hit_fraction": 0.0,
            "max_branch_boundary_hit_fraction": 0.0,
            "lambda_ratio": 2.0,
            "max_branch_lambda_ratio": 3.0,
            "frozen_fraction": 0.1,
            "max_branch_frozen_fraction": 0.2,
            "active_mask_fallback": 0,
            "branch_active_mask_fallback": 0,
            "branch_stationary_fraction": 1.0,
            "probe_stationary_fraction": 1.0,
            "probe_precision_calibrated": True,
            "n_resolved_fisher_pairs": 3,
            "n_resolved_secondary_fisher_pairs": 3,
            "probe_linearity_error": 0.1,
            "probe_target_ratio": 1.0,
            "directional_gain": 0.2,
            "fisher_direct": 8.0,
            "fisher_secondary": 8.5,
            "max_fisher_quadraticity_error": 0.1,
            "directional_gain_probe_fold_range": 4.0,
            "fisher_sectional_probe_fold_range": 5.0,
        }
        self.assertIn(
            "directional_gain_not_reproducible",
            _gain_validity_reasons(row, cfg),
        )
        self.assertIn(
            "fisher_not_reproducible",
            _sectional_fisher_validity_reasons(row, cfg),
        )

    def test_validity_gate_rejects_censored_probe_response(self) -> None:
        cfg = _decoupling_cfg(load_profile("smoke"))
        row = {
            "beta_hat": 0.5,
            "base_final_loss": 0.1,
            "effective_rank": 5.0,
            "beta_stationary_fraction": 1.0,
            "support_fraction": 0.95,
            "min_branch_support_fraction": 0.95,
            "boundary_hit_fraction": 0.0,
            "max_branch_boundary_hit_fraction": 0.0,
            "lambda_ratio": 2.0,
            "max_branch_lambda_ratio": 3.0,
            "frozen_fraction": 0.1,
            "max_branch_frozen_fraction": 0.2,
            "active_mask_fallback": 0,
            "branch_active_mask_fallback": 0,
            "branch_stationary_fraction": 0.9,
            "probe_stationary_fraction": 2.0 / 3.0,
            "probe_precision_calibrated": True,
            "n_resolved_fisher_pairs": 3,
            "n_resolved_secondary_fisher_pairs": 3,
            "probe_linearity_error": 0.1,
            "probe_target_ratio": 1.0,
            "directional_gain": 0.2,
            "fisher_direct": 8.0,
            "fisher_secondary": 8.5,
            "max_fisher_quadraticity_error": 0.1,
            "directional_gain_probe_fold_range": 1.2,
            "fisher_sectional_probe_fold_range": 1.3,
        }
        self.assertIn("probe_response_censored", _validity_reasons(row, cfg))

        row["probe_stationary_fraction"] = 1.0
        row["probe_precision_calibrated"] = False
        self.assertNotIn(
            "probe_precision_calibration_failed", _validity_reasons(row, cfg)
        )

    def test_signed_direction_is_diagnostic_but_zero_crossing_is_censored(self) -> None:
        cfg = _decoupling_cfg(load_profile("smoke"))
        row = {
            "beta_hat": 0.5,
            "base_final_loss": 0.1,
            "effective_rank": 5.0,
            "beta_stationary_fraction": 1.0,
            "support_fraction": 0.95,
            "min_branch_support_fraction": 0.95,
            "boundary_hit_fraction": 0.0,
            "max_branch_boundary_hit_fraction": 0.0,
            "lambda_ratio": 2.0,
            "max_branch_lambda_ratio": 3.0,
            "frozen_fraction": 0.1,
            "max_branch_frozen_fraction": 0.2,
            "active_mask_fallback": 0,
            "branch_active_mask_fallback": 0,
            "branch_stationary_fraction": 1.0,
            "probe_stationary_fraction": 1.0,
            "response_branches_executed": True,
            "inferential_probe_ladder_complete": True,
            "probe_scale_ladder_within_control_budget": True,
            "probe_linearity_error": 0.1,
            "gain_fit_r_squared": 0.99,
            "gain_fit_noise_fraction": 0.05,
            "directional_response_broadening": False,
            "directional_derivative": -0.2,
            "directional_derivative_standard_error": 0.15,
            "directional_gain": 0.2,
            "directional_gain_resolved": True,
            "directional_gain_probe_fold_range": 1.2,
        }
        self.assertEqual(_gain_validity_reasons(row, cfg), [])
        row["gain_fit_r_squared"] = 0.0
        row["gain_fit_noise_fraction"] = float("inf")
        self.assertEqual(_gain_validity_reasons(row, cfg), [])
        row["directional_gain_resolved"] = False
        self.assertIn(
            "placement_response_unresolved",
            _gain_validity_reasons(row, cfg),
        )
        row["directional_gain_probe_fold_range"] = float("inf")
        row["gain_fit_r_squared"] = 0.0
        row["gain_fit_noise_fraction"] = float("inf")
        self.assertEqual(_gain_bound_validity_reasons(row, cfg), [])

    def test_edge_attenuation_uses_unresolved_endpoint_upper_bounds(self) -> None:
        cfg = _decoupling_cfg(load_profile("smoke"))

        def endpoint_row(
            eta_index: int,
            checkpoint_index: int,
            beta: float,
            derivative: float,
            standard_error: float,
            *,
            bound_valid: bool = True,
        ) -> dict:
            return {
                "eta_index": eta_index,
                "checkpoint_index": checkpoint_index,
                "beta_hat": beta,
                "directional_derivative": derivative,
                "directional_derivative_standard_error": standard_error,
                "gain_bound_valid": int(bound_valid),
            }

        rows = [
            endpoint_row(0, 0, 0.82, -10.0, 0.10),
            endpoint_row(0, 1, 0.78, -9.5, 0.10),
            endpoint_row(1, 0, 0.50, -2.0, 0.20),
            endpoint_row(4, 0, 0.22, -0.10, 0.10),
            endpoint_row(4, 1, 0.18, 0.05, 0.10),
        ]
        certificate = _edge_attenuation_certificate(
            rows, cfg, route_calibrated=True
        )
        self.assertEqual(certificate["status"], "supported")
        self.assertTrue(certificate["supported"])
        self.assertLess(certificate["attenuation_ratio_upper"], 1.0)
        edge_rows = [
            row for row in rows
            if row["edge_attenuation_endpoint_role"]
            == "low_beta_broadening_edge"
        ]
        self.assertEqual(len(edge_rows), 2)
        self.assertTrue(all(row["edge_attenuation_bound_valid"] for row in edge_rows))
        self.assertTrue(all(
            row["directional_gain_simultaneous_lower_bound"] == 0.0
            for row in edge_rows
        ))

    def test_loose_edge_upper_bound_is_unresolved_not_contradictory(self) -> None:
        cfg = _decoupling_cfg(load_profile("smoke"))
        rows = [
            {
                "eta_index": 0,
                "checkpoint_index": 0,
                "beta_hat": 0.8,
                "directional_derivative": -2.0,
                "directional_derivative_standard_error": 0.2,
                "gain_bound_valid": 1,
            },
            {
                "eta_index": 0,
                "checkpoint_index": 1,
                "beta_hat": 0.78,
                "directional_derivative": -2.1,
                "directional_derivative_standard_error": 0.2,
                "gain_bound_valid": 1,
            },
            {
                "eta_index": 4,
                "checkpoint_index": 0,
                "beta_hat": 0.2,
                "directional_derivative": -1.0,
                "directional_derivative_standard_error": 2.0,
                "gain_bound_valid": 1,
            },
            {
                "eta_index": 4,
                "checkpoint_index": 1,
                "beta_hat": 0.18,
                "directional_derivative": -0.8,
                "directional_derivative_standard_error": 2.0,
                "gain_bound_valid": 1,
            },
        ]
        certificate = _edge_attenuation_certificate(
            rows, cfg, route_calibrated=True
        )
        self.assertEqual(certificate["status"], "unresolved")
        self.assertFalse(certificate["supported"])
        self.assertFalse(certificate["reverse_order_supported"])

    def test_edge_attenuation_reports_only_resolved_reverse_order(self) -> None:
        cfg = _decoupling_cfg(load_profile("smoke"))
        rows = []
        for checkpoint_index in range(2):
            rows.extend([
                {
                    "eta_index": 0,
                    "checkpoint_index": checkpoint_index,
                    "beta_hat": 0.8,
                    "directional_derivative": -1.0,
                    "directional_derivative_standard_error": 0.01,
                    "gain_bound_valid": 1,
                },
                {
                    "eta_index": 4,
                    "checkpoint_index": checkpoint_index,
                    "beta_hat": 0.2,
                    "directional_derivative": -5.0,
                    "directional_derivative_standard_error": 0.01,
                    "gain_bound_valid": 1,
                },
            ])
        certificate = _edge_attenuation_certificate(
            rows, cfg, route_calibrated=True
        )
        self.assertEqual(certificate["status"], "reverse_order_supported")
        self.assertFalse(certificate["supported"])
        self.assertTrue(certificate["reverse_order_supported"])

    def test_missing_planned_endpoint_does_not_move_the_endpoint_inward(self) -> None:
        cfg = _decoupling_cfg(load_profile("smoke"))
        rows = [
            {
                "eta_index": eta_index,
                "checkpoint_index": checkpoint_index,
                "beta_hat": beta,
                "directional_derivative": -gain,
                "directional_derivative_standard_error": 0.01,
                "gain_bound_valid": 1,
            }
            for eta_index, beta, gain in ((0, 0.8, 4.0), (3, 0.3, 0.2))
            for checkpoint_index in range(2)
        ]
        certificate = _edge_attenuation_certificate(
            rows, cfg, route_calibrated=True
        )
        self.assertEqual(
            certificate["low_beta_edge_eta_indices"], [cfg["num_knob"] - 1]
        )
        self.assertTrue(all(
            row["edge_attenuation_endpoint_role"] == "interior"
            for row in rows if row["eta_index"] == 3
        ))
        self.assertEqual(
            certificate["status"], "endpoint_beta_order_not_resolved"
        )


if __name__ == "__main__":
    unittest.main()
