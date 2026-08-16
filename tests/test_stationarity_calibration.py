import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from rstlib.experiments.decoupling_rnn import (
    STATIONARITY_CALIBRATION_PROTOCOL_VERSION,
    _apply_stationarity_calibration,
    _decoupling_cfg,
    _train_baseline,
)
from rstlib.experiments.emergent import _torch
from rstlib.core.mesoscopic_diagnostics import (
    actuator_stationary_reference,
    saturating_restoring_drift,
)
from rstlib.profiles import load_profile
from rstlib.experiments.stationarity_rnn import (
    _aggregate_points,
    _calibration_summary,
    _calibration_runner,
    _enforce_fisher_instrument_readiness,
    _enforce_frozen_control_readiness,
    _empirical_ks_distance,
    _frozen_control_summary,
    _integrated_autocorrelation_time,
    _longest_contiguous,
    _native_fluctuation_stationarity,
    resolved_config,
)


class StationarityCalibrationTests(unittest.TestCase):
    def test_response_retains_the_pre_measurement_checkpoint(self):
        config = load_profile("smoke")
        config["decoupling"].update({
            "hidden_size": 8,
            "input_dim": 2,
            "sequence_length": 8,
            "base_delay": 2,
            "batch_size": 2,
            "base_train_steps": 8,
            "base_measurement_steps": 8,
            "baseline_native_windows": 2,
            "response_steps": 4,
            "response_max_steps": 12,
            "response_measurement_steps": 4,
            "branch_native_windows": 2,
            "measurement_snapshots": 4,
            "measurement_blocks": 2,
            "gelr_probe_batch_size": 2,
            "gelr_probe_sequence_length": 8,
            "gelr_rayleigh_samples": 4,
            "tau_max": 100.0,
            "device": "cpu",
        })
        cfg = _decoupling_cfg(config)
        baseline = _train_baseline(
            cfg,
            _torch().device("cpu"),
            eta_g=1.5e-3,
            seed=123,
            keep_state=True,
            fork_before_measurement=True,
        )
        self.assertEqual(baseline["trained_steps"], cfg["base_train_steps"])
        self.assertEqual(
            baseline["base_total_train_steps"],
            cfg["base_train_steps"] + cfg["base_measurement_steps"],
        )
        self.assertEqual(
            baseline["branch_checkpoint_contract"],
            "active_mask_selection_before_baseline_measurement",
        )
        self.assertNotIn("actuator", baseline)

    def test_calibration_runner_preserves_the_fixed_active_population(self):
        mask = np.asarray([True, False, True, False])
        scales = np.asarray([0.1, 0.2])
        baseline = {
            "model": object(),
            "optimizer": object(),
            "actuator": object(),
            "task_seed": 17,
            "trained_steps": 120,
            "active_mask": mask,
            "spectral_native_step_scales": scales,
        }
        runner = _calibration_runner(baseline)
        np.testing.assert_array_equal(runner["active_mask"], mask)
        np.testing.assert_array_equal(
            runner["spectral_native_step_scales"], scales
        )
        self.assertIsNot(runner["active_mask"], mask)
        self.assertIsNot(runner["spectral_native_step_scales"], scales)

    def test_smoke_profile_uses_confirmation_ladder(self):
        resolved = resolved_config(load_profile("smoke"))
        self.assertEqual(resolved["hidden_sizes"], [256, 384])
        self.assertEqual(resolved["warmup_steps"], 3600)
        self.assertEqual(resolved["num_windows"], 6)
        self.assertEqual(resolved["assessment_windows"], 3)
        self.assertAlmostEqual(resolved["eta_values"][0], 1.259921049894874e-3)
        self.assertAlmostEqual(resolved["eta_values"][1], 1.4983070768766815e-3)
        self.assertAlmostEqual(resolved["eta_values"][2], 1.781797436280679e-3)
        self.assertAlmostEqual(resolved["eta_values"][3], 2.1189261887185906e-3)
        self.assertAlmostEqual(resolved["eta_values"][4], 2.519842099789748e-3)
        self.assertAlmostEqual(
            math.log10(resolved["eta_values"][-1] / resolved["eta_values"][0]),
            math.log10(2.0),
        )
        self.assertEqual(resolved["replicas"], 6)
        self.assertEqual(resolved["actuator_model"], "saturating_drift_diffusion")
        self.assertEqual(resolved["kappa_act"], 2.5e-4)
        self.assertEqual(resolved["frozen_ablation_replicas"], 2)
        self.assertEqual(resolved["frozen_ablation_burnin_steps"], 6000)
        self.assertEqual(resolved["frozen_ablation_steps"], 2400)
        self.assertEqual(resolved["frozen_reference_blocks"], 3)
        self.assertEqual(resolved["beta_estimator"], "truncated_tail_mle")
        self.assertAlmostEqual(resolved["gelr_active_floor"], 1.0)
        self.assertEqual(
            resolved["assessment_windows"] * resolved["window_steps"],
            resolved["response_max_steps"],
        )
        self.assertAlmostEqual(
            resolved["min_broad_side_replica_fraction"], 2.0 / 3.0
        )
        self.assertAlmostEqual(
            load_profile("smoke")["decoupling"]["min_actuator_eta_decades"],
            0.30,
        )
        self.assertEqual(
            load_profile("smoke")["decoupling"]["stationarity_calibration_level"],
            "inferential",
        )
        self.assertEqual(
            load_profile("full")["decoupling"]["stationarity_calibration_level"],
            "inferential",
        )
        full = resolved_config(load_profile("full"))
        self.assertEqual(full["assessment_windows"], 4)
        self.assertAlmostEqual(full["gelr_active_floor"], 1.0)
        self.assertEqual(
            full["assessment_windows"] * full["window_steps"],
            full["response_max_steps"],
        )

    def test_comma_separated_ladders_are_accepted(self):
        config = load_profile("smoke")
        config["stationarity"]["hidden_sizes"] = "32,64,128"
        config["stationarity"]["eta_values"] = "0.0001,0.0003,0.001"
        resolved = resolved_config(config)
        self.assertEqual(resolved["hidden_sizes"], [32, 64, 128])
        self.assertEqual(resolved["eta_values"], [0.0001, 0.0003, 0.001])

    def test_single_hidden_size_override_is_accepted(self):
        config = load_profile("smoke")
        config["stationarity"]["hidden_sizes"] = 64
        resolved = resolved_config(config)
        self.assertEqual(resolved["hidden_sizes"], [64])

    def test_point_requires_the_same_replicas_to_pass_all_guards(self):
        cfg = {
            "hidden_sizes": [64],
            "eta_values": [1e-3],
            "min_stationary_replica_fraction": 2.0 / 3.0,
            "min_resolved_replica_fraction": 2.0 / 3.0,
            "min_broad_side_replica_fraction": 2.0 / 3.0,
            "max_base_loss": 1.0,
            "min_effective_rank": 3.0,
            "max_lambda_ratio": 50.0,
            "max_frozen_fraction": 0.75,
            "max_boundary_hit_fraction": 0.05,
            "min_support_fraction": 0.75,
            "kappa_act": 2.5e-4,
        }
        trajectories = []
        for replica in range(3):
            task_valid = replica in (1, 2)
            trajectories.append({
                "hidden_size": 64,
                "eta_index": 0,
                "eta_g": 1e-3,
                "replica": replica,
                "stationary": int(replica in (0, 1)),
                "resolved_beta": 1,
                "in_broad_side": 1,
                "final_loss": 0.1,
                "effective_rank": 5.0,
                "lambda_ratio": 10.0 if task_valid else 100.0,
                "frozen_fraction": 0.5,
                "beta_hat": 0.6,
                "boundary_hit_fraction": 0.0,
                "support_fraction": 1.0,
                "beta_ci_relative_width": 0.1,
                "beta_mixing_updates": 100.0,
                "minimum_active_units": 32,
                "maximum_active_mask_mismatch_fraction": 0.1,
                "empirical_closure_beta": 0.55,
                "residual_increment_excess_kurtosis": 0.0,
            })

        point = _aggregate_points(trajectories, cfg)[0]
        self.assertEqual(point["stationary_replica_fraction"], 2.0 / 3.0)
        self.assertEqual(point["task_valid_replica_fraction"], 2.0 / 3.0)
        self.assertEqual(point["joint_valid_replica_fraction"], 1.0 / 3.0)
        self.assertEqual(point["instrument_qualified"], 1)
        self.assertEqual(point["joint_qualified"], 0)
        self.assertEqual(point["qualified"], 0)

    def test_longest_contiguous_run(self):
        self.assertEqual(_longest_contiguous([0, 1, 3, 4, 5]), [3, 4, 5])
        self.assertEqual(_longest_contiguous([]), [])

    def test_autocorrelation_detects_persistence(self):
        alternating = np.asarray([1.0, -1.0] * 20)
        persistent = np.repeat(np.asarray([0.0, 1.0, 2.0, 3.0]), 10)
        self.assertEqual(_integrated_autocorrelation_time(alternating), 1.0)
        self.assertGreater(_integrated_autocorrelation_time(persistent), 1.0)

    def test_empirical_ks_detects_distribution_shift(self):
        rng = np.random.default_rng(12)
        baseline = np.exp(rng.normal(2.0, 0.4, size=4000))
        same = np.exp(rng.normal(2.0, 0.4, size=4000))
        shifted = np.exp(rng.normal(3.0, 0.4, size=4000))
        self.assertLess(_empirical_ks_distance(baseline, same), 0.05)
        self.assertGreater(_empirical_ks_distance(baseline, shifted), 0.70)

    def test_native_fluctuation_null_accepts_stationary_law(self):
        rng = np.random.default_rng(21)
        windows = [
            [np.exp(rng.normal(2.0, 0.7, size=256)) for _ in range(12)]
            for _ in range(4)
        ]
        result = _native_fluctuation_stationarity(windows, {
            "measurement_blocks": 4,
            "spectral_native_multiplier": 3.0,
        })
        self.assertTrue(result["stationary"])
        self.assertLess(result["between_to_within_ratio"], 3.0)

    def test_native_fluctuation_null_rejects_drifting_law(self):
        rng = np.random.default_rng(22)
        windows = [
            [np.exp(rng.normal(2.0 + 0.5 * index, 0.5, size=256))
             for _ in range(12)]
            for index in range(4)
        ]
        result = _native_fluctuation_stationarity(windows, {
            "measurement_blocks": 4,
            "spectral_native_multiplier": 3.0,
        })
        self.assertFalse(result["stationary"])
        self.assertGreater(result["between_to_within_ratio"], 3.0)

    def test_native_null_is_calibrated_at_broad_actuator_edge(self):
        rng = np.random.default_rng(902)
        kappa, eta_g, center, width = 2.5e-4, 1.26e-3, -2.76073, 0.5
        grid, _, cdf = actuator_stationary_reference(
            kappa=kappa,
            eta_g=eta_g,
            zeta_star=center,
            width=width,
            zeta_min=-math.log(5000.0),
            zeta_max=0.0,
        )
        accepted = 0
        trials = 24
        for _ in range(trials):
            zeta = np.interp(rng.random(128), cdf, grid)
            windows = []
            for _ in range(4):
                snapshots = []
                for _ in range(12):
                    for _ in range(50):
                        zeta = np.clip(
                            zeta
                            + saturating_restoring_drift(
                                zeta, kappa, center, width
                            )
                            + math.sqrt(2.0 * eta_g) * rng.normal(size=zeta.size),
                            grid[0],
                            grid[-1],
                        )
                    snapshots.append(np.exp(-zeta.copy()))
                windows.append(snapshots)
            accepted += int(_native_fluctuation_stationarity(windows, {
                "measurement_blocks": 4,
                "spectral_native_multiplier": 3.0,
            })["stationary"])
        self.assertGreaterEqual(accepted, 20)

    def test_ready_summary_and_application(self):
        cfg = {
            "hidden_sizes": [64, 128],
            "eta_values": [1e-4, 3e-4, 1e-3],
            "min_recommended_points": 3,
            "max_width_beta_relative_difference": 0.25,
            "beta_resolution_floor": 0.05,
            "warmup_steps": 100,
            "replicas": 2,
            "num_windows": 3,
            "assessment_windows": 3,
            "window_steps": 50,
            "actuator_model": "saturating_drift_diffusion",
            "kappa_act": 2.5e-4,
            "zeta_star_act": -2.7,
            "drift_width_act": 0.5,
            "actuator_dt": 1.0,
        }
        points = []
        for width, scale in ((64, 1.0), (128, 0.95)):
            for index, eta in enumerate(cfg["eta_values"]):
                points.append({
                    "hidden_size": width,
                    "eta_index": index,
                    "eta_g": eta,
                    "beta_hat_mean": scale * (0.6 - 0.1 * index),
                    "qualified": 1,
                })
        summary = _calibration_summary(points, cfg)
        self.assertTrue(summary["ready_for_response"])
        self.assertTrue(summary["beta_mean_width_compatible"])
        self.assertTrue(summary["lower_width_points_qualified"])
        self.assertTrue(summary["width_converged"])
        self.assertEqual(summary["recommended_hidden_size"], 128)
        self.assertEqual(summary["stationarity_scope"]["name"], "late_training_only")
        self.assertFalse(
            summary["stationarity_scope"]["transient_training_assumed_stationary"]
        )
        self.assertEqual(summary["stationarity_scope"]["assessment_start_updates"], 100)
        summary["gate_beta_estimator_calibration"] = {
            "spectral_coordinate": "gate_transport_Gamma"
        }
        summary["fisher_instrument_calibration"] = {"ready": True}

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "summary.json"
            path.write_text(json.dumps(summary))
            with self.assertRaisesRegex(
                ValueError, "maximum post-checkpoint response lifetime"
            ):
                _apply_stationarity_calibration({
                    "require_stationarity_calibration": True,
                    "stationarity_calibration": str(path),
                    "response_max_steps": 149,
                }, enforce=True)
            with self.assertRaisesRegex(ValueError, "activity threshold"):
                _apply_stationarity_calibration({
                    "require_stationarity_calibration": True,
                    "stationarity_calibration": str(path),
                    "response_max_steps": 150,
                    "gelr_active_floor": 0.7,
                }, enforce=True)
            applied = _apply_stationarity_calibration({
                "require_stationarity_calibration": True,
                "stationarity_calibration": str(path),
                "use_calibrated_hidden_size": True,
                "hidden_size": 64,
                "knob_min": 1e-5,
                "knob_max": 1e-2,
                "response_max_steps": 150,
            }, enforce=True)
        self.assertEqual(applied["hidden_size"], 128)
        self.assertEqual(applied["knob_min"], 1e-4)
        self.assertEqual(applied["knob_max"], 1e-3)
        self.assertEqual(applied["knob_values"], [1e-4, 3e-4, 1e-3])
        self.assertEqual(applied["num_knob"], 3)
        self.assertEqual(applied["kappa_act"], 2.5e-4)
        self.assertEqual(applied["base_measurement_steps"], 150)
        self.assertEqual(applied["base_train_steps"], 100)
        self.assertEqual(applied["baseline_native_windows"], 3)

    def test_legacy_population_calibration_cannot_unlock_response(self):
        stale = {
            "ready_for_response": True,
            "status": "ready",
        }
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "summary.json"
            path.write_text(json.dumps(stale))
            with self.assertRaisesRegex(ValueError, "matched-horizon"):
                _apply_stationarity_calibration({
                    "require_stationarity_calibration": True,
                    "stationarity_calibration": str(path),
                }, enforce=True)

    def test_diffusion_only_calibration_cannot_unlock_response(self):
        stale = {
            "calibration_protocol_version": (
                STATIONARITY_CALIBRATION_PROTOCOL_VERSION
            ),
            "active_population_contract": {
                "name": "fixed_assessment_checkpoint_mask",
                "monitor_uses_frozen_mask": True,
                "activity_floor_multiple_of_positive_median": 1.0,
            },
            "ready_for_response": True,
            "status": "ready",
            "recommended_knob_min": 1e-4,
            "recommended_knob_max": 1e-3,
            "recommended_hidden_size": 128,
            "recommended_num_points": 3,
            "broad_side_candidate_range": {"lower": 0.0, "upper": 1.0},
            "gate_beta_estimator_calibration": {
                "spectral_coordinate": "gate_transport_Gamma"
            },
            "fisher_instrument_calibration": {"ready": True},
        }
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "summary.json"
            path.write_text(json.dumps(stale))
            with self.assertRaisesRegex(ValueError, "saturating drift-diffusion"):
                _apply_stationarity_calibration({
                    "require_stationarity_calibration": True,
                    "stationarity_calibration": str(path),
                }, enforce=True)

    def test_width_mean_agreement_is_distinct_from_stationarity_certification(self):
        cfg = {
            "hidden_sizes": [128, 256],
            "eta_values": [4e-4, 7e-4, 1.2e-3],
            "min_recommended_points": 3,
            "max_width_beta_relative_difference": 0.25,
            "beta_resolution_floor": 0.05,
            "warmup_steps": 100,
            "replicas": 2,
            "num_windows": 4,
            "assessment_windows": 4,
            "window_steps": 50,
            "actuator_model": "saturating_drift_diffusion",
            "kappa_act": 2.5e-4,
            "zeta_star_act": -2.7,
            "drift_width_act": 0.5,
            "actuator_dt": 1.0,
        }
        points = []
        for width in cfg["hidden_sizes"]:
            for index, eta in enumerate(cfg["eta_values"]):
                points.append({
                    "hidden_size": width,
                    "eta_index": index,
                    "eta_g": eta,
                    "beta_hat_mean": (0.50 - 0.08 * index) * (
                        0.98 if width == 128 else 1.0
                    ),
                    "qualified": int(width == 256 or index != 1),
                })

        summary = _calibration_summary(points, cfg)
        self.assertTrue(summary["beta_mean_width_compatible"])
        self.assertFalse(summary["lower_width_points_qualified"])
        self.assertFalse(summary["width_converged"])
        self.assertFalse(summary["ready_for_response"])
        self.assertEqual(len(summary["width_comparisons"]), 3)

    def test_broad_side_range_blocks_otherwise_ready_interval(self):
        cfg = {
            "hidden_sizes": [128, 256],
            "eta_values": [4e-4, 7e-4, 1.2e-3],
            "min_recommended_points": 3,
            "max_width_beta_relative_difference": 0.25,
            "beta_resolution_floor": 0.05,
            "min_broad_side_replica_fraction": 2.0 / 3.0,
            "warmup_steps": 100,
            "replicas": 3,
            "num_windows": 4,
            "assessment_windows": 4,
            "window_steps": 50,
            "actuator_model": "saturating_drift_diffusion",
            "kappa_act": 2.5e-4,
            "zeta_star_act": -2.7,
            "drift_width_act": 0.5,
            "actuator_dt": 1.0,
        }
        points = []
        for width in cfg["hidden_sizes"]:
            for index, eta in enumerate(cfg["eta_values"]):
                in_broad_side = index == 2
                points.append({
                    "hidden_size": width,
                    "eta_index": index,
                    "eta_g": eta,
                    "beta_hat_mean": 1.3 - 0.2 * index,
                    "instrument_qualified": 1,
                    "broad_side_qualified": int(in_broad_side),
                    "qualified": int(in_broad_side),
                })
        summary = _calibration_summary(points, cfg)
        self.assertFalse(summary["ready_for_response"])
        self.assertEqual(
            summary["status"], "insufficient_jointly_admissible_control_points"
        )
        self.assertEqual(summary["stationary_candidate_num_points"], 3)
        self.assertEqual(summary["candidate_num_points"], 1)

    def test_rank_collapse_and_actuator_gap_are_first_class_diagnostics(self):
        cfg = {
            "hidden_sizes": [128],
            "eta_values": [1e-3, 2e-3, 4e-3],
            "min_recommended_points": 3,
            "max_width_beta_relative_difference": 0.25,
            "beta_resolution_floor": 0.05,
            "min_stationary_replica_fraction": 2.0 / 3.0,
            "min_effective_rank": 3.0,
            "warmup_steps": 100,
            "replicas": 3,
            "num_windows": 4,
            "assessment_windows": 4,
            "window_steps": 50,
            "actuator_model": "saturating_drift_diffusion",
            "kappa_act": 2.5e-4,
            "zeta_star_act": -2.7,
            "drift_width_act": 0.5,
            "actuator_dt": 1.0,
        }
        points = []
        for index, (eta, beta, rank_fraction) in enumerate(zip(
            cfg["eta_values"], [0.9, 0.65, 0.4], [1.0, 2.0 / 3.0, 0.0]
        )):
            actuator_beta = cfg["kappa_act"] / eta
            points.append({
                "hidden_size": 128,
                "eta_index": index,
                "eta_g": eta,
                "beta_hat_mean": beta,
                "instrument_qualified": int(index < 2),
                "broad_side_qualified": 1,
                "qualified": int(index < 2),
                "rank_valid_replica_fraction": rank_fraction,
                "min_effective_rank": 2.0 if index == 2 else 4.0,
                "actuator_far_tail_beta": actuator_beta,
                "trained_minus_actuator_far_tail_beta_mean": beta - actuator_beta,
                "trained_to_actuator_far_tail_beta_ratio_mean": beta / actuator_beta,
                "median_trained_minus_empirical_closure_beta": beta - actuator_beta,
            })

        summary = _calibration_summary(points, cfg)
        collapse = summary["effective_rank_collapse"]
        self.assertTrue(collapse["detected"])
        self.assertEqual(
            collapse["onset_bracket"]["last_rank_admissible_eta_g"], 2e-3
        )
        self.assertEqual(
            collapse["onset_bracket"]["first_rank_collapsed_eta_g"], 4e-3
        )
        gap = summary["trained_actuator_root_gap"]
        self.assertEqual(len(gap["points"]), 3)
        self.assertGreater(gap["median_gap"], 0.0)

    def test_lower_width_can_open_only_the_diagnostic_contract(self):
        cfg = {
            "purpose": "response_gate",
            "hidden_sizes": [256, 384],
            "eta_values": [1.0e-3, 1.4e-3, 2.0e-3, 2.8e-3],
            "min_recommended_points": 3,
            "max_width_beta_relative_difference": 0.25,
            "beta_resolution_floor": 0.05,
            "min_stationary_replica_fraction": 2.0 / 3.0,
            "min_effective_rank": 3.0,
            "warmup_steps": 100,
            "replicas": 3,
            "num_windows": 4,
            "assessment_windows": 4,
            "window_steps": 50,
            "actuator_model": "saturating_drift_diffusion",
            "kappa_act": 2.5e-4,
            "zeta_star_act": -2.7,
            "drift_width_act": 0.5,
            "actuator_dt": 1.0,
        }
        points = []
        for width in cfg["hidden_sizes"]:
            for index, eta in enumerate(cfg["eta_values"]):
                if width == 256:
                    qualified = index < 3
                    beta = [0.90, 0.79, 0.70, 0.57][index]
                else:
                    qualified = index < 2
                    beta = [0.93, 0.75, 0.57, 0.57][index]
                points.append({
                    "hidden_size": width,
                    "eta_index": index,
                    "eta_g": eta,
                    "beta_hat_mean": beta,
                    "instrument_qualified": int(qualified),
                    "spectral_qualified": 1,
                    "broad_side_qualified": 1,
                    "qualified": int(qualified),
                    "rank_valid_replica_fraction": 1.0 if qualified else 1.0 / 3.0,
                    "min_effective_rank": 4.0 if qualified else 2.0,
                })

        summary = _calibration_summary(points, cfg)
        self.assertFalse(summary["ready_for_inferential_response"])
        self.assertFalse(summary["ready_for_response"])
        self.assertTrue(summary["ready_for_diagnostic_response"])
        self.assertEqual(summary["diagnostic_hidden_size"], 256)
        self.assertEqual(summary["diagnostic_num_points"], 3)
        self.assertAlmostEqual(summary["diagnostic_knob_min"], 1.0e-3)
        self.assertAlmostEqual(summary["diagnostic_knob_max"], 2.0e-3)
        self.assertTrue(all(
            row["comparison_width_role"] == "larger"
            for row in summary["diagnostic_width_comparisons"]
        ))

        summary["gate_beta_estimator_calibration"] = {
            "spectral_coordinate": "gate_transport_Gamma"
        }
        summary["fisher_instrument_calibration"] = {"ready": True}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "summary.json"
            path.write_text(json.dumps(summary))
            applied = _apply_stationarity_calibration({
                "require_stationarity_calibration": True,
                "stationarity_calibration": str(path),
                "stationarity_calibration_level": "diagnostic",
                "use_calibrated_hidden_size": True,
                "hidden_size": 64,
                "knob_min": 1e-5,
                "knob_max": 1e-2,
                "response_max_steps": 200,
            }, enforce=True)
        self.assertEqual(applied["hidden_size"], 256)
        self.assertEqual(applied["knob_min"], 1.0e-3)
        self.assertEqual(applied["knob_max"], 2.0e-3)
        self.assertEqual(applied["knob_values"], [1.0e-3, 1.4e-3, 2.0e-3])
        self.assertEqual(applied["num_knob"], 3)
        self.assertFalse(applied["stationarity_calibration_inferential_eligible"])

    def test_rank_transition_purpose_never_unlocks_response(self):
        config = load_profile("smoke")
        config["stationarity"].update({
            "purpose": "rank_transition",
            "hidden_sizes": [384],
            "frozen_ablation_replicas": 0,
        })
        resolved = resolved_config(config)
        self.assertEqual(resolved["purpose"], "rank_transition")
        self.assertEqual(resolved["frozen_ablation_replicas"], 0)
        points = []
        for index, eta in enumerate(resolved["eta_values"]):
            points.append({
                "hidden_size": 384,
                "eta_index": index,
                "eta_g": eta,
                "beta_hat_mean": 0.9 - 0.1 * index,
                "qualified": 1,
            })
        summary = _calibration_summary(points, resolved)
        self.assertEqual(summary["status"], "rank_transition_diagnostic_complete")
        self.assertFalse(summary["ready_for_response"])
        self.assertFalse(summary["ready_for_inferential_response"])
        self.assertFalse(summary["ready_for_diagnostic_response"])

    def test_optimizer_off_trend_diagnostic_does_not_override_reference_null(self):
        summary = {
            "status": "ready",
            "ready_for_response": True,
            "recommended_hidden_size": 256,
            "recommended_knob_min": 4e-4,
            "recommended_knob_max": 1.2e-3,
            "recommended_num_points": 3,
        }
        frozen = {
            "ready": False,
            "stationarity_ready": False,
            "reference_ready": True,
            "points": [{"eta_index": 0, "qualified": False}],
        }
        gated = _enforce_frozen_control_readiness(summary, frozen)
        self.assertTrue(gated["ready_for_response"])
        self.assertEqual(gated["status"], "ready")
        self.assertEqual(gated["recommended_hidden_size"], 256)
        self.assertEqual(gated["frozen_optimizer_ablation"], frozen)
        self.assertEqual(gated["blocking_reasons"], [])

    def test_fisher_instrument_failure_blocks_both_response_contracts(self):
        summary = {
            "calibration_purpose": "response_gate",
            "status": "ready",
            "ready_for_response": True,
            "ready_for_inferential_response": True,
            "ready_for_diagnostic_response": True,
            "recommended_hidden_size": 384,
            "recommended_knob_min": 1e-3,
            "recommended_knob_max": 2e-3,
            "recommended_num_points": 3,
            "inferential_hidden_size": 384,
            "inferential_knob_min": 1e-3,
            "inferential_knob_max": 2e-3,
            "inferential_num_points": 3,
            "diagnostic_hidden_size": 256,
            "diagnostic_knob_min": 1e-3,
            "diagnostic_knob_max": 2e-3,
            "diagnostic_num_points": 3,
            "diagnostic_control_values": [1e-3, 1.5e-3, 2e-3],
            "blocking_reasons": [],
        }
        gated = _enforce_fisher_instrument_readiness(
            summary, {"ready": False}, required=True
        )
        self.assertFalse(gated["ready_for_inferential_response"])
        self.assertFalse(gated["ready_for_diagnostic_response"])
        self.assertIn("fisher_instrument_not_calibrated", gated["blocking_reasons"])

    def test_actuator_reference_mismatch_has_distinct_blocker(self):
        summary = {
            "status": "ready",
            "ready_for_response": True,
            "recommended_hidden_size": 384,
            "recommended_knob_min": 4e-4,
            "recommended_knob_max": 1.2e-3,
            "recommended_num_points": 3,
        }
        frozen = {
            "ready": False,
            "stationarity_ready": True,
            "reference_ready": False,
            "points": [{"eta_index": 0, "qualified": False}],
        }
        gated = _enforce_frozen_control_readiness(summary, frozen)
        self.assertEqual(
            gated["status"], "optimizer_off_actuator_reference_mismatch"
        )

    def test_frozen_summary_requires_stationarity_and_reference_agreement(self):
        cfg = {
            "eta_values": [5e-4, 1e-3],
            "min_frozen_ablation_stationary_fraction": 0.5,
            "min_frozen_reference_fraction": 0.5,
            "max_frozen_actuator_ks": 0.15,
            "frozen_ablation_burnin_steps": 6000,
            "frozen_ablation_steps": 2400,
        }
        records = []
        for eta_index in range(2):
            for replica in range(2):
                records.append({
                    "eta_index": eta_index,
                    "stationary": 1,
                    "actuator_reference_compatible": int(eta_index == 0),
                    "actuator_reference_ks": 0.05 if eta_index == 0 else 0.25,
                    "beta_shift_frozen_minus_trained": 0.01,
                    "absolute_far_tail_reference_error": 0.02,
                })
        summary = _frozen_control_summary(records, cfg)
        self.assertTrue(summary["stationarity_ready"])
        self.assertFalse(summary["reference_ready"])
        self.assertFalse(summary["ready"])
        self.assertFalse(summary["points"][1]["qualified"])


if __name__ == "__main__":
    unittest.main()
