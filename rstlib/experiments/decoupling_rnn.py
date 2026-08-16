"""Experiment 1 (RNN): decoupling, directional placement, and maintenance.

The experiment trains free-gate multi-gate RNNs with AdamW. A fixed saturating
restoring drift and a swept Gaussian diffusion intensity act online in the log
base-gate-rate coordinate, rather than through an initialization sweep. The
realized transport spectrum still comes from the input/state-dependent gate
trajectories. Matched checkpoint branches then measure:

* directional parametric sensitivity ``|d beta / d eta_g|``;
* sectional distributional sensitivity from paired spectral KL responses;
* restricted linearized placement effort;
* the KL tolerance radius and stochastic maintenance load.

The measured control is one declared direction. It is never presented as the full
Euclidean norm of the mesoscopic sensitivity gradient. A positive fitted response
exponent supports ordering only along this route; failure to resolve that ordering
does not falsify the theorem's asymptotic vanishing statement. No stationarity is
assumed during transient training or branch re-equilibration. Response quantities
are estimated from converged late-training windows; native maintenance retains
fixed-block fluctuations rather than replacing them by complete-window averages.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from collections import deque
from pathlib import Path
from statistics import NormalDist

import numpy as np

from rstlib.experiments.emergent import (
    _build_free_gate_rnn,
    _estimate_model_beta,
    _select_device,
    _torch,
    _train_copy_task,
)
from rstlib.core.forced_spectrum import beta_estimator
from rstlib.core.io_utils import save_arrays, write_csv, write_json
from rstlib.core.learnability import effective_rank
from rstlib.core.mesoscopic_diagnostics import residual_increment_diagnostics
from rstlib.core.measurement import (
    native_fluctuation_stationarity,
    paired_fisher_information,
    pooled_quadratic_fisher_fit,
    pooled_signed_response_fit,
    quadratic_fisher_fit,
    signed_response_fit,
    spectral_fisher_varlog,
    symmetric_kl_spectra,
    truncated_pareto_fisher,
    truncated_pareto_information_ratio,
)
from rstlib.core.operational import (
    linearized_placement_effort,
    loglog_exponent,
    maintenance_load,
    maintenance_tolerance_radius,
)


# Preregistered protocol versions live in core (single source of truth);
# re-exported here so experiment-side callers keep their import path.
from rstlib.core.protocol_versions import (
    EDGE_ATTENUATION_CERTIFICATE_VERSION,
    RESPONSE_PROTOCOL_VERSION,
    SELECTION_CHECKPOINT_PROTOCOL_VERSION,
    STATIONARITY_CALIBRATION_PROTOCOL_VERSION,
)

_SELECTION_CHECKPOINT_CONFIG_KEYS = (
    "input_dim",
    "hidden_size",
    "sequence_length",
    "base_delay",
    "task_type",
    "base_train_steps",
    "base_measurement_steps",
    "baseline_native_windows",
    "measurement_snapshots",
    "measurement_blocks",
    "batch_size",
    "learning_rate",
    "weight_decay",
    "recurrent_scale",
    "gate_init",
    "tau_init_max",
    "gate_bias_spread",
    "gate_input_scale",
    "gate_recurrent_scale",
    "gelr_probe_batch_size",
    "gelr_probe_sequence_length",
    "gelr_rayleigh_samples",
    "gelr_active_floor",
    "gelr_support",
    "tau_min",
    "tau_max",
    "tail_fraction",
    "beta_estimator",
    "actuator_model",
    "kappa_act",
    "zeta_star_act",
    "drift_width_act",
    "actuator_dt",
    "increment_sample_interval",
    "increment_max_snapshots",
    "closure_beta_max",
    "stationary_window",
    "stationary_rel_tol",
    "stationary_trend_t_max",
    "spectral_stationary_rel_tol",
    "spectral_stationary_trend_t_max",
    "spectral_native_multiplier",
    "spectral_stationary_quantiles",
)


def _geomspace(lo: float, hi: float, num: int) -> list[float]:
    return [float(v) for v in np.geomspace(float(lo), float(hi), int(num))]


def _decoupling_cfg(config: dict) -> dict:
    section = dict(config.get("decoupling", {}))
    theory = config.get("theory", {})
    profile = config.get("profile", {})
    defaults = {
        "response_protocol_version": RESPONSE_PROTOCOL_VERSION,
        "broadening_control": "eta_g",
        "knob_min": 1.5874010519682002e-4,
        "knob_max": 1.0e-2,
        "num_knob": 5,
        "knob_values": [],
        "replicas": 3,
        "operational_base_replicas": 1,
        "hidden_size": 64,
        "input_dim": 4,
        "sequence_length": 96,
        "base_delay": 24,
        "task_type": "kernel_memory",
        "base_train_steps": 1800,
        "base_measurement_steps": 600,
        "baseline_native_windows": 3,
        # Response branches equilibrate in matched blocks. An accepted
        # measurement always comes from the same fixed post-equilibration window.
        "response_steps": 300,
        "response_max_steps": 1800,
        "response_measurement_steps": 600,
        "measurement_snapshots": 12,
        "measurement_blocks": 4,
        "batch_size": 16,
        "learning_rate": 0.005,
        "weight_decay": 0.01,
        "recurrent_scale": 0.7,
        "gate_init": "chrono",
        "tau_init_max": 250.0,
        "gate_bias_spread": 1.0,
        "gate_input_scale": 0.1,
        "gate_recurrent_scale": 0.1,
        "gelr_probe_batch_size": 16,
        "gelr_probe_sequence_length": 96,
        "gelr_rayleigh_samples": 64,
        # Smooth drift F(zeta)=-kappa*tanh((zeta-zeta*)/w). Its far-left
        # plateau is kappa; the local bulk slope kappa/w is a distinct quantity.
        "actuator_model": "saturating_drift_diffusion",
        "kappa_act": 2.5e-4,
        "zeta_star_act": -2.760730458931123,
        "drift_width_act": 0.5,
        "actuator_dt": 1.0,
        "increment_sample_interval": 10,
        "increment_max_snapshots": 256,
        "closure_beta_max": 3.0,
        "min_effective_rank": 3.0,
        "gelr_active_floor": 1.0,
        "gelr_support": "configured",
        "tau_min": 1.0,
        "tau_max": 5000.0,
        "tail_fraction": 0.30,
        "beta_estimator": "truncated_tail_mle",
        "probe_initial_relative_delta": 0.02,
        "probe_pilot_relative_deltas": [0.02, 0.05],
        "probe_fallback_primary_relative_delta": 0.10,
        "probe_min_relative_delta": 0.005,
        "probe_max_relative_delta": 0.20,
        "probe_secondary_scale": 0.5,
        "fisher_probe_scales": [0.50, 0.75, 1.00, 1.25],
        "min_fisher_probe_scales": 3,
        "probe_replicates_per_checkpoint": 3,
        "max_directional_gain_probe_fold_range": 3.0,
        "max_fisher_probe_fold_range": 3.0,
        "max_sectional_fisher_reference_factor": 3.0,
        "fisher_probe_target_delta_beta": 1.5e-2,
        "fisher_probe_target_ladder": [1.5e-2, 3.0e-2, 5.0e-2, 7.5e-2],
        "probe_resolution_multiplier": 2.0,
        "max_baseline_center_kl_load": 1.0,
        "max_center_reproducibility_kl_load": 1.0,
        "response_beta_floor_multiplier": 2.5,
        "response_floor_quantile": 0.90,
        "placement_target_delta_beta": 7.5e-3,
        "min_placement_success_fraction": 2.0 / 3.0,
        "min_probe_target_ratio": 0.25,
        "max_probe_target_ratio": 4.0,
        "max_probe_linearity_error": 0.50,
        "min_gain_fit_r_squared": 0.80,
        "max_gain_noise_fraction": 0.50,
        "max_fisher_quadraticity_error": 0.50,
        "min_fisher_fit_r_squared": 0.90,
        "max_fisher_noise_fraction": 0.50,
        "min_fisher_probe_pairs": 2,
        "maintenance_control_std": 5.0e-6,
        "maintenance_replicas": 4,
        "native_maintenance_replicas": 2,
        "epsilon_kl": 0.02,
        "kl_bins": 32,
        "kl_method": "kde",
        "kl_grid_size": 256,
        "min_response_delta_beta": 1.0e-4,
        "max_relative_truncation_loss": 0.10,
        "max_base_loss": 0.5,
        "min_support_fraction": 0.80,
        "max_boundary_hit_fraction": 0.05,
        "max_lambda_ratio": 50.0,
        "max_frozen_fraction": 0.75,
        "min_stationary_fraction": 2.0 / 3.0,
        "min_broad_side_replica_fraction": 2.0 / 3.0,
        "stationary_window": 6,
        "stationary_rel_tol": 0.10,
        "stationary_trend_t_max": 2.5,
        "branch_stationary_window": 5,
        "branch_native_windows": 3,
        "branch_stationary_rel_tol": 0.10,
        "branch_stationary_trend_t_max": 2.5,
        "spectral_stationary_rel_tol": 0.03,
        "spectral_stationary_trend_t_max": 2.5,
        "spectral_native_multiplier": 3.0,
        "spectral_stationary_quantiles": [0.10, 0.50, 0.90],
        "min_branch_stationary_fraction": 0.80,
        "min_beta_span": 0.05,
        "min_actuator_eta_decades": 1.0,
        "min_stationary_point_fraction": 0.80,
        "min_broadening_step_fraction": 0.60,
        "min_high_eta_response_ratio": 0.10,
        "min_tail_scaling_points": 3,
        "edge_attenuation_eta_points_per_endpoint": 1,
        "edge_attenuation_min_valid_checkpoint_fraction": 2.0 / 3.0,
        "require_stationarity_calibration": False,
        "stationarity_calibration": "",
        "stationarity_calibration_level": "inferential",
        "use_calibrated_hidden_size": True,
        "persist_selection_checkpoints": True,
        "reuse_selection_checkpoints": True,
        "bootstrap": 300,
        "ci": 0.90,
        "gamma": float(theory.get("gamma", 2.5)),
        "device": "auto",
        "num_threads": 1,
        "seed": int(profile.get("seed", 0)),
    }
    defaults.update(section)
    if int(defaults["response_protocol_version"]) != RESPONSE_PROTOCOL_VERSION:
        raise ValueError(
            "decoupling.response_protocol_version is implementation-owned"
        )
    raw_knob_values = defaults.get("knob_values", [])
    if isinstance(raw_knob_values, str):
        raw_knob_values = [
            value.strip() for value in raw_knob_values.split(",") if value.strip()
        ]
    if np.isscalar(raw_knob_values):
        raw_knob_values = [raw_knob_values]
    defaults["knob_values"] = [float(value) for value in raw_knob_values]
    raw_probe_scales = defaults.get("fisher_probe_scales", [])
    if isinstance(raw_probe_scales, str):
        raw_probe_scales = [
            value.strip() for value in raw_probe_scales.split(",") if value.strip()
        ]
    if np.isscalar(raw_probe_scales):
        raw_probe_scales = [raw_probe_scales]
    defaults["fisher_probe_scales"] = sorted(set(
        float(value) for value in raw_probe_scales
    ))
    raw_target_ladder = defaults.get("fisher_probe_target_ladder", [])
    if isinstance(raw_target_ladder, str):
        raw_target_ladder = [
            value.strip() for value in raw_target_ladder.split(",") if value.strip()
        ]
    if np.isscalar(raw_target_ladder):
        raw_target_ladder = [raw_target_ladder]
    defaults["fisher_probe_target_ladder"] = sorted(set(
        float(value) for value in raw_target_ladder
    ))
    raw_pilot_ladder = defaults.get("probe_pilot_relative_deltas", [])
    if isinstance(raw_pilot_ladder, str):
        raw_pilot_ladder = [
            value.strip() for value in raw_pilot_ladder.split(",") if value.strip()
        ]
    if np.isscalar(raw_pilot_ladder):
        raw_pilot_ladder = [raw_pilot_ladder]
    defaults["probe_pilot_relative_deltas"] = sorted(set(
        float(value) for value in raw_pilot_ladder
    ))
    if defaults["probe_pilot_relative_deltas"]:
        defaults["probe_initial_relative_delta"] = defaults[
            "probe_pilot_relative_deltas"
        ][0]
    if defaults["knob_values"]:
        if len(defaults["knob_values"]) < 2:
            raise ValueError("knob_values must contain at least two controls")
        if any(value <= 0.0 for value in defaults["knob_values"]):
            raise ValueError("knob_values must be positive")
        if defaults["knob_values"] != sorted(set(defaults["knob_values"])):
            raise ValueError("knob_values must be strictly increasing")
        defaults["knob_min"] = defaults["knob_values"][0]
        defaults["knob_max"] = defaults["knob_values"][-1]
        defaults["num_knob"] = len(defaults["knob_values"])
    defaults["stationarity_calibration_level"] = str(
        defaults["stationarity_calibration_level"]
    ).strip().lower()
    if defaults["stationarity_calibration_level"] not in {
        "inferential", "diagnostic"
    }:
        raise ValueError(
            "stationarity_calibration_level must be 'inferential' or 'diagnostic'"
        )
    if defaults["broadening_control"] != "eta_g":
        raise ValueError("Experiment 1 now requires broadening_control='eta_g'")
    if defaults["actuator_model"] != "saturating_drift_diffusion":
        raise ValueError(
            "Experiment 1 requires actuator_model='saturating_drift_diffusion'"
        )
    if float(defaults["kappa_act"]) <= 0.0:
        raise ValueError("kappa_act must be positive")
    if float(defaults["drift_width_act"]) <= 0.0:
        raise ValueError("drift_width_act must be positive")
    if float(defaults["actuator_dt"]) <= 0.0:
        raise ValueError("actuator_dt must be positive")
    zeta_min = -math.log(float(defaults["tau_max"]))
    zeta_max = -math.log(float(defaults["tau_min"]))
    if not zeta_min < float(defaults["zeta_star_act"]) < zeta_max:
        raise ValueError("zeta_star_act must lie strictly inside the declared support")
    if int(defaults["increment_sample_interval"]) < 1:
        raise ValueError("increment_sample_interval must be positive")
    if int(defaults["increment_max_snapshots"]) < 8:
        raise ValueError("increment_max_snapshots must be at least eight")
    if float(defaults["closure_beta_max"]) <= 0.0:
        raise ValueError("closure_beta_max must be positive")
    if float(defaults["knob_min"]) <= 2.0 * float(defaults["maintenance_control_std"]):
        raise ValueError("knob_min must exceed twice maintenance_control_std")
    if not 0.0 < float(defaults["probe_min_relative_delta"]) <= float(
        defaults["probe_initial_relative_delta"]
    ) <= float(defaults["probe_max_relative_delta"]) < 0.5:
        raise ValueError("probe relative deltas must satisfy 0 < min <= initial <= max < 0.5")
    if (
        not defaults["probe_pilot_relative_deltas"]
        or defaults["probe_pilot_relative_deltas"]
        != sorted(set(defaults["probe_pilot_relative_deltas"]))
        or defaults["probe_pilot_relative_deltas"][0]
        < float(defaults["probe_min_relative_delta"])
        or defaults["probe_pilot_relative_deltas"][-1]
        > float(defaults["probe_max_relative_delta"])
    ):
        raise ValueError(
            "probe_pilot_relative_deltas must be distinct, increasing, and inside "
            "the configured relative-control bounds"
        )
    if not 0.0 < float(defaults[
        "probe_fallback_primary_relative_delta"
    ]) <= float(defaults["probe_max_relative_delta"]):
        raise ValueError(
            "probe_fallback_primary_relative_delta must lie in (0, probe_max]"
        )
    if not 0.0 < float(defaults["probe_secondary_scale"]) < 1.0:
        raise ValueError("probe_secondary_scale must lie strictly between zero and one")
    if (
        len(defaults["fisher_probe_scales"])
        < int(defaults["min_fisher_probe_scales"])
        or min(defaults["fisher_probe_scales"]) <= 0.0
        or 1.0 not in defaults["fisher_probe_scales"]
    ):
        raise ValueError(
            "fisher_probe_scales must contain 1 and at least min_fisher_probe_scales "
            "distinct positive values"
        )
    if (
        float(defaults["probe_fallback_primary_relative_delta"])
        * max(defaults["fisher_probe_scales"])
        > float(defaults["probe_max_relative_delta"])
        or float(defaults["probe_fallback_primary_relative_delta"])
        * min(defaults["fisher_probe_scales"])
        < float(defaults["probe_min_relative_delta"])
    ):
        raise ValueError(
            "the fallback primary step must keep the complete Fisher scale ladder "
            "inside the raw-control budget"
        )
    if (
        float(defaults["probe_min_relative_delta"])
        / min(defaults["fisher_probe_scales"])
        > float(defaults["probe_max_relative_delta"])
        / max(defaults["fisher_probe_scales"])
    ):
        raise ValueError(
            "the raw-control bounds cannot contain the complete Fisher scale ladder"
        )
    if float(defaults["fisher_probe_target_delta_beta"]) * min(
        defaults["fisher_probe_scales"]
    ) <= float(defaults["min_response_delta_beta"]):
        raise ValueError(
            "fisher_probe_target_delta_beta must resolve the smallest Fisher stencil"
        )
    if (
        not defaults["fisher_probe_target_ladder"]
        or min(defaults["fisher_probe_target_ladder"]) <= 0.0
    ):
        raise ValueError("fisher_probe_target_ladder must contain positive values")
    if float(defaults["probe_resolution_multiplier"]) <= 0.0:
        raise ValueError("probe_resolution_multiplier must be positive")
    if float(defaults["max_baseline_center_kl_load"]) <= 0.0:
        raise ValueError("max_baseline_center_kl_load must be positive")
    if float(defaults["max_center_reproducibility_kl_load"]) <= 0.0:
        raise ValueError("max_center_reproducibility_kl_load must be positive")
    if not 0.0 < float(defaults["min_placement_success_fraction"]) <= 1.0:
        raise ValueError("min_placement_success_fraction must lie in (0,1]")
    if float(defaults["response_beta_floor_multiplier"]) <= 1.0:
        raise ValueError("response_beta_floor_multiplier must exceed one")
    if not 0.0 < float(defaults["response_floor_quantile"]) <= 1.0:
        raise ValueError("response_floor_quantile must lie in (0,1]")
    if not 0.0 <= float(defaults["min_gain_fit_r_squared"]) <= 1.0:
        raise ValueError("min_gain_fit_r_squared must lie in [0,1]")
    if float(defaults["max_gain_noise_fraction"]) < 0.0:
        raise ValueError("max_gain_noise_fraction cannot be negative")
    if not 0.0 <= float(defaults["min_fisher_fit_r_squared"]) <= 1.0:
        raise ValueError("min_fisher_fit_r_squared must lie in [0,1]")
    if float(defaults["max_fisher_noise_fraction"]) < 0.0:
        raise ValueError("max_fisher_noise_fraction cannot be negative")
    if int(defaults["probe_replicates_per_checkpoint"]) < 3:
        raise ValueError("probe_replicates_per_checkpoint must be at least three")
    if not 0.0 < float(defaults["min_broad_side_replica_fraction"]) <= 1.0:
        raise ValueError(
            "min_broad_side_replica_fraction must lie in (0,1]"
        )
    response_block = int(defaults["response_steps"])
    response_max = int(defaults["response_max_steps"])
    response_measurement = int(defaults["response_measurement_steps"])
    base_measurement = int(defaults["base_measurement_steps"])
    if response_block <= 0 or response_measurement <= 0 or base_measurement <= 0:
        raise ValueError("response and measurement steps must be positive")
    if response_max < response_block + response_measurement:
        raise ValueError(
            "response_max_steps must accommodate one equilibration block and "
            "one fixed measurement window"
        )
    if int(defaults["branch_native_windows"]) < 2:
        raise ValueError("branch_native_windows must be at least two")
    if int(defaults["baseline_native_windows"]) < 2:
        raise ValueError("baseline_native_windows must be at least two")
    if response_max < (
        int(defaults["branch_native_windows"]) * response_block
        + response_measurement
    ):
        raise ValueError(
            "response_max_steps must accommodate the native-null windows and "
            "one fixed measurement window"
        )
    measurement_snapshots = int(defaults["measurement_snapshots"])
    measurement_blocks = int(defaults["measurement_blocks"])
    if measurement_snapshots < max(3, measurement_blocks * 2):
        raise ValueError(
            "measurement_snapshots must provide at least two observations per block"
        )
    if response_measurement < measurement_snapshots or base_measurement < measurement_snapshots:
        raise ValueError("measurement windows must be at least as long as measurement_snapshots")
    if base_measurement < int(defaults["baseline_native_windows"]) * measurement_snapshots:
        raise ValueError(
            "base_measurement_steps must accommodate every baseline native-null window"
        )
    quantiles = np.asarray(defaults["spectral_stationary_quantiles"], dtype=float)
    if quantiles.size == 0 or np.any((quantiles <= 0.0) | (quantiles >= 1.0)):
        raise ValueError("spectral_stationary_quantiles must lie strictly inside (0, 1)")
    for key in (
        "max_directional_gain_probe_fold_range",
        "max_fisher_probe_fold_range",
        "max_sectional_fisher_reference_factor",
    ):
        if float(defaults[key]) <= 1.0:
            raise ValueError(f"{key} must exceed one")
    if int(defaults["edge_attenuation_eta_points_per_endpoint"]) < 1:
        raise ValueError(
            "edge_attenuation_eta_points_per_endpoint must be positive"
        )
    if not 0.0 < float(
        defaults["edge_attenuation_min_valid_checkpoint_fraction"]
    ) <= 1.0:
        raise ValueError(
            "edge_attenuation_min_valid_checkpoint_fraction must lie in (0,1]"
        )
    return defaults


def _apply_stationarity_calibration(cfg: dict, *, enforce: bool = False) -> dict:
    """Apply a successful baseline-only calibration to an Experiment 1 run."""
    path_text = str(cfg.get("stationarity_calibration", "")).strip()
    if not path_text:
        if enforce and bool(cfg.get("require_stationarity_calibration", False)):
            raise ValueError(
                "Experiment 1 requires a successful stationarity calibration. "
                "Run './rst.sh exp1_calibration smoke' first, then supply its "
                "summary through decoupling.stationarity_calibration."
            )
        return cfg

    path = Path(path_text).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"stationarity calibration summary not found: {path}")
    summary = json.loads(path.read_text())
    active_population = summary.get("active_population_contract", {})
    if not (
        int(summary.get("calibration_protocol_version", 0))
        == STATIONARITY_CALIBRATION_PROTOCOL_VERSION
        and active_population.get("name") == "fixed_assessment_checkpoint_mask"
        and bool(active_population.get("monitor_uses_frozen_mask", False))
    ):
        raise ValueError(
            "stationarity calibration predates the current fixed-population and "
            "matched-horizon contract; rerun './rst.sh exp1_calibration smoke'"
        )
    calibrated_activity_floor = float(active_population.get(
        "activity_floor_multiple_of_positive_median", float("nan")
    ))
    if (
        not np.isfinite(calibrated_activity_floor)
        or not math.isclose(
            calibrated_activity_floor,
            float(cfg.get("gelr_active_floor", 1.0)),
            rel_tol=0.0,
            abs_tol=1e-12,
        )
    ):
        raise ValueError(
            "stationarity calibration does not match the configured active-unit "
            "activity threshold"
        )
    if "broad_side_candidate_range" not in summary:
        raise ValueError(
            "stationarity calibration predates the broad-side candidate gate; "
            "rerun './rst.sh exp1_calibration smoke'"
        )
    if "gate_beta_estimator_calibration" not in summary:
        raise ValueError(
            "stationarity calibration predates the coordinate-aware gate "
            "estimator chart; rerun './rst.sh exp1_calibration smoke'"
        )
    actuator = summary.get("actuator", {})
    if actuator.get("model") != "saturating_drift_diffusion":
        raise ValueError(
            "stationarity calibration does not certify the required saturating "
            "drift-diffusion actuator"
        )
    instrument = summary.get("fisher_instrument_calibration")
    if not isinstance(instrument, dict) or not bool(instrument.get("ready", False)):
        raise ValueError(
            "stationarity calibration does not certify the finite-sample Fisher "
            "instrument; rerun './rst.sh exp1_calibration smoke'"
        )
    level = str(cfg.get("stationarity_calibration_level", "inferential")).lower()
    if level == "diagnostic":
        ready_key = "ready_for_diagnostic_response"
        prefix = "diagnostic"
        if ready_key not in summary:
            raise ValueError(
                "stationarity calibration predates the diagnostic readiness "
                "contract; reanalyze or rerun './rst.sh exp1_calibration smoke'"
            )
    else:
        ready_key = "ready_for_inferential_response"
        prefix = "inferential"
    ready = bool(summary.get(
        ready_key,
        summary.get("ready_for_response", False) if level == "inferential" else False,
    ))
    if not ready:
        raise ValueError(
            f"stationarity calibration at {path} is not ready for {level} "
            "response measurement "
            f"(status={summary.get(f'{prefix}_status', summary.get('status', 'unknown'))!r})"
        )
    if level == "diagnostic":
        lo = float(summary["diagnostic_knob_min"])
        hi = float(summary["diagnostic_knob_max"])
        selected_hidden_size = int(summary["diagnostic_hidden_size"])
        selected_points = int(summary.get("diagnostic_num_points", 0))
        selected_values = [
            float(value) for value in summary.get("diagnostic_control_values", [])
        ]
    else:
        lo = float(summary.get(
            "inferential_knob_min", summary["recommended_knob_min"]
        ))
        hi = float(summary.get(
            "inferential_knob_max", summary["recommended_knob_max"]
        ))
        selected_hidden_size = int(summary.get(
            "inferential_hidden_size", summary["recommended_hidden_size"]
        ))
        selected_points = int(summary.get(
            "inferential_num_points", summary.get("recommended_num_points", 0)
        ))
        selected_values = [
            float(value) for value in summary.get(
                "inferential_control_values", []
            )
        ]
    if not 0.0 < lo < hi:
        raise ValueError("calibration returned an invalid control interval")

    calibrated = dict(cfg)
    calibrated["knob_min"] = lo
    calibrated["knob_max"] = hi
    if selected_values:
        if len(selected_values) != selected_points:
            raise ValueError(
                f"{level} calibration does not enumerate every certified control"
            )
        calibrated["knob_values"] = selected_values
        calibrated["num_knob"] = selected_points
    elif level == "diagnostic":
        raise ValueError(
            "diagnostic calibration does not enumerate every certified control"
        )
    if bool(calibrated.get("use_calibrated_hidden_size", True)):
        calibrated["hidden_size"] = selected_hidden_size
    calibrated["stationarity_calibration"] = str(path)
    calibrated["stationarity_calibration_level"] = level
    calibrated["stationarity_calibration_inferential_eligible"] = bool(
        level == "inferential"
    )
    calibrated["stationarity_calibration_status"] = str(
        summary.get(f"{prefix}_status", summary.get("status", "ready"))
    )
    calibrated["stationarity_calibration_points"] = selected_points
    calibrated["stationarity_calibration_protocol_version"] = int(
        summary["calibration_protocol_version"]
    )
    calibrated["stationarity_active_population_contract"] = dict(
        active_population
    )
    calibration_total_updates = int(summary.get("total_updates_per_trajectory", 0))
    calibration_assessment_start = int(summary.get(
        "stationarity_scope", {}
    ).get("assessment_start_updates", 0))
    calibration_measurement_steps = (
        calibration_total_updates - calibration_assessment_start
    )
    assessment_windows = int(summary.get("assessment_windows", 0))
    window_steps = int(summary.get("window_steps", 0))
    if (
        calibration_assessment_start <= 0
        or calibration_measurement_steps <= 0
        or assessment_windows < 2
        or window_steps <= 0
        or calibration_measurement_steps != assessment_windows * window_steps
    ):
        raise ValueError(
            "stationarity calibration does not expose its exact certified "
            "assessment interval"
        )
    response_max_steps = int(calibrated["response_max_steps"])
    certified_response_horizon = int(summary.get(
        "certified_response_horizon_updates", calibration_measurement_steps
    ))
    if (
        certified_response_horizon != calibration_measurement_steps
        or calibration_measurement_steps != response_max_steps
    ):
        raise ValueError(
            "stationarity calibration does not match the configured maximum "
            "post-checkpoint response lifetime"
        )
    calibrated["base_measurement_steps"] = calibration_measurement_steps
    calibrated["base_train_steps"] = calibration_assessment_start
    calibrated["baseline_native_windows"] = assessment_windows
    calibrated["calibration_total_updates"] = calibration_total_updates
    calibrated["calibration_assessment_start_updates"] = (
        calibration_assessment_start
    )
    for key in ("kappa_act", "zeta_star_act", "drift_width_act", "actuator_dt"):
        calibrated[key] = float(actuator[key])
    return calibrated


class _SaturatingLogRateActuator:
    """Post-AdamW restoring drift plus Gaussian diffusion in log gate rate.

    The drift has a stable bulk center and approaches ``+kappa_act`` in the
    far-left tail, matching the closure used by the characteristic equation.
    Clipping remains only a declared finite-support safeguard.
    """

    def __init__(self, model, eta_g: float, tau_min: float, tau_max: float,
                 seed: int, cfg: dict):
        self.model = model
        self.eta_g = float(eta_g)
        self.kappa_act = float(cfg["kappa_act"])
        self.zeta_star = float(cfg["zeta_star_act"])
        self.drift_width = float(cfg["drift_width_act"])
        self.dt = float(cfg["actuator_dt"])
        self.zeta_min = -math.log(float(tau_max))
        self.zeta_max = -math.log(float(tau_min))
        self.sample_interval = int(cfg["increment_sample_interval"])
        self.increment_snapshots = deque(
            maxlen=int(cfg["increment_max_snapshots"])
        )
        self.closure_beta_max = float(cfg["closure_beta_max"])
        self.generator = _torch().Generator(device="cpu")
        self.generator.manual_seed(int(seed))
        self.n_hits = 0
        self.n_values = 0
        self._zeta_pre_optimizer = None
        self.drift_abs_sum = 0.0
        self.diffusion_square_sum = 0.0
        self.optimizer_abs_sum = 0.0

    @staticmethod
    def _zeta_from_model(model):
        torch = _torch()
        gate = torch.sigmoid(model.gate_logit)
        rate = -torch.log1p(-gate.clamp(max=1.0 - 1e-7))
        return torch.log(rate.clamp(min=1e-12))

    def pre_optimizer_step(self, _step: int) -> None:
        with _torch().no_grad():
            self._zeta_pre_optimizer = self._zeta_from_model(self.model).detach().clone()

    @property
    def current_zeta(self) -> np.ndarray:
        with _torch().no_grad():
            return (
                self._zeta_from_model(self.model)
                .detach()
                .cpu()
                .numpy()
                .astype(float)
            )

    def reset_diagnostics(self) -> None:
        """Start a fresh diagnostic window without resetting the actuator state."""
        self.n_hits = 0
        self.n_values = 0
        self._zeta_pre_optimizer = None
        self.drift_abs_sum = 0.0
        self.diffusion_square_sum = 0.0
        self.optimizer_abs_sum = 0.0
        self.increment_snapshots.clear()

    def __call__(self, step: int) -> None:
        torch = _torch()
        param = self.model.gate_logit
        noise = torch.randn(
            param.shape, generator=self.generator, dtype=param.dtype
        ).to(param.device)
        with torch.no_grad():
            zeta = self._zeta_from_model(self.model)
            if self._zeta_pre_optimizer is None:
                optimizer_increment = torch.zeros_like(zeta)
            else:
                optimizer_increment = zeta - self._zeta_pre_optimizer
            drift_increment = (
                -self.kappa_act
                * torch.tanh((zeta - self.zeta_star) / self.drift_width)
                * self.dt
            )
            diffusion_increment = math.sqrt(
                2.0 * self.eta_g * self.dt
            ) * noise
            proposed = zeta + drift_increment + diffusion_increment
            hits = (proposed < self.zeta_min) | (proposed > self.zeta_max)
            self.n_hits += int(hits.sum().detach().cpu())
            self.n_values += int(hits.numel())
            self.drift_abs_sum += float(drift_increment.abs().sum().detach().cpu())
            self.diffusion_square_sum += float(
                (diffusion_increment**2).sum().detach().cpu()
            )
            self.optimizer_abs_sum += float(
                optimizer_increment.abs().sum().detach().cpu()
            )
            if int(step) % self.sample_interval == 0:
                self.increment_snapshots.append(
                    optimizer_increment.detach().cpu().numpy().astype(float)
                )
            zeta = proposed.clamp(min=self.zeta_min, max=self.zeta_max)
            rate = torch.exp(zeta)
            gate = (-torch.expm1(-rate)).clamp(min=1e-7, max=1.0 - 1e-7)
            param.copy_(torch.logit(gate))
            self._zeta_pre_optimizer = None

    @property
    def boundary_hit_fraction(self) -> float:
        return float(self.n_hits / self.n_values) if self.n_values else 0.0

    @property
    def optimizer_increments(self) -> np.ndarray:
        if not self.increment_snapshots:
            return np.asarray([], dtype=float)
        return np.concatenate(list(self.increment_snapshots)).astype(float)

    def diagnostics(self, beta_hat: float) -> dict:
        values = max(1, self.n_values)
        result = residual_increment_diagnostics(
            self.optimizer_increments,
            beta_hat=float(beta_hat),
            kappa=self.kappa_act * self.dt,
            eta_g=self.eta_g * self.dt,
            beta_max=self.closure_beta_max,
        )
        result.update({
            "actuator_model": "saturating_drift_diffusion",
            "kappa_act": self.kappa_act,
            "zeta_star_act": self.zeta_star,
            "drift_width_act": self.drift_width,
            "actuator_dt": self.dt,
            "mean_abs_drift_increment": float(self.drift_abs_sum / values),
            "rms_diffusion_increment": float(
                math.sqrt(self.diffusion_square_sum / values)
            ),
            "mean_abs_optimizer_increment": float(self.optimizer_abs_sum / values),
        })
        return result


def _make_actuator(model, cfg: dict, eta_g: float, seed: int):
    return _SaturatingLogRateActuator(
        model,
        eta_g,
        float(cfg["tau_min"]),
        float(cfg["tau_max"]),
        seed,
        cfg,
    )


def _stationarity_diagnostics(
    trace: np.ndarray,
    relative_drift_tolerance: float,
    trend_t_max: float,
    *,
    scale: float | None = None,
) -> dict:
    """Separate systematic late-time drift from stationary fluctuation.

    A trace is rejected only when its fitted endpoint-to-endpoint drift is both
    large relative to its mean and statistically resolved relative to residual
    scatter. The raw span is retained as a descriptive diagnostic but does not by
    itself reject an actuated stationary process.
    """
    values = np.asarray(trace, dtype=float)
    values = values[np.isfinite(values)]
    if values.size < 3:
        return {
            "stationary": False,
            "relative_span": float("inf"),
            "relative_fitted_drift": float("inf"),
            "trend_t": float("inf"),
        }
    x = np.arange(values.size, dtype=float)
    centered_x = x - float(np.mean(x))
    centered_y = values - float(np.mean(values))
    sxx = float(np.sum(centered_x**2))
    slope = float(np.sum(centered_x * centered_y) / sxx)
    intercept = float(np.mean(values) - slope * np.mean(x))
    residual = values - (intercept + slope * x)
    residual_ss = float(np.sum(residual**2))
    if residual_ss == 0.0:
        trend_t = 0.0 if slope == 0.0 else float("inf")
    else:
        slope_se = math.sqrt((residual_ss / (values.size - 2)) / sxx)
        trend_t = abs(slope) / slope_se
    drift_scale = (
        max(abs(float(np.mean(values))), 1e-12)
        if scale is None else max(abs(float(scale)), 1e-12)
    )
    relative_drift = abs(slope) * (values.size - 1) / drift_scale
    relative_span = float(np.ptp(values) / drift_scale)
    stationary = bool(
        relative_drift <= float(relative_drift_tolerance)
        or trend_t <= float(trend_t_max)
    )
    return {
        "stationary": stationary,
        "relative_span": relative_span,
        "relative_fitted_drift": relative_drift,
        "trend_t": float(trend_t),
    }


def _spectral_summary_matrix(tau_snapshots: list[np.ndarray], cfg: dict) -> np.ndarray:
    """Return bounded summaries of each empirical log-time-scale spectrum."""
    if not tau_snapshots:
        return np.empty((0, 0), dtype=float)
    tau_min = float(cfg["tau_min"])
    log_width = math.log(float(cfg["tau_max"]) / tau_min)
    quantiles = np.asarray(cfg["spectral_stationary_quantiles"], dtype=float)
    rows = []
    for snapshot in tau_snapshots:
        tau = np.asarray(snapshot, dtype=float)
        tau = tau[np.isfinite(tau) & (tau > 0.0)]
        if tau.size < 2:
            continue
        normalized = np.clip(np.log(tau / tau_min) / log_width, 0.0, 1.0)
        rows.append([
            float(np.mean(normalized)),
            float(np.std(normalized)),
            *[float(value) for value in np.quantile(normalized, quantiles)],
        ])
    return np.asarray(rows, dtype=float)


def _spectral_window_diagnostics(
    tau_snapshots: list[np.ndarray],
    cfg: dict,
    native_step_scales: np.ndarray | None = None,
) -> dict:
    """Test late spectral summaries for drift beyond their native fluctuation scale.

    The empirical law is not declared stationary from beta alone. Mean, spread,
    and fixed quantiles of normalized log time scales must also show no resolved
    trend. A baseline same-control window supplies a local fluctuation floor for
    response branches; the trend statistic remains the second guard against
    mistaking stationary variation for systematic drift.
    """
    summaries = _spectral_summary_matrix(tau_snapshots, cfg)
    expected_columns = 2 + len(cfg["spectral_stationary_quantiles"])
    if summaries.shape[0] < 3 or summaries.shape[1] != expected_columns:
        return {
            "stationary": False,
            "max_relative_fitted_drift": float("inf"),
            "max_trend_t": float("inf"),
            "step_scales": np.full(expected_columns, float("nan")),
            "num_snapshots": int(summaries.shape[0]),
        }

    step_scales = np.median(np.abs(np.diff(summaries, axis=0)), axis=0)
    if native_step_scales is None:
        native = np.zeros(expected_columns, dtype=float)
    else:
        native = np.asarray(native_step_scales, dtype=float)
        if native.shape != (expected_columns,):
            native = np.zeros(expected_columns, dtype=float)

    diagnostics = []
    for index in range(expected_columns):
        tolerance = max(
            float(cfg["spectral_stationary_rel_tol"]),
            float(cfg["spectral_native_multiplier"]) * max(float(native[index]), 0.0),
        )
        diagnostics.append(_stationarity_diagnostics(
            summaries[:, index],
            tolerance,
            float(cfg["spectral_stationary_trend_t_max"]),
            scale=1.0,
        ))
    return {
        "stationary": bool(all(item["stationary"] for item in diagnostics)),
        "max_relative_fitted_drift": float(max(
            item["relative_fitted_drift"] for item in diagnostics
        )),
        "max_trend_t": float(max(item["trend_t"] for item in diagnostics)),
        "step_scales": np.asarray(step_scales, dtype=float),
        "num_snapshots": int(summaries.shape[0]),
    }


def _window_blocks(length: int, requested_blocks: int) -> list[np.ndarray]:
    """Contiguous nonempty blocks used for finite-window uncertainty."""
    if length <= 0:
        return []
    count = max(1, min(int(requested_blocks), int(length)))
    return [block for block in np.array_split(np.arange(length), count) if block.size]


def _pool_tau_snapshots(
    tau_snapshots: list[np.ndarray], indices: np.ndarray | None = None
) -> np.ndarray:
    selected = tau_snapshots if indices is None else [tau_snapshots[int(i)] for i in indices]
    arrays = [np.asarray(values, dtype=float) for values in selected if len(values)]
    return np.concatenate(arrays) if arrays else np.asarray([], dtype=float)


def _beta_from_pooled_spectrum(tau: np.ndarray, cfg: dict) -> float:
    """Estimate beta from the same pooled stationary law used by the KL probe."""
    values = np.asarray(tau, dtype=float)
    values = values[
        np.isfinite(values)
        & (values >= float(cfg["tau_min"]))
        & (values <= float(cfg["tau_max"]))
    ]
    if values.size < 8:
        return float("nan")
    return float(beta_estimator(
        values.tolist(),
        tail_fraction=float(cfg["tail_fraction"]),
        method=str(cfg["beta_estimator"]),
        tau_min=float(cfg["tau_min"]),
        tau_max=float(cfg["tau_max"]),
    ))


def _block_pooled_beta_estimates(
    tau_snapshots: list[np.ndarray], cfg: dict
) -> np.ndarray:
    """Estimate beta independently on contiguous pooled spectral blocks."""
    estimates = []
    for indices in _window_blocks(
        len(tau_snapshots), int(cfg["measurement_blocks"])
    ):
        estimate = _beta_from_pooled_spectrum(
            _pool_tau_snapshots(tau_snapshots, indices), cfg
        )
        if np.isfinite(estimate):
            estimates.append(estimate)
    return np.asarray(estimates, dtype=float)


def _representation_rank(model, cfg: dict, device, seed: int) -> float:
    torch = _torch()
    with torch.no_grad():
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed)
        steps = max(int(cfg["sequence_length"]), 512)
        x = torch.randn(1, steps, int(cfg["input_dim"]), generator=gen).to(device)
        states = model.hidden_states(x)[0].detach().cpu().numpy()
    return float(effective_rank(states, washout=min(64, states.shape[0] // 8)))


def _train_baseline(
    cfg: dict,
    device,
    eta_g: float,
    seed: int,
    keep_state: bool,
    *,
    fork_before_measurement: bool = False,
) -> dict:
    torch = _torch()
    model = _build_free_gate_rnn(
        int(cfg["input_dim"]),
        int(cfg["hidden_size"]),
        float(cfg["recurrent_scale"]),
        float(cfg["gate_bias_spread"]),
        device,
        seed,
        gate_init=str(cfg["gate_init"]),
        tau_init_max=float(cfg["tau_init_max"]),
        gate_input_scale=float(cfg["gate_input_scale"]),
        gate_recurrent_scale=float(cfg["gate_recurrent_scale"]),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["learning_rate"]),
        weight_decay=float(cfg["weight_decay"]),
    )
    actuator = _make_actuator(model, cfg, eta_g, seed + 70_000)
    train_steps = int(cfg["base_train_steps"])
    _train_copy_task(
        model=model,
        optimizer=optimizer,
        batch_size=int(cfg["batch_size"]),
        seq_len=int(cfg["sequence_length"]),
        delay=int(cfg["base_delay"]),
        input_dim=int(cfg["input_dim"]),
        train_steps=train_steps,
        device=device,
        base_seed=seed,
        task_type=str(cfg["task_type"]),
        pre_step=actuator.pre_optimizer_step,
        post_step=actuator,
    )
    # Define the comparison population once, after warm-up and before any
    # stationary-law window or matched intervention. Every continuation from this
    # checkpoint uses exactly these neuron identities.
    _, mask_info = _estimate_model_beta(
        model, optimizer, float(cfg["learning_rate"]), cfg
    )
    active_mask = np.asarray(mask_info["active_mask"], dtype=bool)
    checkpoint_model = None
    checkpoint_optimizer = None
    if keep_state and fork_before_measurement:
        checkpoint_model, checkpoint_optimizer = _clone_state(
            model, optimizer, cfg
        )
    # A separate continuation window verifies convergence and estimates the
    # stationary law. It is not folded into the warm-up and then reduced to one
    # final spectrum.
    runner = {
        "model": model,
        "optimizer": optimizer,
        "actuator": actuator,
        "task_seed": int(seed),
        "trained_steps": train_steps,
        "active_mask": active_mask,
    }
    # Use several contiguous late windows while preserving the configured total
    # measurement budget. Native within-window fluctuations calibrate how much
    # between-window motion is compatible with a stationary trained spectrum.
    native_window_count = int(cfg["baseline_native_windows"])
    base_measurement_steps = int(cfg["base_measurement_steps"])
    quotient, remainder = divmod(base_measurement_steps, native_window_count)
    window_steps = [
        quotient + int(index < remainder)
        for index in range(native_window_count)
    ]
    measurements = [
        _train_branch_window(
            runner,
            cfg,
            device,
            steps,
            collect_measurement=True,
            stationarity_scope="baseline",
        )
        for steps in window_steps
    ]
    measurement = measurements[-1]
    beta_samples = np.concatenate([
        np.asarray(item["beta_measurement_samples"], dtype=float)
        for item in measurements
    ])
    tau_windows = [
        list(item["tau_measurement_samples"])
        for item in measurements
    ]
    tau_samples = [snapshot for window in tau_windows for snapshot in window]
    pooled_tau = _pool_tau_snapshots(tau_samples)
    native = native_fluctuation_stationarity(
        tau_windows,
        measurement_blocks=int(cfg["measurement_blocks"]),
        native_multiplier=float(cfg["spectral_native_multiplier"]),
    )
    # Retain the former trend statistics for diagnosis only. They no longer
    # decide whether a trained baseline is stationary.
    beta_trend = _stationarity_diagnostics(
        beta_samples,
        float(cfg["stationary_rel_tol"]),
        float(cfg["stationary_trend_t_max"]),
    )
    spectral_trend = _spectral_window_diagnostics(tau_samples, cfg)
    beta_hat = _beta_from_pooled_spectrum(pooled_tau, cfg)
    if not np.isfinite(beta_hat):
        beta_hat = float(np.mean(beta_samples))
    beta_blocks = _block_pooled_beta_estimates(tau_samples, cfg)
    spectral_step_scales = np.median(np.stack([
        np.asarray(item["spectral_step_scales"], dtype=float)
        for item in measurements
    ]), axis=0)
    out = {
        "eta_g": float(eta_g),
        "beta_hat": beta_hat,
        "beta_hat_final": float(measurement["beta_hat_final"]),
        "tau_gelr": pooled_tau,
        "tau_measurement_samples": tau_samples,
        "lambda_ratio": float(max(item["lambda_ratio"] for item in measurements)),
        "lambda_ratio_raw": float(max(
            item["lambda_ratio_raw"] for item in measurements
        )),
        "lambda_projected": np.asarray(
            measurement.get("lambda_projected", []), dtype=float
        ),
        "lambda_projected_min": float(measurement.get(
            "lambda_projected_min", float("nan")
        )),
        "lambda_projected_median": float(measurement.get(
            "lambda_projected_median", float("nan")
        )),
        "lambda_projected_max": float(measurement.get(
            "lambda_projected_max", float("nan")
        )),
        "projected_gradient_rms": np.asarray(
            measurement.get("projected_gradient_rms", []), dtype=float
        ),
        "projected_gradient_rms_min": float(measurement.get(
            "projected_gradient_rms_min", float("nan")
        )),
        "projected_gradient_rms_median": float(measurement.get(
            "projected_gradient_rms_median", float("nan")
        )),
        "projected_gradient_rms_max": float(measurement.get(
            "projected_gradient_rms_max", float("nan")
        )),
        "active_activity_threshold": float(measurement.get(
            "active_activity_threshold", float("nan")
        )),
        "candidate_active_mask": np.asarray(
            measurement.get("candidate_active_mask", []), dtype=bool
        ),
        "frozen_fraction": float(max(
            item["frozen_fraction"] for item in measurements
        )),
        "active_mask_fallback": bool(
            mask_info["active_mask_fallback"]
            or any(item["active_mask_fallback"] for item in measurements)
        ),
        "active_mask": active_mask,
        "active_unit_indices": np.flatnonzero(active_mask),
        "active_mask_source": "checkpoint_projected_optimizer_activity",
        "active_mask_mismatch_fraction": float(max(
            item.get("active_mask_mismatch_fraction", 0.0)
            for item in measurements
        )),
        "support_fraction": float(min(
            item["support_fraction"] for item in measurements
        )),
        "boundary_hit_fraction": actuator.boundary_hit_fraction,
        "base_final_loss": float(measurement["base_final_loss"]),
        "effective_rank": _representation_rank(model, cfg, device, seed + 80_000),
        "beta_trace": beta_samples,
        "beta_measurement_samples": beta_samples,
        "beta_block_estimates": beta_blocks,
        "beta_measurement_std": float(np.std(beta_blocks, ddof=1))
        if beta_blocks.size >= 2 else float("nan"),
        "beta_measurement_se": float(
            np.std(beta_blocks, ddof=1) / math.sqrt(beta_blocks.size)
        ) if beta_blocks.size >= 2 else float("nan"),
        "beta_measurement_blocks": int(beta_blocks.size),
        "beta_snapshot_mean": float(np.mean(beta_samples)),
        "beta_snapshot_std": float(np.std(beta_samples, ddof=1)),
        "measurement_snapshot_count": int(beta_samples.size),
        "stationarity_null": "native_fluctuation_null",
        "baseline_stationary": bool(native["stationary"]),
        "native_fluctuation_stationary": bool(native["stationary"]),
        "native_within_ks_median": float(native["native_within_ks_median"]),
        "between_window_ks_max": float(native["between_window_ks_max"]),
        "native_stationarity_threshold": float(native["threshold"]),
        "between_to_within_ks_ratio": float(native["between_to_within_ratio"]),
        "beta_stationary": bool(beta_trend["stationary"]),
        "beta_stationarity_rel_span": float(beta_trend["relative_span"]),
        "beta_stationarity_rel_drift": float(beta_trend["relative_fitted_drift"]),
        "beta_stationarity_trend_t": float(beta_trend["trend_t"]),
        "spectral_stationary": bool(spectral_trend["stationary"]),
        "spectral_stationarity_rel_drift": float(
            spectral_trend["max_relative_fitted_drift"]
        ),
        "spectral_stationarity_trend_t": float(spectral_trend["max_trend_t"]),
        "measurement_stationary": bool(native["stationary"]),
        "spectral_native_step_scales": np.asarray(spectral_step_scales, dtype=float),
        "base_total_train_steps": int(
            cfg["base_train_steps"] + cfg["base_measurement_steps"]
        ),
        "branch_checkpoint_steps": int(train_steps),
        "branch_checkpoint_contract": (
            "active_mask_selection_before_baseline_measurement"
            if fork_before_measurement
            else "end_of_baseline_measurement"
        ),
        **actuator.diagnostics(beta_hat),
    }
    if keep_state:
        out["model"] = checkpoint_model if fork_before_measurement else model
        out["optimizer"] = (
            checkpoint_optimizer if fork_before_measurement else optimizer
        )
        if not fork_before_measurement:
            out["actuator"] = actuator
        out["task_seed"] = int(seed)
        out["trained_steps"] = int(
            train_steps if fork_before_measurement
            else cfg["base_train_steps"] + cfg["base_measurement_steps"]
        )
    return out


def _clone_state(model, optimizer, cfg: dict):
    torch = _torch()
    cloned_model = copy.deepcopy(model)
    cloned_optimizer = torch.optim.AdamW(
        cloned_model.parameters(),
        lr=float(cfg["learning_rate"]),
        weight_decay=float(cfg["weight_decay"]),
    )
    cloned_optimizer.load_state_dict(copy.deepcopy(optimizer.state_dict()))
    return cloned_model, cloned_optimizer


def _selection_checkpoint_contract(
    cfg: dict, eta_g: float, seed: int
) -> dict:
    """Return the state-defining contract, excluding response-only choices."""
    return {
        "selection_checkpoint_protocol_version": (
            SELECTION_CHECKPOINT_PROTOCOL_VERSION
        ),
        "stationarity_calibration_protocol_version": cfg.get(
            "stationarity_calibration_protocol_version"
        ),
        "eta_g": float(eta_g),
        "seed": int(seed),
        "config": {
            key: cfg[key] for key in _SELECTION_CHECKPOINT_CONFIG_KEYS
        },
    }


def _selection_checkpoint_fingerprint(
    cfg: dict, eta_g: float, seed: int
) -> str:
    encoded = json.dumps(
        _selection_checkpoint_contract(cfg, eta_g, seed),
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _selection_checkpoint_path(
    output_dir: Path, eta_index: int, checkpoint_index: int
) -> Path:
    return (
        output_dir
        / "selection_checkpoints"
        / f"eta_{eta_index:03d}_checkpoint_{checkpoint_index:03d}.pt"
    )


def _cpu_tree(value):
    torch = _torch()
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: _cpu_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_tree(item) for item in value)
    return value


def _save_selection_checkpoint(
    path: Path, baseline: dict, cfg: dict, eta_g: float, seed: int
) -> str:
    """Persist the untouched model/AdamW state and its baseline diagnostics."""
    torch = _torch()
    if "model" not in baseline or "optimizer" not in baseline:
        raise ValueError("selection checkpoint requires model and optimizer state")
    fingerprint = _selection_checkpoint_fingerprint(cfg, eta_g, seed)
    baseline_payload = {
        key: value for key, value in baseline.items()
        if key not in {"model", "optimizer", "actuator"}
    }
    payload = {
        "protocol_version": SELECTION_CHECKPOINT_PROTOCOL_VERSION,
        "fingerprint": fingerprint,
        "contract": _selection_checkpoint_contract(cfg, eta_g, seed),
        "baseline": baseline_payload,
        "model_state_dict": baseline["model"].state_dict(),
        "optimizer_state_dict": baseline["optimizer"].state_dict(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(_cpu_tree(payload), temporary)
    temporary.replace(path)
    return fingerprint


def _load_selection_checkpoint(
    path: Path, cfg: dict, device, eta_g: float, seed: int
) -> tuple[dict | None, str, str]:
    """Load a compatible selection checkpoint or explain why it was rejected."""
    fingerprint = _selection_checkpoint_fingerprint(cfg, eta_g, seed)
    if not path.exists():
        return None, "missing", fingerprint
    torch = _torch()
    try:
        try:
            payload = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:  # PyTorch before the weights_only argument.
            payload = torch.load(path, map_location="cpu")
    except Exception:
        return None, "unreadable", fingerprint
    if (
        int(payload.get("protocol_version", -1))
        != SELECTION_CHECKPOINT_PROTOCOL_VERSION
    ):
        return None, "protocol_mismatch", fingerprint
    if payload.get("fingerprint") != fingerprint:
        return None, "contract_mismatch", fingerprint
    try:
        model = _build_free_gate_rnn(
            int(cfg["input_dim"]),
            int(cfg["hidden_size"]),
            float(cfg["recurrent_scale"]),
            float(cfg["gate_bias_spread"]),
            device,
            seed,
            gate_init=str(cfg["gate_init"]),
            tau_init_max=float(cfg["tau_init_max"]),
            gate_input_scale=float(cfg["gate_input_scale"]),
            gate_recurrent_scale=float(cfg["gate_recurrent_scale"]),
        )
        model.load_state_dict(payload["model_state_dict"])
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(cfg["learning_rate"]),
            weight_decay=float(cfg["weight_decay"]),
        )
        optimizer.load_state_dict(payload["optimizer_state_dict"])
        for optimizer_state in optimizer.state.values():
            for key, value in optimizer_state.items():
                if torch.is_tensor(value):
                    optimizer_state[key] = value.to(device)
        baseline = dict(payload["baseline"])
        baseline["model"] = model
        baseline["optimizer"] = optimizer
    except Exception:
        return None, "state_restore_failed", fingerprint
    return baseline, "reused", fingerprint


def _new_branch_runner(
    state: dict, cfg: dict, eta_g: float, actuator_seed: int, task_seed: int
) -> dict:
    model, optimizer = _clone_state(state["model"], state["optimizer"], cfg)
    return {
        "model": model,
        "optimizer": optimizer,
        "actuator": _make_actuator(
            model, cfg, eta_g, actuator_seed + 10_000
        ),
        "task_seed": int(task_seed),
        "trained_steps": 0,
        "active_mask": np.asarray(state["active_mask"], dtype=bool).copy(),
        "spectral_native_step_scales": np.asarray(
            state.get("spectral_native_step_scales", []), dtype=float
        ),
    }


def _train_branch_window(
    runner: dict,
    cfg: dict,
    device,
    train_steps: int,
    *,
    collect_measurement: bool = False,
    stationarity_scope: str = "branch",
) -> dict:
    """Advance a branch and retain the information in its stationary window."""
    model = runner["model"]
    optimizer = runner["optimizer"]
    actuator = runner["actuator"]
    beta_trace = []
    tau_trace: list[np.ndarray] = []
    if stationarity_scope == "baseline":
        stationary_window = max(3, int(cfg["stationary_window"]))
        relative_tolerance = float(cfg["stationary_rel_tol"])
        trend_t_max = float(cfg["stationary_trend_t_max"])
    elif stationarity_scope == "branch":
        stationary_window = max(3, int(cfg["branch_stationary_window"]))
        relative_tolerance = float(cfg["branch_stationary_rel_tol"])
        trend_t_max = float(cfg["branch_stationary_trend_t_max"])
    else:
        raise ValueError("stationarity_scope must be 'baseline' or 'branch'")
    monitor_count = (
        int(cfg["measurement_snapshots"]) if collect_measurement else stationary_window
    )
    monitor_interval = max(1, int(train_steps) // monitor_count)

    def monitor(step: int) -> None:
        completed = step + 1
        if completed % monitor_interval:
            return
        try:
            beta_value, info = _estimate_model_beta(
                model,
                optimizer,
                float(cfg["learning_rate"]),
                cfg,
                active_mask=runner.get("active_mask"),
                measure_optimizer=False,
            )
        except ValueError:
            return
        beta_trace.append(float(beta_value))
        tau_trace.append(np.asarray(info["tau_gelr"], dtype=float))

    _, final_loss = _train_copy_task(
        model=model,
        optimizer=optimizer,
        batch_size=int(cfg["batch_size"]),
        seq_len=int(cfg["sequence_length"]),
        delay=int(cfg["base_delay"]),
        input_dim=int(cfg["input_dim"]),
        train_steps=int(train_steps),
        device=device,
        base_seed=int(runner["task_seed"] + runner["trained_steps"]),
        task_type=str(cfg["task_type"]),
        monitor=monitor,
        pre_step=actuator.pre_optimizer_step,
        post_step=actuator,
    )
    runner["trained_steps"] += int(train_steps)
    beta_hat, info = _estimate_model_beta(
        model,
        optimizer,
        float(cfg["learning_rate"]),
        cfg,
        active_mask=runner.get("active_mask"),
    )
    if not beta_trace or not math.isclose(beta_trace[-1], float(beta_hat), rel_tol=1e-12):
        beta_trace.append(float(beta_hat))
        tau_trace.append(np.asarray(info["tau_gelr"], dtype=float))
    retained = int(cfg["measurement_snapshots"]) if collect_measurement else stationary_window
    late_trace = np.asarray(beta_trace[-retained:], dtype=float)
    late_tau = tau_trace[-retained:]
    stationarity = _stationarity_diagnostics(
        late_trace,
        relative_tolerance,
        trend_t_max,
    )
    spectral_stationarity = _spectral_window_diagnostics(
        late_tau,
        cfg,
        runner.get("spectral_native_step_scales"),
    )
    pooled_tau = _pool_tau_snapshots(late_tau)
    window_beta = _beta_from_pooled_spectrum(pooled_tau, cfg)
    if not np.isfinite(window_beta):
        window_beta = float(np.mean(late_trace)) if late_trace.size else float(beta_hat)
    beta_blocks = _block_pooled_beta_estimates(late_tau, cfg)
    lambda_projected = np.asarray(
        info.get("lambda_projected", []), dtype=float
    )
    lambda_finite = lambda_projected[
        np.isfinite(lambda_projected) & (lambda_projected > 0.0)
    ]
    projected_gradient_rms = np.asarray(
        info.get("projected_gradient_rms", []), dtype=float
    )
    projected_rms_finite = projected_gradient_rms[
        np.isfinite(projected_gradient_rms) & (projected_gradient_rms >= 0.0)
    ]
    result = {
        "beta_hat": window_beta if collect_measurement else float(beta_hat),
        "beta_hat_final": float(beta_hat),
        "tau_gelr": pooled_tau if collect_measurement else np.asarray(
            info["tau_gelr"], dtype=float
        ),
        "tau_gelr_final": np.asarray(info["tau_gelr"], dtype=float),
        "base_final_loss": float(final_loss),
        "support_fraction": float(info.get("support_fraction", 1.0)),
        "lambda_ratio": float(info.get("lambda_ratio", float("inf"))),
        "lambda_ratio_raw": float(info.get(
            "lambda_ratio_raw", info.get("lambda_ratio", float("inf"))
        )),
        "lambda_projected": lambda_projected,
        "lambda_projected_min": float(np.min(lambda_finite))
        if lambda_finite.size else float("nan"),
        "lambda_projected_median": float(np.median(lambda_finite))
        if lambda_finite.size else float("nan"),
        "lambda_projected_max": float(np.max(lambda_finite))
        if lambda_finite.size else float("nan"),
        "projected_gradient_rms": projected_gradient_rms,
        "projected_gradient_rms_min": float(np.min(projected_rms_finite))
        if projected_rms_finite.size else float("nan"),
        "projected_gradient_rms_median": float(np.median(projected_rms_finite))
        if projected_rms_finite.size else float("nan"),
        "projected_gradient_rms_max": float(np.max(projected_rms_finite))
        if projected_rms_finite.size else float("nan"),
        "active_activity_threshold": float(info.get(
            "active_activity_threshold", float("nan")
        )),
        "candidate_active_mask": np.asarray(
            info.get("candidate_active_mask", []), dtype=bool
        ),
        "frozen_fraction": float(info.get("frozen_fraction", 1.0)),
        "active_mask_fallback": bool(info.get("active_mask_fallback", False)),
        "active_mask_mismatch_fraction": float(
            info.get("active_mask_mismatch_fraction", 0.0)
        ),
        "active_unit_indices": np.asarray(
            info.get("active_unit_indices", []), dtype=int
        ),
        "boundary_hit_fraction": actuator.boundary_hit_fraction,
        "beta_trace": late_trace,
        "beta_measurement_samples": late_trace,
        "beta_block_estimates": beta_blocks,
        "tau_measurement_samples": late_tau,
        "measurement_snapshot_count": int(late_trace.size),
        "beta_measurement_std": float(np.std(beta_blocks, ddof=1))
        if beta_blocks.size >= 2 else float("nan"),
        "beta_measurement_se": float(
            np.std(beta_blocks, ddof=1) / math.sqrt(beta_blocks.size)
        ) if beta_blocks.size >= 2 else float("nan"),
        "beta_measurement_blocks": int(beta_blocks.size),
        "beta_snapshot_mean": float(np.mean(late_trace))
        if late_trace.size else float("nan"),
        "beta_snapshot_std": float(np.std(late_trace, ddof=1))
        if late_trace.size >= 2 else float("nan"),
        "beta_stationary": bool(stationarity["stationary"]),
        "beta_stationarity_rel_drift": float(stationarity["relative_fitted_drift"]),
        "beta_stationarity_trend_t": float(stationarity["trend_t"]),
        "spectral_stationary": bool(spectral_stationarity["stationary"]),
        "spectral_stationarity_rel_drift": float(
            spectral_stationarity["max_relative_fitted_drift"]
        ),
        "spectral_stationarity_trend_t": float(
            spectral_stationarity["max_trend_t"]
        ),
        "spectral_step_scales": np.asarray(
            spectral_stationarity["step_scales"], dtype=float
        ),
    }
    result.update(actuator.diagnostics(window_beta))
    return result


def _continue_branch_group(
    state: dict,
    cfg: dict,
    device,
    eta_values: list[float],
    actuator_seeds: list[int],
    task_seeds: list[int],
) -> list[dict]:
    """Equilibrate matched branches under the trained native-fluctuation null.

    All members advance for the same number of updates. Complete empirical
    spectra from consecutive same-control windows define each branch's native
    fluctuation scale. Trend statistics remain descriptive and do not gate the
    response measurement.
    """
    if not (len(eta_values) == len(actuator_seeds) == len(task_seeds)):
        raise ValueError("matched branch specifications must have equal lengths")
    runners = [
        _new_branch_runner(state, cfg, eta, actuator_seed, task_seed)
        for eta, actuator_seed, task_seed in zip(
            eta_values, actuator_seeds, task_seeds
        )
    ]
    block_steps = int(cfg["response_steps"])
    max_steps = int(cfg["response_max_steps"])
    measurement_steps = int(cfg["response_measurement_steps"])
    total_steps = 0
    candidate_count = 0
    confirmed = False
    snapshots: list[dict] = []
    histories: list[list[dict]] = [[] for _ in runners]
    native_diagnostics: list[dict] = []
    equilibration_steps = max_steps

    while total_steps < max_steps:
        step_count = min(block_steps, max_steps - total_steps)
        snapshots = [
            _train_branch_window(
                runner, cfg, device, step_count, collect_measurement=True
            )
            for runner in runners
        ]
        for history, snapshot in zip(histories, snapshots):
            history.append(snapshot)
        total_steps += step_count
        required = int(cfg["branch_native_windows"])
        if any(len(history) < required for history in histories):
            continue
        native_diagnostics = [
            native_fluctuation_stationarity(
                [list(item["tau_measurement_samples"]) for item in history[-required:]],
                measurement_blocks=int(cfg["measurement_blocks"]),
                native_multiplier=float(cfg["spectral_native_multiplier"]),
            )
            for history in histories
        ]
        if not all(item["stationary"] for item in native_diagnostics):
            continue
        candidate_count += 1
        if total_steps + measurement_steps > max_steps:
            continue
        equilibration_steps = total_steps
        snapshots = [
            _train_branch_window(
                runner, cfg, device, measurement_steps, collect_measurement=True
            )
            for runner in runners
        ]
        for history, snapshot in zip(histories, snapshots):
            history.append(snapshot)
        total_steps += measurement_steps
        native_diagnostics = [
            native_fluctuation_stationarity(
                [list(item["tau_measurement_samples"]) for item in history[-required:]],
                measurement_blocks=int(cfg["measurement_blocks"]),
                native_multiplier=float(cfg["spectral_native_multiplier"]),
            )
            for history in histories
        ]
        if all(item["stationary"] for item in native_diagnostics):
            confirmed = True
            break

    if not snapshots:
        raise RuntimeError("response branch group did not execute any updates")
    if not native_diagnostics:
        native_diagnostics = [
            native_fluctuation_stationarity(
                [list(item["tau_measurement_samples"]) for item in history],
                measurement_blocks=int(cfg["measurement_blocks"]),
                native_multiplier=float(cfg["spectral_native_multiplier"]),
            )
            for history in histories
        ]
    for snapshot, native in zip(snapshots, native_diagnostics):
        snapshot["stationarity_null"] = "native_fluctuation_null"
        snapshot["native_fluctuation_stationary"] = bool(native["stationary"])
        snapshot["native_within_ks_median"] = float(
            native["native_within_ks_median"]
        )
        snapshot["between_window_ks_max"] = float(native["between_window_ks_max"])
        snapshot["native_stationarity_threshold"] = float(native["threshold"])
        snapshot["between_to_within_ks_ratio"] = float(
            native["between_to_within_ratio"]
        )
        snapshot["measurement_stationary"] = bool(
            confirmed and native["stationary"]
        )
        snapshot["equilibration_censored"] = not confirmed
        snapshot["equilibration_steps"] = int(
            equilibration_steps if confirmed else total_steps
        )
        snapshot["total_response_steps"] = int(total_steps)
        snapshot["measurement_steps"] = int(measurement_steps if confirmed else 0)
        snapshot["equilibration_candidates"] = int(candidate_count)
    return snapshots


def _continue_branch(state: dict, cfg: dict, device, eta_g: float, seed: int) -> dict:
    """Single-branch wrapper retained for focused diagnostics."""
    return _continue_branch_group(
        state, cfg, device, [eta_g], [seed], [seed]
    )[0]


def _centered_offsets(n: int, sigma: float) -> np.ndarray:
    n = max(2, int(n))
    magnitudes = np.linspace(0.5, 1.5, (n + 1) // 2)
    values = np.asarray([v for m in magnitudes for v in (-m, m)], dtype=float)[:n]
    values -= float(np.mean(values))
    rms = float(np.sqrt(np.mean(values**2)))
    return values * (float(sigma) / rms)


def _paired_kl(cfg: dict, a: dict, b: dict) -> float:
    """KL between stationary laws estimated from complete measurement windows."""
    bounds = (math.log(float(cfg["tau_min"])), math.log(float(cfg["tau_max"])))
    return symmetric_kl_spectra(
        a["tau_gelr"], b["tau_gelr"], n_bins=int(cfg["kl_bins"]),
        log_bounds=bounds, method=str(cfg["kl_method"]),
        kde_grid_size=int(cfg["kl_grid_size"]),
    )


def _paired_window_blocks(cfg: dict, a: dict, b: dict) -> list[dict]:
    """Matched block estimates used for finite-window uncertainty."""
    tau_a = list(a.get("tau_measurement_samples", []))
    tau_b = list(b.get("tau_measurement_samples", []))
    length = min(len(tau_a), len(tau_b))
    if length <= 0:
        return []
    bounds = (math.log(float(cfg["tau_min"])), math.log(float(cfg["tau_max"])))
    records = []
    for indices in _window_blocks(length, int(cfg["measurement_blocks"])):
        pooled_a = _pool_tau_snapshots(tau_a, indices)
        pooled_b = _pool_tau_snapshots(tau_b, indices)
        if pooled_a.size < 2 or pooled_b.size < 2:
            continue
        beta_a = _beta_from_pooled_spectrum(pooled_a, cfg)
        beta_b = _beta_from_pooled_spectrum(pooled_b, cfg)
        delta_beta = float(beta_b - beta_a)
        kl = symmetric_kl_spectra(
            pooled_a,
            pooled_b,
            n_bins=int(cfg["kl_bins"]),
            log_bounds=bounds,
            method=str(cfg["kl_method"]),
            kde_grid_size=int(cfg["kl_grid_size"]),
        )
        fisher = (
            2.0 * kl / (delta_beta * delta_beta)
            if abs(delta_beta) >= float(cfg["min_response_delta_beta"])
            else float("nan")
        )
        records.append({
            "delta_beta": delta_beta,
            "symmetric_kl": float(kl),
            "fisher": float(fisher),
        })
    return records


def _paired_native_kl(cfg: dict, a: dict, b: dict) -> float:
    """Fixed-block same-control divergence, preserving native fluctuations."""
    blocks = _paired_window_blocks(cfg, a, b)
    values = np.asarray([item["symmetric_kl"] for item in blocks], dtype=float)
    values = values[np.isfinite(values)]
    return float(np.mean(values)) if values.size else float("nan")


def _central_probe(state: dict, cfg: dict, device, eta: float, delta: float, seed: int) -> dict:
    """Run one synchronized common-random-number central stencil."""
    minus, center, plus = _continue_branch_group(
        state,
        cfg,
        device,
        [eta - delta, eta, eta + delta],
        [seed, seed, seed],
        [seed, seed, seed],
    )
    estimable = bool(all(
        branch["measurement_stationary"] for branch in (minus, center, plus)
    ))
    if estimable:
        delta_beta = float(plus["beta_hat"] - minus["beta_hat"])
        blocks = _paired_window_blocks(cfg, minus, plus)
        symmetric_kl = _paired_kl(cfg, minus, plus)
    else:
        # Preserve the branches for censoring diagnostics, but do not allow a
        # budget-limited continuation to enter any checkpoint-level estimator.
        delta_beta = float("nan")
        blocks = []
        symmetric_kl = float("nan")
    block_gains = np.asarray([
        abs(item["delta_beta"]) / (2.0 * delta) for item in blocks
    ], dtype=float)
    block_fishers = np.asarray([item["fisher"] for item in blocks], dtype=float)
    finite_fishers = block_fishers[np.isfinite(block_fishers)]
    return {
        "delta_control": float(delta),
        "minus": minus,
        "center": center,
        "plus": plus,
        "estimable": estimable,
        "delta_beta": delta_beta,
        "gain": abs(delta_beta) / (2.0 * delta) if estimable else float("nan"),
        "symmetric_kl": symmetric_kl,
        "gain_block_std": float(np.std(block_gains, ddof=1))
        if block_gains.size >= 2 else float("nan"),
        "fisher_block_std": float(np.std(finite_fishers, ddof=1))
        if finite_fishers.size >= 2 else float("nan"),
        "measurement_blocks": int(len(blocks)),
    }


def _bounded_probe_delta(eta: float, proposed: float, cfg: dict) -> float:
    lower = float(cfg["probe_min_relative_delta"]) * eta
    upper = min(float(cfg["probe_max_relative_delta"]) * eta, 0.49 * eta)
    return float(np.clip(float(proposed), lower, upper))


def _select_probe_target(
    eta: float,
    shared_gain: float,
    noise_se: float,
    pilot_delta: float,
    cfg: dict,
    *,
    center_beta_se: float = 0.0,
    same_control_beta_floor: float = 0.0,
    pilot_response_resolved: bool = True,
) -> tuple[dict, list[dict], float]:
    """Select a target-derived stencil without conditioning checkpoint inclusion.

    Center-law uncertainty and the native same-control floor are retained as
    diagnostics. They do not veto a paired response: common-random-number
    differencing estimates that response directly, while checkpoint uncertainty
    is propagated by the hierarchical bootstrap. The pilot never imposes a
    lower bound on inferential displacements. When its response is unresolved,
    a pre-registered fixed primary stencil is returned instead.
    """
    minimum_delta = float(cfg["probe_min_relative_delta"]) * eta
    maximum_delta = min(
        float(cfg["probe_max_relative_delta"]) * eta, 0.49 * eta
    )
    minimum_scale = min(float(scale) for scale in cfg["fisher_probe_scales"])
    maximum_scale = max(float(scale) for scale in cfg["fisher_probe_scales"])
    minimum_primary_delta = minimum_delta / minimum_scale
    maximum_primary_delta = maximum_delta / maximum_scale
    multiplier = float(cfg["probe_resolution_multiplier"])
    candidates = []
    for target in cfg["fisher_probe_target_ladder"]:
        raw_proposed = (
            float(target) / (2.0 * shared_gain)
            if np.isfinite(shared_gain) and shared_gain > 0.0 else float("inf")
        )
        proposed = (
            float(np.clip(
                raw_proposed, minimum_primary_delta, maximum_primary_delta
            ))
            if np.isfinite(raw_proposed)
            else float(cfg["probe_fallback_primary_relative_delta"]) * eta
        )
        predicted_target_ratio = (
            2.0 * shared_gain * proposed / float(target)
            if np.isfinite(shared_gain) and shared_gain > 0.0
            else float("nan")
        )
        candidates.append({
            "target_delta_beta": float(target),
            "raw_proposed_control_delta": float(raw_proposed),
            "proposed_control_delta": float(proposed),
            "control_delta_clipped_to_inferential_budget": bool(
                np.isfinite(raw_proposed)
                and not math.isclose(proposed, raw_proposed, rel_tol=1e-12)
            ),
            "predicted_target_ratio": float(predicted_target_ratio),
            "predicted_target_ratio_supported": bool(
                np.isfinite(predicted_target_ratio)
                and float(cfg["min_probe_target_ratio"])
                <= predicted_target_ratio
                <= float(cfg["max_probe_target_ratio"])
            ),
            "resolved_against_pilot_noise": bool(
                np.isfinite(noise_se)
                and float(target) >= multiplier * noise_se
            ),
            "resolved_against_center_noise": bool(
                np.isfinite(center_beta_se)
                and float(target) >= multiplier * center_beta_se
            ),
            "clears_same_control_floor": bool(
                np.isfinite(same_control_beta_floor)
                and float(target) >= same_control_beta_floor
            ),
            # Inferential scales certify themselves through their independent
            # signed and quadratic fits; they need not exceed the pilot scale.
            "inferential_scales_self_certified": True,
            "reachable_in_control_budget": bool(
                np.isfinite(proposed)
                and minimum_scale * proposed >= minimum_delta
                and maximum_scale * proposed <= maximum_delta
            ),
            "inferential_fallback_used": False,
        })
    selected = None
    if pilot_response_resolved:
        selected = next((
            candidate for candidate in candidates
            if candidate["resolved_against_pilot_noise"]
            and candidate["predicted_target_ratio_supported"]
            and candidate["reachable_in_control_budget"]
        ), None)
    if selected is None:
        selected = dict(candidates[0])
        fallback = float(cfg["probe_fallback_primary_relative_delta"]) * eta
        selected["proposed_control_delta"] = float(np.clip(
            fallback, minimum_primary_delta, maximum_primary_delta
        ))
        selected["control_delta_clipped_to_inferential_budget"] = not math.isclose(
            selected["proposed_control_delta"], fallback, rel_tol=1e-12
        )
        predicted_ratio = (
            2.0 * shared_gain * selected["proposed_control_delta"]
            / selected["target_delta_beta"]
            if np.isfinite(shared_gain) and shared_gain > 0.0
            else float("nan")
        )
        selected["predicted_target_ratio"] = float(predicted_ratio)
        selected["predicted_target_ratio_supported"] = bool(
            np.isfinite(predicted_ratio)
            and float(cfg["min_probe_target_ratio"])
            <= predicted_ratio
            <= float(cfg["max_probe_target_ratio"])
        )
        selected["reachable_in_control_budget"] = True
        selected["inferential_fallback_used"] = True
    selected_delta = _bounded_probe_delta(
        eta,
        selected["proposed_control_delta"],
        cfg,
    )
    return selected, candidates, selected_delta


def _same_control_response_floor(state: dict, cfg: dict) -> dict:
    """Estimate native beta resolution without changing the placement estimand."""
    block_means = _block_pooled_beta_estimates(
        list(state.get("tau_measurement_samples", [])), cfg
    )
    pairwise = np.asarray([
        abs(float(block_means[j] - block_means[i]))
        for i in range(block_means.size)
        for j in range(i + 1, block_means.size)
    ])
    floor = (
        float(np.quantile(pairwise, float(cfg["response_floor_quantile"])))
        if pairwise.size else 0.0
    )
    placement_target = float(cfg["placement_target_delta_beta"])
    placement_resolution_floor = (
        float(cfg["response_beta_floor_multiplier"]) * floor
    )
    return {
        "beta_floor": floor,
        "probe_target": float(cfg["fisher_probe_target_delta_beta"]),
        "placement_target": placement_target,
        "placement_resolution_floor": placement_resolution_floor,
        "placement_target_resolved": bool(
            placement_target >= placement_resolution_floor
        ),
        "num_block_pairs": int(pairwise.size),
    }


def _checkpoint_probe_calibration(
    state: dict, cfg: dict, device, seeds: list[int]
) -> dict:
    """Choose scale without allowing pilot outcomes to select checkpoints.

    Independent pilot ladders estimate paired-response precision. The first
    resolved scale may tune the inferential stencil, but a failure at every pilot
    scale selects a fixed pre-registered fallback and still launches all response
    branches. Pilot samples never enter the inferential fit.
    """
    eta = float(state["eta_g"])
    same_control_beta_floor = float(
        _same_control_response_floor(state, cfg)["beta_floor"]
    )
    pilot_attempts = []
    rows = []
    multiplier = float(cfg["probe_resolution_multiplier"])
    for scale_index, relative_delta in enumerate(
        cfg["probe_pilot_relative_deltas"]
    ):
        pilot_delta = _bounded_probe_delta(
            eta, float(relative_delta) * eta, cfg
        )
        scale_seeds = [
            int(seed) + 100_003 * scale_index for seed in seeds
        ]
        pilots = [
            _central_probe(state, cfg, device, eta, pilot_delta, pilot_seed)
            for pilot_seed in scale_seeds
        ]
        usable = [
            probe for probe in pilots
            if all(
                probe[branch]["measurement_stationary"]
                for branch in ("minus", "center", "plus")
            )
        ]
        pilot_dbs = np.asarray([
            probe["delta_beta"] for probe in usable
        ], dtype=float)
        broadening_fraction = (
            float(np.mean(pilot_dbs < 0.0)) if pilot_dbs.size else 0.0
        )
        noise_se = (
            float(np.std(pilot_dbs, ddof=1) / math.sqrt(pilot_dbs.size))
            if pilot_dbs.size >= 2 else float("inf")
        )
        center_betas = np.asarray([
            probe["center"]["beta_hat"] for probe in usable
        ], dtype=float)
        center_beta_se = (
            float(np.std(center_betas, ddof=1) / math.sqrt(center_betas.size))
            if center_betas.size >= 2 else float("inf")
        )
        if usable:
            pooled_minus = np.concatenate([
                np.asarray(probe["minus"]["tau_gelr"], dtype=float)
                for probe in usable
            ])
            pooled_plus = np.concatenate([
                np.asarray(probe["plus"]["tau_gelr"], dtype=float)
                for probe in usable
            ])
            pooled_db = float(
                _beta_from_pooled_spectrum(pooled_plus, cfg)
                - _beta_from_pooled_spectrum(pooled_minus, cfg)
            )
            shared_gain = abs(pooled_db) / (2.0 * pilot_delta)
        else:
            pooled_db = float("nan")
            shared_gain = float("nan")
        response_resolved = bool(
            len(usable) == len(seeds)
            and np.isfinite(pooled_db)
            and np.isfinite(noise_se)
            and abs(pooled_db) >= max(
                multiplier * noise_se,
                float(cfg["min_response_delta_beta"]),
            )
        )
        attempt = {
            "scale_index": int(scale_index),
            "relative_delta": float(pilot_delta / eta),
            "pilot_delta": float(pilot_delta),
            "pooled_delta_beta": float(pooled_db),
            "shared_gain": float(shared_gain),
            "noise_se": float(noise_se),
            "center_beta_se": float(center_beta_se),
            "broadening_fraction": float(broadening_fraction),
            "stationary_fraction": float(len(usable) / max(len(pilots), 1)),
            "response_resolved": response_resolved,
        }
        pilot_attempts.append(attempt)
        for replicate, (pilot_seed, probe) in enumerate(zip(scale_seeds, pilots)):
            rows.append({
                "pilot_scale_index": int(scale_index),
                "pilot_relative_delta": float(pilot_delta / eta),
                "probe_replicate": int(replicate),
                "calibration_seed": int(pilot_seed),
                "pilot_control_delta": float(pilot_delta),
                "pilot_delta_beta": float(probe["delta_beta"]),
                "pilot_symmetric_kl": float(probe["symmetric_kl"]),
                "pilot_stationary": int(all(
                    probe[branch]["measurement_stationary"]
                    for branch in ("minus", "center", "plus")
                )),
            })
        if response_resolved:
            break

    selected_attempt = next(
        (attempt for attempt in pilot_attempts if attempt["response_resolved"]),
        None,
    )
    if selected_attempt is None:
        finite_attempts = [
            attempt for attempt in pilot_attempts
            if np.isfinite(attempt["shared_gain"])
        ]
        selected_attempt = (
            finite_attempts[-1] if finite_attempts else pilot_attempts[-1]
        )
    pilot_response_resolved = bool(selected_attempt["response_resolved"])
    pilot_delta = float(selected_attempt["pilot_delta"])
    pooled_db = float(selected_attempt["pooled_delta_beta"])
    shared_gain = float(selected_attempt["shared_gain"])
    noise_se = float(selected_attempt["noise_se"])
    center_beta_se = float(selected_attempt["center_beta_se"])
    broadening_fraction = float(selected_attempt["broadening_fraction"])

    selected, candidates, selected_delta = _select_probe_target(
        eta,
        shared_gain,
        noise_se,
        pilot_delta,
        cfg,
        center_beta_se=center_beta_se,
        same_control_beta_floor=same_control_beta_floor,
        pilot_response_resolved=pilot_response_resolved,
    )
    response_calibrated = pilot_response_resolved
    return {
        "calibrated": response_calibrated,
        "response_probe_calibrated": response_calibrated,
        "outcome_neutral_response_execution": True,
        "pilot_response_resolved": pilot_response_resolved,
        "pilot_selected_scale_index": int(selected_attempt["scale_index"]),
        "pilot_selected_relative_delta": float(
            selected_attempt["relative_delta"]
        ),
        "pilot_num_scales_attempted": len(pilot_attempts),
        "pilot_attempts": pilot_attempts,
        "pilot_delta": float(pilot_delta),
        "pilot_pooled_delta_beta": float(pooled_db),
        "pilot_pooled_response_broadening": bool(
            np.isfinite(pooled_db) and pooled_db < 0.0
        ),
        "pilot_gain": float(shared_gain),
        "pilot_delta_beta_standard_error": float(noise_se),
        "pilot_center_beta_standard_error": float(center_beta_se),
        "same_control_beta_floor": same_control_beta_floor,
        "pilot_broadening_fraction": float(broadening_fraction),
        "pilot_stationary_fraction": float(
            selected_attempt["stationary_fraction"]
        ),
        "selected_target_delta_beta": float(selected["target_delta_beta"]),
        "selected_primary_control_delta": float(selected_delta),
        "selected_target_resolved": bool(
            selected["resolved_against_pilot_noise"]
        ),
        "selected_target_center_resolved": bool(
            selected["resolved_against_center_noise"]
        ),
        "selected_target_clears_same_control_floor": bool(
            selected["clears_same_control_floor"]
        ),
        "inferential_scales_self_certified": bool(
            selected["inferential_scales_self_certified"]
        ),
        "selected_control_delta_clipped_to_inferential_budget": bool(
            selected["control_delta_clipped_to_inferential_budget"]
        ),
        "inferential_fallback_used": bool(
            selected["inferential_fallback_used"]
        ),
        "selected_predicted_target_ratio_supported": bool(
            selected["predicted_target_ratio_supported"]
        ),
        "selected_target_reachable": bool(
            selected["reachable_in_control_budget"]
        ),
        "target_ladder": candidates,
        "rows": rows,
    }


def _operational_branches(
    state: dict, cfg: dict, device, seed: int, probe_plan: dict
) -> dict:
    eta = float(state["eta_g"])
    common_seed = seed + 200_000
    response_floor = _same_control_response_floor(state, cfg)
    target_db = float(probe_plan["selected_target_delta_beta"])
    placement_target_db = float(response_floor["placement_target"])
    shared_gain = float(probe_plan["pilot_gain"])
    primary_delta = float(probe_plan["selected_primary_control_delta"])
    probe_cache: list[tuple[float, dict]] = []

    def probe_at(delta: float) -> dict:
        for cached_delta, cached_probe in probe_cache:
            if math.isclose(delta, cached_delta, rel_tol=1e-6, abs_tol=0.0):
                return cached_probe
        measured = _central_probe(state, cfg, device, eta, delta, common_seed)
        probe_cache.append((delta, measured))
        return measured

    fisher_probes: list[tuple[float, dict]] = []
    for scale in cfg["fisher_probe_scales"]:
        delta = _bounded_probe_delta(eta, float(scale) * primary_delta, cfg)
        if any(math.isclose(delta, old, rel_tol=1e-6, abs_tol=0.0)
               for old, _ in fisher_probes):
            continue
        fisher_probes.append((delta, probe_at(delta)))
    maximum_control_delta = min(
        float(cfg["probe_max_relative_delta"]) * eta, 0.49 * eta
    )
    proposed_placement_delta = (
        placement_target_db / shared_gain
        if np.isfinite(shared_gain) and shared_gain > 0.0
        else float("inf")
    )
    placement_target_resolved = bool(
        response_floor["placement_target_resolved"]
    )
    placement_target_within_local_probe_budget = bool(
        np.isfinite(proposed_placement_delta)
        and proposed_placement_delta <= maximum_control_delta
    )
    placement_probe_executed = bool(
        placement_target_resolved
        and placement_target_within_local_probe_budget
    )
    placement_delta = (
        _bounded_probe_delta(eta, proposed_placement_delta, cfg)
        if placement_probe_executed else float("nan")
    )
    placement_probe = (
        probe_at(placement_delta) if placement_probe_executed else None
    )
    primary = min(fisher_probes, key=lambda item: abs(item[0] - primary_delta))[1]
    secondary_target = _bounded_probe_delta(
        eta, float(cfg["probe_secondary_scale"]) * primary_delta, cfg
    )
    secondary_delta, secondary = min(
        fisher_probes, key=lambda item: abs(item[0] - secondary_target)
    )
    probe_branches_stationary = all(
        branch["measurement_stationary"]
        for probe in [item[1] for item in fisher_probes]
        for branch in (probe["minus"], probe["center"], probe["plus"])
    )
    response_control_spans = np.asarray([
        2.0 * delta for delta, _ in fisher_probes
    ], dtype=float)
    inferential_ladder_complete = bool(
        len(fisher_probes) >= int(cfg["min_fisher_probe_scales"])
        and all(probe["estimable"] for _, probe in fisher_probes)
    )
    response_delta_betas = np.asarray(
        [probe["delta_beta"] for _, probe in fisher_probes]
        if inferential_ladder_complete
        else [float("nan")] * len(fisher_probes),
        dtype=float,
    )
    gain_fit = signed_response_fit(
        response_control_spans,
        response_delta_betas,
        min_scales=int(cfg["min_fisher_probe_scales"]),
    )
    linearity_error = float(gain_fit["relative_rmse"])
    probe_target_ratio = (
        abs(primary["delta_beta"]) / target_db
        if primary["estimable"] else float("nan")
    )

    directional_derivative = float(gain_fit["derivative"])
    directional_gain = float(gain_fit["gain"])
    directional_gain_log_eta = eta * directional_gain
    placement_effort = linearized_placement_effort(
        placement_target_db, directional_gain
    )
    placement_effort_log_eta = linearized_placement_effort(
        placement_target_db, directional_gain_log_eta
    )
    if placement_probe is not None and placement_probe["estimable"]:
        reference = placement_probe["center"]
        realized_responses = [
            abs(float(placement_probe["plus"]["beta_hat"] - reference["beta_hat"])),
            abs(float(placement_probe["minus"]["beta_hat"] - reference["beta_hat"])),
        ]
        placement_success = max(realized_responses) >= placement_target_db
        response_asymmetry = abs(realized_responses[0] - realized_responses[1])
        response_asymmetry_ratio = response_asymmetry / max(
            float(np.mean(realized_responses)), 1e-12
        )
    else:
        placement_success = float("nan")
        response_asymmetry = float("nan")
        response_asymmetry_ratio = float("nan")

    min_db = float(cfg["min_response_delta_beta"])
    fisher_delta_betas = response_delta_betas.copy()
    fisher_symmetric_kls = np.asarray(
        [probe["symmetric_kl"] for _, probe in fisher_probes]
        if inferential_ladder_complete
        else [float("nan")] * len(fisher_probes),
        dtype=float,
    )
    fisher_fit = quadratic_fisher_fit(
        fisher_delta_betas,
        fisher_symmetric_kls,
        min_abs_delta_beta=min_db,
        min_scales=int(cfg["min_fisher_probe_scales"]),
    )
    fisher_direct = float(fisher_fit["fisher"])
    primary_single_fisher = paired_fisher_information(
        np.asarray([primary["delta_beta"]]),
        np.asarray([primary["symmetric_kl"]]),
        min_abs_delta_beta=min_db,
    )
    fisher_secondary = paired_fisher_information(
        np.asarray([secondary["delta_beta"]]),
        np.asarray([secondary["symmetric_kl"]]),
        min_abs_delta_beta=min_db,
    )
    if (
        np.isfinite(primary_single_fisher) and primary_single_fisher > 0.0
        and np.isfinite(fisher_secondary) and fisher_secondary > 0.0
    ):
        fisher_quadraticity_ratio = float(
            fisher_secondary / primary_single_fisher
        )
    else:
        fisher_quadraticity_ratio = float("nan")
    fisher_quadraticity_error = float(fisher_fit["relative_rmse"])
    primary_kl = float(primary["symmetric_kl"])
    secondary_kl = float(secondary["symmetric_kl"])
    secondary_to_primary_kl_ratio = (
        secondary_kl / primary_kl if primary_kl > 0.0 else float("nan")
    )
    expected_secondary_to_primary_kl_ratio = (
        (secondary["delta_beta"] / primary["delta_beta"]) ** 2
        if primary["delta_beta"] != 0.0 else float("nan")
    )

    # Maintenance deliberately retains a fixed raw control variance. It measures
    # tolerance consumption and is not reused to decide whether the Fisher probe
    # has sufficient spectral-coordinate displacement.
    offsets = _centered_offsets(
        int(cfg["maintenance_replicas"]), float(cfg["maintenance_control_std"])
    )
    maintenance_db, maintenance_kl, maintenance_offsets = [], [], []
    intervention_rows = []
    branch_diagnostics = []
    branch_ids = set()
    branch_roles: dict[int, list[str]] = {}

    def register_branches(role: str, *branches: dict) -> None:
        # Placement and response stencils may reuse a branch. Count each realized
        # continuation once so the stationarity fraction is not artificially
        # weighted by an implementation reuse.
        for branch in branches:
            marker = id(branch)
            branch_roles.setdefault(marker, []).append(role)
            if marker not in branch_ids:
                branch_ids.add(marker)
                branch_diagnostics.append(branch)

    named_probes: list[tuple[str, dict]] = []
    seen_probes = set()
    for index, (delta, probe) in enumerate(fisher_probes):
        labels = [f"fisher_scale_{index}"]
        if probe is primary:
            labels.append("primary")
        if probe is secondary:
            labels.append("secondary")
        name = "_".join(labels)
        if id(probe) not in seen_probes:
            named_probes.append((name, probe))
            seen_probes.add(id(probe))
    if placement_probe is not None:
        named_probes.append(("placement", placement_probe))
    for name, probe in named_probes:
        register_branches(f"{name}_minus", probe["minus"])
        register_branches(f"{name}_center", probe["center"])
        register_branches(f"{name}_plus", probe["plus"])
    for j, offset in enumerate(offsets):
        branch_seed = seed + 300_000 + 101 * j
        maintenance_reference, perturbed = _continue_branch_group(
            state,
            cfg,
            device,
            [eta, eta + float(offset)],
            [branch_seed, branch_seed],
            [branch_seed, branch_seed],
        )
        register_branches(f"maintenance_{j}_reference", maintenance_reference)
        register_branches(f"maintenance_{j}_perturbed", perturbed)
        db = float(perturbed["beta_hat"] - maintenance_reference["beta_hat"])
        kl = _paired_kl(cfg, maintenance_reference, perturbed)
        pair_stationary = bool(
            maintenance_reference["measurement_stationary"]
            and perturbed["measurement_stationary"]
        )
        if pair_stationary:
            maintenance_db.append(db)
            maintenance_kl.append(kl)
            maintenance_offsets.append(float(offset))
        intervention_rows.append({
            "kind": "controlled_maintenance",
            "delta_control": float(offset),
            "delta_beta": db,
            "symmetric_kl": kl,
            "reference_equilibration_steps": maintenance_reference[
                "equilibration_steps"
            ],
            "perturbed_equilibration_steps": perturbed["equilibration_steps"],
            "reference_censored": int(
                maintenance_reference["equilibration_censored"]
            ),
            "perturbed_censored": int(perturbed["equilibration_censored"]),
        })

    mean_kl = float(np.mean(maintenance_kl)) if maintenance_kl else float("nan")
    beta_mse = (
        float(np.mean(np.square(maintenance_db))) if maintenance_db else float("nan")
    )
    control_variance = (
        float(np.mean(np.square(maintenance_offsets)))
        if maintenance_offsets else float("nan")
    )
    gain_rms = (
        math.sqrt(beta_mse / control_variance)
        if beta_mse >= 0.0 and control_variance > 0.0 else float("nan")
    )
    epsilon = float(cfg["epsilon_kl"])
    load = maintenance_load(mean_kl, epsilon) if np.isfinite(mean_kl) else float("nan")
    tolerance = (
        maintenance_tolerance_radius(epsilon, fisher_direct)
        if np.isfinite(fisher_direct) and fisher_direct > 0.0 else float("nan")
    )

    native_kls = []
    for j in range(int(cfg["native_maintenance_replicas"])):
        seed_a = seed + 400_000 + 2 * j
        seed_b = seed + 400_001 + 2 * j
        a, b = _continue_branch_group(
            state,
            cfg,
            device,
            [eta, eta],
            [seed_a, seed_b],
            [seed_a, seed_b],
        )
        register_branches(f"native_{j}_a", a)
        register_branches(f"native_{j}_b", b)
        if a["measurement_stationary"] and b["measurement_stationary"]:
            native_kl = _paired_native_kl(cfg, a, b)
            if np.isfinite(native_kl):
                native_kls.append(native_kl)
    native_load = (
        maintenance_load(float(np.mean(native_kls)), epsilon)
        if native_kls else float("nan")
    )

    for name, probe in named_probes:
        probe_reference = probe["center"]
        intervention_rows.extend([
            {
                "kind": f"{name}_probe_minus",
                "delta_control": -probe["delta_control"],
                "delta_beta": float(
                    probe["minus"]["beta_hat"] - probe_reference["beta_hat"]
                ),
                "symmetric_kl": _paired_kl(cfg, probe_reference, probe["minus"]),
                "reference_equilibration_steps": probe_reference[
                    "equilibration_steps"
                ],
                "perturbed_equilibration_steps": probe["minus"][
                    "equilibration_steps"
                ],
                "reference_censored": int(
                    probe_reference["equilibration_censored"]
                ),
                "perturbed_censored": int(
                    probe["minus"]["equilibration_censored"]
                ),
            },
            {
                "kind": f"{name}_probe_plus",
                "delta_control": probe["delta_control"],
                "delta_beta": float(
                    probe["plus"]["beta_hat"] - probe_reference["beta_hat"]
                ),
                "symmetric_kl": _paired_kl(cfg, probe_reference, probe["plus"]),
                "reference_equilibration_steps": probe_reference[
                    "equilibration_steps"
                ],
                "perturbed_equilibration_steps": probe["plus"][
                    "equilibration_steps"
                ],
                "reference_censored": int(
                    probe_reference["equilibration_censored"]
                ),
                "perturbed_censored": int(
                    probe["plus"]["equilibration_censored"]
                ),
            },
        ])
    for index, (_, probe) in enumerate(fisher_probes):
        intervention_rows.append({
            "kind": f"fisher_probe_pair_scale_{index}",
            "delta_control": 2.0 * probe["delta_control"],
            "delta_beta": probe["delta_beta"],
            "symmetric_kl": probe["symmetric_kl"],
            "reference_equilibration_steps": probe["minus"]["equilibration_steps"],
            "perturbed_equilibration_steps": probe["plus"]["equilibration_steps"],
            "reference_censored": int(probe["minus"]["equilibration_censored"]),
            "perturbed_censored": int(probe["plus"]["equilibration_censored"]),
        })

    branch_records = []
    for branch in branch_diagnostics:
        marker = id(branch)
        branch_records.append({
            **branch,
            "branch_role": ";".join(dict.fromkeys(branch_roles[marker])),
        })

    def branch_family_summary(family: str, role_prefixes: tuple[str, ...]) -> dict:
        members = [
            branch for branch in branch_diagnostics
            if any(
                role.startswith(role_prefixes)
                for role in branch_roles[id(branch)]
            )
        ]
        if not members:
            return {
                f"{family}_branches_executed": False,
                f"{family}_n_branch_diagnostics": 0,
                f"{family}_min_branch_support_fraction": float("nan"),
                f"{family}_max_branch_boundary_hit_fraction": float("nan"),
                f"{family}_max_branch_lambda_ratio": float("nan"),
                f"{family}_max_branch_frozen_fraction": float("nan"),
                f"{family}_branch_active_mask_fallback": True,
                f"{family}_branch_stationary_fraction": float("nan"),
                f"{family}_branch_censoring_fraction": float("nan"),
            }
        return {
            f"{family}_branches_executed": True,
            f"{family}_n_branch_diagnostics": len(members),
            f"{family}_min_branch_support_fraction": float(min(
                branch["support_fraction"] for branch in members
            )),
            f"{family}_max_branch_boundary_hit_fraction": float(max(
                branch["boundary_hit_fraction"] for branch in members
            )),
            f"{family}_max_branch_lambda_ratio": float(max(
                branch["lambda_ratio"] for branch in members
            )),
            f"{family}_max_branch_frozen_fraction": float(max(
                branch["frozen_fraction"] for branch in members
            )),
            f"{family}_branch_active_mask_fallback": bool(any(
                branch["active_mask_fallback"] for branch in members
            )),
            f"{family}_branch_stationary_fraction": float(np.mean([
                branch["measurement_stationary"] for branch in members
            ])),
            f"{family}_branch_censoring_fraction": float(np.mean([
                branch["equilibration_censored"] for branch in members
            ])),
        }

    response_branch_summary = branch_family_summary(
        "response", ("fisher_scale_",)
    )
    placement_branch_summary = branch_family_summary(
        "placement", ("placement_",)
    )
    maintenance_branch_summary = branch_family_summary(
        "maintenance", ("maintenance_", "native_")
    )

    return {
        "eta_g": eta,
        "baseline_beta": float(state["beta_hat"]),
        "probe_precision_calibrated": bool(probe_plan["calibrated"]),
        "response_probe_calibrated": bool(probe_plan["calibrated"]),
        "pilot_response_resolved": bool(probe_plan["pilot_response_resolved"]),
        "outcome_neutral_response_execution": True,
        "inferential_fallback_used": bool(
            probe_plan["inferential_fallback_used"]
        ),
        "pilot_selected_scale_index": int(
            probe_plan["pilot_selected_scale_index"]
        ),
        "pilot_selected_relative_delta": float(
            probe_plan["pilot_selected_relative_delta"]
        ),
        "pilot_num_scales_attempted": int(
            probe_plan["pilot_num_scales_attempted"]
        ),
        "response_branches_executed": True,
        "pilot_control_delta": float(probe_plan["pilot_delta"]),
        "inferential_scales_self_certified": bool(
            probe_plan["inferential_scales_self_certified"]
        ),
        "probe_scale_ladder_within_control_budget": bool(
            probe_plan["selected_target_reachable"]
        ),
        "probe_control_delta_clipped_to_inferential_budget": bool(
            probe_plan["selected_control_delta_clipped_to_inferential_budget"]
        ),
        "predicted_probe_target_ratio_supported": bool(
            probe_plan["selected_predicted_target_ratio_supported"]
        ),
        "inferential_probe_ladder_complete": inferential_ladder_complete,
        "pilot_gain": float(probe_plan["pilot_gain"]),
        "pilot_delta_beta_standard_error": float(
            probe_plan["pilot_delta_beta_standard_error"]
        ),
        "pilot_broadening_fraction": float(
            probe_plan["pilot_broadening_fraction"]
        ),
        "shared_primary_control_delta": float(primary_delta),
        "directional_derivative": directional_derivative,
        "directional_gain": directional_gain,
        "directional_derivative_standard_error": float(
            gain_fit["derivative_standard_error"]
        ),
        "directional_gain_log_eta": directional_gain_log_eta,
        "secondary_gain": float(secondary["gain"]),
        "probe_linearity_error": float(linearity_error),
        "gain_fit_intercept": float(gain_fit["intercept"]),
        "gain_fit_r_squared": float(gain_fit["r_squared"]),
        "gain_fit_noise_fraction": float(gain_fit["noise_fraction"]),
        "gain_fit_num_scales": int(gain_fit["num_scales"]),
        "directional_response_broadening": bool(gain_fit["broadening"]),
        "probe_control_delta": float(primary["delta_control"]),
        "probe_relative_delta": float(primary["delta_control"] / eta),
        "probe_delta_beta": float(primary["delta_beta"]),
        "probe_target_ratio": float(probe_target_ratio),
        "same_control_beta_floor": float(response_floor["beta_floor"]),
        "fisher_probe_target_delta_beta": target_db,
        "placement_target_delta_beta": placement_target_db,
        "placement_resolution_floor": float(
            response_floor["placement_resolution_floor"]
        ),
        "placement_target_resolved_against_native_floor": (
            placement_target_resolved
        ),
        "placement_target_within_local_probe_budget": (
            placement_target_within_local_probe_budget
        ),
        "placement_probe_executed": placement_probe_executed,
        "placement_probe_control_delta": float(placement_delta),
        "placement_probe_relative_delta": (
            float(placement_delta / eta)
            if placement_probe_executed else float("nan")
        ),
        "placement_probe_delta_beta": (
            float(placement_probe["delta_beta"])
            if placement_probe is not None else float("nan")
        ),
        "response_floor_block_pairs": int(response_floor["num_block_pairs"]),
        "probe_branches_stationary": bool(probe_branches_stationary),
        "gain_rms": gain_rms,
        "placement_effort": placement_effort,
        "placement_effort_log_eta": placement_effort_log_eta,
        "placement_success": float(placement_success),
        "response_asymmetry": response_asymmetry,
        "response_asymmetry_ratio": response_asymmetry_ratio,
        "directional_gain_window_block_std": primary["gain_block_std"],
        "fisher_direct": fisher_direct,
        "fisher_secondary": fisher_secondary,
        "fisher_window_block_std": primary["fisher_block_std"],
        "measurement_blocks": primary["measurement_blocks"],
        "fisher_quadraticity_ratio": fisher_quadraticity_ratio,
        "fisher_quadraticity_error": fisher_quadraticity_error,
        "fisher_fit_intercept": float(fisher_fit["intercept"]),
        "fisher_fit_r_squared": float(fisher_fit["r_squared"]),
        "fisher_fit_noise_fraction": float(fisher_fit["noise_fraction"]),
        "fisher_fit_num_scales": int(fisher_fit["num_scales"]),
        "secondary_to_primary_kl_ratio": float(secondary_to_primary_kl_ratio),
        "expected_secondary_to_primary_kl_ratio": float(
            expected_secondary_to_primary_kl_ratio
        ),
        "fisher_delta_betas": fisher_delta_betas,
        "fisher_symmetric_kls": fisher_symmetric_kls,
        "response_control_spans": response_control_spans,
        "response_delta_betas": response_delta_betas,
        "fisher_probe_pairs": [
            {
                "delta_control": float(delta),
                "minus": probe["minus"],
                "center": probe["center"],
                "plus": probe["plus"],
            }
            for delta, probe in fisher_probes
        ] if inferential_ladder_complete else [],
        # One independently continued, unperturbed center law per probe
        # replicate defines the time-local operating coordinate. The same center
        # branch is reused across that replicate's scale ladder by construction.
        "operational_center": (
            primary["center"] if inferential_ladder_complete else None
        ),
        "secondary_fisher_delta_betas": np.asarray(
            [secondary["delta_beta"]], dtype=float
        ),
        "secondary_fisher_symmetric_kls": np.asarray(
            [secondary["symmetric_kl"]], dtype=float
        ),
        "maintenance_tolerance": tolerance,
        "maintenance_load": load,
        "native_maintenance_load": native_load,
        "sigma_beta_sq": beta_mse,
        "control_variance": control_variance,
        "maintenance_delta_betas": np.asarray(maintenance_db, dtype=float),
        "maintenance_symmetric_kls": np.asarray(maintenance_kl, dtype=float),
        "maintenance_control_offsets": np.asarray(maintenance_offsets, dtype=float),
        "n_resolved_fisher_pairs": int(np.sum(
            np.abs(fisher_delta_betas) >= min_db
        )),
        "n_resolved_secondary_fisher_pairs": int(
            abs(secondary["delta_beta"]) >= min_db
        ),
        "n_resolved_maintenance_pairs": int(
            np.sum(np.abs(maintenance_db) >= min_db)
        ),
        "min_branch_support_fraction": float(
            min(b["support_fraction"] for b in branch_diagnostics)
        ),
        "max_branch_boundary_hit_fraction": float(
            max(b["boundary_hit_fraction"] for b in branch_diagnostics)
        ),
        "max_branch_lambda_ratio": float(max(b["lambda_ratio"] for b in branch_diagnostics)),
        "max_branch_frozen_fraction": float(
            max(b["frozen_fraction"] for b in branch_diagnostics)
        ),
        "max_branch_active_mask_mismatch_fraction": float(max(
            b.get("active_mask_mismatch_fraction", 0.0)
            for b in branch_diagnostics
        )),
        "branch_active_mask_fallback": bool(
            any(b["active_mask_fallback"] for b in branch_diagnostics)
        ),
        "branch_stationary_fraction": float(
            np.mean([b["measurement_stationary"] for b in branch_diagnostics])
        ),
        "max_branch_native_ks_ratio": float(max(
            b.get("between_to_within_ks_ratio", float("inf"))
            for b in branch_diagnostics
        )),
        "branch_censoring_fraction": float(
            np.mean([b["equilibration_censored"] for b in branch_diagnostics])
        ),
        "median_branch_equilibration_steps": float(np.median([
            b["equilibration_steps"]
            for b in branch_diagnostics if not b["equilibration_censored"]
        ])) if any(not b["equilibration_censored"] for b in branch_diagnostics)
        else float("nan"),
        "median_branch_censoring_steps": float(np.median([
            b["equilibration_steps"]
            for b in branch_diagnostics if b["equilibration_censored"]
        ])) if any(b["equilibration_censored"] for b in branch_diagnostics)
        else float("nan"),
        "max_branch_stationarity_rel_drift": float(
            max(b["beta_stationarity_rel_drift"] for b in branch_diagnostics)
        ),
        "max_branch_stationarity_trend_t": float(
            max(b["beta_stationarity_trend_t"] for b in branch_diagnostics)
        ),
        "max_branch_spectral_stationarity_rel_drift": float(
            max(b["spectral_stationarity_rel_drift"] for b in branch_diagnostics)
        ),
        "max_branch_spectral_stationarity_trend_t": float(
            max(b["spectral_stationarity_trend_t"] for b in branch_diagnostics)
        ),
        "n_branch_diagnostics": len(branch_diagnostics),
        "branch_beta_traces": [b["beta_trace"] for b in branch_diagnostics],
        "branch_diagnostics": branch_records,
        "intervention_rows": intervention_rows,
        **response_branch_summary,
        **placement_branch_summary,
        **maintenance_branch_summary,
    }


def _pooled_checkpoint_probe_fit(operations: list[dict], cfg: dict) -> dict:
    """Fit one signed response with replicate-specific nuisance floors."""
    empty_gain = signed_response_fit(
        np.asarray([]), np.asarray([]), int(cfg["min_fisher_probe_scales"])
    )
    empty_fisher = quadratic_fisher_fit(
        np.asarray([]), np.asarray([]),
        min_abs_delta_beta=float(cfg["min_response_delta_beta"]),
        min_scales=int(cfg["min_fisher_probe_scales"]),
    )
    if not operations:
        return {"gain": empty_gain, "fisher": empty_fisher}
    def pair_is_estimable(pair: dict) -> bool:
        return all(
            bool(pair[branch].get("measurement_stationary", True))
            and not bool(pair[branch].get("equilibration_censored", False))
            for branch in ("minus", "center", "plus")
        )

    pair_counts = [len(operation.get("fisher_probe_pairs", [])) for operation in operations]
    if not pair_counts or min(pair_counts) < int(cfg["min_fisher_probe_scales"]):
        return {"gain": empty_gain, "fisher": empty_fisher}
    if any(
        not pair_is_estimable(pair)
        for operation in operations
        for pair in operation.get("fisher_probe_pairs", [])
    ):
        return {"gain": empty_gain, "fisher": empty_fisher}
    num_scales = min(pair_counts)
    span_groups, delta_beta_groups, symmetric_kl_groups = [], [], []
    for operation in operations:
        pairs = operation["fisher_probe_pairs"][:num_scales]
        spans = np.asarray([
            2.0 * float(pair["delta_control"]) for pair in pairs
        ], dtype=float)
        def branch_beta(branch: dict) -> float:
            value = float(branch.get("beta_hat", float("nan")))
            if np.isfinite(value):
                return value
            return _beta_from_pooled_spectrum(
                np.asarray(branch["tau_gelr"], dtype=float), cfg
            )
        delta_betas = np.asarray([
            branch_beta(pair["plus"]) - branch_beta(pair["minus"])
            for pair in pairs
        ], dtype=float)
        symmetric_kls = np.asarray([
            _paired_kl(cfg, pair["minus"], pair["plus"])
            for pair in pairs
        ], dtype=float)
        span_groups.append(spans)
        delta_beta_groups.append(delta_betas)
        symmetric_kl_groups.append(symmetric_kls)
    reference_spans = span_groups[0]
    if any(
        not np.allclose(spans, reference_spans, rtol=1e-6, atol=0.0)
        for spans in span_groups[1:]
    ):
        return {"gain": empty_gain, "fisher": empty_fisher}
    displayed_delta_betas = np.median(
        np.stack(delta_beta_groups), axis=0
    )
    displayed_symmetric_kls = np.median(
        np.stack(symmetric_kl_groups), axis=0
    )
    return {
        "gain": pooled_signed_response_fit(
            span_groups,
            delta_beta_groups,
            int(cfg["min_fisher_probe_scales"]),
        ),
        "fisher": pooled_quadratic_fisher_fit(
            delta_beta_groups,
            symmetric_kl_groups,
            min_abs_delta_beta=float(cfg["min_response_delta_beta"]),
            min_scales=int(cfg["min_fisher_probe_scales"]),
        ),
        "control_spans": reference_spans,
        "delta_betas": displayed_delta_betas,
        "symmetric_kls": displayed_symmetric_kls,
        "num_replicates": len(operations),
    }


def _center_law_diagnostics(operations: list[dict], cfg: dict) -> dict:
    """Pool one independent unperturbed center law per probe replicate."""
    candidate_centers = []
    for operation in operations:
        center = operation.get("operational_center")
        if center is None:
            pairs = operation.get("fisher_probe_pairs", [])
            center = pairs[0].get("center") if pairs else None
        if center is not None:
            candidate_centers.append(center)
    centers = [
        center for center in candidate_centers
        if bool(center.get("measurement_stationary", True))
        and not bool(center.get("equilibration_censored", False))
        and len(center.get("tau_gelr", []))
    ]

    def quality_summary() -> dict:
        if not candidate_centers:
            return {
                "candidate_count": 0,
                "stationary_fraction": 0.0,
                "min_support_fraction": float("nan"),
                "max_boundary_hit_fraction": float("nan"),
                "max_lambda_ratio": float("nan"),
                "max_frozen_fraction": float("nan"),
                "active_mask_fallback": True,
            }
        return {
            "candidate_count": len(candidate_centers),
            "stationary_fraction": float(len(centers) / len(candidate_centers)),
            "min_support_fraction": float(min(
                center.get("support_fraction", 0.0)
                for center in candidate_centers
            )),
            "max_boundary_hit_fraction": float(max(
                center.get("boundary_hit_fraction", float("inf"))
                for center in candidate_centers
            )),
            "max_lambda_ratio": float(max(
                center.get("lambda_ratio", float("inf"))
                for center in candidate_centers
            )),
            "max_frozen_fraction": float(max(
                center.get("frozen_fraction", 1.0)
                for center in candidate_centers
            )),
            "active_mask_fallback": bool(any(
                center.get("active_mask_fallback", True)
                for center in candidate_centers
            )),
        }

    quality = quality_summary()
    if not centers:
        return {
            "pooled_tau": np.asarray([], dtype=float),
            "beta": float("nan"),
            "beta_values": np.asarray([], dtype=float),
            "beta_std": float("nan"),
            "beta_se": float("nan"),
            "pairwise_kls": np.asarray([], dtype=float),
            "kl_load_median": float("nan"),
            "kl_load_max": float("nan"),
            "fisher_values": np.asarray([], dtype=float),
            "fisher_std": float("nan"),
            "count": 0,
            **quality,
        }
    pooled_tau = np.concatenate([
        np.asarray(center["tau_gelr"], dtype=float) for center in centers
    ])
    beta_values = np.asarray([
        _beta_from_pooled_spectrum(
            np.asarray(center["tau_gelr"], dtype=float), cfg
        )
        for center in centers
    ], dtype=float)
    beta_values = beta_values[np.isfinite(beta_values)]
    pairwise_kls = np.asarray([
        _paired_kl(cfg, centers[i], centers[j])
        for i in range(len(centers))
        for j in range(i + 1, len(centers))
    ], dtype=float)
    pairwise_kls = pairwise_kls[np.isfinite(pairwise_kls)]
    fisher_values = np.asarray([
        spectral_fisher_varlog(
            np.asarray(center["tau_gelr"], dtype=float), float(cfg["tau_min"])
        )
        for center in centers
    ], dtype=float)
    fisher_values = fisher_values[
        np.isfinite(fisher_values) & (fisher_values > 0.0)
    ]
    epsilon = float(cfg["epsilon_kl"])
    return {
        "pooled_tau": pooled_tau,
        "beta": _beta_from_pooled_spectrum(pooled_tau, cfg),
        "beta_values": beta_values,
        "beta_std": float(np.std(beta_values, ddof=1))
        if beta_values.size >= 2 else float("nan"),
        "beta_se": float(np.std(beta_values, ddof=1) / math.sqrt(beta_values.size))
        if beta_values.size >= 2 else float("nan"),
        "pairwise_kls": pairwise_kls,
        "kl_load_median": float(np.median(pairwise_kls) / epsilon)
        if pairwise_kls.size else float("nan"),
        "kl_load_max": float(np.max(pairwise_kls) / epsilon)
        if pairwise_kls.size else float("nan"),
        "fisher_values": fisher_values,
        "fisher_std": float(np.std(fisher_values, ddof=1))
        if fisher_values.size >= 2 else float("nan"),
        "count": len(centers),
        **quality,
    }


def _aggregate_operations(operations: list[dict], cfg: dict, rng=None) -> dict:
    if not operations:
        return {}
    if rng is None:
        selected = operations
    else:
        selected = [operations[int(i)] for i in rng.integers(0, len(operations), len(operations))]
    # Reproducibility is a property of the original independent replicates, not
    # of a bootstrap resample that may duplicate one unusually calm branch.
    reproducibility_source = operations

    def gain_fit(source: list[dict]) -> dict:
        return _pooled_checkpoint_probe_fit(source, cfg)["gain"]

    def fisher_fit(source: list[dict]) -> dict:
        return _pooled_checkpoint_probe_fit(source, cfg)["fisher"]

    pooled = _pooled_checkpoint_probe_fit(selected, cfg)
    pooled_gain = pooled["gain"]
    pooled_fisher = pooled["fisher"]
    selected_center = _center_law_diagnostics(selected, cfg)
    reproducibility_center = _center_law_diagnostics(
        reproducibility_source, cfg
    )

    def leave_one_out_values(
        source: list[dict], fitter, key: str, *, positive: bool = False
    ) -> np.ndarray:
        if len(source) < 3:
            return np.asarray([], dtype=float)
        values = []
        for omitted in range(len(source)):
            fit = fitter(source[:omitted] + source[omitted + 1:])
            estimate = fit.get(key, float("nan"))
            if np.isfinite(estimate) and (not positive or estimate > 0.0):
                values.append(float(estimate))
        return np.asarray(values, dtype=float)

    derivative_loo = leave_one_out_values(
        reproducibility_source, gain_fit, "derivative"
    )
    gain_loo = np.abs(derivative_loo)
    fisher_loo = leave_one_out_values(
        reproducibility_source, fisher_fit, "fisher", positive=True
    )

    def jackknife_standard_error(values: np.ndarray) -> float:
        if values.size < 2:
            return float("nan")
        centered = values - float(np.mean(values))
        return float(np.sqrt(
            (values.size - 1.0) / values.size * np.sum(centered**2)
        ))

    fit_derivative_se = float(pooled_gain.get(
        "derivative_standard_error", float("nan")
    ))
    jackknife_derivative_se = jackknife_standard_error(derivative_loo)
    finite_derivative_errors = [
        value for value in (fit_derivative_se, jackknife_derivative_se)
        if np.isfinite(value) and value >= 0.0
    ]
    derivative_se = (
        max(finite_derivative_errors)
        if finite_derivative_errors else float("nan")
    )
    derivative = float(pooled_gain["derivative"])
    confidence_z = NormalDist().inv_cdf(0.5 + float(cfg["ci"]) / 2.0)
    if np.isfinite(derivative) and np.isfinite(derivative_se):
        gain_lower_bound = max(0.0, abs(derivative) - confidence_z * derivative_se)
        gain_upper_bound = abs(derivative) + confidence_z * derivative_se
    else:
        gain_lower_bound = float("nan")
        gain_upper_bound = float("nan")
    directional_gain_resolved = bool(
        np.isfinite(gain_lower_bound) and gain_lower_bound > 0.0
    )

    def value_fold_range(values: np.ndarray, required: int) -> float:
        if values.size < required:
            return float("inf")
        minimum = float(np.min(values))
        return (
            float(np.max(values) / minimum)
            if minimum > 0.0 else float("inf")
        )

    rms_gains = [o["gain_rms"] for o in selected]
    successes = np.asarray([o["placement_success"] for o in selected], dtype=float)
    successes = successes[np.isfinite(successes)]
    asymmetries = np.asarray([o["response_asymmetry"] for o in selected], dtype=float)
    asymmetries = asymmetries[np.isfinite(asymmetries)]
    asymmetry_ratios = np.asarray(
        [o["response_asymmetry_ratio"] for o in selected], dtype=float
    )
    asymmetry_ratios = asymmetry_ratios[np.isfinite(asymmetry_ratios)]
    probe_deltas = [o["probe_control_delta"] for o in selected]
    probe_delta_betas = [abs(o["probe_delta_beta"]) for o in selected]
    maintenance_db, maintenance_kl, maintenance_offsets = [], [], []
    for op in selected:
        n = len(op["maintenance_delta_betas"])
        indices = np.arange(n) if rng is None else rng.integers(0, n, n)
        maintenance_db.extend(op["maintenance_delta_betas"][indices])
        maintenance_kl.extend(op["maintenance_symmetric_kls"][indices])
        maintenance_offsets.extend(op["maintenance_control_offsets"][indices])
    def positive_values(source: list[dict], key: str) -> np.ndarray:
        values = np.asarray([o[key] for o in source], dtype=float)
        return values[np.isfinite(values) & (values > 0.0)]

    def positive_median(source: list[dict], key: str) -> float:
        values = positive_values(source, key)
        return float(np.median(values)) if values.size else float("nan")

    def fold_range(source: list[dict], key: str) -> float:
        values = positive_values(source, key)
        if values.size < int(cfg["probe_replicates_per_checkpoint"]):
            return float("inf")
        return float(np.max(values) / np.min(values))

    fisher = float(pooled_fisher["fisher"])
    fisher_secondary = positive_median(selected, "fisher_secondary")
    if (
        np.isfinite(fisher) and fisher > 0.0
        and np.isfinite(fisher_secondary) and fisher_secondary > 0.0
    ):
        fisher_quadraticity_ratio = float(fisher_secondary / fisher)
        fisher_quadraticity_error = float(
            abs(fisher_secondary - fisher) / max(fisher_secondary, fisher)
        )
    else:
        fisher_quadraticity_ratio = float("nan")
        fisher_quadraticity_error = float("nan")
    mean_kl = float(np.mean(maintenance_kl)) if maintenance_kl else float("nan")
    epsilon = float(cfg["epsilon_kl"])
    native_values = np.asarray([
        o["native_maintenance_load"] for o in selected
    ], dtype=float)
    native_values = native_values[np.isfinite(native_values)]

    def metric_std(key: str) -> float:
        values = np.asarray([o[key] for o in selected], dtype=float)
        values = values[np.isfinite(values)]
        return float(np.std(values, ddof=1)) if values.size >= 2 else float("nan")

    def finite_median(key: str) -> float:
        values = np.asarray([o.get(key, float("nan")) for o in selected], dtype=float)
        values = values[np.isfinite(values)]
        return float(np.median(values)) if values.size else float("nan")

    def finite_integer_median(key: str, default: int = 0) -> int:
        value = finite_median(key)
        return int(round(value)) if np.isfinite(value) else int(default)

    def finite_extreme(key: str, mode: str) -> float:
        values = np.asarray([o.get(key, float("nan")) for o in selected], dtype=float)
        values = values[np.isfinite(values)]
        if not values.size:
            return float("nan")
        return float(np.min(values) if mode == "min" else np.max(values))

    def aggregate_branch_family(family: str) -> dict:
        executed_key = f"{family}_branches_executed"
        executed = bool(reproducibility_source and all(
            operation.get(
                executed_key, bool(operation.get("n_branch_diagnostics", 0))
            )
            for operation in reproducibility_source
        ))
        source = [
            operation for operation in selected
            if operation.get(
                executed_key, bool(operation.get("n_branch_diagnostics", 0))
            )
        ]
        if not source:
            return {
                executed_key: False,
                f"{family}_n_branch_diagnostics": 0,
                f"{family}_min_branch_support_fraction": float("nan"),
                f"{family}_max_branch_boundary_hit_fraction": float("nan"),
                f"{family}_max_branch_lambda_ratio": float("nan"),
                f"{family}_max_branch_frozen_fraction": float("nan"),
                f"{family}_branch_active_mask_fallback": True,
                f"{family}_branch_stationary_fraction": float("nan"),
                f"{family}_branch_censoring_fraction": float("nan"),
            }
        def family_value(operation: dict, metric: str, fallback: str, default):
            return operation.get(
                f"{family}_{metric}", operation.get(fallback, default)
            )
        return {
            executed_key: executed,
            f"{family}_n_branch_diagnostics": int(sum(
                operation.get(
                    f"{family}_n_branch_diagnostics",
                    operation.get("n_branch_diagnostics", 0),
                )
                for operation in source
            )),
            f"{family}_min_branch_support_fraction": float(min(
                family_value(
                    operation, "min_branch_support_fraction",
                    "min_branch_support_fraction", 0.0,
                )
                for operation in source
            )),
            f"{family}_max_branch_boundary_hit_fraction": float(max(
                family_value(
                    operation, "max_branch_boundary_hit_fraction",
                    "max_branch_boundary_hit_fraction", float("inf"),
                )
                for operation in source
            )),
            f"{family}_max_branch_lambda_ratio": float(max(
                family_value(
                    operation, "max_branch_lambda_ratio",
                    "max_branch_lambda_ratio", float("inf"),
                )
                for operation in source
            )),
            f"{family}_max_branch_frozen_fraction": float(max(
                family_value(
                    operation, "max_branch_frozen_fraction",
                    "max_branch_frozen_fraction", 1.0,
                )
                for operation in source
            )),
            f"{family}_branch_active_mask_fallback": bool(any(
                family_value(
                    operation, "branch_active_mask_fallback",
                    "branch_active_mask_fallback", True,
                )
                for operation in source
            )),
            f"{family}_branch_stationary_fraction": float(np.mean([
                family_value(
                    operation, "branch_stationary_fraction",
                    "branch_stationary_fraction", 0.0,
                )
                for operation in source
            ])),
            f"{family}_branch_censoring_fraction": float(np.mean([
                family_value(
                    operation, "branch_censoring_fraction",
                    "branch_censoring_fraction", 1.0,
                )
                for operation in source
            ])),
        }

    response_branch_summary = aggregate_branch_family("response")
    placement_branch_summary = aggregate_branch_family("placement")
    maintenance_branch_summary = aggregate_branch_family("maintenance")

    shared_primary_delta = finite_median("shared_primary_control_delta")
    pooled_control_spans = np.asarray(
        pooled.get("control_spans", []), dtype=float
    )
    pooled_delta_betas = np.asarray(
        pooled.get("delta_betas", []), dtype=float
    )
    if (
        pooled_control_spans.size
        and pooled_delta_betas.size == pooled_control_spans.size
        and np.isfinite(shared_primary_delta)
    ):
        primary_index = int(np.argmin(
            np.abs(0.5 * pooled_control_spans - shared_primary_delta)
        ))
        pooled_primary_control_delta = float(
            0.5 * pooled_control_spans[primary_index]
        )
        pooled_primary_delta_beta = float(
            abs(pooled_delta_betas[primary_index])
        )
    else:
        pooled_primary_control_delta = float(np.mean(probe_deltas))
        pooled_primary_delta_beta = float(np.mean(probe_delta_betas))
    selected_target = finite_median("fisher_probe_target_delta_beta")
    pooled_target_ratio = (
        pooled_primary_delta_beta / selected_target
        if np.isfinite(selected_target) and selected_target > 0.0
        else float("nan")
    )

    center_beta_se = float(reproducibility_center["beta_se"])
    center_target_resolved = bool(
        np.isfinite(center_beta_se)
        and np.isfinite(selected_target)
        and center_beta_se
        <= selected_target / float(cfg["probe_resolution_multiplier"])
    )
    center_law_reproducible = bool(
        reproducibility_center["count"]
        >= int(cfg["probe_replicates_per_checkpoint"])
        and np.isfinite(reproducibility_center["kl_load_max"])
        and reproducibility_center["kl_load_max"]
        <= float(cfg["max_center_reproducibility_kl_load"])
    )

    return {
        "operational_tau": selected_center["pooled_tau"],
        "operational_beta": float(selected_center["beta"]),
        "operational_beta_standard_deviation": float(
            reproducibility_center["beta_std"]
        ),
        "operational_beta_standard_error": center_beta_se,
        "operational_beta_replicates": int(reproducibility_center["count"]),
        "operational_beta_resolved": center_target_resolved,
        "center_to_center_kl_load_median": float(
            reproducibility_center["kl_load_median"]
        ),
        "center_to_center_kl_load_max": float(
            reproducibility_center["kl_load_max"]
        ),
        "center_law_reproducible": center_law_reproducible,
        "center_fisher_probe_std": float(reproducibility_center["fisher_std"]),
        "center_candidate_replicates": int(
            reproducibility_center["candidate_count"]
        ),
        "center_stationary_fraction": float(
            reproducibility_center["stationary_fraction"]
        ),
        "center_min_support_fraction": float(
            reproducibility_center["min_support_fraction"]
        ),
        "center_max_boundary_hit_fraction": float(
            reproducibility_center["max_boundary_hit_fraction"]
        ),
        "center_max_lambda_ratio": float(
            reproducibility_center["max_lambda_ratio"]
        ),
        "center_max_frozen_fraction": float(
            reproducibility_center["max_frozen_fraction"]
        ),
        "center_active_mask_fallback": bool(
            reproducibility_center["active_mask_fallback"]
        ),
        "probe_precision_calibrated": bool(all(
            o.get("probe_precision_calibrated", False)
            for o in reproducibility_source
        )),
        "response_probe_calibrated": bool(all(
            o.get("response_probe_calibrated", False)
            for o in reproducibility_source
        )),
        "pilot_response_resolved": bool(all(
            o.get("pilot_response_resolved", False)
            for o in reproducibility_source
        )),
        "outcome_neutral_response_execution": bool(all(
            o.get("outcome_neutral_response_execution", False)
            for o in reproducibility_source
        )),
        "inferential_fallback_used": bool(any(
            o.get("inferential_fallback_used", False)
            for o in reproducibility_source
        )),
        "pilot_selected_scale_index": finite_integer_median(
            "pilot_selected_scale_index"
        ),
        "pilot_selected_relative_delta": finite_median(
            "pilot_selected_relative_delta"
        ),
        "pilot_num_scales_attempted": finite_integer_median(
            "pilot_num_scales_attempted"
        ),
        "response_branches_executed": bool(all(
            o.get("response_branches_executed", False)
            for o in reproducibility_source
        )),
        "pilot_control_delta": finite_median("pilot_control_delta"),
        "inferential_scales_self_certified": bool(all(
            o.get("inferential_scales_self_certified", False)
            for o in reproducibility_source
        )),
        "probe_scale_ladder_within_control_budget": bool(all(
            o.get("probe_scale_ladder_within_control_budget", False)
            for o in reproducibility_source
        )),
        "probe_control_delta_clipped_to_inferential_budget": bool(any(
            o.get("probe_control_delta_clipped_to_inferential_budget", False)
            for o in reproducibility_source
        )),
        "predicted_probe_target_ratio_supported": bool(all(
            o.get("predicted_probe_target_ratio_supported", True)
            for o in reproducibility_source
        )),
        "inferential_probe_ladder_complete": bool(all(
            o.get("inferential_probe_ladder_complete", True)
            for o in reproducibility_source
        )),
        "pilot_gain": finite_median("pilot_gain"),
        "pilot_delta_beta_standard_error": finite_median(
            "pilot_delta_beta_standard_error"
        ),
        "pilot_broadening_fraction": finite_median(
            "pilot_broadening_fraction"
        ),
        "shared_primary_control_delta": shared_primary_delta,
        "directional_derivative": float(pooled_gain["derivative"]),
        "directional_gain": float(pooled_gain["gain"]),
        "directional_derivative_standard_error": derivative_se,
        "directional_derivative_fit_standard_error": fit_derivative_se,
        "directional_derivative_jackknife_standard_error": (
            jackknife_derivative_se
        ),
        "directional_gain_lower_bound": gain_lower_bound,
        "directional_gain_upper_bound": gain_upper_bound,
        "directional_gain_resolved": directional_gain_resolved,
        "directional_gain_censored": not directional_gain_resolved,
        "gain_rms": float(np.median(rms_gains)),
        "directional_gain_log_eta": float(
            pooled_gain["gain"] * float(np.mean([o["eta_g"] for o in selected]))
        ),
        "directional_gain_probe_std": (
            jackknife_derivative_se
            if np.isfinite(jackknife_derivative_se)
            else metric_std("directional_gain")
        ),
        "directional_gain_window_block_std": finite_median(
            "directional_gain_window_block_std"
        ),
        "directional_gain_log_eta_probe_std": metric_std(
            "directional_gain_log_eta"
        ),
        "directional_gain_probe_fold_range": value_fold_range(
            gain_loo, len(reproducibility_source)
        ),
        "placement_effort": linearized_placement_effort(
            finite_median("placement_target_delta_beta"), float(pooled_gain["gain"])
        ),
        "placement_effort_log_eta": linearized_placement_effort(
            finite_median("placement_target_delta_beta"),
            float(pooled_gain["gain"] * np.mean([o["eta_g"] for o in selected])),
        ),
        "placement_effort_probe_std": metric_std("placement_effort"),
        "placement_effort_log_eta_probe_std": metric_std(
            "placement_effort_log_eta"
        ),
        "placement_success": float(np.mean(successes))
        if successes.size else float("nan"),
        "response_asymmetry": float(np.mean(asymmetries))
        if asymmetries.size else float("nan"),
        "response_asymmetry_ratio": float(np.mean(asymmetry_ratios))
        if asymmetry_ratios.size else float("nan"),
        "probe_linearity_error": float(pooled_gain["relative_rmse"]),
        "max_probe_linearity_error": float(pooled_gain["relative_rmse"]),
        "gain_fit_intercept": float(pooled_gain["intercept"]),
        "gain_fit_r_squared": float(pooled_gain["r_squared"]),
        "gain_fit_noise_fraction": float(pooled_gain["noise_fraction"]),
        "gain_fit_num_scales": int(pooled_gain["num_scales"]),
        "gain_fit_replicates": int(pooled_gain.get(
            "num_replicates", len(selected)
        )),
        "directional_response_broadening": bool(pooled_gain["broadening"]),
        "probe_control_delta": pooled_primary_control_delta,
        "probe_relative_delta": float(
            pooled_primary_control_delta
            / float(np.mean([o["eta_g"] for o in selected]))
        ),
        "probe_delta_beta": pooled_primary_delta_beta,
        "probe_target_ratio": pooled_target_ratio,
        "same_control_beta_floor": finite_median("same_control_beta_floor"),
        "fisher_probe_target_delta_beta": finite_median(
            "fisher_probe_target_delta_beta"
        ),
        "placement_target_delta_beta": finite_median(
            "placement_target_delta_beta"
        ),
        "placement_resolution_floor": finite_median(
            "placement_resolution_floor"
        ),
        "placement_target_resolved_against_native_floor": bool(all(
            o.get("placement_target_resolved_against_native_floor", False)
            for o in reproducibility_source
        )),
        "placement_target_within_local_probe_budget": bool(all(
            o.get("placement_target_within_local_probe_budget", False)
            for o in reproducibility_source
        )),
        "placement_probe_executed": bool(all(
            o.get("placement_probe_executed", False)
            for o in reproducibility_source
        )),
        "placement_probe_control_delta": finite_median(
            "placement_probe_control_delta"
        ),
        "placement_probe_relative_delta": finite_median(
            "placement_probe_relative_delta"
        ),
        "placement_probe_delta_beta": finite_median(
            "placement_probe_delta_beta"
        ),
        "fisher_direct": fisher,
        "fisher_secondary": fisher_secondary,
        "fisher_sectional_probe_std": (
            float(np.std(fisher_loo, ddof=1)) if fisher_loo.size >= 2
            else metric_std("fisher_direct")
        ),
        "fisher_window_block_std": finite_median("fisher_window_block_std"),
        "fisher_sectional_probe_fold_range": value_fold_range(
            fisher_loo, len(reproducibility_source)
        ),
        "fisher_quadraticity_ratio": fisher_quadraticity_ratio,
        "fisher_quadraticity_error": fisher_quadraticity_error,
        "max_fisher_quadraticity_error": float(pooled_fisher["relative_rmse"]),
        "fisher_fit_intercept": float(pooled_fisher["intercept"]),
        "min_fisher_fit_r_squared": float(pooled_fisher["r_squared"]),
        "max_fisher_fit_noise_fraction": float(pooled_fisher["noise_fraction"]),
        "min_fisher_fit_num_scales": int(pooled_fisher["num_scales"]),
        "fisher_fit_replicates": int(pooled_fisher.get(
            "num_replicates", len(selected)
        )),
        "secondary_to_primary_kl_ratio": float(np.nanmean([
            o["secondary_to_primary_kl_ratio"] for o in selected
        ])),
        "expected_secondary_to_primary_kl_ratio": float(np.nanmean([
            o["expected_secondary_to_primary_kl_ratio"] for o in selected
        ])),
        "maintenance_tolerance": (
            maintenance_tolerance_radius(epsilon, fisher)
            if np.isfinite(fisher) and fisher > 0.0 else float("nan")
        ),
        "maintenance_load": (
            maintenance_load(mean_kl, epsilon)
            if np.isfinite(mean_kl) else float("nan")
        ),
        "maintenance_load_probe_std": metric_std("maintenance_load"),
        "sigma_beta_sq": (
            float(np.mean(np.square(maintenance_db)))
            if maintenance_db else float("nan")
        ),
        "control_variance": (
            float(np.mean(np.square(maintenance_offsets)))
            if maintenance_offsets else float("nan")
        ),
        "native_maintenance_load": (
            float(np.mean(native_values)) if native_values.size else float("nan")
        ),
        "native_maintenance_load_probe_std": metric_std(
            "native_maintenance_load"
        ),
        "n_resolved_fisher_pairs": int(
            sum(o["n_resolved_fisher_pairs"] for o in selected)
        ),
        "n_resolved_secondary_fisher_pairs": int(
            sum(o["n_resolved_secondary_fisher_pairs"] for o in selected)
        ),
        "n_resolved_maintenance_pairs": int(
            sum(o["n_resolved_maintenance_pairs"] for o in selected)
        ),
        "min_branch_support_fraction": float(
            min(o["min_branch_support_fraction"] for o in selected)
        ),
        "max_branch_boundary_hit_fraction": float(
            max(o["max_branch_boundary_hit_fraction"] for o in selected)
        ),
        "max_branch_lambda_ratio": float(max(o["max_branch_lambda_ratio"] for o in selected)),
        "max_branch_frozen_fraction": float(
            max(o["max_branch_frozen_fraction"] for o in selected)
        ),
        "max_branch_active_mask_mismatch_fraction": float(max(
            o.get("max_branch_active_mask_mismatch_fraction", 0.0)
            for o in selected
        )),
        "branch_active_mask_fallback": bool(
            any(o["branch_active_mask_fallback"] for o in selected)
        ),
        "branch_stationary_fraction": float(
            np.mean([o["branch_stationary_fraction"] for o in selected])
        ),
        "max_branch_native_ks_ratio": float(max(
            o.get("max_branch_native_ks_ratio", float("inf")) for o in selected
        )),
        "probe_stationary_fraction": float(np.mean([
            o["probe_branches_stationary"] for o in selected
        ])),
        "branch_censoring_fraction": float(
            np.mean([o["branch_censoring_fraction"] for o in selected])
        ),
        "median_branch_equilibration_steps": positive_median(
            selected, "median_branch_equilibration_steps"
        ),
        "median_branch_censoring_steps": positive_median(
            selected, "median_branch_censoring_steps"
        ),
        "max_branch_stationarity_rel_drift": float(
            max(o["max_branch_stationarity_rel_drift"] for o in selected)
        ),
        "max_branch_stationarity_trend_t": float(
            max(o["max_branch_stationarity_trend_t"] for o in selected)
        ),
        "max_branch_spectral_stationarity_rel_drift": float(max(
            o.get("max_branch_spectral_stationarity_rel_drift", 0.0)
            for o in selected
        )),
        "max_branch_spectral_stationarity_trend_t": float(max(
            o.get("max_branch_spectral_stationarity_trend_t", 0.0)
            for o in selected
        )),
        "measurement_blocks": int(min(
            o.get("measurement_blocks", 0) for o in selected
        )),
        "n_branch_diagnostics": int(
            sum(o.get("n_branch_diagnostics", 0) for o in selected)
        ),
        "probe_replicates_used": len(selected),
        **response_branch_summary,
        **placement_branch_summary,
        **maintenance_branch_summary,
    }


def _common_validity_reasons(row: dict, cfg: dict) -> list[str]:
    """Return baseline reasons shared by every checkpoint-level estimand."""
    reasons = []
    if not 0.0 < float(row["beta_hat"]) < 1.0:
        reasons.append("beta_outside_rsb")
    if float(row["base_final_loss"]) >= float(cfg["max_base_loss"]):
        reasons.append("base_task_not_learned")
    if float(row["effective_rank"]) < float(cfg["min_effective_rank"]):
        reasons.append("effective_rank_low")
    baseline_stationary = float(row.get(
        "baseline_stationary_fraction", row["beta_stationary_fraction"]
    ))
    if baseline_stationary < float(cfg["min_stationary_fraction"]):
        reasons.append("baseline_spectral_law_not_stationary")
    if float(row["support_fraction"]) < float(cfg["min_support_fraction"]):
        reasons.append("baseline_support_low")
    if float(row["boundary_hit_fraction"]) > float(cfg["max_boundary_hit_fraction"]):
        reasons.append("baseline_boundary_hits_high")
    if float(row["lambda_ratio"]) > float(cfg["max_lambda_ratio"]):
        reasons.append("baseline_lambda_ratio_high")
    if float(row["frozen_fraction"]) > float(cfg["max_frozen_fraction"]):
        reasons.append("baseline_frozen_fraction_high")
    if bool(row["active_mask_fallback"]):
        reasons.append("baseline_active_mask_fallback")
    if not bool(row.get("baseline_center_law_reproducible", True)):
        reasons.append("baseline_to_center_law_shift_exceeds_tolerance")
    return list(dict.fromkeys(reasons))


def _family_branch_validity_reasons(
    row: dict, cfg: dict, family: str
) -> list[str]:
    """Apply branch guards only to continuations used by one estimand family."""
    reasons = []
    legacy = family == "response"
    if not bool(row.get(f"{family}_branches_executed", True)):
        reasons.append(f"{family}_branches_not_executed")
        return reasons

    def value(metric: str, fallback: str, missing: float) -> float:
        return float(row.get(f"{family}_{metric}", row.get(fallback, missing)))

    prefix = "" if legacy else f"{family}_"
    if value("min_branch_support_fraction", "min_branch_support_fraction", 0.0) < float(
        cfg["min_support_fraction"]
    ):
        reasons.append(f"{prefix}branch_support_low")
    if value(
        "max_branch_boundary_hit_fraction",
        "max_branch_boundary_hit_fraction",
        float("inf"),
    ) > float(cfg["max_boundary_hit_fraction"]):
        reasons.append(f"{prefix}branch_boundary_hits_high")
    if value(
        "max_branch_lambda_ratio", "max_branch_lambda_ratio", float("inf")
    ) > float(cfg["max_lambda_ratio"]):
        reasons.append(f"{prefix}branch_lambda_ratio_high")
    if value(
        "max_branch_frozen_fraction", "max_branch_frozen_fraction", 1.0
    ) > float(cfg["max_frozen_fraction"]):
        reasons.append(f"{prefix}branch_frozen_fraction_high")
    if bool(row.get(
        f"{family}_branch_active_mask_fallback",
        row.get("branch_active_mask_fallback", True),
    )):
        reasons.append(
            "active_mask_fallback"
            if legacy else f"{prefix}branch_active_mask_fallback"
        )
    if value(
        "branch_stationary_fraction", "branch_stationary_fraction", 0.0
    ) < float(cfg["min_branch_stationary_fraction"]):
        reasons.append(
            "response_branches_not_stationary"
            if legacy else f"{prefix}branches_not_stationary"
        )
    return reasons


def _response_execution_reasons(row: dict) -> list[str]:
    reasons = []
    if not bool(row.get("response_branches_executed", True)):
        reasons.append("response_branches_not_executed")
    if not bool(row.get("probe_scale_ladder_within_control_budget", True)):
        reasons.append("probe_scale_ladder_exceeds_control_budget")
    if not bool(row.get("inferential_probe_ladder_complete", True)):
        reasons.append("inferential_probe_ladder_censored")
    if float(row.get("probe_stationary_fraction", 1.0)) < 1.0:
        reasons.append("probe_response_censored")
    return reasons


def _gain_validity_reasons(row: dict, cfg: dict) -> list[str]:
    """Validate a resolved positive directional gain.

    The pooled fit gives each probe replicate its own intercept. Consequently,
    pooled R-squared and intercept-to-response ratios are amplitude-dependent
    diagnostics, not exclusion gates: hard-gating them would preferentially
    remove the weak responses predicted at the broadening edge. Relative RMSE
    checks the declared local linear model, while the signed interval and the
    leave-one-probe fold check resolution and reproducibility.
    """
    reasons = _common_validity_reasons(row, cfg)
    reasons.extend(_family_branch_validity_reasons(row, cfg, "response"))
    reasons.extend(_response_execution_reasons(row))
    if not np.isfinite(float(row["probe_linearity_error"])) or float(
        row["probe_linearity_error"]
    ) > float(cfg["max_probe_linearity_error"]):
        reasons.append("directional_response_fit_poor")
    if int(row.get(
        "gain_fit_replicates", cfg["probe_replicates_per_checkpoint"]
    )) < int(cfg["probe_replicates_per_checkpoint"]):
        reasons.append("directional_response_replicates_incomplete")
    gain = float(row["directional_gain"])
    gain_resolved = bool(row.get(
        "directional_gain_resolved", np.isfinite(gain) and gain > 0.0
    ))
    if not np.isfinite(gain) or gain <= 0.0 or not gain_resolved:
        reasons.append("placement_response_unresolved")
    if not np.isfinite(float(row["directional_gain_probe_fold_range"])) or float(
        row["directional_gain_probe_fold_range"]
    ) > float(cfg["max_directional_gain_probe_fold_range"]):
        reasons.append("directional_gain_not_reproducible")
    return list(dict.fromkeys(reasons))


def _gain_bound_validity_reasons(row: dict, cfg: dict) -> list[str]:
    """Validate a zero-compatible directional-gain interval.

    Probe heterogeneity is already propagated through the jackknife standard
    error. Requiring a fold ratio of positive magnitudes would make a true zero
    response fail by construction, so bound validity deliberately excludes both
    positive-gain resolution and fold-range gates.
    """
    reasons = _common_validity_reasons(row, cfg)
    reasons.extend(_family_branch_validity_reasons(row, cfg, "response"))
    reasons.extend(_response_execution_reasons(row))
    if not np.isfinite(float(row["probe_linearity_error"])) or float(
        row["probe_linearity_error"]
    ) > float(cfg["max_probe_linearity_error"]):
        reasons.append("directional_response_fit_poor")
    if int(row.get(
        "gain_fit_replicates", cfg["probe_replicates_per_checkpoint"]
    )) < int(cfg["probe_replicates_per_checkpoint"]):
        reasons.append("directional_response_replicates_incomplete")
    derivative = float(row.get("directional_derivative", float("nan")))
    derivative_se = float(row.get(
        "directional_derivative_standard_error", float("nan")
    ))
    if (
        not np.isfinite(derivative)
        or not np.isfinite(derivative_se)
        or derivative_se < 0.0
    ):
        reasons.append("directional_gain_bound_unavailable")
    return list(dict.fromkeys(reasons))


def _center_fisher_validity_reasons(row: dict, cfg: dict) -> list[str]:
    """Validate Fisher information on the declared center-tail section.

    This estimand uses only independently continued unperturbed center laws. It
    therefore has its own center-branch quality contract and does not inherit
    failures from the eta_g perturbation branches.
    """
    reasons = _common_validity_reasons(row, cfg)
    if not bool(row.get("center_law_reproducible", False)):
        reasons.append("center_law_not_reproducible")
    if int(row.get("operational_beta_replicates", 0)) < int(
        cfg["probe_replicates_per_checkpoint"]
    ):
        reasons.append("center_replicates_incomplete")
    if float(row.get("center_stationary_fraction", 0.0)) < 1.0:
        reasons.append("center_branches_not_stationary")
    if float(row.get("center_min_support_fraction", 0.0)) < float(
        cfg["min_support_fraction"]
    ):
        reasons.append("center_support_low")
    if float(row.get("center_max_boundary_hit_fraction", float("inf"))) > float(
        cfg["max_boundary_hit_fraction"]
    ):
        reasons.append("center_boundary_hits_high")
    if float(row.get("center_max_lambda_ratio", float("inf"))) > float(
        cfg["max_lambda_ratio"]
    ):
        reasons.append("center_lambda_ratio_high")
    if float(row.get("center_max_frozen_fraction", 1.0)) > float(
        cfg["max_frozen_fraction"]
    ):
        reasons.append("center_frozen_fraction_high")
    if bool(row.get("center_active_mask_fallback", True)):
        reasons.append("center_active_mask_fallback")
    center_fisher = float(row.get(
        "fisher_center_tail", row.get("fisher_tail_model", float("nan"))
    ))
    if not np.isfinite(center_fisher) or center_fisher <= 0.0:
        reasons.append("center_fisher_invalid")
    if not bool(row.get(
        "canonical_center_information_aligned",
        row.get("canonical_center_family_aligned", False),
    )):
        reasons.append("center_information_not_reference_aligned")
    return list(dict.fromkeys(reasons))


def _sectional_fisher_validity_reasons(row: dict, cfg: dict) -> list[str]:
    """Validate the route-specific paired-KL response.

    Replicate-specific nonnegative intercepts absorb KL floors. Their magnitude
    and pooled R-squared remain diagnostics; relative RMSE is the binding check
    that the retained multi-scale response is locally quadratic.
    """
    reasons = _common_validity_reasons(row, cfg)
    reasons.extend(_family_branch_validity_reasons(row, cfg, "response"))
    reasons.extend(_response_execution_reasons(row))
    if not bool(row.get("center_law_reproducible", True)):
        reasons.append("center_law_not_reproducible")
    if int(row["n_resolved_fisher_pairs"]) < int(cfg["min_fisher_probe_pairs"]):
        reasons.append("fisher_probe_unresolved")
    target_ratio = float(row.get("probe_target_ratio", float("nan")))
    if not (
        np.isfinite(target_ratio)
        and float(cfg["min_probe_target_ratio"])
        <= target_ratio
        <= float(cfg["max_probe_target_ratio"])
    ):
        reasons.append("fisher_probe_target_missed")
    fisher_sectional = row.get("fisher_sectional", row.get("fisher_direct", float("nan")))
    if not np.isfinite(float(fisher_sectional)) or float(fisher_sectional) <= 0.0:
        reasons.append("fisher_estimate_invalid")
    if int(row.get(
        "min_fisher_fit_num_scales", cfg["min_fisher_probe_scales"]
    )) < int(
        cfg["min_fisher_probe_scales"]
    ):
        reasons.append("fisher_scale_ladder_unresolved")
    if int(row.get(
        "fisher_fit_replicates", cfg["probe_replicates_per_checkpoint"]
    )) < int(cfg["probe_replicates_per_checkpoint"]):
        reasons.append("fisher_probe_replicates_incomplete")
    if not np.isfinite(float(row.get(
        "max_fisher_quadraticity_error", float("nan")
    ))) or float(row.get(
        "max_fisher_quadraticity_error", float("nan")
    )) > float(cfg["max_fisher_quadraticity_error"]):
        reasons.append("fisher_quadratic_fit_poor")
    if not np.isfinite(float(row["fisher_sectional_probe_fold_range"])) or float(
        row["fisher_sectional_probe_fold_range"]
    ) > float(cfg["max_fisher_probe_fold_range"]):
        reasons.append("fisher_not_reproducible")
    return list(dict.fromkeys(reasons))


def _fisher_validity_reasons(row: dict, cfg: dict) -> list[str]:
    """Compatibility name for the primary center-tail Fisher contract."""
    return _center_fisher_validity_reasons(row, cfg)


def _placement_effort_validity_reasons(row: dict, cfg: dict) -> list[str]:
    """Validate the fixed-target linearized effort inherited from the gain."""
    reasons = _gain_validity_reasons(row, cfg)
    if not bool(row.get("placement_target_within_local_probe_budget", False)):
        reasons.append("fixed_placement_target_exceeds_control_budget")
    effort = float(row.get("placement_effort", float("nan")))
    log_effort = float(row.get("placement_effort_log_eta", float("nan")))
    if not np.isfinite(effort) or effort <= 0.0:
        reasons.append("linearized_placement_effort_invalid")
    if not np.isfinite(log_effort) or log_effort <= 0.0:
        reasons.append("log_chart_placement_effort_invalid")
    return list(dict.fromkeys(reasons))


def _direct_placement_validity_reasons(row: dict, cfg: dict) -> list[str]:
    """Validate direct realization without erasing a valid effort estimate."""
    reasons = _placement_effort_validity_reasons(row, cfg)
    reasons.extend(_family_branch_validity_reasons(row, cfg, "placement"))
    if not bool(row.get("placement_target_resolved_against_native_floor", False)):
        reasons.append("fixed_placement_target_below_native_floor")
    if not bool(row.get("placement_probe_executed", False)):
        reasons.append("placement_probe_not_executed")
    placement_success = float(row.get("placement_success", float("nan")))
    if (
        not np.isfinite(placement_success)
        or placement_success < float(cfg["min_placement_success_fraction"])
    ):
        reasons.append("fixed_placement_not_realized")
    return list(dict.fromkeys(reasons))


def _placement_validity_reasons(row: dict, cfg: dict) -> list[str]:
    """Compatibility alias for the linearized placement-effort estimand."""
    return _placement_effort_validity_reasons(row, cfg)


def _maintenance_validity_reasons(row: dict, cfg: dict) -> list[str]:
    reasons = _common_validity_reasons(row, cfg)
    reasons.extend(_family_branch_validity_reasons(row, cfg, "maintenance"))
    load = float(row.get("maintenance_load", float("nan")))
    if not np.isfinite(load) or load < 0.0:
        reasons.append("maintenance_load_invalid")
    return list(dict.fromkeys(reasons))


def _validity_reasons(row: dict, cfg: dict) -> list[str]:
    """Compatibility union for the primary gain/center-Fisher contract."""
    return list(dict.fromkeys(
        _gain_validity_reasons(row, cfg)
        + _center_fisher_validity_reasons(row, cfg)
    ))


def _slopes(rows: list[dict]) -> dict:
    gain_valid = [
        row for row in rows
        if row.get("gain_valid", row.get("valid_point", 0))
        and row.get("directional_gain", 0.0) > 0.0
    ]
    center_fisher_valid = [
        row for row in rows
        if row.get("center_fisher_valid", row.get("fisher_valid", row.get(
            "valid_point", 0
        )))
        and row.get("fisher_center_tail", row.get(
            "fisher_tail_model", row.get("fisher_direct", 0.0)
        )) > 0.0
    ]
    sectional_fisher_valid = [
        row for row in rows
        if row.get("sectional_fisher_valid", row.get("fisher_valid", row.get(
            "valid_point", 0
        )))
        and row.get("fisher_sectional", row.get("fisher_direct", 0.0)) > 0.0
    ]
    canonical_section_valid = [
        row for row in sectional_fisher_valid
        if bool(row.get(
            "canonical_section_valid",
            row.get("intrinsic_fisher_proxy_valid", row.get(
                "canonical_section_aligned", True
            )),
        ))
    ]
    maintenance_valid = [
        row for row in rows
        if row.get("maintenance_valid", row.get("valid_point", 0))
        and row.get("maintenance_load", -1.0) >= 0.0
    ]
    joint_valid = [
        row for row in rows
        if row.get("gain_valid", row.get("valid_point", 0))
        and row.get("center_fisher_valid", row.get(
            "fisher_valid", row.get("valid_point", 0)
        ))
    ]
    gain_beta = np.asarray([row["beta_hat"] for row in gain_valid], dtype=float)
    gain = np.asarray([row["directional_gain"] for row in gain_valid], dtype=float)
    log_eta_gain = np.asarray([
        row["directional_gain_log_eta"] for row in gain_valid
    ], dtype=float)
    center_fisher_beta = np.asarray([
        row["beta_hat"] for row in center_fisher_valid
    ], dtype=float)
    center_fisher = np.asarray([
        row.get("fisher_center_tail", row.get(
            "fisher_tail_model", row.get("fisher_direct", float("nan"))
        ))
        for row in center_fisher_valid
    ], dtype=float)
    sectional_fisher_beta = np.asarray([
        row["beta_hat"] for row in sectional_fisher_valid
    ], dtype=float)
    sectional_fisher = np.asarray([
        row["fisher_sectional"]
        if "fisher_sectional" in row else row["fisher_direct"]
        for row in sectional_fisher_valid
    ], dtype=float)
    maintenance_beta = np.asarray([
        row["beta_hat"] for row in maintenance_valid
    ], dtype=float)
    load = np.asarray([
        row["maintenance_load"] for row in maintenance_valid
    ], dtype=float)
    p = loglog_exponent(gain_beta, gain)
    p_log_eta = loglog_exponent(gain_beta, log_eta_gain)
    center_fisher_slope = loglog_exponent(center_fisher_beta, center_fisher)
    sectional_fisher_slope = loglog_exponent(
        sectional_fisher_beta, sectional_fisher
    )
    q = loglog_exponent(maintenance_beta, load)

    gain_tail = [
        row for row in gain_valid
        if bool(row.get("truncation_valid", row.get("tail_scaling_valid", False)))
    ]
    center_fisher_tail = [
        row for row in center_fisher_valid
        if bool(row.get("tail_scaling_valid", False))
    ]
    sectional_fisher_tail = [
        row for row in canonical_section_valid
        if bool(row.get(
            "sectional_tail_scaling_valid",
            row.get("tail_scaling_valid", False),
        ))
    ]
    maintenance_tail = [
        row for row in maintenance_valid
        if bool(row.get("truncation_valid", row.get("tail_scaling_valid", False)))
    ]
    gain_tail_beta = np.asarray([
        row["beta_hat"] for row in gain_tail
    ], dtype=float)
    tail_gain = np.asarray([
        row["directional_gain"] for row in gain_tail
    ], dtype=float)
    center_fisher_tail_beta = np.asarray([
        row["beta_hat"] for row in center_fisher_tail
    ], dtype=float)
    tail_center_fisher = np.asarray([
        row.get("fisher_center_tail", row.get(
            "fisher_tail_model", row.get("fisher_direct", float("nan"))
        ))
        for row in center_fisher_tail
    ], dtype=float)
    sectional_fisher_tail_beta = np.asarray([
        row["beta_hat"] for row in sectional_fisher_tail
    ], dtype=float)
    tail_sectional_fisher = np.asarray([
        row["fisher_sectional"]
        if "fisher_sectional" in row else row["fisher_direct"]
        for row in sectional_fisher_tail
    ], dtype=float)
    maintenance_tail_beta = np.asarray([
        row["beta_hat"] for row in maintenance_tail
    ], dtype=float)
    tail_load = np.asarray([
        row["maintenance_load"] for row in maintenance_tail
    ], dtype=float)
    p_tail = loglog_exponent(gain_tail_beta, tail_gain)
    q_tail = loglog_exponent(maintenance_tail_beta, tail_load)
    center_tail_slope = loglog_exponent(
        center_fisher_tail_beta, tail_center_fisher
    )
    sectional_tail_slope = loglog_exponent(
        sectional_fisher_tail_beta, tail_sectional_fisher
    )
    gamma_center = (
        -center_tail_slope if np.isfinite(center_tail_slope) else float("nan")
    )
    gamma_sectional = (
        -sectional_tail_slope
        if np.isfinite(sectional_tail_slope) else float("nan")
    )
    gamma_indirect = (
        2.0 * p_tail - q_tail
        if np.isfinite(p_tail) and np.isfinite(q_tail) else float("nan")
    )
    return {
        "p": p,
        "p_log_eta": p_log_eta,
        "q": q,
        "center_fisher_slope": center_fisher_slope,
        "sectional_fisher_slope": sectional_fisher_slope,
        "gamma_center": gamma_center,
        "gamma_sectional": gamma_sectional,
        "gamma_direct": gamma_center,
        "gamma_indirect": gamma_indirect,
        "n_gain_valid": len(gain_valid),
        "n_center_fisher_valid": len(center_fisher_valid),
        "n_sectional_fisher_valid": len(sectional_fisher_valid),
        "n_fisher_valid": len(center_fisher_valid),
        "n_canonical_section_valid": len(canonical_section_valid),
        "n_placement_valid": int(sum(
            bool(row.get("placement_valid", 0)) for row in rows
        )),
        "n_direct_placement_valid": int(sum(
            bool(row.get("direct_placement_valid", 0)) for row in rows
        )),
        "n_maintenance_valid": len(maintenance_valid),
        "n_joint_valid": len(joint_valid),
        "n_valid": len(joint_valid),
        "n_gain_tail_valid": len(gain_tail),
        "n_maintenance_tail_valid": len(maintenance_tail),
        "n_tail_valid": len(center_fisher_tail),
        "n_sectional_tail_valid": len(sectional_fisher_tail),
    }


def _gamma_status(estimates: dict, minimum_points: int) -> str:
    """Explain whether a tail exponent is estimable without conflating gates."""
    if int(estimates.get(
        "n_center_fisher_valid",
        estimates.get("n_fisher_valid", estimates.get("n_valid", 0)),
    )) < int(
        minimum_points
    ):
        return "blocked_by_insufficient_center_fisher_points"
    if int(estimates["n_tail_valid"]) < int(minimum_points):
        return "blocked_by_finite_support"
    if not np.isfinite(float(estimates.get(
        "gamma_center", estimates.get("gamma_direct", float("nan"))
    ))):
        return "unresolved"
    return "estimable"


def _response_point_diagnostics(rows: list[dict]) -> dict:
    """Aggregate only response suites that were actually executed."""
    executed = [
        row for row in rows if bool(row.get("response_branches_executed", False))
    ]
    equilibration = np.asarray([
        row.get("median_branch_equilibration_steps", float("nan"))
        for row in executed
    ], dtype=float)
    equilibration = equilibration[np.isfinite(equilibration)]
    return {
        "num_response_executed_checkpoints": len(executed),
        "response_executed_checkpoint_fraction": (
            float(len(executed) / len(rows)) if rows else 0.0
        ),
        "max_branch_boundary_hit_fraction": (
            float(max(
                row.get(
                    "response_max_branch_boundary_hit_fraction",
                    row.get("max_branch_boundary_hit_fraction", 0.0),
                )
                for row in executed
            )) if executed else 0.0
        ),
        "branch_stationary_fraction": (
            float(np.mean([
                row.get(
                    "response_branch_stationary_fraction",
                    row.get("branch_stationary_fraction", 0.0),
                )
                for row in executed
            ])) if executed else 0.0
        ),
        "branch_censoring_fraction": (
            float(np.mean([
                row.get(
                    "response_branch_censoring_fraction",
                    row.get("branch_censoring_fraction", 0.0),
                )
                for row in executed
            ])) if executed else float("nan")
        ),
        "median_branch_equilibration_steps": (
            float(np.median(equilibration))
            if equilibration.size else float("nan")
        ),
    }


def _actuator_calibration(rows: list[dict], cfg: dict) -> dict:
    """Diagnose whether the online control is suitable for a larger run.

    This is intentionally a run-level calibration gate, separate from the
    pointwise inferential gates. It distinguishes insufficient displacement,
    late-time nonstationarity, clipping at the declared support, and flattening
    of the response at the high-eta end.
    """
    ordered = sorted(rows, key=lambda row: float(row["eta_g"]))
    eta = np.asarray([row["eta_g"] for row in ordered], dtype=float)
    beta = np.asarray([row["beta_hat"] for row in ordered], dtype=float)
    log_eta = np.log(eta)

    eta_decades = float(np.log10(eta[-1] / eta[0])) if eta.size >= 2 else 0.0
    beta_span = float(np.ptp(beta)) if beta.size else 0.0
    correlation = _safe_correlation(log_eta, beta)
    def point_is_stationary(row: dict) -> bool:
        baseline_ok = float(row.get(
            "baseline_stationary_fraction", row["beta_stationary_fraction"]
        )) >= float(
            cfg["min_stationary_fraction"]
        )
        branch_ok = float(row.get("branch_stationary_fraction", 1.0)) >= float(
            cfg["min_branch_stationary_fraction"]
        )
        response_executed = int(row.get(
            "num_response_executed_checkpoints", 1
        )) > 0
        return baseline_ok and response_executed and branch_ok

    stationary_point_fraction = (
        float(np.mean([point_is_stationary(row) for row in ordered]))
        if ordered else 0.0
    )
    per_point_boundary_hits = [
        max(float(row["boundary_hit_fraction"]),
            float(row["max_branch_boundary_hit_fraction"]))
        for row in ordered
    ]
    max_boundary_hit_fraction = (
        float(max(per_point_boundary_hits)) if per_point_boundary_hits else float("inf")
    )

    if beta.size >= 2:
        local_slopes = np.diff(beta) / np.diff(log_eta)
        broadening_step_fraction = float(np.mean(local_slopes < 0.0))
        broadening_slopes = np.maximum(-local_slopes, 0.0)
        max_broadening_slope = float(np.max(broadening_slopes))
        high_eta_response_ratio = (
            float(broadening_slopes[-1] / max_broadening_slope)
            if max_broadening_slope > 0.0 else 0.0
        )
    else:
        broadening_step_fraction = 0.0
        high_eta_response_ratio = 0.0

    reasons = []
    controls_precalibrated = bool(cfg.get("stationarity_calibration")) and bool(
        cfg.get("knob_values")
    )
    eta_span_gate_applied = not controls_precalibrated
    if eta_span_gate_applied and eta_decades < float(cfg["min_actuator_eta_decades"]):
        reasons.append("eta_range_too_narrow")
    if not np.isfinite(correlation) or correlation >= 0.0:
        reasons.append("response_not_broadening")
    if beta_span < float(cfg["min_beta_span"]):
        reasons.append("beta_span_too_narrow")
    if stationary_point_fraction < float(cfg["min_stationary_point_fraction"]):
        reasons.append("too_few_stationary_points")
    if max_boundary_hit_fraction > float(cfg["max_boundary_hit_fraction"]):
        reasons.append("support_boundary_limited")
    if broadening_step_fraction < float(cfg["min_broadening_step_fraction"]):
        reasons.append("response_nonmonotone")
    if high_eta_response_ratio < float(cfg["min_high_eta_response_ratio"]):
        reasons.append("high_eta_response_saturated")

    # A deliberately broad reconnaissance sweep may fail globally while exposing
    # a clean interior interval. Report the longest contiguous baseline/branch
    # window that passes stationarity and clipping gates and moves monotonically
    # in the broadening direction for a confirmation run.
    admissible = [
        point_is_stationary(row)
        and hit <= float(cfg["max_boundary_hit_fraction"])
        for row, hit in zip(ordered, per_point_boundary_hits)
    ]
    candidate_runs: list[tuple[int, int]] = []
    start = None
    for index, is_admissible in enumerate(admissible):
        if not is_admissible:
            if start is not None and index - start >= 2:
                candidate_runs.append((start, index))
            start = None
            continue
        if start is None:
            start = index
        elif not admissible[index - 1] or beta[index] >= beta[index - 1]:
            if index - start >= 2:
                candidate_runs.append((start, index))
            start = index
    if start is not None and len(admissible) - start >= 2:
        candidate_runs.append((start, len(admissible)))
    candidate_window = None
    if candidate_runs:
        begin, end = max(
            candidate_runs,
            key=lambda bounds: (bounds[1] - bounds[0],
                                float(np.ptp(beta[bounds[0]:bounds[1]]))),
        )
        candidate_beta = beta[begin:end]
        candidate_eta = eta[begin:end]
        candidate_corr = _safe_correlation(np.log(candidate_eta), candidate_beta)
        candidate_window = {
            "eta_g_min": float(candidate_eta[0]),
            "eta_g_max": float(candidate_eta[-1]),
            "num_points": int(candidate_eta.size),
            "beta_min": float(np.min(candidate_beta)),
            "beta_max": float(np.max(candidate_beta)),
            "beta_span": float(np.ptp(candidate_beta)),
            "eta_beta_correlation": _finite_or_none(candidate_corr),
        }

    if "support_boundary_limited" in reasons:
        status = "support_limited"
    elif "too_few_stationary_points" in reasons:
        status = "nonstationary"
    elif "beta_span_too_narrow" in reasons:
        status = "weak_response"
    elif "response_nonmonotone" in reasons:
        status = "nonmonotone"
    elif "high_eta_response_saturated" in reasons:
        status = "saturated"
    elif reasons:
        status = "not_calibrated"
    else:
        status = "calibrated"

    return {
        "status": status,
        "calibrated": not reasons,
        "reasons": reasons,
        "eta_span_decades": eta_decades,
        "eta_span_gate_applied": eta_span_gate_applied,
        "control_span_basis": (
            "realized_beta_span_and_ordering"
            if controls_precalibrated else "raw_eta_span_plus_realized_beta_response"
        ),
        "beta_span_all_points": beta_span,
        "eta_beta_correlation_all_points": _finite_or_none(correlation),
        "stationary_point_fraction": stationary_point_fraction,
        "max_boundary_hit_fraction": max_boundary_hit_fraction,
        "broadening_step_fraction": broadening_step_fraction,
        "high_eta_response_ratio": high_eta_response_ratio,
        "candidate_interior_window": candidate_window,
    }


def _interval(values: list[float], ci: float) -> list[float] | None:
    finite = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if finite.size < 10:
        return None
    alpha = (1.0 - float(ci)) / 2.0
    return [float(np.quantile(finite, alpha)), float(np.quantile(finite, 1.0 - alpha))]


def _hierarchical_ci_identifiable_for(
    rows: list[dict],
    checkpoint_groups_by_eta: list[list[dict]],
    probe_replicates: int,
    predicate,
    *,
    minimum_controls: int = 3,
    minimum_rows: int = 3,
) -> bool:
    """Check that a slope has genuine multi-control hierarchical support."""
    contributing_rows = [row for row in rows if bool(predicate(row))]
    contributing_eta = {int(row["eta_index"]) for row in contributing_rows}
    if (
        len(contributing_rows) < int(minimum_rows)
        or len(contributing_eta) < int(minimum_controls)
    ):
        return False
    beta = np.asarray([
        float(row.get("beta_hat", float("nan"))) for row in contributing_rows
    ], dtype=float)
    beta = beta[np.isfinite(beta) & (beta > 0.0)]
    if beta.size < int(minimum_rows):
        return False
    log_beta = np.log(beta)
    beta_scale = max(1.0, abs(float(np.mean(log_beta))))
    if (
        float(np.ptp(log_beta))
        <= np.finfo(float).eps ** 0.5 * beta_scale
    ):
        return False
    for eta_index in contributing_eta:
        groups = (
            checkpoint_groups_by_eta[eta_index]
            if 0 <= eta_index < len(checkpoint_groups_by_eta) else []
        )
        complete_groups = [
            group for group in groups
            if len(group.get("operations", [])) >= int(probe_replicates)
        ]
        if len(complete_groups) < 2:
            return False
    return True


def _finite_or_none(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


def _safe_correlation(xs: np.ndarray, ys: np.ndarray) -> float:
    x = np.asarray(xs, dtype=float)
    y = np.asarray(ys, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    if x.size < 2:
        return float("nan")
    x_scale = max(1.0, abs(float(np.mean(x))))
    y_scale = max(1.0, abs(float(np.mean(y))))
    tolerance = np.finfo(float).eps ** 0.5
    if float(np.ptp(x)) <= tolerance * x_scale:
        return float("nan")
    if float(np.ptp(y)) <= tolerance * y_scale:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _edge_attenuation_certificate(
    rows: list[dict],
    cfg: dict,
    *,
    route_calibrated: bool,
) -> dict:
    """Certify endpoint attenuation without fitting censored gains.

    Endpoint membership is fixed by the ordered control index. Simultaneous
    intervals use a Bonferroni correction over every planned endpoint
    checkpoint, including checkpoints whose quality gates later fail. The
    certificate mutates ``rows`` only to attach plotting/reporting annotations.
    """
    confidence = float(cfg["ci"])
    endpoint_width = int(cfg["edge_attenuation_eta_points_per_endpoint"])
    min_valid_fraction = float(
        cfg["edge_attenuation_min_valid_checkpoint_fraction"]
    )
    planned_eta_count = (
        len(cfg["knob_values"])
        if cfg.get("knob_values") else int(cfg["num_knob"])
    )
    eta_indices = list(range(planned_eta_count))
    for row in rows:
        row["edge_attenuation_endpoint_role"] = "interior"
        row["edge_attenuation_bound_valid"] = 0
        row["directional_gain_simultaneous_lower_bound"] = float("nan")
        row["directional_gain_simultaneous_upper_bound"] = float("nan")

    base = {
        "version": EDGE_ATTENUATION_CERTIFICATE_VERSION,
        "status": "insufficient_endpoint_eta_points",
        "supported": False,
        "reverse_order_supported": False,
        "confidence": confidence,
        "multiplicity_correction": (
            "bonferroni_over_all_planned_endpoint_checkpoints"
        ),
        "eta_points_per_endpoint": endpoint_width,
        "minimum_valid_checkpoint_fraction": min_valid_fraction,
        "route_calibrated": bool(route_calibrated),
        "high_beta_reference_eta_indices": [],
        "low_beta_edge_eta_indices": [],
        "planned_endpoint_checkpoints": 0,
        "simultaneous_normal_z": None,
        "high_beta_reference": None,
        "low_beta_edge": None,
        "attenuation_ratio_upper": None,
        "separation_margin": None,
        "reverse_separation_margin": None,
        "interpretation": (
            "A supported certificate orders the sampled endpoint gains along "
            "the declared eta_g route; it does not estimate the positive-gain "
            "exponent or the full steerability norm. Overlapping or loose "
            "upper bounds are unresolved, not contradictory."
        ),
    }
    if len(eta_indices) < 2 * endpoint_width:
        return base

    reference_indices = eta_indices[:endpoint_width]
    edge_indices = eta_indices[-endpoint_width:]
    reference_set = set(reference_indices)
    edge_set = set(edge_indices)
    reference_rows = [
        row for row in rows if int(row["eta_index"]) in reference_set
    ]
    edge_rows = [row for row in rows if int(row["eta_index"]) in edge_set]
    planned_checkpoints_per_group = endpoint_width * min(
        int(cfg["replicas"]), int(cfg["operational_base_replicas"])
    )
    planned_family_size = 2 * planned_checkpoints_per_group
    base.update({
        "high_beta_reference_eta_indices": reference_indices,
        "low_beta_edge_eta_indices": edge_indices,
        "planned_endpoint_checkpoints": planned_family_size,
    })
    if planned_family_size == 0:
        return base

    alpha = 1.0 - confidence
    simultaneous_z = NormalDist().inv_cdf(
        1.0 - alpha / (2.0 * planned_family_size)
    )
    base["simultaneous_normal_z"] = simultaneous_z

    def annotate(group: list[dict], role: str) -> list[dict]:
        valid = []
        for row in group:
            row["edge_attenuation_endpoint_role"] = role
            derivative = float(row.get(
                "directional_derivative", float("nan")
            ))
            derivative_se = float(row.get(
                "directional_derivative_standard_error", float("nan")
            ))
            bound_valid = bool(row.get("gain_bound_valid", 0)) and bool(
                np.isfinite(derivative)
                and np.isfinite(derivative_se)
                and derivative_se >= 0.0
            )
            row["edge_attenuation_bound_valid"] = int(bound_valid)
            if not bound_valid:
                continue
            lower = max(0.0, abs(derivative) - simultaneous_z * derivative_se)
            upper = abs(derivative) + simultaneous_z * derivative_se
            row["directional_gain_simultaneous_lower_bound"] = lower
            row["directional_gain_simultaneous_upper_bound"] = upper
            valid.append(row)
        return valid

    valid_reference = annotate(reference_rows, "high_beta_reference")
    valid_edge = annotate(edge_rows, "low_beta_broadening_edge")

    def group_summary(group: list[dict], valid: list[dict]) -> dict:
        betas = np.asarray([
            float(row.get("beta_hat", float("nan"))) for row in group
        ], dtype=float)
        betas = betas[np.isfinite(betas)]
        lowers = np.asarray([
            row["directional_gain_simultaneous_lower_bound"] for row in valid
        ], dtype=float)
        uppers = np.asarray([
            row["directional_gain_simultaneous_upper_bound"] for row in valid
        ], dtype=float)
        return {
            "planned_checkpoints": planned_checkpoints_per_group,
            "valid_checkpoints": len(valid),
            "valid_fraction": float(
                len(valid) / planned_checkpoints_per_group
            ) if planned_checkpoints_per_group else 0.0,
            "mean_beta_hat": (
                float(np.mean(betas)) if betas.size else None
            ),
            "minimum_simultaneous_lower_bound": (
                float(np.min(lowers)) if lowers.size else None
            ),
            "maximum_simultaneous_upper_bound": (
                float(np.max(uppers)) if uppers.size else None
            ),
        }

    reference = group_summary(reference_rows, valid_reference)
    edge = group_summary(edge_rows, valid_edge)
    base["high_beta_reference"] = reference
    base["low_beta_edge"] = edge

    if not route_calibrated:
        base["status"] = "route_not_calibrated"
        return base
    reference_beta = reference["mean_beta_hat"]
    edge_beta = edge["mean_beta_hat"]
    if (
        reference_beta is None
        or edge_beta is None
        or not edge_beta < reference_beta
    ):
        base["status"] = "endpoint_beta_order_not_resolved"
        return base
    if (
        reference["valid_fraction"] < min_valid_fraction
        or edge["valid_fraction"] < min_valid_fraction
        or not valid_reference
        or not valid_edge
    ):
        base["status"] = "insufficient_bound_validity"
        return base

    reference_lower = float(reference["minimum_simultaneous_lower_bound"])
    reference_upper = float(reference["maximum_simultaneous_upper_bound"])
    edge_lower = float(edge["minimum_simultaneous_lower_bound"])
    edge_upper = float(edge["maximum_simultaneous_upper_bound"])
    separation_margin = reference_lower - edge_upper
    reverse_margin = edge_lower - reference_upper
    base["separation_margin"] = separation_margin
    base["reverse_separation_margin"] = reverse_margin
    base["attenuation_ratio_upper"] = (
        edge_upper / reference_lower if reference_lower > 0.0 else None
    )
    if separation_margin > 0.0:
        base["status"] = "supported"
        base["supported"] = True
    elif reverse_margin > 0.0:
        base["status"] = "reverse_order_supported"
        base["reverse_order_supported"] = True
    else:
        base["status"] = "unresolved"
    return base


def _checkpoint_record(
    baseline: dict,
    operation: dict,
    cfg: dict,
    eta_g: float,
    eta_index: int,
    checkpoint_index: int,
    seed: int,
) -> dict:
    """Build one inferential record at the checkpoint's own measured beta."""
    baseline_beta = float(baseline["beta_hat"])
    operational_tau = np.asarray(
        operation.get("operational_tau", []), dtype=float
    )
    operational_beta = float(operation.get("operational_beta", float("nan")))
    has_operational_center = bool(
        operational_tau.size and np.isfinite(operational_beta)
    )
    beta_hat = operational_beta if has_operational_center else baseline_beta
    spectral_tau = (
        operational_tau
        if has_operational_center
        else np.asarray(baseline["tau_gelr"], dtype=float)
    )
    baseline_center_kl = (
        _paired_kl(
            cfg,
            {"tau_gelr": np.asarray(baseline["tau_gelr"], dtype=float)},
            {"tau_gelr": spectral_tau},
        )
        if has_operational_center else 0.0
    )
    baseline_center_kl_load = (
        baseline_center_kl / float(cfg["epsilon_kl"])
        if np.isfinite(baseline_center_kl) else float("inf")
    )
    c = math.log(float(cfg["tau_max"]) / float(cfg["tau_min"]))
    truncation_ratio = truncated_pareto_information_ratio(
        beta_hat, float(cfg["tau_min"]), float(cfg["tau_max"])
    )
    fisher_tail = spectral_fisher_varlog(
        spectral_tau, float(cfg["tau_min"])
    )
    fisher_reference = truncated_pareto_fisher(
        beta_hat, float(cfg["tau_min"]), float(cfg["tau_max"])
    )
    fisher_sectional = float(operation.get("fisher_direct", float("nan")))

    def information_ratio(value: float, reference: float) -> float:
        return (
            float(value / reference)
            if np.isfinite(value) and value > 0.0
            and np.isfinite(reference) and reference > 0.0
            else float("nan")
        )

    canonical_center_ratio = information_ratio(fisher_tail, fisher_reference)
    sectional_reference_ratio = information_ratio(
        fisher_sectional, fisher_reference
    )
    sectional_center_ratio = information_ratio(fisher_sectional, fisher_tail)
    alignment_factor = float(cfg["max_sectional_fisher_reference_factor"])

    def within_alignment_factor(ratio: float) -> bool:
        return bool(
            np.isfinite(ratio)
            and 1.0 / alignment_factor <= ratio <= alignment_factor
        )

    canonical_center_aligned = within_alignment_factor(canonical_center_ratio)
    canonical_section_aligned = bool(
        canonical_center_aligned
        and within_alignment_factor(sectional_reference_ratio)
        and within_alignment_factor(sectional_center_ratio)
    )
    record = {
        "eta_index": eta_index,
        "checkpoint_index": checkpoint_index,
        "checkpoint_seed": seed,
        "eta_g": eta_g,
        "beta_hat": beta_hat,
        "beta_estimator_scope": (
            "pooled_inferential_center_laws"
            if has_operational_center else "pooled_baseline_stationary_spectrum"
        ),
        "baseline_beta_hat": baseline_beta,
        "baseline_to_operational_beta_shift": beta_hat - baseline_beta,
        "baseline_to_operational_beta_abs_shift": abs(beta_hat - baseline_beta),
        "baseline_to_operational_kl": baseline_center_kl,
        "baseline_to_operational_kl_load": baseline_center_kl_load,
        "baseline_center_law_reproducible": int(
            baseline_center_kl_load
            <= float(cfg["max_baseline_center_kl_load"])
        ),
        "operational_beta_standard_deviation": operation.get(
            "operational_beta_standard_deviation", float("nan")
        ),
        "operational_beta_standard_error": operation.get(
            "operational_beta_standard_error", float("nan")
        ),
        "operational_beta_replicates": int(operation.get(
            "operational_beta_replicates", 0
        )),
        "operational_beta_resolved": int(operation.get(
            "operational_beta_resolved", not operation
        )),
        "center_to_center_kl_load_median": operation.get(
            "center_to_center_kl_load_median", float("nan")
        ),
        "center_to_center_kl_load_max": operation.get(
            "center_to_center_kl_load_max", float("nan")
        ),
        "center_law_reproducible": int(operation.get(
            "center_law_reproducible", not operation
        )),
        "center_fisher_probe_std": operation.get(
            "center_fisher_probe_std", float("nan")
        ),
        "center_candidate_replicates": int(operation.get(
            "center_candidate_replicates", 0
        )),
        "center_stationary_fraction": operation.get(
            "center_stationary_fraction", 0.0
        ),
        "center_min_support_fraction": operation.get(
            "center_min_support_fraction", 0.0
        ),
        "center_max_boundary_hit_fraction": operation.get(
            "center_max_boundary_hit_fraction", float("inf")
        ),
        "center_max_lambda_ratio": operation.get(
            "center_max_lambda_ratio", float("inf")
        ),
        "center_max_frozen_fraction": operation.get(
            "center_max_frozen_fraction", 1.0
        ),
        "center_active_mask_fallback": int(operation.get(
            "center_active_mask_fallback", True
        )),
        "baseline_beta_block_standard_deviation": float(baseline.get(
            "beta_measurement_std", float("nan")
        )),
        "baseline_beta_block_standard_error": float(baseline.get(
            "beta_measurement_se", float("nan")
        )),
        "baseline_beta_measurement_blocks": int(baseline.get(
            "beta_measurement_blocks", 0
        )),
        "beta_snapshot_mean_diagnostic": float(baseline.get(
            "beta_snapshot_mean", float("nan")
        )),
        "beta_snapshot_std_diagnostic": float(baseline.get(
            "beta_snapshot_std", float("nan")
        )),
        "probe_precision_calibrated": int(operation.get(
            "probe_precision_calibrated", False
        )),
        "response_probe_calibrated": int(operation.get(
            "response_probe_calibrated",
            operation.get("probe_precision_calibrated", False),
        )),
        "pilot_response_resolved": int(operation.get(
            "pilot_response_resolved",
            operation.get("response_probe_calibrated", False),
        )),
        "outcome_neutral_response_execution": int(operation.get(
            "outcome_neutral_response_execution", False
        )),
        "inferential_fallback_used": int(operation.get(
            "inferential_fallback_used", False
        )),
        "pilot_selected_scale_index": int(operation.get(
            "pilot_selected_scale_index", 0
        )),
        "pilot_selected_relative_delta": operation.get(
            "pilot_selected_relative_delta", float("nan")
        ),
        "pilot_num_scales_attempted": int(operation.get(
            "pilot_num_scales_attempted", 0
        )),
        "response_branches_executed": int(operation.get(
            "response_branches_executed", bool(operation)
        )),
        "pilot_control_delta": operation.get(
            "pilot_control_delta", float("nan")
        ),
        "inferential_scales_self_certified": int(operation.get(
            "inferential_scales_self_certified", False
        )),
        "probe_scale_ladder_within_control_budget": int(operation.get(
            "probe_scale_ladder_within_control_budget", False
        )),
        "probe_control_delta_clipped_to_inferential_budget": int(operation.get(
            "probe_control_delta_clipped_to_inferential_budget", False
        )),
        "predicted_probe_target_ratio_supported": int(operation.get(
            "predicted_probe_target_ratio_supported", True
        )),
        "inferential_probe_ladder_complete": int(operation.get(
            "inferential_probe_ladder_complete", True
        )),
        "pilot_gain": operation.get("pilot_gain", float("nan")),
        "pilot_delta_beta_standard_error": operation.get(
            "pilot_delta_beta_standard_error", float("nan")
        ),
        "pilot_broadening_fraction": operation.get(
            "pilot_broadening_fraction", float("nan")
        ),
        "shared_primary_control_delta": operation.get(
            "shared_primary_control_delta", float("nan")
        ),
        "directional_derivative": operation.get(
            "directional_derivative", float("nan")
        ),
        "directional_gain": operation.get("directional_gain", float("nan")),
        "directional_derivative_standard_error": operation.get(
            "directional_derivative_standard_error", float("nan")
        ),
        "directional_derivative_fit_standard_error": operation.get(
            "directional_derivative_fit_standard_error", float("nan")
        ),
        "directional_derivative_jackknife_standard_error": operation.get(
            "directional_derivative_jackknife_standard_error", float("nan")
        ),
        "directional_gain_lower_bound": operation.get(
            "directional_gain_lower_bound", float("nan")
        ),
        "directional_gain_upper_bound": operation.get(
            "directional_gain_upper_bound", float("nan")
        ),
        "directional_gain_resolved": int(operation.get(
            "directional_gain_resolved", False
        )),
        "directional_gain_censored": int(operation.get(
            "directional_gain_censored", True
        )),
        "directional_gain_log_eta": operation.get(
            "directional_gain_log_eta", float("nan")
        ),
        "directional_gain_probe_std": operation.get(
            "directional_gain_probe_std", float("nan")
        ),
        "directional_gain_window_block_std": operation.get(
            "directional_gain_window_block_std", float("nan")
        ),
        "directional_gain_probe_fold_range": operation.get(
            "directional_gain_probe_fold_range", float("inf")
        ),
        "directional_gain_log_eta_probe_std": operation.get(
            "directional_gain_log_eta_probe_std", float("nan")
        ),
        "gain_rms": operation.get("gain_rms", float("nan")),
        "placement_effort": operation.get("placement_effort", float("nan")),
        "placement_effort_log_eta": operation.get(
            "placement_effort_log_eta", float("nan")
        ),
        "placement_effort_probe_std": operation.get(
            "placement_effort_probe_std", float("nan")
        ),
        "placement_effort_log_eta_probe_std": operation.get(
            "placement_effort_log_eta_probe_std", float("nan")
        ),
        "placement_success": operation.get("placement_success", float("nan")),
        "response_asymmetry": operation.get("response_asymmetry", float("nan")),
        "response_asymmetry_ratio": operation.get(
            "response_asymmetry_ratio", float("nan")
        ),
        "probe_linearity_error": operation.get("probe_linearity_error", float("nan")),
        "max_probe_linearity_error": operation.get(
            "max_probe_linearity_error", float("nan")
        ),
        "gain_fit_intercept": operation.get("gain_fit_intercept", float("nan")),
        "gain_fit_r_squared": operation.get("gain_fit_r_squared", float("nan")),
        "gain_fit_noise_fraction": operation.get(
            "gain_fit_noise_fraction", float("nan")
        ),
        "gain_fit_num_scales": operation.get("gain_fit_num_scales", 0),
        "gain_fit_replicates": operation.get("gain_fit_replicates", 0),
        "directional_response_broadening": int(operation.get(
            "directional_response_broadening", False
        )),
        "probe_control_delta": operation.get("probe_control_delta", float("nan")),
        "probe_relative_delta": operation.get("probe_relative_delta", float("nan")),
        "probe_delta_beta": operation.get("probe_delta_beta", float("nan")),
        "probe_target_ratio": operation.get("probe_target_ratio", float("nan")),
        "same_control_beta_floor": operation.get(
            "same_control_beta_floor", float("nan")
        ),
        "fisher_probe_target_delta_beta": operation.get(
            "fisher_probe_target_delta_beta", float("nan")
        ),
        "placement_target_delta_beta": operation.get(
            "placement_target_delta_beta", float("nan")
        ),
        "placement_resolution_floor": operation.get(
            "placement_resolution_floor", float("nan")
        ),
        "placement_target_resolved_against_native_floor": int(operation.get(
            "placement_target_resolved_against_native_floor", False
        )),
        "placement_target_within_local_probe_budget": int(operation.get(
            "placement_target_within_local_probe_budget", False
        )),
        "placement_probe_executed": int(operation.get(
            "placement_probe_executed", False
        )),
        "placement_probe_control_delta": operation.get(
            "placement_probe_control_delta", float("nan")
        ),
        "placement_probe_relative_delta": operation.get(
            "placement_probe_relative_delta", float("nan")
        ),
        "placement_probe_delta_beta": operation.get(
            "placement_probe_delta_beta", float("nan")
        ),
        # This is a sectional KL sensitivity along the eta_g-induced path. It is
        # not the intrinsic beta-only Fisher channel unless transverse spectral
        # coordinates are held fixed.
        "fisher_sectional": fisher_sectional,
        "fisher_sectional_probe_std": operation.get(
            "fisher_sectional_probe_std", float("nan")
        ),
        "fisher_window_block_std": operation.get(
            "fisher_window_block_std", float("nan")
        ),
        "fisher_sectional_probe_fold_range": operation.get(
            "fisher_sectional_probe_fold_range", float("inf")
        ),
        "fisher_secondary": operation.get("fisher_secondary", float("nan")),
        "fisher_quadraticity_ratio": operation.get(
            "fisher_quadraticity_ratio", float("nan")
        ),
        "fisher_quadraticity_error": operation.get(
            "fisher_quadraticity_error", float("nan")
        ),
        "max_fisher_quadraticity_error": operation.get(
            "max_fisher_quadraticity_error", float("nan")
        ),
        "fisher_fit_intercept": operation.get(
            "fisher_fit_intercept", float("nan")
        ),
        "min_fisher_fit_r_squared": operation.get(
            "min_fisher_fit_r_squared", float("nan")
        ),
        "max_fisher_fit_noise_fraction": operation.get(
            "max_fisher_fit_noise_fraction", float("nan")
        ),
        "min_fisher_fit_num_scales": operation.get(
            "min_fisher_fit_num_scales", 0
        ),
        "fisher_fit_replicates": operation.get(
            "fisher_fit_replicates", 0
        ),
        "secondary_to_primary_kl_ratio": operation.get(
            "secondary_to_primary_kl_ratio", float("nan")
        ),
        "expected_secondary_to_primary_kl_ratio": operation.get(
            "expected_secondary_to_primary_kl_ratio", float("nan")
        ),
        # The measured center law defines an exponential-tilt section in beta.
        # Its score is centered log(tau), so this variance is the Fisher
        # information of that declared canonical tail coordinate.
        "fisher_center_tail": fisher_tail,
        "fisher_tail_model": fisher_tail,
        "fisher_truncated_reference": fisher_reference,
        "canonical_center_information_ratio": canonical_center_ratio,
        "sectional_to_canonical_information_ratio": (
            sectional_reference_ratio
        ),
        "sectional_to_center_information_ratio": sectional_center_ratio,
        "canonical_center_information_aligned": int(canonical_center_aligned),
        # Compatibility alias. The test aligns the Fisher moment, not every
        # feature of the measured center-law density.
        "canonical_center_family_aligned": int(canonical_center_aligned),
        "canonical_section_aligned": int(canonical_section_aligned),
        "canonical_section_alignment_factor": alignment_factor,
        "center_fisher_tolerance_radius": (
            maintenance_tolerance_radius(float(cfg["epsilon_kl"]), fisher_tail)
            if np.isfinite(fisher_tail) and fisher_tail > 0.0 else float("nan")
        ),
        "sectional_maintenance_tolerance_radius": operation.get(
            "maintenance_tolerance", float("nan")
        ),
        "maintenance_tolerance": operation.get("maintenance_tolerance", float("nan")),
        "maintenance_load": operation.get("maintenance_load", float("nan")),
        "maintenance_load_probe_std": operation.get(
            "maintenance_load_probe_std", float("nan")
        ),
        "native_maintenance_load": operation.get(
            "native_maintenance_load", float("nan")
        ),
        "native_maintenance_load_probe_std": operation.get(
            "native_maintenance_load_probe_std", float("nan")
        ),
        "sigma_beta_sq": operation.get("sigma_beta_sq", float("nan")),
        "control_variance": operation.get("control_variance", float("nan")),
        "beta_c": beta_hat * c,
        "truncation_information_ratio": truncation_ratio,
        "truncation_relative_loss": 1.0 - truncation_ratio,
        "truncation_valid": int(
            1.0 - truncation_ratio <= float(cfg["max_relative_truncation_loss"])
        ),
        "effective_rank": float(baseline["effective_rank"]),
        "base_final_loss": float(baseline["base_final_loss"]),
        "lambda_ratio": float(baseline["lambda_ratio"]),
        "lambda_ratio_raw": float(baseline["lambda_ratio_raw"]),
        "frozen_fraction": float(baseline["frozen_fraction"]),
        "active_mask_fallback": int(baseline["active_mask_fallback"]),
        "active_mask_mismatch_fraction": float(baseline.get(
            "active_mask_mismatch_fraction", 0.0
        )),
        "support_fraction": float(baseline["support_fraction"]),
        "boundary_hit_fraction": float(baseline["boundary_hit_fraction"]),
        "empirical_closure_beta": float(baseline.get(
            "empirical_closure_beta", float("nan")
        )),
        "empirical_closure_residual_at_beta": float(baseline.get(
            "empirical_closure_residual_at_beta", float("nan")
        )),
        "residual_increment_count": int(baseline.get(
            "residual_increment_count", 0
        )),
        "residual_increment_std": float(baseline.get(
            "residual_increment_std", float("nan")
        )),
        "residual_increment_excess_kurtosis": float(baseline.get(
            "residual_increment_excess_kurtosis", float("nan")
        )),
        "residual_increment_q99_abs_over_std": float(baseline.get(
            "residual_increment_q99_abs_over_std", float("nan")
        )),
        "stationarity_null": baseline.get(
            "stationarity_null", "legacy_trend_diagnostic"
        ),
        "baseline_stationary_fraction": float(baseline.get(
            "baseline_stationary",
            baseline.get("measurement_stationary", baseline.get("beta_stationary", False)),
        )),
        "native_within_ks_median": float(baseline.get(
            "native_within_ks_median", float("nan")
        )),
        "between_window_ks_max": float(baseline.get(
            "between_window_ks_max", float("nan")
        )),
        "native_stationarity_threshold": float(baseline.get(
            "native_stationarity_threshold", float("nan")
        )),
        "between_to_within_ks_ratio": float(baseline.get(
            "between_to_within_ks_ratio", float("nan")
        )),
        "beta_stationary_fraction": float(baseline["beta_stationary"]),
        "beta_stationarity_rel_span": float(baseline["beta_stationarity_rel_span"]),
        "beta_stationarity_rel_drift": float(
            baseline["beta_stationarity_rel_drift"]
        ),
        "beta_stationarity_trend_t": float(baseline["beta_stationarity_trend_t"]),
        "spectral_stationary_fraction": float(baseline.get(
            "spectral_stationary", False
        )),
        "spectral_stationarity_rel_drift": float(baseline.get(
            "spectral_stationarity_rel_drift", float("inf")
        )),
        "spectral_stationarity_trend_t": float(baseline.get(
            "spectral_stationarity_trend_t", float("inf")
        )),
        "measurement_snapshot_count": int(baseline.get(
            "measurement_snapshot_count", 0
        )),
        "n_resolved_fisher_pairs": int(operation.get("n_resolved_fisher_pairs", 0)),
        "n_resolved_secondary_fisher_pairs": int(
            operation.get("n_resolved_secondary_fisher_pairs", 0)
        ),
        "n_resolved_maintenance_pairs": int(
            operation.get("n_resolved_maintenance_pairs", 0)
        ),
        "min_branch_support_fraction": operation.get(
            "min_branch_support_fraction", 0.0
        ),
        "max_branch_boundary_hit_fraction": operation.get(
            "max_branch_boundary_hit_fraction", float("inf")
        ),
        "max_branch_lambda_ratio": operation.get(
            "max_branch_lambda_ratio", float("inf")
        ),
        "max_branch_frozen_fraction": operation.get(
            "max_branch_frozen_fraction", 1.0
        ),
        "max_branch_active_mask_mismatch_fraction": operation.get(
            "max_branch_active_mask_mismatch_fraction", float("nan")
        ),
        "branch_active_mask_fallback": int(
            operation.get("branch_active_mask_fallback", True)
        ),
        "branch_stationary_fraction": operation.get(
            "branch_stationary_fraction", 0.0
        ),
        "max_branch_native_ks_ratio": operation.get(
            "max_branch_native_ks_ratio", float("inf")
        ),
        "probe_stationary_fraction": operation.get(
            "probe_stationary_fraction", 0.0
        ),
        "branch_censoring_fraction": operation.get(
            "branch_censoring_fraction", 1.0
        ),
        "median_branch_equilibration_steps": operation.get(
            "median_branch_equilibration_steps", float("nan")
        ),
        "median_branch_censoring_steps": operation.get(
            "median_branch_censoring_steps", float("nan")
        ),
        "max_branch_stationarity_rel_drift": operation.get(
            "max_branch_stationarity_rel_drift", float("inf")
        ),
        "max_branch_stationarity_trend_t": operation.get(
            "max_branch_stationarity_trend_t", float("inf")
        ),
        "max_branch_spectral_stationarity_rel_drift": operation.get(
            "max_branch_spectral_stationarity_rel_drift", float("inf")
        ),
        "max_branch_spectral_stationarity_trend_t": operation.get(
            "max_branch_spectral_stationarity_trend_t", float("inf")
        ),
        "measurement_blocks": int(operation.get("measurement_blocks", 0)),
        "n_branch_diagnostics": int(operation.get("n_branch_diagnostics", 0)),
        "probe_replicates": int(operation.get(
            "probe_replicates_used", cfg["probe_replicates_per_checkpoint"]
        )),
    }
    for family in ("response", "placement", "maintenance"):
        record[f"{family}_branches_executed"] = int(operation.get(
            f"{family}_branches_executed",
            operation.get("response_branches_executed", bool(operation)),
        ))
        record[f"{family}_n_branch_diagnostics"] = int(operation.get(
            f"{family}_n_branch_diagnostics",
            operation.get("n_branch_diagnostics", 0),
        ))
        for metric, fallback, missing in (
            ("min_branch_support_fraction", "min_branch_support_fraction", 0.0),
            ("max_branch_boundary_hit_fraction", "max_branch_boundary_hit_fraction", float("inf")),
            ("max_branch_lambda_ratio", "max_branch_lambda_ratio", float("inf")),
            ("max_branch_frozen_fraction", "max_branch_frozen_fraction", 1.0),
            ("branch_stationary_fraction", "branch_stationary_fraction", 0.0),
            ("branch_censoring_fraction", "branch_censoring_fraction", 1.0),
        ):
            record[f"{family}_{metric}"] = operation.get(
                f"{family}_{metric}", operation.get(fallback, missing)
            )
        record[f"{family}_branch_active_mask_fallback"] = int(operation.get(
            f"{family}_branch_active_mask_fallback",
            operation.get("branch_active_mask_fallback", True),
        ))
    gain_reasons = _gain_validity_reasons(record, cfg)
    gain_bound_reasons = _gain_bound_validity_reasons(record, cfg)
    center_fisher_reasons = _center_fisher_validity_reasons(record, cfg)
    sectional_fisher_reasons = _sectional_fisher_validity_reasons(record, cfg)
    placement_reasons = _placement_effort_validity_reasons(record, cfg)
    direct_placement_reasons = _direct_placement_validity_reasons(record, cfg)
    maintenance_reasons = _maintenance_validity_reasons(record, cfg)
    joint_reasons = list(dict.fromkeys(gain_reasons + center_fisher_reasons))
    record["gain_validity_reasons"] = ";".join(gain_reasons)
    record["gain_bound_validity_reasons"] = ";".join(gain_bound_reasons)
    record["center_fisher_validity_reasons"] = ";".join(center_fisher_reasons)
    record["sectional_fisher_validity_reasons"] = ";".join(
        sectional_fisher_reasons
    )
    record["fisher_validity_reasons"] = ";".join(center_fisher_reasons)
    record["placement_validity_reasons"] = ";".join(placement_reasons)
    record["placement_effort_validity_reasons"] = ";".join(placement_reasons)
    record["direct_placement_validity_reasons"] = ";".join(
        direct_placement_reasons
    )
    record["maintenance_validity_reasons"] = ";".join(maintenance_reasons)
    record["validity_reasons"] = ";".join(joint_reasons)
    record["gain_valid"] = int(not gain_reasons)
    record["gain_bound_valid"] = int(not gain_bound_reasons)
    record["center_fisher_valid"] = int(not center_fisher_reasons)
    record["sectional_fisher_valid"] = int(not sectional_fisher_reasons)
    record["fisher_valid"] = int(not center_fisher_reasons)
    canonical_section_reasons = []
    if center_fisher_reasons:
        canonical_section_reasons.append("center_fisher_invalid")
    if sectional_fisher_reasons:
        canonical_section_reasons.append("sectional_fisher_invalid")
    if not canonical_section_aligned:
        canonical_section_reasons.append("sectional_path_not_canonical")
    record["canonical_section_validity_reasons"] = ";".join(
        dict.fromkeys(canonical_section_reasons)
    )
    record["canonical_section_valid"] = int(not canonical_section_reasons)
    record["intrinsic_fisher_proxy_valid"] = record["canonical_section_valid"]
    record["placement_valid"] = int(not placement_reasons)
    record["placement_effort_valid"] = int(not placement_reasons)
    record["direct_placement_valid"] = int(not direct_placement_reasons)
    record["maintenance_valid"] = int(not maintenance_reasons)
    # Compatibility alias for the former joint response/Fisher gate.
    record["valid_point"] = int(not joint_reasons)
    record["tail_scaling_valid"] = int(
        not center_fisher_reasons and bool(record["truncation_valid"])
    )
    record["sectional_tail_scaling_valid"] = int(
        not canonical_section_reasons and bool(record["truncation_valid"])
    )
    return record


def resolved_config(config: dict) -> dict:
    """Return the complete Experiment 1 configuration used at runtime."""
    return _apply_stationarity_calibration(_decoupling_cfg(config))


def run(config: dict, output_dir: Path) -> dict:
    cfg = _apply_stationarity_calibration(resolved_config(config), enforce=True)
    torch = _torch()
    device = _select_device(str(cfg["device"]))
    if device.type == "cpu":
        torch.set_num_threads(int(cfg["num_threads"]))

    eta_values = (
        [float(value) for value in cfg["knob_values"]]
        if cfg.get("knob_values")
        else _geomspace(cfg["knob_min"], cfg["knob_max"], cfg["num_knob"])
    )
    replicas = int(cfg["replicas"])
    operational_n = min(replicas, int(cfg["operational_base_replicas"]))
    probe_replicates = int(cfg["probe_replicates_per_checkpoint"])
    base_seed = int(cfg["seed"])
    point_records: list[dict] = []
    checkpoint_records: list[dict] = []
    checkpoint_groups_by_eta: list[list[dict]] = []
    spectra, intervention_rows, probe_records, branch_records = {}, [], [], []
    precision_calibration_records: list[dict] = []
    selection_checkpoint_records: list[dict] = []

    for eta_index, eta_g in enumerate(eta_values):
        baselines, checkpoint_groups = [], []
        for checkpoint_index in range(replicas):
            seed = base_seed + 10_007 * eta_index + 1_009 * checkpoint_index
            operational = checkpoint_index < operational_n
            checkpoint_path = _selection_checkpoint_path(
                output_dir, eta_index, checkpoint_index
            )
            baseline = None
            load_status = "not_requested"
            fingerprint = _selection_checkpoint_fingerprint(cfg, eta_g, seed)
            if operational and bool(cfg["reuse_selection_checkpoints"]):
                baseline, load_status, fingerprint = (
                    _load_selection_checkpoint(
                        checkpoint_path, cfg, device, eta_g, seed
                    )
                )
            if baseline is None:
                baseline = _train_baseline(
                    cfg,
                    device,
                    eta_g,
                    seed,
                    operational,
                    fork_before_measurement=operational,
                )
                if operational and bool(cfg["persist_selection_checkpoints"]):
                    fingerprint = _save_selection_checkpoint(
                        checkpoint_path, baseline, cfg, eta_g, seed
                    )
                    checkpoint_status = (
                        "saved" if load_status in {"missing", "not_requested"}
                        else f"refreshed_after_{load_status}"
                    )
                else:
                    checkpoint_status = "trained_not_persisted"
            else:
                checkpoint_status = "reused"
            if operational:
                selection_checkpoint_records.append({
                    "eta_index": eta_index,
                    "eta_g": eta_g,
                    "checkpoint_index": checkpoint_index,
                    "checkpoint_seed": seed,
                    "status": checkpoint_status,
                    "fingerprint": fingerprint,
                    "path": str(checkpoint_path.relative_to(output_dir)),
                })
            baselines.append(baseline)
            spectra[f"eta_{eta_index}_checkpoint_{checkpoint_index}"] = baseline[
                "tau_gelr"
            ]
            spectra[
                f"active_mask_eta_{eta_index}_checkpoint_{checkpoint_index}"
            ] = np.asarray(baseline["active_mask"], dtype=np.uint8)
            spectra[
                f"active_unit_indices_eta_{eta_index}_checkpoint_{checkpoint_index}"
            ] = np.asarray(baseline["active_unit_indices"], dtype=int)
            spectra[f"beta_trace_eta_{eta_index}_checkpoint_{checkpoint_index}"] = baseline[
                "beta_trace"
            ]
            if not operational:
                continue

            calibration_seeds = [
                seed + 6_000_007 * (probe_replicate + 1)
                for probe_replicate in range(probe_replicates)
            ]
            probe_plan = _checkpoint_probe_calibration(
                baseline, cfg, device, calibration_seeds
            )
            for calibration_row in probe_plan["rows"]:
                precision_calibration_records.append({
                    "eta_index": eta_index,
                    "eta_g": eta_g,
                    "checkpoint_index": checkpoint_index,
                    "checkpoint_seed": seed,
                    "calibration_seed": calibration_row["calibration_seed"],
                    "response_probe_calibrated": int(
                        probe_plan["response_probe_calibrated"]
                    ),
                    "probe_precision_calibrated": int(probe_plan["calibrated"]),
                    "pilot_response_resolved": int(
                        probe_plan["pilot_response_resolved"]
                    ),
                    "outcome_neutral_response_execution": 1,
                    "inferential_fallback_used": int(
                        probe_plan["inferential_fallback_used"]
                    ),
                    "pilot_selected_scale_index": probe_plan[
                        "pilot_selected_scale_index"
                    ],
                    "pilot_selected_relative_delta": probe_plan[
                        "pilot_selected_relative_delta"
                    ],
                    "pilot_num_scales_attempted": probe_plan[
                        "pilot_num_scales_attempted"
                    ],
                    "pilot_pooled_delta_beta": probe_plan[
                        "pilot_pooled_delta_beta"
                    ],
                    "pilot_pooled_response_broadening": int(probe_plan[
                        "pilot_pooled_response_broadening"
                    ]),
                    "pilot_gain": probe_plan["pilot_gain"],
                    "pilot_delta_beta_standard_error": probe_plan[
                        "pilot_delta_beta_standard_error"
                    ],
                    "pilot_center_beta_standard_error": probe_plan[
                        "pilot_center_beta_standard_error"
                    ],
                    "same_control_beta_floor": probe_plan[
                        "same_control_beta_floor"
                    ],
                    "pilot_broadening_fraction": probe_plan[
                        "pilot_broadening_fraction"
                    ],
                    "pilot_stationary_fraction": probe_plan[
                        "pilot_stationary_fraction"
                    ],
                    "selected_target_delta_beta": probe_plan[
                        "selected_target_delta_beta"
                    ],
                    "selected_primary_control_delta": probe_plan[
                        "selected_primary_control_delta"
                    ],
                    "selected_target_resolved": int(probe_plan[
                        "selected_target_resolved"
                    ]),
                    "selected_target_center_resolved": int(probe_plan[
                        "selected_target_center_resolved"
                    ]),
                    "selected_target_clears_same_control_floor": int(
                        probe_plan[
                            "selected_target_clears_same_control_floor"
                        ]
                    ),
                    "inferential_scales_self_certified": int(probe_plan[
                        "inferential_scales_self_certified"
                    ]),
                    "selected_control_delta_clipped_to_inferential_budget": int(
                        probe_plan[
                            "selected_control_delta_clipped_to_inferential_budget"
                        ]
                    ),
                    "selected_predicted_target_ratio_supported": int(
                        probe_plan[
                            "selected_predicted_target_ratio_supported"
                        ]
                    ),
                    "selected_target_reachable": int(probe_plan[
                        "selected_target_reachable"
                    ]),
                    "target_ladder": json.dumps(probe_plan["target_ladder"]),
                    **calibration_row,
                })

            replicate_operations = []
            for probe_replicate in range(probe_replicates):
                probe_seed = seed + 1_000_003 * (probe_replicate + 1)
                operation = _operational_branches(
                    baseline, cfg, device, probe_seed, probe_plan
                )
                replicate_operations.append(operation)
                probe_records.append({
                    "eta_index": eta_index,
                    "eta_g": eta_g,
                    "checkpoint_index": checkpoint_index,
                    "checkpoint_seed": seed,
                    "probe_replicate": probe_replicate,
                    "baseline_beta": baseline["beta_hat"],
                    "operational_center_beta": (
                        operation["operational_center"]["beta_hat"]
                        if operation["operational_center"] is not None
                        else float("nan")
                    ),
                    "probe_precision_calibrated": int(operation[
                        "probe_precision_calibrated"
                    ]),
                    "pilot_response_resolved": int(operation[
                        "pilot_response_resolved"
                    ]),
                    "outcome_neutral_response_execution": int(operation[
                        "outcome_neutral_response_execution"
                    ]),
                    "inferential_fallback_used": int(operation[
                        "inferential_fallback_used"
                    ]),
                    "pilot_selected_scale_index": operation[
                        "pilot_selected_scale_index"
                    ],
                    "pilot_selected_relative_delta": operation[
                        "pilot_selected_relative_delta"
                    ],
                    "pilot_control_delta": operation["pilot_control_delta"],
                    "inferential_scales_self_certified": int(operation[
                        "inferential_scales_self_certified"
                    ]),
                    "probe_scale_ladder_within_control_budget": int(operation[
                        "probe_scale_ladder_within_control_budget"
                    ]),
                    "inferential_probe_ladder_complete": int(operation[
                        "inferential_probe_ladder_complete"
                    ]),
                    "pilot_gain": operation["pilot_gain"],
                    "pilot_delta_beta_standard_error": operation[
                        "pilot_delta_beta_standard_error"
                    ],
                    "pilot_broadening_fraction": operation[
                        "pilot_broadening_fraction"
                    ],
                    "shared_primary_control_delta": operation[
                        "shared_primary_control_delta"
                    ],
                    "directional_derivative": operation[
                        "directional_derivative"
                    ],
                    "directional_gain": operation["directional_gain"],
                    "directional_gain_window_block_std": operation[
                        "directional_gain_window_block_std"
                    ],
                    "directional_gain_log_eta": operation[
                        "directional_gain_log_eta"
                    ],
                    "placement_effort": operation["placement_effort"],
                    "placement_effort_log_eta": operation[
                        "placement_effort_log_eta"
                    ],
                    "fisher_sectional": operation["fisher_direct"],
                    "fisher_window_block_std": operation[
                        "fisher_window_block_std"
                    ],
                    "fisher_secondary": operation["fisher_secondary"],
                    "fisher_quadraticity_error": operation[
                        "fisher_quadraticity_error"
                    ],
                    "fisher_fit_intercept": operation[
                        "fisher_fit_intercept"
                    ],
                    "fisher_fit_r_squared": operation[
                        "fisher_fit_r_squared"
                    ],
                    "fisher_fit_noise_fraction": operation[
                        "fisher_fit_noise_fraction"
                    ],
                    "fisher_fit_num_scales": operation[
                        "fisher_fit_num_scales"
                    ],
                    "probe_linearity_error": operation["probe_linearity_error"],
                    "gain_fit_intercept": operation["gain_fit_intercept"],
                    "gain_fit_r_squared": operation["gain_fit_r_squared"],
                    "gain_fit_noise_fraction": operation[
                        "gain_fit_noise_fraction"
                    ],
                    "gain_fit_num_scales": operation["gain_fit_num_scales"],
                    "directional_response_broadening": int(operation[
                        "directional_response_broadening"
                    ]),
                    "probe_delta_beta": operation["probe_delta_beta"],
                    "probe_relative_delta": operation["probe_relative_delta"],
                    "probe_target_ratio": operation["probe_target_ratio"],
                    "same_control_beta_floor": operation[
                        "same_control_beta_floor"
                    ],
                    "fisher_probe_target_delta_beta": operation[
                        "fisher_probe_target_delta_beta"
                    ],
                    "placement_target_delta_beta": operation[
                        "placement_target_delta_beta"
                    ],
                    "placement_target_within_local_probe_budget": int(
                        operation["placement_target_within_local_probe_budget"]
                    ),
                    "placement_probe_control_delta": operation[
                        "placement_probe_control_delta"
                    ],
                    "placement_probe_relative_delta": operation[
                        "placement_probe_relative_delta"
                    ],
                    "placement_probe_delta_beta": operation[
                        "placement_probe_delta_beta"
                    ],
                    "probe_branches_stationary": int(
                        operation["probe_branches_stationary"]
                    ),
                    "maintenance_load": operation["maintenance_load"],
                    "native_maintenance_load": operation[
                        "native_maintenance_load"
                    ],
                    "branch_stationary_fraction": operation[
                        "branch_stationary_fraction"
                    ],
                    "max_branch_native_ks_ratio": operation[
                        "max_branch_native_ks_ratio"
                    ],
                    "branch_censoring_fraction": operation[
                        "branch_censoring_fraction"
                    ],
                    "median_branch_equilibration_steps": operation[
                        "median_branch_equilibration_steps"
                    ],
                    "median_branch_censoring_steps": operation[
                        "median_branch_censoring_steps"
                    ],
                    "max_branch_stationarity_rel_drift": operation[
                        "max_branch_stationarity_rel_drift"
                    ],
                    "n_branch_diagnostics": operation["n_branch_diagnostics"],
                })
                for branch_index, branch in enumerate(operation["branch_diagnostics"]):
                    trace = branch["beta_trace"]
                    spectra[
                        f"branch_beta_trace_eta_{eta_index}_checkpoint_{checkpoint_index}"
                        f"_probe_{probe_replicate}_branch_{branch_index}"
                    ] = trace
                    spectra[
                        f"branch_tau_window_eta_{eta_index}_checkpoint_{checkpoint_index}"
                        f"_probe_{probe_replicate}_branch_{branch_index}"
                    ] = np.asarray(branch["tau_gelr"], dtype=float)
                    branch_records.append({
                        "eta_index": eta_index,
                        "eta_g": eta_g,
                        "checkpoint_index": checkpoint_index,
                        "checkpoint_seed": seed,
                        "probe_replicate": probe_replicate,
                        "branch_index": branch_index,
                        "branch_role": branch["branch_role"],
                        "beta_hat": branch["beta_hat"],
                        "stationary_measurement": int(
                            branch["measurement_stationary"]
                        ),
                        "stationarity_null": branch.get(
                            "stationarity_null", "native_fluctuation_null"
                        ),
                        "native_fluctuation_stationary": int(branch.get(
                            "native_fluctuation_stationary", False
                        )),
                        "native_within_ks_median": branch.get(
                            "native_within_ks_median", float("nan")
                        ),
                        "between_window_ks_max": branch.get(
                            "between_window_ks_max", float("nan")
                        ),
                        "native_stationarity_threshold": branch.get(
                            "native_stationarity_threshold", float("nan")
                        ),
                        "between_to_within_ks_ratio": branch.get(
                            "between_to_within_ks_ratio", float("nan")
                        ),
                        # The following trend fields are descriptive only.
                        "beta_stationary": int(branch["beta_stationary"]),
                        "spectral_stationary": int(branch["spectral_stationary"]),
                        "equilibration_censored": int(
                            branch["equilibration_censored"]
                        ),
                        "equilibration_steps": branch["equilibration_steps"],
                        "total_response_steps": branch["total_response_steps"],
                        "measurement_steps": branch["measurement_steps"],
                        "equilibration_candidates": branch[
                            "equilibration_candidates"
                        ],
                        "stationarity_rel_drift": branch[
                            "beta_stationarity_rel_drift"
                        ],
                        "stationarity_trend_t": branch[
                            "beta_stationarity_trend_t"
                        ],
                        "spectral_stationarity_rel_drift": branch[
                            "spectral_stationarity_rel_drift"
                        ],
                        "spectral_stationarity_trend_t": branch[
                            "spectral_stationarity_trend_t"
                        ],
                        "measurement_snapshot_count": branch[
                            "measurement_snapshot_count"
                        ],
                        "support_fraction": branch["support_fraction"],
                        "boundary_hit_fraction": branch[
                            "boundary_hit_fraction"
                        ],
                        "lambda_ratio": branch["lambda_ratio"],
                        "frozen_fraction": branch["frozen_fraction"],
                        "active_mask_mismatch_fraction": branch.get(
                            "active_mask_mismatch_fraction", float("nan")
                        ),
                        "final_loss": branch["base_final_loss"],
                    })
                for row in operation["intervention_rows"]:
                    intervention_rows.append({
                        "eta_g": eta_g,
                        "checkpoint_index": checkpoint_index,
                        "checkpoint_seed": seed,
                        "probe_replicate": probe_replicate,
                        "baseline_beta": baseline["beta_hat"],
                        **row,
                    })

            aggregated = _aggregate_operations(replicate_operations, cfg)
            spectra[
                f"operational_center_eta_{eta_index}_checkpoint_{checkpoint_index}"
            ] = np.asarray(aggregated.get("operational_tau", []), dtype=float)
            checkpoint_record = _checkpoint_record(
                baseline,
                aggregated,
                cfg,
                eta_g,
                eta_index,
                checkpoint_index,
                seed,
            )
            checkpoint_records.append(checkpoint_record)
            checkpoint_groups.append({
                "baseline": baseline,
                "operations": replicate_operations,
                "eta_g": eta_g,
                "eta_index": eta_index,
                "checkpoint_index": checkpoint_index,
                "seed": seed,
            })

        beta_values_at_eta = np.asarray([b["beta_hat"] for b in baselines], dtype=float)
        checkpoint_records_at_eta = [
            row for row in checkpoint_records if row["eta_index"] == eta_index
        ]
        response_point_diagnostics = _response_point_diagnostics(
            checkpoint_records_at_eta
        )
        point_records.append({
            "eta_index": eta_index,
            "eta_g": eta_g,
            "beta_hat": float(np.mean(beta_values_at_eta)),
            "beta_hat_std": float(np.std(beta_values_at_eta)),
            "beta_hat_min": float(np.min(beta_values_at_eta)),
            "beta_hat_max": float(np.max(beta_values_at_eta)),
            "baseline_stationary_fraction": float(
                np.mean([b["measurement_stationary"] for b in baselines])
            ),
            "beta_stationary_fraction": float(
                np.mean([b["beta_stationary"] for b in baselines])
            ),
            "spectral_stationary_fraction": float(
                np.mean([b["spectral_stationary"] for b in baselines])
            ),
            "boundary_hit_fraction": float(
                np.mean([b["boundary_hit_fraction"] for b in baselines])
            ),
            **response_point_diagnostics,
            "num_checkpoints": len(baselines),
            "num_operational_checkpoints": len(checkpoint_records_at_eta),
        })
        checkpoint_groups_by_eta.append(checkpoint_groups)

    actuator_calibration = _actuator_calibration(point_records, cfg)
    estimates = _slopes(checkpoint_records)
    eta_log_all = np.log(np.asarray([r["eta_g"] for r in point_records], dtype=float))
    beta_values_all = np.asarray([r["beta_hat"] for r in point_records], dtype=float)
    eta_beta_correlation_all = _safe_correlation(eta_log_all, beta_values_all)
    inferential_calibration = bool(
        cfg.get("stationarity_calibration_inferential_eligible", False)
    )
    edge_attenuation_certificate = _edge_attenuation_certificate(
        checkpoint_records,
        cfg,
        route_calibrated=bool(
            inferential_calibration
            and actuator_calibration["calibrated"]
            and np.isfinite(eta_beta_correlation_all)
            and eta_beta_correlation_all < 0.0
        ),
    )
    inferential_rows = [r for r in checkpoint_records if r["gain_valid"]]
    inferential_eta = np.log(np.asarray([r["eta_g"] for r in inferential_rows], dtype=float))
    inferential_beta = np.asarray([r["beta_hat"] for r in inferential_rows], dtype=float)
    eta_beta_correlation = _safe_correlation(inferential_eta, inferential_beta)
    beta_span = (
        float(np.ptp(inferential_beta)) if inferential_beta.size else 0.0
    )
    broadening_control_valid = bool(
        np.isfinite(eta_beta_correlation)
        and eta_beta_correlation < 0.0
        and beta_span >= float(cfg["min_beta_span"])
    )

    bootstrap_keys = (
        "p",
        "p_log_eta",
        "q",
        "center_fisher_slope",
        "sectional_fisher_slope",
        "gamma_center",
        "gamma_sectional",
        "gamma_indirect",
    )
    bootstrap = {key: [] for key in bootstrap_keys}
    rng = np.random.default_rng(base_seed + 900_001)
    for _ in range(int(cfg["bootstrap"])):
        sampled_rows = []
        for groups_at_eta in checkpoint_groups_by_eta:
            if not groups_at_eta:
                continue
            sampled_indices = rng.integers(0, len(groups_at_eta), len(groups_at_eta))
            for sampled_index in sampled_indices:
                group = groups_at_eta[int(sampled_index)]
                sampled_operation = _aggregate_operations(
                    group["operations"], cfg, rng=rng
                )
                sampled_rows.append(_checkpoint_record(
                    group["baseline"],
                    sampled_operation,
                    cfg,
                    group["eta_g"],
                    group["eta_index"],
                    group["checkpoint_index"],
                    group["seed"],
                ))
        fitted = _slopes(sampled_rows)
        for key in bootstrap:
            bootstrap[key].append(fitted[key])
    intervals = {
        f"{key}_ci": _interval(values, float(cfg["ci"]))
        for key, values in bootstrap.items()
    }
    probe_replicates_required = int(cfg["probe_replicates_per_checkpoint"])
    def identifiable(key: str, predicate) -> bool:
        return bool(
            np.isfinite(float(estimates.get(key, float("nan"))))
            and _hierarchical_ci_identifiable_for(
                checkpoint_records,
                checkpoint_groups_by_eta,
                probe_replicates_required,
                predicate,
            )
        )

    gain_tail_predicate = lambda row: bool(row.get("gain_valid", 0)) and bool(
        row.get("truncation_valid", row.get("tail_scaling_valid", 0))
    )
    center_fisher_tail_predicate = lambda row: bool(
        row.get("tail_scaling_valid", 0)
    )
    sectional_fisher_tail_predicate = lambda row: bool(
        row.get("sectional_tail_scaling_valid", 0)
    )
    maintenance_tail_predicate = lambda row: bool(
        row.get("maintenance_valid", 0)
    ) and bool(row.get("truncation_valid", row.get("tail_scaling_valid", 0)))
    hierarchical_ci_identifiable_by_estimand = {
        "p": identifiable("p", lambda row: row.get("gain_valid", 0)),
        "p_log_eta": identifiable(
            "p_log_eta", lambda row: row.get("gain_valid", 0)
        ),
        "q": identifiable("q", lambda row: row.get("maintenance_valid", 0)),
        "center_fisher_slope": identifiable(
            "center_fisher_slope",
            lambda row: row.get("center_fisher_valid", row.get("fisher_valid", 0)),
        ),
        "sectional_fisher_slope": identifiable(
            "sectional_fisher_slope",
            lambda row: row.get("sectional_fisher_valid", 0),
        ),
        "gamma_center": identifiable(
            "gamma_center", center_fisher_tail_predicate
        ),
        "gamma_sectional": identifiable(
            "gamma_sectional", sectional_fisher_tail_predicate
        ),
        "gamma_indirect": bool(
            np.isfinite(float(estimates.get("gamma_indirect", float("nan"))))
            and identifiable("p", gain_tail_predicate)
            and identifiable("q", maintenance_tail_predicate)
        ),
    }
    for key, is_identifiable in hierarchical_ci_identifiable_by_estimand.items():
        if not is_identifiable:
            intervals[f"{key}_ci"] = None
    hierarchical_ci_identifiable = bool(
        hierarchical_ci_identifiable_by_estimand
        and all(hierarchical_ci_identifiable_by_estimand.values())
    )

    p_ci = intervals["p_ci"]
    gamma_ci = intervals["gamma_center_ci"]
    enough_tail_points = estimates["n_tail_valid"] >= int(cfg["min_tail_scaling_points"])
    positive_gain_exponent_supported = bool(
        p_ci is not None and p_ci[0] > 0.0
    )
    endpoint_attenuation_supported = bool(
        edge_attenuation_certificate["supported"]
    )
    endpoint_reverse_order_supported = bool(
        edge_attenuation_certificate["reverse_order_supported"]
    )
    endpoint_instrument_valid = edge_attenuation_certificate["status"] in {
        "supported", "reverse_order_supported", "unresolved"
    }
    directional_attenuation_supported = bool(
        not endpoint_reverse_order_supported
        and (positive_gain_exponent_supported or endpoint_attenuation_supported)
    )
    if endpoint_reverse_order_supported:
        directional_attenuation_support_basis = "conflicting_reverse_endpoint_bounds"
    elif positive_gain_exponent_supported and endpoint_attenuation_supported:
        directional_attenuation_support_basis = "positive_exponent_and_endpoint_bounds"
    elif positive_gain_exponent_supported:
        directional_attenuation_support_basis = "positive_exponent"
    elif endpoint_attenuation_supported:
        directional_attenuation_support_basis = "endpoint_bounds"
    else:
        directional_attenuation_support_basis = "unresolved"
    decoupling_pattern_supported = bool(
        inferential_calibration
        and estimates["n_center_fisher_valid"] >= 3
        and enough_tail_points
        and actuator_calibration["calibrated"]
        and broadening_control_valid
        and directional_attenuation_supported
        and gamma_ci is not None and gamma_ci[0] > 0.0
    )
    # Compatibility name retained for older consumers. The primary Fisher
    # component now comes from the declared center-tail section, not eta_g KL.
    eta_g_route_pattern_supported = decoupling_pattern_supported
    experiment_ready_for_full = bool(
        inferential_calibration
        and actuator_calibration["calibrated"]
        and (
            estimates["n_gain_valid"] >= 3
            or endpoint_instrument_valid
        )
        and estimates["n_center_fisher_valid"] >= 3
        and broadening_control_valid
    )
    q_ci = intervals["q_ci"]
    if q_ci is None:
        maintenance_outcome = "unresolved"
    elif q_ci[1] < 0.0:
        maintenance_outcome = "deteriorating"
    elif q_ci[0] > 0.0:
        maintenance_outcome = "attenuating"
    else:
        maintenance_outcome = "balanced_or_unresolved"

    write_csv(output_dir / "decoupling.csv", checkpoint_records)
    write_csv(output_dir / "decoupling_points.csv", point_records)
    if probe_records:
        write_csv(output_dir / "decoupling_probe_replicates.csv", probe_records)
    if precision_calibration_records:
        write_csv(
            output_dir / "decoupling_probe_calibration.csv",
            precision_calibration_records,
        )
    if selection_checkpoint_records:
        write_csv(
            output_dir / "selection_checkpoints.csv",
            selection_checkpoint_records,
        )
    if branch_records:
        write_csv(output_dir / "decoupling_branches.csv", branch_records)
    if intervention_rows:
        write_csv(output_dir / "decoupling_interventions.csv", intervention_rows)
    write_csv(output_dir / "decoupling_fisher.csv", [{
        "eta_g": r["eta_g"],
        "checkpoint_seed": r["checkpoint_seed"],
        "beta": r["beta_hat"],
        "baseline_beta": r["baseline_beta_hat"],
        "baseline_to_operational_beta_shift": r[
            "baseline_to_operational_beta_shift"
        ],
        "baseline_to_operational_kl_load": r[
            "baseline_to_operational_kl_load"
        ],
        "operational_beta_standard_error": r[
            "operational_beta_standard_error"
        ],
        "operational_beta_resolved": r["operational_beta_resolved"],
        "center_candidate_replicates": r["center_candidate_replicates"],
        "center_stationary_fraction": r["center_stationary_fraction"],
        "center_min_support_fraction": r["center_min_support_fraction"],
        "center_max_boundary_hit_fraction": r[
            "center_max_boundary_hit_fraction"
        ],
        "center_max_lambda_ratio": r["center_max_lambda_ratio"],
        "center_max_frozen_fraction": r["center_max_frozen_fraction"],
        "center_active_mask_fallback": r["center_active_mask_fallback"],
        "center_to_center_kl_load_median": r[
            "center_to_center_kl_load_median"
        ],
        "center_to_center_kl_load_max": r[
            "center_to_center_kl_load_max"
        ],
        "center_law_reproducible": r["center_law_reproducible"],
        "baseline_beta_block_standard_deviation": r[
            "baseline_beta_block_standard_deviation"
        ],
        "baseline_beta_block_standard_error": r[
            "baseline_beta_block_standard_error"
        ],
        "probe_precision_calibrated": r["probe_precision_calibrated"],
        "pilot_response_resolved": r["pilot_response_resolved"],
        "outcome_neutral_response_execution": r[
            "outcome_neutral_response_execution"
        ],
        "inferential_fallback_used": r["inferential_fallback_used"],
        "pilot_selected_relative_delta": r[
            "pilot_selected_relative_delta"
        ],
        "pilot_gain": r["pilot_gain"],
        "pilot_delta_beta_standard_error": r[
            "pilot_delta_beta_standard_error"
        ],
        "pilot_broadening_fraction": r["pilot_broadening_fraction"],
        "probe_control_delta_clipped_to_inferential_budget": r[
            "probe_control_delta_clipped_to_inferential_budget"
        ],
        "predicted_probe_target_ratio_supported": r[
            "predicted_probe_target_ratio_supported"
        ],
        "shared_primary_control_delta": r[
            "shared_primary_control_delta"
        ],
        "directional_derivative": r["directional_derivative"],
        "directional_gain": r["directional_gain"],
        "directional_derivative_standard_error": r[
            "directional_derivative_standard_error"
        ],
        "directional_gain_lower_bound": r[
            "directional_gain_lower_bound"
        ],
        "directional_gain_upper_bound": r[
            "directional_gain_upper_bound"
        ],
        "directional_gain_resolved": r["directional_gain_resolved"],
        "gain_bound_valid": r["gain_bound_valid"],
        "edge_attenuation_endpoint_role": r[
            "edge_attenuation_endpoint_role"
        ],
        "edge_attenuation_bound_valid": r[
            "edge_attenuation_bound_valid"
        ],
        "directional_gain_simultaneous_lower_bound": r[
            "directional_gain_simultaneous_lower_bound"
        ],
        "directional_gain_simultaneous_upper_bound": r[
            "directional_gain_simultaneous_upper_bound"
        ],
        "directional_response_broadening": r[
            "directional_response_broadening"
        ],
        "gain_fit_r_squared": r["gain_fit_r_squared"],
        "gain_fit_noise_fraction": r["gain_fit_noise_fraction"],
        "gain_fit_replicates": r["gain_fit_replicates"],
        "probe_linearity_error": r["probe_linearity_error"],
        "same_control_beta_floor": r["same_control_beta_floor"],
        "fisher_probe_target_delta_beta": r[
            "fisher_probe_target_delta_beta"
        ],
        "placement_target_delta_beta": r["placement_target_delta_beta"],
        "placement_target_within_local_probe_budget": r[
            "placement_target_within_local_probe_budget"
        ],
        "placement_probe_control_delta": r["placement_probe_control_delta"],
        "placement_probe_relative_delta": r["placement_probe_relative_delta"],
        "placement_probe_delta_beta": r["placement_probe_delta_beta"],
        "sectional_fisher": r["fisher_sectional"],
        "sectional_fisher_valid": r["sectional_fisher_valid"],
        "sectional_fisher_validity_reasons": r[
            "sectional_fisher_validity_reasons"
        ],
        "sectional_fisher_window_block_std": r["fisher_window_block_std"],
        "sectional_fisher_probe_fold_range": r[
            "fisher_sectional_probe_fold_range"
        ],
        "directional_gain_probe_fold_range": r[
            "directional_gain_probe_fold_range"
        ],
        "directional_gain_window_block_std": r[
            "directional_gain_window_block_std"
        ],
        "sectional_fisher_secondary": r["fisher_secondary"],
        "fisher_quadraticity_ratio": r["fisher_quadraticity_ratio"],
        "fisher_quadraticity_error": r["fisher_quadraticity_error"],
        "max_fisher_quadraticity_error": r[
            "max_fisher_quadraticity_error"
        ],
        "fisher_fit_intercept": r["fisher_fit_intercept"],
        "min_fisher_fit_r_squared": r["min_fisher_fit_r_squared"],
        "max_fisher_fit_noise_fraction": r[
            "max_fisher_fit_noise_fraction"
        ],
        "min_fisher_fit_num_scales": r["min_fisher_fit_num_scales"],
        "fisher_fit_replicates": r["fisher_fit_replicates"],
        "center_fisher": r["fisher_center_tail"],
        "center_fisher_probe_std": r["center_fisher_probe_std"],
        "center_fisher_valid": r["center_fisher_valid"],
        "center_fisher_validity_reasons": r[
            "center_fisher_validity_reasons"
        ],
        "fisher_tail_model": r["fisher_tail_model"],
        "fisher_truncated_reference": r["fisher_truncated_reference"],
        "canonical_center_information_ratio": r[
            "canonical_center_information_ratio"
        ],
        "sectional_to_canonical_information_ratio": r[
            "sectional_to_canonical_information_ratio"
        ],
        "sectional_to_center_information_ratio": r[
            "sectional_to_center_information_ratio"
        ],
        "canonical_center_family_aligned": r[
            "canonical_center_family_aligned"
        ],
        "canonical_center_information_aligned": r[
            "canonical_center_information_aligned"
        ],
        "canonical_section_aligned": r["canonical_section_aligned"],
        "canonical_section_valid": r["canonical_section_valid"],
        "canonical_section_validity_reasons": r[
            "canonical_section_validity_reasons"
        ],
        "intrinsic_fisher_proxy_valid": r["intrinsic_fisher_proxy_valid"],
        "center_fisher_tolerance_radius": r[
            "center_fisher_tolerance_radius"
        ],
        "sectional_maintenance_tolerance_radius": r[
            "sectional_maintenance_tolerance_radius"
        ],
        "beta_c": r["beta_c"],
        "truncation_information_ratio": r["truncation_information_ratio"],
        "branch_censoring_fraction": r["branch_censoring_fraction"],
        "median_branch_equilibration_steps": r[
            "median_branch_equilibration_steps"
        ],
        "tail_scaling_valid": r["tail_scaling_valid"],
        "sectional_tail_scaling_valid": r[
            "sectional_tail_scaling_valid"
        ],
        "gain_valid": r["gain_valid"],
        "fisher_valid": r["fisher_valid"],
        "placement_valid": r["placement_valid"],
        "placement_effort_valid": r["placement_effort_valid"],
        "direct_placement_valid": r["direct_placement_valid"],
        "maintenance_valid": r["maintenance_valid"],
    } for r in checkpoint_records])
    save_arrays(output_dir / "decoupling_spectra.npz", **spectra)
    write_json(output_dir / "resolved_config.json", cfg)

    validity_failure_counts = {}
    for record in checkpoint_records:
        for reason in filter(None, str(record["validity_reasons"]).split(";")):
            validity_failure_counts[reason] = validity_failure_counts.get(reason, 0) + 1
    validity_failure_counts_by_estimand = {}
    for estimand in (
        "gain",
        "gain_bound",
        "center_fisher",
        "sectional_fisher",
        "fisher",
        "canonical_section",
        "placement",
        "direct_placement",
        "maintenance",
    ):
        counts = {}
        for record in checkpoint_records:
            for reason in filter(None, str(
                record[f"{estimand}_validity_reasons"]
            ).split(";")):
                counts[reason] = counts.get(reason, 0) + 1
        validity_failure_counts_by_estimand[estimand] = counts
    fisher_probe_stds = np.asarray([
        record["fisher_sectional_probe_std"] for record in checkpoint_records
    ], dtype=float)
    fisher_probe_stds = fisher_probe_stds[np.isfinite(fisher_probe_stds)]
    center_fisher_probe_stds = np.asarray([
        record["center_fisher_probe_std"] for record in checkpoint_records
    ], dtype=float)
    center_fisher_probe_stds = center_fisher_probe_stds[
        np.isfinite(center_fisher_probe_stds)
    ]
    branch_censoring_fraction = (
        float(np.mean([row["equilibration_censored"] for row in branch_records]))
        if branch_records else float("nan")
    )
    uncensored_equilibration_steps = np.asarray([
        row["equilibration_steps"]
        for row in branch_records if not row["equilibration_censored"]
    ], dtype=float)
    fisher_fold_ranges = np.asarray([
        record["fisher_sectional_probe_fold_range"]
        for record in checkpoint_records
    ], dtype=float)
    fisher_fold_ranges = fisher_fold_ranges[np.isfinite(fisher_fold_ranges)]
    baseline_beta_block_errors = np.asarray([
        record["baseline_beta_block_standard_error"]
        for record in checkpoint_records
    ], dtype=float)
    baseline_beta_block_errors = baseline_beta_block_errors[
        np.isfinite(baseline_beta_block_errors)
    ]
    operational_beta_errors = np.asarray([
        record["operational_beta_standard_error"]
        for record in checkpoint_records
    ], dtype=float)
    operational_beta_errors = operational_beta_errors[
        np.isfinite(operational_beta_errors)
    ]
    baseline_center_loads = np.asarray([
        record["baseline_to_operational_kl_load"]
        for record in checkpoint_records
    ], dtype=float)
    baseline_center_loads = baseline_center_loads[
        np.isfinite(baseline_center_loads)
    ]
    center_reproducibility_loads = np.asarray([
        record["center_to_center_kl_load_max"]
        for record in checkpoint_records
    ], dtype=float)
    center_reproducibility_loads = center_reproducibility_loads[
        np.isfinite(center_reproducibility_loads)
    ]
    native_pairs = [
        (float(record["beta_hat"]), float(record["native_maintenance_load"]))
        for record in checkpoint_records
        if np.isfinite(float(record["beta_hat"]))
        and float(record["beta_hat"]) > 0.0
        and np.isfinite(float(record["native_maintenance_load"]))
        and float(record["native_maintenance_load"]) > 0.0
    ]
    native_beta = np.asarray([pair[0] for pair in native_pairs], dtype=float)
    native_loads = np.asarray([pair[1] for pair in native_pairs], dtype=float)
    native_load_finite_range_slope = (
        loglog_exponent(native_beta, native_loads)
        if native_loads.size >= 3 else float("nan")
    )
    selected_probe_targets = np.asarray([
        record["fisher_probe_target_delta_beta"] for record in checkpoint_records
    ], dtype=float)
    selected_probe_targets = selected_probe_targets[
        np.isfinite(selected_probe_targets)
    ]
    canonical_center_ratios = np.asarray([
        record["canonical_center_information_ratio"]
        for record in checkpoint_records
    ], dtype=float)
    canonical_center_ratios = canonical_center_ratios[
        np.isfinite(canonical_center_ratios)
    ]
    sectional_reference_ratios = np.asarray([
        record["sectional_to_canonical_information_ratio"]
        for record in checkpoint_records
    ], dtype=float)
    sectional_reference_ratios = sectional_reference_ratios[
        np.isfinite(sectional_reference_ratios)
    ]
    directional_gain_upper_bounds = np.asarray([
        record["directional_gain_upper_bound"]
        for record in checkpoint_records
    ], dtype=float)
    directional_gain_upper_bounds = directional_gain_upper_bounds[
        np.isfinite(directional_gain_upper_bounds)
        & (directional_gain_upper_bounds >= 0.0)
    ]
    precision_calibrated_fraction = (
        float(np.mean([
            record["probe_precision_calibrated"] for record in checkpoint_records
        ])) if checkpoint_records else float("nan")
    )
    response_branches_executed_fraction = (
        float(np.mean([
            record["response_branches_executed"] for record in checkpoint_records
        ])) if checkpoint_records else float("nan")
    )
    gamma_status = _gamma_status(estimates, int(cfg["min_tail_scaling_points"]))
    if gamma_status == "estimable" and gamma_ci is None:
        gamma_status = (
            "point_estimate_only_bootstrap_unresolved"
            if hierarchical_ci_identifiable_by_estimand["gamma_center"]
            else "point_estimate_only_hierarchical_ci_unidentified"
        )
    selection_checkpoint_status_counts = {}
    for record in selection_checkpoint_records:
        status = str(record["status"])
        selection_checkpoint_status_counts[status] = (
            selection_checkpoint_status_counts.get(status, 0) + 1
        )

    summary = {
        "experiment": "exp1_operational_decoupling",
        "modality": "rnn",
        "response_protocol_version": int(cfg["response_protocol_version"]),
        "edge_attenuation_certificate_version": (
            EDGE_ATTENUATION_CERTIFICATE_VERSION
        ),
        "selection_checkpoint_protocol_version": (
            SELECTION_CHECKPOINT_PROTOCOL_VERSION
        ),
        "device": str(device),
        "stationarity_calibration": cfg.get("stationarity_calibration") or None,
        "stationarity_calibration_status": cfg.get(
            "stationarity_calibration_status"
        ),
        "stationarity_calibration_protocol_version": cfg.get(
            "stationarity_calibration_protocol_version"
        ),
        "stationarity_active_population_contract": cfg.get(
            "stationarity_active_population_contract", {}
        ),
        "response_checkpoint_contract": {
            "name": "matched_active_mask_selection_checkpoint",
            "baseline_diagnostic_uses_clone": True,
            "branches_fork_before_baseline_measurement": True,
            "maximum_post_checkpoint_updates": int(cfg["response_max_steps"]),
            "calibration_certified_updates": int(
                cfg.get("base_measurement_steps", 0)
            ),
            "interpretation": (
                "The active mask and model/optimizer state are frozen at the "
                "certified selection checkpoint. The unperturbed baseline law is "
                "measured on a clone, and every response branch starts from the "
                "untouched checkpoint."
            ),
        },
        "response_probe_protocol": {
            "outcome_neutral_execution": True,
            "pilot_relative_delta_ladder": list(
                cfg["probe_pilot_relative_deltas"]
            ),
            "fallback_primary_relative_delta": float(
                cfg["probe_fallback_primary_relative_delta"]
            ),
            "pilot_samples_enter_inferential_fit": False,
            "pilot_imposes_inferential_scale_floor": False,
            "signed_derivative_fitted_before_magnitude": True,
            "unresolved_response_reporting": (
                "two-sided signed-derivative interval transformed to a "
                "nonnegative directional-gain bound"
            ),
        },
        "selection_checkpoint_persistence": {
            "enabled": bool(cfg["persist_selection_checkpoints"]),
            "reuse_enabled": bool(cfg["reuse_selection_checkpoints"]),
            "directory": "selection_checkpoints",
            "num_artifacts": len(selection_checkpoint_records),
            "status_counts": selection_checkpoint_status_counts,
            "fingerprint_scope": list(_SELECTION_CHECKPOINT_CONFIG_KEYS),
            "interpretation": (
                "Each artifact stores the untouched active-mask selection "
                "checkpoint and its separately measured baseline diagnostics. "
                "Response-only configuration changes preserve compatibility; "
                "state-defining changes force retraining."
            ),
        },
        "stationarity_calibration_level": cfg.get(
            "stationarity_calibration_level", "inferential"
        ),
        "stationarity_calibration_inferential_eligible": inferential_calibration,
        "calibration_total_updates": cfg.get("calibration_total_updates"),
        "calibration_assessment_start_updates": cfg.get(
            "calibration_assessment_start_updates"
        ),
        "calibrated_hidden_size": int(cfg["hidden_size"]),
        "calibrated_control_interval": [float(cfg["knob_min"]), float(cfg["knob_max"])],
        "calibrated_control_values": eta_values,
        "stationarity_scope": {
            "name": "late_training_and_post_intervention_only",
            "transient_training_assumed_stationary": False,
            "baseline_warmup_steps": int(cfg["base_train_steps"]),
            "baseline_confirmation_steps": int(cfg["base_measurement_steps"]),
            "interpretation": (
                "Baseline statistics are estimated only after warm-up. Response "
                "branches are measured only after their own re-equilibration and "
                "late-window stationarity checks."
            ),
        },
        "online_control": (
            "Fixed saturating restoring drift plus swept Gaussian diffusion in "
            "zeta_Gamma=log Gamma after each AdamW step"
        ),
        "actuator": {
            "model": str(cfg["actuator_model"]),
            "kappa_act": float(cfg["kappa_act"]),
            "zeta_star_act": float(cfg["zeta_star_act"]),
            "drift_width_act": float(cfg["drift_width_act"]),
            "actuator_dt": float(cfg["actuator_dt"]),
            "far_left_plateau": float(cfg["kappa_act"]),
            "local_bulk_slope": float(
                cfg["kappa_act"] / cfg["drift_width_act"]
            ),
        },
        "empirical_closure_interpretation": (
            "The closure root uses centered AdamW/task-induced residual "
            "increments. It is a discrete-time diagnostic and does not identify "
            "the residual process with a Levy jump channel."
        ),
        "control_coordinates": {
            "raw": "eta_g",
            "dimensionless_sensitivity_analysis": "log eta_g",
        },
        "directional_scope": (
            "Raw and log-chart placement efforts are one-directional quantities along "
            "the tested eta_g route. Neither is the full raw-coordinate Euclidean "
            "||grad_omega beta||."
        ),
        "placement_estimands": {
            "linearized_effort": (
                "The fixed-target quantity |Delta beta|/G_eta inherits the "
                "directional-gain validity mask and must remain inside the "
                "declared local control budget."
            ),
            "direct_certification": (
                "A separate continuation must additionally clear the native "
                "same-control resolution floor, pass placement-branch guards, "
                "and realize the fixed target."
            ),
        },
        "directional_exponent_interpretation": (
            "A confidence interval p>0 supports increasing |partial beta / partial eta_g| "
            "with beta along the tested eta_g route over the sampled range. It does not "
            "establish global monotonicity of ||grad_omega beta||."
        ),
        "directional_non_falsification_note": (
            "Failure to resolve finite-range monotonicity along eta_g does not falsify "
            "the theorem, which establishes asymptotic vanishing along regular "
            "broadening limits."
        ),
        "edge_attenuation_certificate": edge_attenuation_certificate,
        "edge_attenuation_status": edge_attenuation_certificate["status"],
        "edge_attenuation_supported": edge_attenuation_certificate["supported"],
        "edge_attenuation_reverse_order_supported": (
            edge_attenuation_certificate["reverse_order_supported"]
        ),
        "edge_attenuation_instrument_valid": endpoint_instrument_valid,
        "positive_gain_exponent_supported": positive_gain_exponent_supported,
        "directional_attenuation_supported": directional_attenuation_supported,
        "directional_attenuation_support_basis": (
            directional_attenuation_support_basis
        ),
        "pointwise_steerability_certificate": (
            "In the declared raw-coordinate Euclidean metric, "
            "||grad_omega beta|| >= |partial beta / partial eta_g|. A directional lower "
            "confidence bound above epsilon is sufficient for the pointwise full-"
            "steerability constraint; failure to clear epsilon is not evidence that the "
            "full norm fails it."
        ),
        "fisher_interpretation": (
            "The primary distributional estimator is Var_center(log tau), the Fisher "
            "information of the declared exponential-tilt beta section through each measured "
            "stationary center law. Its validity requires reproducible center branches and "
            "agreement with the exact finite-support truncated-Pareto reference within the "
            "pre-registered multiplicative factor. Paired KL separately estimates sensitivity "
            "along the eta_g-induced stationary path; it can include transverse spectral "
            "deformation and remains a route-specific diagnostic."
        ),
        "num_eta_points": len(point_records),
        "num_points": len(checkpoint_records),
        "num_operational_checkpoints": len(checkpoint_records),
        "num_valid_points": estimates["n_valid"],
        "num_joint_valid_points": estimates["n_joint_valid"],
        "num_gain_valid_points": estimates["n_gain_valid"],
        "num_directional_gain_resolved_points": int(sum(
            record["directional_gain_resolved"]
            for record in checkpoint_records
        )),
        "num_directional_gain_censored_points": int(sum(
            record["directional_gain_censored"]
            for record in checkpoint_records
        )),
        "directional_gain_upper_bound_range": (
            [float(np.min(directional_gain_upper_bounds)),
             float(np.max(directional_gain_upper_bounds))]
            if directional_gain_upper_bounds.size else None
        ),
        "num_center_fisher_valid_points": estimates["n_center_fisher_valid"],
        "num_sectional_fisher_valid_points": estimates[
            "n_sectional_fisher_valid"
        ],
        # Compatibility alias for the primary distributional estimand.
        "num_fisher_valid_points": estimates["n_center_fisher_valid"],
        "num_canonical_section_valid_points": estimates[
            "n_canonical_section_valid"
        ],
        "num_placement_valid_points": estimates["n_placement_valid"],
        "num_placement_effort_valid_points": estimates["n_placement_valid"],
        "num_direct_placement_valid_points": estimates[
            "n_direct_placement_valid"
        ],
        "num_maintenance_valid_points": estimates["n_maintenance_valid"],
        "num_tail_scaling_valid_points": estimates["n_tail_valid"],
        "num_sectional_tail_scaling_valid_points": estimates[
            "n_sectional_tail_valid"
        ],
        "validity_failure_counts": validity_failure_counts,
        "validity_failure_counts_by_estimand": (
            validity_failure_counts_by_estimand
        ),
        "replicas_per_eta": replicas,
        "operational_checkpoints_per_eta": operational_n,
        "probe_replicates_per_checkpoint": probe_replicates,
        "probe_calibration_replicates_per_checkpoint": probe_replicates,
        "probe_precision_calibrated_fraction": _finite_or_none(
            precision_calibrated_fraction
        ),
        "response_probe_calibrated_fraction": _finite_or_none(
            precision_calibrated_fraction
        ),
        "response_branches_executed_fraction": _finite_or_none(
            response_branches_executed_fraction
        ),
        "outcome_neutral_response_execution": bool(
            checkpoint_records
            and all(record["outcome_neutral_response_execution"] for record in checkpoint_records)
        ),
        "inferential_fallback_fraction": _finite_or_none(float(np.mean([
            record["inferential_fallback_used"] for record in checkpoint_records
        ]))) if checkpoint_records else None,
        "inferential_scales_self_certified_fraction": _finite_or_none(
            float(np.mean([
                record["inferential_scales_self_certified"]
                for record in checkpoint_records
            ]))
        ) if checkpoint_records else None,
        "probe_scale_ladder_within_control_budget_fraction": _finite_or_none(
            float(np.mean([
                record["probe_scale_ladder_within_control_budget"]
                for record in checkpoint_records
            ]))
        ) if checkpoint_records else None,
        "probe_control_delta_clipped_to_inferential_budget_fraction": _finite_or_none(
            float(np.mean([
                record["probe_control_delta_clipped_to_inferential_budget"]
                for record in checkpoint_records
            ]))
        ) if checkpoint_records else None,
        "predicted_probe_target_ratio_supported_fraction": _finite_or_none(
            float(np.mean([
                record["predicted_probe_target_ratio_supported"]
                for record in checkpoint_records
            ]))
        ) if checkpoint_records else None,
        "baseline_center_law_reproducible_fraction": _finite_or_none(
            float(np.mean([
                record["baseline_center_law_reproducible"]
                for record in checkpoint_records
            ]))
        ) if checkpoint_records else None,
        "center_law_reproducible_fraction": _finite_or_none(
            float(np.mean([
                record["center_law_reproducible"]
                for record in checkpoint_records
            ]))
        ) if checkpoint_records else None,
        "fisher_probe_target_ladder": cfg["fisher_probe_target_ladder"],
        "probe_initial_relative_delta": float(
            cfg["probe_initial_relative_delta"]
        ),
        "probe_resolution_multiplier": cfg["probe_resolution_multiplier"],
        "maximum_baseline_center_kl_load": cfg[
            "max_baseline_center_kl_load"
        ],
        "maximum_center_reproducibility_kl_load": cfg[
            "max_center_reproducibility_kl_load"
        ],
        "selected_fisher_probe_target_delta_beta_range": (
            [
                float(np.min(selected_probe_targets)),
                float(np.max(selected_probe_targets)),
            ] if selected_probe_targets.size else None
        ),
        "maximum_sectional_fisher_reference_factor": float(
            cfg["max_sectional_fisher_reference_factor"]
        ),
        "maximum_center_fisher_reference_factor": float(
            cfg["max_sectional_fisher_reference_factor"]
        ),
        "canonical_center_information_ratio_range": (
            [float(np.min(canonical_center_ratios)),
             float(np.max(canonical_center_ratios))]
            if canonical_center_ratios.size else None
        ),
        "sectional_to_canonical_information_ratio_range": (
            [float(np.min(sectional_reference_ratios)),
             float(np.max(sectional_reference_ratios))]
            if sectional_reference_ratios.size else None
        ),
        "canonical_section_aligned_fraction": (
            float(np.mean([
                record["canonical_section_aligned"]
                for record in checkpoint_records
            ])) if checkpoint_records else None
        ),
        "canonical_center_information_aligned_fraction": (
            float(np.mean([
                record["canonical_center_information_aligned"]
                for record in checkpoint_records
            ])) if checkpoint_records else None
        ),
        "uncertainty_hierarchy": (
            "Independent unperturbed center branches define the checkpoint's time-local "
            "beta coordinate and quantify center-law reproducibility; contiguous "
            "pooled-spectrum blocks quantify finite-window beta uncertainty; independent "
            "calibration branches select one common response stencil or its fixed "
            "fallback without imposing a pilot scale floor; independent inferential "
            "replicates retain separate response intercepts and KL noise floors; "
            "leave-one-probe-out fits quantify "
            "within-checkpoint intervention uncertainty; independent checkpoints quantify "
            "across-checkpoint heterogeneity at each eta_g."
        ),
        "beta_estimator_scope": "pooled_inferential_center_laws",
        "median_baseline_beta_block_standard_error": _finite_or_none(
            float(np.median(baseline_beta_block_errors))
        ) if baseline_beta_block_errors.size else None,
        "median_operational_beta_standard_error": _finite_or_none(
            float(np.median(operational_beta_errors))
        ) if operational_beta_errors.size else None,
        "baseline_to_operational_kl_load_range": (
            [float(np.min(baseline_center_loads)),
             float(np.max(baseline_center_loads))]
            if baseline_center_loads.size else None
        ),
        "center_reproducibility_kl_load_range": (
            [float(np.min(center_reproducibility_loads)),
             float(np.max(center_reproducibility_loads))]
            if center_reproducibility_loads.size else None
        ),
        "native_maintenance_finite_range_diagnostic": {
            "num_checkpoints": int(native_loads.size),
            "median_load": _finite_or_none(float(np.median(native_loads)))
            if native_loads.size else None,
            "load_range": [float(np.min(native_loads)), float(np.max(native_loads))]
            if native_loads.size else None,
            "loglog_slope_vs_beta": _finite_or_none(
                native_load_finite_range_slope
            ),
            "interpretation": (
                "A finite approximately constant load is consistent with the "
                "balanced I*G^2 scaling over the observed beta range. It does "
                "not establish an asymptotic Theta(1) law."
            ),
        },
        "mean_checkpoint_beta_std_within_eta": _finite_or_none(float(np.mean([
            row["beta_hat_std"] for row in point_records
        ]))) if point_records else None,
        "same_control_beta_floor_range": (
            [
                float(min(r["same_control_beta_floor"] for r in checkpoint_records)),
                float(max(r["same_control_beta_floor"] for r in checkpoint_records)),
            ] if checkpoint_records else None
        ),
        "fisher_probe_target_delta_beta_range": (
            [
                float(min(
                    r["fisher_probe_target_delta_beta"] for r in checkpoint_records
                )),
                float(max(
                    r["fisher_probe_target_delta_beta"] for r in checkpoint_records
                )),
            ] if checkpoint_records else None
        ),
        "placement_target_delta_beta_range": (
            [
                float(min(
                    r["placement_target_delta_beta"] for r in checkpoint_records
                )),
                float(max(
                    r["placement_target_delta_beta"] for r in checkpoint_records
                )),
            ] if checkpoint_records else None
        ),
        "placement_target_is_fixed_across_checkpoints": bool(
            checkpoint_records
            and all(math.isclose(
                float(record["placement_target_delta_beta"]),
                float(cfg["placement_target_delta_beta"]),
                rel_tol=0.0,
                abs_tol=1e-12,
            ) for record in checkpoint_records)
        ),
        "fraction_fixed_placement_targets_resolved_against_native_floor": (
            float(np.mean([
                record["placement_target_resolved_against_native_floor"]
                for record in checkpoint_records
            ])) if checkpoint_records else None
        ),
        "fraction_placement_probes_executed": (
            float(np.mean([
                record["placement_probe_executed"]
                for record in checkpoint_records
            ])) if checkpoint_records else None
        ),
        "fraction_placement_targets_within_local_probe_budget": (
            float(np.mean([
                r["placement_target_within_local_probe_budget"]
                for r in checkpoint_records
            ])) if checkpoint_records else None
        ),
        "median_within_checkpoint_sectional_fisher_std": _finite_or_none(
            float(np.median(fisher_probe_stds))
        ) if fisher_probe_stds.size else None,
        "median_within_checkpoint_center_fisher_std": _finite_or_none(
            float(np.median(center_fisher_probe_stds))
        ) if center_fisher_probe_stds.size else None,
        "median_within_checkpoint_sectional_fisher_fold_range": _finite_or_none(
            float(np.median(fisher_fold_ranges))
        ) if fisher_fold_ranges.size else None,
        "branch_censoring_fraction": _finite_or_none(branch_censoring_fraction),
        "median_uncensored_branch_equilibration_steps": _finite_or_none(
            float(np.median(uncensored_equilibration_steps))
        ) if uncensored_equilibration_steps.size else None,
        "p90_uncensored_branch_equilibration_steps": _finite_or_none(
            float(np.quantile(uncensored_equilibration_steps, 0.90))
        ) if uncensored_equilibration_steps.size else None,
        "hierarchical_ci_identifiable": hierarchical_ci_identifiable,
        "hierarchical_ci_identifiable_by_estimand": (
            hierarchical_ci_identifiable_by_estimand
        ),
        "beta_hat_range": (
            [min(r["beta_hat"] for r in checkpoint_records),
             max(r["beta_hat"] for r in checkpoint_records)]
            if checkpoint_records else None
        ),
        "valid_beta_hat_range": (
            [float(np.min(inferential_beta)), float(np.max(inferential_beta))]
            if inferential_beta.size else None
        ),
        "valid_beta_hat_span": beta_span,
        "eta_beta_correlation_all_diagnostics": _finite_or_none(eta_beta_correlation_all),
        "eta_beta_correlation": _finite_or_none(eta_beta_correlation),
        "broadening_control_valid": broadening_control_valid,
        "actuator_calibration": actuator_calibration,
        "actuator_ready_for_full": bool(actuator_calibration["calibrated"]),
        "experiment_ready_for_full": experiment_ready_for_full,
        "p_raw_eta_directional_gain": _finite_or_none(estimates["p"]),
        "p_log_eta_directional_gain": _finite_or_none(estimates["p_log_eta"]),
        "q_maintenance_load": _finite_or_none(estimates["q"]),
        "center_fisher_slope": _finite_or_none(
            estimates["center_fisher_slope"]
        ),
        "sectional_fisher_slope_diagnostic": _finite_or_none(
            estimates["sectional_fisher_slope"]
        ),
        "gamma_center_tail": _finite_or_none(estimates["gamma_center"]),
        "gamma_canonical_section_paired_kl": _finite_or_none(
            estimates["gamma_sectional"]
        ),
        "gamma_sectional_paired_kl": _finite_or_none(
            estimates["gamma_sectional"]
        ),
        "gamma_direct_paired_kl": _finite_or_none(
            estimates["gamma_sectional"]
        ),
        "gamma_indirect_2p_minus_q": _finite_or_none(estimates["gamma_indirect"]),
        "gamma_status": gamma_status,
        **intervals,
        "decoupling_pattern_supported": decoupling_pattern_supported,
        "eta_g_route_pattern_supported": eta_g_route_pattern_supported,
        "claim_scope": "tested_eta_g_direction_and_declared_center_tail_section",
        "claim_status": (
            "decoupling_pattern_supported"
            if decoupling_pattern_supported
            else "decoupling_diagnostic_only"
        ),
        "maintenance_outcome": maintenance_outcome,
        "epsilon_kl": cfg["epsilon_kl"],
        "placement_target_delta_beta": cfg["placement_target_delta_beta"],
        "fisher_probe_target_delta_beta": cfg["fisher_probe_target_delta_beta"],
        "response_beta_floor_multiplier": cfg["response_beta_floor_multiplier"],
        "response_floor_quantile": cfg["response_floor_quantile"],
        "fisher_probe_scales": cfg["fisher_probe_scales"],
        "minimum_gain_fit_r_squared": cfg["min_gain_fit_r_squared"],
        "maximum_gain_fit_noise_fraction": cfg["max_gain_noise_fraction"],
        "gain_fit_r_squared_and_noise_floor_are_diagnostic_only": True,
        "minimum_fisher_probe_scales": cfg["min_fisher_probe_scales"],
        "minimum_fisher_fit_r_squared": cfg["min_fisher_fit_r_squared"],
        "maximum_fisher_fit_noise_fraction": cfg[
            "max_fisher_noise_fraction"
        ],
        "sectional_fisher_r_squared_and_noise_floor_are_diagnostic_only": True,
        "probe_relative_delta_bounds": [
            cfg["probe_min_relative_delta"], cfg["probe_max_relative_delta"]
        ],
        "max_probe_linearity_error": cfg["max_probe_linearity_error"],
        "max_fisher_quadraticity_error": cfg["max_fisher_quadraticity_error"],
        "primary_secondary_quadraticity_is_diagnostic_only": True,
        "max_directional_gain_probe_fold_range": cfg[
            "max_directional_gain_probe_fold_range"
        ],
        "max_fisher_probe_fold_range": cfg["max_fisher_probe_fold_range"],
        "minimum_branch_stationary_fraction": cfg["min_branch_stationary_fraction"],
        "maintenance_control_std": cfg["maintenance_control_std"],
        "finite_support_note": (
            "The primary asymptotic gamma is fitted from center-tail Fisher checkpoints "
            "passing the exact truncation-loss gate. The eta_g sectional paired-KL trend "
            "is reported separately and requires canonical-section alignment only for its "
            "own diagnostic exponent."
        ),
        "validity_gate": (
            "Baseline task, rank, active-population, support, bounded-Lambda, and "
            "native full-spectrum stationarity guards are shared. Directional gain, "
            "center-tail Fisher, sectional Fisher, fixed-target placement, and maintenance have "
            "separate branch and estimator gates. Independent pilot outcomes choose "
            "a registered scale or its fixed fallback but never decide checkpoint "
            "execution or inclusion. Center-coordinate "
            "uncertainty is propagated hierarchically. Pooled fit R-squared and noise-floor "
            "ratios are diagnostics; signed-gain relative RMSE and sectional-KL relative "
            "quadratic RMSE are the binding local-model checks. "
            "Placement uses one profile-level delta-beta at every checkpoint and is "
            "left unresolved, never enlarged, when it falls below the native floor."
        ),
        "stationarity_binding_contract": (
            "The calibrated native full-spectrum between-window versus within-window "
            "KS fluctuation null is binding. Beta and spectral-summary trend fits are "
            "descriptive diagnostics and do not independently invalidate a checkpoint."
        ),
        "window_estimator": (
            "The operating beta is fitted from the pooled unperturbed center laws used "
            "by the interventions; the earlier baseline beta is retained only as a "
            "late-training aging diagnostic. Contiguous pooled-spectrum blocks provide "
            "finite-window uncertainty. Placement, "
            "sectional Fisher, and controlled maintenance compare pooled stationary "
            "laws. Native maintenance retains fixed-block same-control fluctuations."
        ),
    }
    write_json(output_dir / "summary.json", summary)
    return {
        "num_eta_points": len(point_records),
        "num_operational_checkpoints": len(checkpoint_records),
        "num_valid_points": estimates["n_valid"],
        "actuator_ready_for_full": bool(actuator_calibration["calibrated"]),
        "experiment_ready_for_full": experiment_ready_for_full,
        "claim_status": summary["claim_status"],
        "maintenance_outcome": maintenance_outcome,
    }
