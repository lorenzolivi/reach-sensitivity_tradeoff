"""Baseline-only stationarity and finite-width calibration for Experiment 1.

This stage deliberately runs before the expensive response stencils. It does not
assume stationarity during transient optimization. After a prescribed warm-up, it
asks whether the late-training online broadening dynamics admit a statistically
resolvable stationary spectral law over a ladder of hidden widths and interior
control values. Only a successful calibration may supply the control interval used
by Experiment 1.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from rstlib.experiments.decoupling_rnn import (
    STATIONARITY_CALIBRATION_PROTOCOL_VERSION,
    _beta_from_pooled_spectrum,
    _clone_state,
    _decoupling_cfg,
    _make_actuator,
    _pool_tau_snapshots,
    _representation_rank,
    _select_device,
    _spectral_window_diagnostics,
    _stationarity_diagnostics,
    _torch,
    _train_baseline,
    _train_branch_window,
)
from rstlib.experiments.emergent import _estimate_model_beta
from rstlib.core.forced_spectrum import beta_estimator
from rstlib.core.io_utils import save_arrays, write_csv, write_json
from rstlib.core.measurement import (
    empirical_ks_distance as _empirical_ks_distance,
    native_fluctuation_stationarity,
)
from rstlib.core.mesoscopic_diagnostics import actuator_stationary_law_diagnostics
from rstlib.core.mesoscopic_diagnostics import (
    actuator_fisher_instrument_calibration,
    actuator_finite_beta_calibration_curve,
    actuator_reference_beta_estimate,
    apply_beta_calibration,
)


CALIBRATION_PROTOCOL_VERSION = STATIONARITY_CALIBRATION_PROTOCOL_VERSION


def _number_list(value, cast):
    if isinstance(value, str):
        values = [item.strip() for item in value.split(",") if item.strip()]
    elif np.isscalar(value):
        values = [value]
    else:
        values = list(value)
    return [cast(item) for item in values]


def _stationarity_cfg(config: dict) -> dict:
    base = _decoupling_cfg(config)
    section = dict(config.get("stationarity", {}))
    defaults = {
        "calibration_protocol_version": CALIBRATION_PROTOCOL_VERSION,
        "purpose": "response_gate",
        "hidden_sizes": [256, 384],
        "eta_values": [
            1.259921049894874e-3,
            1.4983070768766815e-3,
            1.781797436280679e-3,
            2.1189261887185906e-3,
            2.519842099789748e-3,
        ],
        "replicas": 6,
        "warmup_steps": 3600,
        "window_steps": 600,
        "num_windows": 6,
        "assessment_windows": 3,
        "bootstrap": 200,
        "ci": 0.90,
        "min_stationary_replica_fraction": 2.0 / 3.0,
        "min_resolved_replica_fraction": 2.0 / 3.0,
        "beta_resolution_floor": 0.05,
        "max_beta_ci_relative_width": 0.75,
        "max_width_beta_relative_difference": 0.25,
        "min_recommended_points": 3,
        "frozen_ablation_replicas": 2,
        "frozen_ablation_burnin_steps": 6000,
        "frozen_ablation_steps": 2400,
        "frozen_ablation_snapshots": 12,
        "frozen_reference_blocks": 3,
        "beta_calibration_replicates": 256,
        "require_fisher_instrument_calibration": True,
        "fisher_instrument_replicates": 4,
        "fisher_instrument_relative_delta": 0.05,
        "fisher_instrument_scales": list(base["fisher_probe_scales"]),
        "fisher_instrument_min_r_squared": float(
            base["min_fisher_fit_r_squared"]
        ),
        "fisher_instrument_max_relative_rmse": 0.35,
        "fisher_instrument_max_noise_fraction": float(
            base["max_fisher_noise_fraction"]
        ),
        "fisher_instrument_max_fold_range": float(
            base["max_fisher_probe_fold_range"]
        ),
        "fisher_instrument_max_reference_factor": 3.0,
        "fisher_instrument_min_qualified_fraction": 0.75,
        "fisher_instrument_max_log_slope_error": 0.25,
        "min_frozen_ablation_stationary_fraction": 2.0 / 3.0,
        "max_frozen_actuator_ks": 0.15,
        "min_frozen_reference_fraction": 2.0 / 3.0,
        "max_boundary_hit_fraction": float(base["max_boundary_hit_fraction"]),
        "min_support_fraction": float(base["min_support_fraction"]),
        "device": base["device"],
        "num_threads": base["num_threads"],
        "seed": base["seed"],
    }
    defaults.update(section)
    if int(defaults["calibration_protocol_version"]) != CALIBRATION_PROTOCOL_VERSION:
        raise ValueError(
            "stationarity.calibration_protocol_version is implementation-owned"
        )
    defaults["purpose"] = str(defaults["purpose"]).strip().lower()
    if defaults["purpose"] not in {"response_gate", "rank_transition"}:
        raise ValueError(
            "stationarity.purpose must be 'response_gate' or 'rank_transition'"
        )
    defaults["hidden_sizes"] = sorted(set(_number_list(defaults["hidden_sizes"], int)))
    defaults["eta_values"] = sorted(set(_number_list(defaults["eta_values"], float)))
    defaults["fisher_instrument_scales"] = sorted(set(_number_list(
        defaults["fisher_instrument_scales"], float
    )))
    if not defaults["hidden_sizes"] or min(defaults["hidden_sizes"]) < 8:
        raise ValueError("stationarity.hidden_sizes must contain widths >= 8")
    if len(defaults["eta_values"]) < 2 or min(defaults["eta_values"]) <= 0.0:
        raise ValueError("stationarity.eta_values must contain at least two positive values")
    if int(defaults["replicas"]) < 2:
        raise ValueError("stationarity.replicas must be at least two")
    if int(defaults["num_windows"]) < 3:
        raise ValueError("stationarity.num_windows must be at least three")
    if not 3 <= int(defaults["assessment_windows"]) <= int(defaults["num_windows"]):
        raise ValueError("assessment_windows must lie between three and num_windows")
    assessment_updates = (
        int(defaults["assessment_windows"]) * int(defaults["window_steps"])
    )
    if (
        defaults["purpose"] == "response_gate"
        and assessment_updates != int(base["response_max_steps"])
    ):
        raise ValueError(
            "the stationarity assessment interval must equal the maximum "
            "post-checkpoint response lifetime"
        )
    if int(defaults["window_steps"]) < int(base["measurement_snapshots"]):
        raise ValueError("window_steps must accommodate all measurement snapshots")
    if int(defaults["bootstrap"]) < 20:
        raise ValueError("stationarity.bootstrap must be at least 20")
    if (
        len(defaults["fisher_instrument_scales"]) < 3
        or min(defaults["fisher_instrument_scales"]) <= 0.0
    ):
        raise ValueError(
            "stationarity.fisher_instrument_scales needs at least three positive values"
        )
    if int(defaults["fisher_instrument_replicates"]) < 2:
        raise ValueError("fisher_instrument_replicates must be at least two")
    if float(defaults["fisher_instrument_max_log_slope_error"]) <= 0.0:
        raise ValueError("fisher_instrument_max_log_slope_error must be positive")
    minimum_frozen = 0 if defaults["purpose"] == "rank_transition" else 1
    if not minimum_frozen <= int(defaults["frozen_ablation_replicas"]) <= int(
        defaults["replicas"]
    ):
        raise ValueError(
            "frozen_ablation_replicas must lie between "
            f"{minimum_frozen} and replicas"
        )
    if int(defaults["frozen_ablation_burnin_steps"]) <= 0:
        raise ValueError("frozen_ablation_burnin_steps must be positive")
    if int(defaults["frozen_ablation_steps"]) <= 0:
        raise ValueError("frozen_ablation_steps must be positive")
    if int(defaults["frozen_ablation_snapshots"]) < 3:
        raise ValueError("frozen_ablation_snapshots must be at least three")
    if not 2 <= int(defaults["frozen_reference_blocks"]) <= int(
        defaults["frozen_ablation_snapshots"]
    ):
        raise ValueError(
            "frozen_reference_blocks must lie between two and the snapshot count"
        )
    if int(defaults["beta_calibration_replicates"]) < 16:
        raise ValueError("beta_calibration_replicates must be at least 16")
    if not 0.0 < float(defaults["min_frozen_ablation_stationary_fraction"]) <= 1.0:
        raise ValueError(
            "min_frozen_ablation_stationary_fraction must lie in (0,1]"
        )
    if not 0.0 < float(defaults["max_frozen_actuator_ks"]) < 1.0:
        raise ValueError("max_frozen_actuator_ks must lie in (0,1)")
    if not 0.0 < float(defaults["min_frozen_reference_fraction"]) <= 1.0:
        raise ValueError("min_frozen_reference_fraction must lie in (0,1]")
    return {**base, **defaults}


def _integrated_autocorrelation_time(values: np.ndarray) -> float:
    """Initial-positive-sequence estimate in observation-interval units."""
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 4:
        return float("nan")
    x = x - float(np.mean(x))
    variance = float(np.dot(x, x) / x.size)
    if variance <= 0.0:
        return 1.0
    total = 0.0
    for lag in range(1, x.size):
        correlation = float(np.dot(x[:-lag], x[lag:]) / (x.size - lag) / variance)
        if correlation <= 0.0:
            break
        total += correlation
    return float(max(1.0, 1.0 + 2.0 * total))


def _native_fluctuation_stationarity(
    window_snapshots: list[list[np.ndarray]], cfg: dict
) -> dict:
    return native_fluctuation_stationarity(
        window_snapshots,
        measurement_blocks=int(cfg["measurement_blocks"]),
        native_multiplier=float(cfg["spectral_native_multiplier"]),
    )


def _reference_law_block_diagnostics(
    zeta_snapshots: list[np.ndarray], cfg: dict, eta_g: float
) -> dict:
    """Check optimizer-off temporal blocks against the known actuator law."""
    arrays = [
        np.asarray(values, dtype=float)
        for values in zeta_snapshots
        if np.asarray(values).size >= 2
    ]
    blocks = [
        block for block in np.array_split(
            np.arange(len(arrays)), int(cfg["frozen_reference_blocks"])
        )
        if block.size
    ]
    distances = []
    for block in blocks:
        pooled = np.concatenate([arrays[int(index)] for index in block])
        diagnostic = actuator_stationary_law_diagnostics(
            pooled,
            kappa=float(cfg["kappa_act"]),
            eta_g=float(eta_g),
            zeta_star=float(cfg["zeta_star_act"]),
            width=float(cfg["drift_width_act"]),
            zeta_min=-math.log(float(cfg["tau_max"])),
            zeta_max=-math.log(float(cfg["tau_min"])),
        )
        distances.append(float(diagnostic["actuator_reference_ks"]))
    finite = np.asarray(distances, dtype=float)
    finite = finite[np.isfinite(finite)]
    maximum = float(np.max(finite)) if finite.size else float("nan")
    return {
        "reference_law_stationary": bool(
            finite.size == len(blocks)
            and finite.size >= 2
            and maximum <= float(cfg["max_frozen_actuator_ks"])
        ),
        "reference_block_ks_mean": float(np.mean(finite))
        if finite.size else float("nan"),
        "reference_block_ks_max": maximum,
        "reference_block_count": int(finite.size),
    }


def _bootstrap_beta(
    snapshots: list[np.ndarray], cfg: dict, seed: int
) -> tuple[float, float, float]:
    """Snapshot-block and within-snapshot bootstrap for finite-width beta error."""
    arrays = [
        np.asarray(values, dtype=float)
        for values in snapshots
        if np.asarray(values).size >= 2
    ]
    if len(arrays) < 2:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(int(seed))
    estimates = []
    for _ in range(int(cfg["bootstrap"])):
        selected = rng.integers(0, len(arrays), size=len(arrays))
        samples = []
        for index in selected:
            values = arrays[int(index)]
            samples.append(values[rng.integers(0, values.size, size=values.size)])
        pooled = np.concatenate(samples)
        try:
            estimate = beta_estimator(
                pooled.tolist(),
                tail_fraction=float(cfg["tail_fraction"]),
                method=str(cfg["beta_estimator"]),
                tau_min=float(cfg["tau_min"]),
                tau_max=float(cfg["tau_max"]),
            )
        except (ValueError, FloatingPointError):
            continue
        if np.isfinite(estimate):
            estimates.append(float(estimate))
    if len(estimates) < max(10, int(0.5 * int(cfg["bootstrap"]))):
        return float("nan"), float("nan"), float("nan")
    alpha = (1.0 - float(cfg["ci"])) / 2.0
    values = np.asarray(estimates, dtype=float)
    return (
        float(np.median(values)),
        float(np.quantile(values, alpha)),
        float(np.quantile(values, 1.0 - alpha)),
    )


def _longest_contiguous(indices: list[int]) -> list[int]:
    if not indices:
        return []
    best, current = [indices[0]], [indices[0]]
    for index in indices[1:]:
        if index == current[-1] + 1:
            current.append(index)
        else:
            if len(current) > len(best):
                best = current
            current = [index]
    if len(current) > len(best):
        best = current
    return best


def _finite_extreme(values, reducer) -> float:
    finite = np.asarray(list(values), dtype=float)
    finite = finite[np.isfinite(finite)]
    return float(reducer(finite)) if finite.size else float("nan")


def _window_record(window: dict, *, width: int, eta_index: int, eta: float,
                   replica: int, seed: int, window_index: int,
                   cumulative_steps: int) -> dict:
    return {
        "hidden_size": int(width),
        "eta_index": int(eta_index),
        "eta_g": float(eta),
        "replica": int(replica),
        "seed": int(seed),
        "window_index": int(window_index),
        "cumulative_steps": int(cumulative_steps),
        "beta_hat": float(window["beta_hat"]),
        "beta_hat_final": float(window["beta_hat_final"]),
        "beta_measurement_std": float(window["beta_measurement_std"]),
        "beta_stationary": int(window["beta_stationary"]),
        "beta_stationarity_rel_drift": float(window["beta_stationarity_rel_drift"]),
        "beta_stationarity_trend_t": float(window["beta_stationarity_trend_t"]),
        "spectral_stationary": int(window["spectral_stationary"]),
        "spectral_stationarity_rel_drift": float(
            window["spectral_stationarity_rel_drift"]
        ),
        "spectral_stationarity_trend_t": float(
            window["spectral_stationarity_trend_t"]
        ),
        "measurement_snapshot_count": int(window["measurement_snapshot_count"]),
        "support_fraction": float(window["support_fraction"]),
        "boundary_hit_fraction": float(window["boundary_hit_fraction"]),
        "lambda_ratio": float(window["lambda_ratio"]),
        "lambda_ratio_raw": float(window.get(
            "lambda_ratio_raw", window["lambda_ratio"]
        )),
        "lambda_projected_min": float(window.get(
            "lambda_projected_min", float("nan")
        )),
        "lambda_projected_median": float(window.get(
            "lambda_projected_median", float("nan")
        )),
        "lambda_projected_max": float(window.get(
            "lambda_projected_max", float("nan")
        )),
        "projected_gradient_rms_min": float(window.get(
            "projected_gradient_rms_min", float("nan")
        )),
        "projected_gradient_rms_median": float(window.get(
            "projected_gradient_rms_median", float("nan")
        )),
        "projected_gradient_rms_max": float(window.get(
            "projected_gradient_rms_max", float("nan")
        )),
        "active_activity_threshold": float(window.get(
            "active_activity_threshold", float("nan")
        )),
        "frozen_fraction": float(window["frozen_fraction"]),
        "active_units": int(len(window.get("active_unit_indices", []))),
        "active_mask_mismatch_fraction": float(window.get(
            "active_mask_mismatch_fraction", float("nan")
        )),
        "final_loss": float(window["base_final_loss"]),
        "empirical_closure_beta": float(window.get(
            "empirical_closure_beta", float("nan")
        )),
        "empirical_closure_residual_at_beta": float(window.get(
            "empirical_closure_residual_at_beta", float("nan")
        )),
        "residual_increment_count": int(window.get("residual_increment_count", 0)),
        "residual_increment_std": float(window.get(
            "residual_increment_std", float("nan")
        )),
        "residual_increment_excess_kurtosis": float(window.get(
            "residual_increment_excess_kurtosis", float("nan")
        )),
        "residual_increment_q99_abs_over_std": float(window.get(
            "residual_increment_q99_abs_over_std", float("nan")
        )),
        "mean_abs_drift_increment": float(window.get(
            "mean_abs_drift_increment", float("nan")
        )),
        "rms_diffusion_increment": float(window.get(
            "rms_diffusion_increment", float("nan")
        )),
        "mean_abs_optimizer_increment": float(window.get(
            "mean_abs_optimizer_increment", float("nan")
        )),
    }


def _trajectory_summary(windows: list[dict], cfg: dict, *, width: int,
                        eta_index: int, eta: float, replica: int, seed: int,
                        effective_rank: float) -> dict:
    assessment = windows[-int(cfg["assessment_windows"]):]
    beta_means = np.asarray([item["beta_hat"] for item in assessment], dtype=float)
    beta_samples = np.concatenate([
        np.asarray(item["beta_measurement_samples"], dtype=float)
        for item in assessment
    ])
    tau_snapshots = [
        np.asarray(snapshot, dtype=float)
        for item in assessment
        for snapshot in item["tau_measurement_samples"]
    ]
    internal = np.asarray([
        bool(item["beta_stationary"] and item["spectral_stationary"])
        for item in assessment
    ], dtype=float)
    beta_across = _stationarity_diagnostics(
        beta_means,
        float(cfg["stationary_rel_tol"]),
        float(cfg["stationary_trend_t_max"]),
    )
    spectral_across = _spectral_window_diagnostics(
        [np.asarray(item["tau_gelr"], dtype=float) for item in assessment], cfg
    )
    native_stationarity = _native_fluctuation_stationarity(
        [list(item["tau_measurement_samples"]) for item in assessment], cfg
    )
    beta_median, beta_low, beta_high = _bootstrap_beta(
        tau_snapshots, cfg, seed + 900_001
    )
    beta_center = _beta_from_pooled_spectrum(
        _pool_tau_snapshots(tau_snapshots), cfg
    )
    if not np.isfinite(beta_center):
        beta_center = float(np.mean(beta_means))
    ci_width = beta_high - beta_low
    ci_relative_width = ci_width / max(abs(beta_center), float(cfg["beta_resolution_floor"]))
    floor_fraction = float(np.mean(beta_samples <= 1e-10))
    resolved = bool(
        np.isfinite(beta_low)
        and beta_low > float(cfg["beta_resolution_floor"])
        and ci_relative_width <= float(cfg["max_beta_ci_relative_width"])
        and floor_fraction == 0.0
    )
    in_broad_side = bool(resolved and 0.0 < beta_center < 1.0)
    stationary = bool(native_stationarity["stationary"])
    interval_updates = float(cfg["window_steps"]) / float(cfg["measurement_snapshots"])
    mixing_observations = _integrated_autocorrelation_time(beta_samples)
    return {
        "hidden_size": int(width),
        "eta_index": int(eta_index),
        "eta_g": float(eta),
        "replica": int(replica),
        "seed": int(seed),
        "beta_hat": beta_center,
        "beta_bootstrap_median": beta_median,
        "beta_ci_low": beta_low,
        "beta_ci_high": beta_high,
        "beta_ci_relative_width": float(ci_relative_width),
        "beta_floor_fraction": floor_fraction,
        "resolved_beta": int(resolved),
        "in_broad_side": int(in_broad_side),
        "stationary": int(stationary),
        "stationarity_null": "native_fluctuation_null",
        "native_fluctuation_stationary": int(native_stationarity["stationary"]),
        "native_within_ks_median": float(
            native_stationarity["native_within_ks_median"]
        ),
        "between_window_ks_max": float(
            native_stationarity["between_window_ks_max"]
        ),
        "native_stationarity_threshold": float(native_stationarity["threshold"]),
        "between_to_within_ks_ratio": float(
            native_stationarity["between_to_within_ratio"]
        ),
        "native_distance_count": int(native_stationarity["num_native_distances"]),
        "between_distance_count": int(native_stationarity["num_between_distances"]),
        # The former trend gates remain descriptive diagnostics. Their nominal
        # t-threshold is not calibrated for autocorrelated broad spectra.
        "internal_stationary_window_fraction": float(np.mean(internal)),
        "beta_across_windows_stationary": int(beta_across["stationary"]),
        "beta_across_windows_rel_drift": float(beta_across["relative_fitted_drift"]),
        "beta_across_windows_trend_t": float(beta_across["trend_t"]),
        "spectral_across_windows_stationary": int(spectral_across["stationary"]),
        "spectral_across_windows_rel_drift": float(
            spectral_across["max_relative_fitted_drift"]
        ),
        "spectral_across_windows_trend_t": float(spectral_across["max_trend_t"]),
        "beta_mixing_observations": mixing_observations,
        "beta_mixing_updates": float(mixing_observations * interval_updates),
        "support_fraction": float(min(item["support_fraction"] for item in assessment)),
        "boundary_hit_fraction": float(max(
            item["boundary_hit_fraction"] for item in assessment
        )),
        "lambda_ratio": float(max(item["lambda_ratio"] for item in assessment)),
        "lambda_ratio_raw": float(max(
            item.get("lambda_ratio_raw", item["lambda_ratio"])
            for item in assessment
        )),
        "minimum_lambda_projected": _finite_extreme([
            item.get("lambda_projected_min", float("nan"))
            for item in assessment
        ], np.min),
        "maximum_lambda_projected": _finite_extreme([
            item.get("lambda_projected_max", float("nan"))
            for item in assessment
        ], np.max),
        "minimum_projected_gradient_rms": _finite_extreme([
            item.get("projected_gradient_rms_min", float("nan"))
            for item in assessment
        ], np.min),
        "maximum_projected_gradient_rms": _finite_extreme([
            item.get("projected_gradient_rms_max", float("nan"))
            for item in assessment
        ], np.max),
        "frozen_fraction": float(max(item["frozen_fraction"] for item in assessment)),
        "minimum_active_units": int(min(
            len(item.get("active_unit_indices", [])) for item in assessment
        )),
        "maximum_active_mask_mismatch_fraction": float(max(
            item.get("active_mask_mismatch_fraction", 0.0)
            for item in assessment
        )),
        "final_loss": float(assessment[-1]["base_final_loss"]),
        "effective_rank": float(effective_rank),
        "assessment_windows": int(len(assessment)),
        "assessment_snapshots": int(len(tau_snapshots)),
        "empirical_closure_beta": float(assessment[-1].get(
            "empirical_closure_beta", float("nan")
        )),
        "empirical_closure_residual_at_beta": float(assessment[-1].get(
            "empirical_closure_residual_at_beta", float("nan")
        )),
        "residual_increment_count": int(assessment[-1].get(
            "residual_increment_count", 0
        )),
        "residual_increment_std": float(assessment[-1].get(
            "residual_increment_std", float("nan")
        )),
        "residual_increment_excess_kurtosis": float(assessment[-1].get(
            "residual_increment_excess_kurtosis", float("nan")
        )),
        "residual_increment_q99_abs_over_std": float(assessment[-1].get(
            "residual_increment_q99_abs_over_std", float("nan")
        )),
        "mean_abs_drift_increment": float(assessment[-1].get(
            "mean_abs_drift_increment", float("nan")
        )),
        "rms_diffusion_increment": float(assessment[-1].get(
            "rms_diffusion_increment", float("nan")
        )),
        "mean_abs_optimizer_increment": float(assessment[-1].get(
            "mean_abs_optimizer_increment", float("nan")
        )),
    }


def _aggregate_points(trajectories: list[dict], cfg: dict) -> list[dict]:
    rows = []
    for width in cfg["hidden_sizes"]:
        for eta_index, eta in enumerate(cfg["eta_values"]):
            group = [
                row for row in trajectories
                if row["hidden_size"] == width and row["eta_index"] == eta_index
            ]
            stationary_fraction = float(np.mean([row["stationary"] for row in group]))
            resolved_fraction = float(np.mean([row["resolved_beta"] for row in group]))
            broad_side_fraction = float(np.mean([
                row["in_broad_side"] for row in group
            ]))
            loss_valid_fraction = float(np.mean([
                row["final_loss"] <= float(cfg["max_base_loss"])
                for row in group
            ]))
            rank_valid_fraction = float(np.mean([
                row["effective_rank"] >= float(cfg["min_effective_rank"])
                for row in group
            ]))
            lambda_valid_fraction = float(np.mean([
                row["lambda_ratio"] <= float(cfg["max_lambda_ratio"])
                for row in group
            ]))
            active_valid_fraction = float(np.mean([
                row["frozen_fraction"] <= float(cfg["max_frozen_fraction"])
                for row in group
            ]))
            task_valid_fraction = float(np.mean([
                bool(
                    row["final_loss"] <= float(cfg["max_base_loss"])
                    and row["effective_rank"] >= float(cfg["min_effective_rank"])
                    and row["lambda_ratio"] <= float(cfg["max_lambda_ratio"])
                    and row["frozen_fraction"] <= float(cfg["max_frozen_fraction"])
                )
                for row in group
            ]))
            joint_fraction = float(np.mean([
                bool(
                    row["stationary"]
                    and row["resolved_beta"]
                    and row["in_broad_side"]
                    and row["final_loss"] <= float(cfg["max_base_loss"])
                    and row["effective_rank"] >= float(cfg["min_effective_rank"])
                    and row["lambda_ratio"] <= float(cfg["max_lambda_ratio"])
                    and row["frozen_fraction"] <= float(cfg["max_frozen_fraction"])
                )
                for row in group
            ]))
            joint_threshold = max(
                float(cfg["min_stationary_replica_fraction"]),
                float(cfg["min_resolved_replica_fraction"]),
                float(cfg["min_broad_side_replica_fraction"]),
            )
            beta_values = np.asarray([row["beta_hat"] for row in group], dtype=float)
            boundary = float(max(row["boundary_hit_fraction"] for row in group))
            support = float(min(row["support_fraction"] for row in group))
            spectral_instrument_qualified = bool(
                stationary_fraction >= float(cfg["min_stationary_replica_fraction"])
                and resolved_fraction >= float(cfg["min_resolved_replica_fraction"])
                and boundary <= float(cfg["max_boundary_hit_fraction"])
                and support >= float(cfg["min_support_fraction"])
            )
            instrument_qualified = bool(
                spectral_instrument_qualified
                and task_valid_fraction >= float(cfg["min_stationary_replica_fraction"])
            )
            broad_side_qualified = bool(
                broad_side_fraction
                >= float(cfg["min_broad_side_replica_fraction"])
            )
            joint_qualified = bool(joint_fraction >= joint_threshold)
            spectral_qualified = bool(
                spectral_instrument_qualified and broad_side_qualified
            )
            qualified = bool(
                instrument_qualified
                and broad_side_qualified
                and joint_qualified
            )
            rows.append({
                "hidden_size": int(width),
                "eta_index": int(eta_index),
                "eta_g": float(eta),
                "beta_hat_mean": float(np.mean(beta_values)),
                "beta_hat_std": float(np.std(beta_values, ddof=1))
                if beta_values.size >= 2 else float("nan"),
                "stationary_replica_fraction": stationary_fraction,
                "resolved_replica_fraction": resolved_fraction,
                "broad_side_replica_fraction": broad_side_fraction,
                "joint_valid_replica_fraction": joint_fraction,
                "task_valid_replica_fraction": task_valid_fraction,
                "loss_valid_replica_fraction": loss_valid_fraction,
                "rank_valid_replica_fraction": rank_valid_fraction,
                "lambda_valid_replica_fraction": lambda_valid_fraction,
                "active_valid_replica_fraction": active_valid_fraction,
                "median_beta_ci_relative_width": float(np.nanmedian([
                    row["beta_ci_relative_width"] for row in group
                ])),
                "median_beta_mixing_updates": float(np.nanmedian([
                    row["beta_mixing_updates"] for row in group
                ])),
                "max_boundary_hit_fraction": boundary,
                "min_support_fraction": support,
                "min_effective_rank": float(min(row["effective_rank"] for row in group)),
                "max_final_loss": float(max(row["final_loss"] for row in group)),
                "max_lambda_ratio": float(max(row["lambda_ratio"] for row in group)),
                "max_lambda_ratio_raw": float(max(
                    row.get("lambda_ratio_raw", row["lambda_ratio"])
                    for row in group
                )),
                "min_lambda_projected": _finite_extreme([
                    row.get("minimum_lambda_projected", float("nan"))
                    for row in group
                ], np.min),
                "max_lambda_projected": _finite_extreme([
                    row.get("maximum_lambda_projected", float("nan"))
                    for row in group
                ], np.max),
                "min_projected_gradient_rms": _finite_extreme([
                    row.get("minimum_projected_gradient_rms", float("nan"))
                    for row in group
                ], np.min),
                "max_projected_gradient_rms": _finite_extreme([
                    row.get("maximum_projected_gradient_rms", float("nan"))
                    for row in group
                ], np.max),
                "max_frozen_fraction": float(max(row["frozen_fraction"] for row in group)),
                "min_active_units": int(min(
                    row.get("minimum_active_units", 0) for row in group
                )),
                "max_active_mask_mismatch_fraction": float(max(
                    row.get("maximum_active_mask_mismatch_fraction", 0.0)
                    for row in group
                )),
                "spectral_instrument_qualified": int(
                    spectral_instrument_qualified
                ),
                "instrument_qualified": int(instrument_qualified),
                "spectral_qualified": int(spectral_qualified),
                "broad_side_qualified": int(broad_side_qualified),
                "joint_qualified": int(joint_qualified),
                "joint_replica_fraction_threshold": float(joint_threshold),
                "qualified": int(qualified),
                "num_replicas": int(len(group)),
                "empirical_closure_beta_mean": float(np.nanmean([
                    row["empirical_closure_beta"] for row in group
                ])),
                "empirical_closure_beta_std": float(np.nanstd([
                    row["empirical_closure_beta"] for row in group
                ], ddof=1)) if len(group) >= 2 else float("nan"),
                "median_trained_minus_empirical_closure_beta": float(np.nanmedian([
                    row["beta_hat"] - row["empirical_closure_beta"]
                    for row in group
                ])),
                "actuator_far_tail_beta": float(cfg["kappa_act"]) / float(eta),
                "trained_minus_actuator_far_tail_beta_mean": float(
                    np.mean(beta_values) - float(cfg["kappa_act"]) / float(eta)
                ),
                "trained_to_actuator_far_tail_beta_ratio_mean": float(
                    np.mean(beta_values) / (float(cfg["kappa_act"]) / float(eta))
                ),
                "median_residual_increment_excess_kurtosis": float(np.nanmedian([
                    row["residual_increment_excess_kurtosis"] for row in group
                ])),
            })
    return rows


def _relative_beta_difference(first: dict, second: dict, cfg: dict) -> float:
    return float(
        abs(first["beta_hat_mean"] - second["beta_hat_mean"])
        / max(
            abs(first["beta_hat_mean"]),
            abs(second["beta_hat_mean"]),
            float(cfg["beta_resolution_floor"]),
        )
    )


def _diagnostic_response_selection(
    points: list[dict], cfg: dict
) -> dict:
    """Find a pipeline-only interval without weakening the inferential gate.

    Candidate checkpoints must satisfy the complete point-level qualification.
    An adjacent width must independently confirm stationarity, resolution,
    support, broad-side membership, and the numerical beta coordinate. The
    adjacent width need not pass the task/rank guard because this contract is
    used only to exercise response-estimator plumbing, never for inference.
    """
    widths = list(cfg["hidden_sizes"])
    etas = list(cfg["eta_values"])
    minimum = int(cfg["min_recommended_points"])
    attempted = []
    if len(widths) < 2:
        return {
            "ready": False,
            "status": "diagnostic_requires_adjacent_width",
            "hidden_size": None,
            "knob_min": None,
            "knob_max": None,
            "num_points": 0,
            "control_values": [],
            "width_comparisons": attempted,
        }

    for candidate_width in sorted(widths, reverse=True):
        candidate_rows = sorted(
            [row for row in points if row["hidden_size"] == candidate_width],
            key=lambda row: row["eta_index"],
        )
        run = _longest_contiguous([
            row["eta_index"] for row in candidate_rows if row["qualified"]
        ])
        if len(run) < minimum:
            continue

        width_index = widths.index(candidate_width)
        if width_index + 1 < len(widths):
            comparison_width = widths[width_index + 1]
            comparison_role = "larger"
        else:
            comparison_width = widths[width_index - 1]
            comparison_role = "smaller"

        comparisons = []
        for eta_index in run:
            candidate = next(
                row for row in candidate_rows if row["eta_index"] == eta_index
            )
            adjacent = next(
                row for row in points
                if row["hidden_size"] == comparison_width
                and row["eta_index"] == eta_index
            )
            relative = _relative_beta_difference(candidate, adjacent, cfg)
            beta_compatible = bool(
                relative <= float(cfg["max_width_beta_relative_difference"])
            )
            adjacent_spectral = bool(adjacent.get(
                "spectral_qualified",
                adjacent.get("instrument_qualified", adjacent["qualified"]),
            ))
            comparisons.append({
                "eta_index": int(eta_index),
                "eta_g": float(etas[eta_index]),
                "candidate_hidden_size": int(candidate_width),
                "comparison_hidden_size": int(comparison_width),
                "comparison_width_role": comparison_role,
                "relative_beta_difference": relative,
                "beta_mean_compatible": beta_compatible,
                "comparison_spectral_qualified": adjacent_spectral,
                "candidate_rank_valid_replica_fraction": candidate.get(
                    "rank_valid_replica_fraction"
                ),
                "comparison_rank_valid_replica_fraction": adjacent.get(
                    "rank_valid_replica_fraction"
                ),
                "diagnostic_width_confirmed": bool(
                    beta_compatible and adjacent_spectral
                ),
            })
        attempted.extend(comparisons)
        if comparisons and all(
            row["diagnostic_width_confirmed"] for row in comparisons
        ):
            return {
                "ready": True,
                "status": "ready_for_pipeline_diagnostics",
                "hidden_size": int(candidate_width),
                "knob_min": float(etas[run[0]]),
                "knob_max": float(etas[run[-1]]),
                "num_points": int(len(run)),
                "control_values": [float(etas[index]) for index in run],
                "width_comparisons": comparisons,
            }

    return {
        "ready": False,
        "status": "no_width_confirmed_diagnostic_interval",
        "hidden_size": None,
        "knob_min": None,
        "knob_max": None,
        "num_points": 0,
        "control_values": [],
        "width_comparisons": attempted,
    }


def _calibration_summary(points: list[dict], cfg: dict) -> dict:
    widths = list(cfg["hidden_sizes"])
    etas = list(cfg["eta_values"])
    purpose = str(cfg.get("purpose", "response_gate"))
    selected_width = max(widths)
    selected = [row for row in points if row["hidden_size"] == selected_width]
    selected.sort(key=lambda row: row["eta_index"])
    spectral_instrument_run = _longest_contiguous([
        row["eta_index"]
        for row in selected
        if row.get(
            "spectral_instrument_qualified",
            row.get("instrument_qualified", row["qualified"]),
        )
    ])
    instrument_run = _longest_contiguous([
        row["eta_index"]
        for row in selected
        if row.get("instrument_qualified", row["qualified"])
    ])
    run = _longest_contiguous([
        row["eta_index"] for row in selected if row["qualified"]
    ])

    width_comparisons = []
    mean_width_checks = []
    lower_width_qualification_checks = []
    if len(widths) >= 2:
        previous_width = widths[-2]
        for eta_index in run:
            high = next(row for row in points if row["hidden_size"] == selected_width
                        and row["eta_index"] == eta_index)
            low = next(row for row in points if row["hidden_size"] == previous_width
                       and row["eta_index"] == eta_index)
            relative = _relative_beta_difference(high, low, cfg)
            mean_compatible = bool(
                relative <= float(cfg["max_width_beta_relative_difference"])
            )
            lower_qualified = bool(low["qualified"])
            mean_width_checks.append(mean_compatible)
            lower_width_qualification_checks.append(lower_qualified)
            width_comparisons.append({
                "eta_index": int(eta_index),
                "eta_g": float(etas[eta_index]),
                "lower_hidden_size": int(previous_width),
                "upper_hidden_size": int(selected_width),
                "relative_beta_difference": float(relative),
                "beta_mean_compatible": mean_compatible,
                "lower_width_qualified": lower_qualified,
                "stationarity_certified": bool(mean_compatible and lower_qualified),
            })
    beta_mean_width_compatible = bool(
        mean_width_checks and all(mean_width_checks)
    )
    lower_width_points_qualified = bool(
        lower_width_qualification_checks
        and all(lower_width_qualification_checks)
    )
    width_converged = bool(
        beta_mean_width_compatible and lower_width_points_qualified
    )
    enough_points = len(run) >= int(cfg["min_recommended_points"])
    inferential_ready = bool(enough_points and width_converged)
    if inferential_ready:
        inferential_status = "ready"
    elif not spectral_instrument_run:
        inferential_status = "no_stationary_resolved_window"
    elif not run and not any(
        bool(row.get("spectral_qualified", row.get(
            "broad_side_qualified", row["qualified"]
        )))
        for row in selected
    ):
        inferential_status = "no_broad_side_window"
    elif not enough_points:
        inferential_status = "insufficient_jointly_admissible_control_points"
    else:
        inferential_status = "width_limited"

    diagnostic = _diagnostic_response_selection(points, cfg)
    if purpose == "rank_transition":
        status = "rank_transition_diagnostic_complete"
        inferential_ready = False
        diagnostic = {
            **diagnostic,
            "ready": False,
            "status": "not_applicable_to_rank_transition",
            "hidden_size": None,
            "knob_min": None,
            "knob_max": None,
            "num_points": 0,
            "control_values": [],
        }
    else:
        status = inferential_status

    candidate_min = float(etas[run[0]]) if run else None
    candidate_max = float(etas[run[-1]]) if run else None
    empirical_closure_gaps = [
        float(row.get(
            "median_trained_minus_empirical_closure_beta", float("nan")
        ))
        for row in selected
    ]
    empirical_closure_gaps = [
        value for value in empirical_closure_gaps if np.isfinite(value)
    ]
    actuator_gap_points = [
        {
            "eta_g": float(row["eta_g"]),
            "trained_beta_mean": float(row["beta_hat_mean"]),
            "actuator_far_tail_beta": float(row["actuator_far_tail_beta"]),
            "trained_minus_actuator_far_tail_beta": float(
                row["trained_minus_actuator_far_tail_beta_mean"]
            ),
            "trained_to_actuator_far_tail_beta_ratio": float(
                row["trained_to_actuator_far_tail_beta_ratio_mean"]
            ),
        }
        for row in selected
        if "actuator_far_tail_beta" in row
    ]

    rank_fraction_threshold = float(cfg.get(
        "min_stationary_replica_fraction", 1.0
    ))
    rank_rows = [row for row in selected if "rank_valid_replica_fraction" in row]
    collapsed_rows = [
        row for row in rank_rows
        if float(row["rank_valid_replica_fraction"]) < rank_fraction_threshold
    ]
    first_collapsed = collapsed_rows[0] if collapsed_rows else None
    previous_rank_admissible = None
    if first_collapsed is not None:
        previous = [
            row for row in rank_rows
            if row["eta_index"] < first_collapsed["eta_index"]
            and float(row["rank_valid_replica_fraction"])
            >= rank_fraction_threshold
        ]
        previous_rank_admissible = previous[-1] if previous else None
    collapse_bracket = None
    if first_collapsed is not None and previous_rank_admissible is not None:
        collapse_bracket = {
            "last_rank_admissible_eta_g": float(previous_rank_admissible["eta_g"]),
            "first_rank_collapsed_eta_g": float(first_collapsed["eta_g"]),
            "last_rank_admissible_beta_mean": float(
                previous_rank_admissible["beta_hat_mean"]
            ),
            "first_rank_collapsed_beta_mean": float(
                first_collapsed["beta_hat_mean"]
            ),
        }
    return {
        "calibration_purpose": purpose,
        "status": status,
        "inferential_status": inferential_status,
        "ready_for_response": inferential_ready,
        "ready_for_inferential_response": inferential_ready,
        "recommended_hidden_size": int(selected_width) if inferential_ready else None,
        "recommended_knob_min": candidate_min if inferential_ready else None,
        "recommended_knob_max": candidate_max if inferential_ready else None,
        "recommended_num_points": int(len(run)) if inferential_ready else 0,
        "inferential_hidden_size": int(selected_width) if inferential_ready else None,
        "inferential_knob_min": candidate_min if inferential_ready else None,
        "inferential_knob_max": candidate_max if inferential_ready else None,
        "inferential_num_points": int(len(run)) if inferential_ready else 0,
        "inferential_control_values": (
            [float(etas[index]) for index in run] if inferential_ready else []
        ),
        "diagnostic_status": diagnostic["status"],
        "ready_for_diagnostic_response": bool(diagnostic["ready"]),
        "diagnostic_hidden_size": diagnostic["hidden_size"],
        "diagnostic_knob_min": diagnostic["knob_min"],
        "diagnostic_knob_max": diagnostic["knob_max"],
        "diagnostic_num_points": diagnostic["num_points"],
        "diagnostic_control_values": diagnostic["control_values"],
        "diagnostic_width_comparisons": diagnostic["width_comparisons"],
        "readiness_contract": {
            "inferential": (
                "Publication gate: the largest width and the adjacent lower width "
                "must both pass every pre-registered spectral, task, and rank guard, "
                "with the required fraction of the same replicas jointly admissible."
            ),
            "diagnostic": (
                "Pipeline-only gate: candidate checkpoints pass every point-level "
                "guard and an adjacent width confirms the stationary spectral "
                "coordinate. It cannot support a scientific claim or a full run."
            ),
        },
        "replica_qualification_contract": {
            "same_replica_joint_gate": True,
            "required_fraction": float(max(
                cfg.get("min_stationary_replica_fraction", 1.0),
                cfg.get("min_resolved_replica_fraction", 1.0),
                cfg.get("min_broad_side_replica_fraction", 1.0),
            )),
            "joint_guards": [
                "native_fluctuation_stationarity",
                "resolved_beta",
                "broad_side_beta",
                "base_loss",
                "effective_rank",
                "lambda_sandwich",
                "active_support",
            ],
            "all_replica_point_guards": [
                "configured_spectral_support",
                "actuator_boundary_hits",
            ],
        },
        "candidate_hidden_size": int(selected_width),
        "candidate_knob_min": candidate_min,
        "candidate_knob_max": candidate_max,
        "candidate_num_points": int(len(run)),
        "stationary_candidate_knob_min": (
            float(etas[instrument_run[0]]) if instrument_run else None
        ),
        "stationary_candidate_knob_max": (
            float(etas[instrument_run[-1]]) if instrument_run else None
        ),
        "stationary_candidate_num_points": int(len(instrument_run)),
        "spectral_candidate_knob_min": (
            float(etas[spectral_instrument_run[0]])
            if spectral_instrument_run else None
        ),
        "spectral_candidate_knob_max": (
            float(etas[spectral_instrument_run[-1]])
            if spectral_instrument_run else None
        ),
        "spectral_candidate_num_points": int(len(spectral_instrument_run)),
        "selected_width_guard_failures": {
            "spectral_instrument": int(sum(
                not bool(row.get(
                    "spectral_instrument_qualified",
                    row.get("instrument_qualified", row["qualified"]),
                ))
                for row in selected
            )),
            "task_marginal": int(sum(
                not bool(row.get("instrument_qualified", row["qualified"]))
                for row in selected
            )),
            "broad_side_marginal": int(sum(
                not bool(row.get("broad_side_qualified", row["qualified"]))
                for row in selected
            )),
            "joint_replica": int(sum(
                not bool(row.get("joint_qualified", row["qualified"]))
                for row in selected
            )),
            "complete_point": int(sum(
                not bool(row["qualified"]) for row in selected
            )),
        },
        "broad_side_candidate_range": {"lower": 0.0, "upper": 1.0},
        "min_broad_side_replica_fraction": float(
            cfg.get("min_broad_side_replica_fraction", 1.0)
        ),
        "beta_mean_width_compatible": beta_mean_width_compatible,
        "lower_width_points_qualified": lower_width_points_qualified,
        "width_converged": width_converged,
        "width_comparisons": width_comparisons,
        "width_pair": widths[-2:] if len(widths) >= 2 else widths,
        "num_qualified_points": int(sum(row["qualified"] for row in points)),
        "num_instrument_qualified_points": int(sum(
            row.get("instrument_qualified", row["qualified"]) for row in points
        )),
        "num_broad_side_qualified_points": int(sum(
            row.get("broad_side_qualified", row["qualified"]) for row in points
        )),
        "hidden_sizes": widths,
        "eta_values": etas,
        "replicas": int(cfg["replicas"]),
        "warmup_steps": int(cfg["warmup_steps"]),
        "window_steps": int(cfg["window_steps"]),
        "num_windows": int(cfg["num_windows"]),
        "assessment_windows": int(cfg["assessment_windows"]),
        "calibration_protocol_version": CALIBRATION_PROTOCOL_VERSION,
        "active_population_contract": {
            "name": "fixed_assessment_checkpoint_mask",
            "monitor_uses_frozen_mask": True,
            "activity_statistic": "projected_gradient_rms",
            "activity_floor_multiple_of_positive_median": float(
                cfg.get("gelr_active_floor", 1.0)
            ),
            "minimum_active_fraction": 0.25,
            "selection_time_updates": int(
                cfg["warmup_steps"]
                + (cfg["num_windows"] - cfg["assessment_windows"])
                * cfg["window_steps"]
            ),
            "interpretation": (
                "The optimizer-active neuron identities are selected once at "
                "the start of the inferential assessment interval and reused "
                "for every monitor snapshot and late window. Response branches "
                "fork from this selection checkpoint, while the unperturbed "
                "baseline diagnostic is measured on a clone."
            ),
        },
        "trained_stationarity_null": {
            "name": "native_fluctuation_null",
            "distance": "two-sample KS on complete empirical time-scale spectra",
            "native_multiplier": float(cfg.get("spectral_native_multiplier", 3.0)),
            "interpretation": (
                "Within-window blocks set the same-control fluctuation scale; "
                "pairwise movement among late windows must remain below the "
                "predeclared multiple. Beta and summary-trend tests are descriptive."
            ),
        },
        "stationarity_scope": {
            "name": "late_training_only",
            "transient_training_assumed_stationary": False,
            "warmup_steps": int(cfg["warmup_steps"]),
            "post_warmup_windows": int(cfg["num_windows"]),
            "assessment_windows": int(cfg["assessment_windows"]),
            "assessment_start_updates": int(
                cfg["warmup_steps"]
                + (cfg["num_windows"] - cfg["assessment_windows"])
                * cfg["window_steps"]
            ),
            "interpretation": (
                "Only the final convergence-confirmation windows are tested. "
                "Convergence means stability in law of the mesoscopic spectrum; "
                "weights and optimizer states may continue to fluctuate."
            ),
        },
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
        "empirical_closure": {
            "median_trained_minus_empirical_root_gap": float(
                np.median(empirical_closure_gaps)
            ) if empirical_closure_gaps else None,
            "interpretation": (
                "The root uses centered AdamW/task-induced residual increments. "
                "Its signed gap from the trained exponent is descriptive: it can "
                "contain optimizer/task forcing, estimator distortion, and closure "
                "error, and is not uniquely attributed to a Levy jump process."
            ),
        },
        "trained_actuator_root_gap": {
            "definition": "trained_beta_mean - kappa_act / eta_g",
            "points": actuator_gap_points,
            "median_gap": float(np.median([
                point["trained_minus_actuator_far_tail_beta"]
                for point in actuator_gap_points
            ])) if actuator_gap_points else None,
            "median_ratio": float(np.median([
                point["trained_to_actuator_far_tail_beta_ratio"]
                for point in actuator_gap_points
            ])) if actuator_gap_points else None,
            "interpretation": (
                "The actuator-only far-tail root is a reference coordinate, not a "
                "prediction for the trained GELR exponent. The gap records the net "
                "effect of training, optimizer preconditioning, finite-support "
                "estimation, and closure mismatch without assigning it to one cause."
            ),
        },
        "effective_rank_collapse": {
            "selected_hidden_size": int(selected_width),
            "effective_rank_threshold": float(cfg.get("min_effective_rank", 0.0)),
            "required_rank_valid_replica_fraction": rank_fraction_threshold,
            "detected": bool(collapsed_rows),
            "onset_bracket": collapse_bracket,
            "points": [
                {
                    "eta_g": float(row["eta_g"]),
                    "beta_mean": float(row["beta_hat_mean"]),
                    "rank_valid_replica_fraction": float(
                        row["rank_valid_replica_fraction"]
                    ),
                    "minimum_effective_rank": float(row["min_effective_rank"]),
                }
                for row in rank_rows
            ],
            "interpretation": (
                "This is a thresholded effective-rank diagnostic. A decline "
                "is measured data, while the reported onset bracket depends on the "
                "pre-registered rank threshold and replica-fraction rule."
            ),
        },
        "total_updates_per_trajectory": int(
            cfg["warmup_steps"] + cfg["num_windows"] * cfg["window_steps"]
        ),
        "certified_response_horizon_updates": int(
            cfg["assessment_windows"] * cfg["window_steps"]
        ),
        "interpretation": (
            "Baseline-only calibration of late-training stationary-law "
            "measurability. No stationarity is assumed during transient training. "
            "An inferentially ready "
            "verdict certifies a finite-width control interval whose trained GELR "
            "exponents lie on the broad, infinite-mean side 0 < beta_hat < 1 "
            "and whose complete guard set is passed jointly by the same "
            "pre-registered replica fraction. This makes them candidates "
            "for the one-sided RSB; it does not establish the lower operational "
            "floor or provide evidence for sensitivity decoupling. A separate "
            "diagnostic contract may exercise the response pipeline at a lower "
            "width, but is explicitly ineligible for inference."
        ),
    }


def _frozen_control_summary(frozen_records: list[dict], cfg: dict) -> dict:
    """Summarize the optimizer-off actuator check at every control value."""
    points = []
    for eta_index, eta in enumerate(cfg["eta_values"]):
        group = [
            row for row in frozen_records if row["eta_index"] == eta_index
        ]
        stationary_fraction = float(np.mean([
            row["stationary"] for row in group
        ])) if group else 0.0
        trend_diagnostic_fraction = float(np.mean([
            bool(row.get("beta_stationary", 0) and row.get("spectral_stationary", 0))
            for row in group
        ])) if group else 0.0
        reference_fraction = float(np.mean([
            row["actuator_reference_compatible"] for row in group
        ])) if group else 0.0
        stationarity_qualified = bool(
            group and stationary_fraction >= float(
                cfg["min_frozen_ablation_stationary_fraction"]
            )
        )
        reference_qualified = bool(
            group and reference_fraction >= float(
                cfg["min_frozen_reference_fraction"]
            )
        )
        points.append({
            "eta_index": int(eta_index),
            "eta_g": float(eta),
            "num_trajectories": int(len(group)),
            "stationary_fraction": stationary_fraction,
            "trend_diagnostic_fraction": trend_diagnostic_fraction,
            "reference_compatible_fraction": reference_fraction,
            "mean_actuator_reference_ks": float(np.mean([
                row["actuator_reference_ks"] for row in group
            ])) if group else None,
            "stationarity_qualified": stationarity_qualified,
            "reference_qualified": reference_qualified,
            "qualified": bool(stationarity_qualified and reference_qualified),
        })

    gelr_beta_shifts = np.asarray([
        abs(row.get(
            "gelr_beta_shift_optimizer_off_minus_trained",
            row.get("beta_shift_frozen_minus_trained", float("nan")),
        ))
        for row in frozen_records
    ], dtype=float)
    gate_tail_errors = np.asarray([
        row.get(
            "absolute_gate_far_tail_error",
            row.get("absolute_far_tail_reference_error", float("nan")),
        )
        for row in frozen_records
    ], dtype=float)
    gate_estimator_errors = np.asarray([
        row.get("absolute_gate_estimator_reference_error", float("nan"))
        for row in frozen_records
    ], dtype=float)
    gate_reference_z = np.asarray([
        row.get("gate_estimator_reference_z_score", float("nan"))
        for row in frozen_records
    ], dtype=float)
    gelr_beta_shifts = gelr_beta_shifts[np.isfinite(gelr_beta_shifts)]
    gate_tail_errors = gate_tail_errors[np.isfinite(gate_tail_errors)]
    gate_estimator_errors = gate_estimator_errors[
        np.isfinite(gate_estimator_errors)
    ]
    gate_reference_z = gate_reference_z[np.isfinite(gate_reference_z)]
    ks_values = np.asarray([
        row.get("actuator_reference_ks", float("nan"))
        for row in frozen_records
    ], dtype=float)
    ks_values = ks_values[np.isfinite(ks_values)]
    stationarity_ready = bool(
        points and all(row["stationarity_qualified"] for row in points)
    )
    reference_ready = bool(
        points and all(row["reference_qualified"] for row in points)
    )
    return {
        "num_trajectories": int(len(frozen_records)),
        "stationary_fraction": float(np.mean([
            row["stationary"] for row in frozen_records
        ])) if frozen_records else None,
        "ready": bool(stationarity_ready and reference_ready),
        "stationarity_ready": stationarity_ready,
        "reference_ready": reference_ready,
        "points": points,
        "burnin_steps": int(cfg["frozen_ablation_burnin_steps"]),
        "measurement_steps": int(cfg["frozen_ablation_steps"]),
        "max_actuator_reference_ks": float(cfg["max_frozen_actuator_ks"]),
        "stationarity_null": "reference_law_null",
        "reference_blocks": int(cfg.get("frozen_reference_blocks", 3)),
        "mean_actuator_reference_ks": float(np.mean(ks_values))
        if ks_values.size else None,
        "mean_absolute_gelr_beta_shift": float(np.mean(gelr_beta_shifts))
        if gelr_beta_shifts.size else None,
        "mean_absolute_gate_far_tail_error": float(np.mean(gate_tail_errors))
        if gate_tail_errors.size else None,
        "mean_absolute_gate_estimator_reference_error": float(
            np.mean(gate_estimator_errors)
        ) if gate_estimator_errors.size else None,
        "median_absolute_gate_estimator_reference_z_score": float(
            np.median(np.abs(gate_reference_z))
        ) if gate_reference_z.size else None,
        "interpretation": (
            "Task gradients and AdamW updates are disabled, while the gate "
            "log-rates continue under the same restoring drift and diffusion. "
            "Differences from trained trajectories are descriptive and are "
            "not uniquely attributed to a Levy jump channel. The stationary-law "
            "KS distance uses the bounded continuous-time zero-flux law as a "
            "reference for the Euler--clipped actuator, without an iid p-value. "
            "Blockwise reference-law compatibility is the binding optimizer-off "
            "stationarity null. The actuator reference and its estimator chart "
            "apply only to the base gate-rate coordinate driven by the actuator. "
            "The realized dynamic transport/GELR spectrum remains descriptive "
            "because W_s, U_s, and the state trajectory deform that reference family. "
            "Bounded Lambda changes only its amplitude. Beta and spectral trend "
            "tests are descriptive only."
        ),
    }


def _calibration_runner(baseline: dict) -> dict:
    """Continue a calibration trajectory without changing its spectral population."""
    return {
        "model": baseline["model"],
        "optimizer": baseline["optimizer"],
        "actuator": baseline["actuator"],
        "task_seed": baseline["task_seed"],
        "trained_steps": baseline["trained_steps"],
        "active_mask": np.asarray(baseline["active_mask"], dtype=bool).copy(),
        "spectral_native_step_scales": np.asarray(
            baseline.get("spectral_native_step_scales", []), dtype=float
        ).copy(),
    }


def _enforce_frozen_control_readiness(
    summary: dict, frozen_summary: dict
) -> dict:
    """Block response launch when any optimizer-off control is nonstationary."""
    result = dict(summary)
    if result.get("calibration_purpose", "response_gate") != "response_gate":
        result["blocking_reasons"] = []
        result["frozen_optimizer_ablation"] = frozen_summary
        return result

    inferential_ready = bool(result.get(
        "ready_for_inferential_response", result["ready_for_response"]
    ))
    diagnostic_ready = bool(result.get("ready_for_diagnostic_response", False))
    baseline_blocker = None if inferential_ready else result.get(
        "inferential_status", result["status"]
    )
    frozen_blockers = []
    if not frozen_summary["reference_ready"]:
        frozen_blockers.append("optimizer_off_actuator_reference_mismatch")
    if inferential_ready and frozen_blockers:
        result.update({
            "status": frozen_blockers[0],
            "inferential_status": frozen_blockers[0],
            "ready_for_response": False,
            "ready_for_inferential_response": False,
            "recommended_hidden_size": None,
            "recommended_knob_min": None,
            "recommended_knob_max": None,
            "recommended_num_points": 0,
            "inferential_hidden_size": None,
            "inferential_knob_min": None,
            "inferential_knob_max": None,
            "inferential_num_points": 0,
        })
    if diagnostic_ready and frozen_blockers:
        result.update({
            "diagnostic_status": frozen_blockers[0],
            "ready_for_diagnostic_response": False,
            "diagnostic_hidden_size": None,
            "diagnostic_knob_min": None,
            "diagnostic_knob_max": None,
            "diagnostic_num_points": 0,
        })
    result["blocking_reasons"] = [
        reason for reason in [baseline_blocker, *frozen_blockers] if reason
    ]
    result["frozen_optimizer_ablation"] = frozen_summary
    return result


def _enforce_fisher_instrument_readiness(
    summary: dict, instrument_summary: dict, required: bool
) -> dict:
    """Block response launch when the known-law Fisher instrument fails."""
    result = dict(summary)
    result["fisher_instrument_calibration"] = instrument_summary
    if (
        result.get("calibration_purpose", "response_gate") != "response_gate"
        or not bool(required)
        or bool(instrument_summary.get("ready", False))
    ):
        return result

    reason = "fisher_instrument_not_calibrated"
    if result.get("ready_for_inferential_response", False):
        result.update({
            "status": reason,
            "inferential_status": reason,
            "ready_for_response": False,
            "ready_for_inferential_response": False,
            "recommended_hidden_size": None,
            "recommended_knob_min": None,
            "recommended_knob_max": None,
            "recommended_num_points": 0,
            "inferential_hidden_size": None,
            "inferential_knob_min": None,
            "inferential_knob_max": None,
            "inferential_num_points": 0,
        })
    if result.get("ready_for_diagnostic_response", False):
        result.update({
            "diagnostic_status": reason,
            "ready_for_diagnostic_response": False,
            "diagnostic_hidden_size": None,
            "diagnostic_knob_min": None,
            "diagnostic_knob_max": None,
            "diagnostic_num_points": 0,
            "diagnostic_control_values": [],
        })
    blockers = list(result.get("blocking_reasons", []))
    if reason not in blockers:
        blockers.append(reason)
    result["blocking_reasons"] = blockers
    return result


def resolved_config(config: dict) -> dict:
    return _stationarity_cfg(config)


def _run_frozen_optimizer_ablation(
    state: dict,
    cfg: dict,
    device,
    eta_g: float,
    seed: int,
    trained_beta_hat: float,
) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Continue a checkpoint under the actuator with task/AdamW updates disabled."""
    model, optimizer = _clone_state(state["model"], state["optimizer"], cfg)
    actuator = _make_actuator(model, cfg, eta_g, seed + 400_000)
    burnin_steps = int(cfg["frozen_ablation_burnin_steps"])
    steps = int(cfg["frozen_ablation_steps"])
    snapshots = int(cfg["frozen_ablation_snapshots"])
    interval = max(1, steps // snapshots)
    gelr_beta_trace = []
    gate_beta_trace = []
    tau_trace = []

    # The optimizer-off chain must relax before any sample contributes to its
    # stationarity verdict. The post-burn-in window remains fixed across controls.
    for step in range(burnin_steps):
        actuator(step)
    actuator.reset_diagnostics()

    zeta_trace = []
    for step in range(steps):
        actuator(burnin_steps + step)
        if (step + 1) % interval and step + 1 != steps:
            continue
        try:
            beta_hat, info = _estimate_model_beta(
                model,
                optimizer,
                float(cfg["learning_rate"]),
                cfg,
                measure_optimizer=False,
            )
        except ValueError:
            continue
        gelr_beta_trace.append(float(beta_hat))
        tau_trace.append(np.asarray(info["tau_gelr"], dtype=float))
        zeta = actuator.current_zeta
        zeta_trace.append(zeta)
        gate_beta_trace.append(float(beta_estimator(
            np.exp(-zeta).tolist(),
            tail_fraction=float(cfg["tail_fraction"]),
            method=str(cfg["beta_estimator"]),
            tau_min=float(cfg["tau_min"]),
            tau_max=float(cfg["tau_max"]),
        )))
    gelr_trace = np.asarray(gelr_beta_trace, dtype=float)
    gate_trace = np.asarray(gate_beta_trace, dtype=float)
    pooled_zeta = (
        np.concatenate(zeta_trace).astype(float)
        if zeta_trace else np.asarray([], dtype=float)
    )
    reference = actuator_stationary_law_diagnostics(
        pooled_zeta,
        kappa=float(cfg["kappa_act"]),
        eta_g=float(eta_g),
        zeta_star=float(cfg["zeta_star_act"]),
        width=float(cfg["drift_width_act"]),
        zeta_min=-math.log(float(cfg["tau_max"])),
        zeta_max=-math.log(float(cfg["tau_min"])),
    )
    reference_blocks = _reference_law_block_diagnostics(zeta_trace, cfg, eta_g)
    reference_compatible = bool(
        np.isfinite(reference["actuator_reference_ks"])
        and reference["actuator_reference_ks"]
        <= float(cfg["max_frozen_actuator_ks"])
        and reference_blocks["reference_law_stationary"]
    )
    far_tail_beta = float(cfg["kappa_act"] / eta_g)
    gate_population_reference_beta = actuator_reference_beta_estimate(
        kappa=float(cfg["kappa_act"]),
        eta_g=float(eta_g),
        zeta_star=float(cfg["zeta_star_act"]),
        width=float(cfg["drift_width_act"]),
        tau_min=float(cfg["tau_min"]),
        tau_max=float(cfg["tau_max"]),
        tail_fraction=float(cfg["tail_fraction"]),
        estimator=str(cfg["beta_estimator"]),
        sample_count=max(16, int(pooled_zeta.size)),
    )
    if gelr_trace.size < 3 or gate_trace.size < 3 or len(tau_trace) < 3:
        diagnostics = actuator.diagnostics(1.0)
        record = {
            "eta_g": float(eta_g),
            "seed": int(seed),
            "trained_gelr_beta_hat": float(trained_beta_hat),
            "frozen_gelr_beta_hat": float("nan"),
            "frozen_gate_beta_hat": float("nan"),
            "gelr_beta_shift_optimizer_off_minus_trained": float("nan"),
            "far_tail_gate_beta": far_tail_beta,
            "gate_population_reference_beta": gate_population_reference_beta,
            "absolute_gate_far_tail_error": float("nan"),
            "absolute_gate_population_reference_error": float("nan"),
            "stationary": 0,
            "stationarity_null": "reference_law_null",
            **reference_blocks,
            "beta_stationary": 0,
            "beta_stationarity_rel_drift": float("inf"),
            "beta_stationarity_trend_t": float("inf"),
            "spectral_stationary": 0,
            "spectral_stationarity_rel_drift": float("inf"),
            "spectral_stationarity_trend_t": float("inf"),
            "resolved": 0,
            "num_snapshots": int(min(gelr_trace.size, gate_trace.size)),
            "frozen_burnin_steps": burnin_steps,
            "frozen_measurement_steps": steps,
            "boundary_hit_fraction": actuator.boundary_hit_fraction,
            "actuator_reference_compatible": int(reference_compatible),
            **reference,
            **diagnostics,
        }
        return (
            record,
            gelr_trace,
            gate_trace,
            _pool_tau_snapshots(tau_trace),
            pooled_zeta,
        )

    beta_stationarity = _stationarity_diagnostics(
        gelr_trace,
        float(cfg["stationary_rel_tol"]),
        float(cfg["stationary_trend_t_max"]),
    )
    spectral_stationarity = _spectral_window_diagnostics(tau_trace, cfg)
    pooled_tau = _pool_tau_snapshots(tau_trace)
    frozen_gelr_beta = float(np.mean(gelr_trace))
    frozen_gate_beta = float(np.mean(gate_trace))
    diagnostics = actuator.diagnostics(frozen_gelr_beta)
    record = {
        "eta_g": float(eta_g),
        "seed": int(seed),
        "trained_gelr_beta_hat": float(trained_beta_hat),
        "frozen_gelr_beta_hat": frozen_gelr_beta,
        "frozen_gate_beta_hat": frozen_gate_beta,
        "gelr_beta_shift_optimizer_off_minus_trained": float(
            frozen_gelr_beta - trained_beta_hat
        ),
        "gelr_minus_gate_beta": float(frozen_gelr_beta - frozen_gate_beta),
        "far_tail_gate_beta": far_tail_beta,
        "gate_population_reference_beta": gate_population_reference_beta,
        "absolute_gate_far_tail_error": abs(
            frozen_gate_beta - far_tail_beta
        ),
        "absolute_gate_population_reference_error": abs(
            frozen_gate_beta - gate_population_reference_beta
        ),
        "stationary": int(reference_compatible),
        "stationarity_null": "reference_law_null",
        **reference_blocks,
        # Autocorrelation-blind trend checks are retained only as diagnostics.
        "beta_stationary": int(beta_stationarity["stationary"]),
        "beta_stationarity_rel_drift": float(
            beta_stationarity["relative_fitted_drift"]
        ),
        "beta_stationarity_trend_t": float(beta_stationarity["trend_t"]),
        "spectral_stationary": int(spectral_stationarity["stationary"]),
        "spectral_stationarity_rel_drift": float(
            spectral_stationarity["max_relative_fitted_drift"]
        ),
        "spectral_stationarity_trend_t": float(
            spectral_stationarity["max_trend_t"]
        ),
        "resolved": int(
            np.isfinite(frozen_gate_beta) and frozen_gate_beta > 0.0
        ),
        "num_snapshots": int(min(gelr_trace.size, gate_trace.size)),
        "frozen_burnin_steps": burnin_steps,
        "frozen_measurement_steps": steps,
        "boundary_hit_fraction": actuator.boundary_hit_fraction,
        "actuator_reference_compatible": int(reference_compatible),
        **reference,
        **diagnostics,
    }
    return record, gelr_trace, gate_trace, pooled_tau, pooled_zeta


def run(config: dict, output_dir: Path) -> dict:
    cfg = resolved_config(config)
    torch = _torch()
    device = _select_device(str(cfg["device"]))
    if device.type == "cpu":
        torch.set_num_threads(int(cfg["num_threads"]))

    window_records, trajectory_records, frozen_records = [], [], []
    arrays = {}
    for width in cfg["hidden_sizes"]:
        for eta_index, eta in enumerate(cfg["eta_values"]):
            for replica in range(int(cfg["replicas"])):
                seed = int(cfg["seed"]) + 1_000_003 * width + 10_007 * eta_index + 1_009 * replica
                local = dict(cfg)
                local["hidden_size"] = int(width)
                local["base_train_steps"] = int(cfg["warmup_steps"])
                local["base_measurement_steps"] = int(cfg["window_steps"])
                # The calibration itself supplies the sequence of late windows;
                # keep its first window identical in length and sampling density
                # to every subsequent one.
                local["baseline_native_windows"] = 1
                baseline = _train_baseline(local, device, eta, seed, keep_state=True)
                windows = [baseline]
                runner = _calibration_runner(baseline)
                assessment_first_window = (
                    int(cfg["num_windows"]) - int(cfg["assessment_windows"])
                )
                for window_index in range(1, int(cfg["num_windows"])):
                    if window_index == assessment_first_window:
                        _, mask_info = _estimate_model_beta(
                            runner["model"],
                            runner["optimizer"],
                            float(local["learning_rate"]),
                            local,
                        )
                        runner["active_mask"] = np.asarray(
                            mask_info["active_mask"], dtype=bool
                        ).copy()
                        runner["spectral_native_step_scales"] = np.asarray(
                            [], dtype=float
                        )
                    windows.append(_train_branch_window(
                        runner,
                        local,
                        device,
                        int(cfg["window_steps"]),
                        collect_measurement=True,
                        stationarity_scope="baseline",
                    ))

                arrays[
                    f"active_mask_h{width}_eta{eta_index}_rep{replica}"
                ] = np.asarray(runner["active_mask"], dtype=np.uint8)

                for window_index, window in enumerate(windows):
                    cumulative = int(cfg["warmup_steps"]) + (window_index + 1) * int(
                        cfg["window_steps"]
                    )
                    window_records.append(_window_record(
                        window,
                        width=width,
                        eta_index=eta_index,
                        eta=eta,
                        replica=replica,
                        seed=seed,
                        window_index=window_index,
                        cumulative_steps=cumulative,
                    ))
                    arrays[
                        f"beta_h{width}_eta{eta_index}_rep{replica}_window{window_index}"
                    ] = np.asarray(window["beta_measurement_samples"], dtype=float)
                    arrays[
                        f"tau_h{width}_eta{eta_index}_rep{replica}_window{window_index}"
                    ] = np.asarray(window["tau_gelr"], dtype=float)
                    measured_tau = [
                        np.asarray(values, dtype=float)
                        for values in window["tau_measurement_samples"]
                    ]
                    arrays[
                        f"tau_measurements_h{width}_eta{eta_index}_rep{replica}_window{window_index}"
                    ] = _pool_tau_snapshots(measured_tau)
                    arrays[
                        f"tau_measurement_offsets_h{width}_eta{eta_index}_rep{replica}_window{window_index}"
                    ] = np.cumsum([0, *[values.size for values in measured_tau]])
                    arrays[
                        f"lambda_projected_h{width}_eta{eta_index}_rep{replica}_window{window_index}"
                    ] = np.asarray(
                        window.get("lambda_projected", []), dtype=float
                    )
                    arrays[
                        f"projected_gradient_rms_h{width}_eta{eta_index}_rep{replica}_window{window_index}"
                    ] = np.asarray(
                        window.get("projected_gradient_rms", []), dtype=float
                    )
                    arrays[
                        f"candidate_active_mask_h{width}_eta{eta_index}_rep{replica}_window{window_index}"
                    ] = np.asarray(
                        window.get("candidate_active_mask", []), dtype=np.uint8
                    )

                rank = _representation_rank(
                    runner["model"], local, device, seed + 80_000
                )
                trajectory = _trajectory_summary(
                    windows,
                    local,
                    width=width,
                    eta_index=eta_index,
                    eta=eta,
                    replica=replica,
                    seed=seed,
                    effective_rank=rank,
                )
                trajectory_records.append(trajectory)

                if (
                    width == max(cfg["hidden_sizes"])
                    and replica < int(cfg["frozen_ablation_replicas"])
                ):
                    frozen, frozen_gelr_trace, frozen_gate_trace, frozen_tau, frozen_zeta = (
                        _run_frozen_optimizer_ablation(
                            {
                                "model": runner["model"],
                                "optimizer": runner["optimizer"],
                            },
                            local,
                            device,
                            eta,
                            seed,
                            float(trajectory["beta_hat"]),
                        )
                    )
                    frozen.update({
                        "hidden_size": int(width),
                        "eta_index": int(eta_index),
                        "replica": int(replica),
                    })
                    frozen_records.append(frozen)
                    arrays[
                        f"frozen_gelr_beta_h{width}_eta{eta_index}_rep{replica}"
                    ] = frozen_gelr_trace
                    arrays[
                        f"frozen_gate_beta_h{width}_eta{eta_index}_rep{replica}"
                    ] = frozen_gate_trace
                    arrays[
                        f"frozen_tau_h{width}_eta{eta_index}_rep{replica}"
                    ] = frozen_tau
                    arrays[
                        f"frozen_zeta_h{width}_eta{eta_index}_rep{replica}"
                    ] = frozen_zeta

    point_records = _aggregate_points(trajectory_records, cfg)
    summary = _calibration_summary(point_records, cfg)

    far_tail_values = np.asarray([
        float(cfg["kappa_act"]) / float(eta) for eta in cfg["eta_values"]
    ], dtype=float)
    calibration = actuator_finite_beta_calibration_curve(
        beta_min=0.75 * float(np.min(far_tail_values)),
        beta_max=1.25 * float(np.max(far_tail_values)),
        num_points=101,
        kappa=float(cfg["kappa_act"]),
        zeta_star=float(cfg["zeta_star_act"]),
        width=float(cfg["drift_width_act"]),
        tau_min=float(cfg["tau_min"]),
        tau_max=float(cfg["tau_max"]),
        tail_fraction=float(cfg["tail_fraction"]),
        estimator=str(cfg["beta_estimator"]),
        units_per_snapshot=int(max(cfg["hidden_sizes"])),
        calibration_replicates=int(cfg["beta_calibration_replicates"]),
        seed=int(cfg["seed"]) + 5_000_003,
    )
    calibration_rows = [
        {
            "spectral_coordinate": "actuator_base_gate_rate",
            "theory_beta": float(theory_beta),
            "estimator_beta": float(estimator_beta),
            "estimator_beta_median": float(estimator_median),
            "estimator_beta_std": float(estimator_std),
            "population_estimator_beta": float(population_beta),
            "relative_chart_distortion": abs(float(estimator_beta) - float(theory_beta))
            / float(theory_beta),
        }
        for theory_beta, estimator_beta, estimator_median, estimator_std, population_beta
        in zip(
            calibration["theory_beta"],
            calibration["estimator_beta"],
            calibration["estimator_beta_median"],
            calibration["estimator_beta_std"],
            calibration["population_estimator_beta"],
        )
    ]
    for row in frozen_records:
        far_tail_beta = float(row["far_tail_gate_beta"])
        row["gate_estimator_reference_beta"] = apply_beta_calibration(
            far_tail_beta, calibration
        )
        reference_std = float(np.interp(
            far_tail_beta,
            np.asarray(calibration["theory_beta"], dtype=float),
            np.asarray(calibration["estimator_beta_std"], dtype=float),
        ))
        row["gate_estimator_reference_std"] = reference_std
        row["absolute_gate_estimator_reference_error"] = abs(
            float(row["frozen_gate_beta_hat"])
            - float(row["gate_estimator_reference_beta"])
        )
        row["gate_estimator_reference_z_score"] = (
            (
                float(row["frozen_gate_beta_hat"])
                - float(row["gate_estimator_reference_beta"])
            ) / reference_std
            if reference_std > 0.0 else float("nan")
        )

    if cfg["purpose"] == "rank_transition":
        frozen_summary = {
            "skipped": True,
            "ready": False,
            "stationarity_ready": False,
            "reference_ready": False,
            "num_trajectories": 0,
            "points": [],
            "interpretation": (
                "Optimizer-off controls are intentionally omitted from the isolated "
                "rank-transition diagnostic; they were validated by the response-gate "
                "calibration and are not needed to locate the task/rank transition."
            ),
        }
        fisher_instrument_rows = []
        fisher_instrument_summary = {
            "skipped": True,
            "ready": False,
            "num_points": 0,
            "num_qualified_points": 0,
            "points": [],
            "interpretation": (
                "The isolated rank-transition diagnostic does not calibrate the "
                "Fisher response instrument."
            ),
        }
    else:
        frozen_summary = _frozen_control_summary(frozen_records, cfg)
        fisher_instrument = actuator_fisher_instrument_calibration(
            eta_values=[float(value) for value in cfg["eta_values"]],
            kappa=float(cfg["kappa_act"]),
            zeta_star=float(cfg["zeta_star_act"]),
            width=float(cfg["drift_width_act"]),
            tau_min=float(cfg["tau_min"]),
            tau_max=float(cfg["tau_max"]),
            tail_fraction=float(cfg["tail_fraction"]),
            estimator=str(cfg["beta_estimator"]),
            units_per_snapshot=int(max(cfg["hidden_sizes"])),
            measurement_snapshots=int(cfg["measurement_snapshots"]),
            replicates=int(cfg["fisher_instrument_replicates"]),
            relative_delta=float(cfg["fisher_instrument_relative_delta"]),
            scales=list(cfg["fisher_instrument_scales"]),
            min_abs_delta_beta=float(cfg["min_response_delta_beta"]),
            kl_method=str(cfg["kl_method"]),
            kl_bins=int(cfg["kl_bins"]),
            kl_grid_size=int(cfg["kl_grid_size"]),
            min_r_squared=float(cfg["fisher_instrument_min_r_squared"]),
            max_relative_rmse=float(
                cfg["fisher_instrument_max_relative_rmse"]
            ),
            max_noise_fraction=float(
                cfg["fisher_instrument_max_noise_fraction"]
            ),
            max_fisher_fold_range=float(
                cfg["fisher_instrument_max_fold_range"]
            ),
            max_reference_factor=float(
                cfg["fisher_instrument_max_reference_factor"]
            ),
            min_qualified_fraction=float(
                cfg["fisher_instrument_min_qualified_fraction"]
            ),
            seed=int(cfg["seed"]) + 7_000_003,
            max_log_slope_error=float(
                cfg["fisher_instrument_max_log_slope_error"]
            ),
        )
        fisher_instrument_rows = fisher_instrument["rows"]
        fisher_instrument_summary = fisher_instrument["summary"]
    summary = _enforce_frozen_control_readiness(summary, frozen_summary)
    summary = _enforce_fisher_instrument_readiness(
        summary,
        fisher_instrument_summary,
        bool(cfg["require_fisher_instrument_calibration"]),
    )
    summary.update({
        "num_trajectories": len(trajectory_records),
        "num_stationary_trajectories": int(sum(
            row["stationary"] for row in trajectory_records
        )),
        "num_resolved_trajectories": int(sum(
            row["resolved_beta"] for row in trajectory_records
        )),
        "num_broad_side_trajectories": int(sum(
            row["in_broad_side"] for row in trajectory_records
        )),
        "device": str(device),
        "gate_beta_estimator_calibration": {
            "spectral_coordinate": "gate_transport_Gamma",
            "estimator": str(cfg["beta_estimator"]),
            "tail_fraction": float(cfg["tail_fraction"]),
            "units_per_snapshot": int(calibration["units_per_snapshot"]),
            "calibration_replicates": int(calibration["calibration_replicates"]),
            "seed": int(calibration["seed"]),
            "strictly_monotone": bool(calibration["strictly_monotone"]),
            "invertible_on_grid": bool(calibration["invertible_on_grid"]),
            "theory_beta_min": float(calibration["theory_beta"][0]),
            "theory_beta_max": float(calibration["theory_beta"][-1]),
            "estimator_beta_min": float(calibration["estimator_beta"][0]),
            "estimator_beta_max": float(calibration["estimator_beta"][-1]),
            "max_relative_chart_distortion": float(max(
                row["relative_chart_distortion"] for row in calibration_rows
            )),
            "family_scope": (
                "Actuator-only base-gate-rate reference family. This chart is not "
                "applied to realized dynamic transport: input/state-dependent gates "
                "define a different finite-width family. Reuse the machinery, not "
                "this curve, for other spectral coordinates or families."
            ),
        },
    })
    write_csv(output_dir / "stationarity_windows.csv", window_records)
    write_csv(output_dir / "stationarity_trajectories.csv", trajectory_records)
    write_csv(output_dir / "stationarity_points.csv", point_records)
    write_csv(output_dir / "stationarity_frozen_ablation.csv", frozen_records)
    write_csv(
        output_dir / "fisher_instrument_calibration.csv",
        fisher_instrument_rows,
    )
    write_csv(output_dir / "beta_estimator_calibration.csv", calibration_rows)
    save_arrays(output_dir / "stationarity_spectra.npz", **arrays)
    write_json(output_dir / "resolved_config.json", cfg)
    write_json(output_dir / "summary.json", summary)
    return summary
