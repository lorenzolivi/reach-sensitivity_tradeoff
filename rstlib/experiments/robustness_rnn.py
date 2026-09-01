"""Experiment 1 realistic layer: Fisher-only versus RSB in DiagGate + AdamW.

The operating domain is learned on selection seeds and frozen before any
confirmatory trajectory is evaluated.  Both prescriptions select from the same
stationary, task-feasible control ladder.  Fresh evaluation seeds are then
continued under matched AdamW minibatches, matched actuator noise, one feedback
law, and identical action and energy limits.  The primary arm issues an equal
law-space command and compares matched controller-on and controller-off paths.
Native continued AdamW is retained as a separately labelled negative control
and nonadditive KL-channel comparison.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from rstlib.experiments.decoupling_rnn import (
    _beta_from_pooled_spectrum,
    _block_pooled_beta_estimates,
    _clone_state,
    _decoupling_cfg,
    _make_actuator,
    _pool_tau_snapshots,
    _stationarity_diagnostics,
    _train_baseline,
)
from rstlib.experiments.emergent import (
    _estimate_model_beta,
    _make_delay_batch,
    _select_device,
    _torch,
)
from rstlib.core.io_utils import write_csv, write_json
from rstlib.core.measurement import spectral_fisher_varlog, symmetric_kl_spectra
from rstlib.core.strategy_comparison import (
    EXPERIMENT1_PROTOCOL_VERSION,
    POOLED_EMPIRICAL_ESTIMATOR,
    POOLED_LAW_ESTIMATOR,
    alternating_command_target,
    analyze_command_endpoints,
    assert_matching_estimator_class,
    calibrate_reference_schedule,
    calibrate_step_response_cadence,
    claim_status,
    command_phase_schedule,
    covariance_aware_power,
    evaluation_reliability_gate,
    first_exit_time,
    interior_seeking_equal_kl_beta_target,
    law_space_bracketing_reference_control,
    linearized_actuator_reachability,
    matched_truncated_pareto_symmetric_kl,
    normalized_auc,
    paired_passive_differences,
    parse_sequence,
    restricted_mean_time,
    restricted_region_time,
    select_strategies,
    sustained_recovery_time,
    truncated_pareto_law_midpoint,
)


def _rnn_cfg(config: Mapping) -> dict:
    exp = dict(config.get("exp1", {}))
    profile = dict(config.get("profile", {}))
    cfg = _decoupling_cfg(dict(config))
    mapping = {
        "hidden_size": "rnn_hidden_size",
        "input_dim": "rnn_input_dim",
        "sequence_length": "rnn_sequence_length",
        "batch_size": "rnn_batch_size",
        "base_train_steps": "rnn_base_train_steps",
        "base_measurement_steps": "rnn_base_measurement_steps",
        "baseline_native_windows": "rnn_baseline_native_windows",
        "measurement_snapshots": "rnn_measurement_snapshots",
        "measurement_blocks": "rnn_measurement_blocks",
        "device": "rnn_device",
        "num_threads": "rnn_num_threads",
    }
    for target, source in mapping.items():
        if source in exp:
            cfg[target] = exp[source]
    cfg["task_type"] = str(exp.get("task_type", "kernel_memory"))
    cfg["base_delay"] = int(min(parse_sequence(
        exp.get("task_delay_candidates", [12, 24, 36]), int
    )))
    actuator_relaxation_steps = (
        float(cfg["drift_width_act"]) / float(cfg["kappa_act"])
    )
    settle_multipliers = sorted(set(parse_sequence(
        exp.get(
            "rnn_command_settle_relaxation_multipliers",
            [0.0, 0.25, 0.5, 1.0, 2.0, 3.0],
        ),
        float,
    )))
    if "rnn_command_settle_candidates" in exp:
        settle_candidates = sorted(set(parse_sequence(
            exp["rnn_command_settle_candidates"], int
        )))
        settle_multipliers = [
            float(value / actuator_relaxation_steps)
            for value in settle_candidates
        ]
    else:
        settle_candidates = sorted(set(
            int(math.ceil(multiplier * actuator_relaxation_steps))
            for multiplier in settle_multipliers
        ))
    command_minimum_valid_fraction = float(exp.get(
        "rnn_command_cadence_minimum_valid_fraction", 0.80
    ))
    power_pilot = bool(exp.get("power_pilot", False))
    base_seed = int(exp.get("seed", profile.get("seed", 0)))
    power_pilot_seed_offset = int(exp.get(
        "power_pilot_seed_offset", 100_000_000
    ))
    if power_pilot_seed_offset < 10_000_000:
        raise ValueError("power_pilot_seed_offset must reserve a disjoint seed namespace")
    cfg.update({
        "protocol_version": EXPERIMENT1_PROTOCOL_VERSION,
        "profile_name": str(profile.get("name", "smoke")),
        "base_seed": base_seed,
        "seed": base_seed + power_pilot_seed_offset if power_pilot else base_seed,
        "seed_namespace": (
            "publication_power_pilot" if power_pilot
            else "confirmatory_or_smoke"
        ),
        "power_pilot": power_pilot,
        "power_pilot_seed_offset": power_pilot_seed_offset,
        "calibration_schedule_frozen": bool(exp.get(
            "calibration_schedule_frozen", False
        )),
        "confirmatory": bool(exp.get(
            "confirmatory", str(profile.get("name", "smoke")) == "full"
        )),
        "calibration_only": bool(exp.get("calibration_only", False)),
        "preregistration_frozen": bool(exp.get("preregistration_frozen", False)),
        "confidence": float(exp.get("confidence", 0.95)),
        "bootstrap": int(exp.get("bootstrap", 1000)),
        "minimum_evaluation_seeds": int(exp.get("minimum_evaluation_seeds", 3)),
        "task_noninferiority_margin": float(exp.get("task_noninferiority_margin", 0.03)),
        "disturbed_task_noninferiority_margin": float(exp.get(
            "disturbed_task_noninferiority_margin",
            exp.get("task_noninferiority_margin", 0.03),
        )),
        "task_retention_margin": float(exp.get(
            "task_retention_margin",
            exp.get(
                "disturbed_task_noninferiority_margin",
                exp.get("task_noninferiority_margin", 0.03),
            ),
        )),
        "task_min_score": float(exp.get("task_min_score", 0.60)),
        "task_calibration_threshold": float(exp.get("task_calibration_threshold", 0.70)),
        "task_delay_candidates": sorted(set(parse_sequence(
            exp.get("task_delay_candidates", [12, 24, 36]), int
        ))),
        "epsilon_kl": float(exp.get("epsilon_kl", 0.02)),
        # Law-placement tolerance: maximum symmetric KL between a realized
        # evaluation baseline law and its strategy's selected law. Distinct
        # from the maintenance tolerance epsilon_kl by design; the freeze
        # review ratifies both values independently in the manuscript protocol.
        "epsilon_place": float(exp.get("epsilon_place", 0.02)),
        # Floor-censoring: a baseline law whose snapshot estimates pin at the
        # numerical beta floor beyond this fraction is flagged as censored
        # rather than treated as an ordinary estimate.
        "maximum_law_floor_fraction": float(exp.get(
            "maximum_law_floor_fraction", 0.25
        )),
        "fisher_information_cap": float(exp.get(
            "rnn_fisher_information_cap", exp.get("fisher_information_cap", 4.0)
        )),
        "steerability_floor": float(exp.get(
            "rnn_steerability_floor", exp.get("steerability_floor", 0.01)
        )),
        "upper_beta_margin": float(exp.get("upper_beta_margin", 0.05)),
        "allow_diagnostic_selection": bool(exp.get("allow_diagnostic_selection", False)),
        "control_values": parse_sequence(exp.get("rnn_control_values", []), float),
        "task_calibration_seeds": int(exp.get("rnn_task_calibration_seeds", 2)),
        "selection_seeds": int(exp.get("rnn_selection_seeds", 3)),
        "evaluation_seeds": int(exp.get("rnn_evaluation_seeds", 4)),
        "disturbance_trajectories": int(exp.get("rnn_disturbance_trajectories", 2)),
        "disturbance_horizon_blocks": int(exp.get("rnn_disturbance_horizon_blocks", 10)),
        "disturbance_block_steps": int(exp.get("rnn_disturbance_block_steps", 40)),
        "disturbance_calibration_mode": str(exp.get(
            "disturbance_calibration_mode",
            "frozen" if str(profile.get("name", "smoke")) == "full" else "calibrate",
        )),
        "disturbance_calibration_probe_horizon_blocks": int(exp.get(
            "disturbance_calibration_probe_horizon_blocks", 24
        )),
        "disturbance_calibration_target_exit_fraction": float(exp.get(
            "disturbance_calibration_target_exit_fraction", 0.50
        )),
        "disturbance_calibration_max_immediate_exit_fraction": float(exp.get(
            "disturbance_calibration_max_immediate_exit_fraction", 0.25
        )),
        "disturbance_calibration_minimum_horizon_blocks": int(exp.get(
            "disturbance_calibration_minimum_horizon_blocks", 3
        )),
        "disturbance_calibration_seeds": int(exp.get(
            "rnn_disturbance_calibration_seeds", 3
        )),
        "disturbance_calibration_trajectories": int(exp.get(
            "rnn_disturbance_calibration_trajectories", 2
        )),
        "disturbance_candidate_block_steps": sorted(set(parse_sequence(
            exp.get("rnn_disturbance_candidate_block_steps", [6, 12, 24, 48]),
            int,
        ))),
        "disturbance_measurement_snapshots": int(exp.get(
            "rnn_disturbance_measurement_snapshots", 6
        )),
        "recovery_horizon_blocks": int(exp.get(
            "rnn_recovery_horizon_blocks", 12
        )),
        "command_cadence_calibration_mode": str(exp.get(
            "command_cadence_calibration_mode",
            "frozen" if str(profile.get("name", "smoke")) == "full" else "calibrate",
        )),
        "command_cadence_calibration_seeds": int(exp.get(
            "rnn_command_cadence_calibration_seeds", 6
        )),
        "command_cadence_calibration_trajectories": int(exp.get(
            "rnn_command_cadence_calibration_trajectories", 1
        )),
        "command_settle_candidates": settle_candidates,
        "command_settle_relaxation_multipliers": settle_multipliers,
        "actuator_linear_relaxation_steps": actuator_relaxation_steps,
        "command_settle_steps": int(exp.get("rnn_command_settle_steps", 600)),
        "command_measurement_steps": int(exp.get(
            "rnn_command_measurement_steps", 60
        )),
        "command_measurement_snapshots": int(exp.get(
            "rnn_command_measurement_snapshots",
            exp.get("rnn_measurement_snapshots", cfg["measurement_snapshots"]),
        )),
        "command_reference_log_displacement": (
            float(exp["rnn_command_reference_log_displacement"])
            if exp.get("rnn_command_reference_log_displacement")
            not in {None, ""}
            else None
        ),
        "command_cadence_minimum_reference_response": float(exp.get(
            "rnn_command_cadence_minimum_reference_response", 0.01
        )),
        "command_cadence_minimum_sign_agreement": float(exp.get(
            "rnn_command_cadence_minimum_sign_agreement", 0.80
        )),
        "command_cadence_minimum_expected_sign_consistency": float(exp.get(
            "rnn_command_cadence_minimum_expected_sign_consistency",
            0.80,
        )),
        "command_cadence_maximum_relative_error": float(exp.get(
            "rnn_command_cadence_maximum_relative_error", 0.30
        )),
        "command_cadence_minimum_valid_fraction": (
            command_minimum_valid_fraction
        ),
        "command_cadence_maximum_estimator_floor_fraction": float(exp.get(
            "rnn_command_cadence_maximum_estimator_floor_fraction",
            1.0 - command_minimum_valid_fraction,
        )),
        "command_cadence_maximum_below_registered_fraction": float(exp.get(
            "rnn_command_cadence_maximum_below_registered_fraction",
            1.0 - command_minimum_valid_fraction,
        )),
        "recovery_displacement_kl_multiplier": float(exp.get(
            "recovery_displacement_kl_multiplier", 4.0
        )),
        "disturbance_classes": parse_sequence(
            exp.get("disturbance_classes_rnn", [
                "native_adamw_negative_control",
                "spectral_command_tracking",
            ]), str
        ),
        "primary_disturbance": str(exp.get(
            "primary_disturbance_rnn", "spectral_command_tracking"
        )),
        "command_target_rule": str(exp.get(
            "rnn_command_target_rule",
            "alternating_interior_seeking_equal_kl",
        )),
        "command_expected_route_sign": int(exp.get(
            "rnn_command_expected_route_sign", -1
        )),
        "command_dwell_settle_multiple": float(exp.get(
            "rnn_command_dwell_settle_multiple", 2.0
        )),
        "command_alternation_cycles": int(exp.get(
            "rnn_command_alternation_cycles", 2
        )),
        "actuator_eta_min": float(exp.get(
            "rnn_actuator_eta_min", min(cfg.get("knob_min", 1.0e-4), 5.0e-4)
        )),
        "actuator_eta_max": float(exp.get(
            "rnn_actuator_eta_max", max(cfg.get("knob_max", 1.0e-2), 5.0e-2)
        )),
        "actuator_log_margin": float(exp.get(
            "rnn_actuator_log_margin", 0.12
        )),
        "command_beta_lower_bound": float(exp.get(
            "rnn_command_beta_lower_bound", 0.05
        )),
        "minimum_evaluation_reliability_fraction": float(exp.get(
            "minimum_evaluation_reliability_fraction", 0.90
        )),
        "input_shift_start_block": int(exp.get("input_shift_start_block", 3)),
        "input_shift_end_block": int(exp.get("input_shift_end_block", 6)),
        "input_shift_scale": float(exp.get("input_shift_scale", 1.25)),
        "input_shift_ar": float(exp.get("input_shift_ar", 0.35)),
        "recovery_fraction": float(exp.get("recovery_fraction", 0.90)),
        "recovery_sustain_blocks": int(exp.get("recovery_sustain_blocks", 2)),
        "retraining_delay_factor": float(exp.get("rnn_retraining_delay_factor", 1.25)),
        "min_stationary_fraction": float(exp.get("rnn_min_stationary_fraction", 2.0 / 3.0)),
        "min_effective_rank": float(exp.get("rnn_min_effective_rank", 2.0)),
        "min_support_fraction": float(exp.get("rnn_min_support_fraction", 0.70)),
        "max_lambda_ratio": float(exp.get("rnn_max_lambda_ratio", 100.0)),
        "max_boundary_hit_fraction": float(exp.get("rnn_max_boundary_hit_fraction", 0.10)),
        "controller_feedback": float(exp.get("rnn_controller_feedback", 0.8)),
        "controller_max_log_action": float(exp.get("rnn_controller_max_log_action", 0.12)),
        "controller_energy_budget": float(exp.get("rnn_controller_energy_budget", 0.15)),
        "power_target": float(exp.get("power_target", 0.80)),
        "power_max_pairs": int(exp.get("power_max_pairs", 64)),
        "power_simulations": int(exp.get("power_simulations", 4000)),
    })
    if len(cfg["control_values"]) < 3:
        raise ValueError("rnn_control_values must contain at least three controls")
    if any(value <= 0.0 for value in cfg["control_values"]):
        raise ValueError("rnn_control_values must be positive")
    if cfg["control_values"] != sorted(cfg["control_values"]):
        raise ValueError("rnn_control_values must be strictly ordered")
    if not cfg["task_delay_candidates"]:
        raise ValueError("task_delay_candidates cannot be empty")
    if max(cfg["task_delay_candidates"]) >= int(cfg["sequence_length"]):
        raise ValueError("task delays must be shorter than the RNN sequence")
    if str(cfg["primary_disturbance"]) not in cfg["disturbance_classes"]:
        raise ValueError("primary_disturbance_rnn must be in disturbance_classes_rnn")
    if cfg["disturbance_calibration_mode"] not in {"calibrate", "frozen"}:
        raise ValueError("disturbance_calibration_mode must be calibrate or frozen")
    if cfg["command_cadence_calibration_mode"] not in {"calibrate", "frozen"}:
        raise ValueError(
            "command_cadence_calibration_mode must be calibrate or frozen"
        )
    if not cfg["disturbance_candidate_block_steps"] or any(
        value <= 0 for value in cfg["disturbance_candidate_block_steps"]
    ):
        raise ValueError("RNN disturbance block-step candidates must be positive")
    disturbance_snapshots = int(cfg["disturbance_measurement_snapshots"])
    if disturbance_snapshots < 2 or any(
        value < disturbance_snapshots or value % disturbance_snapshots
        for value in cfg["disturbance_candidate_block_steps"]
    ):
        raise ValueError(
            "RNN disturbance cadences must be integer multiples of the "
            "pooled-law snapshot count"
        )
    baseline_windows = int(cfg["baseline_native_windows"])
    baseline_steps = int(cfg["base_measurement_steps"])
    if baseline_windows < 1 or baseline_steps % baseline_windows:
        raise ValueError(
            "RNN baseline measurement must split into equal native windows"
        )
    baseline_window_steps = baseline_steps // baseline_windows
    command_snapshots = int(cfg["command_measurement_snapshots"])
    if command_snapshots < 2 or int(cfg["command_measurement_steps"]) < command_snapshots:
        raise ValueError(
            "RNN command measurement windows need at least two distinct snapshots"
        )
    if (
        int(cfg["command_measurement_steps"]) != baseline_window_steps
        or command_snapshots != int(cfg["measurement_snapshots"])
    ):
        raise ValueError(
            "RNN command measurement duration and snapshot count must exactly "
            "match one final baseline native window"
        )
    if not cfg["command_settle_candidates"] or any(
        value < 0 for value in cfg["command_settle_candidates"]
    ):
        raise ValueError("RNN command settle candidates must be nonnegative")
    if len(cfg["command_settle_candidates"]) < 2:
        raise ValueError(
            "RNN command calibration requires two distinct long candidates"
        )
    if int(cfg["command_settle_steps"]) < 0:
        raise ValueError("RNN command settle steps must be nonnegative")
    if int(cfg["command_cadence_calibration_seeds"]) < 1:
        raise ValueError("RNN command cadence calibration needs at least one seed")
    if int(cfg["command_cadence_calibration_trajectories"]) < 1:
        raise ValueError(
            "RNN command cadence calibration needs at least one trajectory"
        )
    if float(cfg["command_cadence_minimum_reference_response"]) <= 0.0:
        raise ValueError("minimum command reference response must be positive")
    if not 0.0 < float(cfg["command_cadence_minimum_sign_agreement"]) <= 1.0:
        raise ValueError("command cadence sign agreement must lie in (0, 1]")
    if not 0.0 < float(
        cfg["command_cadence_minimum_expected_sign_consistency"]
    ) <= 1.0:
        raise ValueError(
            "command cadence expected-sign consistency must lie in (0, 1]"
        )
    if float(cfg["command_cadence_maximum_relative_error"]) < 0.0:
        raise ValueError("command cadence relative error must be nonnegative")
    if not 0.0 < float(cfg["command_cadence_minimum_valid_fraction"]) <= 1.0:
        raise ValueError("command cadence valid fraction must lie in (0, 1]")
    controls = np.asarray(cfg["control_values"], dtype=float)
    if (
        controls.size < 3
        or np.any(~np.isfinite(controls))
        or np.any(controls <= 0.0)
        or np.any(np.diff(controls) <= 0.0)
    ):
        raise ValueError(
            "the RNN operating ladder needs at least three finite, positive, "
            "strictly increasing controls"
        )
    relaxation_steps = float(cfg["actuator_linear_relaxation_steps"])
    if any(value < 0.0 for value in cfg[
        "command_settle_relaxation_multipliers"
    ]):
        raise ValueError("RNN command settle multipliers must be nonnegative")
    if len(cfg["command_settle_candidates"]) < 2:
        raise ValueError(
            "RNN command calibration requires two distinct settle candidates"
        )
    long_validation, long_reference = cfg["command_settle_candidates"][-2:]
    if (
        long_validation < math.ceil(2.0 * relaxation_steps)
        or long_reference < math.ceil(3.0 * relaxation_steps)
    ):
        raise ValueError(
            "the two longest RNN command cadences must reach at least two and "
            "three actuator relaxation times"
        )
    for key in (
        "command_cadence_maximum_estimator_floor_fraction",
        "command_cadence_maximum_below_registered_fraction",
    ):
        if not 0.0 <= float(cfg[key]) < 1.0:
            raise ValueError(f"{key} must lie in [0, 1)")
    if int(cfg["command_expected_route_sign"]) not in {-1, 1}:
        raise ValueError("RNN command expected route sign must be -1 or +1")
    if float(cfg["command_dwell_settle_multiple"]) < 1.0:
        raise ValueError("RNN command dwell must be at least one settle time")
    if int(cfg["command_alternation_cycles"]) < 1:
        raise ValueError("RNN command alternation cycles must be positive")
    if float(cfg["controller_max_log_action"]) <= 0.0:
        raise ValueError("RNN controller action limit must be positive")
    if float(cfg["controller_energy_budget"]) <= 0.0:
        raise ValueError("RNN controller energy budget must be positive")
    if (
        bool(cfg["calibration_schedule_frozen"])
        and (bool(cfg["preregistration_frozen"]) or bool(cfg["power_pilot"]))
        and str(cfg["command_cadence_calibration_mode"]) == "frozen"
        and (
            cfg["command_reference_log_displacement"] is None
            or float(cfg["command_reference_log_displacement"]) <= 0.0
        )
    ):
        raise ValueError(
            "a frozen Experiment 1 run requires the reviewed strategy-blind "
            "reference log displacement"
        )
    if not (
        0.0 < float(cfg["actuator_eta_min"])
        < float(min(cfg["control_values"]))
        and float(cfg["actuator_eta_max"])
        > float(max(cfg["control_values"]))
    ):
        raise ValueError(
            "RNN actuator bounds must strictly contain the operating ladder"
        )
    if float(cfg["actuator_log_margin"]) < 0.0:
        raise ValueError("RNN actuator log margin must be nonnegative")
    if 2.0 * float(cfg["actuator_log_margin"]) >= math.log(
        float(cfg["actuator_eta_max"]) / float(cfg["actuator_eta_min"])
    ):
        raise ValueError("RNN actuator margin leaves no admissible interior")
    if float(cfg["recovery_displacement_kl_multiplier"]) <= 1.0:
        raise ValueError("recovery displacement must begin outside the KL region")
    if str(cfg["command_target_rule"]) != (
        "alternating_interior_seeking_equal_kl"
    ):
        raise ValueError(
            "the realistic Experiment 1 arm requires the registered "
            "alternating interior-seeking equal-KL command rule"
        )
    command_lower = float(cfg["command_beta_lower_bound"])
    command_upper = 1.0 - float(cfg["upper_beta_margin"])
    if not 0.0 < command_lower < command_upper:
        raise ValueError(
            "RNN command beta bounds must satisfy 0 < lower < 1 - upper margin"
        )
    if not 0.0 < float(cfg["minimum_evaluation_reliability_fraction"]) <= 1.0:
        raise ValueError(
            "minimum_evaluation_reliability_fraction must lie in (0, 1]"
        )
    command_center = truncated_pareto_law_midpoint(
        command_lower,
        command_upper,
        float(cfg["tau_min"]),
        float(cfg["tau_max"]),
    )
    try:
        interior_seeking_equal_kl_beta_target(
            command_center,
            float(cfg["recovery_displacement_kl_multiplier"])
            * float(cfg["epsilon_kl"]),
            float(cfg["tau_min"]),
            float(cfg["tau_max"]),
            lower_beta=command_lower,
            upper_beta=command_upper,
        )
    except ValueError as error:
        raise ValueError(
            "the registered equal-KL command dose is not attainable across "
            "the RNN command interval"
        ) from error
    if "spectral_displacement_recovery" in cfg["disturbance_classes"]:
        raise ValueError(
            "the RNN checkpoint-pulse arm is retired; use spectral_command_tracking"
        )
    return cfg


def resolved_config(config: Mapping) -> dict:
    return _rnn_cfg(config)


def _resolve_command_schedule(cfg: dict, *, calibration: Mapping) -> dict:
    displacement = calibration.get(
        "reference_command_log_displacement",
        cfg.get("command_reference_log_displacement"),
    )
    schedule = command_phase_schedule(
        settle_steps=int(cfg["command_settle_steps"]),
        measurement_steps=int(cfg["command_measurement_steps"]),
        settle_multiple=float(cfg["command_dwell_settle_multiple"]),
        reference_log_displacement=displacement,
        maximum_log_action=float(cfg["controller_max_log_action"]),
        energy_budget=float(cfg["controller_energy_budget"]),
        cycles=int(cfg["command_alternation_cycles"]),
        cadence_ready=bool(calibration.get("ready", False)),
    )
    cfg["command_dwell_blocks"] = int(schedule["dwell_blocks"])
    cfg["recovery_horizon_blocks"] = int(schedule["horizon_blocks"])
    return schedule


def _fitted_law_kl(
    beta_a: float,
    beta_b: float,
    cfg: Mapping,
    *,
    estimator_a: str,
    estimator_b: str,
    context: str,
) -> float:
    return matched_truncated_pareto_symmetric_kl(
        beta_a,
        beta_b,
        float(cfg["tau_min"]),
        float(cfg["tau_max"]),
        estimator_a=estimator_a,
        estimator_b=estimator_b,
        context=context,
    )


def _pooled_empirical_kl(
    tau_a: np.ndarray,
    tau_b: np.ndarray,
    cfg: Mapping,
    *,
    estimator_a: str,
    estimator_b: str,
    context: str,
) -> float:
    assert_matching_estimator_class(
        estimator_a,
        estimator_b,
        context=context,
    )
    return symmetric_kl_spectra(
        tau_a,
        tau_b,
        n_bins=int(cfg["kl_bins"]),
        log_bounds=(
            math.log(float(cfg["tau_min"])),
            math.log(float(cfg["tau_max"])),
        ),
    )


def _heldout_task_score(
    model, cfg: Mapping, device, seed: int, *, delay: int | None = None,
    input_scale: float = 1.0, input_ar: float = 0.0,
) -> float:
    torch = _torch()
    selected_delay = int(cfg["base_delay"] if delay is None else delay)
    with torch.no_grad():
        x, target = _make_delay_batch(
            max(16, int(cfg["batch_size"])),
            int(cfg["sequence_length"]),
            selected_delay,
            int(cfg["input_dim"]),
            device,
            int(seed),
            task_type=str(cfg["task_type"]),
            input_scale=float(input_scale),
            input_ar=float(input_ar),
        )
        start = min(selected_delay, int(cfg["sequence_length"]) - 1)
        prediction = model(x)[:, start:, 0].reshape(-1)
        observed = target[:, start:, 0].reshape(-1)
        centered = observed - torch.mean(observed)
        denominator = torch.sum(centered * centered)
        if float(denominator.detach().cpu()) <= 0.0:
            return float("nan")
        score = 1.0 - torch.sum((observed - prediction) ** 2) / denominator
    return float(score.detach().cpu())


def _finite_median(
    rows: Sequence[Mapping], strategy: str, key: str
) -> float | None:
    """Median of finite per-strategy values, or None when none are finite."""
    values = np.asarray([
        float(row[key]) for row in rows
        if str(row.get("strategy")) == strategy
    ], dtype=float)
    values = values[np.isfinite(values)]
    return float(np.median(values)) if values.size else None


def _baseline_valid(baseline: Mapping, task_score: float, cfg: Mapping) -> tuple[bool, str]:
    reasons = []
    beta = float(baseline.get("beta_hat", float("nan")))
    if not bool(baseline.get("measurement_stationary", False)):
        reasons.append("nonstationary_center_law")
    if not np.isfinite(beta) or not 0.0 < beta < 1.0:
        reasons.append("beta_outside_rsb_side")
    floor_threshold = 1.0e-12
    samples = np.asarray(
        baseline.get("beta_measurement_samples", []), dtype=float
    )
    finite_samples = samples[np.isfinite(samples)]
    if finite_samples.size:
        floor_fraction = float(np.mean(finite_samples <= floor_threshold))
    else:
        floor_fraction = (
            1.0 if np.isfinite(beta) and beta <= floor_threshold else 0.0
        )
    if floor_fraction > float(cfg["maximum_law_floor_fraction"]):
        reasons.append("law_floor_censored")
    if not np.isfinite(task_score):
        reasons.append("task_score_nonfinite")
    if float(baseline.get("effective_rank", 0.0)) < float(cfg["min_effective_rank"]):
        reasons.append("effective_rank_below_floor")
    if float(baseline.get("support_fraction", 0.0)) < float(cfg["min_support_fraction"]):
        reasons.append("support_fraction_below_floor")
    if float(baseline.get("lambda_ratio", float("inf"))) > float(cfg["max_lambda_ratio"]):
        reasons.append("optimizer_sandwich_unbounded")
    if float(baseline.get("boundary_hit_fraction", 1.0)) > float(cfg["max_boundary_hit_fraction"]):
        reasons.append("actuator_boundary_clipping")
    if bool(baseline.get("active_mask_fallback", True)):
        reasons.append("active_population_fallback")
    return not reasons, ";".join(reasons)


def _calibrate_task_delay(cfg: dict, device) -> tuple[int, list[dict], bool]:
    midpoint = float(cfg["control_values"][len(cfg["control_values"]) // 2])
    threshold = float(cfg["task_calibration_threshold"])
    rows = []
    chosen = None
    root = int(cfg["seed"]) + 610_000
    for delay in cfg["task_delay_candidates"]:
        scores = []
        for replica in range(int(cfg["task_calibration_seeds"])):
            local = dict(cfg)
            local["base_delay"] = int(delay)
            seed = root + 1009 * replica + 37 * int(delay)
            baseline = _train_baseline(local, device, midpoint, seed, keep_state=True)
            scores.append(_heldout_task_score(
                baseline["model"], local, device, seed + 90_000, delay=int(delay)
            ))
        mean = float(np.mean(scores))
        qualified = bool(np.isfinite(mean) and mean >= threshold)
        rows.append({
            "delay": int(delay),
            "reference_control": midpoint,
            "mean_task_score": mean,
            "task_score_std": float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0,
            "threshold": threshold,
            "qualified": int(qualified),
        })
        if qualified:
            chosen = int(delay)
    if chosen is None:
        chosen = int(min(cfg["task_delay_candidates"]))
    return chosen, rows, any(bool(row["qualified"]) for row in rows)


def _signed_gain_interval(values: list[float], cfg: Mapping, seed: int) -> dict:
    slopes = np.asarray(values, dtype=float)
    slopes = slopes[np.isfinite(slopes)]
    if slopes.size == 0:
        return {
            "signed_route_gain": float("nan"),
            "signed_route_gain_ci_low": float("nan"),
            "signed_route_gain_ci_high": float("nan"),
            "steerability": float("nan"),
            "steerability_lcb": float("nan"),
            "gain_seed_pairs": 0,
        }
    mean = float(np.mean(slopes))
    if slopes.size < 2:
        lo = hi = mean
    else:
        rng = np.random.default_rng(seed)
        draws = np.asarray([
            np.mean(rng.choice(slopes, size=slopes.size, replace=True))
            for _ in range(int(cfg["bootstrap"]))
        ])
        alpha = 1.0 - float(cfg["confidence"])
        lo = float(np.quantile(draws, alpha / 2.0))
        hi = float(np.quantile(draws, 1.0 - alpha / 2.0))
    gain_lcb = 0.0 if lo <= 0.0 <= hi else min(abs(lo), abs(hi))
    return {
        "signed_route_gain": mean,
        "signed_route_gain_ci_low": lo,
        "signed_route_gain_ci_high": hi,
        "steerability": abs(mean),
        "steerability_lcb": float(gain_lcb),
        "gain_seed_pairs": int(slopes.size),
    }


def _aggregate_operating_domain(records: list[dict], cfg: Mapping) -> list[dict]:
    by_control: dict[int, list[dict]] = defaultdict(list)
    for row in records:
        by_control[int(row["control_index"])].append(row)
    aggregates = []
    controls = cfg["control_values"]
    for index, control in enumerate(controls):
        members = by_control.get(index, [])
        finite = [row for row in members if np.isfinite(float(row["beta"]))]
        valid = [row for row in members if bool(row["replica_valid"])]
        source = valid if valid else finite
        beta = float(np.mean([row["beta"] for row in source])) if source else float("nan")
        fisher = float(np.mean([row["fisher_information"] for row in source])) if source else float("nan")
        task = float(np.mean([row["task_score"] for row in source])) if source else float("nan")
        signed_slopes = []
        for replica in range(int(cfg["selection_seeds"])):
            own = next((row for row in members if int(row["replica"]) == replica), None)
            if own is None or not np.isfinite(float(own["beta"])):
                continue
            neighbour_indices = (1,) if index == 0 else ((len(controls) - 2,) if index == len(controls) - 1 else (index - 1, index + 1))
            neighbour_rows = []
            for neighbour_index in neighbour_indices:
                candidates = by_control.get(neighbour_index, [])
                match = next(
                    (row for row in candidates if int(row["replica"]) == replica), None
                )
                if match is not None and np.isfinite(float(match["beta"])):
                    neighbour_rows.append(match)
            if index == 0 and neighbour_rows:
                other = neighbour_rows[0]
                signed_slopes.append(
                    (float(other["beta"]) - float(own["beta"]))
                    / (math.log(float(other["control_value"])) - math.log(float(control)))
                )
            elif index == len(controls) - 1 and neighbour_rows:
                other = neighbour_rows[0]
                signed_slopes.append(
                    (float(own["beta"]) - float(other["beta"]))
                    / (math.log(float(control)) - math.log(float(other["control_value"])))
                )
            elif len(neighbour_rows) == 2:
                lo, hi = sorted(neighbour_rows, key=lambda row: row["control_index"])
                signed_slopes.append(
                    (float(hi["beta"]) - float(lo["beta"]))
                    / (math.log(float(hi["control_value"])) - math.log(float(lo["control_value"])))
                )
        gain = _signed_gain_interval(
            signed_slopes, cfg, int(cfg["seed"]) + 701_003 * (index + 1)
        )
        valid_fraction = float(len(valid) / max(1, len(members)))
        aggregates.append({
            "control_index": index,
            "control_value": float(control),
            "beta": beta,
            "reach": float(1.0 / beta) if np.isfinite(beta) and beta > 0.0 else float("nan"),
            "fisher_information": fisher,
            "fisher_stability": float(1.0 / fisher) if np.isfinite(fisher) and fisher > 0.0 else float("nan"),
            "task_score_selection": task,
            "task_score_selection_std": float(np.std(
                [row["task_score"] for row in source], ddof=1
            )) if len(source) > 1 else 0.0,
            "valid_replica_fraction": valid_fraction,
            "instrument_valid": bool(
                len(members) == int(cfg["selection_seeds"])
                and valid_fraction >= float(cfg["min_stationary_fraction"])
            ),
            **gain,
        })
    return aggregates


def _measure_operating_domain(
    cfg: Mapping, device, *, task_calibration_ready: bool,
) -> tuple[list[dict], list[dict]]:
    """Measure the registered ladder before applying either strategy selector."""
    records = []
    root = int(cfg["seed"]) + 720_000
    for control_index, eta in enumerate(cfg["control_values"]):
        for replica in range(int(cfg["selection_seeds"])):
            selection_seed = root + 1009 * replica
            baseline = _train_baseline(
                dict(cfg), device, float(eta), selection_seed, keep_state=True
            )
            score = _heldout_task_score(
                baseline["model"], cfg, device, selection_seed + 90_000
            )
            valid, reasons = _baseline_valid(baseline, score, cfg)
            tau = np.asarray(baseline["tau_gelr"], dtype=float)
            fisher = spectral_fisher_varlog(tau, float(cfg["tau_min"]))
            records.append({
                "control_index": control_index,
                "control_value": float(eta),
                "replica": replica,
                "seed": selection_seed,
                "beta": float(baseline["beta_hat"]),
                "fisher_information": float(fisher),
                "task_score": float(score),
                "measurement_stationary": int(
                    baseline["measurement_stationary"]
                ),
                "effective_rank": float(baseline["effective_rank"]),
                "support_fraction": float(baseline["support_fraction"]),
                "lambda_ratio": float(baseline["lambda_ratio"]),
                "boundary_hit_fraction": float(
                    baseline["boundary_hit_fraction"]
                ),
                "replica_valid": int(valid and task_calibration_ready),
                "invalid_reasons": reasons if task_calibration_ready else (
                    reasons + (";" if reasons else "")
                    + "task_difficulty_calibration_failed"
                ),
            })
    return records, _aggregate_operating_domain(records, cfg)


def _train_disturbance_block(
    *, model, optimizer, actuator, cfg: Mapping, device, seed: int,
    delay: int, input_scale: float, input_ar: float, global_step: int,
    steps: int | None = None,
) -> int:
    torch = _torch()
    block_steps = int(cfg["disturbance_block_steps"] if steps is None else steps)
    if block_steps < 1:
        raise ValueError("disturbance training steps must be positive")
    for offset in range(block_steps):
        optimizer.zero_grad(set_to_none=True)
        x, target = _make_delay_batch(
            int(cfg["batch_size"]),
            int(cfg["sequence_length"]),
            int(delay),
            int(cfg["input_dim"]),
            device,
            int(seed) + offset,
            task_type=str(cfg["task_type"]),
            input_scale=float(input_scale),
            input_ar=float(input_ar),
        )
        start = min(int(delay), int(cfg["sequence_length"]) - 1)
        prediction = model(x)
        loss = torch.nn.functional.mse_loss(
            prediction[:, start:, :], target[:, start:, :]
        )
        loss.backward()
        actuator.pre_optimizer_step(global_step + offset)
        optimizer.step()
        actuator(global_step + offset)
    return global_step + block_steps


def _measurement_offsets(block_steps: int, snapshots: int) -> list[int]:
    """Match the late-snapshot cadence used by a baseline native window."""
    steps = int(block_steps)
    count = int(snapshots)
    if steps < count or count < 2:
        raise ValueError("a pooled block law needs at least two measurement updates")
    interval = max(1, steps // count)
    offsets = list(range(interval, steps + 1, interval))
    if offsets[-1] != steps:
        offsets.append(steps)
    offsets = offsets[-count:]
    if len(offsets) != count:
        raise ValueError("block cadence is too short for distinct pooled snapshots")
    return offsets


def _complete_snapshot_pool(
    tau_snapshots: list[np.ndarray], expected: int, *, context: str
) -> np.ndarray:
    """Pool a law only when every registered spectral snapshot is present."""
    arrays = [np.asarray(values, dtype=float) for values in tau_snapshots]
    realized = sum(int(values.size > 0) for values in arrays)
    if len(arrays) != int(expected) or realized != int(expected):
        raise ValueError(
            f"{context}: incomplete pooled-window estimator "
            f"({realized}/{int(expected)} snapshots)"
        )
    return _pool_tau_snapshots(arrays)


def _measurement_window_diagnostics(
    *, snapshot_betas: list[float], tau_snapshots: list[np.ndarray],
    offsets: list[int], cfg: Mapping, pooled_beta: float,
) -> dict:
    """Return auditable within-window traces for resolution checks."""
    trace = np.asarray(snapshot_betas, dtype=float)
    finite = trace[np.isfinite(trace)]
    stationarity = _stationarity_diagnostics(
        finite,
        float(cfg["branch_stationary_rel_tol"]),
        float(cfg["branch_stationary_trend_t_max"]),
    )
    blocks = _block_pooled_beta_estimates(tau_snapshots, dict(cfg))

    def trace_json(values: np.ndarray | list[float] | list[int]) -> str:
        return json.dumps([
            float(value) if np.isfinite(value) else None
            for value in values
        ], separators=(",", ":"))

    return {
        "pooled_beta": float(pooled_beta),
        "measurement_snapshot_count_expected": int(len(offsets)),
        "measurement_snapshot_count_realized": int(finite.size),
        "measurement_complete": int(finite.size == len(offsets)),
        "measurement_offsets_json": trace_json(offsets),
        "beta_snapshot_trace_json": trace_json(trace),
        "beta_block_trace_json": trace_json(blocks),
        "beta_snapshot_mean": (
            float(np.mean(finite)) if finite.size else float("nan")
        ),
        "beta_snapshot_std": (
            float(np.std(finite, ddof=1)) if finite.size >= 2 else float("nan")
        ),
        "beta_block_std": (
            float(np.std(blocks, ddof=1)) if blocks.size >= 2 else float("nan")
        ),
        "beta_stationary_diagnostic": int(stationarity["stationary"]),
        "beta_stationarity_relative_drift": float(
            stationarity["relative_fitted_drift"]
        ),
        "beta_stationarity_trend_t": float(stationarity["trend_t"]),
        "beta_estimator_floor_fraction": (
            float(np.mean(finite <= 1.0e-12)) if finite.size else float("nan")
        ),
        "beta_below_registered_lower_fraction": (
            float(np.mean(finite < float(cfg["command_beta_lower_bound"])))
            if finite.size else float("nan")
        ),
    }


def _command_measurement_resolution(
    diagnostics: Mapping, cfg: Mapping,
) -> tuple[bool, str]:
    """Require a resolved branch law before it can calibrate a controller."""
    reasons = []
    pooled_beta = float(diagnostics.get("pooled_beta", float("nan")))
    lower_beta = float(cfg["command_beta_lower_bound"])
    upper_beta = 1.0 - float(cfg["upper_beta_margin"])
    if not bool(diagnostics.get("measurement_complete", False)):
        reasons.append("incomplete_pooled_measurement")
    if not bool(diagnostics.get("beta_stationary_diagnostic", False)):
        reasons.append("nonstationary_branch_law")
    if float(diagnostics.get(
        "beta_estimator_floor_fraction", float("inf")
    )) > float(cfg["command_cadence_maximum_estimator_floor_fraction"]):
        reasons.append("estimator_floor_fraction_exceeded")
    if float(diagnostics.get(
        "beta_below_registered_lower_fraction", float("inf")
    )) > float(cfg["command_cadence_maximum_below_registered_fraction"]):
        reasons.append("registered_lower_fraction_exceeded")
    if not np.isfinite(pooled_beta) or not lower_beta <= pooled_beta <= upper_beta:
        reasons.append("pooled_beta_outside_registered_command_interval")
    return not reasons, ";".join(reasons)


def _prefixed_measurement_diagnostics(
    prefix: str, diagnostics: Mapping,
) -> dict:
    return {
        f"{prefix}_{key}": value for key, value in diagnostics.items()
    }


def _empty_measurement_diagnostics(
    prefix: str, *, steps: int, snapshots: int, cfg: Mapping,
) -> dict:
    offsets = _measurement_offsets(steps, snapshots)
    diagnostics = _measurement_window_diagnostics(
        snapshot_betas=[float("nan")] * len(offsets),
        tau_snapshots=[],
        offsets=offsets,
        cfg=cfg,
        pooled_beta=float("nan"),
    )
    return _prefixed_measurement_diagnostics(prefix, diagnostics)


def _train_measured_disturbance_block(
    *, model, optimizer, actuator, cfg: Mapping, device, seed: int,
    delay: int, input_scale: float, input_ar: float, global_step: int,
    active_mask: np.ndarray, steps: int | None = None,
    snapshots: int | None = None,
) -> tuple[int, float, np.ndarray, int, dict]:
    """Advance one block and fit beta from a matched pooled spectral law."""
    block_steps = int(cfg["disturbance_block_steps"] if steps is None else steps)
    snapshot_count = int(
        cfg["disturbance_measurement_snapshots"]
        if snapshots is None else snapshots
    )
    offsets = _measurement_offsets(
        block_steps, snapshot_count
    )
    tau_snapshots: list[np.ndarray] = []
    beta_snapshots: list[float] = []
    completed = 0
    for endpoint in offsets:
        chunk = endpoint - completed
        global_step = _train_disturbance_block(
            model=model,
            optimizer=optimizer,
            actuator=actuator,
            cfg=cfg,
            device=device,
            seed=int(seed) + completed,
            delay=delay,
            input_scale=input_scale,
            input_ar=input_ar,
            global_step=global_step,
            steps=chunk,
        )
        completed = endpoint
        try:
            snapshot_beta, info = _estimate_model_beta(
                model,
                optimizer,
                float(cfg["learning_rate"]),
                dict(cfg),
                active_mask=active_mask,
                measure_optimizer=False,
            )
        except (ValueError, FloatingPointError):
            beta_snapshots.append(float("nan"))
            continue
        beta_snapshots.append(float(snapshot_beta))
        tau_snapshots.append(np.asarray(info["tau_gelr"], dtype=float))
    realized = len(tau_snapshots)
    try:
        pooled_tau = _complete_snapshot_pool(
            tau_snapshots,
            len(offsets),
            context="RNN disturbance block",
        )
    except ValueError:
        diagnostics = _measurement_window_diagnostics(
            snapshot_betas=beta_snapshots,
            tau_snapshots=tau_snapshots,
            offsets=offsets,
            cfg=cfg,
            pooled_beta=float("nan"),
        )
        return (
            global_step,
            float("nan"),
            np.asarray([], dtype=float),
            realized,
            diagnostics,
        )
    beta = _beta_from_pooled_spectrum(pooled_tau, dict(cfg))
    diagnostics = _measurement_window_diagnostics(
        snapshot_betas=beta_snapshots,
        tau_snapshots=tau_snapshots,
        offsets=offsets,
        cfg=cfg,
        pooled_beta=float(beta),
    )
    return global_step, float(beta), pooled_tau, realized, diagnostics


def _comparison_target_law(
    baseline: Mapping, cfg: Mapping,
) -> tuple[float, np.ndarray]:
    """Fit the target from the final certified, size-matched baseline window."""
    count = int(cfg["command_measurement_snapshots"])
    snapshots = list(baseline.get("tau_measurement_samples", []))
    if len(snapshots) < count:
        raise ValueError("baseline has too few snapshots for the comparison target")
    pooled_tau = _complete_snapshot_pool(
        snapshots[-count:], count, context="RNN baseline comparison target"
    )
    beta = _beta_from_pooled_spectrum(pooled_tau, dict(cfg))
    if not np.isfinite(beta):
        raise ValueError("comparison target beta is not finite")
    return float(beta), pooled_tau


def _calibrate_rnn_disturbance(
    cfg: dict, device, reference: Mapping,
) -> tuple[dict, list[dict], list[dict], list[dict]]:
    """Choose AdamW registration cadence and horizon at a neutral reference.

    Calibration follows open-loop native training at a deterministic
    noncandidate control. Candidate cadences are integer multiples of one
    pooled native-AdamW measurement block. The comparison controller is
    deliberately absent so neither prescription can influence the schedule.
    """
    if not bool(reference.get("ready", False)):
        rows = [{
            "mode": str(cfg["disturbance_calibration_mode"]),
            "block_steps": int(cadence),
            "native_block_multiple": "",
            "first_block_kl_median": "",
            "empirical_native_kl_multiple": "",
            "n_reference_paths": 0,
            "immediate_exit_fraction": "",
            "probe_horizon_exit_fraction": "",
            "admissible": 0,
        } for cadence in cfg["disturbance_candidate_block_steps"]]
        return {
            "status": str(reference.get(
                "status", "law_space_reference_unavailable"
            )),
            "ready": False,
            "mode": str(cfg["disturbance_calibration_mode"]),
            "reference": dict(reference),
            "selected_scale": None,
            "selected_block_steps": None,
            "selected_horizon": None,
            "epsilon_kl_calibrated": False,
            "calibration_data_enter_comparison": False,
        }, rows, [], []
    reference_eta = float(reference["reference_control"])
    if str(cfg["disturbance_calibration_mode"]) == "frozen":
        native_block_steps = int(cfg["disturbance_measurement_snapshots"])
        summary = {
            "status": "frozen_preregistered_schedule",
            "ready": True,
            "mode": "frozen",
            "reference": reference,
            "selected_scale": int(cfg["disturbance_block_steps"]),
            "selected_block_steps": int(cfg["disturbance_block_steps"]),
            "selected_horizon": int(cfg["disturbance_horizon_blocks"]),
            "native_unit": "one_pooled_native_adamw_measurement_block",
            "native_reference_block_steps": native_block_steps,
            "epsilon_kl_calibrated": False,
            "calibration_data_enter_comparison": False,
        }
        return summary, [{
            "mode": "frozen",
            "block_steps": int(cfg["disturbance_block_steps"]),
            "native_block_multiple": (
                int(cfg["disturbance_block_steps"]) / native_block_steps
            ),
            "first_block_kl_median": "",
            "empirical_native_kl_multiple": "",
            "n_reference_paths": "",
            "immediate_exit_fraction": "",
            "probe_horizon_exit_fraction": "",
            "admissible": 1,
        }], [], []

    candidates = [int(value) for value in cfg["disturbance_candidate_block_steps"]]
    snapshot_count = int(cfg["disturbance_measurement_snapshots"])
    if candidates[0] != snapshot_count:
        raise ValueError(
            "RNN disturbance calibration must start with one pooled native block"
        )
    probe_horizon = int(cfg["disturbance_calibration_probe_horizon_blocks"])
    measurement_plan = {
        (cadence, block): [
            (block - 1) * cadence + offset
            for offset in _measurement_offsets(cadence, snapshot_count)
        ]
        for cadence in candidates
        for block in range(1, probe_horizon + 1)
    }
    measurement_steps = sorted({
        step for steps in measurement_plan.values() for step in steps
    })
    measurement_set = set(measurement_steps)
    max_step = max(measurement_steps)
    exits: dict[float, list[float | None]] = {
        float(cadence): [] for cadence in candidates
    }
    first_block_kls: dict[int, list[float]] = {
        cadence: [] for cadence in candidates
    }
    path_rows: list[dict] = []
    baseline_rows: list[dict] = []
    valid_seed_count = 0
    root = int(cfg["seed"]) + 660_000

    for replica in range(int(cfg["disturbance_calibration_seeds"])):
        calibration_seed = root + 1009 * replica
        baseline = _train_baseline(
            cfg, device, reference_eta, calibration_seed, keep_state=True
        )
        score = _heldout_task_score(
            baseline["model"], cfg, device, calibration_seed + 90_000
        )
        valid, reasons = _baseline_valid(baseline, score, cfg)
        target_beta = float("nan")
        target_tau = np.asarray([], dtype=float)
        if valid:
            try:
                target_beta, target_tau = _comparison_target_law(baseline, cfg)
            except ValueError:
                valid = False
                reasons = "matched_baseline_target_law_unestimable"
            else:
                baseline["comparison_target_beta"] = float(target_beta)
                baseline["comparison_target_tau"] = target_tau
        baseline_rows.append({
            "replica": int(replica),
            "seed": int(calibration_seed),
            "reference_control": reference_eta,
            "beta": float(baseline["beta_hat"]),
            "comparison_target_beta": float(target_beta),
            "checkpoint_beta_diagnostic": float(baseline["beta_hat_final"]),
            "task_score": float(score),
            "measurement_stationary": int(baseline["measurement_stationary"]),
            "effective_rank": float(baseline["effective_rank"]),
            "support_fraction": float(baseline["support_fraction"]),
            "lambda_ratio": float(baseline["lambda_ratio"]),
            "boundary_hit_fraction": float(baseline["boundary_hit_fraction"]),
            "calibration_baseline_valid": int(valid),
            "invalid_reasons": reasons,
        })
        if not valid:
            continue
        valid_seed_count += 1
        active_mask = np.asarray(baseline["active_mask"], dtype=bool)
        for trajectory in range(int(cfg["disturbance_calibration_trajectories"])):
            model, optimizer = _clone_state(
                baseline["model"], baseline["optimizer"], dict(cfg)
            )
            path_seed = calibration_seed + 1_000_003 * trajectory
            actuator = _make_actuator(
                model, dict(cfg), reference_eta, path_seed + 77_000
            )
            tau_by_step: dict[int, np.ndarray] = {}
            global_step = 0
            for step in range(1, max_step + 1):
                global_step = _train_disturbance_block(
                    model=model,
                    optimizer=optimizer,
                    actuator=actuator,
                    cfg=cfg,
                    device=device,
                    seed=path_seed + 7_919 * step,
                    delay=int(cfg["base_delay"]),
                    input_scale=1.0,
                    input_ar=0.0,
                    global_step=global_step,
                    steps=1,
                )
                if step not in measurement_set:
                    continue
                try:
                    _, info = _estimate_model_beta(
                        model,
                        optimizer,
                        float(cfg["learning_rate"]),
                        dict(cfg),
                        active_mask=active_mask,
                        measure_optimizer=False,
                    )
                except (ValueError, FloatingPointError):
                    tau_by_step[step] = np.asarray([], dtype=float)
                else:
                    tau_by_step[step] = np.asarray(info["tau_gelr"], dtype=float)
            for cadence in candidates:
                kls = [0.0]
                for block in range(1, probe_horizon + 1):
                    times = measurement_plan[(cadence, block)]
                    snapshot_values = [tau_by_step[step] for step in times]
                    realized_snapshots = sum(
                        int(np.asarray(values).size > 0)
                        for values in snapshot_values
                    )
                    try:
                        pooled_tau = _complete_snapshot_pool(
                            snapshot_values,
                            snapshot_count,
                            context="native AdamW calibration block",
                        )
                    except ValueError:
                        pooled_tau = np.asarray([], dtype=float)
                        beta = float("nan")
                    else:
                        beta = _beta_from_pooled_spectrum(
                            pooled_tau, dict(cfg)
                        )
                    kl = (
                        _fitted_law_kl(
                            target_beta,
                            float(beta),
                            cfg,
                            estimator_a=POOLED_LAW_ESTIMATOR,
                            estimator_b=POOLED_LAW_ESTIMATOR,
                            context="native AdamW calibration pooled laws",
                        )
                        if np.isfinite(beta) else float("inf")
                    )
                    if np.isfinite(beta):
                        try:
                            full_kl = _pooled_empirical_kl(
                                target_tau,
                                pooled_tau,
                                cfg,
                                estimator_a=POOLED_EMPIRICAL_ESTIMATOR,
                                estimator_b=POOLED_EMPIRICAL_ESTIMATOR,
                                context="native AdamW calibration empirical laws",
                            )
                        except (ValueError, FloatingPointError):
                            full_kl = float("nan")
                    else:
                        full_kl = float("nan")
                    beta_to_full_ratio = (
                        float(kl / full_kl)
                        if np.isfinite(kl) and np.isfinite(full_kl) and full_kl > 0.0
                        else float("nan")
                    )
                    kls.append(kl)
                    path_rows.append({
                        "block_steps": int(cadence),
                        "seed": int(calibration_seed),
                        "trajectory": int(trajectory),
                        "block": int(block),
                        "adamw_updates": int(cadence * block),
                        "measurement_snapshots_expected": len(times),
                        "measurement_snapshots_realized": realized_snapshots,
                        "beta": float(beta),
                        "symmetric_kl": kl,
                        "beta_channel_kl": kl,
                        "full_spectral_kl_diagnostic": float(full_kl),
                        "beta_channel_to_full_kl_ratio_diagnostic": beta_to_full_ratio,
                        "full_minus_beta_kl_diagnostic": (
                            float(full_kl - kl)
                            if np.isfinite(full_kl) and np.isfinite(kl)
                            else float("nan")
                        ),
                        "inside_region": int(
                            np.isfinite(kl) and kl <= float(cfg["epsilon_kl"])
                        ),
                    })
                exits[float(cadence)].append(
                    first_exit_time(kls, float(cfg["epsilon_kl"]))
                )
                if np.isfinite(kls[1]):
                    first_block_kls[cadence].append(float(kls[1]))

    required_valid_seeds = max(
        2,
        int(math.ceil(
            float(cfg["min_stationary_fraction"])
            * int(cfg["disturbance_calibration_seeds"])
        )),
    )
    if valid_seed_count < required_valid_seeds:
        rows = [{
            "mode": "calibrate",
            "block_steps": int(cadence),
            "native_block_multiple": int(cadence // snapshot_count),
            "first_block_kl_median": (
                float(np.median(first_block_kls[cadence]))
                if first_block_kls[cadence] else ""
            ),
            "empirical_native_kl_multiple": "",
            "n_reference_paths": len(exits[float(cadence)]),
            "immediate_exit_fraction": "",
            "probe_horizon_exit_fraction": "",
            "admissible": 0,
        } for cadence in candidates]
        return {
            "status": "insufficient_valid_reference_baselines",
            "ready": False,
            "mode": "calibrate",
            "reference": reference,
            "valid_reference_seeds": valid_seed_count,
            "required_valid_reference_seeds": required_valid_seeds,
            "selected_scale": None,
            "selected_block_steps": None,
            "selected_horizon": None,
            "native_unit": "one_pooled_native_adamw_measurement_block",
            "native_reference_block_steps": snapshot_count,
            "epsilon_kl_calibrated": False,
            "calibration_seed_root": root,
            "calibration_data_enter_comparison": False,
        }, rows, path_rows, baseline_rows

    selected = calibrate_reference_schedule(
        exits,
        probe_horizon=probe_horizon,
        target_exit_fraction=float(
            cfg["disturbance_calibration_target_exit_fraction"]
        ),
        max_immediate_exit_fraction=float(
            cfg["disturbance_calibration_max_immediate_exit_fraction"]
        ),
        minimum_horizon=int(
            cfg["disturbance_calibration_minimum_horizon_blocks"]
        ),
    )
    native_values = first_block_kls[candidates[0]]
    native_median = (
        float(np.median(native_values)) if native_values else float("nan")
    )
    native_channel_rows = [
        row for row in path_rows
        if int(row["block_steps"]) == snapshot_count and int(row["block"]) == 1
    ]

    def finite_median(key: str) -> float | None:
        values = np.asarray([
            float(row[key]) for row in native_channel_rows
        ], dtype=float)
        values = values[np.isfinite(values)]
        return float(np.median(values)) if values.size else None

    def finite_distribution(key: str) -> dict:
        values = np.asarray([
            float(row[key]) for row in native_channel_rows
        ], dtype=float)
        values = values[np.isfinite(values)]
        if values.size == 0:
            return {"n": 0, "min": None, "q10": None, "median": None,
                    "q90": None, "max": None}
        return {
            "n": int(values.size),
            "min": float(np.min(values)),
            "q10": float(np.quantile(values, 0.10)),
            "median": float(np.median(values)),
            "q90": float(np.quantile(values, 0.90)),
            "max": float(np.max(values)),
        }

    channel_audit = {
        "status": "empirical_nonadditive_kl_channel_comparison",
        "scope": (
            "ratio of fitted-beta-law KL to full fixed-bin spectral KL; "
            "not an additive or orthogonal KL decomposition"
        ),
        "maintenance_implication": (
            "the primary maintenance region tracks the fitted tail-exponent "
            "law and deliberately does not certify full-shape maintenance"
        ),
        "n_native_reference_paths": len(native_channel_rows),
        "median_beta_channel_kl": finite_median("beta_channel_kl"),
        "median_full_spectral_kl": finite_median(
            "full_spectral_kl_diagnostic"
        ),
        "median_beta_channel_to_full_kl_ratio": finite_median(
            "beta_channel_to_full_kl_ratio_diagnostic"
        ),
        "beta_channel_to_full_kl_ratio_distribution": finite_distribution(
            "beta_channel_to_full_kl_ratio_diagnostic"
        ),
        "median_full_minus_beta_kl": finite_median(
            "full_minus_beta_kl_diagnostic"
        ),
    }
    valid_reference_baselines = [
        row for row in baseline_rows
        if bool(int(row.get("calibration_baseline_valid", 0)))
    ]
    command_reference = {
        "rule": str(cfg["command_target_rule"]),
        "registered_beta_interval": [
            float(cfg["command_beta_lower_bound"]),
            1.0 - float(cfg["upper_beta_margin"]),
        ],
        "target_kl_multiple_of_epsilon": float(
            cfg["recovery_displacement_kl_multiplier"]
        ),
        "valid_reference_baselines": len(valid_reference_baselines),
        "physical_checkpoint_injection": False,
    }
    candidate_by_scale = {
        float(row["scale"]): row for row in selected["candidates"]
    }
    rows = []
    for cadence in candidates:
        first_median = (
            float(np.median(first_block_kls[cadence]))
            if first_block_kls[cadence] else float("nan")
        )
        empirical_multiple = (
            first_median / native_median
            if np.isfinite(first_median) and np.isfinite(native_median) and native_median > 0.0
            else float("nan")
        )
        source = candidate_by_scale[float(cadence)]
        rows.append({
            "mode": "calibrate",
            "block_steps": int(cadence),
            "native_block_multiple": int(cadence // snapshot_count),
            "first_block_kl_median": first_median,
            "empirical_native_kl_multiple": empirical_multiple,
            "n_reference_paths": int(source["n_reference_paths"]),
            "immediate_exit_fraction": float(source["immediate_exit_fraction"]),
            "probe_horizon_exit_fraction": float(
                source["probe_horizon_exit_fraction"]
            ),
            "admissible": int(bool(source["admissible"])),
        })
    selected_steps = (
        int(round(float(selected["selected_scale"]))) if selected["ready"] else None
    )
    selected_row = (
        next(row for row in rows if row["block_steps"] == selected_steps)
        if selected_steps is not None else None
    )
    summary = {
        **{key: value for key, value in selected.items() if key != "candidates"},
        "mode": "calibrate",
        "reference": reference,
        "valid_reference_seeds": valid_seed_count,
        "required_valid_reference_seeds": required_valid_seeds,
        "selected_block_steps": selected_steps,
        "native_unit": "one_pooled_native_adamw_measurement_block",
        "native_reference_block_steps": snapshot_count,
        "native_reference_block_median_kl": native_median,
        "selected_empirical_native_kl_multiple": (
            selected_row["empirical_native_kl_multiple"]
            if selected_row is not None else None
        ),
        "probe_horizon": probe_horizon,
        "target_exit_fraction": float(
            cfg["disturbance_calibration_target_exit_fraction"]
        ),
        "max_immediate_exit_fraction": float(
            cfg["disturbance_calibration_max_immediate_exit_fraction"]
        ),
        "feedback_during_calibration": False,
        "epsilon_kl_calibrated": False,
        "calibration_seed_root": root,
        "calibration_data_enter_comparison": False,
        "channel_comparison_result": channel_audit,
        "command_reference": command_reference,
    }
    if selected["ready"]:
        cfg["disturbance_block_steps"] = int(selected_steps)
        cfg["disturbance_horizon_blocks"] = int(selected["selected_horizon"])
    return summary, rows, path_rows, baseline_rows


def _calibrate_rnn_command_cadence(
    cfg: dict, device, reference: Mapping,
) -> tuple[dict, list[dict], list[dict], list[dict]]:
    """Choose command settle time from a strategy-blind paired step response.

    A noncandidate reference checkpoint is cloned into symmetric log-control
    branches.  Every branch uses common minibatches and actuator noise, followed
    by the same pooled-law measurement window.  Only the calibration response
    can select the cadence; strategy identities and comparison outcomes are
    absent by construction.
    """
    measurement_steps = int(cfg["command_measurement_steps"])
    measurement_snapshots = int(cfg["command_measurement_snapshots"])
    if not bool(reference.get("ready", False)):
        rows = [{
            "mode": str(cfg["command_cadence_calibration_mode"]),
            "settle_steps": int(settle),
            "settle_relaxation_times": float(
                settle / float(cfg["actuator_linear_relaxation_steps"])
            ),
            "measurement_steps": measurement_steps,
            "measurement_snapshots": measurement_snapshots,
            "total_block_steps": int(settle) + measurement_steps,
            "n_planned_paths": 0,
            "n_joint_valid_paths": 0,
            "valid_fraction": 0.0,
            "admissible": 0,
        } for settle in cfg["command_settle_candidates"]]
        return {
            "status": str(reference.get(
                "status", "law_space_reference_unavailable"
            )),
            "ready": False,
            "mode": str(cfg["command_cadence_calibration_mode"]),
            "reference": dict(reference),
            "selected_settle_steps": None,
            "measurement_steps": measurement_steps,
            "measurement_snapshots": measurement_snapshots,
            "actuator_linear_relaxation_steps": float(
                cfg["actuator_linear_relaxation_steps"]
            ),
            "calibration_data_enter_comparison": False,
        }, rows, [], []
    reference_eta = float(reference["reference_control"])
    eta_minus = float(reference["lower_control"])
    eta_plus = float(reference["upper_control"])
    log_control_span = math.log(eta_plus / eta_minus)
    symmetric_log_step = 0.5 * log_control_span
    if str(cfg["command_cadence_calibration_mode"]) == "frozen":
        frozen_displacement = cfg.get("command_reference_log_displacement")
        summary = {
            "status": "frozen_preregistered_command_cadence",
            "ready": True,
            "mode": "frozen",
            "reference": reference,
            "selected_settle_steps": int(cfg["command_settle_steps"]),
            "measurement_steps": measurement_steps,
            "measurement_snapshots": measurement_snapshots,
            "selected_total_block_steps": (
                int(cfg["command_settle_steps"]) + measurement_steps
            ),
            "eta_minus": eta_minus,
            "eta_plus": eta_plus,
            "log_control_span": log_control_span,
            "symmetric_log_step": symmetric_log_step,
            "calibration_control_rule": str(reference["rule"]),
            "actuator_linear_relaxation_steps": float(
                cfg["actuator_linear_relaxation_steps"]
            ),
            "settle_relaxation_multipliers": list(
                cfg["command_settle_relaxation_multipliers"]
            ),
            "branch_law_resolution_required": True,
            "maximum_estimator_floor_fraction": float(
                cfg["command_cadence_maximum_estimator_floor_fraction"]
            ),
            "maximum_below_registered_fraction": float(
                cfg["command_cadence_maximum_below_registered_fraction"]
            ),
            "reference_command_log_displacement": frozen_displacement,
            "expected_response_sign": int(cfg["command_expected_route_sign"]),
            "route_sign_contract": "frozen_and_previously_certified",
            "epsilon_kl_calibrated": False,
            "command_target_calibrated": False,
            "controller_gain_calibrated": False,
            "calibration_data_enter_comparison": False,
        }
        return summary, [{
            "mode": "frozen",
            "settle_steps": int(cfg["command_settle_steps"]),
            "settle_relaxation_times": float(
                int(cfg["command_settle_steps"])
                / float(cfg["actuator_linear_relaxation_steps"])
            ),
            "measurement_steps": measurement_steps,
            "measurement_snapshots": measurement_snapshots,
            "total_block_steps": int(cfg["command_settle_steps"]) + measurement_steps,
            "n_planned_paths": "",
            "n_joint_valid_paths": "",
            "valid_fraction": "",
            "median_signed_response": "",
            "reference_settle_steps": "",
            "reference_median_signed_response": "",
            "expected_response_sign": int(cfg["command_expected_route_sign"]),
            "expected_sign_consistency": "",
            "sign_agreement": "",
            "relative_response_error": "",
            "long_validation_settle_steps": "",
            "long_validation_median_signed_response": "",
            "long_horizon_pair_sign_agreement": "",
            "long_horizon_pair_relative_error": "",
            "long_horizon_pair_stable": 1,
            "admissible": 1,
        }], [], []

    candidates = [int(value) for value in cfg["command_settle_candidates"]]
    responses: dict[int, list[float]] = {
        settle: [] for settle in candidates
    }
    path_rows: list[dict] = []
    baseline_rows: list[dict] = []
    root = int(cfg["seed"]) + 680_000

    for replica in range(int(cfg["command_cadence_calibration_seeds"])):
        calibration_seed = root + 1009 * replica
        baseline = _train_baseline(
            cfg, device, reference_eta, calibration_seed, keep_state=True
        )
        score = _heldout_task_score(
            baseline["model"], cfg, device, calibration_seed + 90_000
        )
        valid, reasons = _baseline_valid(baseline, score, cfg)
        reference_target_beta = float("nan")
        reference_target_delta_beta = float("nan")
        reference_target_direction = ""
        reference_target_eligible = False
        reference_target_reasons = ""
        if valid:
            try:
                comparison_beta, _ = _comparison_target_law(baseline, cfg)
                reference_command = interior_seeking_equal_kl_beta_target(
                    comparison_beta,
                    float(cfg["recovery_displacement_kl_multiplier"])
                    * float(cfg["epsilon_kl"]),
                    float(cfg["tau_min"]),
                    float(cfg["tau_max"]),
                    lower_beta=float(cfg["command_beta_lower_bound"]),
                    upper_beta=1.0 - float(cfg["upper_beta_margin"]),
                )
            except (ValueError, FloatingPointError) as error:
                reference_target_reasons = str(error)
            else:
                reference_target_beta = float(reference_command["target_beta"])
                reference_target_delta_beta = (
                    reference_target_beta - comparison_beta
                )
                reference_target_direction = str(reference_command["direction"])
                reference_target_eligible = True
        elif reasons:
            reference_target_reasons = reasons
        baseline_rows.append({
            "replica": int(replica),
            "seed": int(calibration_seed),
            "reference_control": reference_eta,
            "beta": float(baseline["beta_hat"]),
            "checkpoint_beta_diagnostic": float(baseline["beta_hat_final"]),
            "task_score": float(score),
            "measurement_stationary": int(baseline["measurement_stationary"]),
            "effective_rank": float(baseline["effective_rank"]),
            "support_fraction": float(baseline["support_fraction"]),
            "lambda_ratio": float(baseline["lambda_ratio"]),
            "boundary_hit_fraction": float(baseline["boundary_hit_fraction"]),
            "calibration_baseline_valid": int(valid),
            "invalid_reasons": reasons,
            "comparison_target_beta": (
                float(comparison_beta) if reference_target_eligible
                else float("nan")
            ),
            "reference_command_beta": reference_target_beta,
            "reference_command_delta_beta": reference_target_delta_beta,
            "reference_command_direction": reference_target_direction,
            "reference_command_target_kl": (
                float(cfg["recovery_displacement_kl_multiplier"])
                * float(cfg["epsilon_kl"])
            ),
            "phase_reference_eligible": int(reference_target_eligible),
            "phase_reference_failure_reasons": reference_target_reasons,
        })
        for trajectory in range(
            int(cfg["command_cadence_calibration_trajectories"])
        ):
            path_seed = calibration_seed + 1_000_003 * trajectory
            for settle in candidates:
                if not valid:
                    responses[settle].append(float("nan"))
                    path_rows.append({
                        "seed": int(calibration_seed),
                        "trajectory": int(trajectory),
                        "settle_steps": int(settle),
                        "settle_relaxation_times": float(
                            settle
                            / float(cfg["actuator_linear_relaxation_steps"])
                        ),
                        "measurement_steps": measurement_steps,
                        "eta_minus": eta_minus,
                        "eta_plus": eta_plus,
                        "beta_minus": float("nan"),
                        "beta_plus": float("nan"),
                        "signed_beta_response": float("nan"),
                        "symmetric_log_step": symmetric_log_step,
                        "log_control_span": log_control_span,
                        "calibration_control_rule": str(reference["rule"]),
                        "signed_response_per_log_control": float("nan"),
                        "minus_snapshots_realized": 0,
                        "plus_snapshots_realized": 0,
                        "minus_law_resolved": 0,
                        "plus_law_resolved": 0,
                        "minus_resolution_reasons": "invalid_reference_baseline",
                        "plus_resolution_reasons": "invalid_reference_baseline",
                        **_empty_measurement_diagnostics(
                            "minus", steps=measurement_steps,
                            snapshots=measurement_snapshots, cfg=cfg,
                        ),
                        **_empty_measurement_diagnostics(
                            "plus", steps=measurement_steps,
                            snapshots=measurement_snapshots, cfg=cfg,
                        ),
                        "valid": 0,
                        "invalid_reasons": "invalid_reference_baseline",
                    })
                    continue

                branch_results = {}
                for branch, eta in (("minus", eta_minus), ("plus", eta_plus)):
                    model, optimizer = _clone_state(
                        baseline["model"], baseline["optimizer"], dict(cfg)
                    )
                    actuator = _make_actuator(
                        model, dict(cfg), eta, path_seed + 77_000
                    )
                    global_step = 0
                    if settle:
                        global_step = _train_disturbance_block(
                            model=model,
                            optimizer=optimizer,
                            actuator=actuator,
                            cfg=cfg,
                            device=device,
                            seed=path_seed,
                            delay=int(cfg["base_delay"]),
                            input_scale=1.0,
                            input_ar=0.0,
                            global_step=global_step,
                            steps=settle,
                        )
                    global_step, beta, _, realized, diagnostics = (
                        _train_measured_disturbance_block(
                            model=model,
                            optimizer=optimizer,
                            actuator=actuator,
                            cfg=cfg,
                            device=device,
                            seed=path_seed + settle,
                            delay=int(cfg["base_delay"]),
                            input_scale=1.0,
                            input_ar=0.0,
                            global_step=global_step,
                            active_mask=np.asarray(
                                baseline["active_mask"], dtype=bool
                            ),
                            steps=measurement_steps,
                            snapshots=measurement_snapshots,
                        )
                    )
                    branch_results[branch] = {
                        "beta": float(beta),
                        "realized_snapshots": int(realized),
                        "global_step": int(global_step),
                        "diagnostics": diagnostics,
                    }
                    resolved, resolution_reasons = (
                        _command_measurement_resolution(diagnostics, cfg)
                    )
                    branch_results[branch]["law_resolved"] = bool(resolved)
                    branch_results[branch][
                        "resolution_reasons"
                    ] = resolution_reasons
                beta_minus = float(branch_results["minus"]["beta"])
                beta_plus = float(branch_results["plus"]["beta"])
                response = (
                    beta_plus - beta_minus
                    if np.isfinite(beta_minus) and np.isfinite(beta_plus)
                    else float("nan")
                )
                response_valid = bool(
                    np.isfinite(response)
                    and branch_results["minus"]["law_resolved"]
                    and branch_results["plus"]["law_resolved"]
                )
                responses[settle].append(
                    response if response_valid else float("nan")
                )
                invalid_reasons = ";".join(filter(None, (
                    (
                        "unestimable_pooled_law"
                        if not np.isfinite(response) else ""
                    ),
                    (
                        "minus:" + str(branch_results["minus"][
                            "resolution_reasons"
                        ])
                        if not branch_results["minus"]["law_resolved"] else ""
                    ),
                    (
                        "plus:" + str(branch_results["plus"][
                            "resolution_reasons"
                        ])
                        if not branch_results["plus"]["law_resolved"] else ""
                    ),
                )))
                path_rows.append({
                    "seed": int(calibration_seed),
                    "trajectory": int(trajectory),
                    "settle_steps": int(settle),
                    "settle_relaxation_times": float(
                        settle
                        / float(cfg["actuator_linear_relaxation_steps"])
                    ),
                    "measurement_steps": measurement_steps,
                    "eta_minus": eta_minus,
                    "eta_plus": eta_plus,
                    "beta_minus": beta_minus,
                    "beta_plus": beta_plus,
                    "signed_beta_response": response,
                    "symmetric_log_step": symmetric_log_step,
                    "log_control_span": log_control_span,
                    "calibration_control_rule": str(reference["rule"]),
                    "signed_response_per_log_control": (
                        response / log_control_span
                        if np.isfinite(response) else float("nan")
                    ),
                    "minus_snapshots_realized": int(
                        branch_results["minus"]["realized_snapshots"]
                    ),
                    "plus_snapshots_realized": int(
                        branch_results["plus"]["realized_snapshots"]
                    ),
                    "minus_law_resolved": int(
                        branch_results["minus"]["law_resolved"]
                    ),
                    "plus_law_resolved": int(
                        branch_results["plus"]["law_resolved"]
                    ),
                    "minus_resolution_reasons": branch_results["minus"][
                        "resolution_reasons"
                    ],
                    "plus_resolution_reasons": branch_results["plus"][
                        "resolution_reasons"
                    ],
                    **_prefixed_measurement_diagnostics(
                        "minus", branch_results["minus"]["diagnostics"]
                    ),
                    **_prefixed_measurement_diagnostics(
                        "plus", branch_results["plus"]["diagnostics"]
                    ),
                    "valid": int(response_valid),
                    "invalid_reasons": invalid_reasons,
                })

    selected = calibrate_step_response_cadence(
        responses,
        expected_response_sign=int(cfg["command_expected_route_sign"]),
        minimum_reference_response=float(
            cfg["command_cadence_minimum_reference_response"]
        ),
        minimum_sign_agreement=float(
            cfg["command_cadence_minimum_sign_agreement"]
        ),
        minimum_expected_sign_consistency=float(
            cfg["command_cadence_minimum_expected_sign_consistency"]
        ),
        maximum_relative_error=float(
            cfg["command_cadence_maximum_relative_error"]
        ),
        minimum_valid_fraction=float(
            cfg["command_cadence_minimum_valid_fraction"]
        ),
    )
    rows = [{
        "mode": "calibrate",
        **row,
        "settle_relaxation_times": float(
            int(row["settle_steps"])
            / float(cfg["actuator_linear_relaxation_steps"])
        ),
        "measurement_steps": measurement_steps,
        "measurement_snapshots": measurement_snapshots,
        "total_block_steps": int(row["settle_steps"]) + measurement_steps,
    } for row in selected["candidates"]]
    selected_row = next((
        row for row in selected["candidates"]
        if selected["selected_settle_steps"] is not None
        and int(row["settle_steps"]) == int(selected["selected_settle_steps"])
    ), None)
    reference_signed_log_gain = (
        float(selected_row["median_signed_response"]) / log_control_span
        if selected_row is not None
        and np.isfinite(float(selected_row["median_signed_response"]))
        else float("nan")
    )
    target_displacements = np.asarray([
        abs(float(row["reference_command_delta_beta"]))
        for row in baseline_rows
        if bool(row["phase_reference_eligible"])
        and np.isfinite(float(row["reference_command_delta_beta"]))
    ], dtype=float)
    required_reference_baselines = int(math.ceil(
        float(cfg["command_cadence_minimum_valid_fraction"])
        * int(cfg["command_cadence_calibration_seeds"])
    ))
    reference_gain_ready = bool(
        target_displacements.size >= required_reference_baselines
        and np.isfinite(reference_signed_log_gain)
        and int(np.sign(reference_signed_log_gain))
        == int(cfg["command_expected_route_sign"])
        and abs(reference_signed_log_gain) > 1.0e-12
    )
    interior_log_lo = (
        math.log(float(cfg["actuator_eta_min"]))
        + float(cfg["actuator_log_margin"])
    )
    interior_log_hi = (
        math.log(float(cfg["actuator_eta_max"]))
        - float(cfg["actuator_log_margin"])
    )
    reference_log_eta = math.log(reference_eta)
    reference_log_displacements = []
    reference_static_flags = []
    for row in baseline_rows:
        predicted_log_change = float("nan")
        predicted_eta = float("nan")
        statically_reachable = False
        if reference_gain_ready and bool(row["phase_reference_eligible"]):
            predicted_log_change = (
                float(row["reference_command_delta_beta"])
                / reference_signed_log_gain
            )
            predicted_log_eta = reference_log_eta + predicted_log_change
            predicted_eta = math.exp(predicted_log_eta)
            statically_reachable = bool(
                interior_log_lo <= reference_log_eta <= interior_log_hi
                and interior_log_lo <= predicted_log_eta <= interior_log_hi
            )
            reference_log_displacements.append(abs(predicted_log_change))
            reference_static_flags.append(statically_reachable)
        row["reference_predicted_log_eta_change"] = predicted_log_change
        row["reference_predicted_command_eta"] = predicted_eta
        row["reference_actuator_margin_reachable"] = int(statically_reachable)
    reference_static_reachability_ready = bool(
        len(reference_static_flags) >= required_reference_baselines
        and all(reference_static_flags)
    )
    reference_phase_geometry_ready = bool(
        reference_gain_ready and reference_static_reachability_ready
    )
    reference_command_log_displacement = (
        float(max(reference_log_displacements))
        if reference_phase_geometry_ready else None
    )
    summary = {
        **{key: value for key, value in selected.items() if key != "candidates"},
        "mode": "calibrate",
        "reference": reference,
        "eta_minus": eta_minus,
        "eta_plus": eta_plus,
        "symmetric_log_step": symmetric_log_step,
        "log_control_span": log_control_span,
        "calibration_control_rule": str(reference["rule"]),
        "measurement_steps": measurement_steps,
        "measurement_snapshots": measurement_snapshots,
        "settle_relaxation_multipliers": list(
            cfg["command_settle_relaxation_multipliers"]
        ),
        "long_validation_relaxation_times": float(
            int(selected["long_validation_settle_steps"])
            / float(cfg["actuator_linear_relaxation_steps"])
        ),
        "long_reference_relaxation_times": float(
            int(selected["reference_settle_steps"])
            / float(cfg["actuator_linear_relaxation_steps"])
        ),
        "branch_law_resolution_required": True,
        "maximum_estimator_floor_fraction": float(
            cfg["command_cadence_maximum_estimator_floor_fraction"]
        ),
        "maximum_below_registered_fraction": float(
            cfg["command_cadence_maximum_below_registered_fraction"]
        ),
        "selected_total_block_steps": (
            int(selected["selected_settle_steps"]) + measurement_steps
            if selected["ready"] else None
        ),
        "calibration_seed_root": root,
        "calibration_seeds": int(cfg["command_cadence_calibration_seeds"]),
        "calibration_trajectories": int(
            cfg["command_cadence_calibration_trajectories"]
        ),
        "actuator_linear_relaxation_steps": float(
            cfg["actuator_linear_relaxation_steps"]
        ),
        "reference_signed_log_gain": reference_signed_log_gain,
        "reference_phase_target_valid_baselines": int(
            target_displacements.size
        ),
        "reference_phase_target_required_baselines": int(
            required_reference_baselines
        ),
        "reference_phase_geometry_ready": reference_phase_geometry_ready,
        "reference_actuator_margin_reachability_ready": (
            reference_static_reachability_ready
        ),
        "reference_actuator_margin_reachable_baselines": int(
            sum(reference_static_flags)
        ),
        "reference_actuator_eta_min": float(cfg["actuator_eta_min"]),
        "reference_actuator_eta_max": float(cfg["actuator_eta_max"]),
        "reference_actuator_log_margin": float(cfg["actuator_log_margin"]),
        "reference_command_beta_displacement_max": (
            float(np.max(target_displacements))
            if target_displacements.size else None
        ),
        "reference_command_log_displacement": (
            reference_command_log_displacement
        ),
        "phase_duration_gain_role": (
            "strategy_blind_schedule_calibration_only_not_controller_gain"
        ),
        "epsilon_kl_calibrated": False,
        "command_target_calibrated": False,
        "controller_gain_calibrated": False,
        "strategy_selection_observed": False,
        "calibration_data_enter_comparison": False,
    }
    if selected["ready"]:
        cfg["command_settle_steps"] = int(selected["selected_settle_steps"])
    return summary, rows, path_rows, baseline_rows


def _spectrum_archive_counts(
    spectra_store: Mapping[str, np.ndarray],
    trajectories: Sequence[Mapping],
) -> dict:
    """Summarize the non-gating raw-spectrum archive invariant."""
    archived_baselines = sum(
        key.startswith("baseline/") for key in spectra_store
    )
    archived_blocks = len(spectra_store) - archived_baselines
    expected_blocks = sum(
        int(row.get("block", 0) or 0) > 0 for row in trajectories
    )
    return {
        "n_archived_spectra": int(len(spectra_store)),
        "n_archived_block_spectra": int(archived_blocks),
        "n_expected_block_spectra": int(expected_blocks),
        "n_archived_baseline_laws": int(archived_baselines),
        "archive_consistent": bool(archived_blocks == expected_blocks),
    }


def _simulate_rnn_trial(
    *, strategy: str, selection: Mapping, baseline: Mapping, cfg: Mapping,
    device, condition: str, seed: int, trajectory: int, nominal_score: float,
    controller_enabled: bool = True,
    spectra_store: dict | None = None,
) -> tuple[dict, list[dict]]:
    model, optimizer = _clone_state(baseline["model"], baseline["optimizer"], dict(cfg))
    target_eta = float(selection["control_value"])
    operating_beta = float(baseline["comparison_target_beta"])
    operating_tau = np.asarray(baseline["comparison_target_tau"], dtype=float)
    operating_estimator = str(baseline["comparison_target_estimator_class"])
    operating_empirical_estimator = str(
        baseline["comparison_target_empirical_estimator_class"]
    )
    active_mask = np.asarray(baseline["active_mask"], dtype=bool)
    command_tracking = condition == "spectral_command_tracking"
    command_beta = (
        float(baseline["command_target_beta"])
        if command_tracking else operating_beta
    )
    command_direction = (
        str(baseline["command_direction"]) if command_tracking else ""
    )
    command_return_direction = (
        str(baseline["command_return_direction"])
        if command_tracking else ""
    )
    dwell_blocks = int(cfg.get("command_dwell_blocks", 1))
    initial_command = (
        alternating_command_target(
            operating_beta, command_beta, 0, dwell_blocks
        )
        if command_tracking else {
            "target_beta": operating_beta,
            "phase": "fixed",
            "phase_index": 0,
            "switch": 0,
        }
    )
    target_beta = float(initial_command["target_beta"])
    target_estimator = str(
        baseline["command_target_estimator_class"]
        if command_tracking else operating_estimator
    )
    initial_beta = operating_beta
    initial_kl = _fitted_law_kl(
        initial_beta,
        target_beta,
        cfg,
        estimator_a=operating_estimator,
        estimator_b=target_estimator,
        context="RNN command initial pooled fitted laws",
    )
    initial_full_kl = 0.0
    initial_score = float(nominal_score)
    actuator_seed = int(seed) + 1_000_003 * int(trajectory) + 77_000
    actuator = _make_actuator(model, dict(cfg), target_eta, actuator_seed)
    log_eta = math.log(target_eta)
    log_lo = math.log(float(cfg["actuator_eta_min"]))
    log_hi = math.log(float(cfg["actuator_eta_max"]))
    signed_gain = float(selection.get("signed_route_gain", float("nan")))
    fisher_information = float(selection.get("fisher_information", float("nan")))
    epsilon = float(cfg["epsilon_kl"])
    horizon = int(
        cfg["recovery_horizon_blocks"]
        if command_tracking else cfg["disturbance_horizon_blocks"]
    )
    settle_steps = int(cfg["command_settle_steps"]) if command_tracking else 0
    measurement_steps = int(
        cfg["command_measurement_steps"]
        if command_tracking else cfg["disturbance_block_steps"]
    )
    measurement_snapshots = int(
        cfg["command_measurement_snapshots"]
        if command_tracking else cfg["disturbance_measurement_snapshots"]
    )
    energy = 0.0
    kls = [float(initial_kl)]
    scores = [float(initial_score)]
    timeline = [{
        "strategy": strategy,
        "condition": condition,
        "controller_mode": "on" if controller_enabled else "off",
        "seed": int(seed),
        "trajectory": int(trajectory),
        "block": 0,
        "phase": "precommand_state" if command_tracking else "baseline",
        "eta_g": target_eta,
        "beta": float(initial_beta),
        "operating_beta": operating_beta,
        "target_beta": target_beta,
        "command_beta": command_beta if command_tracking else "",
        "command_direction": command_direction,
        "command_return_direction": command_return_direction,
        "command_phase": initial_command["phase"] if command_tracking else "",
        "command_phase_index": (
            int(initial_command["phase_index"]) if command_tracking else ""
        ),
        "command_switch": 0,
        "symmetric_kl": float(initial_kl),
        "beta_channel_kl": float(initial_kl),
        "empirical_symmetric_kl_diagnostic": float(initial_full_kl),
        "full_spectral_kl_diagnostic": float(initial_full_kl),
        "full_spectral_reference": "precommand_baseline",
        "beta_channel_to_full_kl_ratio_diagnostic": float("nan"),
        "full_minus_beta_kl_diagnostic": float("nan"),
        "route_predicted_kl_diagnostic": 0.0,
        "inside_region": int(np.isfinite(initial_kl) and initial_kl <= epsilon),
        "task_score": float(initial_score),
        "control_action": 0.0,
        "cumulative_control_energy": 0.0,
        "settle_steps": 0,
        "measurement_steps": 0,
        "adamw_updates_this_block": 0,
        "cumulative_adamw_updates": 0,
        "measurement_snapshots_expected": int(
            measurement_snapshots
        ),
        "measurement_snapshots_realized": int(
            measurement_snapshots
        ),
        "measurement_complete": 1,
        "beta_snapshot_trace_json": "[]",
        "beta_block_trace_json": "[]",
        "beta_stationary_diagnostic": "",
        "beta_stationarity_relative_drift": "",
        "beta_stationarity_trend_t": "",
        "beta_estimator_floor_fraction": "",
        "beta_below_registered_lower_fraction": "",
    }]
    global_step = 0
    current_beta = float(initial_beta)
    for block in range(1, horizon + 1):
        command_state = (
            alternating_command_target(
                operating_beta, command_beta, block, dwell_blocks
            )
            if command_tracking else {
                "target_beta": operating_beta,
                "phase": "fixed",
                "phase_index": 0,
                "switch": 0,
            }
        )
        target_beta = float(command_state["target_beta"])
        shifted = bool(
            int(cfg["input_shift_start_block"]) <= block <= int(cfg["input_shift_end_block"])
        )
        delay = int(cfg["base_delay"])
        input_scale = 1.0
        input_ar = 0.0
        if condition == "input_drift" and shifted:
            input_scale = float(cfg["input_shift_scale"])
            input_ar = float(cfg["input_shift_ar"])
        if condition == "retraining" and shifted:
            delay = min(
                int(cfg["sequence_length"]) - 1,
                max(1, int(round(float(cfg["base_delay"]) * float(cfg["retraining_delay_factor"])))),
            )
        block_seed = int(seed) + 10_000_019 * int(trajectory) + 7_919 * block
        action = 0.0
        if (
            command_tracking
            and controller_enabled
            and np.isfinite(current_beta)
            and np.isfinite(signed_gain)
            and abs(signed_gain) > 1e-12
            and energy < float(cfg["controller_energy_budget"])
        ):
            proposed = (
                -float(cfg["controller_feedback"])
                * (current_beta - target_beta)
                / signed_gain
            )
            proposed = float(np.clip(
                proposed,
                -float(cfg["controller_max_log_action"]),
                float(cfg["controller_max_log_action"]),
            ))
            remaining = max(
                0.0, float(cfg["controller_energy_budget"]) - energy
            )
            if proposed * proposed > remaining:
                proposed = math.copysign(math.sqrt(remaining), proposed)
            updated = float(np.clip(log_eta + proposed, log_lo, log_hi))
            action = updated - log_eta
            log_eta = updated
            energy += action * action
            actuator.eta_g = math.exp(log_eta)

        if command_tracking and settle_steps:
            global_step = _train_disturbance_block(
                model=model,
                optimizer=optimizer,
                actuator=actuator,
                cfg=cfg,
                device=device,
                seed=block_seed,
                delay=delay,
                input_scale=input_scale,
                input_ar=input_ar,
                global_step=global_step,
                steps=settle_steps,
            )
        measurement_seed = block_seed + settle_steps
        global_step, beta, tau, realized_snapshots, measurement_diagnostics = (
            _train_measured_disturbance_block(
                model=model,
                optimizer=optimizer,
                actuator=actuator,
                cfg=cfg,
                device=device,
                seed=measurement_seed,
                delay=delay,
                input_scale=input_scale,
                input_ar=input_ar,
                global_step=global_step,
                active_mask=active_mask,
                steps=measurement_steps,
                snapshots=measurement_snapshots,
            )
        )
        if np.isfinite(beta):
            kl = _fitted_law_kl(
                target_beta,
                beta,
                cfg,
                estimator_a=target_estimator,
                estimator_b=POOLED_LAW_ESTIMATOR,
                context="RNN trial pooled fitted laws",
            )
        else:
            beta = float("nan")
            kl = float("inf")
            empirical_kl = float("nan")
        if np.isfinite(beta):
            try:
                empirical_kl = _pooled_empirical_kl(
                    operating_tau,
                    tau,
                    cfg,
                    estimator_a=operating_empirical_estimator,
                    estimator_b=POOLED_EMPIRICAL_ESTIMATOR,
                    context="RNN trial pooled empirical laws",
                )
            except (ValueError, FloatingPointError):
                empirical_kl = float("nan")
        beta_to_full_ratio = (
            float(kl / empirical_kl)
            if not command_tracking
            and np.isfinite(kl)
            and np.isfinite(empirical_kl)
            and empirical_kl > 0.0
            else float("nan")
        )
        route_delta_beta = (
            signed_gain * (log_eta - math.log(target_eta))
            if np.isfinite(signed_gain) else float("nan")
        )
        route_predicted_kl = (
            0.5 * fisher_information * route_delta_beta * route_delta_beta
            if np.isfinite(fisher_information) and np.isfinite(route_delta_beta)
            else float("nan")
        )
        score = _heldout_task_score(
            model,
            cfg,
            device,
            block_seed + 99_000,
            delay=delay,
            input_scale=input_scale,
            input_ar=input_ar,
        )
        current_beta = float(beta)
        kls.append(float(kl))
        scores.append(float(score))
        if spectra_store is not None:
            mode_label = "on" if controller_enabled else "off"
            spectra_store[
                f"{strategy}/{condition}/{mode_label}/"
                f"seed{int(seed)}/traj{int(trajectory)}/block{int(block):04d}"
            ] = np.asarray(tau, dtype=np.float32)
        timeline.append({
            "strategy": strategy,
            "condition": condition,
            "controller_mode": "on" if controller_enabled else "off",
            "seed": int(seed),
            "trajectory": int(trajectory),
            "block": block,
            "phase": "command_tracking" if command_tracking else "fixed_target",
            "eta_g": float(math.exp(log_eta)),
            "beta": float(beta),
            "operating_beta": operating_beta,
            "target_beta": target_beta,
            "command_beta": command_beta if command_tracking else "",
            "command_direction": command_direction,
            "command_return_direction": command_return_direction,
            "command_phase": command_state["phase"] if command_tracking else "",
            "command_phase_index": (
                int(command_state["phase_index"]) if command_tracking else ""
            ),
            "command_switch": int(command_state["switch"]),
            "symmetric_kl": float(kl),
            "beta_channel_kl": float(kl),
            "empirical_symmetric_kl_diagnostic": float(empirical_kl),
            "full_spectral_kl_diagnostic": float(empirical_kl),
            "full_spectral_reference": "precommand_baseline",
            "beta_channel_to_full_kl_ratio_diagnostic": beta_to_full_ratio,
            "full_minus_beta_kl_diagnostic": (
                float(empirical_kl - kl)
                if not command_tracking
                and np.isfinite(empirical_kl) and np.isfinite(kl)
                else float("nan")
            ),
            "route_predicted_kl_diagnostic": float(route_predicted_kl),
            "inside_region": int(np.isfinite(kl) and kl <= epsilon),
            "task_score": float(score),
            "control_action": float(action),
            "cumulative_control_energy": float(energy),
            "settle_steps": settle_steps,
            "measurement_steps": measurement_steps,
            "adamw_updates_this_block": settle_steps + measurement_steps,
            "cumulative_adamw_updates": int(global_step),
            "measurement_snapshots_expected": int(
                measurement_snapshots
            ),
            "measurement_snapshots_realized": int(realized_snapshots),
            "measurement_complete": int(
                measurement_diagnostics["measurement_complete"]
            ),
            "beta_snapshot_trace_json": measurement_diagnostics[
                "beta_snapshot_trace_json"
            ],
            "beta_block_trace_json": measurement_diagnostics[
                "beta_block_trace_json"
            ],
            "beta_stationary_diagnostic": int(
                measurement_diagnostics["beta_stationary_diagnostic"]
            ),
            "beta_stationarity_relative_drift": float(
                measurement_diagnostics["beta_stationarity_relative_drift"]
            ),
            "beta_stationarity_trend_t": float(
                measurement_diagnostics["beta_stationarity_trend_t"]
            ),
            "beta_estimator_floor_fraction": float(
                measurement_diagnostics["beta_estimator_floor_fraction"]
            ),
            "beta_below_registered_lower_fraction": float(
                measurement_diagnostics[
                    "beta_below_registered_lower_fraction"
                ]
            ),
        })

    exit_time = first_exit_time(kls, epsilon)
    task_recovery_start = (
        int(cfg["input_shift_end_block"]) + 1
        if condition in {"input_drift", "retraining"} else 1
    )
    task_recovery = sustained_recovery_time(
        scores,
        nominal=float(nominal_score),
        recovery_fraction=float(cfg["recovery_fraction"]),
        search_start=task_recovery_start,
        sustain=int(cfg["recovery_sustain_blocks"]),
    )
    auc = normalized_auc(scores)
    trial = {
        "strategy": strategy,
        "condition": condition,
        "controller_mode": "on" if controller_enabled else "off",
        "controller_enabled": int(bool(controller_enabled)),
        "seed": int(seed),
        "trajectory": int(trajectory),
        "target_control": target_eta,
        "operating_beta": operating_beta,
        "target_beta": command_beta if command_tracking else operating_beta,
        "command_beta": command_beta if command_tracking else "",
        "command_direction": command_direction,
        "command_return_direction": command_return_direction,
        "command_dwell_blocks": dwell_blocks if command_tracking else "",
        "command_alternation_cycles": (
            int(cfg["command_alternation_cycles"]) if command_tracking else ""
        ),
        "command_horizon_blocks": horizon if command_tracking else "",
        "injected_beta": "",
        "target_displacement_kl": (
            float(cfg["recovery_displacement_kl_multiplier"])
            * float(cfg["epsilon_kl"])
            if command_tracking else ""
        ),
        "realized_injection_kl": "",
        "initial_command_kl": float(initial_kl) if command_tracking else "",
        "injection_amplitude": "",
        "nominal_task_score": float(nominal_score),
        "first_exit_block": float(exit_time) if exit_time is not None else "",
        "exit_right_censored": int(exit_time is None),
        "restricted_mean_time": restricted_mean_time(exit_time, horizon),
        "restricted_command_region_time": (
            restricted_region_time(kls, epsilon) if command_tracking else ""
        ),
        "command_tracking_kl_auc": (
            normalized_auc(kls) if command_tracking else ""
        ),
        "spectral_recovery_block": "",
        "spectral_recovery_right_censored": "",
        "restricted_recovery_time": "",
        "robust_task_auc": auc,
        "task_score_degradation": float(nominal_score - auc),
        "task_recovery_block": (
            float(task_recovery) if task_recovery is not None else ""
        ),
        "task_recovery_right_censored": int(task_recovery is None),
        "control_energy": float(energy),
        "control_budget_fraction": float(energy / float(cfg["controller_energy_budget"])),
        "command_settle_steps": settle_steps if command_tracking else "",
        "command_measurement_steps": measurement_steps if command_tracking else "",
        "command_total_block_steps": (
            settle_steps + measurement_steps if command_tracking else ""
        ),
    }
    return trial, timeline


def run(config: Mapping, output_dir: Path) -> dict:
    cfg = _rnn_cfg(config)
    if bool(cfg["confirmatory"]) and str(cfg["profile_name"]) != "full":
        raise ValueError("Experiment 1 confirmatory runs require the full profile")
    if bool(cfg["power_pilot"]):
        if str(cfg["profile_name"]) != "full":
            raise ValueError("the Experiment 1 power pilot requires the full profile")
        if bool(cfg["calibration_only"]) or bool(cfg["confirmatory"]):
            raise ValueError("the power pilot must be noncalibration and nonconfirmatory")
        if bool(cfg["preregistration_frozen"]):
            raise ValueError("the power pilot must precede the confirmatory freeze")
        if not bool(cfg["calibration_schedule_frozen"]):
            raise ValueError("the power pilot requires reviewed calibration schedules")
        if (
            str(cfg["disturbance_calibration_mode"]) != "frozen"
            or str(cfg["command_cadence_calibration_mode"]) != "frozen"
        ):
            raise ValueError("the power pilot requires both reviewed frozen schedules")
    if bool(cfg["calibration_only"]):
        if bool(cfg["confirmatory"]):
            raise ValueError("calibration-only runs cannot be confirmatory")
        if bool(cfg["preregistration_frozen"]):
            raise ValueError("the final preregistration freeze blocks recalibration")
        if bool(cfg["calibration_schedule_frozen"]):
            raise ValueError("unfreeze the calibration schedules before recalibrating")
        if (
            str(cfg["disturbance_calibration_mode"]) != "calibrate"
            or str(cfg["command_cadence_calibration_mode"]) != "calibrate"
        ):
            raise ValueError(
                "calibration-only runs require both calibration modes"
            )
    elif bool(cfg["confirmatory"]) and (
        not bool(cfg["preregistration_frozen"])
        or not bool(cfg["calibration_schedule_frozen"])
        or str(cfg["disturbance_calibration_mode"]) != "frozen"
        or str(cfg["command_cadence_calibration_mode"]) != "frozen"
    ):
        raise ValueError(
            "Experiment 1 full is blocked until the disturbance and command "
            "cadences plus the evaluation seed count are independently reviewed, "
            "recorded in the manuscript protocol, and preregistration_frozen is true"
        )
    output_dir = Path(output_dir)
    torch = _torch()
    device = _select_device(str(cfg["device"]))
    if device.type == "cpu":
        torch.set_num_threads(int(cfg["num_threads"]))

    delay, calibration_rows, calibration_ready = _calibrate_task_delay(cfg, device)
    cfg["base_delay"] = int(delay)
    selection_records, domain = _measure_operating_domain(
        cfg, device, task_calibration_ready=bool(calibration_ready)
    )
    command_center_beta = truncated_pareto_law_midpoint(
        float(cfg["command_beta_lower_bound"]),
        1.0 - float(cfg["upper_beta_margin"]),
        float(cfg["tau_min"]),
        float(cfg["tau_max"]),
    )
    law_space_reference = law_space_bracketing_reference_control(
        domain,
        target_beta=command_center_beta,
        tau_min=float(cfg["tau_min"]),
        tau_max=float(cfg["tau_max"]),
    )
    (
        disturbance_calibration,
        disturbance_calibration_rows,
        disturbance_calibration_paths,
        disturbance_calibration_baselines,
    ) = _calibrate_rnn_disturbance(cfg, device, law_space_reference)
    disturbance_ready = bool(disturbance_calibration["ready"])
    (
        command_cadence_calibration,
        command_cadence_calibration_rows,
        command_cadence_calibration_paths,
        command_cadence_calibration_baselines,
    ) = _calibrate_rnn_command_cadence(
        cfg, device, law_space_reference
    )
    command_schedule = _resolve_command_schedule(
        cfg, calibration=command_cadence_calibration
    )
    command_schedule_ready = bool(command_schedule["ready"])
    if bool(cfg["calibration_only"]):
        write_csv(output_dir / "task_difficulty_calibration.csv", calibration_rows)
        write_csv(
            output_dir / "disturbance_calibration.csv",
            disturbance_calibration_rows,
        )
        write_csv(
            output_dir / "disturbance_calibration_paths.csv",
            disturbance_calibration_paths,
        )
        write_csv(
            output_dir / "disturbance_calibration_baselines.csv",
            disturbance_calibration_baselines,
        )
        write_csv(
            output_dir / "command_cadence_calibration.csv",
            command_cadence_calibration_rows,
        )
        write_csv(
            output_dir / "command_cadence_calibration_paths.csv",
            command_cadence_calibration_paths,
        )
        write_csv(
            output_dir / "command_cadence_calibration_baselines.csv",
            command_cadence_calibration_baselines,
        )
        write_csv(
            output_dir / "operating_domain_replicates.csv", selection_records
        )
        write_csv(output_dir / "operating_domain.csv", domain)
        write_json(output_dir / "resolved_config.json", cfg)
        write_json(output_dir / "summary.json", {
            "experiment": "exp1",
            "modality": "rnn",
            "architecture": "input- and state-dependent multi-gate DiagGate RNN",
            "optimizer": "AdamW",
            "protocol_version": EXPERIMENT1_PROTOCOL_VERSION,
            "phase": "strategy_blind_schedule_calibration_only",
            "seed_namespace": str(cfg["seed_namespace"]),
            "task_delay": int(delay),
            "task_difficulty_calibration_ready": bool(calibration_ready),
            "law_space_reference": law_space_reference,
            "operating_domain_measured_before_strategy_selection": True,
            "disturbance_calibration": disturbance_calibration,
            "command_cadence_calibration": command_cadence_calibration,
            "command_schedule": command_schedule,
            "comparative_outcomes_computed": False,
            "preregistration_frozen": False,
            "calibration_schedule_frozen": False,
        })
        return {
            "phase": "calibration_only",
            "task_delay": int(delay),
            "disturbance_calibration_status": disturbance_calibration["status"],
            "command_cadence_calibration_status": (
                command_cadence_calibration["status"]
            ),
            "comparative_outcomes_computed": False,
            "device": str(device),
        }
    selection = select_strategies(domain, cfg)
    annotated = selection["candidates"]
    selected_rows = []
    for strategy in ("fisher", "rsb"):
        choice = selection.get(strategy)
        if choice is None:
            continue
        selected_rows.append({
            "strategy": strategy,
            "selection_certified": int(
                strategy == "fisher" or bool(selection["selection_certified"])
            ),
            **{
                key: choice[key]
                for key in (
                    "control_index", "control_value", "beta", "reach",
                    "fisher_information", "fisher_stability", "steerability",
                    "steerability_lcb", "signed_route_gain",
                    "task_score_selection", "valid_replica_fraction",
                )
            },
        })

    evaluation_baselines = []
    command_target_rows = []
    trials: list[dict] = []
    trajectories: list[dict] = []
    # Raw pooled spectra are archived compressed so that any future analysis
    # or figure can be produced by the plotting process alone, without
    # rerunning the experiment.
    spectra_store: dict[str, np.ndarray] = {}
    command_lower_beta = float(cfg["command_beta_lower_bound"])
    command_upper_beta = 1.0 - float(cfg["upper_beta_margin"])
    command_center_beta = truncated_pareto_law_midpoint(
        command_lower_beta,
        command_upper_beta,
        float(cfg["tau_min"]),
        float(cfg["tau_max"]),
    )
    if (
        selection.get("fisher") is not None
        and selection.get("rsb") is not None
    ):
        evaluation_root = int(cfg["seed"]) + 830_000
        for replica in range(int(cfg["evaluation_seeds"])):
            evaluation_seed = evaluation_root + 1009 * replica
            for strategy in ("fisher", "rsb"):
                selected = selection[strategy]
                baseline = _train_baseline(
                    cfg,
                    device,
                    float(selected["control_value"]),
                    evaluation_seed,
                    keep_state=True,
                )
                nominal = _heldout_task_score(
                    baseline["model"], cfg, device, evaluation_seed + 90_000
                )
                instrument_certified, instrument_reasons = _baseline_valid(
                    baseline, nominal, cfg
                )
                technical_eligible = bool(np.isfinite(nominal))
                technical_reasons = (
                    "" if technical_eligible else "task_score_nonfinite"
                )
                command_geometry_feasible = False
                command_geometry_reasons = ""
                comparison_target_beta = float("nan")
                command_target_beta = float("nan")
                command_direction = ""
                command_return_direction = ""
                command_origin_location = ""
                command_candidate_count = 0
                command_actuator_reachable = False
                command_actuator_reasons = "command_geometry_unavailable"
                predicted_displaced_eta = float("nan")
                predicted_log_eta_change = float("nan")
                command_phase_slew_feasible = False
                command_phase_energy_feasible = False
                command_phase_slew_capacity = float("nan")
                command_phase_minimum_cycle_energy = float("nan")
                placement_beta_difference = float("nan")
                placement_kl = float("nan")
                comparison_target_tau = np.asarray([], dtype=float)
                if technical_eligible:
                    try:
                        comparison_target_beta, comparison_target_tau = (
                            _comparison_target_law(baseline, cfg)
                        )
                    except (ValueError, FloatingPointError) as error:
                        technical_eligible = False
                        technical_reasons = (
                            f"comparison_target_unavailable:{error}"
                        )
                    else:
                        placement_beta_difference = (
                            comparison_target_beta - float(selected["beta"])
                        )
                        placement_kl = matched_truncated_pareto_symmetric_kl(
                            float(comparison_target_beta),
                            float(selected["beta"]),
                            float(cfg["tau_min"]),
                            float(cfg["tau_max"]),
                            estimator_a=POOLED_LAW_ESTIMATOR,
                            estimator_b=POOLED_LAW_ESTIMATOR,
                            context="law_placement_certification",
                        )
                        baseline["comparison_target_beta"] = float(
                            comparison_target_beta
                        )
                        baseline["comparison_target_tau"] = comparison_target_tau
                        baseline["comparison_target_estimator_class"] = (
                            POOLED_LAW_ESTIMATOR
                        )
                        baseline["comparison_target_empirical_estimator_class"] = (
                            POOLED_EMPIRICAL_ESTIMATOR
                        )
                law_placement_certified = bool(
                    np.isfinite(placement_kl)
                    and placement_kl <= float(cfg["epsilon_place"])
                )
                law_placement_reasons = ""
                if not law_placement_certified:
                    law_placement_reasons = (
                        "law_placement_kl_exceeds_tolerance"
                        if np.isfinite(placement_kl)
                        else "placement_law_unavailable"
                    )
                placement_certified = bool(
                    instrument_certified and law_placement_certified
                )
                placement_reasons = ";".join(
                    part
                    for part in (instrument_reasons, law_placement_reasons)
                    if part
                )
                if comparison_target_tau.size:
                    spectra_store[
                        f"baseline/{strategy}/seed{int(evaluation_seed)}"
                    ] = np.asarray(comparison_target_tau, dtype=np.float32)
                if technical_eligible:
                    try:
                        command = interior_seeking_equal_kl_beta_target(
                            comparison_target_beta,
                            float(cfg["recovery_displacement_kl_multiplier"])
                            * float(cfg["epsilon_kl"]),
                            float(cfg["tau_min"]),
                            float(cfg["tau_max"]),
                            lower_beta=command_lower_beta,
                            upper_beta=command_upper_beta,
                        )
                    except (ValueError, FloatingPointError) as error:
                        command_geometry_reasons = (
                            f"command_target_unavailable:{error}"
                        )
                    else:
                        command_geometry_feasible = True
                        command_target_beta = float(command["target_beta"])
                        command_direction = str(command["direction"])
                        command_return_direction = (
                            "decreasing_beta"
                            if command_direction == "increasing_beta"
                            else "increasing_beta"
                        )
                        command_origin_location = str(command["origin_location"])
                        command_candidate_count = int(command["candidate_count"])
                        baseline["command_target_beta"] = float(command_target_beta)
                        baseline["command_direction"] = command_direction
                        baseline["command_return_direction"] = (
                            command_return_direction
                        )
                        baseline["command_target_estimator_class"] = (
                            POOLED_LAW_ESTIMATOR
                        )
                        reachability = linearized_actuator_reachability(
                            operating_eta=float(selected["control_value"]),
                            operating_beta=comparison_target_beta,
                            displaced_beta=command_target_beta,
                            signed_log_gain=float(selected.get(
                                "signed_route_gain", float("nan")
                            )),
                            actuator_eta_min=float(cfg["actuator_eta_min"]),
                            actuator_eta_max=float(cfg["actuator_eta_max"]),
                            log_margin=float(cfg["actuator_log_margin"]),
                            expected_gain_sign=int(
                                cfg["command_expected_route_sign"]
                            ),
                        )
                        command_actuator_reachable = bool(
                            reachability["reachable"]
                        )
                        command_actuator_reasons = str(
                            reachability["failure_reasons"]
                        )
                        predicted_displaced_eta = float(
                            reachability["predicted_displaced_eta"]
                        )
                        predicted_log_eta_change = float(
                            reachability["predicted_log_eta_change"]
                        )
                        if np.isfinite(predicted_log_eta_change):
                            command_phase_slew_capacity = (
                                int(cfg["command_dwell_blocks"])
                                * float(cfg["controller_max_log_action"])
                            )
                            command_phase_minimum_cycle_energy = (
                                2.0
                                * int(cfg["command_alternation_cycles"])
                                * abs(predicted_log_eta_change) ** 2
                                / int(cfg["command_dwell_blocks"])
                            )
                            command_phase_slew_feasible = bool(
                                command_phase_slew_capacity + 1.0e-12
                                >= abs(predicted_log_eta_change)
                            )
                            command_phase_energy_feasible = bool(
                                command_phase_minimum_cycle_energy
                                <= float(cfg["controller_energy_budget"])
                                + 1.0e-12
                            )
                command_target_rows.append({
                    "strategy": strategy,
                    "replica": replica,
                    "seed": evaluation_seed,
                    "operating_beta": float(comparison_target_beta),
                    "command_beta": float(command_target_beta),
                    "command_direction": command_direction,
                    "command_return_direction": command_return_direction,
                    "command_target_rule": str(cfg["command_target_rule"]),
                    "registered_signed_route_gain": float(selected.get(
                        "signed_route_gain", float("nan")
                    )),
                    "expected_route_sign": int(
                        cfg["command_expected_route_sign"]
                    ),
                    "command_center_beta": float(command_center_beta),
                    "command_origin_location": command_origin_location,
                    "command_candidate_count": command_candidate_count,
                    "command_geometry_feasible": int(command_geometry_feasible),
                    "command_geometry_failure_reasons": command_geometry_reasons,
                    "command_actuator_reachable": int(
                        command_actuator_reachable
                    ),
                    "command_actuator_failure_reasons": (
                        command_actuator_reasons
                    ),
                    "predicted_displaced_eta": predicted_displaced_eta,
                    "predicted_log_eta_change": predicted_log_eta_change,
                    "command_phase_slew_feasible_diagnostic": int(
                        command_phase_slew_feasible
                    ),
                    "command_phase_energy_feasible_diagnostic": int(
                        command_phase_energy_feasible
                    ),
                    "command_phase_slew_capacity": (
                        command_phase_slew_capacity
                    ),
                    "command_phase_minimum_cycle_energy": (
                        command_phase_minimum_cycle_energy
                    ),
                    "reference_phase_schedule_certified": int(
                        command_schedule_ready
                    ),
                    "actuator_eta_min": float(cfg["actuator_eta_min"]),
                    "actuator_eta_max": float(cfg["actuator_eta_max"]),
                    "actuator_log_margin": float(cfg["actuator_log_margin"]),
                    "command_dwell_blocks": int(cfg["command_dwell_blocks"]),
                    "command_alternation_cycles": int(
                        cfg["command_alternation_cycles"]
                    ),
                    "command_horizon_blocks": int(
                        cfg["recovery_horizon_blocks"]
                    ),
                    "target_kl": (
                        float(cfg["recovery_displacement_kl_multiplier"])
                        * float(cfg["epsilon_kl"])
                    ),
                    "realized_analytic_kl": (
                        _fitted_law_kl(
                            comparison_target_beta,
                            command_target_beta,
                            cfg,
                            estimator_a=POOLED_LAW_ESTIMATOR,
                            estimator_b=POOLED_LAW_ESTIMATOR,
                            context="RNN analytic command target",
                        )
                        if command_geometry_feasible else float("nan")
                    ),
                    "estimator_class": (
                        POOLED_LAW_ESTIMATOR if technical_eligible else ""
                    ),
                    "measurement_snapshots": int(
                        cfg["command_measurement_snapshots"]
                    ),
                })
                combined_reasons = ";".join(filter(None, (
                    placement_reasons,
                    technical_reasons,
                    command_geometry_reasons,
                    command_actuator_reasons,
                    (
                        "command_schedule_not_ready"
                        if not command_schedule_ready else ""
                    ),
                )))
                evaluation_baselines.append({
                    "strategy": strategy,
                    "replica": replica,
                    "seed": evaluation_seed,
                    "control_value": float(selected["control_value"]),
                    "beta": float(baseline["beta_hat"]),
                    "comparison_target_beta": float(comparison_target_beta),
                    "command_target_beta": float(command_target_beta),
                    "placement_beta_difference": float(
                        placement_beta_difference
                    ),
                    "selection_beta_estimator_class": (
                        "selection_seed_aggregate_of_pooled_window_fits"
                    ),
                    "comparison_beta_estimator_class": (
                        POOLED_LAW_ESTIMATOR if technical_eligible else ""
                    ),
                    "checkpoint_beta_diagnostic": float(
                        baseline["beta_hat_final"]
                    ),
                    "nominal_task_score": float(nominal),
                    "measurement_stationary": int(baseline["measurement_stationary"]),
                    "effective_rank": float(baseline["effective_rank"]),
                    "support_fraction": float(baseline["support_fraction"]),
                    "lambda_ratio": float(baseline["lambda_ratio"]),
                    "boundary_hit_fraction": float(baseline["boundary_hit_fraction"]),
                    "instrument_certified": int(instrument_certified),
                    "instrument_failure_reasons": instrument_reasons,
                    "law_placement_certified": int(law_placement_certified),
                    "law_placement_kl": float(placement_kl),
                    "epsilon_place": float(cfg["epsilon_place"]),
                    "placement_certified": int(placement_certified),
                    "placement_failure_reasons": placement_reasons,
                    "technical_eligible": int(technical_eligible),
                    "technical_failure_reasons": technical_reasons,
                    "command_geometry_feasible": int(command_geometry_feasible),
                    "command_geometry_failure_reasons": command_geometry_reasons,
                    "command_actuator_reachable": int(
                        command_actuator_reachable
                    ),
                    "command_actuator_failure_reasons": (
                        command_actuator_reasons
                    ),
                    "predicted_displaced_eta": predicted_displaced_eta,
                    "predicted_log_eta_change": predicted_log_eta_change,
                    "command_phase_slew_feasible_diagnostic": int(
                        command_phase_slew_feasible
                    ),
                    "command_phase_energy_feasible_diagnostic": int(
                        command_phase_energy_feasible
                    ),
                    "command_phase_slew_capacity": (
                        command_phase_slew_capacity
                    ),
                    "command_phase_minimum_cycle_energy": (
                        command_phase_minimum_cycle_energy
                    ),
                    "reference_phase_schedule_certified": int(
                        command_schedule_ready
                    ),
                    "registered_signed_route_gain": float(selected.get(
                        "signed_route_gain", float("nan")
                    )),
                    "expected_route_sign": int(
                        cfg["command_expected_route_sign"]
                    ),
                    "command_trajectory_eligible": int(
                        technical_eligible
                        and command_geometry_feasible
                        and command_actuator_reachable
                        and command_schedule_ready
                    ),
                    "invalid_reasons": combined_reasons,
                })
                if not technical_eligible:
                    continue
                for condition in cfg["disturbance_classes"]:
                    if (
                        condition == "native_adamw_negative_control"
                        and not disturbance_ready
                    ):
                        continue
                    if (
                        condition == "spectral_command_tracking"
                        and (
                            not command_geometry_feasible
                            or not command_actuator_reachable
                            or not command_schedule_ready
                        )
                    ):
                        continue
                    controller_modes = (
                        (True, False)
                        if condition == "spectral_command_tracking"
                        else (False,)
                    )
                    for trajectory in range(int(cfg["disturbance_trajectories"])):
                        for controller_enabled in controller_modes:
                            trial, timeline = _simulate_rnn_trial(
                                strategy=strategy,
                                selection=selected,
                                baseline=baseline,
                                cfg=cfg,
                                device=device,
                                condition=str(condition),
                                seed=evaluation_seed,
                                trajectory=trajectory,
                                nominal_score=nominal,
                                controller_enabled=controller_enabled,
                                spectra_store=spectra_store,
                            )
                            trials.append(trial)
                            trajectories.extend(timeline)

    endpoint_analysis = analyze_command_endpoints(
        trials,
        condition=str(cfg["primary_disturbance"]),
        config=cfg,
        seed=int(cfg["seed"]) + 940_000,
        nominal_rows=evaluation_baselines,
        planned_seed_pairs=int(cfg["evaluation_seeds"]),
    )
    evaluation_reliability = evaluation_reliability_gate(
        evaluation_baselines,
        endpoint_analysis["paired_command_seed_rows"],
        planned_seed_pairs=int(cfg["evaluation_seeds"]),
        minimum_fraction=float(
            cfg["minimum_evaluation_reliability_fraction"]
        ),
    )
    passive_condition = "native_adamw_negative_control"
    passive_pairs = paired_passive_differences(
        trials, condition=passive_condition
    )
    if bool(cfg["confirmatory"]) or bool(cfg["power_pilot"]):
        power = covariance_aware_power(
            endpoint_analysis["paired_seed_rows"],
            margin=float(cfg["task_noninferiority_margin"]),
            disturbed_margin=float(cfg["disturbed_task_noninferiority_margin"]),
            retention_margin=float(cfg["task_retention_margin"]),
            confidence=float(cfg["confidence"]),
            target_power=float(cfg["power_target"]),
            max_pairs=int(cfg["power_max_pairs"]),
            simulations=int(cfg["power_simulations"]),
            seed=int(cfg["seed"]) + 950_000,
        )
        power["planning_role"] = (
            "pre_freeze_publication_profile_power_pilot"
            if bool(cfg["power_pilot"])
            else "post_freeze_confirmatory_diagnostic"
        )
    else:
        # Preregistration: sample-size planning derives only from a
        # publication-profile pilot. Smoke-derived recommendations are
        # suppressed entirely so no number exists to anchor on.
        power = {
            "status": "suppressed_nonpublication_profile",
            "recommended_pairs": None,
        }
    status = claim_status(
        endpoint_analysis,
        selection_certified=bool(
            selection["selection_certified"]
        ),
        confirmatory=bool(cfg["confirmatory"]),
        reliability_certified=bool(evaluation_reliability["gate_passed"]),
    )
    baseline_lookup = {
        (int(row["seed"]), str(row["strategy"])): row
        for row in evaluation_baselines
    }
    paired_placement = []
    for evaluation_seed in sorted({key[0] for key in baseline_lookup}):
        fisher_row = baseline_lookup.get((evaluation_seed, "fisher"))
        rsb_row = baseline_lookup.get((evaluation_seed, "rsb"))
        if fisher_row is None or rsb_row is None:
            continue
        paired_placement.append({
            "seed": evaluation_seed,
            "fisher_placement_certified": int(fisher_row["placement_certified"]),
            "rsb_placement_certified": int(rsb_row["placement_certified"]),
            "placement_certification_difference": (
                int(rsb_row["placement_certified"])
                - int(fisher_row["placement_certified"])
            ),
            "fisher_technical_eligible": int(fisher_row["technical_eligible"]),
            "rsb_technical_eligible": int(rsb_row["technical_eligible"]),
            "technical_eligibility_difference": (
                int(rsb_row["technical_eligible"])
                - int(fisher_row["technical_eligible"])
            ),
            "fisher_command_geometry_feasible": int(
                fisher_row["command_geometry_feasible"]
            ),
            "rsb_command_geometry_feasible": int(
                rsb_row["command_geometry_feasible"]
            ),
            "command_geometry_feasibility_difference": (
                int(rsb_row["command_geometry_feasible"])
                - int(fisher_row["command_geometry_feasible"])
            ),
            "fisher_command_actuator_reachable": int(
                fisher_row["command_actuator_reachable"]
            ),
            "rsb_command_actuator_reachable": int(
                rsb_row["command_actuator_reachable"]
            ),
            "command_actuator_reachability_difference": (
                int(rsb_row["command_actuator_reachable"])
                - int(fisher_row["command_actuator_reachable"])
            ),
            "fisher_placement_beta_difference": fisher_row[
                "placement_beta_difference"
            ],
            "rsb_placement_beta_difference": rsb_row[
                "placement_beta_difference"
            ],
            "fisher_instrument_certified": int(
                fisher_row["instrument_certified"]
            ),
            "rsb_instrument_certified": int(rsb_row["instrument_certified"]),
            "fisher_law_placement_certified": int(
                fisher_row["law_placement_certified"]
            ),
            "rsb_law_placement_certified": int(
                rsb_row["law_placement_certified"]
            ),
            "fisher_law_placement_kl": fisher_row["law_placement_kl"],
            "rsb_law_placement_kl": rsb_row["law_placement_kl"],
        })

    def placement_rate(strategy: str, key: str) -> float | None:
        rows = [
            row for row in evaluation_baselines
            if str(row["strategy"]) == strategy
        ]
        return (
            float(np.mean([int(row[key]) for row in rows])) if rows else None
        )

    command_direction_audit = {}
    for strategy in ("fisher", "rsb"):
        strategy_rows = [
            row for row in command_target_rows
            if str(row["strategy"]) == strategy
        ]
        geometry_rows = [
            row for row in strategy_rows
            if bool(int(row["command_geometry_feasible"]))
        ]
        feasible_rows = [
            row for row in geometry_rows
            if bool(int(row["command_actuator_reachable"]))
        ]
        directions = sorted({
            str(row["command_direction"])
            for row in feasible_rows
            if str(row["command_direction"])
        })
        command_direction_audit[strategy] = {
            "n_evaluation_seeds": len(strategy_rows),
            "n_geometry_feasible": len(geometry_rows),
            "n_actuator_reachable": len(feasible_rows),
            "n_phase_slew_feasible_diagnostic": sum(
                bool(int(row["command_phase_slew_feasible_diagnostic"]))
                for row in geometry_rows
            ),
            "n_phase_energy_feasible_diagnostic": sum(
                bool(int(row["command_phase_energy_feasible_diagnostic"]))
                for row in geometry_rows
            ),
            "direction_counts": {
                direction: sum(
                    str(row["command_direction"]) == direction
                    for row in feasible_rows
                )
                for direction in directions
            },
            "return_direction_counts": {
                direction: sum(
                    str(row["command_return_direction"]) == direction
                    for row in feasible_rows
                )
                for direction in sorted({
                    str(row["command_return_direction"])
                    for row in feasible_rows
                    if str(row["command_return_direction"])
                })
            },
            "row_level_artifact": "command_targets.csv",
        }

    write_csv(output_dir / "task_difficulty_calibration.csv", calibration_rows)
    write_csv(
        output_dir / "disturbance_calibration.csv", disturbance_calibration_rows
    )
    write_csv(
        output_dir / "disturbance_calibration_paths.csv",
        disturbance_calibration_paths,
    )
    write_csv(
        output_dir / "disturbance_calibration_baselines.csv",
        disturbance_calibration_baselines,
    )
    write_csv(
        output_dir / "command_cadence_calibration.csv",
        command_cadence_calibration_rows,
    )
    write_csv(
        output_dir / "command_cadence_calibration_paths.csv",
        command_cadence_calibration_paths,
    )
    write_csv(
        output_dir / "command_cadence_calibration_baselines.csv",
        command_cadence_calibration_baselines,
    )
    write_csv(output_dir / "operating_domain_replicates.csv", selection_records)
    write_csv(output_dir / "operating_domain.csv", annotated)
    write_csv(output_dir / "strategy_selection.csv", selected_rows)
    write_csv(output_dir / "evaluation_baselines.csv", evaluation_baselines)
    write_csv(
        output_dir / "command_targets.csv",
        command_target_rows,
    )
    write_csv(output_dir / "strategy_trials.csv", trials)
    write_csv(output_dir / "strategy_trajectories.csv", trajectories)
    write_csv(
        output_dir / "paired_seed_endpoints.csv", endpoint_analysis["paired_seed_rows"]
    )
    write_csv(
        output_dir / "paired_nominal_task.csv",
        endpoint_analysis["paired_nominal_seed_rows"],
    )
    write_csv(output_dir / "paired_passive_control.csv", passive_pairs)
    write_csv(output_dir / "paired_placement.csv", paired_placement)
    if spectra_store:
        np.savez_compressed(
            output_dir / "strategy_spectra.npz", **spectra_store
        )
    write_json(output_dir / "resolved_config.json", cfg)
    summary = {
        "experiment": "exp1",
        "modality": "rnn",
        "architecture": "input- and state-dependent multi-gate DiagGate RNN",
        "optimizer": "AdamW",
        "protocol_version": EXPERIMENT1_PROTOCOL_VERSION,
        "run_phase": (
            "publication_profile_power_pilot"
            if bool(cfg["power_pilot"])
            else "confirmatory" if bool(cfg["confirmatory"])
            else "development_smoke"
        ),
        "seed_namespace": str(cfg["seed_namespace"]),
        "base_seed": int(cfg["base_seed"]),
        "effective_seed": int(cfg["seed"]),
        "claim": (
            "On one task-feasible operating domain and under identical AdamW, "
            "actuation, and energy budgets, RSB selection retains non-inferior "
            "task performance while gaining a larger feedback-induced reduction "
            "in continuous symmetric-KL command-tracking loss than Fisher-only "
            "selection, without losing its own nominal task performance."
        ),
        "task_delay": int(delay),
        "task_difficulty_calibration_ready": bool(calibration_ready),
        "law_space_reference": law_space_reference,
        "operating_domain_measured_before_strategy_selection": True,
        "disturbance_calibration": disturbance_calibration,
        "command_cadence_calibration": command_cadence_calibration,
        "command_schedule": command_schedule,
        "comparison_ready": bool(
            calibration_ready
            and command_schedule_ready
            and endpoint_analysis["identifiable"]
            and evaluation_reliability["gate_passed"]
        ),
        "selection_status": selection["status"],
        "selection_certified": bool(selection["selection_certified"]),
        "selected_controls": {
            strategy: (
                {
                    "eta_g": float(selection[strategy]["control_value"]),
                    "beta": float(selection[strategy]["beta"]),
                    "fisher_information": float(selection[strategy]["fisher_information"]),
                    "directional_log_gain": float(selection[strategy]["steerability"]),
                    "signed_directional_log_gain": float(
                        selection[strategy]["signed_route_gain"]
                    ),
                    "directional_beta_pullback_load": float(
                        selection[strategy]["fisher_information"]
                        * selection[strategy]["steerability"] ** 2
                    ),
                    "task_score_selection": float(selection[strategy]["task_score_selection"]),
                }
                if selection.get(strategy) is not None else None
            )
            for strategy in ("fisher", "rsb")
        },
        "artifact_contract": {
            "raw_spectra": (
                "strategy_spectra.npz (compressed): pooled tau spectra per "
                "trajectory block under keys "
                "strategy/condition/mode/seedN/trajN/blockNNNN, and "
                "evaluation baseline laws under baseline/strategy/seedN"
            ),
            "analysis_and_figures": (
                "derived exclusively by the plotting process from persisted "
                "artifacts; figures supported by archived measurements do not "
                "require rerunning the experiment"
            ),
            # Recorded, never gating. Block zero is the precommand state and
            # reuses the archived evaluation baseline; each later timeline row
            # must have its own trajectory-block spectrum.
            **_spectrum_archive_counts(spectra_store, trajectories),
        },
        "maintenance_region": {
            "definition": (
                "strategy-specific exact symmetric-KL ball between fitted "
                "fixed-support truncated-Pareto laws"
            ),
            "scope": (
                "maintenance of the fitted tail-exponent law, not maintenance "
                "of unrestricted full spectral shape"
            ),
            "empirical_spectrum_kl_role": "diagnostic_only",
            "shared_epsilon_kl": float(cfg["epsilon_kl"]),
        },
        "primary_disturbance": str(cfg["primary_disturbance"]),
        "primary_command": {
            "rule": str(cfg["command_target_rule"]),
            "registered_beta_interval": [
                float(command_lower_beta), float(command_upper_beta)
            ],
            "fixed_law_space_center_beta": float(command_center_beta),
            "direction": (
                "alternates between an interior-seeking equal-KL displacement "
                "and the baseline operating law"
            ),
            "direction_audit": command_direction_audit,
            "tie_break": "closest_to_center_then_smaller_beta",
            "target_kl_multiple_of_epsilon": float(
                cfg["recovery_displacement_kl_multiplier"]
            ),
            "controller_contrast": "paired on minus off within strategy",
            "strategy_estimand": (
                "RSB minus Fisher difference-in-differences in the reduction "
                "of time-normalized symmetric-KL tracking loss"
            ),
            "threshold_occupancy_role": "supporting_not_primary",
            "cadence": {
                "action_order": "act_then_settle_then_pooled_measurement",
                "settle_steps": int(cfg["command_settle_steps"]),
                "measurement_steps": int(cfg["command_measurement_steps"]),
                "measurement_snapshots": int(
                    cfg["command_measurement_snapshots"]
                ),
                "measurement_contract": (
                    "same duration, late-snapshot offsets, count, pooled-law "
                    "fit, and active mask as one final baseline native window"
                ),
                "calibration_status": command_cadence_calibration["status"],
                "schedule_status": command_schedule["status"],
                "calibration_control_rule": str(law_space_reference["rule"]),
                "expected_route_sign": int(cfg["command_expected_route_sign"]),
                "route_sign_contract": (
                    "registered componentwise sensitivity sign must be "
                    "confirmed by calibration at the operating cadence"
                ),
                "dwell_settle_multiple": float(
                    cfg["command_dwell_settle_multiple"]
                ),
                "dwell_blocks": int(cfg["command_dwell_blocks"]),
                "alternation_cycles": int(cfg["command_alternation_cycles"]),
                "horizon_blocks": int(cfg["recovery_horizon_blocks"]),
                "phase_duration_rule": (
                    "maximum of settling, per-action slew, and complete-cycle "
                    "squared-energy requirements at the strategy-blind reference"
                ),
                "per_strategy_phase_feasibility_role": (
                    "reported diagnostic; reference certification determines schedule"
                ),
            },
            "actuator_precheck": {
                "eta_min": float(cfg["actuator_eta_min"]),
                "eta_max": float(cfg["actuator_eta_max"]),
                "log_margin": float(cfg["actuator_log_margin"]),
                "requirement": (
                    "operating and displaced law endpoints must both be "
                    "reachable before any command path launches"
                ),
            },
            "physical_checkpoint_injection": False,
        },
        "disturbance_classes": cfg["disturbance_classes"],
        "passive_negative_control": {
            "condition": passive_condition,
            "claim_role": "ecological_channel_audit_not_in_superiority_iut",
            "schedule_ready": disturbance_ready,
            "paired_seed_rows": passive_pairs,
            "channel_comparison_result": disturbance_calibration.get(
                "channel_comparison_result"
            ),
        },
        "placement_reliability": {
            "claim_role": (
                "reported separately and included in the fixed-denominator "
                "evaluation reliability gate"
            ),
            "fisher_certified_fraction": placement_rate(
                "fisher", "placement_certified"
            ),
            "rsb_certified_fraction": placement_rate(
                "rsb", "placement_certified"
            ),
            "fisher_instrument_certified_fraction": placement_rate(
                "fisher", "instrument_certified"
            ),
            "rsb_instrument_certified_fraction": placement_rate(
                "rsb", "instrument_certified"
            ),
            "fisher_law_placement_certified_fraction": placement_rate(
                "fisher", "law_placement_certified"
            ),
            "rsb_law_placement_certified_fraction": placement_rate(
                "rsb", "law_placement_certified"
            ),
            "epsilon_place": float(cfg["epsilon_place"]),
            "fisher_law_placement_kl_median": _finite_median(
                evaluation_baselines, "fisher", "law_placement_kl"
            ),
            "rsb_law_placement_kl_median": _finite_median(
                evaluation_baselines, "rsb", "law_placement_kl"
            ),
            "fisher_technical_eligible_fraction": placement_rate(
                "fisher", "technical_eligible"
            ),
            "rsb_technical_eligible_fraction": placement_rate(
                "rsb", "technical_eligible"
            ),
            "fisher_command_geometry_feasible_fraction": placement_rate(
                "fisher", "command_geometry_feasible"
            ),
            "rsb_command_geometry_feasible_fraction": placement_rate(
                "rsb", "command_geometry_feasible"
            ),
            "fisher_command_actuator_reachable_fraction": placement_rate(
                "fisher", "command_actuator_reachable"
            ),
            "rsb_command_actuator_reachable_fraction": placement_rate(
                "rsb", "command_actuator_reachable"
            ),
            "paired_seed_rows": paired_placement,
        },
        "evaluation_reliability": evaluation_reliability,
        "confirmatory_analysis": {
            key: value for key, value in endpoint_analysis.items()
            if key not in {
                "paired_seed_rows",
                "paired_command_seed_rows",
                "paired_nominal_seed_rows",
            }
        },
        "claim_status": status,
        "power_diagnostic": power,
        "preregistration_frozen": bool(cfg["preregistration_frozen"]),
        "calibration_schedule_frozen": bool(cfg["calibration_schedule_frozen"]),
        "scope": (
            "The RNN steerability condition and feedback controller are relative "
            "to the declared eta_G actuator family; no global controllability "
            "claim is inferred from one direction."
        ),
    }
    write_json(output_dir / "summary.json", summary)
    return {
        "claim_status": status,
        "selection_status": selection["status"],
        "task_delay": int(delay),
        "disturbance_calibration_status": disturbance_calibration["status"],
        "command_cadence_calibration_status": (
            command_cadence_calibration["status"]
        ),
        "num_candidates": len(annotated),
        "num_trials": len(trials),
        "device": str(device),
    }
