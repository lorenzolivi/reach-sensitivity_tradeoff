"""Experiment 1 canonical layer: Fisher-criticality versus RSB selection.

The canonical layer keeps the complete causal chain observable.  The positive
root of the manuscript's characteristic equation supplies ``beta``; its IFT
gradient supplies full steerability in the declared three-control logarithmic
chart; and the fixed-support Pareto law supplies exact Fisher information and KL.
A diagonal multi-timescale recurrent system is trained on one finite-horizon
kernel-memory task so the two prescriptions can also be compared at matched
task requirements.

The experiment is deliberately prescription-level.  Both strategies select
from one preregistered, task-feasible operating domain and receive identical
disturbance paths, feedback law, action limits, and cumulative control budget.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Mapping

import numpy as np

from rstlib.core.characteristic_equation import grad_beta, omega_from_mapping, solve_beta
from rstlib.core.io_utils import write_csv, write_json
from rstlib.core.learnability import kappa_alpha
from rstlib.core.measurement import truncated_pareto_fisher
from rstlib.core.strategy_comparison import (
    EXACT_LAW_ESTIMATOR,
    EXPERIMENT1_PROTOCOL_VERSION,
    alternating_command_horizon,
    alternating_command_target,
    analyze_command_endpoints,
    analyze_co_primary_endpoints,
    calibrate_reference_schedule,
    claim_status,
    covariance_aware_power,
    equal_kl_beta_target,
    first_exit_time,
    first_reentry_time,
    matched_truncated_pareto_symmetric_kl,
    normalized_auc,
    paired_passive_differences,
    parse_sequence,
    restricted_mean_time,
    restricted_region_time,
    select_strategies,
    strategy_blind_reference_control,
    sustained_recovery_time,
)


ACTIVE_CONTROL_KEYS = ("kappa", "eta_g", "eta_j")


def _geomspace(lo: float, hi: float, num: int) -> list[float]:
    return [float(value) for value in np.geomspace(float(lo), float(hi), int(num))]


def _canonical_cfg(config: Mapping) -> dict:
    exp = dict(config.get("exp1", {}))
    profile = dict(config.get("profile", {}))
    control = dict(config.get("control", {}))
    theory = dict(config.get("theory", {}))
    defaults = {
        "protocol_version": EXPERIMENT1_PROTOCOL_VERSION,
        "seed": int(profile.get("seed", 0)),
        "profile_name": str(profile.get("name", "smoke")),
        "confirmatory": str(profile.get("name", "smoke")) == "full",
        "calibration_only": False,
        "power_pilot": False,
        "power_pilot_seed_offset": 100_000_000,
        "calibration_schedule_frozen": False,
        "preregistration_frozen": False,
        "confidence": 0.95,
        "bootstrap": 500,
        "minimum_evaluation_seeds": 3,
        "task_noninferiority_margin": 0.03,
        "disturbed_task_noninferiority_margin": 0.03,
        "task_retention_margin": 0.03,
        "task_min_score": 0.65,
        "task_calibration_threshold": 0.72,
        "task_delay_candidates": [8, 16, 24],
        "canonical_task_calibration_seeds": 3,
        "canonical_selection_seeds": 4,
        "canonical_evaluation_seeds": 6,
        "disturbance_trajectories": 3,
        "disturbance_classes_canonical": [
            "control_noise_negative_control",
            "spectral_displacement_recovery",
            "spectral_command_tracking",
        ],
        "primary_disturbance_canonical": "spectral_command_tracking",
        "command_direction": "increasing_beta",
        "canonical_command_dwell_blocks": 2,
        "canonical_command_alternation_cycles": 2,
        "disturbance_horizon_blocks": 24,
        "canonical_recovery_horizon_blocks": 24,
        "input_shift_start_block": 5,
        "input_shift_end_block": 14,
        "input_shift_scale": 1.25,
        "input_shift_ar": 0.35,
        "recovery_fraction": 0.95,
        "recovery_sustain_blocks": 3,
        "epsilon_kl": 0.02,
        "canonical_control_noise_std": 0.025,
        "canonical_recovery_noise_std": 0.025,
        "recovery_displacement_kl_multiplier": 4.0,
        "disturbance_calibration_mode": (
            "frozen" if str(profile.get("name", "smoke")) == "full" else "calibrate"
        ),
        "disturbance_calibration_probe_horizon_blocks": 32,
        "disturbance_calibration_target_exit_fraction": 0.50,
        "disturbance_calibration_max_immediate_exit_fraction": 0.25,
        "disturbance_calibration_minimum_horizon_blocks": 3,
        "canonical_disturbance_calibration_seeds": 6,
        "canonical_disturbance_calibration_trajectories": 2,
        "canonical_reference_noise_std": 0.025,
        "canonical_disturbance_scale_multipliers": [0.5, 1.0, 2.0, 4.0, 8.0],
        "controller_feedback": 0.8,
        "controller_max_action": 0.08,
        "controller_energy_budget": 0.08,
        "fisher_information_cap": 40.0,
        "steerability_floor": 0.03,
        "upper_beta_margin": 0.05,
        "allow_diagnostic_selection": str(profile.get("name", "smoke")) == "smoke",
        "canonical_eta_j_min": float(control.get("eta_j_min", 1e-3)),
        "canonical_eta_j_max": float(control.get("eta_j_max", 1e3)),
        "canonical_num_controls": int(control.get("num_eta_j", 9)),
        "canonical_hidden_size": 64,
        "canonical_tau_min": 1.0,
        "canonical_tau_max": 512.0,
        "canonical_train_length": 1024,
        "canonical_test_length": 768,
        "canonical_washout": 64,
        "canonical_ridge": 1e-4,
        "sample_size_n": int(theory.get("sample_size_n", 1024)),
        "alpha_jump": float(theory.get("alpha_jump", 1.5)),
        "power_target": 0.80,
        "power_max_pairs": 64,
        "power_simulations": 4000,
    }
    defaults.update(exp)
    # The CLI-selected profile is part of the run role and cannot be spoofed by
    # an Experiment 1 override.
    defaults["profile_name"] = str(profile.get("name", "smoke"))
    base_seed = int(defaults["seed"])
    pilot_offset = int(defaults["power_pilot_seed_offset"])
    if pilot_offset < 10_000_000:
        raise ValueError("power_pilot_seed_offset must reserve a disjoint seed namespace")
    defaults["base_seed"] = base_seed
    defaults["seed"] = base_seed + pilot_offset if bool(defaults["power_pilot"]) else base_seed
    defaults["seed_namespace"] = (
        "publication_power_pilot" if bool(defaults["power_pilot"])
        else "confirmatory_or_smoke"
    )
    if "canonical_fisher_information_cap" in exp:
        defaults["fisher_information_cap"] = float(
            exp["canonical_fisher_information_cap"]
        )
    defaults["task_delay_candidates"] = sorted(set(
        parse_sequence(defaults["task_delay_candidates"], int)
    ))
    defaults["disturbance_classes_canonical"] = parse_sequence(
        defaults["disturbance_classes_canonical"], str
    )
    defaults["canonical_disturbance_scale_multipliers"] = sorted(set(
        parse_sequence(defaults["canonical_disturbance_scale_multipliers"], float)
    ))
    if not defaults["task_delay_candidates"] or min(defaults["task_delay_candidates"]) <= 0:
        raise ValueError("task_delay_candidates must contain positive delays")
    if int(defaults["canonical_num_controls"]) < 3:
        raise ValueError("canonical_num_controls must be at least three")
    if not 0.0 < float(defaults["epsilon_kl"]):
        raise ValueError("epsilon_kl must be positive")
    if float(defaults["recovery_displacement_kl_multiplier"]) <= 1.0:
        raise ValueError("recovery displacement must begin outside the KL region")
    if int(defaults["canonical_recovery_horizon_blocks"]) < 1:
        raise ValueError("canonical recovery horizon must be positive")
    if str(defaults["command_direction"]) != "increasing_beta":
        raise ValueError(
            "Experiment 1 preregisters only the increasing-beta command direction"
        )
    if int(defaults["canonical_command_dwell_blocks"]) < 1:
        raise ValueError("canonical command dwell must be positive")
    if int(defaults["canonical_command_alternation_cycles"]) < 1:
        raise ValueError("canonical command alternation cycles must be positive")
    defaults["canonical_command_horizon_blocks"] = alternating_command_horizon(
        int(defaults["canonical_command_dwell_blocks"]),
        int(defaults["canonical_command_alternation_cycles"]),
    )
    if str(defaults["primary_disturbance_canonical"]) not in defaults[
        "disturbance_classes_canonical"
    ]:
        raise ValueError(
            "primary_disturbance_canonical must be in disturbance_classes_canonical"
        )
    if not 0.0 < float(defaults["task_min_score"]) <= 1.0:
        raise ValueError("task_min_score must lie in (0, 1]")
    if not 0.0 < float(defaults["recovery_fraction"]) <= 1.0:
        raise ValueError("recovery_fraction must lie in (0, 1]")
    if defaults["disturbance_calibration_mode"] not in {"calibrate", "frozen"}:
        raise ValueError("disturbance_calibration_mode must be calibrate or frozen")
    if not defaults["canonical_disturbance_scale_multipliers"] or any(
        value <= 0.0 for value in defaults["canonical_disturbance_scale_multipliers"]
    ):
        raise ValueError("canonical disturbance multipliers must be positive")
    return defaults


def resolved_config(config: Mapping) -> dict:
    return _canonical_cfg(config)


def _pareto_timescales(beta: float, hidden: int, tau_min: float, tau_max: float) -> np.ndarray:
    """Deterministic midpoint quantiles of a truncated Pareto law."""
    probabilities = (np.arange(int(hidden), dtype=float) + 0.5) / float(hidden)
    c = math.log(float(tau_max) / float(tau_min))
    if abs(float(beta)) < 1e-8:
        log_ratio = probabilities * c
    else:
        normalizer = -math.expm1(-float(beta) * c)
        log_ratio = -np.log1p(-probabilities * normalizer) / float(beta)
    return float(tau_min) * np.exp(log_ratio)


def _make_input(length: int, seed: int, *, scale: float = 1.0, ar: float = 0.0) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    innovations = rng.normal(size=int(length))
    if abs(float(ar)) >= 1.0:
        raise ValueError("input AR coefficient must have magnitude below one")
    if ar:
        values = np.empty_like(innovations)
        values[0] = innovations[0]
        innovation_scale = math.sqrt(max(1e-12, 1.0 - float(ar) ** 2))
        for index in range(1, values.size):
            values[index] = float(ar) * values[index - 1] + innovation_scale * innovations[index]
    else:
        values = innovations
    return float(scale) * values


def _kernel_target(x: np.ndarray, delay: int) -> np.ndarray:
    feature = np.tanh(np.asarray(x, dtype=float))
    target = np.full(feature.size, np.nan, dtype=float)
    weights = np.arange(int(delay), 0, -1, dtype=float)
    weights /= np.linalg.norm(weights)
    for index in range(int(delay), feature.size):
        target[index] = float(feature[index - delay:index] @ weights)
    return target


def _reservoir_states(x: np.ndarray, taus: np.ndarray) -> np.ndarray:
    values = np.asarray(x, dtype=float)
    taus = np.asarray(taus, dtype=float)
    retention = np.exp(-1.0 / taus)
    injection = 1.0 - retention
    state = np.zeros(taus.size, dtype=float)
    states = np.empty((values.size, taus.size), dtype=float)
    for index, value in enumerate(values):
        state = retention * state + injection * math.tanh(float(value))
        states[index] = state
    return states


def _fit_readout(states: np.ndarray, target: np.ndarray, start: int, ridge: float) -> np.ndarray:
    x = np.asarray(states[start:], dtype=float)
    y = np.asarray(target[start:], dtype=float)
    valid = np.isfinite(y)
    x = x[valid]
    y = y[valid]
    design = np.column_stack([x, np.ones(x.shape[0])])
    gram = design.T @ design
    penalty = np.eye(gram.shape[0]) * float(ridge)
    penalty[-1, -1] = 0.0
    return np.linalg.solve(gram + penalty, design.T @ y)


def _score_readout(
    weights: np.ndarray, states: np.ndarray, target: np.ndarray, start: int
) -> float:
    x = np.asarray(states[start:], dtype=float)
    y = np.asarray(target[start:], dtype=float)
    valid = np.isfinite(y)
    if int(np.sum(valid)) < 2:
        return float("nan")
    design = np.column_stack([x[valid], np.ones(int(np.sum(valid)))])
    prediction = design @ weights
    centered = y[valid] - float(np.mean(y[valid]))
    denominator = float(centered @ centered)
    if denominator <= 0.0:
        return float("nan")
    return float(1.0 - np.sum((y[valid] - prediction) ** 2) / denominator)


def _task_fit_and_score(beta: float, delay: int, cfg: Mapping, seed: int) -> tuple[np.ndarray, float]:
    hidden = int(cfg["canonical_hidden_size"])
    taus = _pareto_timescales(
        beta, hidden, float(cfg["canonical_tau_min"]), float(cfg["canonical_tau_max"])
    )
    train_x = _make_input(int(cfg["canonical_train_length"]), seed + 101)
    train_target = _kernel_target(train_x, delay)
    train_states = _reservoir_states(train_x, taus)
    start = max(int(cfg["canonical_washout"]), int(delay))
    weights = _fit_readout(train_states, train_target, start, float(cfg["canonical_ridge"]))
    test_x = _make_input(int(cfg["canonical_test_length"]), seed + 202)
    test_target = _kernel_target(test_x, delay)
    score = _score_readout(weights, _reservoir_states(test_x, taus), test_target, start)
    return weights, score


def _task_score_with_weights(
    beta: float, delay: int, weights: np.ndarray, cfg: Mapping, seed: int,
    *, scale: float = 1.0, ar: float = 0.0,
) -> float:
    taus = _pareto_timescales(
        beta,
        int(cfg["canonical_hidden_size"]),
        float(cfg["canonical_tau_min"]),
        float(cfg["canonical_tau_max"]),
    )
    x = _make_input(int(cfg["canonical_test_length"]), seed, scale=scale, ar=ar)
    target = _kernel_target(x, delay)
    states = _reservoir_states(x, taus)
    start = max(int(cfg["canonical_washout"]), int(delay))
    return _score_readout(weights, states, target, start)


def _log_chart_gradient(omega: Mapping[str, float]) -> tuple[np.ndarray, float]:
    gradient = grad_beta(omega, keys=ACTIVE_CONTROL_KEYS)
    chart_gradient = np.asarray([
        float(gradient[key]) * float(omega[key]) for key in ACTIVE_CONTROL_KEYS
    ])
    return chart_gradient, float(np.linalg.norm(chart_gradient))


def _omega_from_log_chart(z: np.ndarray, template: Mapping[str, float]) -> dict:
    omega = dict(template)
    for index, key in enumerate(ACTIVE_CONTROL_KEYS):
        omega[key] = float(math.exp(float(z[index])))
    return omega


def _eta_j_for_beta(
    desired_beta: float,
    target_omega: Mapping[str, float],
    lower_eta_j: float,
    *,
    iterations: int = 100,
) -> float:
    """Invert the canonical eta_J route on its monotone increasing-beta branch."""
    target_eta = float(target_omega["eta_j"])
    lo = float(lower_eta_j)
    if not 0.0 < lo < target_eta:
        raise ValueError("recovery injection needs a lower positive eta_j bound")

    def beta_at(log_eta: float) -> float:
        mapped = dict(target_omega)
        mapped["eta_j"] = math.exp(float(log_eta))
        value = solve_beta(mapped)
        return float(value) if value is not None else float("nan")

    log_lo = math.log(lo)
    log_hi = math.log(target_eta)
    beta_lo = beta_at(log_lo)
    beta_hi = beta_at(log_hi)
    desired = float(desired_beta)
    if not (np.isfinite(beta_lo) and np.isfinite(beta_hi)):
        raise ValueError("canonical recovery route has a missing positive root")
    if not beta_hi <= desired <= beta_lo:
        raise ValueError("requested recovery displacement is outside the eta_j route")
    for _ in range(int(iterations)):
        mid = 0.5 * (log_lo + log_hi)
        value = beta_at(mid)
        if not np.isfinite(value):
            raise ValueError("canonical recovery inversion lost the positive root")
        if value > desired:
            log_lo = mid
        else:
            log_hi = mid
    return float(math.exp(0.5 * (log_lo + log_hi)))


def _calibrate_delay(mid_beta: float, cfg: Mapping) -> tuple[int, list[dict], bool]:
    rows = []
    chosen = None
    threshold = float(cfg["task_calibration_threshold"])
    root = int(cfg["seed"]) + 110_000
    for delay in cfg["task_delay_candidates"]:
        scores = []
        for replica in range(int(cfg["canonical_task_calibration_seeds"])):
            _, score = _task_fit_and_score(mid_beta, int(delay), cfg, root + 1009 * replica)
            scores.append(float(score))
        mean = float(np.mean(scores))
        qualified = bool(np.isfinite(mean) and mean >= threshold)
        rows.append({
            "delay": int(delay),
            "reference_beta": float(mid_beta),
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


def _canonical_reference_path(
    *, target_omega: Mapping[str, float], target_beta: float,
    noise_std: float, seed: int, trajectory: int, cfg: Mapping,
) -> tuple[float | None, list[dict]]:
    """Run one strategy-blind calibration path without task outcomes."""
    z = np.log([target_omega[key] for key in ACTIVE_CONTROL_KEYS])
    lower = np.log([
        float(target_omega["kappa"]) / 10.0,
        float(target_omega["eta_g"]) / 10.0,
        float(cfg["canonical_eta_j_min"]) / 10.0,
    ])
    upper = np.log([
        float(target_omega["kappa"]) * 10.0,
        float(target_omega["eta_g"]) * 10.0,
        float(cfg["canonical_eta_j_max"]) * 10.0,
    ])
    rng = np.random.default_rng(int(seed) + 1_000_003 * int(trajectory))
    epsilon = float(cfg["epsilon_kl"])
    energy = 0.0
    kls = [0.0]
    rows = []
    for block in range(1, int(cfg["disturbance_calibration_probe_horizon_blocks"]) + 1):
        z = np.clip(z + float(noise_std) * rng.normal(size=z.size), lower, upper)
        omega = _omega_from_log_chart(z, target_omega)
        beta = solve_beta(omega)
        action_norm = 0.0
        if beta is not None and energy < float(cfg["controller_energy_budget"]):
            chart_gradient, norm = _log_chart_gradient(omega)
            if norm > 1e-12:
                proposed = (
                    -float(cfg["controller_feedback"])
                    * (float(beta) - float(target_beta))
                    * chart_gradient
                    / (norm * norm)
                )
                proposed_norm = float(np.linalg.norm(proposed))
                max_action = float(cfg["controller_max_action"])
                if proposed_norm > max_action:
                    proposed *= max_action / proposed_norm
                remaining = max(
                    0.0, float(cfg["controller_energy_budget"]) - energy
                )
                proposed_norm = float(np.linalg.norm(proposed))
                if proposed_norm * proposed_norm > remaining and proposed_norm > 0.0:
                    proposed *= math.sqrt(remaining) / proposed_norm
                updated = np.clip(z + proposed, lower, upper)
                actual = updated - z
                z = updated
                action_norm = float(np.linalg.norm(actual))
                energy += action_norm * action_norm
                beta = solve_beta(_omega_from_log_chart(z, target_omega))
        if beta is None or not np.isfinite(beta):
            beta_value = float("nan")
            kl = float("inf")
        else:
            beta_value = float(beta)
            kl = matched_truncated_pareto_symmetric_kl(
                beta_value,
                float(target_beta),
                float(cfg["canonical_tau_min"]),
                float(cfg["canonical_tau_max"]),
                estimator_a=EXACT_LAW_ESTIMATOR,
                estimator_b=EXACT_LAW_ESTIMATOR,
                context="canonical passive calibration",
            )
        kls.append(float(kl))
        rows.append({
            "noise_std": float(noise_std),
            "seed": int(seed),
            "trajectory": int(trajectory),
            "block": int(block),
            "beta": beta_value,
            "symmetric_kl": float(kl),
            "inside_region": int(np.isfinite(kl) and kl <= epsilon),
            "control_action_norm": action_norm,
            "cumulative_control_energy": float(energy),
        })
    return first_exit_time(kls, epsilon), rows


def _calibrate_canonical_disturbance(
    control_values: list[float], control_template: Mapping[str, float], cfg: dict,
) -> tuple[dict, list[dict], list[dict]]:
    """Calibrate noise and horizon at a noncandidate reference configuration."""
    reference = strategy_blind_reference_control(control_values)
    mapped = dict(control_template)
    mapped["eta_j"] = float(reference["reference_control"])
    target_omega = omega_from_mapping(mapped)
    target_beta = solve_beta(target_omega)
    if target_beta is None:
        raise RuntimeError("canonical calibration reference has no positive root")

    if str(cfg["disturbance_calibration_mode"]) == "frozen":
        summary = {
            "status": "frozen_preregistered_schedule",
            "ready": True,
            "mode": "frozen",
            "reference": {**reference, "reference_beta": float(target_beta)},
            "selected_scale": float(cfg["canonical_control_noise_std"]),
            "selected_noise_std": float(cfg["canonical_control_noise_std"]),
            "selected_horizon": int(cfg["disturbance_horizon_blocks"]),
            "epsilon_kl_calibrated": False,
            "calibration_data_enter_comparison": False,
        }
        return summary, [{
            "mode": "frozen",
            "noise_multiplier": "",
            "noise_std": float(cfg["canonical_control_noise_std"]),
            "n_reference_paths": "",
            "immediate_exit_fraction": "",
            "probe_horizon_exit_fraction": "",
            "admissible": 1,
        }], []

    reference_std = float(cfg["canonical_reference_noise_std"])
    candidates = [
        reference_std * float(multiplier)
        for multiplier in cfg["canonical_disturbance_scale_multipliers"]
    ]
    exits: dict[float, list[float | None]] = {value: [] for value in candidates}
    paths: list[dict] = []
    root = int(cfg["seed"]) + 170_000
    for noise_std in candidates:
        for replica in range(int(cfg["canonical_disturbance_calibration_seeds"])):
            seed = root + 1009 * replica
            for trajectory in range(
                int(cfg["canonical_disturbance_calibration_trajectories"])
            ):
                exit_time, rows = _canonical_reference_path(
                    target_omega=target_omega,
                    target_beta=float(target_beta),
                    noise_std=float(noise_std),
                    seed=seed,
                    trajectory=trajectory,
                    cfg=cfg,
                )
                exits[float(noise_std)].append(exit_time)
                paths.extend(rows)
    selected = calibrate_reference_schedule(
        exits,
        probe_horizon=int(cfg["disturbance_calibration_probe_horizon_blocks"]),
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
    multiplier_by_scale = {
        float(scale): float(multiplier)
        for scale, multiplier in zip(
            candidates, cfg["canonical_disturbance_scale_multipliers"]
        )
    }
    rows = [{
        "mode": "calibrate",
        "noise_multiplier": multiplier_by_scale[float(row["scale"])],
        "noise_std": float(row["scale"]),
        "n_reference_paths": int(row["n_reference_paths"]),
        "immediate_exit_fraction": float(row["immediate_exit_fraction"]),
        "probe_horizon_exit_fraction": float(row["probe_horizon_exit_fraction"]),
        "admissible": int(bool(row["admissible"])),
    } for row in selected["candidates"]]
    summary = {
        **{key: value for key, value in selected.items() if key != "candidates"},
        "mode": "calibrate",
        "reference": {**reference, "reference_beta": float(target_beta)},
        "reference_noise_std": reference_std,
        "selected_noise_std": selected["selected_scale"],
        "selected_noise_multiplier": (
            multiplier_by_scale[float(selected["selected_scale"])]
            if selected["ready"] else None
        ),
        "probe_horizon": int(cfg["disturbance_calibration_probe_horizon_blocks"]),
        "target_exit_fraction": float(
            cfg["disturbance_calibration_target_exit_fraction"]
        ),
        "max_immediate_exit_fraction": float(
            cfg["disturbance_calibration_max_immediate_exit_fraction"]
        ),
        "epsilon_kl_calibrated": False,
        "calibration_seed_root": root,
        "calibration_data_enter_comparison": False,
    }
    if selected["ready"]:
        cfg["canonical_control_noise_std"] = float(selected["selected_scale"])
        cfg["disturbance_horizon_blocks"] = int(selected["selected_horizon"])
    return summary, rows, paths


def _simulate_trial(
    *, strategy: str, target: Mapping, omega_template: Mapping[str, float],
    delay: int, weights: np.ndarray, nominal_score: float, condition: str,
    seed: int, trajectory: int, cfg: Mapping, controller_enabled: bool = True,
) -> tuple[dict, list[dict]]:
    operating_beta = float(target["beta"])
    target_omega = dict(omega_template)
    target_omega["eta_j"] = float(target["control_value"])
    z = np.log([target_omega[key] for key in ACTIVE_CONTROL_KEYS])
    eta_j_lo = float(cfg["canonical_eta_j_min"]) / 10.0
    eta_j_hi = float(cfg["canonical_eta_j_max"]) * 10.0
    lower = np.log([
        float(target_omega["kappa"]) / 10.0,
        float(target_omega["eta_g"]) / 10.0,
        eta_j_lo,
    ])
    upper = np.log([
        float(target_omega["kappa"]) * 10.0,
        float(target_omega["eta_g"]) * 10.0,
        eta_j_hi,
    ])
    rng = np.random.default_rng(int(seed) + 1_000_003 * int(trajectory))
    physical_recovery = condition == "spectral_displacement_recovery"
    command_tracking = condition == "spectral_command_tracking"
    active_condition = physical_recovery or command_tracking
    if command_tracking:
        horizon = int(cfg["canonical_command_horizon_blocks"])
    elif physical_recovery:
        horizon = int(cfg["canonical_recovery_horizon_blocks"])
    else:
        horizon = int(cfg["disturbance_horizon_blocks"])
    epsilon = float(cfg["epsilon_kl"])
    energy = 0.0
    displacement_kl = 0.0
    displaced_beta = operating_beta
    command_beta = operating_beta
    command_return_direction = ""
    command_dwell_blocks = int(cfg["canonical_command_dwell_blocks"])
    injection_log_distance = 0.0
    if active_condition:
        displacement_kl = (
            float(cfg["recovery_displacement_kl_multiplier"]) * epsilon
        )
    if physical_recovery:
        displaced_beta = equal_kl_beta_target(
            operating_beta,
            displacement_kl,
            float(cfg["canonical_tau_min"]),
            float(cfg["canonical_tau_max"]),
            upper_beta=1.0 - float(cfg["upper_beta_margin"]),
        )
        injected_eta_j = _eta_j_for_beta(
            displaced_beta,
            target_omega,
            float(cfg["canonical_eta_j_min"]) / 10.0,
        )
        injection_log_distance = abs(
            math.log(injected_eta_j) - math.log(float(target_omega["eta_j"]))
        )
        z[2] = math.log(injected_eta_j)
    elif command_tracking:
        command_beta = equal_kl_beta_target(
            operating_beta,
            displacement_kl,
            float(cfg["canonical_tau_min"]),
            float(cfg["canonical_tau_max"]),
            upper_beta=1.0 - float(cfg["upper_beta_margin"]),
        )
        command_return_direction = "decreasing_beta"
    initial_command = (
        alternating_command_target(
            operating_beta, command_beta, 0, command_dwell_blocks
        )
        if command_tracking else {
            "target_beta": operating_beta,
            "phase": "fixed",
            "phase_index": 0,
            "switch": 0,
        }
    )
    regulation_target_beta = (
        operating_beta
        if physical_recovery else float(initial_command["target_beta"])
    )
    initial_omega = _omega_from_log_chart(z, target_omega)
    initial_beta = solve_beta(initial_omega)
    if initial_beta is None:
        raise RuntimeError("canonical trial lost the positive root")
    initial_beta = float(initial_beta)
    initial_kl = matched_truncated_pareto_symmetric_kl(
        initial_beta,
        regulation_target_beta,
        float(cfg["canonical_tau_min"]),
        float(cfg["canonical_tau_max"]),
        estimator_a=EXACT_LAW_ESTIMATOR,
        estimator_b=EXACT_LAW_ESTIMATOR,
        context="canonical trial initial law",
    )
    initial_score = (
        _task_score_with_weights(
            initial_beta,
            delay,
            weights,
            cfg,
            int(seed) + 10_000_019 * int(trajectory),
        )
        if physical_recovery else float(nominal_score)
    )
    kls = [float(initial_kl)]
    scores = [float(initial_score)]
    timeline = [{
        "strategy": strategy,
        "condition": condition,
        "controller_mode": "on" if controller_enabled else "off",
        "seed": int(seed),
        "trajectory": int(trajectory),
        "block": 0,
        "phase": (
            "post_injection"
            if physical_recovery
            else "precommand_state" if command_tracking else "baseline"
        ),
        "beta": initial_beta,
        "operating_beta": operating_beta,
        "target_beta": regulation_target_beta,
        "command_beta": command_beta if command_tracking else "",
        "command_direction": "increasing_beta" if command_tracking else "",
        "command_return_direction": command_return_direction,
        "command_phase": initial_command["phase"] if command_tracking else "",
        "command_phase_index": (
            int(initial_command["phase_index"]) if command_tracking else ""
        ),
        "command_switch": 0,
        "symmetric_kl": float(initial_kl),
        "inside_region": int(initial_kl <= epsilon),
        "task_score": float(initial_score),
        "control_action_norm": 0.0,
        "cumulative_control_energy": 0.0,
    }]

    for block in range(1, horizon + 1):
        command_state = (
            alternating_command_target(
                operating_beta, command_beta, block, command_dwell_blocks
            )
            if command_tracking else {
                "target_beta": operating_beta,
                "phase": "fixed",
                "phase_index": 0,
                "switch": 0,
            }
        )
        if command_tracking:
            regulation_target_beta = float(command_state["target_beta"])
        noise_std = float(
            cfg["canonical_recovery_noise_std"]
            if active_condition else cfg["canonical_control_noise_std"]
        )
        z = z + noise_std * rng.normal(size=z.size)
        z = np.clip(z, lower, upper)
        omega = _omega_from_log_chart(z, target_omega)
        beta = solve_beta(omega)
        action_norm = 0.0
        if (
            controller_enabled
            and beta is not None
            and energy < float(cfg["controller_energy_budget"])
        ):
            chart_gradient, norm = _log_chart_gradient(omega)
            if norm > 1e-12:
                proposed = (
                    -float(cfg["controller_feedback"])
                    * (float(beta) - regulation_target_beta)
                    * chart_gradient
                    / (norm * norm)
                )
                max_action = float(cfg["controller_max_action"])
                proposed_norm = float(np.linalg.norm(proposed))
                if proposed_norm > max_action:
                    proposed *= max_action / proposed_norm
                remaining = max(0.0, float(cfg["controller_energy_budget"]) - energy)
                proposed_norm = float(np.linalg.norm(proposed))
                if proposed_norm * proposed_norm > remaining and proposed_norm > 0.0:
                    proposed *= math.sqrt(remaining) / proposed_norm
                updated = np.clip(z + proposed, lower, upper)
                actual = updated - z
                z = updated
                action_norm = float(np.linalg.norm(actual))
                energy += action_norm * action_norm
                omega = _omega_from_log_chart(z, target_omega)
                beta = solve_beta(omega)

        if beta is None or not np.isfinite(beta):
            kl = float("inf")
            score = float("nan")
            beta_value = float("nan")
        else:
            beta_value = float(beta)
            kl = matched_truncated_pareto_symmetric_kl(
                beta_value,
                regulation_target_beta,
                float(cfg["canonical_tau_min"]),
                float(cfg["canonical_tau_max"]),
                estimator_a=EXACT_LAW_ESTIMATOR,
                estimator_b=EXACT_LAW_ESTIMATOR,
                context="canonical trial block law",
            )
            shifted = bool(
                condition == "input_drift"
                and int(cfg["input_shift_start_block"]) <= block <= int(cfg["input_shift_end_block"])
            )
            task_seed = (
                int(seed) + 10_000_019 * int(trajectory) + 7_919 * block
            )
            if command_tracking:
                _, score = _task_fit_and_score(
                    beta_value, delay, cfg, task_seed
                )
            else:
                score = _task_score_with_weights(
                    beta_value,
                    delay,
                    weights,
                    cfg,
                    task_seed,
                    scale=float(cfg["input_shift_scale"]) if shifted else 1.0,
                    ar=float(cfg["input_shift_ar"]) if shifted else 0.0,
                )
        kls.append(float(kl))
        scores.append(float(score))
        timeline.append({
            "strategy": strategy,
            "condition": condition,
            "controller_mode": "on" if controller_enabled else "off",
            "seed": int(seed),
            "trajectory": int(trajectory),
            "block": block,
            "phase": (
                "recovery"
                if physical_recovery
                else "command_tracking" if command_tracking else "fixed_target"
            ),
            "beta": beta_value,
            "operating_beta": operating_beta,
            "target_beta": regulation_target_beta,
            "command_beta": command_beta if command_tracking else "",
            "command_direction": "increasing_beta" if command_tracking else "",
            "command_return_direction": command_return_direction,
            "command_phase": command_state["phase"] if command_tracking else "",
            "command_phase_index": (
                int(command_state["phase_index"]) if command_tracking else ""
            ),
            "command_switch": int(command_state["switch"]),
            "symmetric_kl": float(kl),
            "inside_region": int(np.isfinite(kl) and kl <= epsilon),
            "task_score": float(score),
            "control_action_norm": action_norm,
            "cumulative_control_energy": float(energy),
        })

    exit_time = first_exit_time(kls, epsilon)
    spectral_recovery = first_reentry_time(
        kls,
        epsilon,
        sustain=int(cfg["recovery_sustain_blocks"]),
    ) if physical_recovery else None
    task_recovery_start = (
        int(cfg["input_shift_end_block"]) + 1
        if condition == "input_drift" else 1
    )
    task_recovery = sustained_recovery_time(
        scores,
        nominal=float(nominal_score),
        recovery_fraction=float(cfg["recovery_fraction"]),
        search_start=task_recovery_start,
        sustain=int(cfg["recovery_sustain_blocks"]),
    )
    trial = {
        "strategy": strategy,
        "condition": condition,
        "controller_mode": "on" if controller_enabled else "off",
        "controller_enabled": int(bool(controller_enabled)),
        "seed": int(seed),
        "trajectory": int(trajectory),
        "target_control": float(target["control_value"]),
        "operating_beta": operating_beta,
        "target_beta": regulation_target_beta,
        "command_beta": command_beta if command_tracking else "",
        "command_direction": "increasing_beta" if command_tracking else "",
        "command_return_direction": command_return_direction,
        "command_dwell_blocks": command_dwell_blocks if command_tracking else "",
        "command_alternation_cycles": (
            int(cfg["canonical_command_alternation_cycles"])
            if command_tracking else ""
        ),
        "command_horizon_blocks": horizon if command_tracking else "",
        "displaced_beta": displaced_beta if physical_recovery else "",
        "target_displacement_kl": displacement_kl if active_condition else "",
        "realized_injection_kl": initial_kl if physical_recovery else "",
        "initial_command_kl": initial_kl if command_tracking else "",
        "injection_log_control_distance": (
            injection_log_distance if physical_recovery else ""
        ),
        "nominal_task_score": float(nominal_score),
        "first_exit_block": float(exit_time) if exit_time is not None else "",
        "exit_right_censored": int(exit_time is None),
        "restricted_mean_time": restricted_mean_time(exit_time, horizon),
        "restricted_command_region_time": (
            restricted_region_time(kls, epsilon) if active_condition else ""
        ),
        "command_tracking_kl_auc": (
            normalized_auc(kls) if active_condition else ""
        ),
        "spectral_recovery_block": (
            float(spectral_recovery) if spectral_recovery is not None else ""
        ),
        "spectral_recovery_right_censored": int(
            physical_recovery and spectral_recovery is None
        ) if physical_recovery else "",
        "restricted_recovery_time": (
            float(spectral_recovery)
            if spectral_recovery is not None
            else float(horizon) if physical_recovery else ""
        ),
        "robust_task_auc": normalized_auc(scores),
        "task_score_degradation": float(nominal_score - normalized_auc(scores)),
        "task_recovery_block": (
            float(task_recovery) if task_recovery is not None else ""
        ),
        "task_recovery_right_censored": int(task_recovery is None),
        "control_energy": float(energy),
        "control_budget_fraction": float(energy / float(cfg["controller_energy_budget"])),
    }
    return trial, timeline


def run(config: Mapping, output_dir: Path) -> dict:
    cfg = _canonical_cfg(config)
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
            raise ValueError("the power pilot requires a reviewed calibration schedule")
        if str(cfg["disturbance_calibration_mode"]) != "frozen":
            raise ValueError("the power pilot requires a reviewed frozen disturbance schedule")
    if bool(cfg["calibration_only"]):
        if bool(cfg["confirmatory"]):
            raise ValueError("calibration-only runs cannot be confirmatory")
        if bool(cfg["preregistration_frozen"]):
            raise ValueError("the final preregistration freeze blocks recalibration")
        if bool(cfg["calibration_schedule_frozen"]):
            raise ValueError("unfreeze the calibration schedule before recalibrating")
        if str(cfg["disturbance_calibration_mode"]) != "calibrate":
            raise ValueError("calibration-only runs require calibration mode")
    elif bool(cfg["confirmatory"]) and (
        not bool(cfg["preregistration_frozen"])
        or not bool(cfg["calibration_schedule_frozen"])
        or str(cfg["disturbance_calibration_mode"]) != "frozen"
    ):
        raise ValueError(
            "Experiment 1 full is blocked until the disturbance schedule and "
            "evaluation seed count are independently reviewed, recorded in "
            "the manuscript protocol, and preregistration_frozen is set to true"
        )
    output_dir = Path(output_dir)
    control_template = dict(config["control"])
    control_values = _geomspace(
        cfg["canonical_eta_j_min"], cfg["canonical_eta_j_max"], cfg["canonical_num_controls"]
    )
    path = []
    for index, eta_j in enumerate(control_values):
        mapped = dict(control_template)
        mapped["eta_j"] = float(eta_j)
        omega = omega_from_mapping(mapped)
        beta = solve_beta(omega)
        if beta is None:
            continue
        chart_gradient, steerability = _log_chart_gradient(omega)
        fisher = truncated_pareto_fisher(
            float(beta),
            float(cfg["canonical_tau_min"]),
            float(cfg["canonical_tau_max"]),
        )
        path.append({
            "control_index": index,
            "control_value": float(eta_j),
            "omega": omega,
            "beta": float(beta),
            "steerability": steerability,
            "steerability_lcb": steerability,
            "signed_route_gain": float(chart_gradient[2]),
            "fisher_information": fisher,
            "fisher_information_untruncated_diagnostic": float(beta ** -2.0),
            "fisher_stability": 1.0 / fisher,
            "beta_pullback_load": float(fisher * steerability * steerability),
            "reach": float(math.log(float(cfg["sample_size_n"])) /
                           (kappa_alpha(float(cfg["alpha_jump"])) * beta)),
        })
    if len(path) < 3:
        raise RuntimeError("canonical operating path has fewer than three positive roots")

    disturbance_calibration, disturbance_calibration_rows, disturbance_paths = (
        _calibrate_canonical_disturbance(control_values, control_template, cfg)
    )
    disturbance_ready = bool(disturbance_calibration["ready"])
    if bool(cfg["calibration_only"]):
        write_csv(
            output_dir / "disturbance_calibration.csv",
            disturbance_calibration_rows,
        )
        write_csv(
            output_dir / "disturbance_calibration_paths.csv", disturbance_paths
        )
        write_json(output_dir / "resolved_config.json", cfg)
        write_json(output_dir / "summary.json", {
            "experiment": "exp1",
            "modality": "theory",
            "protocol_version": EXPERIMENT1_PROTOCOL_VERSION,
            "phase": "strategy_blind_disturbance_calibration_only",
            "seed_namespace": str(cfg["seed_namespace"]),
            "disturbance_calibration": disturbance_calibration,
            "comparative_outcomes_computed": False,
            "preregistration_frozen": False,
            "calibration_schedule_frozen": False,
        })
        return {
            "phase": "calibration_only",
            "disturbance_calibration_status": disturbance_calibration["status"],
            "comparative_outcomes_computed": False,
        }

    mid = path[len(path) // 2]
    delay, calibration_rows, calibration_ready = _calibrate_delay(mid["beta"], cfg)
    candidate_rows = []
    root = int(cfg["seed"]) + 220_000
    for point in path:
        scores = []
        for replica in range(int(cfg["canonical_selection_seeds"])):
            _, score = _task_fit_and_score(
                float(point["beta"]), delay, cfg, root + 1009 * replica
            )
            scores.append(float(score))
        mean_score = float(np.mean(scores))
        candidate_rows.append({
            "control_index": int(point["control_index"]),
            "control_value": float(point["control_value"]),
            "beta": float(point["beta"]),
            "reach": float(point["reach"]),
            "fisher_information": float(point["fisher_information"]),
            "fisher_information_untruncated_diagnostic": float(
                point["fisher_information_untruncated_diagnostic"]
            ),
            "fisher_stability": float(point["fisher_stability"]),
            "beta_pullback_load": float(point["beta_pullback_load"]),
            "steerability": float(point["steerability"]),
            "steerability_lcb": float(point["steerability_lcb"]),
            "signed_route_gain": float(point["signed_route_gain"]),
            "task_score_selection": mean_score,
            "task_score_selection_std": float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0,
            "instrument_valid": bool(calibration_ready and 0.0 < float(point["beta"]) < 1.0),
            "omega": dict(point["omega"]),
        })

    selection = select_strategies(candidate_rows, cfg)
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
                    "steerability_lcb", "task_score_selection",
                    "beta_pullback_load",
                )
            },
        })

    trials: list[dict] = []
    trajectories: list[dict] = []
    if (
        selection.get("fisher") is not None
        and selection.get("rsb") is not None
    ):
        evaluation_root = int(cfg["seed"]) + 330_000
        for replica in range(int(cfg["canonical_evaluation_seeds"])):
            evaluation_seed = evaluation_root + 1009 * replica
            for strategy in ("fisher", "rsb"):
                target = selection[strategy]
                weights, nominal = _task_fit_and_score(
                    float(target["beta"]), delay, cfg, evaluation_seed
                )
                for condition in cfg["disturbance_classes_canonical"]:
                    if (
                        condition == "control_noise_negative_control"
                        and not disturbance_ready
                    ):
                        continue
                    controller_modes = (
                        (True, False)
                        if condition in {
                            "spectral_displacement_recovery",
                            "spectral_command_tracking",
                        }
                        else (True,)
                    )
                    for trajectory in range(int(cfg["disturbance_trajectories"])):
                        for controller_enabled in controller_modes:
                            trial, timeline = _simulate_trial(
                                strategy=strategy,
                                target=target,
                                omega_template=target["omega"],
                                delay=delay,
                                weights=weights,
                                nominal_score=nominal,
                                condition=str(condition),
                                seed=evaluation_seed,
                                trajectory=trajectory,
                                cfg=cfg,
                                controller_enabled=controller_enabled,
                            )
                            trials.append(trial)
                            trajectories.extend(timeline)

    primary = str(cfg["primary_disturbance_canonical"])
    endpoint_analysis = analyze_command_endpoints(
        trials, condition=primary, config=cfg, seed=int(cfg["seed"]) + 440_000
    )
    mechanism_condition = "spectral_displacement_recovery"
    mechanism_analysis = analyze_co_primary_endpoints(
        trials,
        condition=mechanism_condition,
        config=cfg,
        seed=int(cfg["seed"]) + 445_000,
    )
    mechanism_causal_analysis = analyze_command_endpoints(
        trials,
        condition=mechanism_condition,
        config=cfg,
        seed=int(cfg["seed"]) + 447_000,
    )
    passive_condition = "control_noise_negative_control"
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
            seed=int(cfg["seed"]) + 550_000,
        )
        power["planning_role"] = (
            "pre_freeze_publication_profile_power_pilot"
            if bool(cfg["power_pilot"])
            else "post_freeze_confirmatory_diagnostic"
        )
    else:
        # Preregistration: sample-size planning derives only from a
        # publication-profile pilot; smoke-derived numbers are suppressed.
        power = {
            "status": "suppressed_nonpublication_profile",
            "recommended_pairs": None,
        }
    status = claim_status(
        endpoint_analysis,
        selection_certified=bool(selection["selection_certified"]),
        confirmatory=bool(cfg["confirmatory"]),
    )

    write_csv(output_dir / "task_difficulty_calibration.csv", calibration_rows)
    write_csv(
        output_dir / "disturbance_calibration.csv", disturbance_calibration_rows
    )
    write_csv(
        output_dir / "disturbance_calibration_paths.csv", disturbance_paths
    )
    write_csv(
        output_dir / "operating_domain.csv",
        [{key: value for key, value in row.items() if key != "omega"} for row in annotated],
    )
    write_csv(output_dir / "strategy_selection.csv", selected_rows)
    write_csv(output_dir / "strategy_trials.csv", trials)
    write_csv(output_dir / "strategy_trajectories.csv", trajectories)
    write_csv(
        output_dir / "paired_seed_endpoints.csv", endpoint_analysis["paired_seed_rows"]
    )
    write_csv(
        output_dir / "paired_nominal_task.csv",
        endpoint_analysis["paired_nominal_seed_rows"],
    )
    write_csv(
        output_dir / "paired_mechanism_endpoints.csv",
        mechanism_analysis["paired_seed_rows"],
    )
    write_csv(
        output_dir / "paired_mechanism_causal_endpoints.csv",
        mechanism_causal_analysis["paired_seed_rows"],
    )
    write_csv(output_dir / "paired_passive_control.csv", passive_pairs)
    write_json(output_dir / "resolved_config.json", cfg)
    summary = {
        "experiment": "exp1",
        "modality": "theory",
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
            "On one task-feasible operating domain and under identical control "
            "budgets, RSB selection retains non-inferior task performance while "
            "gaining a larger feedback-induced reduction in continuous "
            "symmetric-KL command-tracking loss than Fisher-only selection, "
            "without losing its own nominal task performance."
        ),
        "fisher_comparator": (
            "maximum exact fixed-support scalar Fisher information on the "
            "common task-feasible domain"
        ),
        "rsb_selector": "maximum reach subject to Fisher, steerability, and upper-boundary margins",
        "task_delay": delay,
        "task_difficulty_calibration_ready": calibration_ready,
        "disturbance_calibration": disturbance_calibration,
        "comparison_ready": bool(
            calibration_ready and endpoint_analysis["identifiable"]
        ),
        "selection_status": selection["status"],
        "selection_certified": bool(selection["selection_certified"]),
        "selected_controls": {
            strategy: (
                {
                    "control_value": float(selection[strategy]["control_value"]),
                    "beta": float(selection[strategy]["beta"]),
                    "fisher_information": float(selection[strategy]["fisher_information"]),
                    "steerability": float(selection[strategy]["steerability"]),
                    "beta_pullback_load": float(
                        selection[strategy]["beta_pullback_load"]
                    ),
                    "task_score_selection": float(selection[strategy]["task_score_selection"]),
                }
                if selection.get(strategy) is not None else None
            )
            for strategy in ("fisher", "rsb")
        },
        "maintenance_region": {
            "definition": (
                "strategy-specific exact symmetric-KL ball between "
                "fixed-support truncated-Pareto laws"
            ),
            "scope": "tail-exponent law, not unrestricted full spectral shape",
            "shared_epsilon_kl": float(cfg["epsilon_kl"]),
        },
        "artifact_contract": {
            "raw_spectra": (
                "canonical laws are parametric: every spectral law is "
                "reconstructible exactly from the archived beta and the "
                "registered fixed support, so no spectra archive is needed"
            ),
            "analysis_and_figures": (
                "derived exclusively by the plotting process from persisted "
                "artifacts; changing a figure never requires rerunning the "
                "experiment"
            ),
        },
        "primary_disturbance": primary,
        "primary_command": {
            "rule": "alternating_equal_kl_two_state_command",
            "initial_direction": str(cfg["command_direction"]),
            "return_direction": "decreasing_beta",
            "target_kl_multiple_of_epsilon": float(
                cfg["recovery_displacement_kl_multiplier"]
            ),
            "dwell_blocks": int(cfg["canonical_command_dwell_blocks"]),
            "alternation_cycles": int(
                cfg["canonical_command_alternation_cycles"]
            ),
            "horizon_blocks": int(cfg["canonical_command_horizon_blocks"]),
            "controller_contrast": "paired on minus off within strategy",
            "strategy_estimand": (
                "RSB minus Fisher difference-in-differences in the reduction "
                "of time-normalized symmetric-KL tracking loss"
            ),
            "threshold_occupancy_role": "supporting_not_primary",
        },
        "disturbance_classes": cfg["disturbance_classes_canonical"],
        "passive_negative_control": {
            "condition": passive_condition,
            "claim_role": "mechanism_negative_control_not_in_superiority_iut",
            "schedule_ready": disturbance_ready,
            "paired_seed_rows": passive_pairs,
            "local_beta_channel_prediction": (
                "expected small-noise law motion scales as "
                "0.5 * I_c * G^2 * control_variance"
            ),
        },
        "confirmatory_analysis": {
            key: value for key, value in endpoint_analysis.items()
            if key not in {
                "paired_seed_rows",
                "paired_command_seed_rows",
                "paired_nominal_seed_rows",
            }
        },
        "canonical_mechanism_demonstration": {
            "condition": mechanism_condition,
            "role": "preserved physical-displacement recovery arm",
            "controller_on_direct_analysis": {
                key: value for key, value in mechanism_analysis.items()
                if key != "paired_seed_rows"
            },
            "controller_causal_analysis": {
                key: value for key, value in mechanism_causal_analysis.items()
                if key not in {
                    "paired_seed_rows",
                    "paired_command_seed_rows",
                    "paired_nominal_seed_rows",
                }
            },
        },
        "claim_status": status,
        "power_diagnostic": power,
        "smoke_is_confirmatory": bool(cfg["confirmatory"]),
        "preregistration_frozen": bool(cfg["preregistration_frozen"]),
        "calibration_schedule_frozen": bool(cfg["calibration_schedule_frozen"]),
    }
    write_json(output_dir / "summary.json", summary)
    return {
        "claim_status": status,
        "selection_status": selection["status"],
        "task_delay": delay,
        "disturbance_calibration_status": disturbance_calibration["status"],
        "num_candidates": len(annotated),
        "num_trials": len(trials),
    }
