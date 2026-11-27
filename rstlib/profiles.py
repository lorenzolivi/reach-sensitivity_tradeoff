"""Smoke/full settings for the retained maintenance and navigation experiments.

The independent decoupling recipe lives in diagnostics/rnn_decoupling.py.
Resolved settings are archived with each run. Legacy fields inside rnn_arm are
retained when they form part of those scientific identities; obsolete experiment
sections and their public routes are removed.
"""
from __future__ import annotations

import copy
from typing import Any

SMOKE: dict[str, Any] = {"profile": {'name': 'smoke', 'seed': 7}}
FULL: dict[str, Any] = {"profile": {'name': 'full', 'seed': 31}}

SMOKE["rnn_arm"] = {
    "dataset": "synthetic",
    "candidate_bank_only": False,
    "preparation_only": False, "preparation_bank": None,
    "measurement_support": "declared",
    "measurement_estimand": "all_neuron_tail_interval",
    "population_estimand": "all_neurons",
    "optimizer_rate_contract": "finite_positive_rates_spread_diagnostic",
    "scientific_interpretation": "offline_joint_review",
    "measurement_tau_min": 10.0, "measurement_tau_max": 120000.0,
    "minimum_tail_units": 16,
    "task_diagnostics": True, "diagnostic_burnin_multiplier": 10,
    "tail_bootstrap": 400,
    "benchmark_widths": [256, 1024, 2048],
    "benchmark_warmup_updates": 20, "benchmark_updates": 200,
    "benchmark_control": 0.009,
    "actuator_tau_min": 1.0, "actuator_tau_max": 10000.0,
    "seed": 291001, "device": "auto", "num_threads": 1,
    "hidden_size": 64, "input_dim": 1, "batch_size": 4,
    "recurrent_scale": 0.7, "gate_input_scale": 0.1, "gate_recurrent_scale": 0.1,
    "learning_rate": 0.003, "weight_decay": 0.01,
    "train_steps": 32, "frozen_settle_steps": 32,
    "readout_batches": 2, "evaluation_batches": 2, "readout_ridge": 0.001,
    "task_time_constant": 3.0, "reach_task_time_constant": 30.0,
    "task_burnin_times": 10.0, "scored_input_steps": 128,
    "control_values": [0.003, 0.009, 0.027, 0.081],
    "eta_min": 0.0005, "eta_max": 0.12,
    "kappa_act": 0.0025, "drift_width_act": 0.5,
    "zeta_star_act": -3.1073040492110957, "actuator_dt": 1.0,
    "tau_init_max": 1000.0,
    "selection_seeds": 2, "calibration_seeds": 2, "evaluation_seeds": 3,
    "settle_steps": [8, 16], "measurement_steps": 8, "measurement_snapshots": 4,
    "probe_batch_size": 4, "probe_scored_steps": 128, "rayleigh_samples": 64,
    "probe_log_step": 0.08, "endpoint_log_offsets": [0.25, 0.5, 0.75, 1.0],
    "gain_convergence_tolerance": 0.3, "minimum_preparation_fraction": 0.8,
    "minimum_active_units": 16, "stationarity_ks_tolerance": 0.05,
    # Historical spread reference, not an all-neuron validity cap.
    "family_ks_tolerance": 0.15, "max_lambda_central_ratio": 100.0,
    "max_boundary_hit_fraction": 0.10, "beta_resolution_floor": 0.02, "beta_fit_upper": 2.0,
    "epsilon_place": 0.01, "epsilon_kl": 0.01, "command_kl": 0.05,
    "command_separation_margin_kl": 0.0025,
    "command_beta_max": 0.95, "minimum_cost_ratio": 2.0,
    "actuator_log_margin": 0.02, "blocks_per_phase": 12,
    "feedback_gain": 0.5, "max_log_step": 0.08, "energy_budget": 0.25,
    "task_min_score": 0.5, "fisher_information_cap": 3.5,
    "steerability_floor": 0.04, "upper_beta_margin": 0.2,
    "task_noninferiority_margin": 0.05, "disturbed_task_noninferiority_margin": 0.05,
    "task_retention_margin": 0.05, "confidence": 0.95, "bootstrap": 1000,
    "minimum_evaluation_seeds": 3, "minimum_evaluation_reliability_fraction": 0.9,
}
FULL["rnn_arm"] = {**copy.deepcopy(SMOKE["rnn_arm"]),
                   "seed": 20260918, "hidden_size": 2048, "batch_size": 8,
                   "train_steps": 1000, "frozen_settle_steps": 800,
                   "readout_batches": 8, "evaluation_batches": 8,
                   "selection_seeds": 4, "calibration_seeds": 6, "evaluation_seeds": 24,
                   "tail_bootstrap": 1000,
                   "endpoint_log_offsets": [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0],
                   "settle_steps": [400, 800], "measurement_steps": 32,
                   "probe_batch_size": 8, "bootstrap": 3000}

# Response measurements shared by maintenance and navigation.
for profile, full in ((SMOKE, False), (FULL, True)):
    profile["rnn_arm"].update(
        response_times=[200, 400, 800, 1600, 2400] if full else [8, 16, 32, 64, 96],
        command_block_steps=200 if full else 8,
        response_evaluation_seeds=16 if full else 3,
        reach_primary_taus=[1000.0, 3000.0] if full else [],
        validation_probe_scale=0.5,
        reach_lags=[1, 4, 16, 64, 256],
        reach_train_samples=4096 if full else 128,
        reach_test_samples=4096 if full else 128,
        reach_threshold=0.5,
        # Kernel-memory probe (forward-only, frozen backbone snapshot) and the
        # sham divergence-floor branch; see experiments/rnn_response.kernel_scan.
        kernel_taus=[30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0] if full else [3.0, 6.0, 12.0],
        kernel_warmup_times=10.0,
        kernel_train_samples=4096 if full else 64,
        kernel_test_samples=100000 if full else 256,
        kernel_test_replicates=8 if full else 3,
        kernel_chunk_steps=4096 if full else 128,
        kernel_threshold=0.5,
        kernel_ridge=0.001,
        sham_kick_log_step=1e-6,
        sham_phases=["validation"],
        # Probe qualification role: controls, networks per control and the
        # forward-only setting grid evaluated on each trained network.
        probe_controls=[0.003, 0.081],
        probe_networks=3 if full else 1,
        probe_seed_offset=410000,
        # A coarse development precision target, not a confidence/claim gate.
        # At tau=10000, 8x100000 samples give zero-score reference SE ~0.154.
        probe_max_mc_standard_error=0.25,
        probe_settings=[
            {"warmup_times": 10.0, "train_samples": 4096 if full else 64, "ridge": 0.001},
            {"warmup_times": 10.0, "train_samples": 16384 if full else 128, "ridge": 0.001},
            {"warmup_times": 30.0, "train_samples": 4096 if full else 64, "ridge": 0.001},
            {"warmup_times": 10.0, "train_samples": 4096 if full else 64, "ridge": 0.1},
        ],
        response_requirements=[
            {"name": "short", "minimum_horizon": 4, "minimum_stability": 0.14, "minimum_task_score": 0.5},
            {"name": "demanding", "minimum_horizon": 16, "minimum_stability": 0.3, "minimum_task_score": 0.5},
            {"name": "beyond_observation", "minimum_horizon": 512, "minimum_stability": 0.5, "minimum_task_score": 0.5},
        ],
    )

# Preserve the qualified probe history; this is forward-only, not extra training.
FULL["rnn_arm"]["kernel_history_steps"] = 300300

# Experiment 2: acquire, then hold one target.
for profile, full in ((SMOKE, False), (FULL, True)):
    profile["rnn_arm"].update(
        seed=602610050 if full else 305001,
        training_safeguard_contract="bounded_transport_emergency_global_l2",
        gate_tau_max=120000.0,
        # Emergency safeguard, not routine tail truncation. Activity is archived
        # for offline qualification; no claim that this cap is statistically inert.
        gradient_clip_max_norm=1e6,
        gate_boundary_fraction=0.01,
        network_seed_stride=100000,
        response_evaluation_seeds=24 if full else 3,
        blocks_per_phase=16 if full else 4,
        command_hold_blocks=12 if full else 3,
        response_times=[200, 400, 800, 1600, 2400, 3200] if full else [8, 16, 32, 64, 96],
        response_aggregation="median",
        secondary_budget_multipliers=[2.0, 4.0, 8.0],
        prediction_margin_blocks=2 if full else 1,
        # Local actuator time is 200 updates. Primary slew is 0.08 log units
        # per that time, not a claim about the spectral law's settling time.
        command_rate_per_actuator_time=0.08,
        # Enough for 28 maximum primary steps; no hidden earlier energy stop.
        energy_budget=(16+12)*0.08**2 if full else (4+3)*0.08**2,
        transition_turnover_threshold=0.2,
    )

# Dataset-specific development starts afresh; these are not calibrated margins.
ELECTRICITY_TASK = {
    "dataset": "electricity", "data_path": "data/electricity.npz", "input_dim": 8,
    "real_train_split": "train", "real_probe_split": "probe",
    "real_score_split": "development", "real_evaluation_split": "test",
    "forecast_horizons": [6, 24], "forecast_context_hours": 168,
    "forecast_score_hours": 168,
}


def apply_dataset(config: dict, section: str, dataset: str) -> None:
    """Apply real-task defaults before explicit CLI overrides, never legacy calibration."""
    if dataset == "synthetic":
        config[section]["dataset"] = dataset
        return
    if dataset != "electricity" or section != "rnn_arm":
        raise ValueError("unsupported experiment dataset")
    config[section].update(copy.deepcopy(ELECTRICITY_TASK))
    config[section]["seed"] = (int(config[section].get("seed", config["profile"]["seed"]))
                               + 60000000)

# Experiment 3 starts with a plan. Selection requirements are frozen after
# development, before validation.
for profile, full in ((SMOKE, False), (FULL, True)):
    profile["navigation"] = dict(
        stage="plan", dataset="synthetic", seed=802610050 if full else 1202610050,
        seed_stride=100000, development_seed_offset=0,
        # Fresh pilot for the matched driven-measurement protocol; the earlier
        # pilot cohort remains archived and is not reused or replaced.
        pilot_seed_offset=2700000, validation_seed_offset=5000000,
        # Initial planning sizes. Review the grid/development size after pilot;
        # validation may be enlarged prospectively at freeze, never after launch.
        development_seeds=10 if full else 3, validation_seeds=24,
        resume=False, checkpoint_interval_updates=100 if full else 8,
        kappa_values=[.00125, .0025, .005],
        eta_values=([.003, .005196152423, .009, .015588457268,
                     .027, .046765371804, .081] if full else [.003, .009, .027]),
        kappa_reference=.0025, eta_reference=.009,
        probe_log_step=.08, response_updates=800 if full else 32,
        frozen_spectrum_snapshots=4 if full else 2,
        lyapunov_enabled=True, lyapunov_trajectories=4 if full else 2,
        lyapunov_steps=1024 if full else 128,
        lyapunov_washout=128 if full else 32,
        lyapunov_convergence_stride=64 if full else 16,
        lyapunov_convergence_tol=.02,
        requirements_file=None, development_dir=None, frozen_file=None,
        reviewed_requirements=False, save_origin_checkpoints=True,
        # Navigation-only probe refinement; the Exp1 recipe is unchanged.
        # This grid measures requested-prefix attainment without extrapolating
        # the long-time horizon beyond the scored range.
        learner_overrides=dict(
            kernel_taus=([30., 100., 300., 1000., 1780., 3000., 5620., 10000.]
                         if full else [3., 6., 12.]),
            kernel_train_samples=16384 if full else 256,
            kernel_test_samples=200000 if full else 512,
        ),
    )

PROFILES = {"smoke": SMOKE, "full": FULL}


def load_profile(name: str) -> dict[str, Any]:
    """Return a deep copy of the named profile so callers can mutate freely."""
    if name not in PROFILES:
        raise ValueError(f"unknown profile {name!r}; choose from {sorted(PROFILES)}")
    return copy.deepcopy(PROFILES[name])


def _coerce(value: str) -> Any:
    low = value.strip().lower()
    if low in {"true", "false"}:
        return low == "true"
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def apply_override(config: dict[str, Any], spec: str) -> None:
    """Apply one ``section.key=value`` override in place (used by the launchers)."""
    if "=" not in spec:
        raise ValueError(f"override must be section.key=value, got {spec!r}")
    path, value = spec.split("=", 1)
    if "." not in path:
        raise ValueError(f"override key must be section.key, got {path!r}")
    section, key = path.split(".", 1)
    config.setdefault(section, {})[key] = _coerce(value)
