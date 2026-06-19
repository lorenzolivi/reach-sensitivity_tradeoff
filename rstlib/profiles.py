"""Experimental setup for the reach--sensitivity validation, as Python dicts.

Two profiles only, matching the launcher interface:

  smoke : reduced setup -- laptop, pipeline integrity + sign checks.
  full  : publication-level setup -- GPU/DGX, seeds/replicas/bootstrap.

This module is the single source of truth for the complete per-profile setup.
``rst.sh`` and ``plot_all.sh`` select a profile and may override the headline
knobs (``--set section.key=value``); the long tail of parameters lives here.

Each profile is a nested dict with the sections the experiments read:
  profile, theory, control, spectrum, replication   (analytic / theory modality)
  controlled                                         (Experiment 2 rnn)
  emergent                                           (free-gate complement, rnn)
"""

from __future__ import annotations

import copy
from typing import Any


SMOKE: dict[str, Any] = {
    "profile": {"name": "smoke", "seed": 7},
    "spectrum": {
        "hidden_size": 64, "beta_min": 0.25, "beta_max": 0.95, "num_beta": 7,
        "tau_min": 1.0, "tau_max": 200.0, "tail_fraction": 0.30,
    },
    "theory": {"gamma": 2.5, "alpha_jump": 1.5, "sample_size_n": 1024},
    "replication": {"replicas": 2, "seeds": 2, "bootstrap": 20, "confidence": 0.95},
    "control": {
        "kappa": 1.0, "eta_g": 1.0, "eta_j": 1.0,
        "eta_j_min": 0.001, "eta_j_max": 1000.0, "num_eta_j": 7,
        "alpha_jump": 1.5, "lambda_temper": 2.0, "c_alpha": 1.0,
    },
    # Experiment 2 (rnn): controlled-spectrum front placement.
    "controlled": {
        "beta_min": 0.30, "beta_max": 0.90, "num_beta": 4,
        "hidden_size": 48, "input_dim": 4, "sequence_length": 64, "base_delay": 5,
        "task_type": "kernel_memory",
        "base_train_steps": 200, "horizon_train_steps": 120,
        "batch_size": 16, "learning_rate": 0.005, "weight_decay": 0.01,
        "recurrent_scale": 0.7, "gate_mode": "anchored", "anchor_weight": 0.3,
        "lambda_mode": "uniform", "beta_estimator": "truncated_mle",
        "beta_error_tol": 0.15, "min_effective_rank": 3.0,
        "lag_min": 2, "lag_max": 24, "num_lags": 5,
        "sample_budget_n": 24, "sample_budget_n2": 48, "horizon_threshold": 0.5,
        "tau_min": 1.0, "tau_max": 200.0, "tail_fraction": 0.30,
        "controlled_gamma": 2.0, "alpha_jump": 1.5,
        "stationary_window": 3, "stationary_rel_tol": 0.08,
        "device": "auto", "num_threads": 1,
    },
    # Free-gate complement (rnn): beta EMERGES under a swept knob.
    "emergent": {
        "knob": "recurrent_scale", "knob_min": 0.5, "knob_max": 1.2, "num_knob": 4,
        "hidden_size": 48, "input_dim": 4, "sequence_length": 64, "base_delay": 5,
        "task_type": "linear_copy",
        "base_train_steps": 200, "horizon_train_steps": 120,
        "batch_size": 16, "learning_rate": 0.005, "weight_decay": 0.01,
        "gate_init": "chrono", "tau_init_max": 25.0, "gate_bias_spread": 1.0,
        "min_effective_rank": 3.0,
        "lag_min": 2, "lag_max": 24, "num_lags": 5,
        "sample_budget_n": 24, "sample_budget_n2": 48, "horizon_threshold": 0.5,
        "tau_min": 1.0, "tau_max": 200.0, "tail_fraction": 0.30,
        "device": "auto", "num_threads": 1,
    },
}

FULL: dict[str, Any] = {
    "profile": {"name": "full", "seed": 31},
    "spectrum": {
        "hidden_size": 4096, "beta_min": 0.15, "beta_max": 0.995, "num_beta": 20,
        "tau_min": 1.0, "tau_max": 20000.0, "tail_fraction": 0.15,
    },
    "theory": {"gamma": 2.5, "alpha_jump": 1.5, "sample_size_n": 65536},
    "replication": {"replicas": 10, "seeds": 8, "bootstrap": 1000, "confidence": 0.95},
    "control": {
        "kappa": 1.0, "eta_g": 1.0, "eta_j": 1.0,
        "eta_j_min": 0.001, "eta_j_max": 2000.0, "num_eta_j": 20,
        "alpha_jump": 1.5, "lambda_temper": 2.0, "c_alpha": 1.0,
    },
    "controlled": {
        "beta_min": 0.20, "beta_max": 0.95, "num_beta": 12,
        "hidden_size": 1024, "input_dim": 8, "sequence_length": 256, "base_delay": 24,
        "task_type": "kernel_memory",
        "base_train_steps": 1500, "horizon_train_steps": 800,
        "batch_size": 64, "learning_rate": 0.003, "weight_decay": 0.01,
        "recurrent_scale": 0.7, "gate_mode": "anchored", "anchor_weight": 0.3,
        "lambda_mode": "uniform", "beta_estimator": "truncated_mle",
        "beta_error_tol": 0.10, "min_effective_rank": 3.0,
        "lag_min": 2, "lag_max": 192, "num_lags": 12,
        "sample_budget_n": 64, "sample_budget_n2": 256, "horizon_threshold": 0.5,
        "tau_min": 1.0, "tau_max": 20000.0, "tail_fraction": 0.15,
        "controlled_gamma": 2.0, "alpha_jump": 1.5,
        "stationary_window": 5, "stationary_rel_tol": 0.05,
        "device": "cuda", "num_threads": 8,
    },
    "emergent": {
        "knob": "recurrent_scale", "knob_min": 0.35, "knob_max": 1.35, "num_knob": 12,
        "hidden_size": 1024, "input_dim": 8, "sequence_length": 256, "base_delay": 24,
        "task_type": "linear_copy",
        "base_train_steps": 1500, "horizon_train_steps": 800,
        "batch_size": 64, "learning_rate": 0.003, "weight_decay": 0.01,
        "gate_init": "chrono", "tau_init_max": 150.0, "gate_bias_spread": 1.0,
        "min_effective_rank": 3.0,
        "lag_min": 2, "lag_max": 192, "num_lags": 12,
        "sample_budget_n": 64, "sample_budget_n2": 256, "horizon_threshold": 0.5,
        "tau_min": 1.0, "tau_max": 20000.0, "tail_fraction": 0.15,
        "device": "cuda", "num_threads": 8,
    },
}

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
