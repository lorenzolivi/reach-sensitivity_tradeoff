"""Gate-rate spectra paired with the same late window as a driven exponent.

Only independent input trajectories are replicated. Tangent orientations share
one hidden trajectory and must never duplicate observations in the spectral fit.
"""
from __future__ import annotations

import math

import numpy as np

from rstlib.core.rnn_command import ALL_NEURONS, conditional_tail, fitted_law, law_samples


CONTRACT = "driven_late_window_float64_log_retention_per_input_trajectory"


def spectrum_settings(config):
    """Keep the fixed support and fitting convention, not optimizer diagnostics."""
    if config is None:
        return None
    cfg = config.get("shared", config)
    fields = ("tau_min", "tau_max", "minimum_active_units", "beta_resolution_floor",
              "beta_fit_upper", "family_ks_tolerance")
    result = {key: cfg[key] for key in fields}
    result.update(population_estimand=cfg.get("population_estimand", ALL_NEURONS),
                  measurement_estimand=cfg.get("measurement_estimand"),
                  minimum_tail_units=cfg.get("minimum_tail_units", cfg["minimum_active_units"]))
    if result["population_estimand"] != ALL_NEURONS:
        raise ValueError("matched driven spectra require the all-neuron population")
    return result


def _finite_json(value):
    if isinstance(value, dict):
        return {key: _finite_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite_json(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, np.generic):
        return value.item()
    return value


def fit_spectrum(tau, config):
    """Fit the same fixed-support/conditional-tail family as ``window_law``."""
    if config is None:
        return dict(beta_hat=None, numerical_resolved=None, family_adequate=None,
                    status="not_requested_without_spectrum_configuration")
    tau = np.asarray(tau, dtype=np.float64)
    values = law_samples(tau, config)
    result = fitted_law(values, config)
    inside = np.isfinite(tau) & (tau > config["tau_min"]) & (tau < config["tau_max"])
    result.update(all_neuron_interval_mass=float(inside.mean()),
                  population_neurons=int(tau.shape[-1]),
                  independent_input_trajectories=int(tau.shape[0]) if tau.ndim == 2 else 1,
                  fit_scope="all_neuron_fixed_interval_with_family_adequacy_diagnostic")
    if conditional_tail(config):
        units_with_tail = int(np.any(inside, axis=0).sum()) if tau.ndim == 2 else int(inside.sum())
        result["n_distinct_tail_neurons"] = units_with_tail
        if units_with_tail < config["minimum_tail_units"]:
            result.update(estimator_resolved=False, numerical_resolved=False,
                          numerical_failure="insufficient_distinct_tail_units",
                          failure="insufficient_distinct_tail_units")
    return _finite_json(result)


def summarize_rates(rate_sums, window_start, window_stop, trajectory_exponents,
                    spectrum_config=None):
    """Produce trajectory-paired retention comparisons and archival arrays."""
    sums = np.asarray(rate_sums, dtype=np.float64)
    exponents = np.asarray(trajectory_exponents, dtype=np.float64)
    count = int(window_stop) - int(window_start)
    if (sums.ndim != 2 or not all(sums.shape) or count <= 0
            or not np.isfinite(sums).all() or (sums <= 0).any()
            or exponents.shape != (sums.shape[0],) or not np.isfinite(exponents).all()):
        raise ValueError("invalid matched gate-rate sufficient statistics")
    mu = sums / count
    tau = 1. / mu
    if not np.isfinite(tau).all():
        raise ValueError("nonfinite matched transport spectrum")
    maxima = np.max(tau, axis=1)
    quantiles = np.quantile(tau, .99, axis=1, method="linear")
    retention = -np.min(mu, axis=1)
    ratios = exponents / retention
    trajectories = []
    for index in range(len(sums)):
        fit = fit_spectrum(tau[index], spectrum_config)
        trajectories.append(dict(trajectory=index, beta_hat=fit["beta_hat"], fit=fit,
            tau_max=float(maxima[index]), tau_q99=float(quantiles[index]),
            retention_exponent=float(retention[index]), late_exponent=float(exponents[index]),
            exponent_retention_ratio=float(ratios[index])))
    report = dict(contract=CONTRACT, window_start=int(window_start), window_stop=int(window_stop),
        window_steps=count, trajectory_count=len(sums), neuron_count=sums.shape[1],
        tangent_orientations_pooled=False, trajectories=trajectories,
        pooled_fit=fit_spectrum(tau, spectrum_config), tau_max=float(np.max(tau)),
        tau_q99=float(np.quantile(tau, .99, method="linear")), quantile_method="linear",
        retention_comparison="each_input_trajectory_late_exponent_divided_by_its_own_negative_minimum_mean_rate",
        rate_convention="mean_over_time_of_negative_log1p_negative_gate_float64",
        support_and_fit=spectrum_config,
        uncertainty_scope="input_trajectory_variation_not_independent_neuron_or_tangent_replication")
    arrays = dict(rate_sums=sums, mu_by_trajectory=mu, tau_by_trajectory=tau,
        window_start=np.asarray(window_start), window_stop=np.asarray(window_stop),
        trajectory_exponents=exponents, retention_exponents=retention,
        exponent_retention_ratios=ratios, tau_max=maxima, tau_q99=quantiles)
    return report, arrays
