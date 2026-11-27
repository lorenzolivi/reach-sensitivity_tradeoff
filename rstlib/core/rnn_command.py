"""Spectral measurements and shared safeguards for trained RNN experiments."""

from __future__ import annotations

import math
import numpy as np

from rstlib.core.forced_spectrum import truncated_pareto_beta_mle
from rstlib.core.measurement import (
    empirical_ks_distance,
    spectral_fisher_varlog,
    truncated_pareto_fisher,
)

RNN_ARM_CONTRACT = "measured_endpoints_frozen_readouts"
LAW_ESTIMATOR = "fixed_support_currently_active_pooled_law"
TAIL_ESTIMATOR = "fixed_interval_currently_active_conditional_tail"
BANK_CONTRACT = "candidate_bank_with_conditional_resolution_diagnostics"
SUPPORT_CONTRACT = "separate_actuator_transport_support"
FISHER_CONTRACT = "fitted_law_metric_with_separate_empirical_tilt"
READOUT_CONTRACT = "post_settle_refit_then_frozen_certification"
ALL_NEURONS = "all_neurons"
LEGACY_POPULATION = "currently_active_endpoint_median_rule"
FINITE_POSITIVE_RATES = "finite_positive_rates_spread_diagnostic"
LEGACY_CAPPED_RATES = "projected_rate_spread_cap"
BOUNDED_TRAINING = "bounded_transport_emergency_global_l2"


def transport_gate_floor(tau_max):
    """Round upward to float32 so the realized transport cap is not exceeded."""
    if not np.isfinite(tau_max) or tau_max <= 0:
        raise ValueError("gate_tau_max must be finite and positive")
    exact = -math.expm1(-1.0 / tau_max)
    value = np.float32(exact)
    if float(value) < exact:
        value = np.nextafter(value, np.float32(np.inf))
    if not 0 < value < 1:
        raise ValueError("gate floor is not representable inside (0,1)")
    return float(value)


def validate_training_safeguards(cfg):
    """Missing declaration preserves archived and standalone training recipes."""
    contract = cfg.get("training_safeguard_contract")
    if contract is None:
        if cfg.get("gate_tau_max") is not None or cfg.get("gradient_clip_max_norm") is not None:
            raise ValueError("bounded gates/clipping require an explicit training contract")
        return
    if contract != BOUNDED_TRAINING:
        raise ValueError("unknown training safeguard contract")
    cap, norm = cfg.get("gate_tau_max"), cfg.get("gradient_clip_max_norm")
    if (not isinstance(cap, (int, float)) or not np.isfinite(cap)
            or cap <= max(cfg["actuator_tau_max"], cfg["tau_init_max"])
            or not isinstance(norm, (int, float)) or not np.isfinite(norm) or norm <= 0
            or norm >= math.sqrt(np.finfo(np.float32).max) / 100):
        raise ValueError("invalid transport cap or emergency gradient norm")
    near = cfg.get("gate_boundary_fraction")
    if not isinstance(near, (int, float)) or not np.isfinite(near) or not 0 < near < 1:
        raise ValueError("gate_boundary_fraction must define a diagnostic band in (0,1)")
    transport_gate_floor(cap)


def gradient_diagnostics(norms, scales):
    """Step summaries are descriptive, not independent statistical replicates."""
    norms, scales = np.asarray(norms, float), np.asarray(scales, float)
    if (norms.ndim != 1 or norms.shape != scales.shape
            or not np.isfinite(norms).all() or not np.isfinite(scales).all()
            or (norms < 0).any() or ((scales <= 0) | (scales > 1)).any()):
        raise ValueError("invalid raw gradient diagnostics")
    n = len(norms)
    return dict(gradient_observed_steps=n, gradient_clipped_steps=int((scales < 1).sum()),
                gradient_clipped_fraction=float(np.mean(scales < 1)) if n else None,
                gradient_norm_median=float(np.median(norms)) if n else None,
                gradient_norm_p99=float(np.quantile(norms, .99)) if n else None,
                gradient_norm_max=float(norms.max()) if n else None,
                gradient_min_scale=float(scales.min()) if n else None,
                gradient_squared_norm_retained=(float(np.sum((norms/norms.max()*scales)**2)
                    / np.sum((norms/norms.max())**2)) if n and norms.max() > 0 else None))


def population_contract(cfg):
    # Missing metadata denotes an archived median-subset contract, never a
    # retrospective change to the meaning of already executed feedback.
    population = cfg.get("population_estimand", LEGACY_POPULATION)
    if population not in (ALL_NEURONS, LEGACY_POPULATION):
        raise ValueError("unknown measurement population")
    return population


def conditional_tail(cfg):
    return cfg.get("measurement_estimand") in {"active_tail_interval", "all_neuron_tail_interval"}


def optimizer_rate_contract(cfg):
    contract = cfg.get("optimizer_rate_contract", LEGACY_CAPPED_RATES)
    if contract not in (FINITE_POSITIVE_RATES, LEGACY_CAPPED_RATES):
        raise ValueError("unknown optimizer-rate validity contract")
    if contract == FINITE_POSITIVE_RATES and population_contract(cfg) != ALL_NEURONS:
        raise ValueError("diagnostic-only rate spread requires the all-neuron population")
    return contract


def optimizer_rates_valid(row, cfg):
    if optimizer_rate_contract(cfg) == FINITE_POSITIVE_RATES:
        # The spread can be arbitrarily large, but missing or invalid
        # optimizer projections cannot silently become valid observations.
        return row.get("optimizer_amplitudes_resolved") is True
    return bool(row["lambda_central_ratio"] <= cfg["max_lambda_central_ratio"])


def law_estimator(cfg):
    if population_contract(cfg) == ALL_NEURONS:
        return "fixed_interval_all_neuron_conditional_tail" if conditional_tail(cfg) else "fixed_support_all_neuron_pooled_law"
    return TAIL_ESTIMATOR if conditional_tail(cfg) else LAW_ESTIMATOR


def population_mask(arrays, cfg):
    tau = np.asarray(arrays["tau_all"])
    if tau.ndim != 2:
        raise ValueError("population spectra require snapshots x neurons")
    if population_contract(cfg) == ALL_NEURONS:
        if "mask_population" not in arrays:
            raise ValueError("all-neuron archive lacks its population mask; cannot relabel legacy feedback")
        mask = np.asarray(arrays["mask_population"])
        if not mask.all():
            raise ValueError("all-neuron population cannot exclude neurons")
    else:
        mask = np.asarray(arrays["mask_active"])
    if mask.dtype != bool or mask.shape != tau.shape[1:]:
        raise ValueError("population mask lost neuron identity alignment")
    return mask


def population_tau(arrays, cfg):
    return np.asarray(arrays["tau_all"])[:, population_mask(arrays, cfg)]


def tail_mass_field(cfg):
    return "tail_mass_given_population" if population_contract(cfg) == ALL_NEURONS else "tail_mass_given_active"


def transport_numerical_support():
    """Outer numerical envelope of measurement.transport_time_constants.

    Its mathematical range is (0, infinity). Float64 gate clipping supplies
    only numerical endpoints, not a physical cutoff or a Pareto-family claim.
    Padding covers rounding in the mean of the clipped log-retentions.
    """
    eps = np.finfo(float).eps
    return (1 - 1e-12) / -math.log(eps), (1 + 1e-12) / -math.log1p(-eps)


def snapshot_diagnostics(tau, cfg):
    """Descriptive counts and covariance across measured neuron identities.

    These arrays summarize the snapshots; they are not sampling variances or
    effective sample sizes. Inferential replication is across network seeds.
    """
    t = np.asarray(tau, dtype=float)
    if t.ndim != 2:
        raise ValueError("snapshot diagnostics require snapshots x units")
    m, n = t.shape
    result = {
        "n_snapshots": m,
        "n_active_units": n,
        "n_pooled_samples": m * n,
        "adjacent_snapshot_correlation": None,
    }
    if m < 2 or n < 2 or not np.isfinite(t).all() or (t <= 0).any():
        return result, {}
    covariance = np.cov(np.log(t), ddof=1)
    variance = np.diag(covariance)
    denominator = np.sqrt(np.outer(variance, variance))
    correlation = np.divide(
        covariance, denominator, out=np.full_like(covariance, np.nan),
        where=denominator > 0,
    )
    arrays = {
        "log_tau_snapshot_covariance": covariance,
        "log_tau_snapshot_correlation": correlation,
    }
    adjacent = np.diag(correlation, 1)
    if np.isfinite(adjacent).all():
        result["adjacent_snapshot_correlation"] = float(adjacent.mean())
    return result, arrays


def active_mask(rms):
    rms = np.asarray(rms, dtype=float)
    positive = rms[np.isfinite(rms) & (rms > 0)]
    threshold = float(np.median(positive)) if positive.size else float("inf")
    return np.isfinite(rms) & (rms >= threshold) & (rms > 0)


def law_samples(tau, cfg):
    values = np.asarray(tau, dtype=float).ravel()
    if conditional_tail(cfg):
        valid = np.isfinite(values) & (values > 0)
        # Invalid measurements still reach fitted_law and fail; only the
        # explicitly declared outside-interval observations are conditioned out.
        return values[~valid | ((values > cfg["tau_min"]) & (values < cfg["tau_max"]))]
    return values


def tail_observation_counts(tau, cfg):
    """Count observations and distinct neurons in the declared open tail window."""
    t = np.asarray(tau, dtype=float)
    if t.ndim != 2 or t.shape[0] == 0:
        raise ValueError("tail counts require nonempty snapshots x units")
    inside = np.isfinite(t) & (t > cfg["tau_min"]) & (t < cfg["tau_max"])
    counts = inside.sum(axis=0)
    return {
        "n_fit_samples": int(counts.sum()),
        "n_tail_unit_trajectories": int((counts > 0).sum()),
        "n_tail_units_last_snapshot": int(inside[-1].sum()),
    }


def task_design(cfg: dict) -> dict:
    if cfg.get("dataset", "synthetic") == "electricity":
        from rstlib.core.real_data import forecast_task_design
        design = forecast_task_design(cfg, cfg["forecast_horizons"])
        design.update(burnin_input_steps=cfg["forecast_context_hours"] - 1,
                      scored_input_steps=1, long_task_role="longer_forecast_no_reselection")
        return design
    taus = [cfg["task_time_constant"], cfg["reach_task_time_constant"]]
    nodes, weights = np.polynomial.hermite.hermgauss(128)
    variance = float(weights @ np.tanh(np.sqrt(2) * nodes) ** 2 / math.sqrt(math.pi))
    return {
        "names": ["short", "long"],
        "time_constants_input_steps": taus,
        "reference_variances": [variance * math.tanh(1 / (2 * t)) for t in taus],
        "burnin_input_steps": math.ceil(cfg["task_burnin_times"] * max(taus)),
        "scored_input_steps": cfg["scored_input_steps"],
        "selection_task": "short",
        "long_task_role": "stress_check_no_reselection",
        "controller_clock": "optimizer_updates",
        "task_clock": "input_steps",
        "score_estimator": "known_stationary_variance_normalized_mse",
    }


def fitted_law(samples, cfg):
    """Separate numerical resolution from adequacy; keep the legacy joint flag."""
    t = np.asarray(samples, dtype=float).ravel()
    inside = np.isfinite(t) & (t > cfg["tau_min"]) & (t < cfg["tau_max"])
    base = {
        "beta_hat": float("nan"),
        "fitted_fisher_information": float("nan"),
        "empirical_tilt_information": float("nan"),
        "variance_ratio": float("nan"),
        "fisher_contract": FISHER_CONTRACT,
        # Retain the historical window-field meaning; selection uses the
        # explicitly named model curvature, never this compatibility alias.
        "fisher_information": float("nan"),
        "family_ks": float("nan"),
        "support_fraction": float(inside.mean()) if t.size else 0.0,
        "estimator_resolved": False,
        "numerical_resolved": False,
        "family_adequate": None,
        "estimator_class": law_estimator(cfg),
    }
    if t.size < cfg["minimum_active_units"] or not inside.all():
        return {**base, "failure": "unresolved_support_or_population",
                "numerical_failure": "unresolved_support_or_population"}
    beta = truncated_pareto_beta_mle(t.tolist(), cfg["tau_min"], cfg["tau_max"])
    if not cfg["beta_resolution_floor"] < beta < cfg["beta_fit_upper"]:
        return {**base, "beta_hat": beta, "failure": "beta_unresolved",
                "numerical_failure": "beta_unresolved"}
    y = np.sort(np.log(t / cfg["tau_min"]))
    c = math.log(cfg["tau_max"] / cfg["tau_min"])
    cdf = -np.expm1(-beta * y) / -math.expm1(-beta * c)
    ks = float(
        max(
            np.max(np.arange(1, len(y) + 1) / len(y) - cdf),
            np.max(cdf - np.arange(len(y)) / len(y)),
        )
    )
    tilt = spectral_fisher_varlog(t, cfg["tau_min"])
    curvature = truncated_pareto_fisher(beta, cfg["tau_min"], cfg["tau_max"])
    if not np.isfinite([curvature, tilt]).all() or curvature <= 0 or tilt < 0:
        return {**base, "beta_hat": beta, "failure": "nonfinite_information",
                "numerical_failure": "nonfinite_information"}
    return {
        **base,
        "beta_hat": beta,
        "fisher_information": tilt,
        "empirical_tilt_information": tilt,
        "fitted_fisher_information": curvature,
        "variance_ratio": tilt / curvature,
        "family_ks": ks,
        "numerical_resolved": True,
        "numerical_failure": "",
        "family_adequate": bool(ks <= cfg["family_ks_tolerance"]),
        "estimator_resolved": bool(ks <= cfg["family_ks_tolerance"]),
        "failure": (
            "" if ks <= cfg["family_ks_tolerance"] else "canonical_section_unresolved"
        ),
    }


def window_law(tau, rms, rates, cohort, previous, cfg):
    """Measure the declared population; gradient rank is not learning eligibility."""
    tau = np.asarray(tau, dtype=float)
    rms, rates = np.asarray(rms), np.asarray(rates)
    if tau.ndim != 2 or tau.shape[1:] != rms.shape or rms.shape != rates.shape:
        raise ValueError("all-unit measurements lost identity alignment")
    gradient_mask = active_mask(rms)
    population = population_contract(cfg)
    mask = np.ones(rms.shape, dtype=bool) if population == ALL_NEURONS else gradient_mask
    selected = tau[:, mask]
    result = fitted_law(law_samples(selected, cfg), cfg)
    resolution, covariance_arrays = snapshot_diagnostics(selected, cfg)
    if conditional_tail(cfg):
        resolution.update(tail_observation_counts(selected, cfg))
        inside = np.isfinite(selected) & (selected > cfg["tau_min"]) & (selected < cfg["tau_max"])
        all_inside = np.isfinite(tau) & (tau > cfg["tau_min"]) & (tau < cfg["tau_max"])
        result.update(
            estimator_class=law_estimator(cfg),
            active_fraction=float(gradient_mask.mean()),
            tail_mass_given_active=float(all_inside[:, gradient_mask].mean()) if gradient_mask.any() else None,
            active_tail_fraction_all=float(all_inside[:, gradient_mask].sum() / tau.size),
            tail_mass_given_population=float(inside.mean()) if selected.size else None,
            all_unit_interval_mass=float(all_inside.mean()),
            fraction_at_or_below_lower=float(np.mean(selected <= cfg["tau_min"])) if selected.size else None,
            fraction_at_or_above_upper=float(np.mean(selected >= cfg["tau_max"])) if selected.size else None,
            invalid_active_fraction=float(np.mean(~np.isfinite(selected) | (selected <= 0))) if selected.size else None,
            fisher_scope="conditional truncated tail shape only; not full-population Fisher information",
        )
        result["tail_mass_weighted_fisher"] = (
            result["tail_mass_given_population"] * result["fisher_information"] if selected.size else None
        )
        if resolution["n_tail_unit_trajectories"] < cfg.get("minimum_tail_units", cfg["minimum_active_units"]):
            result.update(estimator_resolved=False, numerical_resolved=False,
                          numerical_failure="insufficient_distinct_tail_units",
                          failure="insufficient_distinct_tail_units")
    result.update(resolution)
    result["n_population_units"] = int(mask.sum())
    result["population_fraction"] = float(mask.mean())
    if population == ALL_NEURONS:
        result["n_active_units"] = int(gradient_mask.sum())
    result["out_of_support_fraction"] = 1 - result["support_fraction"]
    result["population_size"] = int(mask.sum())
    result["population_turnover_fraction"] = float(np.mean(mask != previous))
    result["cohort_mismatch_fraction"] = float(np.mean(mask != cohort))
    result["population_estimand"] = population
    good_rates = rates[mask]
    rate_ok = bool(
        good_rates.size and np.isfinite(good_rates).all() and (good_rates > 0).all()
    )
    lo, hi = np.quantile(good_rates, [0.01, 0.99]) if rate_ok else (0.0, float("inf"))
    result["lambda_central_ratio"] = float(hi / lo) if lo > 0 else float("inf")
    result["optimizer_amplitudes_resolved"] = rate_ok
    result["optimizer_lambda_min"] = float(good_rates.min()) if rate_ok else None
    result["optimizer_lambda_max"] = float(good_rates.max()) if rate_ok else None
    result["optimizer_rate_contract"] = optimizer_rate_contract(cfg)
    result["lambda_spread_reference"] = cfg["max_lambda_central_ratio"]
    result["lambda_spread_exceeds_reference"] = (
        bool(result["lambda_central_ratio"] > cfg["max_lambda_central_ratio"]) if rate_ok else None
    )
    halves = np.array_split(selected, 2)
    result["within_window_ks"] = (
        empirical_ks_distance(law_samples(halves[0], cfg), law_samples(halves[1], cfg))
        if all(law_samples(h, cfg).size for h in halves)
        else float("inf")
    )
    result["valid"] = bool(
        result["estimator_resolved"]
        and mask.sum() >= cfg["minimum_active_units"]
        and optimizer_rates_valid(result, cfg)
        and result["within_window_ks"] <= cfg["stationarity_ks_tolerance"]
    )
    arrays = {
        "tau_all": tau,
        "mask_active": gradient_mask,
        "mask_population": mask,
        "mask_cohort": cohort,
        "mask_previous": previous,
        "projected_rms": rms,
        "lambda_all": rates,
        **covariance_arrays,
    }
    for name, values in (("all", tau), ("cohort", tau[:, cohort])):
        result[name + "_beta_diagnostic"] = fitted_law(law_samples(values, cfg), cfg)["beta_hat"]
    return result, arrays


