"""Population contract for the isolated decoupling diagnostic, not Experiment 1."""

import numpy as np

from rstlib.core.rnn_command import fitted_law, law_samples, tail_observation_counts, snapshot_diagnostics
from rstlib.core.measurement import empirical_ks_distance


ALL_NEURONS = "all_neurons"
LEGACY_POPULATION = "gradient_median_subset"


def population_tau(arrays, cfg):
    tau = np.asarray(arrays["tau_all"], dtype=float)
    mask = np.asarray(arrays["mask_active"])
    if tau.ndim != 2 or mask.shape != tau.shape[1:] or mask.dtype != bool:
        raise ValueError("raw spectra lost neuron identity alignment")
    population = cfg.get("decoupling_population", LEGACY_POPULATION)
    if population not in (ALL_NEURONS, LEGACY_POPULATION):
        raise ValueError("unknown decoupling population")
    return tau if population == ALL_NEURONS else tau[:, mask]


def full_population_row(row, arrays, cfg):
    """Refit unchanged transport observations without selecting on optimizer RMS.

    The fixed open tail interval still defines the tail estimand. Invalid neuron
    observations are not silently removed, even outside that interval.
    """
    tau = population_tau(arrays, {**cfg, "decoupling_population": ALL_NEURONS})
    out = dict(row)
    for field in ("active_fraction", "tail_mass_given_active", "population_turnover_fraction",
                  "lambda_central_ratio", "beta_hat", "family_ks", "variance_ratio"):
        out["gradient_subset_" + field] = row.get(field)
    fit_cfg = {**cfg, "measurement_estimand": "active_tail_interval"}
    out.update(fitted_law(law_samples(tau, fit_cfg), fit_cfg))
    resolution, _ = snapshot_diagnostics(tau, fit_cfg)
    resolution.update(tail_observation_counts(tau, fit_cfg))
    out.update(resolution)
    complete = str(row.get("optimizer_state_complete", "")).lower() in {"true", "1"}
    spectrum_ok = bool(complete and tau.size and np.isfinite(tau).all() and (tau > 0).all())
    inside = (tau > cfg["tau_min"]) & (tau < cfg["tau_max"])
    tail_ok = bool(spectrum_ok and inside.sum() >= cfg["minimum_active_units"]
                   and inside.any(axis=0).sum() >= cfg["minimum_tail_units"])
    out.update(
        decoupling_population=ALL_NEURONS, n_population_units=tau.shape[1],
        population_fraction=1., tail_mass_given_population=float(inside.mean()) if tau.size else None,
        fraction_at_or_below_lower=float(np.mean(tau <= cfg["tau_min"])) if tau.size else None,
        fraction_at_or_above_upper=float(np.mean(tau >= cfg["tau_max"])) if tau.size else None,
        tau_q95=float(np.quantile(tau, .95)) if spectrum_ok else None,
        q95_resolved=spectrum_ok, tilt_resolved=tail_ok,
        empirical_tilt_information=float(np.var(np.log(tau[inside]/cfg["tau_min"]))) if tail_ok else None,
        valid=bool(tail_ok and out["numerical_resolved"]),
        # These aliases describe the original subset, not the new population.
        active_fraction=None, tail_mass_given_active=None,
        population_turnover_fraction=None, lambda_central_ratio=None,
    )
    out["numerical_resolved"] = out["valid"]
    rates = np.asarray(arrays.get("lambda_all", []), dtype=float)
    rates_ok = bool(rates.shape == tau.shape[1:] and np.isfinite(rates).all() and (rates > 0).all())
    out.update(
        optimizer_amplitudes_resolved=rates_ok,
        optimizer_lambda_min=float(rates.min()) if rates_ok else None,
        optimizer_lambda_max=float(rates.max()) if rates_ok else None,
        optimizer_lambda_ratio=float(rates.max()/rates.min()) if rates_ok else None,
        optimizer_amplitude_scope="All-neuron projections at this observation; not a lag-uniform or across-training bound.",
    )
    half = tau.shape[0]//2
    out["within_window_ks"] = (empirical_ks_distance(law_samples(tau[:half], fit_cfg),
                                          law_samples(tau[half:], fit_cfg))
                                if tail_ok and half else None)
    out["measurement_status"] = ("resolved_law" if out["valid"] else
        "law_parameter_out_of_range" if out.get("numerical_failure") == "beta_unresolved"
        else "measurement_unresolved")
    return out
