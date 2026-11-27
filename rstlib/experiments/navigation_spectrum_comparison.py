"""Prospective, descriptive comparisons of matched and reset-batch spectra.

The margins are fixed before the fresh pilot. Passing a point-difference
margin is not a statistical equivalence test. Across-control summaries of a
one-seed pilot are not independent-network confidence intervals.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from rstlib.core.rnn_command import fitted_law, law_samples, population_tau


CONTRACT = "paired_driven_spectra_fixed_support_declared_margins"
BETA_MARGIN = .02
LOG_TAU_MARGIN = math.log(1.5)


def comparison_contract():
    return dict(contract=CONTRACT, beta_absolute_margin=BETA_MARGIN,
        log_tau_max_absolute_margin=LOG_TAU_MARGIN,
        log_tau_q99_absolute_margin=LOG_TAU_MARGIN, quantile_method="linear",
        direction="matched_minus_reset; natural log for time scales",
        primary_closure_spectrum="matched_late_Lyapunov_window",
        scope="descriptive paired differences; margins do not certify statistical equivalence",
        causal_scope="differences alone do not identify burn-in, window-length, or reset effects")


def _number(value):
    if isinstance(value, (int, float, np.integer, np.floating)) and np.isfinite(value):
        return float(value)
    return None


def compare_reset_spectrum(matched, reset_path, cfg, *, expected_model_sha256):
    """Compare the same checkpoint, preserving each declared pooling rule.

    The archived reset estimator pools snapshot-by-neuron time constants.
    The matched summary pools trajectory-by-neuron time constants estimated
    over the late Lyapunov window. Their different windows remain explicit.
    """
    result = dict(**comparison_contract(), reset_file=Path(reset_path).name,
                  model_sha256=expected_model_sha256, status="unavailable")
    if not matched:
        return dict(result, reason="matched_measurement_unavailable")
    path = Path(reset_path)
    if not path.exists():
        return dict(result, reason="reset_spectrum_unavailable")
    with np.load(path, allow_pickle=False) as archive:
        if "model_sha256" not in archive or str(archive["model_sha256"].item()) != expected_model_sha256:
            raise ValueError("reset and matched measurements must refer to the identical checkpoint")
        arrays = {name: archive[name] for name in archive.files}
    tau = np.asarray(population_tau(arrays, cfg), dtype=float)
    if tau.size == 0 or not np.isfinite(tau).all() or np.any(tau <= 0):
        return dict(result, reason="reset_transport_rates_unresolved")
    fit = fitted_law(law_samples(tau, cfg), cfg)
    reset = dict(beta_hat=_number(fit["beta_hat"]),
        beta_numerical_resolved=bool(fit["numerical_resolved"]),
        family_adequate=fit["family_adequate"], family_ks=_number(fit["family_ks"]),
        tau_max=float(tau.max()), tau_q99=float(np.quantile(tau, .99, method="linear")),
        snapshots=int(tau.shape[0]), neurons=int(tau.shape[1]),
        pooling="reset_snapshot_by_neuron_time_constants")
    matched_fit = matched.get("pooled_fit", {})
    continuous = dict(beta_hat=_number(matched_fit.get("beta_hat")),
        beta_numerical_resolved=bool(matched_fit.get("numerical_resolved", False)),
        family_adequate=matched_fit.get("family_adequate"),
        family_ks=_number(matched_fit.get("family_ks")),
        tau_max=_number(matched.get("tau_max")), tau_q99=_number(matched.get("tau_q99")),
        window_start=matched.get("window_start"), window_stop=matched.get("window_stop"),
        window_steps=matched.get("window_steps"), trajectories=matched.get("trajectory_count"),
        pooling="independent_input_trajectory_by_neuron_time_constants")
    differences = {}
    for name in ("beta_hat", "tau_max", "tau_q99"):
        first, second = continuous[name], reset[name]
        valid = first is not None and second is not None
        if name == "beta_hat":
            valid = valid and continuous["beta_numerical_resolved"] and reset["beta_numerical_resolved"]
            value = first - second if valid else None
            margin, coordinate = BETA_MARGIN, "beta"
        else:
            valid = valid and first > 0 and second > 0
            value = math.log(first / second) if valid else None
            margin, coordinate = LOG_TAU_MARGIN, "log_" + name
        differences[coordinate] = dict(difference=value, absolute_margin=margin,
            within_declared_margin=bool(abs(value) <= margin) if value is not None else None)
    return dict(result, status="compared", reset=reset, matched=continuous,
                differences=differences,
                matched_trajectory_statistics=matched.get("trajectories", []))


def summarize_comparisons(rows, *, planned_networks=None, precisions=()):
    """Keep every planned/available row; summarize separately by precision."""
    comparisons = [dict(candidate_id=r.get("candidate_id"), seed=r.get("seed"),
        dtype=r.get("dtype"), **r["spectrum_comparison"])
        for r in rows if "spectrum_comparison" in r]
    if planned_networks is not None:
        seen = {(r["candidate_id"], r["seed"], r["dtype"]) for r in comparisons}
        if len(seen) != len(comparisons):
            raise ValueError("duplicate checkpoint/precision in matched-spectrum report")
        for network in planned_networks:
            for dtype in precisions:
                key = (network["candidate_id"], network["seed"], dtype)
                if key not in seen:
                    comparisons.append(dict(candidate_id=key[0], seed=key[1], dtype=dtype,
                        **comparison_contract(), status="unavailable",
                        reason="no_completed_matched_comparison",
                        network_status=network.get("status", "unknown")))
    distributions = []
    for dtype in sorted({str(r.get("dtype")) for r in comparisons}):
        group = [r for r in comparisons if str(r.get("dtype")) == dtype]
        for coordinate in ("beta", "log_tau_max", "log_tau_q99"):
            measured = [r.get("differences", {}).get(coordinate, {}) for r in group]
            values = [r["difference"] for r in measured if r.get("difference") is not None]
            distributions.append(dict(dtype=dtype, coordinate=coordinate, total=len(group),
                resolved=len(values), unavailable=len(group) - len(values),
                within_declared_margin=sum(r.get("within_declared_margin") is True for r in measured),
                quantile_probabilities=[0., .1, .25, .5, .75, .9, 1.],
                difference_quantiles=np.quantile(values, [0., .1, .25, .5, .75, .9, 1.]).tolist() if values else None))
    return dict(**comparison_contract(), comparisons=comparisons, distributions=distributions,
        planned_networks=len(planned_networks) if planned_networks is not None else None,
        planned_precision_measurements=(len(planned_networks) * len(precisions)
                                        if planned_networks is not None else None),
        distribution_scope="descriptive across measured network checkpoints; controls and precisions are not independent seed replicates",
        retention_hypothesis="late conditional contraction may track the same-window retention-only surrogate; no fixed agreement percentage is assumed")


def paired_precision_report(rows, absolute_margin):
    indexed = {}
    for row in rows:
        if row.get("dtype") in ("float32", "float64"):
            indexed.setdefault((row["candidate_id"], row["seed"]), {})[row["dtype"]] = row
    output = []
    for (candidate, seed), modes in sorted(indexed.items()):
        first, second = modes.get("float32"), modes.get("float64")
        resolved = bool(first and second and first.get("status") == second.get("status") == "measured")
        result = dict(candidate_id=candidate, seed=seed, both_measured=resolved,
            absolute_margin=absolute_margin, both_convergence_diagnostics_pass=bool(
                first and second and first.get("converged") and second.get("converged")))
        if resolved:
            if (first["input_chunks"] != second["input_chunks"] or
                    first["initial_tangent_sha256"] != second["initial_tangent_sha256"] or
                    first["origin_model_sha256"] != second["origin_model_sha256"]):
                raise ValueError("precision comparison requires identical origin, canonical input and initial tangents")
            difference = abs(first["late_exponent"] - second["late_exponent"])
            result.update(absolute_late_exponent_difference=difference,
                          below_declared_absolute_margin=difference <= absolute_margin,
                          identical_origin_inputs_and_tangents=True)
        output.append(result)
    return dict(comparisons=output, scope="arithmetic agreement does not establish asymptotic convergence")
