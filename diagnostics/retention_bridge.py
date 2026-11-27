"""Measurement-aware retention mixtures and a common-threshold calibration.

M(lag) is an equal-neuron retention mixture, not a reconstructed task score or
the full recurrent Jacobian. A calibrated horizon solves
log M(H) = log b - log N / kappa. All inputs, fits and exclusions remain
explicit; no training, file I/O, parameter search or scientific gate occurs.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
import math
from typing import Callable, Mapping

import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp


def validated_timescales(tau) -> np.ndarray:
    """Return a copy of the full positive finite spectrum, rejecting any bad entry."""
    values = np.asarray(tau, dtype=float).ravel().copy()
    if values.size == 0 or not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("the full time-scale spectrum must be nonempty, finite and strictly positive")
    return values


def _positive(value, name):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and strictly positive")
    return value


@dataclass(frozen=True)
class RetentionCurve:
    """A normalized discrete mixture, including quadrature representations."""
    tau: np.ndarray
    log_weights: np.ndarray
    metadata: dict

    @property
    def scale(self):
        return float(np.max(self.tau))

    def __call__(self, lag):
        values = np.asarray(lag, dtype=float)
        if not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError("retention lags must be finite and nonnegative")
        with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
            attenuation = -values[..., None]/self.tau
            result = logsumexp(self.log_weights + attenuation, axis=-1)
            # Preserve accuracy near M=1, where subtracting two log normalizers
            # would lose a small but measurable decay. Large lags use logsumexp.
            loss = np.sum(np.exp(self.log_weights)*np.expm1(attenuation), axis=-1)
            result = np.where(loss > -.5, np.log1p(loss), result)
        return float(result) if values.ndim == 0 else result


def _curve(tau, log_weights, metadata):
    tau = validated_timescales(tau)
    log_weights = np.asarray(log_weights, dtype=float).ravel().copy()
    if len(log_weights) != len(tau) or not np.isfinite(log_weights).all():
        raise ValueError("each mixture component needs a finite log weight")
    log_weights -= logsumexp(log_weights)
    tau.setflags(write=False)
    log_weights.setflags(write=False)
    return RetentionCurve(tau, log_weights, dict(metadata))


def empirical_curve(tau) -> RetentionCurve:
    """Equal-neuron full-spectrum mixture; no truncation, trimming or clipping."""
    values = validated_timescales(tau)
    return _curve(values, np.zeros(values.size), dict(kind="empirical", n_timescales=values.size))


def empirical_window_curve(tau, tau_min, tau_max) -> RetentionCurve:
    """Explicitly conditioned comparison, after validating the entire spectrum.

    Membership follows the experiment's open interval. Removed observations
    are counted in metadata; an empty window raises rather than fabricating a
    law. The unconditioned empirical_curve remains a separate model.
    """
    values = validated_timescales(tau)
    lower, upper = _window(tau_min, tau_max)
    inside = (values > lower) & (values < upper)
    curve = empirical_curve(values[inside])
    return RetentionCurve(curve.tau, curve.log_weights, dict(kind="empirical_conditioned",
        n_timescales=int(inside.sum()), n_full_timescales=len(values),
        n_outside_window=int((~inside).sum()), window_mass=float(inside.mean()),
        tau_min=lower, tau_max=upper, window_convention="open"))


def _window(tau_min, tau_max):
    lower, upper = _positive(tau_min, "tau_min"), _positive(tau_max, "tau_max")
    if upper <= lower:
        raise ValueError("tau_max must exceed tau_min")
    return lower, upper


@lru_cache(maxsize=12)
def _legendre(order):
    nodes, weights = np.polynomial.legendre.leggauss(order)
    nodes.setflags(write=False)
    weights.setflags(write=False)
    return nodes, weights


def canonical_curve(beta, tau_min, tau_max, *, quadrature_order=128) -> RetentionCurve:
    """Truncated-Pareto retention integral by quadrature in log time scale.

    On y=log(tau/tau_min), the density is proportional to exp(-beta*y).
    Beta=0 is the continuous log-uniform limit. Log weights are normalized
    before evaluating M, avoiding the cancellation in beta/(1-exp(-beta*c)).
    """
    beta = float(beta)
    if not math.isfinite(beta) or beta < 0:
        raise ValueError("canonical beta must be finite and nonnegative")
    lower, upper = _window(tau_min, tau_max)
    if isinstance(quadrature_order, bool) or int(quadrature_order) != quadrature_order or quadrature_order < 8:
        raise ValueError("quadrature_order must be an integer of at least eight")
    nodes, weights = _legendre(int(quadrature_order))
    width = math.log(upper)-math.log(lower)
    y = .5*width*(nodes+1)
    tau = np.exp(math.log(lower)+y)
    return _curve(tau, np.log(weights)-beta*y,
        dict(kind="canonical_conditioned", beta=beta, tau_min=lower, tau_max=upper,
             quadrature_order=int(quadrature_order), log_width=width))


def empirical_log_retention(lag, tau):
    return empirical_curve(tau)(lag)


def canonical_log_retention(lag, beta, tau_min, tau_max, *, quadrature_order=128):
    return canonical_curve(beta, tau_min, tau_max, quadrature_order=quadrature_order)(lag)


def retention_horizon(log_target, log_retention: Callable, *, scale=None) -> dict:
    """Invert log M(H)=log_target without capping H at the spectral endpoint.

    Finite log_target<0 represents a target strictly between zero and one,
    even when exponentiating it would underflow. Invalid targets are explicit
    undefined predictions. The bracketing limit is floating-point range only.
    """
    target = float(log_target)
    base = dict(log_target=target, horizon=None, status="undefined_target", reason="target must satisfy 0 < q < 1")
    if not math.isfinite(target) or target >= 0:
        return base
    scale = _positive(scale if scale is not None else getattr(log_retention, "scale", 1.), "bracket scale")
    at_zero = float(log_retention(0.))
    if not math.isfinite(at_zero) or abs(at_zero) > 1e-10:
        raise ValueError("retention curve must be normalized to log M(0)=0")

    def difference(value):
        result = float(log_retention(value))-target
        if math.isnan(result) or result == math.inf:
            raise ValueError("retention curve returned an invalid log value")
        return result

    upper = scale
    bracket_doublings = 0
    maximum = np.finfo(float).max
    while difference(upper) > 0:
        if upper == maximum:
            return dict(base, status="unresolved_numeric_range", reason="root exceeds finite floating-point lag range",
                        bracket_upper=upper, bracket_doublings=bracket_doublings)
        upper = min(upper*2, maximum) if upper <= maximum/2 else maximum
        bracket_doublings += 1
    try:
        value = brentq(difference, 0., upper, xtol=np.nextafter(0., 1.), rtol=1e-12, maxiter=512)
    except (RuntimeError, OverflowError) as error:
        return dict(base, status="unresolved_numeric_root", reason=str(error),
                    bracket_upper=upper, bracket_doublings=bracket_doublings)
    return dict(base, status="resolved", reason="", horizon=float(value),
                log_residual=difference(value), bracket_upper=upper, bracket_doublings=bracket_doublings)


def predicted_horizon(log_b, budget, log_retention: Callable, *, kappa=2., scale=None):
    kappa, budget = _positive(kappa, "kappa"), _positive(budget, "budget")
    return retention_horizon(float(log_b)-math.log(budget)/kappa, log_retention, scale=scale)


def _record_curve(record, curves):
    for name in ("seed", "control_id", "budget", "curve_id"):
        if name not in record:
            raise ValueError(f"calibration record lacks {name}")
    if record["curve_id"] not in curves:
        raise ValueError(f"no retention curve for {record['curve_id']!r}")
    budget = _positive(record["budget"], "record budget")
    return curves[record["curve_id"]], budget


def _censored(record):
    return bool(record.get("horizon_censored", record.get("censored", False))) or record.get("horizon_status") in {"right_censored", "left_censored"}


def calibration_bound(record, curve, *, kappa=2.):
    """Translate H brackets to log-b brackets, reversing their orientation.

    An absent horizon upper bound gives log b no finite lower bound. If neither
    horizon endpoint is observed, the reported upper bound is only M(0)=1,
    explicitly marked as unavailable measurement information.
    """
    kappa = _positive(kappa, "kappa")
    offset = math.log(_positive(record["budget"], "record budget"))/kappa
    lower = record.get("horizon_lower", record.get("lower"))
    upper = record.get("horizon_upper", record.get("upper"))
    for value in (lower, upper):
        if value is not None and (not math.isfinite(float(value)) or float(value) < 0):
            raise ValueError("observed horizon bounds must be finite and nonnegative, or None for open")
    if lower is not None and upper is not None and float(upper) < float(lower):
        raise ValueError("horizon upper bound is smaller than its lower bound")
    log_b_lower = float(curve(float(upper)))+offset if upper is not None else -math.inf
    log_b_upper = float(curve(float(lower)))+offset if lower is not None else offset
    return dict(log_b_lower=log_b_lower, log_b_upper=log_b_upper,
        horizon_lower=lower, horizon_upper=upper,
        status="bounded" if lower is not None and upper is not None else
               "one_sided" if lower is not None or upper is not None else "measurement_bounds_unavailable",
        upper_uses_only_zero_lag_normalization=lower is None)


def fit_common_log_b(records, curves: Mapping, *, kappa=2.) -> dict:
    """Calibrate one common constant, balancing budgets, controls, then seeds.

    Repeated observations first average within (seed,control,budget). Only
    uncensored finite positive horizons contribute point estimates. Censored
    observations retain inequality bounds and counts, without top-lag imputation.
    """
    records = list(records)
    kappa = _positive(kappa, "kappa")
    cells, observations = defaultdict(list), []
    for index, record in enumerate(records):
        curve, budget = _record_curve(record, curves)
        bound = calibration_bound(record, curve, kappa=kappa)
        horizon = record.get("horizon")
        censored = _censored(record)
        point_valid = (not censored and horizon is not None and math.isfinite(float(horizon)) and float(horizon) > 0)
        log_b = float(curve(float(horizon)))+math.log(budget)/kappa if point_valid else None
        if log_b is not None and not math.isfinite(log_b):
            point_valid, log_b = False, None
        reason = "" if point_valid else "censored_horizon" if censored else "unavailable_or_nonpositive_horizon"
        if point_valid:
            cells[(record["seed"], record["control_id"], budget)].append(log_b)
        observations.append(dict(record_index=index, seed=record["seed"], control_id=record["control_id"],
            budget=budget, curve_id=record["curve_id"], horizon=horizon, horizon_censored=censored,
            point_used=point_valid, point_exclusion=reason, log_b_point=log_b, **bound))
    control_values = defaultdict(list)
    cell_rows = []
    for (seed, control, budget), values in cells.items():
        estimate = float(np.mean(values))
        control_values[(seed, control)].append(estimate)
        cell_rows.append(dict(seed=seed, control_id=control, budget=budget, n_observations=len(values), log_b=estimate))
    seed_values = defaultdict(list)
    for (seed, _), values in control_values.items():
        seed_values[seed].append(float(np.mean(values)))
    per_seed = {seed: float(np.mean(values)) for seed, values in seed_values.items()}
    log_b = float(np.mean(list(per_seed.values()))) if per_seed else None
    informative_bounds = [row for row in observations if row["status"] != "measurement_bounds_unavailable"]
    bound_lower = max((row["log_b_lower"] for row in informative_bounds), default=-math.inf)
    bound_upper = min((row["log_b_upper"] for row in informative_bounds), default=math.inf)
    for row in observations:
        row["common_log_b_outside_bound"] = (None if log_b is None or row["status"] == "measurement_bounds_unavailable"
            else bool(log_b < row["log_b_lower"] or log_b > row["log_b_upper"]))
    return dict(status="calibrated" if log_b is not None else "no_uncensored_calibration",
        log_b=log_b, kappa=kappa, n_records=len(records), n_point_records=sum(r["point_used"] for r in observations),
        n_censored_records=sum(r["horizon_censored"] for r in observations),
        n_unavailable_records=sum(not r["point_used"] and not r["horizon_censored"] for r in observations),
        n_bound_records=len(informative_bounds),
        n_bound_contradictions=sum(r["common_log_b_outside_bound"] is True for r in observations),
        n_censored_bound_contradictions=sum(r["horizon_censored"] and r["common_log_b_outside_bound"] is True for r in observations),
        n_calibration_cells=len(cells), n_calibration_seeds=len(per_seed),
        planned_seed_ids=sorted({r["seed"] for r in records}, key=str),
        calibration_seed_ids=sorted(per_seed, key=str),
        calibration_cells=cell_rows, per_seed_log_b=[dict(seed=s, log_b=v) for s, v in per_seed.items()],
        observations=observations,
        common_bound_intersection=dict(lower=bound_lower, upper=bound_upper, nonempty=bound_lower <= bound_upper,
            scope="intersection of supplied horizon bounds under one exact common constant; descriptive, no acceptance rule"),
        weighting="equal observations within seed-control-budget, then equal budgets within control, equal controls within seed, equal seeds",
        calibration_scope="observed uncensored horizons only; censored records enter bounds and counts, not point fitting")


def leave_one_seed_out(records, curves: Mapping, *, kappa=2., scales=None) -> dict:
    """Predict every seed using one constant fitted without that seed's horizons."""
    records = list(records)
    kappa = _positive(kappa, "kappa")
    seeds = sorted({r["seed"] for r in records}, key=str)
    folds, predictions = [], []
    for seed in seeds:
        training = [r for r in records if r["seed"] != seed]
        fit = fit_common_log_b(training, curves, kappa=kappa)
        folds.append(dict(held_out_seed=seed, calibration=fit))
        for index, record in enumerate(records):
            if record["seed"] != seed:
                continue
            curve, budget = _record_curve(record, curves)
            if fit["log_b"] is None:
                predicted = dict(status="no_uncensored_calibration", reason="no other seed has an uncensored calibration horizon",
                                 horizon=None, log_target=None)
            else:
                predicted = predicted_horizon(fit["log_b"], budget, curve, kappa=kappa,
                    scale=(scales or {}).get(record["curve_id"]))
            predictions.append(dict(record_index=index, seed=seed, held_out_seed=seed, control_id=record["control_id"], budget=budget,
                curve_id=record["curve_id"], observed_horizon=record.get("horizon"),
                observed_horizon_censored=_censored(record),
                predicted_horizon=predicted["horizon"], prediction_status=predicted["status"],
                prediction_reason=predicted["reason"], log_target=predicted["log_target"],
                calibration_log_b=fit["log_b"], common_log_b=fit["log_b"], calibration_seed_ids=fit["calibration_seed_ids"],
                n_calibration_records=fit["n_point_records"], n_calibration_seeds=fit["n_calibration_seeds"],
                n_calibration_censored_records=fit["n_censored_records"],
                prediction_diagnostics=predicted))
    return dict(kappa=kappa, folds=folds, predictions=predictions,
        full_data_calibration=fit_common_log_b(records, curves, kappa=kappa),
        scope="whole-seed leave-one-out; held-out spectra condition predictions, held-out horizons never calibrate b; full-data fit is descriptive")
