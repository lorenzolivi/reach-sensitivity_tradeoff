"""Measurement-first RNN contracts and prediction helpers (NumPy only)."""

from __future__ import annotations

import math
import numpy as np

from rstlib.core.measurement import truncated_pareto_fisher
from rstlib.core.strategy_comparison import equal_kl_beta_target, truncated_pareto_symmetric_kl

CONTRACT = "adaptive_learner_seed_relative_response_campaign"
FAILURE_CONTRACT = "numerical_failures_retained_before_acquisition_inference"


def probability_interval(successes, unresolved, planned, confidence):
    """Exact binomial limits enveloping both assignments of unresolved labels."""
    if not 0 <= successes <= successes+unresolved <= planned or planned < 1:
        raise ValueError("invalid planned event counts")
    alpha = (1-confidence)/2
    def cdf(k, p):
        return sum(math.comb(planned, j)*p**j*(1-p)**(planned-j) for j in range(k+1))
    lower, upper = 0.0, 1.0
    if successes:
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = (lo+hi)/2
            if 1-cdf(successes-1, mid) < alpha:
                lo = mid
            else:
                hi = mid
        lower = (lo+hi)/2
    count = successes+unresolved
    if count < planned:
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = (lo+hi)/2
            if cdf(count, mid) > alpha:
                lo = mid
            else:
                hi = mid
        upper = (lo+hi)/2
    return [lower, upper]


def command_target(origin, cfg):
    """A fixed numeric command conditional on one pre-command observation."""
    if not np.isfinite(origin) or origin <= cfg["beta_resolution_floor"]:
        return None
    try:
        return equal_kl_beta_target(origin, cfg["command_kl"], cfg["tau_min"],
                                    cfg["tau_max"], upper_beta=cfg["command_beta_max"])
    except ValueError:
        return None


def action(beta, target, log_eta, spent, cfg, enabled=True):
    """Common P controller with registered negative route sign, not fitted gain."""
    if not enabled or not np.isfinite([beta, target]).all() or min(beta, target) <= 0:
        return 0.0
    if truncated_pareto_symmetric_kl(beta, target, cfg["tau_min"], cfg["tau_max"]) <= cfg["epsilon_kl"]:
        return 0.0
    limit = min(cfg["max_log_step"], math.sqrt(max(0.0, cfg["energy_budget"] - spent)))
    proposed = cfg["feedback_gain"] * math.log(beta / target)
    updated = np.clip(log_eta + np.clip(proposed, -limit, limit),
                      math.log(cfg["eta_min"]), math.log(cfg["eta_max"]))
    return float(updated - log_eta)


def response_records(rows, amplitude, cfg):
    """Paired +/- and no-kick laws. Time points are not independent seeds."""
    groups = {}
    for row in rows:
        key = (row["control_index"], row["seed"], row["elapsed_updates"])
        group = groups.setdefault(key, {})
        if row["direction"] in group:
            raise ValueError("duplicate response branch")
        group[row["direction"]] = row
    result = []
    for (index, seed, elapsed), group in sorted(groups.items()):
        valid = set(group) == {-1, 0, 1} and all(r["valid"] for r in group.values())
        base = dict(control_index=index, seed=seed, elapsed_updates=elapsed, valid=bool(valid))
        if valid:
            minus, center, plus = [group[d]["beta_hat"] for d in (-1, 0, 1)]
            gain = (plus - minus) / (2 * amplitude)
            information = truncated_pareto_fisher(center, cfg["tau_min"], cfg["tau_max"])
            base.update(gain=gain, center_beta=center,
                        drift=center - group[0]["origin_beta"],
                        signed_asymmetry=plus + minus - 2 * center,
                        measured_motion=float(np.mean([
                            truncated_pareto_symmetric_kl(b, center, cfg["tau_min"], cfg["tau_max"])
                            for b in (minus, plus)])),
                        fitted_pullback=information * gain**2,
                        scope="finite-time fitted-law channel; not a stationary full-gradient estimate")
        else:
            base.update(gain=None, drift=None, measured_motion=None, fitted_pullback=None)
        result.append(base)
    return result


def relaxation_fit(times, gains):
    """Descriptive single-pole fit; never forces an asymptote or gates execution."""
    t, y = np.asarray(times, float), np.asarray(gains, float)
    if len(t) < 4 or not np.isfinite(y).all() or not np.isfinite(t).all() or np.any(t <= 0):
        return {"status": "unresolved", "reason": "incomplete_response_curve"}
    taus = np.geomspace(t.min() / 20, t.max() * 20, 200)
    basis = -np.expm1(-t[None, :] / taus[:, None])
    coefficients = (basis @ y) / np.sum(basis**2, axis=1)
    residuals = np.mean((coefficients[:, None] * basis - y)**2, axis=1)
    i = int(np.argmin(residuals))
    error = float(np.sqrt(residuals[i]) / max(np.sqrt(np.mean(y*y)), 1e-12))
    resolved = 0 < i < len(taus)-1 and coefficients[i] < 0 and t.max() >= 3*taus[i] and error <= 0.25
    return {"status": "model_resolved" if resolved else "unresolved",
            "tau_fit_diagnostic": float(taus[i]), "gain_fit_diagnostic": float(coefficients[i]),
            "relative_rmse": error,
            "relaxation_time": float(taus[i]) if resolved else None,
            "stationary_gain": float(coefficients[i]) if resolved else None,
            "scope": "conditional single-pole approximation; unresolved is not evidence of slow relaxation"}


def predict_outward(origin, target, eta, times, gains, drift, cfg, enabled=True):
    """Finite-window linear-response prediction, frozen before command outcomes.

    Superpose measured step responses; do not extrapolate beyond their horizon.
    Large cumulative actions explicitly test, rather than assume, local validity.
    """
    if target is None or not np.isfinite([origin, *gains, *drift]).all():
        return []
    t = np.asarray([0, *times], float)
    g, d = np.asarray([0, *gains], float), np.asarray([0, *drift], float)
    actions, result, beta, z, spent = [], [], origin, math.log(eta), 0.0
    for block in range(1, cfg["blocks_per_phase"] + 1):
        elapsed = block * cfg["command_block_steps"]
        if elapsed > t[-1]:
            break
        a = action(beta, target, z, spent, cfg, enabled)
        actions.append(a)
        z += a
        spent += a*a
        ages = (block - np.arange(block)) * cfg["command_block_steps"]
        beta = float(origin + np.interp(elapsed, t, d) + np.dot(actions, np.interp(ages, t, g)))
        if not cfg["beta_resolution_floor"] < beta < cfg["beta_fit_upper"]:
            break
        loss = truncated_pareto_symmetric_kl(beta, target, cfg["tau_min"], cfg["tau_max"])
        result.append(dict(block=block, beta=beta, symmetric_kl=loss, action=a,
                           cumulative_displacement=z-math.log(eta)))
    return result


def horizon_bounds(lags, scores, threshold):
    """Operational contiguous lag horizon with explicit floor/ceiling censoring."""
    if len(lags) != len(scores) or not np.isfinite(scores).all():
        return {"status": "unresolved", "lower": None, "upper": None, "horizon": None}
    good = np.asarray(scores) >= threshold
    failures = np.flatnonzero(~good)
    if not len(failures):
        return {"status": "right_censored", "lower": lags[-1], "upper": None, "horizon": None}
    i = int(failures[0])
    return {"status": "left_censored" if i == 0 else "interval",
            "lower": 0 if i == 0 else lags[i-1], "upper": lags[i], "horizon": None,
            "nonmonotone": bool(good[i+1:].any())}


def requirement_outcome(row, requirement):
    """Three-valued event: censoring does not become infeasibility."""
    if not row.get("valid", False):
        return None
    if (not np.isfinite([row.get("task_score", float("nan")), row.get("fitted_fisher_information", float("nan"))]).all()
            or row["fitted_fisher_information"] <= 0):
        return None
    if (row["task_score"] < requirement["minimum_task_score"]
            or 1/row["fitted_fisher_information"] < requirement["minimum_stability"]):
        return False
    lower, upper = row.get("horizon_lower"), row.get("horizon_upper")
    required = requirement["minimum_horizon"]
    if lower is not None and lower >= required:
        return True
    if upper is not None and np.isfinite(upper) and upper <= required:
        return False
    return None
