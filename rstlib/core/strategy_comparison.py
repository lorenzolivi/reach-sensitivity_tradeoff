"""Fixed-window law distances, selection rules and seed-level intervals.

The acquisition-and-maintenance campaign shares these numerical helpers with
its artifact-only analysis. All uncertainty resampling uses network seeds.
"""

from __future__ import annotations

from typing import Mapping, Sequence
import numpy as np

EXACT_LAW_ESTIMATOR = "exact_fixed_support_truncated_pareto"


def truncated_pareto_symmetric_kl(
    beta_a: float,
    beta_b: float,
    tau_min: float,
    tau_max: float,
) -> float:
    """Exact symmetric KL between fixed-support truncated Pareto laws."""
    a = float(beta_a)
    b = float(beta_b)
    lower = float(tau_min)
    upper = float(tau_max)
    if a <= 0.0 or b <= 0.0:
        raise ValueError("beta values must be positive")
    if lower <= 0.0 or upper <= lower:
        raise ValueError("tau support must satisfy 0 < tau_min < tau_max")
    width = float(np.log(upper / lower))

    def mean_log_offset(beta: float) -> float:
        x = beta * width
        if abs(x) < 1.0e-4:
            return width * (
                0.5 - x / 12.0 + x**3 / 720.0 - x**5 / 30_240.0
            )
        return 1.0 / beta - width / float(np.expm1(x))

    value = 0.5 * (b - a) * (mean_log_offset(a) - mean_log_offset(b))
    return float(max(0.0, value))


def assert_matching_estimator_class(
    estimator_a: str, estimator_b: str, *, context: str
) -> None:
    """Reject KL comparisons between statistically different law estimators."""
    left = str(estimator_a).strip()
    right = str(estimator_b).strip()
    if not left or not right:
        raise ValueError(f"{context}: KL estimator classes must be declared")
    if left != right:
        raise ValueError(
            f"{context}: KL estimator-class mismatch ({left!r} versus {right!r})"
        )


def matched_truncated_pareto_symmetric_kl(
    beta_a: float,
    beta_b: float,
    tau_min: float,
    tau_max: float,
    *,
    estimator_a: str,
    estimator_b: str,
    context: str,
) -> float:
    """Compute fitted-law KL only after enforcing estimator-class identity."""
    assert_matching_estimator_class(
        estimator_a, estimator_b, context=context
    )
    return truncated_pareto_symmetric_kl(beta_a, beta_b, tau_min, tau_max)


def equal_kl_beta_target(
    beta: float,
    target_kl: float,
    tau_min: float,
    tau_max: float,
    *,
    upper_beta: float,
    iterations: int = 80,
) -> float:
    """Move toward larger beta by a registered symmetric-KL distance.

    The increasing-beta direction is common to both prescriptions and points
    away from the broadening edge.  Matching the displacement in law space,
    rather than in beta or control coordinates, gives both strategies the same
    distributional recovery demand.
    """
    origin = float(beta)
    distance = float(target_kl)
    upper = float(upper_beta)
    if not 0.0 < origin < upper:
        raise ValueError("beta must lie strictly below upper_beta")
    if not np.isfinite(distance) or distance <= 0.0:
        raise ValueError("target_kl must be finite and positive")
    attainable = matched_truncated_pareto_symmetric_kl(
        origin,
        upper,
        tau_min,
        tau_max,
        estimator_a=EXACT_LAW_ESTIMATOR,
        estimator_b=EXACT_LAW_ESTIMATOR,
        context="equal-KL command attainability",
    )
    if attainable < distance:
        raise ValueError("equal-KL displacement is not attainable below upper_beta")
    lo = origin
    hi = upper
    for _ in range(int(iterations)):
        mid = 0.5 * (lo + hi)
        value = matched_truncated_pareto_symmetric_kl(
            origin,
            mid,
            tau_min,
            tau_max,
            estimator_a=EXACT_LAW_ESTIMATOR,
            estimator_b=EXACT_LAW_ESTIMATOR,
            context="equal-KL command bisection",
        )
        if value < distance:
            lo = mid
        else:
            hi = mid
    return float(0.5 * (lo + hi))


def select_strategies(candidates: Sequence[Mapping], config: Mapping) -> dict:
    """Select Fisher-only and RSB prescriptions from the same feasible set.

    Candidate rows must contain ``control_index``, ``beta``, ``reach``,
    ``fisher_information``, ``task_score_selection``, ``steerability_lcb``,
    and ``instrument_valid``.  The task threshold is applied before either
    strategy is allowed to select.  A smoke profile may request a diagnostic
    RSB fallback; that choice is visibly uncertified and can never support the
    confirmatory verdict.
    """
    task_min = float(config["task_min_score"])
    fisher_cap = float(config["fisher_information_cap"])
    steer_floor = float(config["steerability_floor"])
    upper_margin = float(config["upper_beta_margin"])
    allow_fallback = bool(config.get("allow_diagnostic_selection", False))

    annotated: list[dict] = []
    for raw in candidates:
        row = dict(raw)
        beta = float(row.get("beta", float("nan")))
        task = float(row.get("task_score_selection", float("nan")))
        common_reasons: list[str] = []
        if not bool(row.get("instrument_valid", False)):
            common_reasons.append("instrument_invalid")
        if not np.isfinite(beta) or not 0.0 < beta < 1.0:
            common_reasons.append("beta_outside_rsb_side")
        if not np.isfinite(task) or task < task_min:
            common_reasons.append("task_requirement_not_met")
        row["common_feasible"] = not common_reasons
        row["common_exclusion_reasons"] = ";".join(common_reasons)

        rsb_reasons = list(common_reasons)
        fisher = float(row.get("fisher_information", float("nan")))
        gain_lcb = float(row.get("steerability_lcb", float("nan")))
        if not np.isfinite(fisher) or fisher > fisher_cap:
            rsb_reasons.append("fisher_cap_failed")
        if not np.isfinite(gain_lcb) or gain_lcb < steer_floor:
            rsb_reasons.append("steerability_floor_failed")
        if not np.isfinite(beta) or beta > 1.0 - upper_margin:
            rsb_reasons.append("upper_boundary_margin_failed")
        row["rsb_feasible"] = not rsb_reasons
        row["rsb_exclusion_reasons"] = ";".join(rsb_reasons)
        annotated.append(row)

    common = [row for row in annotated if row["common_feasible"]]
    if not common:
        return {
            "status": "no_common_task_feasible_operating_point",
            "selection_certified": False,
            "fisher": None,
            "rsb": None,
            "candidates": annotated,
        }

    # The stable index tie-break makes the finite-system comparator completely
    # deterministic when estimates happen to coincide.
    fisher_choice = max(
        common,
        key=lambda row: (
            float(row["fisher_information"]),
            -float(row["beta"]),
            -int(row["control_index"]),
        ),
    )
    rsb_pool = [row for row in annotated if row["rsb_feasible"]]
    certified = bool(rsb_pool)
    if not rsb_pool and allow_fallback:
        # Diagnostic fallback keeps smoke runs executable without pretending a
        # failed margin is an RSB-certified operating point.
        rsb_pool = [
            row for row in common
            if np.isfinite(float(row.get("fisher_information", float("nan"))))
            and float(row["fisher_information"]) <= fisher_cap
            and float(row["beta"]) <= 1.0 - upper_margin
        ]
    if not rsb_pool:
        return {
            "status": "no_rsb_feasible_operating_point",
            "selection_certified": False,
            "fisher": fisher_choice,
            "rsb": None,
            "candidates": annotated,
        }

    rsb_choice = max(
        rsb_pool,
        key=lambda row: (
            float(row["reach"]),
            float(row.get("fisher_stability", 0.0)),
            -int(row["control_index"]),
        ),
    )
    return {
        "status": "ready" if certified else "diagnostic_rsb_fallback",
        "selection_certified": certified,
        "fisher": fisher_choice,
        "rsb": rsb_choice,
        "candidates": annotated,
    }


def _bootstrap_mean_bounds(
    values: Sequence[float], confidence: float, bootstrap: int, seed: int
) -> tuple[tuple[float, float], float] | None:
    xs = np.asarray(values, dtype=float)
    xs = xs[np.isfinite(xs)]
    if xs.size < 2:
        return None
    rng = np.random.default_rng(seed)
    draws = np.empty(int(bootstrap), dtype=float)
    for index in range(draws.size):
        draws[index] = float(np.mean(rng.choice(xs, size=xs.size, replace=True)))
    alpha = 1.0 - float(confidence)
    return (
        (
            float(np.quantile(draws, alpha / 2.0)),
            float(np.quantile(draws, 1.0 - alpha / 2.0)),
        ),
        float(np.quantile(draws, alpha)),
    )
