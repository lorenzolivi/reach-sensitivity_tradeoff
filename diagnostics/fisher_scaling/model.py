"""Numerical consistency checks for the tail-induced Fisher bracket.

The manuscript derives, for a tail envelope with prefactor ``beta**a``,

    J_a(beta) = C0 * beta**(a - 3)
                * integral_{beta M}^infinity (u - a)**2 exp(-u) du,

and hence the broadening-edge exponent ``gamma = 3 - a``.  This module
evaluates the improper integral numerically and estimates the exponent from a
log-log regression.  For ``a < 1``, ``J_a`` is a tail-envelope score moment,
not the Fisher information of a standalone normalized probability density.
Consequently, this diagnostic checks the appendix calculation; it does not
identify the exponent of the full stationary log-rate family.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np


def _trapezoid(y: np.ndarray, x: np.ndarray) -> float:
    """Version-independent composite trapezoidal rule."""
    return float(np.sum(0.5 * (y[:-1] + y[1:]) * np.diff(x)))


def tail_score_second_moment(
    beta: float,
    a: float,
    *,
    cutoff: float = 1.0,
    prefactor: float = 1.0,
    u_max: float = 50.0,
    num_points: int = 50_001,
) -> float:
    """Numerically evaluate the transformed tail score moment ``J_a(beta)``.

    The integration variable is ``u = -beta*zeta``.  Truncating the upper
    endpoint at ``u_max=50`` leaves an exponentially small omitted tail while
    avoiding numerical work on the original semi-infinite zeta interval.
    """
    if beta <= 0.0:
        raise ValueError("beta must be positive")
    if not 0.0 <= a <= 1.0:
        raise ValueError("a must lie in [0, 1]")
    if cutoff < 0.0:
        raise ValueError("cutoff must be nonnegative")
    if prefactor <= 0.0:
        raise ValueError("prefactor must be positive")
    if num_points < 3:
        raise ValueError("num_points must be at least 3")

    lower = beta * cutoff
    if u_max <= lower:
        raise ValueError("u_max must exceed beta * cutoff")

    u = np.linspace(lower, u_max, num_points, dtype=float)
    integrand = (u - a) ** 2 * np.exp(-u)
    integral = _trapezoid(integrand, u)
    return float(prefactor * beta ** (a - 3.0) * integral)


def asymptotic_tail_score_moment(
    beta: float,
    a: float,
    *,
    prefactor: float = 1.0,
) -> float:
    """Leading broadening-edge asymptotic of ``J_a(beta)``."""
    if beta <= 0.0:
        raise ValueError("beta must be positive")
    if not 0.0 <= a <= 1.0:
        raise ValueError("a must lie in [0, 1]")
    if prefactor <= 0.0:
        raise ValueError("prefactor must be positive")
    coefficient = prefactor * (1.0 + (1.0 - a) ** 2)
    return float(coefficient * beta ** (-(3.0 - a)))


def fit_power_law_exponent(
    betas: Iterable[float],
    moments: Iterable[float],
) -> dict[str, float]:
    """Fit ``moment = amplitude * beta**(-gamma)`` in log-log coordinates."""
    beta_array = np.asarray(list(betas), dtype=float)
    moment_array = np.asarray(list(moments), dtype=float)
    if beta_array.shape != moment_array.shape or beta_array.size < 3:
        raise ValueError("Need at least three paired beta and moment values")
    if np.any(beta_array <= 0.0) or np.any(moment_array <= 0.0):
        raise ValueError("Power-law fits require strictly positive values")

    x = np.log(beta_array)
    y = np.log(moment_array)
    slope, intercept = np.polyfit(x, y, 1)
    fitted = slope * x + intercept
    residual_sum = float(np.sum((y - fitted) ** 2))
    total_sum = float(np.sum((y - np.mean(y)) ** 2))
    r_squared = 1.0 if total_sum == 0.0 else 1.0 - residual_sum / total_sum
    return {
        "gamma_hat": float(-slope),
        "amplitude_hat": float(np.exp(intercept)),
        "r_squared": float(r_squared),
    }


def evaluate_fisher_scaling_bracket(
    *,
    a_values: Iterable[float] = (0.0, 0.25, 0.5, 0.75, 1.0),
    beta_min: float = 1.0e-4,
    beta_max: float = 2.0e-1,
    fit_beta_max: float = 1.0e-2,
    num_beta: int = 60,
    cutoff: float = 1.0,
    prefactor: float = 1.0,
    u_max: float = 50.0,
    coarse_points: int = 5_001,
    fine_points: int = 50_001,
    gamma_tolerance: float = 1.0e-2,
) -> dict[str, object]:
    """Evaluate curves, fitted exponents, and numerical-convergence checks."""
    a_values = tuple(float(a) for a in a_values)
    if not a_values:
        raise ValueError("At least one a value is required")
    if beta_min <= 0.0 or beta_max <= beta_min:
        raise ValueError("Require 0 < beta_min < beta_max")
    if not beta_min < fit_beta_max <= beta_max:
        raise ValueError("fit_beta_max must lie in (beta_min, beta_max]")
    if num_beta < 3:
        raise ValueError("num_beta must be at least 3")
    if coarse_points >= fine_points:
        raise ValueError("coarse_points must be smaller than fine_points")
    if gamma_tolerance < 0.0:
        raise ValueError("gamma_tolerance must be nonnegative")

    betas = np.geomspace(beta_min, beta_max, num_beta)
    fit_mask = betas <= fit_beta_max
    if int(np.sum(fit_mask)) < 3:
        raise ValueError("The asymptotic fit window must contain at least 3 points")

    curve_rows: list[dict[str, float]] = []
    fit_rows: list[dict[str, float | bool]] = []
    max_grid_relative_error = 0.0

    for a in a_values:
        if not 0.0 <= a <= 1.0:
            raise ValueError("Every a value must lie in [0, 1]")
        fine = np.asarray([
            tail_score_second_moment(
                beta,
                a,
                cutoff=cutoff,
                prefactor=prefactor,
                u_max=u_max,
                num_points=fine_points,
            )
            for beta in betas
        ])
        coarse = np.asarray([
            tail_score_second_moment(
                beta,
                a,
                cutoff=cutoff,
                prefactor=prefactor,
                u_max=u_max,
                num_points=coarse_points,
            )
            for beta in betas
        ])
        relative_grid_error = np.abs(coarse - fine) / fine
        curve_grid_error = float(np.max(relative_grid_error))
        max_grid_relative_error = max(max_grid_relative_error, curve_grid_error)

        fitted = fit_power_law_exponent(betas[fit_mask], fine[fit_mask])
        expected_gamma = 3.0 - a
        gamma_hat = fitted["gamma_hat"]
        fit_rows.append({
            "a": a,
            "expected_gamma": expected_gamma,
            "gamma_hat": gamma_hat,
            "absolute_error": abs(gamma_hat - expected_gamma),
            "r_squared": fitted["r_squared"],
            "amplitude_hat": fitted["amplitude_hat"],
            "max_grid_relative_error": curve_grid_error,
            "inside_bracket_with_tolerance": bool(
                2.0 - gamma_tolerance <= gamma_hat <= 3.0 + gamma_tolerance
            ),
        })

        for beta, numeric, grid_error in zip(betas, fine, relative_grid_error):
            asymptotic = asymptotic_tail_score_moment(
                beta, a, prefactor=prefactor
            )
            curve_rows.append({
                "a": a,
                "beta": float(beta),
                "score_moment": float(numeric),
                "asymptotic_moment": asymptotic,
                "numeric_to_asymptotic": float(numeric / asymptotic),
                "coarse_fine_relative_error": float(grid_error),
            })

    # The normalized canonical family is an actual probability density.  Its
    # Fisher information is exactly beta^-2 and corresponds to a=1, M=0.
    canonical_numeric = np.asarray([
        tail_score_second_moment(
            beta,
            1.0,
            cutoff=0.0,
            prefactor=1.0,
            u_max=u_max,
            num_points=fine_points,
        )
        for beta in betas
    ])
    canonical_exact = betas ** -2.0
    canonical_max_relative_error = float(
        np.max(np.abs(canonical_numeric - canonical_exact) / canonical_exact)
    )

    max_gamma_absolute_error = max(float(row["absolute_error"]) for row in fit_rows)
    min_r_squared = min(float(row["r_squared"]) for row in fit_rows)
    return {
        "config": {
            "a_values": list(a_values),
            "beta_min": beta_min,
            "beta_max": beta_max,
            "fit_beta_max": fit_beta_max,
            "num_beta": num_beta,
            "cutoff": cutoff,
            "prefactor": prefactor,
            "u_max": u_max,
            "coarse_points": coarse_points,
            "fine_points": fine_points,
            "gamma_tolerance": gamma_tolerance,
        },
        "curve_rows": curve_rows,
        "fit_rows": fit_rows,
        "summary": {
            "all_estimates_inside_bracket_with_tolerance": all(
                bool(row["inside_bracket_with_tolerance"]) for row in fit_rows
            ),
            "max_gamma_absolute_error": max_gamma_absolute_error,
            "min_r_squared": min_r_squared,
            "max_grid_relative_error": max_grid_relative_error,
            "canonical_max_relative_error": canonical_max_relative_error,
            "scope": (
                "Numerical consistency check of the canonical density and "
                "tail-envelope interpolation; not an estimate for the actual "
                "stationary log-rate family."
            ),
        },
    }
