"""Operational quantities induced by the reach--sensitivity decoupling.

These functions are dependency-light translations of the manuscript definitions.
They deliberately keep deterministic placement and stochastic maintenance separate.
"""

from __future__ import annotations

import math

import numpy as np


def linearized_placement_effort(delta_beta: float, directional_gain: float) -> float:
    """Restricted first-order effort ``|delta_beta| / |d beta / d u|``.

    With the full Euclidean gradient norm as ``directional_gain`` this is the global
    linearized min-norm effort. With one measured actuator it is the effort in that
    direction and hence an upper bound on the all-direction minimum.
    """
    gain = abs(float(directional_gain))
    if gain == 0.0:
        return float("inf")
    return abs(float(delta_beta)) / gain


def maintenance_tolerance_radius(epsilon_kl: float, fisher_information: float) -> float:
    """Local beta radius associated with a fixed KL tolerance."""
    epsilon_kl = float(epsilon_kl)
    fisher_information = float(fisher_information)
    if epsilon_kl < 0.0:
        raise ValueError("epsilon_kl must be nonnegative")
    if fisher_information <= 0.0:
        raise ValueError("fisher_information must be positive")
    return math.sqrt(2.0 * epsilon_kl / fisher_information)


def maintenance_load(mean_symmetric_kl: float, epsilon_kl: float) -> float:
    """Fraction of a KL tolerance consumed by the measured perturbation response."""
    epsilon_kl = float(epsilon_kl)
    if epsilon_kl <= 0.0:
        raise ValueError("epsilon_kl must be positive")
    return float(mean_symmetric_kl) / epsilon_kl


def covariance_maintenance_load(
    fisher_information: float,
    gradient: np.ndarray,
    covariance: np.ndarray,
    epsilon_kl: float,
) -> float:
    """First-order maintenance load ``I grad^T Sigma grad / (2 epsilon)``."""
    grad = np.asarray(gradient, dtype=float)
    cov = np.asarray(covariance, dtype=float)
    if cov.shape != (grad.size, grad.size):
        raise ValueError("covariance shape must match the gradient dimension")
    if epsilon_kl <= 0.0:
        raise ValueError("epsilon_kl must be positive")
    variance = float(grad @ cov @ grad)
    return float(fisher_information) * variance / (2.0 * float(epsilon_kl))


def loglog_exponent(xs: np.ndarray, ys: np.ndarray) -> float:
    """Slope of ``log y`` against ``log x`` for positive finite observations."""
    x = np.asarray(xs, dtype=float)
    y = np.asarray(ys, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y) & (x > 0.0) & (y > 0.0)
    if int(np.sum(valid)) < 2:
        return float("nan")
    log_x = np.log(x[valid])
    log_y = np.log(y[valid])
    scale = max(1.0, abs(float(np.mean(log_x))))
    if float(np.ptp(log_x)) <= np.finfo(float).eps ** 0.5 * scale:
        return float("nan")
    return float(np.polyfit(log_x, log_y, 1)[0])
