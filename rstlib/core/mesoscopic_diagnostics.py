"""Descriptive optimizer-increment diagnostics for the gate actuator.

The empirical symbol and closure root summarize the measured residuals; they
do not identify those residuals with a Levy process.
"""

from __future__ import annotations

import math
import numpy as np


def empirical_residual_symbol(
    beta: float,
    increments: np.ndarray,
    *,
    center: bool = True,
) -> float:
    """Discrete-time log-moment of measured optimizer-induced increments.

    Centering removes the empirical first-order drift before evaluating
    ``log E[exp(-beta Y)]``. This is a diagnostic counterpart of the jump symbol,
    not an identification of the optimizer residual with a Levy process.
    """
    values = np.asarray(increments, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan")
    if center:
        values = values - float(np.mean(values))
    scaled = -float(beta) * values
    shift = float(np.max(scaled))
    return float(shift + math.log(float(np.mean(np.exp(scaled - shift)))))


def empirical_closure_value(
    beta: float,
    increments: np.ndarray,
    *,
    kappa: float,
    eta_g: float,
) -> float:
    """Evaluate the empirical drift-diffusion-residual closure at beta."""
    return float(
        float(eta_g) * float(beta) ** 2
        + empirical_residual_symbol(beta, increments)
        - float(kappa) * float(beta)
    )


def empirical_closure_root(
    increments: np.ndarray,
    *,
    kappa: float,
    eta_g: float,
    beta_max: float = 3.0,
    grid_size: int = 256,
) -> float:
    """Find the first positive root of the empirical closure, if resolved."""
    if kappa <= 0.0 or eta_g < 0.0 or beta_max <= 0.0:
        raise ValueError("kappa and beta_max must be positive; eta_g cannot be negative")
    values = np.asarray(increments, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan")

    def phi(beta: float) -> float:
        return empirical_closure_value(
            beta, values, kappa=float(kappa), eta_g=float(eta_g)
        )

    beta_grid = np.geomspace(1e-8, float(beta_max), max(32, int(grid_size)))
    previous_beta = float(beta_grid[0])
    previous_value = phi(previous_beta)
    bracket = None
    for beta in beta_grid[1:]:
        beta = float(beta)
        value = phi(beta)
        if previous_value < 0.0 <= value:
            bracket = (previous_beta, beta)
            break
        previous_beta, previous_value = beta, value
    if bracket is None:
        return float("nan")

    lo, hi = bracket
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if phi(mid) >= 0.0:
            hi = mid
        else:
            lo = mid
    return float(0.5 * (lo + hi))


def residual_increment_diagnostics(
    increments: np.ndarray,
    *,
    beta_hat: float,
    kappa: float,
    eta_g: float,
    beta_max: float = 3.0,
) -> dict:
    """Summarize optimizer residuals and their empirical closure root."""
    values = np.asarray(increments, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {
            "residual_increment_count": 0,
            "residual_increment_mean": float("nan"),
            "residual_increment_std": float("nan"),
            "residual_increment_excess_kurtosis": float("nan"),
            "residual_increment_q99_abs_over_std": float("nan"),
            "residual_symbol_at_beta": float("nan"),
            "empirical_closure_beta": float("nan"),
            "empirical_closure_residual_at_beta": float("nan"),
        }
    mean = float(np.mean(values))
    centered = values - mean
    std = float(np.std(centered, ddof=1)) if values.size >= 2 else 0.0
    if std > 0.0:
        standardized = centered / std
        excess_kurtosis = float(np.mean(standardized**4) - 3.0)
        q99_ratio = float(np.quantile(np.abs(centered), 0.99) / std)
    else:
        excess_kurtosis = 0.0
        q99_ratio = 0.0
    return {
        "residual_increment_count": int(values.size),
        "residual_increment_mean": mean,
        "residual_increment_std": std,
        "residual_increment_excess_kurtosis": excess_kurtosis,
        "residual_increment_q99_abs_over_std": q99_ratio,
        "residual_symbol_at_beta": empirical_residual_symbol(
            float(beta_hat), values
        ),
        "empirical_closure_beta": empirical_closure_root(
            values,
            kappa=float(kappa),
            eta_g=float(eta_g),
            beta_max=float(beta_max),
        ),
        "empirical_closure_residual_at_beta": empirical_closure_value(
            float(beta_hat), values, kappa=float(kappa), eta_g=float(eta_g)
        ),
    }
