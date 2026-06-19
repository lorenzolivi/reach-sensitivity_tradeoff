"""Aligned measured-quantity utilities (pure NumPy, no torch).

Scope is deliberately limited to objects the manuscript actually uses for a
trained multi-gate RNN under SGD-like (AdamW) optimization:

  - gelr_effective_rates:  the generalized effective learning rate mu = Lambda * Gamma
                           (gate transport x AdamW per-neuron rate) -- the object
                           whose stationary tail exponent is beta.
  - fisher_information_kl / fit_gamma: measured Fisher information of the spectral
                           law w.r.t. beta and the gamma fit.

Removed (not part of the theory; pruned): reservoir memory capacity and the
autocorrelation reach proxy. The manuscript's reach is the learnability horizon
R_N, measured on a TRAINED network (see core/learnability.py and
experimental_validation_plan.md), not a reservoir/dynamical proxy.
"""

from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------- #
# Fisher: measured I-hat(beta) from the KL between adjacent measured spectra.
# --------------------------------------------------------------------------- #
def _log_tau_hist(tau: np.ndarray, edges: np.ndarray) -> np.ndarray:
    counts, _ = np.histogram(np.log(tau), bins=edges)
    p = counts.astype(float)
    p += 1e-9  # Laplace smoothing so KL is finite
    p /= p.sum()
    return p


def math_min(a: float, b: float) -> float:
    return a if a < b else b


def math_max(a: float, b: float) -> float:
    return a if a > b else b


def fisher_information_kl(
    tau_a: np.ndarray,
    tau_b: np.ndarray,
    beta_a: float,
    beta_b: float,
    n_bins: int = 40,
) -> float:
    """Measured Fisher information of the spectral law w.r.t. beta.

    Symmetric-KL estimator I(beta) ~ 2 * KL_sym / (delta beta)^2 on the empirical
    log-tau histograms of two adjacent measured spectra. Unlike a pure-Pareto fit
    (which forces gamma=2 via I=1/beta^2), this reads the Fisher of the actual
    measured distribution, so the fitted gamma can exceed 2.
    """
    tau_a = np.asarray(tau_a, dtype=float)
    tau_b = np.asarray(tau_b, dtype=float)
    tau_a = tau_a[tau_a > 0]
    tau_b = tau_b[tau_b > 0]
    if tau_a.size < 2 or tau_b.size < 2:
        raise ValueError("need at least two positive samples per spectrum")
    d_beta = beta_b - beta_a
    if abs(d_beta) < 1e-12:
        raise ValueError("beta_a and beta_b must differ")
    lo = math_min(np.log(tau_a).min(), np.log(tau_b).min())
    hi = math_max(np.log(tau_a).max(), np.log(tau_b).max())
    edges = np.linspace(lo, hi, n_bins + 1)
    p = _log_tau_hist(tau_a, edges)
    q = _log_tau_hist(tau_b, edges)
    kl_pq = float(np.sum(p * np.log(p / q)))
    kl_qp = float(np.sum(q * np.log(q / p)))
    kl_sym = 0.5 * (kl_pq + kl_qp)
    return 2.0 * kl_sym / (d_beta * d_beta)


def fit_gamma(betas: list[float], fishers: list[float]) -> float:
    """Fit gamma from I(beta) ~ beta^{-gamma}: slope of log I vs log beta is -gamma."""
    lb = np.log(np.asarray(betas, dtype=float))
    li = np.log(np.asarray(fishers, dtype=float))
    A = np.vstack([lb, np.ones_like(lb)]).T
    slope, _ = np.linalg.lstsq(A, li, rcond=None)[0]
    return float(-slope)


# --------------------------------------------------------------------------- #
# GELR: combine gate transport Gamma with the AdamW per-neuron rate Lambda.
# --------------------------------------------------------------------------- #
def gelr_effective_rates(
    gate_time_constants: np.ndarray,
    adamw_rates: np.ndarray,
) -> dict:
    """Generalized effective learning rate spectrum mu = Lambda * Gamma.

    gate_time_constants : tau_q from the trained gates (Gamma transport scale).
    adamw_rates         : per-neuron Lambda_q = lr / (sqrt(v_q) + eps) from the
                          AdamW second moment of each gate parameter.

    Returns tau_q^GELR = tau_q / Lambda_q plus the Lambda range used to check the
    Rayleigh/sandwich boundedness on which tail inheritance rests (Lambda bounded
    => Gamma sets the tail exponent).
    """
    tau = np.asarray(gate_time_constants, dtype=float)
    lam = np.asarray(adamw_rates, dtype=float)
    if tau.shape != lam.shape:
        raise ValueError("gate_time_constants and adamw_rates must align")
    lam = np.clip(lam, 1e-12, None)
    lam_norm = lam / float(np.exp(np.mean(np.log(lam))))
    tau_gelr = tau / lam_norm
    return {
        "tau_gelr": tau_gelr,
        "lambda_min": float(lam.min()),
        "lambda_max": float(lam.max()),
        "lambda_ratio": float(lam.max() / lam.min()),
    }
