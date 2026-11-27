"""Spectral measurements used by the current trained-network experiments.

Transport time scales come from realized gate trajectories. The empirical
log-time-scale variance is kept separate from the canonical fitted family's
finite-window Fisher information. Sampling uncertainty is assessed across
network seeds by the experiment's analysis.

Reach uses the frozen-readout instrument in ``rstlib/core/rnn_reach.py``;
its sample-budget relation is measured by the navigation scaling stage.
"""

from __future__ import annotations

import math
import numpy as np


def empirical_ks_distance(first: np.ndarray, second: np.ndarray) -> float:
    """Descriptive two-sample KS distance without an iid p-value."""
    a = np.asarray(first, dtype=float)
    b = np.asarray(second, dtype=float)
    a = np.sort(a[np.isfinite(a) & (a > 0.0)])
    b = np.sort(b[np.isfinite(b) & (b > 0.0)])
    if a.size < 2 or b.size < 2:
        return float("nan")
    support = np.sort(np.concatenate([a, b]))
    cdf_a = np.searchsorted(a, support, side="right") / a.size
    cdf_b = np.searchsorted(b, support, side="right") / b.size
    return float(np.max(np.abs(cdf_a - cdf_b)))


def transport_time_constants(gates: np.ndarray, axis: int | tuple[int, ...] = (0, 1)) -> np.ndarray:
    """Estimate asymptotic DiagGate transport time scales from gate trajectories.

    For the paper's update

    ``h_t = (1-s_t) h_{t-1} + s_t tanh(...)``,

    the zeroth-order retention factor is ``chi_t = 1-s_t``.  Quasi-stationarity
    gives the per-unit decay rate

    ``bar_mu_q = -E[log chi_{t,q}]``

    and the corresponding time scale ``tau_q = 1 / bar_mu_q``.  Bounded AdamW
    amplitudes and perturbative first-order corrections do not change this
    leading exponential rate.
    """
    values = np.asarray(gates, dtype=float)
    if values.ndim < 2:
        raise ValueError("gates must include sample/time and unit dimensions")
    if np.any(~np.isfinite(values)):
        raise ValueError("gates must be finite")
    eps = np.finfo(float).eps
    values = np.clip(values, eps, 1.0 - eps)
    decay_rate = -np.mean(np.log1p(-values), axis=axis)
    if np.any(~np.isfinite(decay_rate)) or np.any(decay_rate <= 0.0):
        raise ValueError("gate trajectories must have positive decay rates")
    return 1.0 / decay_rate


def spectral_fisher_varlog(tau: np.ndarray, tau_min: float) -> float:
    """Canonical-tail estimate of the beta-channel Fisher information.

    The stationary spectral law is (truncated) Pareto, p(tau) ~ tau^{-1-beta}, i.e.
    an exponential family in y = log(tau/tau_min) with natural parameter -beta. For
    an exponential family the Fisher information of the natural parameter is the
    variance of the sufficient statistic, so

        I(beta) = Var_p(y),   y = log(tau/tau_min),

    estimated here as the empirical-law variance (divisor n, not n-1) of
    log(tau/tau_min). This is a plug-in estimate, not an unbiased IID variance
    estimator; correlated spectra require independent-seed uncertainty.
    For a general measured center law, the same expression is exactly the Fisher
    information of the explicitly declared exponential-tilt section

        d rho_delta(tau) proportional to exp(-delta log tau) d rho_0(tau).

    It is not, without further assumptions, the Fisher information of an arbitrary
    physical control-space route. Paired local KL responses estimate that separate
    route-specific object.
    Unlike a KL/(d beta)^2 estimate, this has no small-d-beta blow-up and is stable
    on modest spectra. Only for the canonical truncated-Pareto section does it
    saturate at c^2/12 as beta -> 0 (c = log(tau_max/tau_min)). A general center
    law on the same support can have variance up to c^2/4. The unbounded
    beta^{-2} law is the infinite-support Pareto result.

    This function does not certify sampling validity or undo support clipping.
    Callers apply the baseline beta-floor and support gates. An atom created by
    clipping tau at a support boundary changes the measured law; it is distinct
    from a beta fit pinned at its numerical floor.
    """
    t = np.asarray(tau, dtype=float)
    if not np.isfinite(tau_min) or tau_min <= 0.0:
        raise ValueError("tau_min must be finite and positive")
    if t.size < 2 or np.any(~np.isfinite(t)) or np.any(t <= 0.0):
        raise ValueError("need at least two finite positive tau samples; no silent deletion")
    # Log differences avoid overflow/underflow in the ratio itself.
    y = np.log(t) - math.log(float(tau_min))
    return float(np.var(y))


def truncated_pareto_fisher(beta: float, tau_min: float, tau_max: float) -> float:
    """Closed-form Fisher information I(beta)=Var(y) of the truncated-Pareto spectral
    law on tau in [tau_min, tau_max] (y = log(tau/tau_min) on [0, c]):

        I(beta) = 1/beta^2 - c^2 e^{-beta c} / (1 - e^{-beta c})^2,   c = log(tau_max/tau_min).

    This is the theoretical curve the empirical Var(log tau) should track. It -> 1/beta^2
    (the beta^{-gamma} divergence, gamma=2) for beta c >> 1, and saturates at c^2/12 as
    beta -> 0 (the finite-tau_max truncation cuts off the divergence)."""
    if not all(np.isfinite(v) for v in (beta, tau_min, tau_max)):
        raise ValueError("beta and support must be finite")
    if beta < 0.0 or not 0.0 < tau_min < tau_max:
        raise ValueError("require beta >= 0 and 0 < tau_min < tau_max")
    c = math.log(float(tau_max)) - math.log(float(tau_min))
    x = float(beta) * c
    if x <= 0.1:
        # Bernoulli series for 1/x^2 - exp(-x)/(1-exp(-x))^2.
        # Direct subtraction loses all significant digits near the uniform law.
        x2 = x * x
        return c * c * (1.0 / 12.0 + x2 * (-1.0 / 240.0 + x2 * (
            1.0 / 6048.0 + x2 * (-1.0 / 172800.0 + x2 / 5322240.0))))
    if x > 700.0:
        return (1.0 / float(beta)) ** 2
    e = math.exp(-x)
    return c * c * (1.0 / x**2 - e / math.expm1(-x)**2)


def truncated_pareto_information_ratio(beta: float, tau_min: float, tau_max: float) -> float:
    """Ratio of finite-support Fisher information to the untruncated ``1/beta^2``.

    The controlling dimensionless variable is ``x = beta log(tau_max/tau_min)``.
    A ratio near one indicates negligible truncation; it tends to zero when the
    broadening edge is observed on fixed finite support.
    """
    if beta <= 0.0:
        raise ValueError("beta must be positive")
    return float(truncated_pareto_fisher(beta, tau_min, tau_max) * beta * beta)
