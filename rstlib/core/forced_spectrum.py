"""Constructive gate-spectrum realization utilities.

The smoke implementation uses a truncated Pareto distribution as a finite-width
surrogate for the tempered Pareto target in the validation plan. This has an
explicit quantile function and preserves the intended tail exponent over the
resolved range. Full experiments can replace this with an exact tempered-Pareto
sampler without changing the experiment interface.
"""

from __future__ import annotations

import math
import random

from rstlib.core.math_utils import logit, matched_quantiles


class UnresolvedSpectrumError(ValueError):
    """Valid estimator configuration, but the observed tail is unidentifiable."""


def truncated_pareto_quantile(
    u: float,
    beta: float,
    tau_min: float,
    tau_max: float,
) -> float:
    if not (0.0 < u < 1.0):
        raise ValueError("u must lie in (0, 1)")
    if beta <= 0:
        raise ValueError("beta must be positive")
    if tau_max <= tau_min:
        raise ValueError("tau_max must exceed tau_min")
    cutoff = (tau_min / tau_max) ** beta
    return tau_min / (1.0 - u * (1.0 - cutoff)) ** (1.0 / beta)


def time_constants_for_beta(
    beta: float,
    hidden_size: int,
    tau_min: float,
    tau_max: float,
) -> list[float]:
    return time_constants_from_quantiles(
        beta=beta,
        quantiles=matched_quantiles(hidden_size),
        tau_min=tau_min,
        tau_max=tau_max,
    )


def random_matched_quantiles(hidden_size: int, seed: int) -> list[float]:
    """Sorted random quantiles reused along a beta path.

    Reusing one quantile grid across beta values keeps a path comparable while
    still exposing finite-width estimator variance across seeds/replicas.
    """
    if hidden_size <= 0:
        raise ValueError("hidden_size must be positive")
    rng = random.Random(seed)
    return sorted(rng.random() for _ in range(hidden_size))


def time_constants_from_quantiles(
    beta: float,
    quantiles: list[float],
    tau_min: float,
    tau_max: float,
) -> list[float]:
    return [
        truncated_pareto_quantile(u, beta, tau_min, tau_max)
        for u in quantiles
    ]


def gate_from_tau(tau: float) -> float:
    return 1.0 - math.exp(-1.0 / tau)


def gate_bias_from_tau(tau: float) -> float:
    return logit(gate_from_tau(tau))


def gate_biases_for_beta(
    beta: float,
    hidden_size: int,
    tau_min: float,
    tau_max: float,
) -> tuple[list[float], list[float], list[float]]:
    taus = time_constants_for_beta(beta, hidden_size, tau_min, tau_max)
    gates = [gate_from_tau(tau) for tau in taus]
    biases = [gate_bias_from_tau(tau) for tau in taus]
    return taus, gates, biases


def gate_biases_from_quantiles(
    beta: float,
    quantiles: list[float],
    tau_min: float,
    tau_max: float,
) -> tuple[list[float], list[float], list[float]]:
    taus = time_constants_from_quantiles(beta, quantiles, tau_min, tau_max)
    gates = [gate_from_tau(tau) for tau in taus]
    biases = [gate_bias_from_tau(tau) for tau in taus]
    return taus, gates, biases


def hill_beta_estimator(samples: list[float], tail_fraction: float) -> float:
    """Hill estimator for p(tau) ~ tau^{-1-beta}.

    The usual Hill estimate gives the extreme-value index xi=1/beta for the
    survival tail. We return beta=1/xi.
    """
    if not 0.0 < tail_fraction < 1.0:
        raise ValueError("tail_fraction must lie in (0, 1)")
    xs = sorted((x for x in samples if x > 0), reverse=True)
    k = max(2, int(len(xs) * tail_fraction))
    if k >= len(xs):
        k = len(xs) - 1
    threshold = xs[k]
    hill_xi = sum(math.log(xs[i] / threshold) for i in range(k)) / k
    if hill_xi <= 0:
        return float("inf")
    return 1.0 / hill_xi


def _truncated_exponential_rate_mle(
    samples: list[float],
    tau_min: float,
    tau_max: float,
) -> float:
    """Fit the rate of a truncated exponential in log-time-scale coordinates."""
    if tau_min <= 0 or tau_max <= tau_min:
        raise ValueError("need 0 < tau_min < tau_max")
    xs = [float(x) for x in samples if tau_min <= float(x) <= tau_max]
    if not xs:
        raise ValueError("need samples inside [tau_min, tau_max]")
    c = math.log(tau_max / tau_min)
    z = sum(math.log(x / tau_min) for x in xs) / len(xs)
    if z <= 0:
        return float("inf")
    # For beta -> 0+, the truncated exponential becomes uniform in log tau and
    # the largest admissible mean is c/2.
    if z >= 0.5 * c:
        return 1e-12

    def model_mean(beta: float) -> float:
        x = beta * c
        if x < 1e-5:
            return c * (0.5 - x / 12.0)
        if x > 700:
            return 1.0 / beta
        return 1.0 / beta - c / math.expm1(x)

    lo, hi = 1e-12, 1.0
    while model_mean(hi) > z:
        hi *= 2.0
        if hi > 1e12:
            break
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if model_mean(mid) > z:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def truncated_pareto_beta_mle(
    samples: list[float],
    tau_min: float,
    tau_max: float,
) -> float:
    """MLE when the complete finite spectrum is a truncated Pareto law.

    Hill is appropriate for an effectively unbounded tail. The RNN validation,
    however, realizes a deliberately finite spectrum. In log-coordinates
    y=log(tau/tau_min), the target law is a truncated exponential on [0, c],
    c=log(tau_max/tau_min), with mean

        E[y] = 1/beta - c/(exp(beta c)-1).

    The MLE is the beta whose model mean matches the empirical mean. This keeps
    the controlled finite-width spectrum calibrated before we test whether
    training preserves it.
    """
    return _truncated_exponential_rate_mle(samples, tau_min, tau_max)


def truncated_tail_pareto_beta_mle(
    samples: list[float],
    tail_fraction: float,
    tau_min: float,
    tau_max: float,
) -> float:
    """MLE for a Pareto tail embedded in a non-Pareto stationary law.

    Only the largest ``tail_fraction`` of the observed time scales enters the
    likelihood. Conditional on the empirical tail threshold, their logarithms
    follow a truncated exponential on ``[0, log(tau_max / threshold)]``. This is
    the appropriate estimator when beta describes an asymptotic tail rather than
    the complete body of the stationary spectrum.
    """
    if not 0.0 < tail_fraction < 1.0:
        raise ValueError("tail_fraction must lie in (0, 1)")
    if tau_min <= 0 or tau_max <= tau_min:
        raise ValueError("need 0 < tau_min < tau_max")
    xs = sorted(
        float(x) for x in samples
        if tau_min <= float(x) <= tau_max
    )
    if len(xs) < 4:
        raise UnresolvedSpectrumError("need at least four samples inside the finite support")
    count = max(3, int(math.ceil(len(xs) * tail_fraction)))
    count = min(count, len(xs) - 1)
    tail = xs[-count:]
    threshold = float(tail[0])
    if not threshold < tau_max:
        raise UnresolvedSpectrumError("resolved tail has zero support width")
    return _truncated_exponential_rate_mle(tail, threshold, tau_max)


def beta_estimator(
    samples: list[float],
    *,
    tail_fraction: float,
    method: str = "hill",
    tau_min: float | None = None,
    tau_max: float | None = None,
) -> float:
    """Estimate beta from a finite spectrum.

    ``method='hill'`` estimates an unbounded Pareto tail. ``truncated_mle`` fits
    a complete finite Pareto spectrum, as used in controlled realization tests.
    ``truncated_tail_mle`` fits only the resolved tail of a more general
    stationary law.
    """
    if method == "hill":
        return hill_beta_estimator(samples, tail_fraction)
    if method == "truncated_mle":
        if tau_min is None or tau_max is None:
            raise ValueError("truncated_mle requires tau_min and tau_max")
        return truncated_pareto_beta_mle(samples, tau_min=tau_min, tau_max=tau_max)
    if method == "truncated_tail_mle":
        if tau_min is None or tau_max is None:
            raise ValueError("truncated_tail_mle requires tau_min and tau_max")
        return truncated_tail_pareto_beta_mle(
            samples,
            tail_fraction=tail_fraction,
            tau_min=tau_min,
            tau_max=tau_max,
        )
    raise ValueError(
        "beta estimator must be one of: hill, truncated_mle, truncated_tail_mle"
    )


def beta_fit_diagnostic(samples: list[float], **kwargs) -> tuple[float, str]:
    """Retain observations when a fit is unresolved; configuration errors raise.

    The numerical beta floor remains a censored estimate, never a substitute
    for a zero-width or otherwise unidentifiable tail.
    """
    if not samples or any(not math.isfinite(x) or x <= 0 for x in samples):
        return float("nan"), "invalid_spectral_observations"
    try:
        value = float(beta_estimator(samples, **kwargs))
    except UnresolvedSpectrumError as error:
        return float("nan"), str(error)
    if not math.isfinite(value):
        return float("nan"), "nonfinite_beta_estimate"
    return value, "floor_censored" if value <= 1e-12 else "resolved"
