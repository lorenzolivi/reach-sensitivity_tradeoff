"""Kernel-memory reach probe and acquisition-endpoint helpers (NumPy only).

The kernel-memory probe scores a frozen backbone snapshot on causal exponential
kernels of the same tanh(input) stream at a set of time constants.  Under
the manuscript's envelope model a kernel target with time constant tau has
coupling e^{-l/tau} over lags l, so the largest kernel time constant learnable
at a fixed sample budget is a monotone transform of the lag-based learnability
horizon at that budget.  That link is a declared bridging assumption; the probe
is called a kernel-memory horizon until it is demonstrated.

Acquisition helpers implement the prospective primary command endpoint: paired
acquisition events with right censoring, an exact conditional test on
discordant seed pairs, and its exact power for planned seed counts.
"""

from __future__ import annotations

import math
import numpy as np

KERNEL_PROBE_CONTRACT = "frozen_backbone_ridge_kernel_memory_horizon"
KERNEL_EVALUATION_CONTRACT = "matched_stream_replicated_holdout"
ACQUISITION_PRIMARY_CONTRACT = "paired_acquisition_then_sampled_maintenance"


def kernel_input_stream(seed, stream, input_dim, history_steps, scored_steps):
    """Separate history/body RNGs: scored prefixes never depend on warm-up or N.

    Stream 0 is training; positive stream IDs are independent evaluations.
    A common full history is generated before selecting a warm-up suffix.
    """
    if any(int(x) != x or x < 0 for x in (seed, stream, history_steps)):
        raise ValueError("invalid kernel stream identity or history")
    if any(int(x) != x or x < 1 for x in (input_dim, scored_steps)):
        raise ValueError("invalid kernel stream dimensions")
    arrays = []
    for part, count in ((0, history_steps), (1, scored_steps)):
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), 74000000, int(stream), part]))
        arrays.append(rng.standard_normal((int(count), int(input_dim))).astype(np.float32))
    return tuple(arrays)


def input_variance() -> float:
    """Var[tanh(Z)], Z standard normal, by fixed 128-point Gauss-Hermite."""
    nodes, weights = np.polynomial.hermite.hermgauss(128)
    return float(weights @ np.tanh(np.sqrt(2) * nodes) ** 2 / math.sqrt(math.pi))


def kernel_reference_variances(taus, variance: float | None = None) -> list[float]:
    """Stationary variance of the causal AR(1) kernel of an iid tanh(Z) stream."""
    taus = [float(t) for t in taus]
    if not taus or any(not np.isfinite(t) or t <= 0 for t in taus):
        raise ValueError("kernel time constants must be positive and finite")
    base = input_variance() if variance is None else float(variance)
    return [base * math.tanh(1 / (2 * t)) for t in taus]


def zero_score_reference_se(tau, samples, replicates):
    """Stationary kernel zero-score SE, including its temporal covariance.

    Cov(y_t^2,y_{t+k}^2) = exp(-2k/tau) Var(y^2). The fourth cumulant
    of tanh(Z) supplies the non-Gaussian correction. This reference concerns
    the target only, not a trained predictor's error distribution.
    """
    if not np.isfinite(tau) or tau <= 0 or any(int(n) != n or n < 1 for n in (samples, replicates)):
        raise ValueError("invalid zero-score reference budget")
    nodes, weights = np.polynomial.hermite.hermgauss(128)
    u = np.tanh(np.sqrt(2)*nodes)
    v = float(weights @ (u*u) / np.sqrt(np.pi))
    fourth = float(weights @ (u**4) / np.sqrt(np.pi))
    d = -math.expm1(-2/tau)
    r = math.exp(-2/tau)
    weighted_lags = r*(samples*d + math.expm1(-2*samples/tau))/(d*d)
    fourth_factor = 2 + (fourth/(v*v)-3)*d/(1+r)
    variance = fourth_factor*(samples+2*weighted_lags)/(replicates*samples*samples)
    return math.sqrt(max(0.0, variance))


def kernel_targets(u: np.ndarray, taus) -> np.ndarray:
    """Causal exponential kernels y_t = a y_{t-1} + (1-a) u_t, a = exp(-1/tau)."""
    u = np.asarray(u, dtype=float).ravel()
    taus = np.asarray(taus, dtype=float)
    if u.ndim != 1 or u.size < 2 or taus.ndim != 1 or np.any(taus <= 0):
        raise ValueError("kernel targets need a one-dimensional stream and positive taus")
    retention = np.exp(-1 / taus)
    out = np.zeros((u.size, taus.size))
    state = np.zeros(taus.size)
    for t, value in enumerate(u):
        state = retention * state + (1 - retention) * value
        out[t] = state
    return out


def kernel_horizon(taus, scores, threshold: float) -> dict:
    """Contiguous kernel-memory horizon from the shortest time constant upward.

    The horizon is bracketed by the last passing and first failing time
    constant; floor/ceiling censoring and non-monotone curves are labeled.
    """
    taus = [float(t) for t in taus]
    scores = np.asarray(scores, dtype=float)
    if len(taus) != scores.size or any(a >= b for a, b in zip(taus, taus[1:])):
        raise ValueError("scores must align with strictly increasing time constants")
    if not np.isfinite(scores).all():
        return {"status": "unresolved", "lower": None, "upper": None, "nonmonotone": None}
    good = scores >= threshold
    failures = np.flatnonzero(~good)
    if not failures.size:
        return {"status": "right_censored", "lower": taus[-1], "upper": None, "nonmonotone": False}
    i = int(failures[0])
    return {"status": "left_censored" if i == 0 else "interval",
            "lower": None if i == 0 else taus[i - 1], "upper": taus[i],
            "nonmonotone": bool(good[i + 1:].any())}


def horizon_geometric_midpoint(bounds: dict) -> float | None:
    """Point summary for plotting only; censored intervals return None."""
    if bounds.get("status") != "interval":
        return None
    return float(math.sqrt(bounds["lower"] * bounds["upper"]))


def exact_binomial_two_sided(k: int, n: int, p: float = 0.5) -> float:
    """Two-sided exact binomial p-value (minimum-likelihood ordering)."""
    if n < 0 or not 0 <= k <= n:
        raise ValueError("invalid binomial counts")
    if n == 0:
        return 1.0
    probabilities = [math.comb(n, j) * p ** j * (1 - p) ** (n - j) for j in range(n + 1)]
    observed = probabilities[k]
    return float(min(1.0, sum(q for q in probabilities if q <= observed + 1e-15)))


def acquisition_contrast(pairs) -> dict:
    """Paired strategy contrast on acquisition events and censored times.

    ``pairs`` holds one record per seed with ``rsb_event``, ``fisher_event``
    (bool or None when unresolved), ``rsb_time`` and ``fisher_time`` (blocks;
    censored paths carry the phase budget).  Seeds with an unresolved event
    stay in the planned denominator and are excluded only from the tests.
    """
    pairs = list(pairs)
    resolved = [r for r in pairs if r.get("rsb_event") is not None and r.get("fisher_event") is not None]
    rsb_only = sum(bool(r["rsb_event"]) and not r["fisher_event"] for r in resolved)
    fisher_only = sum(bool(r["fisher_event"]) and not r["rsb_event"] for r in resolved)
    both = sum(bool(r["rsb_event"]) and bool(r["fisher_event"]) for r in resolved)
    neither = len(resolved) - rsb_only - fisher_only - both
    discordant = rsb_only + fisher_only
    event_p = exact_binomial_two_sided(rsb_only, discordant) if discordant else None
    # Censored time comparison: a censored path is later than any acquired one;
    # two censored paths are a tie and drop out of the sign test.
    faster, slower = 0, 0
    for r in resolved:
        a = math.inf if not r["rsb_event"] else float(r["rsb_time"])
        b = math.inf if not r["fisher_event"] else float(r["fisher_time"])
        if a < b:
            faster += 1
        elif b < a:
            slower += 1
    time_p = exact_binomial_two_sided(faster, faster + slower) if faster + slower else None
    return {"n_planned": len(pairs), "n_resolved": len(resolved),
            "rsb_only": rsb_only, "fisher_only": fisher_only, "both": both, "neither": neither,
            "event_exact_two_sided_p": event_p, "rsb_faster": faster, "fisher_faster": slower,
            "time_exact_two_sided_p": time_p,
            "scope": "exact conditional tests on discordant seed pairs; unresolved seeds excluded from tests only"}


def acquisition_missing_sensitivity(pairs, alpha=0.05):
    """Envelop missing binary outcomes without modifying observed events.

    Retain attainable discordance counts, not 4**N full assignments. The
    two-sided p-value need not be monotone past a sign flip. With alpha=None,
    report the numerical envelope without assigning a scientific verdict.
    """
    attainable = {(0, 0)}
    adverse_b = adverse_c = unknown_pairs = unknown_events = 0
    for row in pairs:
        a, b = row.get("rsb_event"), row.get("fisher_event")
        unknown_pairs += a is None or b is None
        unknown_events += int(a is None) + int(b is None)
        options = {(int(x and not y), int(y and not x))
                   for x in ([False, True] if a is None else [bool(a)])
                   for y in ([False, True] if b is None else [bool(b)])}
        attainable = {(i+x, j+y) for i, j in attainable for x, y in options}
        x, y = (False if a is None else bool(a)), (True if b is None else bool(b))
        adverse_b += x and not y
        adverse_c += y and not x
    def pvalue(b, c):
        return exact_binomial_two_sided(b, b+c) if b+c else 1.0
    worst = max(pvalue(b, c) for b, c in attainable)
    margin = min(b-c for b, c in attainable)
    result = dict(n_unknown_pairs=unknown_pairs, n_unknown_events=unknown_events,
                adverse_assignment=dict(rsb_only=adverse_b, fisher_only=adverse_c,
                                        event_exact_two_sided_p=pvalue(adverse_b, adverse_c)),
                worst_case_two_sided_p=worst, minimum_discordance_advantage=margin,
                scope="sensitivity only: observed events fixed; missing RSB=false/Fisher=true is the adverse corner; the p-value envelope covers every admissible assignment; numerical failures are not observed censoring")
    if alpha is not None:
        result["supported_for_every_assignment"] = bool(margin > 0 and worst < alpha)
    return result


