"""Dependency-light numerical helpers for smoke/pilot scaffolding."""

from __future__ import annotations

import math
from statistics import mean


def linspace(start: float, stop: float, num: int) -> list[float]:
    if num <= 1:
        return [float(start)]
    step = (stop - start) / (num - 1)
    return [start + i * step for i in range(num)]


def logspace(start: float, stop: float, num: int) -> list[float]:
    if start <= 0 or stop <= 0:
        raise ValueError("logspace endpoints must be positive")
    if num <= 1:
        return [float(start)]
    log_start = math.log(start)
    log_stop = math.log(stop)
    return [math.exp(x) for x in linspace(log_start, log_stop, num)]


def matched_quantiles(n: int) -> list[float]:
    return [(i + 0.5) / n for i in range(n)]


def logit(p: float) -> float:
    eps = 1e-12
    p = min(max(p, eps), 1.0 - eps)
    return math.log(p / (1.0 - p))


def linear_regression_slope(xs: list[float], ys: list[float]) -> float:
    if len(xs) != len(ys) or len(xs) < 2:
        raise ValueError("Need paired samples for regression")
    x_bar = mean(xs)
    y_bar = mean(ys)
    denom = sum((x - x_bar) ** 2 for x in xs)
    if denom == 0:
        raise ValueError("Cannot regress on constant x")
    return sum((x - x_bar) * (y - y_bar) for x, y in zip(xs, ys)) / denom


def loglog_slope(xs: list[float], ys: list[float]) -> float:
    return linear_regression_slope([math.log(x) for x in xs], [math.log(y) for y in ys])


def quantile(values: list[float], q: float) -> float:
    """Linear-interpolation quantile, q in [0, 1]. Sorts a copy."""
    if not values:
        raise ValueError("quantile of empty sequence")
    q = min(max(q, 0.0), 1.0)
    xs = sorted(values)
    if len(xs) == 1:
        return xs[0]
    pos = q * (len(xs) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(xs) - 1)
    frac = pos - lo
    return xs[lo] * (1.0 - frac) + xs[hi] * frac
