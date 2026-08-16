"""QUARANTINED observables — NOT part of the validation path, NOT evidence.

These are reservoir-computing / dynamical-proxy observables (memory capacity and
the autocorrelation log-horizon reach) that were used during exploration but are
NOT objects the manuscript's theory invokes. The paper's reach is the learnability
horizon R_N, measured on a TRAINED network (see rstlib/core/learnability.py and
the manuscript's experimental-validation section). These live here only so the quarantined
forced-spectrum sanity tooling keeps importing; do not use them as validation
evidence.
"""

from __future__ import annotations

import numpy as np


def memory_capacity(
    states: np.ndarray,
    inputs: np.ndarray,
    delays: list[int],
    ridge: float = 1e-6,
    washout: int = 0,
    train_fraction: float = 0.5,
) -> dict:
    """Train/test linear-readout short-term memory capacity (rank-limited; a
    decoder diagnostic, not the manuscript's reach)."""
    states = np.asarray(states, dtype=float)
    inputs = np.asarray(inputs, dtype=float).reshape(-1)
    if states.ndim != 2:
        raise ValueError("states must be (T, H)")
    if states.shape[0] != inputs.shape[0]:
        raise ValueError("states and inputs must share the time axis")
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction must lie in (0, 1)")
    per_delay: dict[int, float] = {}
    total = 0.0
    max_d = max(delays) if delays else 0
    for d in delays:
        start = max(washout, max_d)
        X = states[start:]
        y = inputs[start - d: states.shape[0] - d]
        n = X.shape[0]
        n_train = int(n * train_fraction)
        if n_train < 2 or n - n_train < 2 or np.allclose(y, y[0]):
            per_delay[d] = 0.0
            continue
        X_train, X_test = X[:n_train], X[n_train:]
        y_train, y_test = y[:n_train], y[n_train:]
        X_mean = X_train.mean(axis=0, keepdims=True)
        Xc = X_train - X_mean
        yc = y_train - y_train.mean()
        G = Xc.T @ Xc + ridge * np.eye(Xc.shape[1])
        w = np.linalg.solve(G, Xc.T @ yc)
        pred = (X_test - X_mean) @ w
        pred = pred - pred.mean()
        y_score = y_test - y_test.mean()
        denom = float(np.dot(y_score, y_score) * np.dot(pred, pred))
        r2 = 0.0 if denom <= 0 else float(np.dot(pred, y_score) ** 2 / (denom + 1e-30))
        r2 = min(max(r2, 0.0), 1.0)
        per_delay[d] = r2
        total += r2
    return {"memory_capacity": total, "per_delay_r2": per_delay}


def autocorrelation_reach(
    states: np.ndarray,
    washout: int = 0,
    max_lag: int | None = None,
    threshold: float = 1.0 / np.e,
) -> dict:
    """Dynamical autocorrelation reach (integrated timescale + log-horizon). A
    mechanistic proxy; NOT the manuscript's learnability-horizon R_N."""
    X = np.asarray(states, dtype=float)
    if X.ndim != 2:
        raise ValueError("states must be (T, H)")
    X = X[washout:]
    T = X.shape[0]
    if T < 4:
        raise ValueError("not enough time points after washout")
    if max_lag is None:
        max_lag = T // 2
    max_lag = int(min(max_lag, T - 2))
    Xc = X - X.mean(axis=0, keepdims=True)
    var = (Xc * Xc).mean(axis=0) + 1e-12
    integrated = 0.0
    log_horizon = None
    for lag in range(1, max_lag + 1):
        c = float(np.mean((Xc[lag:] * Xc[:-lag]).mean(axis=0) / var))
        if log_horizon is None and c < threshold:
            log_horizon = float(np.log(lag))
        if c > 0:
            integrated += c
        elif log_horizon is not None:
            break
    if log_horizon is None:
        log_horizon = float(np.log(max_lag))
    return {"integrated_timescale": integrated, "log_memory_horizon": log_horizon}
