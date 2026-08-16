"""Learnability-horizon measurement (pure NumPy, no torch) — the manuscript's R_N.

The paper's temporal reach is the sample-complexity learnability horizon
H_N(beta) = N^{1/(kappa_alpha beta)}, R_N = log H_N = (log N)/(kappa_alpha beta)
(eq:learnability_horizon). This is NOT memory capacity and NOT the autocorrelation
reach (those are decoder-rank or dynamical proxies). Measuring it requires, for a
fixed sample budget N, the largest temporal lag a *controlled-capacity nonlinear*
decoder can resolve from the representation on held-out data.

Why nonlinear + controlled capacity (see the manuscript's experimental section):
  - a LINEAR readout rank-collapses (it measures a decoder/rank bottleneck, the
    failure we diagnosed for memory capacity);
  - an UNCAPPED decoder is capacity-limited, not sample-limited;
  - so we use random-feature ridge regression: nonlinear (beats the rank
    bottleneck when the information is present) but regularized (binding
    constraint is N), with an explicit effective-rank guard so a genuinely
    rank-collapsed representation is flagged rather than silently mis-measured.

The two predictions are parameter-free given kappa_alpha = alpha/(alpha-1) and N:
  - at fixed N:    log H_N ~ 1/beta, slope (log N)/kappa_alpha;
  - at fixed beta: log H_N ~ log N,  slope 1/(kappa_alpha beta).
"""

from __future__ import annotations

import numpy as np


def kappa_alpha(alpha: float) -> float:
    if alpha <= 1.0:
        raise ValueError("alpha must be > 1 for finite mean")
    return alpha / (alpha - 1.0)


def effective_rank(states: np.ndarray, washout: int = 0) -> float:
    """Participation ratio of the state covariance: (sum ev)^2 / sum ev^2.

    The rank guard. If this collapses toward 1, any decoder is rank-limited and
    a measured horizon at small beta is untrustworthy (flag, don't report)."""
    X = np.asarray(states, dtype=float)[washout:]
    C = np.cov(X.T)
    ev = np.linalg.eigvalsh(C)
    ev = ev[ev > 0]
    if ev.size == 0:
        return 0.0
    return float((ev.sum() ** 2) / (np.sum(ev ** 2)))


def _random_cos_features(X: np.ndarray, W: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.cos(X @ W + b)


def random_feature_decoder_r2(
    X_train: np.ndarray, y_train: np.ndarray,
    X_test: np.ndarray, y_test: np.ndarray,
    n_features: int = 512, feature_scale: float = 1.0, ridge: float = 1e-2, seed: int = 0,
) -> float:
    """Held-out R^2 of a controlled-capacity decoder: ridge on [X, cos(XW+b)] --
    LINEAR plus nonlinear random features. The linear part recovers
    linearly-encoded lag information (so the measure isn't artificially crippled
    on linearly-decodable representations); the nonlinear part recovers
    nonlinearly-encoded information that a pure linear readout would miss.
    Regularized so that at small N the binding constraint is the sample budget."""
    rng = np.random.default_rng(seed)
    Xtr = np.asarray(X_train, dtype=float); Xte = np.asarray(X_test, dtype=float)
    mu = Xtr.mean(axis=0, keepdims=True); sd = Xtr.std(axis=0, keepdims=True) + 1e-8
    Xtr = (Xtr - mu) / sd; Xte = (Xte - mu) / sd
    W = rng.standard_normal((Xtr.shape[1], n_features)) * feature_scale
    b = rng.uniform(0.0, 2.0 * np.pi, n_features)
    Ztr = np.concatenate([Xtr, _random_cos_features(Xtr, W, b)], axis=1)
    Zte = np.concatenate([Xte, _random_cos_features(Xte, W, b)], axis=1)
    ytr = np.asarray(y_train, dtype=float); ytr = ytr - ytr.mean()
    G = Ztr.T @ Ztr + ridge * np.eye(Ztr.shape[1])
    w = np.linalg.solve(G, Ztr.T @ ytr)
    pred = Zte @ w; pred = pred - pred.mean()
    ys = np.asarray(y_test, dtype=float); ys = ys - ys.mean()
    denom = float(np.dot(ys, ys) * np.dot(pred, pred))
    if denom <= 0:
        return 0.0
    return float(min(max(np.dot(pred, ys) ** 2 / (denom + 1e-30), 0.0), 1.0))


def learnability_horizon(
    states: np.ndarray, inputs: np.ndarray, sample_budget_N: int, lags: list[int],
    threshold: float = 0.5, washout: int = 0, test_size: int | None = None,
    n_features: int = 512, feature_scale: float = 0.3, ridge: float = 1e-2, seed: int = 0,
) -> dict:
    """Largest lag a controlled-capacity nonlinear decoder resolves from N samples.

    For each lag, train the decoder on N samples (states -> u_{t-lag}) and score
    held-out R^2; Hat_H_N = largest lag with held-out R^2 >= threshold (the
    threshold crossing is log-interpolated). R_hat_N = log Hat_H_N.
    """
    X = np.asarray(states, dtype=float); u = np.asarray(inputs, dtype=float).reshape(-1)
    N = int(sample_budget_N)
    test_size = N if test_size is None else int(test_size)
    lags = sorted(int(l) for l in lags if l >= 1)
    start = max(lags) + washout
    per_lag = []
    for lag in lags:
        Xa = X[start:]; ya = u[start - lag: len(u) - lag]
        n = min(Xa.shape[0], ya.shape[0])
        if n < N + test_size:
            per_lag.append((lag, float("nan")))
            continue
        Xtr, ytr = Xa[:N], ya[:N]
        Xte, yte = Xa[N:N + test_size], ya[N:N + test_size]
        r2 = random_feature_decoder_r2(Xtr, ytr, Xte, yte, n_features, feature_scale, ridge, seed)
        per_lag.append((lag, r2))

    valid = [(l, r) for l, r in per_lag if r == r]  # drop nan
    h_n = float(lags[0]) if valid else float("nan")
    above = [i for i, (l, r) in enumerate(valid) if r >= threshold]
    if above:
        i = above[-1]
        l_i, r_i = valid[i]
        if i + 1 < len(valid) and valid[i + 1][1] < threshold:
            l_j, r_j = valid[i + 1]
            f = (r_i - threshold) / (r_i - r_j + 1e-12)
            h_n = float(np.exp(np.log(l_i) + f * (np.log(l_j) - np.log(l_i))))
        else:
            h_n = float(l_i)
    elif valid:
        h_n = float(valid[0][0])  # nothing above threshold: horizon at the floor
    return {
        "h_n": h_n,
        "log_h_n": float(np.log(h_n)) if h_n and h_n > 0 else float("nan"),
        "per_lag_r2": {l: r for l, r in per_lag},
        "sample_budget_N": N,
    }


def horizon_inv_beta_slope(betas: list[float], log_h_ns: list[float]) -> float | None:
    """Slope of log H_N vs 1/beta (theory: (log N)/kappa_alpha, > 0)."""
    inv = np.asarray([1.0 / b for b in betas], dtype=float)
    y = np.asarray(log_h_ns, dtype=float)
    m = np.isfinite(inv) & np.isfinite(y)
    if m.sum() < 2:
        return None
    return float(np.polyfit(inv[m], y[m], 1)[0])


def horizon_logN_slope(sample_budgets: list[int], log_h_ns: list[float]) -> float | None:
    """Slope of log H_N vs log N at fixed beta (theory: 1/(kappa_alpha beta), > 0)."""
    x = np.log(np.asarray(sample_budgets, dtype=float))
    y = np.asarray(log_h_ns, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 2:
        return None
    return float(np.polyfit(x[m], y[m], 1)[0])
