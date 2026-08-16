"""Aligned measured-quantity utilities (pure NumPy, no torch).

Scope is deliberately limited to objects the manuscript actually uses for a
trained multi-gate RNN under SGD-like (AdamW) optimization:

  - transport_time_constants: asymptotic time scales of realized DiagGate
                           retention products.
  - gelr_effective_rates: attach the bounded AdamW Rayleigh amplitude Lambda to
                           gate transport Gamma. Under the manuscript's sandwich
                           assumption Lambda does not change the temporal exponent.
  - fisher_information_kl / fit_gamma: measured Fisher information of the spectral
                           law w.r.t. beta and the gamma fit.

Removed (not part of the theory; pruned): reservoir memory capacity and the
autocorrelation reach proxy. The manuscript's reach is the learnability horizon
R_N, measured on a TRAINED network (see rstlib/core/learnability.py and the
manuscript's experimental-validation section), not a reservoir/dynamical proxy.
"""

from __future__ import annotations

import math

import numpy as np


def _trapezoid(values: np.ndarray, grid: np.ndarray) -> float:
    integrate = getattr(np, "trapezoid", None)
    if integrate is None:  # NumPy < 2.0
        integrate = np.trapz
    return float(integrate(values, grid))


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


def native_fluctuation_stationarity(
    window_snapshots: list[list[np.ndarray]],
    *,
    measurement_blocks: int,
    native_multiplier: float,
) -> dict:
    """Compare slow spectral movement with native same-control fluctuations.

    Distances between contiguous blocks inside each measurement window define
    the null scale. Pairwise distances between complete late windows probe slower
    movement of the trained stationary law. The comparison is descriptive and
    deliberately avoids an iid p-value for correlated neuron/time samples.
    """
    if int(measurement_blocks) < 2:
        raise ValueError("measurement_blocks must be at least two")
    if float(native_multiplier) <= 0.0:
        raise ValueError("native_multiplier must be positive")

    def pool(arrays: list[np.ndarray], indices: np.ndarray | None = None) -> np.ndarray:
        selected = arrays if indices is None else [arrays[int(index)] for index in indices]
        valid = [
            np.asarray(values, dtype=float)
            for values in selected
            if np.asarray(values).size >= 2
        ]
        return np.concatenate(valid) if valid else np.asarray([], dtype=float)

    pooled_windows = []
    native_distances = []
    for snapshots in window_snapshots:
        arrays = [
            np.asarray(values, dtype=float)
            for values in snapshots
            if np.asarray(values).size >= 2
        ]
        if len(arrays) < 2:
            continue
        pooled_windows.append(pool(arrays))
        blocks = [
            block for block in np.array_split(
                np.arange(len(arrays)), int(measurement_blocks)
            )
            if block.size
        ]
        pooled_blocks = [pool(arrays, block) for block in blocks]
        native_distances.extend(
            empirical_ks_distance(pooled_blocks[index], pooled_blocks[index + 1])
            for index in range(len(pooled_blocks) - 1)
        )

    between_distances = [
        empirical_ks_distance(pooled_windows[left], pooled_windows[right])
        for left in range(len(pooled_windows))
        for right in range(left + 1, len(pooled_windows))
    ]
    native = np.asarray(native_distances, dtype=float)
    between = np.asarray(between_distances, dtype=float)
    native = native[np.isfinite(native)]
    between = between[np.isfinite(between)]
    if native.size < 2 or between.size < 1:
        return {
            "stationary": False,
            "native_within_ks_median": float("nan"),
            "between_window_ks_max": float("nan"),
            "threshold": float("nan"),
            "between_to_within_ratio": float("inf"),
            "num_native_distances": int(native.size),
            "num_between_distances": int(between.size),
        }
    native_scale = float(np.median(native))
    threshold = float(native_multiplier) * native_scale
    between_max = float(np.max(between))
    return {
        "stationary": bool(between_max <= threshold),
        "native_within_ks_median": native_scale,
        "between_window_ks_max": between_max,
        "threshold": threshold,
        "between_to_within_ratio": float(
            between_max / max(native_scale, 1e-12)
        ),
        "num_native_distances": int(native.size),
        "num_between_distances": int(between.size),
    }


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
    d_beta = beta_b - beta_a
    if abs(d_beta) < 1e-12:
        raise ValueError("beta_a and beta_b must differ")
    kl_sym = symmetric_kl_spectra(tau_a, tau_b, n_bins=n_bins)
    return 2.0 * kl_sym / (d_beta * d_beta)


def symmetric_kl_spectra(
    tau_a: np.ndarray,
    tau_b: np.ndarray,
    n_bins: int = 40,
    log_bounds: tuple[float, float] | None = None,
    method: str = "histogram",
    kde_grid_size: int = 256,
) -> float:
    """Average symmetric KL displacement between two empirical spectra.

    A fixed ``log_bounds`` interval should be supplied when values are compared
    across operating points. This quantity is the direct distributional response;
    converting it to Fisher information additionally requires a local, identified
    displacement in beta. The convention is

    ``D_sym = 0.5 * (KL(p || q) + KL(q || p))``.

    Consequently ``D_sym = 0.5 * I(beta) * (delta beta)^2 + o(delta beta^2)``;
    Fisher estimators using this function must retain the corresponding factor 2.
    """
    tau_a = np.asarray(tau_a, dtype=float)
    tau_b = np.asarray(tau_b, dtype=float)
    tau_a = tau_a[np.isfinite(tau_a) & (tau_a > 0)]
    tau_b = tau_b[np.isfinite(tau_b) & (tau_b > 0)]
    if tau_a.size < 2 or tau_b.size < 2:
        raise ValueError("need at least two positive samples per spectrum")
    if log_bounds is None:
        lo = math_min(np.log(tau_a).min(), np.log(tau_b).min())
        hi = math_max(np.log(tau_a).max(), np.log(tau_b).max())
    else:
        lo, hi = map(float, log_bounds)
    if not hi > lo:
        raise ValueError("log_bounds must have positive width")
    if method == "histogram":
        edges = np.linspace(lo, hi, n_bins + 1)
        p = _log_tau_hist(tau_a, edges)
        q = _log_tau_hist(tau_b, edges)
        kl_pq = float(np.sum(p * np.log(p / q)))
        kl_qp = float(np.sum(q * np.log(q / p)))
        return 0.5 * (kl_pq + kl_qp)
    if method != "kde":
        raise ValueError("method must be 'histogram' or 'kde'")

    ya, yb = np.log(tau_a), np.log(tau_b)
    pooled = np.concatenate([ya, yb])
    spread = float(np.std(pooled, ddof=1)) if pooled.size > 2 else 0.0
    n_eff = max(2, min(ya.size, yb.size))
    grid_step = (hi - lo) / max(32, int(kde_grid_size) - 1)
    bandwidth = max(1.06 * spread * n_eff ** (-0.2), 1.5 * grid_step, 1e-6)
    grid = np.linspace(lo, hi, max(32, int(kde_grid_size)))

    def density(samples: np.ndarray) -> np.ndarray:
        z = (grid[:, None] - samples[None, :]) / bandwidth
        values = np.mean(np.exp(-0.5 * z * z), axis=1) / (bandwidth * math.sqrt(2.0 * math.pi))
        mass = _trapezoid(values, grid)
        if mass <= 0.0:
            raise ValueError("KDE density has zero mass on log_bounds")
        return values / mass

    p, q = density(ya), density(yb)
    floor = 1e-12
    kl_pq = _trapezoid(p * np.log((p + floor) / (q + floor)), grid)
    kl_qp = _trapezoid(q * np.log((q + floor) / (p + floor)), grid)
    return max(0.0, 0.5 * (kl_pq + kl_qp))


def paired_fisher_information(
    delta_betas: np.ndarray,
    symmetric_kls: np.ndarray,
    min_abs_delta_beta: float = 1e-6,
) -> float:
    """Estimate local Fisher information from paired spectral responses.

    Here ``symmetric_kls`` follows the *average* convention used by
    :func:`symmetric_kl_spectra`, so the local relation is
    ``2 D_sym = I (delta beta)^2``. The leading factor 2 below compensates for
    that convention. The returned pooled ratio aggregates all valid paired
    interventions and is therefore less unstable than averaging per-pair divisions
    by a small ``delta beta``.
    """
    db = np.asarray(delta_betas, dtype=float)
    kl = np.asarray(symmetric_kls, dtype=float)
    valid = (
        np.isfinite(db) & np.isfinite(kl) & (np.abs(db) >= min_abs_delta_beta)
        & (kl >= 0.0)
    )
    if not np.any(valid):
        return float("nan")
    denominator = float(np.sum(db[valid] ** 2))
    if denominator <= 0.0:
        return float("nan")
    return float(2.0 * np.sum(kl[valid]) / denominator)


def quadratic_fisher_fit(
    delta_betas: np.ndarray,
    symmetric_kls: np.ndarray,
    min_abs_delta_beta: float = 1e-6,
    min_scales: int = 3,
) -> dict:
    """Fit the local Fisher coefficient across several response scales.

    With the symmetric-KL convention used in this module, locality predicts

    ``2 D_sym = I (delta beta)^2 + b + o((delta beta)^2)``.

    The nonnegative intercept ``b`` estimates the finite-window/KDE divergence
    floor instead of allowing that floor to be amplified by division through a
    single small ``(delta beta)^2``.  The fit is an instrument diagnostic as well
    as an estimator: at least ``min_scales`` distinct resolved displacements are
    required, and callers should inspect both the relative residual and the noise
    fraction before treating the fitted slope as Fisher information.
    """
    db = np.asarray(delta_betas, dtype=float)
    kl = np.asarray(symmetric_kls, dtype=float)
    valid = (
        np.isfinite(db)
        & np.isfinite(kl)
        & (np.abs(db) >= float(min_abs_delta_beta))
        & (kl >= 0.0)
    )
    x = db[valid] ** 2
    y = 2.0 * kl[valid]
    unique_x = np.unique(np.round(x, decimals=18))
    if x.size < int(min_scales) or unique_x.size < int(min_scales):
        return {
            "fisher": float("nan"),
            "intercept": float("nan"),
            "relative_rmse": float("nan"),
            "r_squared": float("nan"),
            "noise_fraction": float("nan"),
            "num_scales": int(unique_x.size),
            "resolved": False,
        }

    design = np.column_stack([x, np.ones_like(x)])
    unconstrained = np.linalg.lstsq(design, y, rcond=None)[0]
    candidates: list[tuple[float, float]] = []
    if unconstrained[0] >= 0.0 and unconstrained[1] >= 0.0:
        candidates.append((float(unconstrained[0]), float(unconstrained[1])))
    slope_at_zero = max(0.0, float(np.dot(x, y) / np.dot(x, x)))
    candidates.append((slope_at_zero, 0.0))
    candidates.append((0.0, max(0.0, float(np.mean(y)))))
    candidates.append((0.0, 0.0))

    def squared_error(candidate: tuple[float, float]) -> float:
        slope, intercept = candidate
        residual = y - (slope * x + intercept)
        return float(np.dot(residual, residual))

    slope, intercept = min(candidates, key=squared_error)
    predicted = slope * x + intercept
    residual = y - predicted
    rmse = float(np.sqrt(np.mean(residual**2)))
    scale = max(float(np.mean(y)), np.finfo(float).eps)
    relative_rmse = rmse / scale
    total = float(np.sum((y - float(np.mean(y))) ** 2))
    r_squared = (
        1.0 - float(np.sum(residual**2)) / total
        if total > np.finfo(float).eps
        else float(1.0 if np.allclose(residual, 0.0) else 0.0)
    )
    noise_fraction = float(intercept / max(float(np.median(y)), np.finfo(float).eps))
    return {
        "fisher": float(slope),
        "intercept": float(intercept),
        "relative_rmse": float(relative_rmse),
        "r_squared": float(r_squared),
        "noise_fraction": noise_fraction,
        "num_scales": int(unique_x.size),
        "resolved": bool(np.isfinite(slope) and slope > 0.0),
    }


def signed_response_fit(
    control_spans: np.ndarray,
    delta_betas: np.ndarray,
    min_scales: int = 3,
) -> dict:
    """Fit a signed local response across symmetric control stencils.

    ``control_spans`` is the full plus-to-minus displacement ``2 delta u`` and
    ``delta_betas`` is ``beta(u+delta u)-beta(u-delta u)``.  The intercept is
    retained as a finite-window response floor; the slope estimates the signed
    directional derivative rather than taking an absolute ratio at one scale.
    """
    x = np.asarray(control_spans, dtype=float)
    y = np.asarray(delta_betas, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y) & (x > 0.0)
    x, y = x[valid], y[valid]
    unique_x = np.unique(np.round(x, decimals=18))
    if x.size < int(min_scales) or unique_x.size < int(min_scales):
        return {
            "derivative": float("nan"),
            "gain": float("nan"),
            "derivative_standard_error": float("nan"),
            "intercept": float("nan"),
            "relative_rmse": float("nan"),
            "r_squared": float("nan"),
            "noise_fraction": float("nan"),
            "num_scales": int(unique_x.size),
            "broadening": False,
            "resolved": False,
        }

    derivative, intercept = np.linalg.lstsq(
        np.column_stack([x, np.ones_like(x)]), y, rcond=None
    )[0]
    predicted = derivative * x + intercept
    residual = y - predicted
    slope_denominator = float(np.sum((x - float(np.mean(x))) ** 2))
    degrees_of_freedom = x.size - 2
    derivative_standard_error = (
        float(np.sqrt(
            float(np.sum(residual**2))
            / degrees_of_freedom
            / slope_denominator
        ))
        if degrees_of_freedom > 0
        and slope_denominator > np.finfo(float).eps
        else float("nan")
    )
    rmse = float(np.sqrt(np.mean(residual**2)))
    scale = max(float(np.mean(np.abs(y))), np.finfo(float).eps)
    total = float(np.sum((y - float(np.mean(y))) ** 2))
    r_squared = (
        1.0 - float(np.sum(residual**2)) / total
        if total > np.finfo(float).eps
        else float(1.0 if np.allclose(residual, 0.0) else 0.0)
    )
    noise_fraction = abs(float(intercept)) / max(
        float(np.median(np.abs(y))), np.finfo(float).eps
    )
    return {
        "derivative": float(derivative),
        "gain": abs(float(derivative)),
        "derivative_standard_error": derivative_standard_error,
        "intercept": float(intercept),
        "relative_rmse": rmse / scale,
        "r_squared": float(r_squared),
        "noise_fraction": float(noise_fraction),
        "num_scales": int(unique_x.size),
        "broadening": bool(derivative < 0.0),
        "resolved": bool(np.isfinite(derivative) and derivative != 0.0),
    }


def pooled_signed_response_fit(
    control_span_groups: list[np.ndarray],
    delta_beta_groups: list[np.ndarray],
    min_scales: int = 3,
) -> dict:
    """Fit one signed derivative with a separate intercept per probe replicate."""
    groups = []
    for raw_x, raw_y in zip(control_span_groups, delta_beta_groups):
        x = np.asarray(raw_x, dtype=float)
        y = np.asarray(raw_y, dtype=float)
        valid = np.isfinite(x) & np.isfinite(y) & (x > 0.0)
        x, y = x[valid], y[valid]
        if np.unique(np.round(x, decimals=18)).size >= int(min_scales):
            groups.append((x, y))
    if not groups:
        return signed_response_fit(np.array([]), np.array([]), min_scales)

    numerator = 0.0
    denominator = 0.0
    for x, y in groups:
        centered_x = x - float(np.mean(x))
        centered_y = y - float(np.mean(y))
        numerator += float(np.dot(centered_x, centered_y))
        denominator += float(np.dot(centered_x, centered_x))
    if denominator <= np.finfo(float).eps:
        return signed_response_fit(np.array([]), np.array([]), min_scales)

    derivative = numerator / denominator
    intercepts = [float(np.mean(y) - derivative * np.mean(x)) for x, y in groups]
    residual_parts = [
        y - (derivative * x + intercept)
        for (x, y), intercept in zip(groups, intercepts)
    ]
    residual = np.concatenate(residual_parts)
    observed = np.concatenate([y for _, y in groups])
    centered_total = float(sum(
        np.dot(y - float(np.mean(y)), y - float(np.mean(y))) for _, y in groups
    ))
    rss = float(np.dot(residual, residual))
    rmse = float(np.sqrt(np.mean(residual**2)))
    scale = max(float(np.mean(np.abs(observed))), np.finfo(float).eps)
    noise_fraction = float(np.median(np.abs(intercepts))) / max(
        float(np.median(np.abs(observed))), np.finfo(float).eps
    )
    degrees_of_freedom = observed.size - len(groups) - 1
    derivative_standard_error = (
        float(np.sqrt(rss / degrees_of_freedom / denominator))
        if degrees_of_freedom > 0 and denominator > np.finfo(float).eps
        else float("nan")
    )
    return {
        "derivative": float(derivative),
        "gain": abs(float(derivative)),
        "derivative_standard_error": derivative_standard_error,
        "intercepts": intercepts,
        "intercept": float(np.median(intercepts)),
        "relative_rmse": rmse / scale,
        "r_squared": (
            1.0 - rss / centered_total
            if centered_total > np.finfo(float).eps
            else float(1.0 if np.allclose(residual, 0.0) else 0.0)
        ),
        "noise_fraction": noise_fraction,
        "num_scales": int(min(
            np.unique(np.round(x, decimals=18)).size for x, _ in groups
        )),
        "num_replicates": len(groups),
        "broadening": bool(derivative < 0.0),
        "resolved": bool(np.isfinite(derivative) and derivative != 0.0),
    }


def pooled_quadratic_fisher_fit(
    delta_beta_groups: list[np.ndarray],
    symmetric_kl_groups: list[np.ndarray],
    min_abs_delta_beta: float = 1e-6,
    min_scales: int = 3,
) -> dict:
    """Fit a shared Fisher slope with a nonnegative floor per replicate.

    The objective is convex. Alternating the closed-form updates for the shared
    nonnegative slope and each replicate's nonnegative intercept solves the
    small nonnegative least-squares problem without an external optimizer.
    """
    groups = []
    for raw_db, raw_kl in zip(delta_beta_groups, symmetric_kl_groups):
        db = np.asarray(raw_db, dtype=float)
        kl = np.asarray(raw_kl, dtype=float)
        valid = (
            np.isfinite(db)
            & np.isfinite(kl)
            & (np.abs(db) >= float(min_abs_delta_beta))
            & (kl >= 0.0)
        )
        x = db[valid] ** 2
        y = 2.0 * kl[valid]
        if np.unique(np.round(x, decimals=18)).size >= int(min_scales):
            groups.append((x, y))
    if not groups:
        return {
            "fisher": float("nan"),
            "intercepts": [],
            "intercept": float("nan"),
            "relative_rmse": float("nan"),
            "r_squared": float("nan"),
            "noise_fraction": float("nan"),
            "num_scales": 0,
            "num_replicates": 0,
            "resolved": False,
        }

    denominator = float(sum(np.dot(x, x) for x, _ in groups))
    slope = max(
        0.0,
        float(sum(np.dot(x, y) for x, y in groups)) / max(
            denominator, np.finfo(float).eps
        ),
    )
    intercepts = np.zeros(len(groups), dtype=float)
    for _ in range(256):
        previous = slope
        intercepts = np.asarray([
            max(0.0, float(np.mean(y - slope * x))) for x, y in groups
        ])
        numerator = float(sum(
            np.dot(x, y - intercept) for (x, y), intercept in zip(groups, intercepts)
        ))
        slope = max(0.0, numerator / max(denominator, np.finfo(float).eps))
        if abs(slope - previous) <= 1e-12 * max(1.0, slope):
            break

    residual_parts = [
        y - (slope * x + intercept)
        for (x, y), intercept in zip(groups, intercepts)
    ]
    residual = np.concatenate(residual_parts)
    observed = np.concatenate([y for _, y in groups])
    rss = float(np.dot(residual, residual))
    centered_total = float(sum(
        np.dot(y - float(np.mean(y)), y - float(np.mean(y))) for _, y in groups
    ))
    rmse = float(np.sqrt(np.mean(residual**2)))
    scale = max(float(np.mean(observed)), np.finfo(float).eps)
    noise_fraction = float(np.median(intercepts)) / max(
        float(np.median(observed)), np.finfo(float).eps
    )
    return {
        "fisher": float(slope),
        "intercepts": [float(value) for value in intercepts],
        "intercept": float(np.median(intercepts)),
        "relative_rmse": rmse / scale,
        "r_squared": (
            1.0 - rss / centered_total
            if centered_total > np.finfo(float).eps
            else float(1.0 if np.allclose(residual, 0.0) else 0.0)
        ),
        "noise_fraction": noise_fraction,
        "num_scales": int(min(
            np.unique(np.round(x, decimals=18)).size for x, _ in groups
        )),
        "num_replicates": len(groups),
        "resolved": bool(np.isfinite(slope) and slope > 0.0),
    }


def fit_gamma(betas: list[float], fishers: list[float]) -> float:
    """Fit gamma from I(beta) ~ beta^{-gamma}: slope of log I vs log beta is -gamma."""
    lb = np.log(np.asarray(betas, dtype=float))
    li = np.log(np.asarray(fishers, dtype=float))
    A = np.vstack([lb, np.ones_like(lb)]).T
    slope, _ = np.linalg.lstsq(A, li, rcond=None)[0]
    return float(-slope)


# --------------------------------------------------------------------------- #
# GELR: attach the AdamW amplitude Lambda to gate transport Gamma.
# --------------------------------------------------------------------------- #
def gelr_effective_rates(
    gate_time_constants: np.ndarray,
    adamw_rates: np.ndarray,
) -> dict:
    """Attach bounded optimizer amplitudes to transport time scales.

    ``mu_q(ell) = Lambda_q(ell) Gamma_q(ell)`` is the manuscript's GELR
    factorization.  When ``Lambda`` is positive, bounded above, and bounded away
    from zero, its logarithm is ``O(1)`` in lag and therefore disappears from
    ``-log|mu_q(ell)| / ell``.  It changes the GELR amplitude, not the asymptotic
    temporal decay constant.  Consequently the GELR and transport time-scale
    spectra coincide under the sandwich assumption.

    ``adamw_rates`` should be the neuron-wise Rayleigh projections of the full
    optimizer preconditioner.  The returned normalized amplitudes are useful for
    finite-lag diagnostics; the Lambda range is the empirical sandwich check.
    """
    tau = np.asarray(gate_time_constants, dtype=float)
    lam = np.asarray(adamw_rates, dtype=float)
    if tau.shape != lam.shape:
        raise ValueError("gate_time_constants and adamw_rates must align")
    if np.any(~np.isfinite(tau)) or np.any(tau <= 0.0):
        raise ValueError("gate_time_constants must be finite and positive")
    if np.any(~np.isfinite(lam)) or np.any(lam <= 0.0):
        raise ValueError("adamw_rates must be finite and positive")
    lam = np.clip(lam, 1e-12, None)
    lam_norm = lam / float(np.exp(np.mean(np.log(lam))))
    return {
        "tau_gelr": tau.copy(),
        "gelr_amplitude": lam_norm,
        "lambda_min": float(lam.min()),
        "lambda_max": float(lam.max()),
        "lambda_ratio": float(lam.max() / lam.min()),
    }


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


# --------------------------------------------------------------------------- #
# Distributional sensitivity I(beta) = F_{beta beta} of the spectral law.
# --------------------------------------------------------------------------- #
def spectral_fisher_varlog(tau: np.ndarray, tau_min: float) -> float:
    """Canonical-tail estimate of the beta-channel Fisher information.

    The stationary spectral law is (truncated) Pareto, p(tau) ~ tau^{-1-beta}, i.e.
    an exponential family in y = log(tau/tau_min) with natural parameter beta. For
    an exponential family the Fisher information of the natural parameter is the
    variance of the sufficient statistic, so

        I(beta) = Var_p(y),   y = log(tau/tau_min),

    estimated here as the sample variance of log(tau/tau_min) over the spectrum.
    For a general measured center law, the same expression is exactly the Fisher
    information of the explicitly declared exponential-tilt section

        d rho_delta(tau) proportional to exp(-delta log tau) d rho_0(tau).

    It is not, without further assumptions, the Fisher information of an arbitrary
    physical control-space route. Paired local KL responses estimate that separate
    route-specific object.
    Unlike a KL/(d beta)^2 estimate, this has no small-d-beta blow-up and is stable
    on modest spectra. It increases as beta -> 0 (broader spectrum) and SATURATES at
    the truncation value c^2/12 (c = log(tau_max/tau_min)); the unbounded beta^{-2}
    divergence is the large-tau_max limit (see truncated_pareto_fisher)."""
    t = np.asarray(tau, dtype=float)
    t = t[t > 0]
    if t.size < 2:
        raise ValueError("need at least two positive tau samples")
    y = np.log(t / float(tau_min))
    return float(np.var(y))


def truncated_pareto_fisher(beta: float, tau_min: float, tau_max: float) -> float:
    """Closed-form Fisher information I(beta)=Var(y) of the truncated-Pareto spectral
    law on tau in [tau_min, tau_max] (y = log(tau/tau_min) on [0, c]):

        I(beta) = 1/beta^2 - c^2 e^{-beta c} / (1 - e^{-beta c})^2,   c = log(tau_max/tau_min).

    This is the theoretical curve the empirical Var(log tau) should track. It -> 1/beta^2
    (the beta^{-gamma} divergence, gamma=2) for beta c >> 1, and saturates at c^2/12 as
    beta -> 0 (the finite-tau_max truncation cuts off the divergence)."""
    c = math.log(float(tau_max) / float(tau_min))
    x = float(beta) * c
    if x < 1e-6:
        return c * c / 12.0
    e = math.exp(-x)
    return 1.0 / (beta * beta) - (c * c * e) / (1.0 - e) ** 2


def truncated_pareto_information_ratio(beta: float, tau_min: float, tau_max: float) -> float:
    """Ratio of finite-support Fisher information to the untruncated ``1/beta^2``.

    The controlling dimensionless variable is ``x = beta log(tau_max/tau_min)``.
    A ratio near one indicates negligible truncation; it tends to zero when the
    broadening edge is observed on fixed finite support.
    """
    if beta <= 0.0:
        raise ValueError("beta must be positive")
    return float(truncated_pareto_fisher(beta, tau_min, tau_max) * beta * beta)
