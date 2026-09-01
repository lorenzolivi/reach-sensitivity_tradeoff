"""Statistical instruments for the unified Experiment 2 campaign.

The functions in this module are pure NumPy.  Simulation code is responsible
for producing stationary spectral-law samples and tangent-growth estimates;
these helpers turn those persisted measurements into the scalar Fisher, control
chart FIM, and Lyapunov-crossing diagnostics used by Experiment 2.

Two divergence conventions are deliberately kept distinct:

* ``average symmetric KL`` obeys ``2 D_sym = u.T F u + o(||u||^2)``;
* the Berisha--Hero ``D_alpha`` estimator obeys the same local normalization,
  so the quadratic response is always recorded as ``q = 2 D``.

Keeping the factor of two explicit prevents a harmless slope convention from
silently changing determinant-level quantities.
"""

from __future__ import annotations

import math

import numpy as np


def friedman_rafsky_divergence_1d(
    first: np.ndarray,
    second: np.ndarray,
) -> dict:
    """Estimate the Berisha--Hero ``D_alpha`` divergence in one dimension.

    In one dimension the Euclidean minimum spanning tree is the chain joining
    adjacent sorted observations.  The Friedman--Rafsky statistic is therefore
    just the number of adjacent edges whose sample labels differ.  For sample
    sizes ``n_p`` and ``n_q``, Eq. (4) of Berisha and Hero (2015) gives

    ``D_hat = 1 - C (n_p + n_q) / (2 n_p n_q)``.

    The finite-sample estimate can be slightly negative under the null.  Both
    the raw value and its nonnegative projection are returned; FIM fitting uses
    the latter while the raw value remains available for resolution audits.
    """
    a = np.asarray(first, dtype=float).reshape(-1)
    b = np.asarray(second, dtype=float).reshape(-1)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if a.size < 2 or b.size < 2:
        raise ValueError("need at least two finite samples from each law")

    values = np.concatenate([a, b])
    labels = np.concatenate([
        np.zeros(a.size, dtype=np.int8),
        np.ones(b.size, dtype=np.int8),
    ])
    # Stable sorting makes exact ties deterministic.  Continuous laws have a
    # unique MST almost surely; tie incidence is reported so callers can gate a
    # quantized observation law rather than trusting the arbitrary tie order.
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    sorted_labels = labels[order]
    cross_edges = int(np.count_nonzero(sorted_labels[1:] != sorted_labels[:-1]))
    raw = 1.0 - cross_edges * (a.size + b.size) / (2.0 * a.size * b.size)
    tie_fraction = float(
        np.count_nonzero(np.diff(sorted_values) == 0.0)
        / max(1, sorted_values.size - 1)
    )
    return {
        "divergence": float(max(0.0, raw)),
        "divergence_raw": float(raw),
        "quadratic_response": float(2.0 * max(0.0, raw)),
        "cross_edges": cross_edges,
        "n_first": int(a.size),
        "n_second": int(b.size),
        "tie_fraction": tie_fraction,
        "convention": "berisha_hero_D_alpha; q=2D_alpha",
    }


def _quadratic_design(displacements: np.ndarray) -> np.ndarray:
    """Design matrix satisfying ``design @ vech(F) = u.T F u``."""
    u = np.asarray(displacements, dtype=float)
    if u.ndim != 2 or u.shape[1] < 1:
        raise ValueError("displacements must be an M by d matrix")
    columns = [u[:, index] ** 2 for index in range(u.shape[1])]
    columns.extend(
        2.0 * u[:, left] * u[:, right]
        for left in range(u.shape[1])
        for right in range(left + 1, u.shape[1])
    )
    return np.column_stack(columns)


def _vector_to_symmetric(values: np.ndarray, dimension: int) -> np.ndarray:
    matrix = np.zeros((dimension, dimension), dtype=float)
    offset = 0
    for index in range(dimension):
        matrix[index, index] = values[offset]
        offset += 1
    for left in range(dimension):
        for right in range(left + 1, dimension):
            matrix[left, right] = matrix[right, left] = values[offset]
            offset += 1
    return matrix


def fit_psd_fisher_matrix(
    displacements: np.ndarray,
    divergences: np.ndarray,
    *,
    minimum_directions: int | None = None,
) -> dict:
    """Reconstruct a local control-chart FIM from nonparametric divergences.

    The unconstrained Berisha--Hero least-squares estimate is projected onto the
    positive-semidefinite cone by clipping negative eigenvalues.  This is not a
    substitute for their semidefinite program, but it is deterministic,
    dependency-free, and exposes the projection size as a binding diagnostic.
    """
    u = np.asarray(displacements, dtype=float)
    d = int(u.shape[1]) if u.ndim == 2 else 0
    divergence = np.asarray(divergences, dtype=float).reshape(-1)
    if u.ndim != 2 or d < 1 or u.shape[0] != divergence.size:
        raise ValueError("displacements and divergences must align")
    valid = np.all(np.isfinite(u), axis=1) & np.isfinite(divergence) & (divergence >= 0.0)
    u = u[valid]
    divergence = divergence[valid]
    design = _quadratic_design(u) if u.size else np.empty((0, d * (d + 1) // 2))
    required = int(minimum_directions or d * (d + 1) // 2)
    design_rank = int(np.linalg.matrix_rank(design)) if design.size else 0
    if u.shape[0] < required or design_rank < d * (d + 1) // 2:
        return {
            "matrix": np.full((d, d), np.nan),
            "unconstrained_matrix": np.full((d, d), np.nan),
            "eigenvalues": np.full(d, np.nan),
            "determinant": float("nan"),
            "log_determinant": float("nan"),
            "relative_rmse": float("nan"),
            "leave_one_out_relative_rmse": float("nan"),
            "psd_projection_relative_change": float("nan"),
            "design_rank": design_rank,
            "num_directions": int(u.shape[0]),
            "resolved": False,
        }

    q = 2.0 * divergence
    vector = np.linalg.lstsq(design, q, rcond=None)[0]
    raw_matrix = _vector_to_symmetric(vector, d)
    raw_matrix = 0.5 * (raw_matrix + raw_matrix.T)
    raw_eigenvalues, eigenvectors = np.linalg.eigh(raw_matrix)
    projected_eigenvalues = np.clip(raw_eigenvalues, 0.0, None)
    matrix = (eigenvectors * projected_eigenvalues) @ eigenvectors.T

    predicted = np.einsum("mi,ij,mj->m", u, matrix, u)
    residual = q - predicted
    scale = max(float(np.sqrt(np.mean(q * q))), np.finfo(float).eps)
    relative_rmse = float(np.sqrt(np.mean(residual * residual)) / scale)

    loo_errors = []
    if u.shape[0] > design.shape[1]:
        for held_out in range(u.shape[0]):
            keep = np.arange(u.shape[0]) != held_out
            if np.linalg.matrix_rank(design[keep]) < design.shape[1]:
                continue
            held_vector = np.linalg.lstsq(design[keep], q[keep], rcond=None)[0]
            held_matrix = _vector_to_symmetric(held_vector, d)
            held_eig, held_vec = np.linalg.eigh(0.5 * (held_matrix + held_matrix.T))
            held_psd = (held_vec * np.clip(held_eig, 0.0, None)) @ held_vec.T
            prediction = float(u[held_out] @ held_psd @ u[held_out])
            loo_errors.append(float(q[held_out] - prediction))
    loo_rmse = (
        float(np.sqrt(np.mean(np.square(loo_errors))) / scale)
        if loo_errors else float("nan")
    )

    raw_norm = max(float(np.linalg.norm(raw_matrix, ord="fro")), np.finfo(float).eps)
    projection_change = float(np.linalg.norm(matrix - raw_matrix, ord="fro") / raw_norm)
    eigenvalues = np.linalg.eigvalsh(matrix)
    determinant = float(np.prod(eigenvalues))
    log_determinant = (
        float(np.sum(np.log(eigenvalues)))
        if np.all(eigenvalues > 0.0) else float("-inf")
    )
    return {
        "matrix": matrix,
        "unconstrained_matrix": raw_matrix,
        "eigenvalues": eigenvalues,
        "determinant": determinant,
        "log_determinant": log_determinant,
        "relative_rmse": relative_rmse,
        "leave_one_out_relative_rmse": loo_rmse,
        "psd_projection_relative_change": projection_change,
        "design_rank": design_rank,
        "num_directions": int(u.shape[0]),
        "resolved": bool(np.all(np.isfinite(matrix))),
    }


def lyapunov_crossing_equivalence(
    betas: np.ndarray,
    exponents: np.ndarray,
    standard_errors: np.ndarray,
    *,
    target: float = 1.0,
    margin: float = 0.08,
    bootstrap: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> dict:
    """Fit the zero crossing and test equivalence to a declared target.

    Uncertainty is propagated by a parametric bootstrap using the independently
    measured trajectory-level standard errors.  The result supports the upper
    boundary reduction only when the entire crossing interval lies inside the
    equivalence band and the fitted orientation is positive.
    """
    beta = np.asarray(betas, dtype=float).reshape(-1)
    chi = np.asarray(exponents, dtype=float).reshape(-1)
    se = np.asarray(standard_errors, dtype=float).reshape(-1)
    valid = np.isfinite(beta) & np.isfinite(chi) & np.isfinite(se) & (se >= 0.0)
    beta, chi, se = beta[valid], chi[valid], se[valid]
    if beta.size < 3 or float(np.ptp(beta)) <= 0.0:
        return {
            "slope": float("nan"),
            "crossing_beta": float("nan"),
            "crossing_ci": None,
            "equivalence_band": [float(target - margin), float(target + margin)],
            "orientation_valid": False,
            "equivalent": False,
            "resolved": False,
        }

    design = np.column_stack([beta, np.ones_like(beta)])
    slope, intercept = np.linalg.lstsq(design, chi, rcond=None)[0]
    crossing = float(-intercept / slope) if abs(slope) > np.finfo(float).eps else float("nan")
    rng = np.random.default_rng(seed)
    crossings = []
    for _ in range(max(0, int(bootstrap))):
        sampled = chi + rng.normal(0.0, se)
        sampled_slope, sampled_intercept = np.linalg.lstsq(design, sampled, rcond=None)[0]
        if sampled_slope > np.finfo(float).eps:
            value = float(-sampled_intercept / sampled_slope)
            if math.isfinite(value):
                crossings.append(value)
    if crossings:
        alpha = (1.0 - float(confidence)) / 2.0
        ci = [
            float(np.quantile(crossings, alpha)),
            float(np.quantile(crossings, 1.0 - alpha)),
        ]
    else:
        ci = None
    lower, upper = float(target - margin), float(target + margin)
    orientation = bool(slope > 0.0)
    equivalent = bool(
        orientation and ci is not None and ci[0] >= lower and ci[1] <= upper
    )
    return {
        "slope": float(slope),
        "intercept": float(intercept),
        "crossing_beta": crossing,
        "crossing_ci": ci,
        "equivalence_band": [lower, upper],
        "orientation_valid": orientation,
        "equivalent": equivalent,
        "num_points": int(beta.size),
        "num_bootstrap_crossings": int(len(crossings)),
        "resolved": bool(math.isfinite(crossing) and ci is not None),
    }
