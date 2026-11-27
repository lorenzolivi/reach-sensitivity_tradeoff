"""Statistical instruments for the unified Experiment 2 campaign.

The functions in this module are pure NumPy.  Simulation code is responsible
for producing stationary spectral-law samples and tangent-growth estimates;
these helpers turn those persisted measurements into the scalar Fisher, control
chart FIM, and Lyapunov-crossing diagnostics used by Experiment 2.

Two divergence conventions are deliberately kept distinct:

* ``average symmetric KL`` obeys ``2 D_sym = u.T F u + o(||u||^2)``;
* the Berisha--Hero ``D_alpha`` used here obeys
  ``D_alpha = alpha * (1-alpha) * u.T F u + o(||u||^2)``. Here ``alpha``
  is the sample-mixture fraction, not the model's jump-tail index. Thus its
  quadratic response is ``D_alpha / (alpha * (1-alpha))`` and, for the
  balanced samples used by Experiment 2, ``q = 4 D_alpha``.

Keeping the normalization explicit prevents a harmless slope convention from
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
    alpha = float(a.size / (a.size + b.size))
    normalization = alpha * (1.0 - alpha)
    divergence = float(max(0.0, raw))
    return {
        "divergence": divergence,
        "divergence_raw": float(raw),
        "quadratic_response": float(divergence / normalization),
        "quadratic_response_raw": float(raw / normalization),
        "sample_fraction_alpha": alpha,
        "sample_fraction": alpha,
        "local_metric_normalization": normalization,
        "cross_edges": cross_edges,
        "n_first": int(a.size),
        "n_second": int(b.size),
        "tie_fraction": tie_fraction,
        "convention": (
            "berisha_hero_D_alpha; "
            "q=D_alpha/[alpha*(1-alpha)]; balanced q=4D_alpha"
        ),
    }


def _trapezoid_weights(grid: np.ndarray) -> np.ndarray:
    """Positive quadrature weights for a strictly increasing 1D grid."""
    x = np.asarray(grid, dtype=float).reshape(-1)
    if x.size < 3 or np.any(~np.isfinite(x)) or np.any(np.diff(x) <= 0.0):
        raise ValueError("grid must contain at least three increasing finite values")
    weights = np.empty_like(x)
    weights[0] = 0.5 * (x[1] - x[0])
    weights[-1] = 0.5 * (x[-1] - x[-2])
    weights[1:-1] = 0.5 * (x[2:] - x[:-2])
    return weights


def _normalized_density_rows(
    densities: np.ndarray,
    weights: np.ndarray,
    *,
    name: str,
) -> np.ndarray:
    values = np.asarray(densities, dtype=float)
    if values.ndim == 1:
        values = values[None, :]
    if values.ndim != 2 or values.shape[1] != weights.size:
        raise ValueError(f"{name} must have one column per grid point")
    if np.any(~np.isfinite(values)) or np.any(values < 0.0):
        raise ValueError(f"{name} must contain finite nonnegative densities")
    masses = values @ weights
    if np.any(~np.isfinite(masses)) or np.any(masses <= 0.0):
        raise ValueError(f"every row of {name} must have positive mass")
    return values / masses[:, None]


def _fisher_matrix_diagnostics(matrix: np.ndarray, tolerance: float) -> dict:
    """Keep signed eigenvalues: an indefinite estimate is not a resolved FIM."""
    if not math.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("rank_relative_tolerance must be finite and positive")
    eigenvalues = np.linalg.eigvalsh(matrix)
    threshold = tolerance * max(float(np.max(np.abs(eigenvalues))), np.finfo(float).eps)
    positive_definite = bool(np.all(eigenvalues > threshold))
    return {
        "eigenvalues": eigenvalues,
        "determinant": float(np.linalg.det(matrix)),
        "log_determinant": (
            float(np.sum(np.log(eigenvalues))) if positive_definite
            else float("nan") if np.any(eigenvalues < -threshold) else float("-inf")
        ),
        "condition_number": (
            float(eigenvalues[-1] / eigenvalues[0]) if positive_definite else float("inf")
        ),
        "numerical_rank": int(np.count_nonzero(np.abs(eigenvalues) > threshold)),
        "negative_eigenvalues": int(np.count_nonzero(eigenvalues < -threshold)),
        "rank_threshold": float(threshold),
        "positive_definite": positive_definite,
    }


def independent_score_cross_gram(
    grid: np.ndarray,
    sqrt_derivatives_a: np.ndarray,
    sqrt_derivatives_b: np.ndarray,
    *,
    rank_relative_tolerance: float = 1e-8,
) -> dict:
    """Symmetrized cross-Gram of independently estimated sqrt-density gradients.

    The two banks must use independent measurement noise and the same frozen
    grid, smoothing, steps and support. Dependence among coordinates within a
    bank is allowed. Independence cannot be certified from the arrays alone.
    The cross product removes the self-Gram's noise covariance term in
    expectation, NOT smoothing or finite-difference bias. It need not be PSD;
    negative eigenvalues are retained, not clipped to create a determinant.
    """
    weights = _trapezoid_weights(grid)
    first = np.asarray(sqrt_derivatives_a, dtype=float)
    second = np.asarray(sqrt_derivatives_b, dtype=float)
    if (first.ndim != 2 or first.shape != second.shape
            or first.shape[0] == 0 or first.shape[1] != weights.size):
        raise ValueError("derivative banks must have equal nonempty d-by-grid shape")
    if np.any(~np.isfinite(first)) or np.any(~np.isfinite(second)):
        raise ValueError("derivative banks must be finite")
    product = (first * weights) @ second.T
    matrix = 2.0 * (product + product.T)
    self_mean = 2.0 * ((first * weights) @ first.T + (second * weights) @ second.T)
    difference = first - second
    noise_matrix = 2.0 * ((difference * weights) @ difference.T)
    diagnostics = _fisher_matrix_diagnostics(matrix, float(rank_relative_tolerance))
    return {
        "matrix": matrix,
        "self_gram_mean": self_mean,
        "self_minus_cross": noise_matrix,
        "relative_noise_correction": float(
            np.linalg.norm(noise_matrix, ord="fro")
            / max(float(np.linalg.norm(self_mean, ord="fro")), np.finfo(float).eps)
        ),
        **diagnostics,
        "dimension": int(first.shape[0]),
        "resolved": bool(diagnostics["positive_definite"]),
        "claim_ready": False,
        "independent_bank_sampling_required": True,
        "bias_correction_scope": "independent noise covariance only; smoothing and locality bias remain",
        "convention": "4 * sym integral[g_A g_B.T]; g = d sqrt(p); raw eigenvalues",
    }


def univariate_density_score_fisher(
    grid: np.ndarray,
    center_density: np.ndarray,
    minus_densities: np.ndarray,
    plus_densities: np.ndarray,
    coordinate_steps: np.ndarray,
    *,
    density_floor_fraction: float = 1e-10,
    rank_relative_tolerance: float = 1e-8,
) -> dict:
    """Estimate a multivariate control FIM from scalar observation laws.

    The observation variable is one-dimensional, but the parameter vector may
    have arbitrary dimension ``d``.  For each control coordinate this function
    consumes densities at ``theta - h_i e_i`` and ``theta + h_i e_i``.  It
    estimates all entries simultaneously through the square-root-density
    identity

    ``F_ij = 4 integral d_i sqrt(p) d_j sqrt(p) dx``.

    The resulting matrix is a Gram matrix and is therefore positive
    semidefinite without eigenvalue clipping.  A direct density-derivative
    calculation is returned as a stability diagnostic.  This implements the
    centered-density strategy studied by Har-Shemesh et al. (2016), while the
    square-root form avoids division by a very small center density.
    """
    x = np.asarray(grid, dtype=float).reshape(-1)
    weights = _trapezoid_weights(x)
    center_rows = _normalized_density_rows(
        np.asarray(center_density, dtype=float), weights, name="center_density"
    )
    if center_rows.shape[0] != 1:
        raise ValueError("center_density must describe exactly one law")
    center = center_rows[0]
    minus = _normalized_density_rows(
        np.asarray(minus_densities, dtype=float), weights, name="minus_densities"
    )
    plus = _normalized_density_rows(
        np.asarray(plus_densities, dtype=float), weights, name="plus_densities"
    )
    steps = np.asarray(coordinate_steps, dtype=float).reshape(-1)
    if minus.shape != plus.shape:
        raise ValueError("minus_densities and plus_densities must have equal shape")
    if minus.shape[0] != steps.size:
        raise ValueError("one plus/minus density pair is required per coordinate")
    if steps.size == 0 or np.any(~np.isfinite(steps)) or np.any(steps <= 0.0):
        raise ValueError("coordinate_steps must be finite and positive")
    if not (0.0 <= float(density_floor_fraction) < 1.0):
        raise ValueError("density_floor_fraction must lie in [0, 1)")
    if float(rank_relative_tolerance) <= 0.0:
        raise ValueError("rank_relative_tolerance must be positive")

    denominator = 2.0 * steps[:, None]
    sqrt_derivatives = (np.sqrt(plus) - np.sqrt(minus)) / denominator
    matrix = 4.0 * ((sqrt_derivatives * weights) @ sqrt_derivatives.T)
    matrix = 0.5 * (matrix + matrix.T)

    density_derivatives = (plus - minus) / denominator
    floor = float(density_floor_fraction) * float(np.max(center))
    retained = center > max(floor, 0.0)
    retained_mass = float(np.dot(center[retained], weights[retained]))
    if np.any(retained):
        scaled = density_derivatives[:, retained] * np.sqrt(
            weights[retained] / center[retained]
        )
        density_matrix = scaled @ scaled.T
        density_matrix = 0.5 * (density_matrix + density_matrix.T)
    else:
        density_matrix = np.full_like(matrix, np.nan)

    diagnostics = _fisher_matrix_diagnostics(matrix, float(rank_relative_tolerance))
    density_scale = max(float(np.linalg.norm(matrix, ord="fro")), np.finfo(float).eps)
    representation_difference = (
        float(np.linalg.norm(matrix - density_matrix, ord="fro") / density_scale)
        if np.all(np.isfinite(density_matrix)) else float("nan")
    )
    score_integrals = density_derivatives @ weights
    return {
        "matrix": matrix,
        "density_derivative_matrix": density_matrix,
        "sqrt_density_derivatives": sqrt_derivatives,
        **diagnostics,
        "dimension": int(steps.size),
        "number_unique_entries": int(steps.size * (steps.size + 1) // 2),
        "required_laws_per_radius": int(1 + 2 * steps.size),
        "coordinate_steps": steps,
        "retained_center_mass": retained_mass,
        "excluded_center_mass": float(max(0.0, 1.0 - retained_mass)),
        "maximum_absolute_score_integral": float(np.max(np.abs(score_integrals))),
        "representation_relative_difference": representation_difference,
        "resolved": bool(np.all(np.isfinite(matrix))),
        "claim_ready": False,
        "score_noise_bias_checked": False,
        "convention": (
            "scalar observation law; multivariate control score Gram; "
            "F_ij=4*integral[d_i sqrt(p)*d_j sqrt(p)]"
        ),
    }


def _gaussian_kde_density_1d(
    samples: np.ndarray,
    grid: np.ndarray,
    bandwidth: float,
    bounds: tuple[float, float],
    *,
    reflect: bool,
    chunk_size: int = 2048,
) -> np.ndarray:
    values = np.asarray(samples, dtype=float).reshape(-1)
    values = values[np.isfinite(values)]
    if values.size < 2:
        raise ValueError("each law needs at least two finite samples")
    x = np.asarray(grid, dtype=float).reshape(-1)
    lo, hi = map(float, bounds)
    if np.any(values < lo) or np.any(values > hi):
        raise ValueError("all samples must lie inside the fixed support")
    normalizer = float(bandwidth) * math.sqrt(2.0 * math.pi) * values.size
    density = np.zeros(x.size, dtype=float)
    for start in range(0, values.size, int(chunk_size)):
        sample = values[start:start + int(chunk_size)]
        standardized = (x[:, None] - sample[None, :]) / float(bandwidth)
        density += np.sum(np.exp(-0.5 * standardized**2), axis=1)
        if reflect:
            lower = 2.0 * lo - sample
            upper = 2.0 * hi - sample
            z_lower = (x[:, None] - lower[None, :]) / float(bandwidth)
            z_upper = (x[:, None] - upper[None, :]) / float(bandwidth)
            density += np.sum(np.exp(-0.5 * z_lower**2), axis=1)
            density += np.sum(np.exp(-0.5 * z_upper**2), axis=1)
    return density / normalizer


def estimate_univariate_control_fisher(
    center_samples: np.ndarray,
    minus_samples: list[np.ndarray] | tuple[np.ndarray, ...],
    plus_samples: list[np.ndarray] | tuple[np.ndarray, ...],
    coordinate_steps: np.ndarray,
    *,
    bounds: tuple[float, float],
    grid_size: int = 512,
    bandwidth: float | None = None,
    reflect: bool = True,
    density_floor_fraction: float = 1e-10,
    rank_relative_tolerance: float = 1e-8,
) -> dict:
    """KDE front end for :func:`univariate_density_score_fisher`.

    One fixed support, grid, and bandwidth are shared by the center and every
    perturbation branch.  This prevents estimator changes from being mistaken
    for control derivatives.  Uncertainty must be computed across independent
    trained-network seeds; neurons and time samples are within-seed density
    measurements, not inferential replicates.
    """
    steps = np.asarray(coordinate_steps, dtype=float).reshape(-1)
    minus_list = [np.asarray(values, dtype=float).reshape(-1) for values in minus_samples]
    plus_list = [np.asarray(values, dtype=float).reshape(-1) for values in plus_samples]
    if len(minus_list) != steps.size or len(plus_list) != steps.size:
        raise ValueError("one plus/minus sample law is required per coordinate")
    center = np.asarray(center_samples, dtype=float).reshape(-1)
    laws = [center, *minus_list, *plus_list]
    laws = [values[np.isfinite(values)] for values in laws]
    if any(values.size < 2 for values in laws):
        raise ValueError("every law needs at least two finite samples")
    lo, hi = map(float, bounds)
    if not hi > lo:
        raise ValueError("bounds must have positive width")
    if int(grid_size) < 32:
        raise ValueError("grid_size must be at least 32")
    if any(np.any(values < lo) or np.any(values > hi) for values in laws):
        raise ValueError("all samples must lie inside the fixed support")
    grid = np.linspace(lo, hi, int(grid_size))
    if bandwidth is None:
        pooled = np.concatenate(laws)
        spread = float(np.std(pooled, ddof=1))
        q25, q75 = np.quantile(pooled, [0.25, 0.75])
        robust = float((q75 - q25) / 1.349)
        scale_candidates = [value for value in (spread, robust) if value > 0.0]
        scale = min(scale_candidates) if scale_candidates else (hi - lo) / 6.0
        n_eff = min(values.size for values in laws)
        grid_step = (hi - lo) / (int(grid_size) - 1)
        bandwidth = max(0.9 * scale * n_eff ** (-0.2), 1.5 * grid_step)
    bandwidth = float(bandwidth)
    if not math.isfinite(bandwidth) or bandwidth <= 0.0:
        raise ValueError("bandwidth must be finite and positive")

    densities = [
        _gaussian_kde_density_1d(
            values, grid, bandwidth, (lo, hi), reflect=bool(reflect)
        )
        for values in laws
    ]
    result = univariate_density_score_fisher(
        grid,
        densities[0],
        np.asarray(densities[1:1 + steps.size]),
        np.asarray(densities[1 + steps.size:]),
        steps,
        density_floor_fraction=density_floor_fraction,
        rank_relative_tolerance=rank_relative_tolerance,
    )
    result.update({
        "grid": grid,
        "bandwidth": bandwidth,
        "bounds": [lo, hi],
        "boundary_reflection": bool(reflect),
        "sample_counts": [int(values.size) for values in laws],
        "density_estimator": "fixed-support common-bandwidth Gaussian KDE",
    })
    return result


def estimate_cross_fitted_control_fisher(
    center_samples_a: np.ndarray,
    minus_samples_a: list[np.ndarray] | tuple[np.ndarray, ...],
    plus_samples_a: list[np.ndarray] | tuple[np.ndarray, ...],
    center_samples_b: np.ndarray,
    minus_samples_b: list[np.ndarray] | tuple[np.ndarray, ...],
    plus_samples_b: list[np.ndarray] | tuple[np.ndarray, ...],
    coordinate_steps: np.ndarray,
    *,
    bounds: tuple[float, float],
    bandwidth: float,
    grid_size: int = 512,
    reflect: bool = True,
    density_floor_fraction: float = 1e-10,
    rank_relative_tolerance: float = 1e-8,
) -> dict:
    """Independent-bank KDE cross-Gram; all nuisance settings are frozen externally.

    ``bandwidth`` is required: selecting it jointly on A and B would couple
    their noise. Independent trajectories/replicas supply the two banks, not a
    random split of correlated neurons or adjacent snapshots. Splitting whole
    networks changes the target to a population-law FIM unless the banks share
    the same conditioned network state. The sampling design must declare which
    law is being estimated. Whole independent banks are the uncertainty units.

    Bounds are shared, out-of-support samples are rejected, and the Gaussian
    KDE is normalized on that interval, optionally with boundary reflection.
    This estimates the declared support-conditioned law, not omitted tail mass.
    """
    if bandwidth is None or not math.isfinite(float(bandwidth)) or float(bandwidth) <= 0.0:
        raise ValueError("a finite positive independently calibrated bandwidth is required")
    estimates = [
        estimate_univariate_control_fisher(
            center, minus, plus, coordinate_steps, bounds=bounds,
            bandwidth=float(bandwidth), grid_size=grid_size, reflect=reflect,
            density_floor_fraction=density_floor_fraction,
            rank_relative_tolerance=rank_relative_tolerance,
        )
        for center, minus, plus in (
            (center_samples_a, minus_samples_a, plus_samples_a),
            (center_samples_b, minus_samples_b, plus_samples_b),
        )
    ]
    first, second = estimates
    result = independent_score_cross_gram(
        first["grid"], first["sqrt_density_derivatives"],
        second["sqrt_density_derivatives"],
        rank_relative_tolerance=rank_relative_tolerance,
    )
    result.update({
        "grid": first["grid"],
        "coordinate_steps": first["coordinate_steps"],
        "bandwidth": float(bandwidth),
        "bounds": first["bounds"],
        "boundary_reflection": bool(reflect),
        "density_floor_fraction": float(density_floor_fraction),
        "sample_counts_by_bank": [item["sample_counts"] for item in estimates],
        "required_law_settings_per_radius": first["required_laws_per_radius"],
        "required_independent_banks": 2,
        "representation_relative_difference_by_bank": [
            item["representation_relative_difference"] for item in estimates
        ],
        "excluded_center_mass_by_bank": [item["excluded_center_mass"] for item in estimates],
        "density_estimator": "fixed-support common-bandwidth Gaussian KDE; independent-bank cross-Gram",
        "tail_policy": "reject out-of-support observations; normalize KDE on fixed bounds",
    })
    return result


def recover_latent_control_fisher(
    accessible_fisher: np.ndarray,
    omega_jacobian: np.ndarray,
    *,
    maximum_condition_number: float,
    rank_relative_tolerance: float = 1e-8,
    law_factors_through_omega: bool = False,
) -> dict:
    """Recover ``F_omega`` from ``F_theta = J.T F_omega J`` when identified.

    ``omega_jacobian`` is ``J = d omega / d theta`` and has shape
    ``(d_omega, d_theta)``.  Recovery is unique on the mesoscopic control space
    only when ``d_theta >= d_omega`` and ``J`` has full row rank.  The condition
    number gate is binding because inversion otherwise amplifies calibration
    error into an apparently large determinant. The caller must independently
    justify that theta changes the law only through omega. A calibrated full-
    rank Jacobian cannot establish that model assumption on its own.
    """
    fisher_theta = np.asarray(accessible_fisher, dtype=float)
    jacobian = np.asarray(omega_jacobian, dtype=float)
    if fisher_theta.ndim != 2 or fisher_theta.shape[0] != fisher_theta.shape[1]:
        raise ValueError("accessible_fisher must be square")
    if jacobian.ndim != 2 or jacobian.shape[1] != fisher_theta.shape[0]:
        raise ValueError(
            "omega_jacobian columns must match accessible_fisher dimension"
        )
    if np.any(~np.isfinite(fisher_theta)) or np.any(~np.isfinite(jacobian)):
        raise ValueError("accessible_fisher and omega_jacobian must be finite")
    if float(maximum_condition_number) <= 1.0:
        raise ValueError("maximum_condition_number must exceed one")
    if float(rank_relative_tolerance) <= 0.0:
        raise ValueError("rank_relative_tolerance must be positive")

    d_omega, d_theta = jacobian.shape
    singular_values = np.linalg.svd(jacobian, compute_uv=False)
    largest = float(singular_values[0]) if singular_values.size else 0.0
    threshold = float(rank_relative_tolerance) * max(
        largest, np.finfo(float).eps
    )
    rank = int(np.count_nonzero(singular_values > threshold))
    condition = (
        float(singular_values[0] / singular_values[-1])
        if singular_values.size >= d_omega
        and singular_values[-1] > threshold
        else float("inf")
    )
    identified = bool(
        law_factors_through_omega
        and d_theta >= d_omega
        and rank == d_omega
        and math.isfinite(condition)
        and condition <= float(maximum_condition_number)
    )
    if not identified:
        return {
            "matrix": np.full((d_omega, d_omega), np.nan),
            "eigenvalues": np.full(d_omega, np.nan),
            "determinant": float("nan"),
            "log_determinant": float("nan"),
            "jacobian_rank": rank,
            "jacobian_condition_number": condition,
            "omega_dimension": int(d_omega),
            "accessible_dimension": int(d_theta),
            "identified": False,
            "resolved": False,
            "law_factorization_declared": bool(law_factors_through_omega),
        }

    # R is a right inverse of J: J @ R = I. Therefore R.T F_theta R = F_omega.
    right_inverse = np.linalg.pinv(jacobian, rcond=float(rank_relative_tolerance))
    matrix = right_inverse.T @ fisher_theta @ right_inverse
    matrix = 0.5 * (matrix + matrix.T)
    eigenvalues = np.linalg.eigvalsh(matrix)
    positive_definite = bool(np.all(eigenvalues > 0.0))
    determinant = float(np.linalg.det(matrix))
    return {
        "matrix": matrix,
        "eigenvalues": eigenvalues,
        "determinant": determinant,
        "log_determinant": (
            float(np.sum(np.log(eigenvalues)))
            if positive_definite else float("-inf")
        ),
        "jacobian_rank": rank,
        "jacobian_condition_number": condition,
        "omega_dimension": int(d_omega),
        "accessible_dimension": int(d_theta),
        "identified": True,
        "resolved": bool(np.all(np.isfinite(matrix))),
        "law_factorization_declared": True,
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
    quadratic_responses: np.ndarray,
    *,
    minimum_directions: int | None = None,
    allow_signed_responses: bool = False,
) -> dict:
    """Reconstruct a local control-chart FIM from quadratic responses.

    ``quadratic_responses[m]`` must already use the convention
    ``q_m = u_m.T @ F @ u_m``. Keeping divergence normalization outside this
    function prevents estimator-specific constants from silently rescaling a
    determinant. The unconstrained least-squares estimate is projected onto the
    positive-semidefinite cone by clipping negative eigenvalues. This is not a
    substitute for a semidefinite program, but it is deterministic,
    dependency-free, and exposes the projection size as a binding diagnostic.
    Diagnostics can retain negative finite-sample divergence responses with
    ``allow_signed_responses=True`` and inspect ``unconstrained_matrix``;
    the default production behavior is unchanged.
    """
    u = np.asarray(displacements, dtype=float)
    d = int(u.shape[1]) if u.ndim == 2 else 0
    response = np.asarray(quadratic_responses, dtype=float).reshape(-1)
    if u.ndim != 2 or d < 1 or u.shape[0] != response.size:
        raise ValueError("displacements and quadratic_responses must align")
    valid = np.all(np.isfinite(u), axis=1) & np.isfinite(response)
    if not allow_signed_responses:
        valid &= response >= 0.0
    u = u[valid]
    response = response[valid]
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

    q = response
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
