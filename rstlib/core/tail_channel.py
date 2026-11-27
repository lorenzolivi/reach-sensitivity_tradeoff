"""Truth-known checks of the exact Fisher relations behind the tail channel.

Pure NumPy quadrature on tilted truncated-Pareto log-time laws.  It verifies,
on five-parameter families with exactly computable Fisher matrices, the
relations stated in the manuscript's factorization proposition: the Schur
factorization det F = I_eff det F_nunu (and its chart form with the
(d beta / d kappa)^2 Jacobian factor), the identity
I_eff = (grad beta^T F^-1 grad beta)^-1, the partition bound
F_bb >= P(C) I_C(beta), the Loewner bound
F_omega >= P(C) I_C(beta) grad beta grad beta^T, and its equivalent
Schur-complement form I_eff >= P(C) I_C(beta), provided F_nunu is positive
definite and the coordinate transformation is invertible. These are two
representations of one condition, not independent evidence.

Two families are used.  ``body`` tilts vanish identically on the tail set, so
the tail-conditional law depends on the controls only through beta and the
Loewner and effective bounds must hold.  ``legendre`` tilts act on the whole
support and serve as a hypothesis-violated control: the scalar partition bound
still holds, but the matrix and effective bounds are not guaranteed and can
fail.  The tail set is selected from the reference law of each cell and held
fixed in every derivative; all Fisher matrices are exact score covariances at
the reference point.

No sampling or estimator enters; these are consistency checks of the theory
and of the code's coordinate conventions, not evidence about trained networks.
"""

from __future__ import annotations

import itertools
import math

import numpy as np

from rstlib.core.measurement import truncated_pareto_fisher


def _integrate(values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    return np.sum(0.5 * (values[..., 1:] + values[..., :-1]) * np.diff(grid), axis=-1)


def _cumulative(values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    increments = 0.5 * (values[..., 1:] + values[..., :-1]) * np.diff(grid)
    return np.concatenate([np.zeros((*values.shape[:-1], 1)), np.cumsum(increments, axis=-1)], axis=-1)


def tail_channel_features(grid: np.ndarray, width: float, tail_start: float, family: str) -> np.ndarray:
    """Five sufficient statistics: the beta direction (-y) plus four tilts."""
    if family == "legendre":
        z = 2.0 * grid / width - 1.0
        tilts = np.polynomial.legendre.legvander(z, 5).T[2:]
        return np.vstack([-grid, tilts])
    if family != "body":
        raise ValueError("family must be 'body' or 'legendre'")
    body = grid < tail_start
    u = np.where(body, grid / tail_start, 0.0)
    bump = np.where(body, (u * (1.0 - u))**2, 0.0)
    z = 2.0 * np.clip(u, 0.0, 1.0) - 1.0
    tilts = np.polynomial.legendre.legvander(z, 4).T[1:] * bump
    return np.vstack([-grid, tilts])


def tail_channel_consistency(*, betas=(0.03, 0.1, 0.2, 0.4, 0.8), widths=(10.0, 60.0),
                             tail_mass: float = 0.3, points: int = 8193,
                             chart_coupling: float = 0.1) -> list[dict]:
    """Return one row per (family, width, beta) with all identity and bound residuals.

    The exact 5x5 Fisher matrix of the tilted law is computed in the coordinates
    (beta, nu).  A synthetic smooth chart omega = (kappa, nu) with
    beta = kappa/(1+kappa) * (1 + chart_coupling * nu_1) exercises the Jacobian
    convention, not the characteristic equation or its steerability scaling.
    The tail set C is approximately the upper ``tail_mass`` fraction of the law,
    snapped to the quadrature grid so the closed-form support width is exact.
    """
    rows = []
    for family, width, beta in itertools.product(("body", "legendre"), widths, betas):
        grid = np.linspace(0.0, width, points)
        log_p = -beta * grid
        p = np.exp(log_p - log_p.max())
        p /= _integrate(p, grid)
        upper_mass = 1.0 - _cumulative(p, grid)
        tail_index = int(np.argmax(upper_mass <= tail_mass))
        tail_start = float(grid[tail_index])
        tail = grid >= tail_start
        stats = tail_channel_features(grid, width, tail_start, family)
        mean = _integrate(stats * p, grid)
        scores = stats - mean[:, None]
        f_tilde = _integrate(scores[:, None, :] * scores[None, :, :] * p, grid)
        f_bb, f_bn, f_nn = f_tilde[0, 0], f_tilde[0, 1:], f_tilde[1:, 1:]
        i_eff_schur = float(f_bb - f_bn @ np.linalg.solve(f_nn, f_bn))
        kappa = beta / (1.0 - beta)
        d_beta_d_kappa = 1.0 / (1.0 + kappa)**2
        jac = np.eye(5)
        jac[0, 0] = d_beta_d_kappa
        jac[0, 1] = chart_coupling * beta
        f_omega = jac.T @ f_tilde @ jac
        grad_beta = jac[0, :]
        sign_o, logdet_o = np.linalg.slogdet(f_omega)
        sign_t, logdet_t = np.linalg.slogdet(f_tilde)
        sign_n, logdet_n = np.linalg.slogdet(f_nn)
        i_eff_chart = float(1.0 / (grad_beta @ np.linalg.solve(f_omega, grad_beta)))
        mass_tail = float(_integrate(p[tail], grid[tail]))
        p_tail = p[tail] / mass_tail
        y_tail = grid[tail]
        mean_tail = float(_integrate(y_tail * p_tail, y_tail))
        i_tail_quadrature = float(_integrate((y_tail - mean_tail)**2 * p_tail, y_tail))
        i_tail_closed = truncated_pareto_fisher(beta, 1.0, float(np.exp(width - tail_start)))
        bound = mass_tail * i_tail_quadrature
        loewner = f_omega - bound * np.outer(grad_beta, grad_beta)
        min_eig = float(np.linalg.eigvalsh(loewner).min())
        min_eig_f = float(np.linalg.eigvalsh(f_omega).min())
        scale = float(np.linalg.norm(f_omega, 2))
        rows.append({
            "family": family, "beta": beta, "log_width": width, "tail_start": tail_start,
            "tail_width_times_beta": beta * (width - tail_start),
            "F_bb": float(f_bb), "I_eff_schur": i_eff_schur, "I_eff_chart": i_eff_chart,
            "I_eff_over_F_bb": i_eff_schur / float(f_bb),
            "schur_logdet_residual": float(abs(logdet_t - (math.log(i_eff_schur) + logdet_n))),
            "chart_logdet_residual": float(abs(logdet_o - (2.0 * math.log(d_beta_d_kappa) + logdet_t))),
            "chart_ieff_relative_residual": abs(i_eff_schur - i_eff_chart) / i_eff_schur,
            "determinant_signs_positive": bool(sign_o > 0 and sign_t > 0 and sign_n > 0),
            "condition_number": float(np.linalg.cond(f_tilde)),
            "tail_mass": mass_tail, "I_tail_quadrature": i_tail_quadrature,
            "I_tail_closed_form": i_tail_closed,
            "I_tail_relative_residual": abs(i_tail_quadrature - i_tail_closed) / i_tail_closed,
            "partition_bound_ratio": float(f_bb) / bound,
            "effective_bound_ratio": i_eff_schur / bound,
            "tail_term_times_beta_squared": bound * beta**2,
            "loewner_min_eigenvalue": min_eig, "loewner_min_eigenvalue_normalized": min_eig / scale,
            "loewner_min_eigenvalue_ratio": min_eig / min_eig_f,
            "loewner_hypothesis_holds": family == "body",
        })
    return rows
