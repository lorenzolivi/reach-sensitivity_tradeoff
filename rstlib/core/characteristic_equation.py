"""Characteristic-equation backend: the real theory ground truth.

This module implements the spectral characteristic function of the anticollapse
model (anticollapse.tex, eq:spectral_characteristic_function) and the implicit
function theorem (IFT) steerability used throughout the manuscript:

    Phi(beta; omega) = eta_G * beta^2 + Psi*(beta; omega) - kappa * beta = 0,

with control vector omega = (kappa, eta_G, eta_J, alpha_jump, lambda_temper).

For the *symmetric* tempered-stable Levy measure the small-jump compensator
cancels and the adjoint jump symbol has the closed form
(anticollapse.tex, eq:appendix_adjoint_jump_symbol; derivation in
app:nonlocal_balance):

    Psi*(beta; omega) = eta_J * c_alpha * Gamma(-alpha)
                        * [ (lambda+beta)^alpha + (lambda-beta)^alpha
                            - 2*lambda^alpha ],          0 < beta < lambda.

Phi(.;omega) is strictly convex on [0, lambda) with Phi(0)=0, Phi'(0)=-kappa<0,
and Phi(lambda) finite; a unique positive root beta in (0, lambda) exists iff
Phi(lambda) > 0 (anticollapse.tex, app:existence_uniqueness). The spectral
exponent is that root. The constant c_alpha is the measure's normalization
convention; it multiplies eta_J, so only the product eta_J*c_alpha enters.

Everything here is standard-library only (math), CPU-cheap, and runs locally.
"""

from __future__ import annotations

import math
from typing import Mapping


CONTROL_KEYS = ("kappa", "eta_g", "eta_j", "alpha_jump", "lambda_temper")


def _gamma_neg_alpha(alpha: float) -> float:
    """Gamma(-alpha) for alpha in (0, 2) \\ {1}.

    math.gamma accepts negative non-integer arguments. alpha == 1 is the
    measure-zero log-case of the tempered-stable symbol and is rejected here.
    """
    if alpha <= 0.0 or alpha >= 2.0:
        raise ValueError("alpha_jump must lie in (0, 2)")
    if abs(alpha - 1.0) < 1e-9:
        raise ValueError("alpha_jump == 1 is the special log-case; use alpha != 1")
    return math.gamma(-alpha)


def omega_from_mapping(control: Mapping[str, float], *, kappa: float | None = None) -> dict:
    """Build an omega dict from a config 'control' section.

    Optional kappa override lets a sweep vary the drift while holding the rest.
    c_alpha defaults to 1.0 (it folds into eta_j).
    """
    omega = {
        "kappa": float(control["kappa"]) if kappa is None else float(kappa),
        "eta_g": float(control["eta_g"]),
        "eta_j": float(control["eta_j"]),
        "alpha_jump": float(control["alpha_jump"]),
        "lambda_temper": float(control["lambda_temper"]),
        "c_alpha": float(control.get("c_alpha", 1.0)),
    }
    return omega


def psi_star(beta: float, omega: Mapping[str, float]) -> float:
    """Adjoint jump symbol Psi*(beta; omega) (closed form, symmetric measure)."""
    alpha = omega["alpha_jump"]
    lam = omega["lambda_temper"]
    if not (0.0 < beta < lam):
        raise ValueError(f"beta must lie in (0, lambda={lam}); got {beta}")
    coeff = omega["eta_j"] * omega.get("c_alpha", 1.0) * _gamma_neg_alpha(alpha)
    bracket = (lam + beta) ** alpha + (lam - beta) ** alpha - 2.0 * lam ** alpha
    return coeff * bracket


def phi(beta: float, omega: Mapping[str, float]) -> float:
    """Characteristic function Phi(beta; omega)."""
    return omega["eta_g"] * beta * beta - omega["kappa"] * beta + psi_star(beta, omega)


def dphi_dbeta(beta: float, omega: Mapping[str, float]) -> float:
    """Analytic d Phi / d beta."""
    alpha = omega["alpha_jump"]
    lam = omega["lambda_temper"]
    coeff = omega["eta_j"] * omega.get("c_alpha", 1.0) * _gamma_neg_alpha(alpha)
    dpsi = coeff * alpha * ((lam + beta) ** (alpha - 1.0) - (lam - beta) ** (alpha - 1.0))
    return 2.0 * omega["eta_g"] * beta - omega["kappa"] + dpsi


def phi_at_lambda(omega: Mapping[str, float]) -> float:
    """Phi at the closed tempering boundary beta = lambda (existence test)."""
    alpha = omega["alpha_jump"]
    lam = omega["lambda_temper"]
    coeff = omega["eta_j"] * omega.get("c_alpha", 1.0) * _gamma_neg_alpha(alpha)
    bracket = (2.0 * lam) ** alpha + 0.0 - 2.0 * lam ** alpha
    psi_lambda = coeff * bracket
    return omega["eta_g"] * lam * lam - omega["kappa"] * lam + psi_lambda


def has_positive_root(omega: Mapping[str, float]) -> bool:
    """A unique INTERIOR spectral exponent beta in (0, lambda) exists iff
    Phi(lambda) > 0 (sign trichotomy of lem:Phi_properties in anticollapse.tex).

    Phi(lambda) = 0 is the marginal boundary carrying only the endpoint root
    beta = lambda (neither open regime); Phi(lambda) < 0 has no positive root.
    Both non-interior cases return False here.
    """
    return phi_at_lambda(omega) > 0.0


def solve_beta(omega: Mapping[str, float], tol: float = 1e-12, max_iter: int = 200) -> float | None:
    """Unique interior root beta in (0, lambda), or None when no interior
    root exists (collapsed regime, or the marginal boundary Phi(lambda)=0).

    Phi(0)=0, Phi'(0)=-kappa<0 so Phi<0 just above 0; Phi convex with Phi(lambda)
    finite. If Phi(lambda) > 0 the sign change is bracketed by bisection.
    """
    lam = omega["lambda_temper"]
    if not has_positive_root(omega):
        return None
    lo = 1e-9 * lam
    hi = lam * (1.0 - 1e-12)
    f_lo = phi(lo, omega)
    f_hi = phi(hi, omega)
    if f_lo > 0.0:  # degenerate: should not happen since Phi'(0) < 0
        return None
    if f_hi <= 0.0:
        return None
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        f_mid = phi(mid, omega)
        if abs(f_mid) < tol or (hi - lo) < tol * lam:
            return mid
        if f_mid < 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _dphi_domega_component(beta: float, omega: Mapping[str, float], key: str) -> float:
    """Partial d Phi / d omega_key at fixed beta.

    Analytic for kappa, eta_g, eta_j, lambda_temper; central finite difference
    for alpha_jump (avoids digamma bookkeeping; this is a reference backend).
    """
    alpha = omega["alpha_jump"]
    lam = omega["lambda_temper"]
    c_alpha = omega.get("c_alpha", 1.0)
    if key == "kappa":
        return -beta
    if key == "eta_g":
        return beta * beta
    if key == "eta_j":
        return psi_star(beta, omega) / omega["eta_j"]
    if key == "lambda_temper":
        coeff = omega["eta_j"] * c_alpha * _gamma_neg_alpha(alpha)
        return coeff * alpha * (
            (lam + beta) ** (alpha - 1.0)
            + (lam - beta) ** (alpha - 1.0)
            - 2.0 * lam ** (alpha - 1.0)
        )
    if key == "alpha_jump":
        h = 1e-6
        plus = dict(omega)
        minus = dict(omega)
        plus["alpha_jump"] = alpha + h
        minus["alpha_jump"] = alpha - h
        return (psi_star(beta, plus) - psi_star(beta, minus)) / (2.0 * h)
    raise KeyError(f"unknown control key: {key}")


def grad_beta(omega: Mapping[str, float], keys: tuple[str, ...] = CONTROL_KEYS) -> dict:
    """IFT gradient d beta / d omega_j = - (d Phi/d omega_j) / (d Phi/d beta)."""
    beta = solve_beta(omega)
    if beta is None:
        raise ValueError("no positive spectral exponent for this omega")
    denom = dphi_dbeta(beta, omega)
    if abs(denom) < 1e-15:
        raise ValueError("dPhi/dbeta ~ 0; IFT not applicable at this point")
    return {key: -_dphi_domega_component(beta, omega, key) / denom for key in keys}


def steerability(omega: Mapping[str, float], keys: tuple[str, ...] = CONTROL_KEYS) -> float:
    """Control-parameter steerability G = || grad_omega beta ||_2."""
    g = grad_beta(omega, keys)
    return math.sqrt(sum(v * v for v in g.values()))
