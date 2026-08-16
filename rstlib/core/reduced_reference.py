"""Reduced-theory reference curves for scaffold experiments.

This module is intentionally not an SDE solver. It evaluates the closed-form
surrogate quantities that are already explicit in the validation plan:
log-reach, Fisher information/stability, and a schematic steerability proxy.
The next theoretical step is a separate Phi/IFT backend that computes
beta(omega) and G=||grad_omega beta|| from the characteristic equation.
"""

from __future__ import annotations

import math

from rstlib.core.math_utils import linspace


def kappa_alpha(alpha_jump: float) -> float:
    if alpha_jump <= 1.0:
        raise ValueError("alpha_jump must be > 1 for finite mean")
    return alpha_jump / (alpha_jump - 1.0)


def metrics_for_beta(
    beta: float,
    gamma: float,
    alpha_jump: float,
    sample_size_n: int,
) -> dict[str, float]:
    if beta <= 0:
        raise ValueError("beta must be positive")
    if gamma <= 0:
        raise ValueError("gamma must be positive")
    if sample_size_n <= 1:
        raise ValueError("sample_size_n must exceed 1")

    kappa = kappa_alpha(alpha_jump)
    fisher_information = beta ** (-gamma)
    fisher_stability = 1.0 / fisher_information
    reach = math.log(sample_size_n) / (kappa * beta)
    return {
        "beta": beta,
        "reach": reach,
        "fisher_information": fisher_information,
        "fisher_stability": fisher_stability,
        # Schematic lower-edge behavior used for smoke references. The exact
        # control-parameter gradient belongs to the future Phi/IFT backend.
        "steerability_reference": beta,
        "upper_margin": 1.0 - beta,
    }


def reference_front(config: dict) -> list[dict[str, float]]:
    spectrum = config["spectrum"]
    theory = config["theory"]
    rows: list[dict[str, float]] = []
    for beta in linspace(spectrum["beta_min"], spectrum["beta_max"], spectrum["num_beta"]):
        rows.append(
            metrics_for_beta(
                beta=beta,
                gamma=theory["gamma"],
                alpha_jump=theory["alpha_jump"],
                sample_size_n=theory["sample_size_n"],
            )
        )
    return rows
