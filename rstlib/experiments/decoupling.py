"""Sensitivity decoupling from the real characteristic-equation backend.

We sweep the jump forcing eta_J (the broadening control), solve the
characteristic equation Phi(beta; omega)=0 for the spectral exponent beta(omega),
and report the two *distinct* sensitivities that define the trade-off:

  - parametric sensitivity / steerability  G = ||grad_omega beta||  (IFT),
  - distributional sensitivity             I(beta) = beta^{-gamma}.

The decoupling claim is that as reach is maximized (beta -> 0), G collapses
while I(beta) diverges. This is no longer a placeholder: G is the genuine IFT
gradient norm and beta is the genuine root, so the two trends are measured, not
assumed. The shared-gate variant collapses the time-scale population to a single
coordinate (recorded as a control label here; the RNN run realizes it).
"""

from __future__ import annotations

from pathlib import Path

from rstlib.core.characteristic_equation import grad_beta, omega_from_mapping, solve_beta, steerability
from rstlib.core.io_utils import write_csv, write_json
from rstlib.core.math_utils import logspace
from rstlib.core.reduced_reference import metrics_for_beta


def run(config: dict, output_dir: Path) -> dict:
    control = config["control"]
    theory = config["theory"]
    gamma = theory["gamma"]

    rows = []
    for eta_j in logspace(control["eta_j_min"], control["eta_j_max"], control["num_eta_j"]):
        control_at_eta = dict(control)
        control_at_eta["eta_j"] = eta_j
        omega = omega_from_mapping(control_at_eta)
        beta = solve_beta(omega)
        if beta is None:
            continue  # collapsed regime: no positive spectral exponent
        g = steerability(omega)
        grad = grad_beta(omega)
        metrics = metrics_for_beta(
            beta=beta,
            gamma=gamma,
            alpha_jump=theory["alpha_jump"],
            sample_size_n=theory["sample_size_n"],
        )
        rows.append(
            {
                "eta_j": eta_j,
                "kappa": omega["kappa"],
                "beta": beta,
                "steerability": g,
                "dbeta_dkappa": grad["kappa"],
                "dbeta_deta_j": grad["eta_j"],
                "fisher_information": metrics["fisher_information"],
                "fisher_stability": metrics["fisher_stability"],
                "reach": metrics["reach"],
            }
        )

    rows.sort(key=lambda r: r["beta"])  # ascending beta

    # Decoupling signature, measured: at the broadening edge (smallest beta)
    # steerability is minimal while Fisher information is maximal.
    steer = [r["steerability"] for r in rows]
    fisher = [r["fisher_information"] for r in rows]
    decoupling_holds = bool(
        rows
        and steer[0] == min(steer)
        and fisher[0] == max(fisher)
    )
    steer_ratio = (steer[-1] / steer[0]) if rows and steer[0] > 0 else None
    fisher_ratio = (fisher[0] / fisher[-1]) if rows and fisher[-1] > 0 else None

    write_csv(output_dir / "decoupling.csv", rows)
    write_json(
        output_dir / "summary.json",
        {
            "experiment": "exp1_decoupling",
            "claim": "As beta -> 0 (reach maximized), steerability G=||grad_omega beta|| collapses while Fisher information I(beta)=beta^{-gamma} diverges.",
            "backend": "characteristic_equation (real Phi root + IFT steerability)",
            "sweep_parameter": "eta_j",
            "fixed_kappa": control["kappa"],
            "num_points": len(rows),
            "beta_range": [rows[0]["beta"], rows[-1]["beta"]] if rows else None,
            "decoupling_holds": decoupling_holds,
            "steerability_high_beta_over_low_beta": steer_ratio,
            "fisher_information_increase_toward_edge": fisher_ratio,
            "shared_gate_control": "degenerate_single_timescale (realized by the shared-gate RNN run)",
        },
    )
    return {
        "num_points": len(rows),
        "decoupling_holds": decoupling_holds,
        "beta_min": rows[0]["beta"] if rows else None,
        "beta_max": rows[-1]["beta"] if rows else None,
    }
