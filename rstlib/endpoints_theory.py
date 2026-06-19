"""Endpoint-reduction diagnostics."""

from __future__ import annotations

from pathlib import Path

from rstlib.characteristic_equation import omega_from_mapping, solve_beta
from rstlib.io_utils import write_csv, write_json
from rstlib.math_utils import logspace
from rstlib.reduced_reference import metrics_for_beta


def _lambda_surrogate(beta: float) -> float:
    """Placeholder for the Lyapunov endpoint diagnostic.

    Full runs should replace this with tangent propagation / QR estimates.
    The surrogate only encodes the one-coordinate closure signature:
    Lambda -> 0 as beta -> 1 from below.
    """
    return beta - 1.0


def run(config: dict, output_dir: Path) -> dict:
    control = config["control"]
    theory = config["theory"]
    rows = []
    eta_values = logspace(control["eta_j_min"], control["eta_j_max"], control["num_eta_j"])
    for eta_j in eta_values:
        control_at_eta = dict(control)
        control_at_eta["eta_j"] = eta_j
        omega = omega_from_mapping(control_at_eta)
        beta = solve_beta(omega)
        if beta is None:
            continue
        metrics = metrics_for_beta(
            beta=beta,
            gamma=theory["gamma"],
            alpha_jump=theory["alpha_jump"],
            sample_size_n=theory["sample_size_n"],
        )
        rows.append(
            {
                "eta_j": eta_j,
                "kappa": omega["kappa"],
                "beta": beta,
                "det_f_tail_surrogate": metrics["fisher_information"],
                "fisher_stability": metrics["fisher_stability"],
                "lambda_hat_surrogate": _lambda_surrogate(beta),
                "endpoint_role": "regular_broadening_path",
            }
        )
    rows.sort(key=lambda r: r["beta"])
    if rows:
        rows[0]["endpoint_role"] = "lower_fisher"
        rows[-1]["endpoint_role"] = "upper_interior"

    upper_beta = 1.0
    upper = metrics_for_beta(
        beta=upper_beta,
        gamma=theory["gamma"],
        alpha_jump=theory["alpha_jump"],
        sample_size_n=theory["sample_size_n"],
    )
    rows.append(
        {
            "eta_j": "",
            "kappa": control["kappa"],
            "beta": upper_beta,
            "det_f_tail_surrogate": upper["fisher_information"],
            "fisher_stability": upper["fisher_stability"],
            "lambda_hat_surrogate": _lambda_surrogate(upper_beta),
            "endpoint_role": "upper_lyapunov_exact",
        }
    )
    write_csv(output_dir / "endpoint_diagnostics.csv", rows)
    write_json(
        output_dir / "summary.json",
        {
            "experiment": "endpoints",
            "lower_endpoint": "Fisher determinant / scalar tail Fisher diverges along the regular eta_j broadening path.",
            "upper_endpoint": "Lyapunov diagnostic must be measured in full runs; smoke uses Lambda=beta-1 surrogate.",
            "sweep_parameter": "eta_j",
            "fixed_kappa": control["kappa"],
            "beta_range": [rows[0]["beta"], rows[-2]["beta"]] if len(rows) >= 2 else None,
            "num_points": len(rows),
        },
    )
    return {"num_points": len(rows), "upper_lambda_surrogate": 0.0}
