"""Theory modality: analytic reach--Fisher front.

This legacy module name predates the emergent-RNN cleanup. It does not train an
RNN and does not validate a forced-spectrum construction; it samples beta along
the characteristic-equation path and evaluates the reduced theoretical front.
"""

from __future__ import annotations

import math
import random
from pathlib import Path

from rstlib.characteristic_equation import omega_from_mapping, solve_beta
from rstlib.forced_spectrum import (
    gate_biases_from_quantiles,
    hill_beta_estimator,
    random_matched_quantiles,
)
from rstlib.io_utils import write_csv, write_json
from rstlib.math_utils import loglog_slope, logspace, quantile
from rstlib.reduced_reference import metrics_for_beta


def _target_front(config: dict) -> list[dict]:
    """Beta targets from the same regular-broadening path used by the theory runs."""
    control = config["control"]
    theory = config["theory"]
    refs = []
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
        refs.append({"eta_j": eta_j, "kappa": omega["kappa"], **metrics})
    refs.sort(key=lambda r: r["beta"])
    return refs


def _path_slopes(rows: list[dict], reach_key: str) -> list[float]:
    grouped: dict[tuple[int, int], list[dict]] = {}
    for row in rows:
        key = (int(row["seed_index"]), int(row["replica"]))
        grouped.setdefault(key, []).append(row)

    slopes: list[float] = []
    for group in grouped.values():
        group.sort(key=lambda r: r["beta_target"])
        if len(group) < 2:
            continue
        try:
            slopes.append(
                loglog_slope(
                    [row["fisher_stability"] for row in group],
                    [row[reach_key] for row in group],
                )
            )
        except ValueError:
            continue
    return slopes


def _mean_ci(values: list[float], confidence: float) -> tuple[float | None, list[float] | None]:
    if not values:
        return None, None
    values = sorted(values)
    center = sum(values) / len(values)
    if len(values) == 1:
        return center, [center, center]
    alpha = (1.0 - confidence) / 2.0
    return center, [quantile(values, alpha), quantile(values, 1.0 - alpha)]


def run(config: dict, output_dir: Path) -> dict:
    spectrum = config["spectrum"]
    theory = config["theory"]
    replication = config.get("replication", {})
    base_seed = int(config["profile"].get("seed", 0))
    num_seeds = int(replication.get("seeds", 1))
    num_replicas = int(replication.get("replicas", 1))
    confidence = float(replication.get("confidence", 0.95))
    reach_q = float(spectrum.get("reach_quantile", 0.95))
    target_front = _target_front(config)
    rows: list[dict] = []

    for seed_index in range(num_seeds):
        for replica in range(num_replicas):
            path_seed = base_seed + 1009 * seed_index + 9176 * replica
            quantiles = random_matched_quantiles(
                hidden_size=spectrum["hidden_size"],
                seed=path_seed,
            )
            for ref in target_front:
                beta_target = ref["beta"]
                taus, gates, biases = gate_biases_from_quantiles(
                    beta=beta_target,
                    quantiles=quantiles,
                    tau_min=spectrum["tau_min"],
                    tau_max=spectrum["tau_max"],
                )
                beta_hat = hill_beta_estimator(taus, spectrum["tail_fraction"])
                measured_hat = metrics_for_beta(
                    beta=beta_hat,
                    gamma=theory["gamma"],
                    alpha_jump=theory["alpha_jump"],
                    sample_size_n=theory["sample_size_n"],
                )
                # High-quantile tau as the spectrum-level reach proxy: still
                # scales like 1/beta and keeps finite-width variance, but avoids
                # the truncation saturation of strict max(tau) at tau_max.
                reach_proxy = math.log(quantile(taus, reach_q))
                rows.append(
                    {
                        "seed_index": seed_index,
                        "replica": replica,
                        "path_seed": path_seed,
                        "eta_j": ref["eta_j"],
                        "kappa": ref["kappa"],
                        "beta_target": beta_target,
                        "beta_hat": beta_hat,
                        "reach": ref["reach"],
                        "reach_proxy": reach_proxy,
                        "fisher_stability": ref["fisher_stability"],
                        "fisher_information": ref["fisher_information"],
                        "fisher_stability_hat": measured_hat["fisher_stability"],
                        "fisher_information_hat": measured_hat["fisher_information"],
                        "upper_margin": ref["upper_margin"],
                        "mean_tau": sum(taus) / len(taus),
                        "min_gate": min(gates),
                        "max_gate": max(gates),
                        "min_gate_bias": min(biases),
                        "max_gate_bias": max(biases),
                    }
                )

    points = [(row["fisher_stability"], row["reach"]) for row in rows]
    slope = loglog_slope([p[0] for p in points], [p[1] for p in points])
    proxy_points = [(row["fisher_stability"], row["reach_proxy"]) for row in rows]
    proxy_slope = loglog_slope([p[0] for p in proxy_points], [p[1] for p in proxy_points])
    expected = -1.0 / theory["gamma"]
    path_slopes = _path_slopes(rows, reach_key="reach")
    path_slope_mean, path_slope_ci = _mean_ci(path_slopes, confidence)
    proxy_path_slopes = _path_slopes(rows, reach_key="reach_proxy")
    proxy_path_slope_mean, proxy_path_slope_ci = _mean_ci(proxy_path_slopes, confidence)

    # Pairs bootstrap: resample (fisher_stability, reach) points with
    # replacement, recompute the slope, and report a 95% CI. This is what tells
    # us whether the slope gap from -1/gamma is within finite-width noise.
    n_boot = int(replication.get("bootstrap", 0))
    ci_low = ci_high = None
    expected_in_ci = None
    if n_boot > 0 and len(points) >= 3:
        rng = random.Random(base_seed + 7919)
        boot_slopes: list[float] = []
        n = len(points)
        for _ in range(n_boot):
            sample = [points[rng.randrange(n)] for _ in range(n)]
            try:
                boot_slopes.append(
                    loglog_slope([p[0] for p in sample], [p[1] for p in sample])
                )
            except ValueError:
                continue  # degenerate resample (constant x)
        if boot_slopes:
            ci_low = quantile(boot_slopes, 0.025)
            ci_high = quantile(boot_slopes, 0.975)
            expected_in_ci = bool(ci_low <= expected <= ci_high)

    write_csv(output_dir / "front_forced_spectrum.csv", rows)
    write_json(
        output_dir / "summary.json",
        {
            "experiment": "front",
            "slope_log_reach_vs_log_fisher_stability": slope,
            "slope_log_reach_proxy_vs_log_fisher_stability": proxy_slope,
            "path_slope_mean": path_slope_mean,
            "path_slope_ci": path_slope_ci,
            "reach_proxy_path_slope_mean": proxy_path_slope_mean,
            "reach_proxy_path_slope_ci": proxy_path_slope_ci,
            "expected_slope": expected,
            "absolute_slope_error": abs(slope - expected),
            "slope_ci95": [ci_low, ci_high] if ci_low is not None else None,
            "expected_slope_in_ci95": expected_in_ci,
            "bootstrap_samples": n_boot,
            "confidence": confidence,
            "statistical_unit": "one seed_index/replica quantile-homotopy path",
            "reach_quantile": reach_q,
            "num_points": len(rows),
            "num_paths": num_seeds * num_replicas,
            "beta_target_range": [target_front[0]["beta"], target_front[-1]["beta"]] if target_front else None,
            "note": (
                "The plotted front uses the prescribed beta_target from the real "
                "characteristic-equation path. beta_hat and reach_proxy are retained "
                "as finite-width forced-spectrum diagnostics; they are not used to "
                "define the theoretical Pareto front."
            ),
        },
    )
    return {
        "slope": slope,
        "expected_slope": expected,
        "slope_ci95": [ci_low, ci_high] if ci_low is not None else None,
        "expected_slope_in_ci95": expected_in_ci,
        "num_points": len(rows),
    }
