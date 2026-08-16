"""RNN beta-realization plus dynamical-memory diagnostic.

Each point trains a multi-gate RNN with a prescribed finite spectrum, then
measures:

  - beta: realized exponent of the GELR effective-rate spectrum,
  - dynamical reach diagnostic: autocorrelation log-memory horizon,
  - Fisher diagnostic axis: analytic forced-Pareto stability S_F = beta_hat^2.

Important scope: the manuscript's reach coordinate is the learnability horizon
R_N = log H_N, not autocorrelation. This module validates beta realization and
the mechanistic fact that smaller beta produces longer dynamical memory. It does
not validate the manuscript's reach-Fisher Pareto front; that requires the
separate learnability-horizon experiment described in the manuscript.
"""

from __future__ import annotations

import math
from pathlib import Path

from rstlib.core.characteristic_equation import omega_from_mapping, solve_beta
from rstlib.core.forced_spectrum import (
    beta_estimator,
    gate_biases_from_quantiles,
    random_matched_quantiles,
)
from rstlib.core.io_utils import save_arrays, write_csv, write_json
from rstlib.core.math_utils import loglog_slope, logspace, quantile
from rstlib.core.measurement import fisher_information_kl, fit_gamma
from rstlib.core.reduced_reference import metrics_for_beta
from rstlib.quarantine.rnn_backend import train_forced_spectrum_rnn


def _target_front(config: dict) -> list[dict]:
    control, theory = config["control"], config["theory"]
    rnn_config = config.get("rnn", {})
    eta_j_min = float(rnn_config.get("eta_j_min", control["eta_j_min"]))
    eta_j_max = float(rnn_config.get("eta_j_max", control["eta_j_max"]))
    num_eta_j = int(rnn_config.get("num_eta_j", control["num_eta_j"]))
    refs = []
    for eta_j in logspace(eta_j_min, eta_j_max, num_eta_j):
        c = dict(control); c["eta_j"] = eta_j
        omega = omega_from_mapping(c)
        beta = solve_beta(omega)
        if beta is None:
            continue
        metrics = metrics_for_beta(
            beta=beta, gamma=theory["gamma"], alpha_jump=theory["alpha_jump"],
            sample_size_n=theory["sample_size_n"],
        )
        refs.append({"eta_j": eta_j, "kappa": omega["kappa"], **metrics})
    refs.sort(key=lambda r: r["beta"])
    return refs


def _per_point_fisher(points: list[dict]) -> dict:
    """Measured I-hat per point: KL between consecutive spectra (sorted by
    beta_hat), each point taking the central average of its adjacent intervals.
    Keyed by beta_target (unique within a path)."""
    pts = sorted(points, key=lambda p: p["beta_hat"])
    intervals = []
    for k in range(len(pts) - 1):
        try:
            f = fisher_information_kl(
                pts[k]["tau"], pts[k + 1]["tau"], pts[k]["beta_hat"], pts[k + 1]["beta_hat"]
            )
        except ValueError:
            f = float("nan")
        intervals.append(f)
    out = {}
    for i, p in enumerate(pts):
        nb = []
        if i - 1 >= 0 and intervals[i - 1] == intervals[i - 1]:
            nb.append(intervals[i - 1])
        if i < len(intervals) and intervals[i] == intervals[i]:
            nb.append(intervals[i])
        out[p["beta_target"]] = (sum(nb) / len(nb)) if nb else float("nan")
    return out


def _path_slopes(rows, reach_key, stability_key):
    grouped: dict[tuple[int, int], list[dict]] = {}
    for row in rows:
        grouped.setdefault((int(row["seed_index"]), int(row["replica"])), []).append(row)
    slopes = []
    for group in grouped.values():
        usable = [r for r in group if r[reach_key] > 0 and r[stability_key] > 0]
        if len(usable) < 2:
            continue
        usable.sort(key=lambda r: r["beta_target"])
        try:
            slopes.append(loglog_slope([r[stability_key] for r in usable], [r[reach_key] for r in usable]))
        except ValueError:
            continue
    return slopes


def _mean_ci(values, confidence):
    if not values:
        return None, None
    values = sorted(values)
    center = sum(values) / len(values)
    if len(values) == 1:
        return center, [center, center]
    a = (1.0 - confidence) / 2.0
    return center, [quantile(values, a), quantile(values, 1.0 - a)]


def _pearson(xs, ys):
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    xm = sum(xs) / len(xs)
    ym = sum(ys) / len(ys)
    xv = sum((x - xm) ** 2 for x in xs)
    yv = sum((y - ym) ** 2 for y in ys)
    if xv <= 0 or yv <= 0:
        return None
    return sum((x - xm) * (y - ym) for x, y in zip(xs, ys)) / math.sqrt(xv * yv)


def _gate_realization_diagnostic(rows):
    grouped: dict[float, list[dict]] = {}
    for row in rows:
        grouped.setdefault(float(row["beta_target"]), []).append(row)
    diag = []
    for beta_target, group in sorted(grouped.items()):
        vals = [float(r["beta_hat_gate_initial"]) for r in group]
        mean = sum(vals) / len(vals)
        var = sum((v - mean) ** 2 for v in vals) / max(1, len(vals) - 1)
        diag.append({
            "beta_target": beta_target,
            "beta_hat_gate_initial_mean": mean,
            "beta_hat_gate_initial_sd": math.sqrt(var),
            "absolute_error_mean": abs(mean - beta_target),
            "num_paths": len(vals),
        })
    return diag


def run(config: dict, output_dir: Path) -> dict:
    spectrum, theory = config["spectrum"], config["theory"]
    rnn_config = config.get("rnn", {})
    replication = config.get("replication", {})
    base_seed = int(config["profile"].get("seed", 0))
    num_seeds = int(replication.get("seeds", 1))
    num_replicas = int(replication.get("replicas", 1))
    confidence = float(replication.get("confidence", 0.95))
    hidden_size = int(rnn_config.get("hidden_size", spectrum["hidden_size"]))
    beta_estimator_method = str(rnn_config.get("beta_estimator", "truncated_mle"))
    # Forced spectrum is a (truncated) Pareto -> intrinsic Fisher exponent gamma=2.
    forced_gamma = float(rnn_config.get("forced_gamma", 2.0))
    gamma_tol = float(rnn_config.get("gamma_consistency_tol", 0.5))
    target_front = _target_front(config)

    rows: list[dict] = []
    tau_stack: list[list[float]] = []

    for seed_index in range(num_seeds):
        for replica in range(num_replicas):
            path_seed = base_seed + 1009 * seed_index + 9176 * replica
            quantiles = random_matched_quantiles(hidden_size=hidden_size, seed=path_seed)
            path_points = []
            for ref in target_front:
                beta_target = ref["beta"]
                taus, gates, biases = gate_biases_from_quantiles(
                    beta=beta_target, quantiles=quantiles,
                    tau_min=spectrum["tau_min"], tau_max=spectrum["tau_max"],
                )
                beta_hat_gate_initial = beta_estimator(
                    taus,
                    tail_fraction=spectrum["tail_fraction"],
                    method=beta_estimator_method,
                    tau_min=float(spectrum["tau_min"]),
                    tau_max=float(spectrum["tau_max"]),
                )
                run_seed = path_seed + int(round(1_000_000 * beta_target))
                m = train_forced_spectrum_rnn(
                    gate_biases=biases, tau_initial=taus, beta_target=beta_target,
                    theory=theory, spectrum=spectrum, rnn_config=rnn_config, seed=run_seed,
                )
                path_points.append({
                    "beta_target": beta_target,
                    "beta_hat": m.beta_hat,
                    "beta_hat_gate_initial": beta_hat_gate_initial,
                    "tau": m.tau_gelr,
                    "ref": ref,
                    "m": m,
                })

            fisher_by_target = _per_point_fisher(path_points)
            for p in path_points:
                m, ref = p["m"], p["ref"]
                fisher_kl = fisher_by_target.get(p["beta_target"], float("nan"))
                stability_kl = (1.0 / fisher_kl) if fisher_kl == fisher_kl and fisher_kl > 0 else float("nan")
                # Primary forced-Pareto Fisher axis: analytic S_F = beta_hat^forced_gamma,
                # built from the well-measured beta_hat (NOT the noisy/circular KL on a
                # prescribed Pareto). KL is retained only as a consistency diagnostic.
                bh = m.beta_hat
                fs_analytic = bh ** forced_gamma if bh > 0 else float("nan")
                fi_analytic = bh ** (-forced_gamma) if bh > 0 else float("nan")
                rows.append({
                    "seed_index": seed_index, "replica": replica, "path_seed": path_seed,
                    "eta_j": ref["eta_j"], "kappa": ref["kappa"],
                    "beta_target": p["beta_target"], "beta_hat": m.beta_hat,
                    "beta_hat_gate_initial": p["beta_hat_gate_initial"],
                    "beta_hat_gate": m.beta_hat_gate,
                    "reach": m.reach,                           # legacy alias: autocorr diagnostic, not R_N
                    "autocorrelation_log_horizon": m.ac_log_memory_horizon,
                    "autocorrelation_integrated_timescale": m.ac_integrated_timescale,
                    "memory_capacity": m.memory_capacity,        # diagnostic only
                    "reach_proxy": m.reach_proxy,
                    "reach_reference": ref["reach"],
                    "fisher_information": fi_analytic,            # PRIMARY: beta_hat^-forced_gamma
                    "fisher_stability": fs_analytic,             # PRIMARY: beta_hat^forced_gamma
                    "fisher_information_kl": fisher_kl,           # diagnostic: KL I-hat
                    "fisher_stability_kl": stability_kl,         # diagnostic: 1/KL
                    "fisher_information_model": m.fisher_information_hat,  # beta^-theory_gamma
                    "fisher_stability_reference": ref["fisher_stability"],
                    "lambda_ratio": m.lambda_ratio, "lambda_min": m.lambda_min, "lambda_max": m.lambda_max,
                    "lambda_ratio_raw": m.lambda_ratio_raw,
                    "lambda_min_raw": m.lambda_min_raw,
                    "lambda_max_raw": m.lambda_max_raw,
                    "quasi_stationary": int(m.quasi_stationary), "beta_hat_std": m.beta_hat_std,
                    "gate_drift_l2": m.gate_drift_l2,
                    "initial_loss": m.initial_loss, "final_loss": m.final_loss,
                    "validation_loss": m.validation_loss,
                    "upper_margin": ref["upper_margin"],
                })
                tau_stack.append([float(t) for t in p["tau"]])

    # Diagnostic slope: autocorrelation reach vs analytic Fisher stability. This
    # is NOT the manuscript's reach-Fisher front, whose reach coordinate is the
    # learnability horizon R_N.
    slopes = _path_slopes(rows, reach_key="reach", stability_key="fisher_stability")
    slope_mean, slope_ci = _mean_ci(slopes, confidence)
    usable = [r for r in rows if r["reach"] > 0 and r["fisher_stability"] == r["fisher_stability"] and r["fisher_stability"] > 0]
    pooled_slope = loglog_slope([r["fisher_stability"] for r in usable], [r["reach"] for r in usable]) if len(usable) >= 2 else None
    slope = slope_mean if slope_mean is not None else pooled_slope

    # Forced-Pareto target: the front uses the analytic S_F = beta_hat^forced_gamma
    # (gamma=2, the rigorous normalized-tail case), so the target slope is -1/2.
    # gamma_measured below is the KL-on-forced-spectrum CONSISTENCY check (should
    # recover ~forced_gamma); a genuine gamma in (2,3] needs the free-gate
    # free-gate experiment where the spectrum is no longer prescribed.
    gfit = [(r["beta_hat"], r["fisher_information_kl"]) for r in rows
            if r["fisher_information_kl"] == r["fisher_information_kl"] and r["fisher_information_kl"] > 0 and r["beta_hat"] > 0]
    gamma_measured = fit_gamma([b for b, _ in gfit], [f for _, f in gfit]) if len(gfit) >= 2 else None
    expected = -1.0 / forced_gamma                              # analytic R_N front target, not this diagnostic
    expected_theory_envelope = -1.0 / float(theory["gamma"])    # full-density envelope, NOT the RNN target
    expected_measured = (-1.0 / gamma_measured) if gamma_measured else None
    gamma_consistency_ok = bool(
        gamma_measured is not None and abs(gamma_measured - forced_gamma) < gamma_tol
    )

    beta_err = [abs(r["beta_hat"] - r["beta_target"]) for r in rows]
    gate_initial_diag = _gate_realization_diagnostic(rows)
    gate_initial_err = [d["absolute_error_mean"] for d in gate_initial_diag]
    gate_initial_means = [d["beta_hat_gate_initial_mean"] for d in gate_initial_diag]
    gate_initial_targets = [d["beta_target"] for d in gate_initial_diag]
    gate_log_corr = _pearson(
        [math.log(x) for x in gate_initial_targets if x > 0],
        [math.log(y) for y in gate_initial_means if y > 0],
    ) if all(x > 0 for x in gate_initial_targets + gate_initial_means) else None
    gate_monotone = all(
        gate_initial_means[i] <= gate_initial_means[i + 1]
        for i in range(len(gate_initial_means) - 1)
    ) if len(gate_initial_means) > 1 else None
    beta_err_mean = sum(beta_err) / len(beta_err) if beta_err else None
    gate_initial_err_mean = sum(gate_initial_err) / len(gate_initial_err) if gate_initial_err else None
    qs_frac = sum(r["quasi_stationary"] for r in rows) / len(rows) if rows else None
    lam_ratio_max = max((r["lambda_ratio"] for r in rows), default=None)
    lam_ratio_raw_max = max((r["lambda_ratio_raw"] for r in rows), default=None)
    # Reach-axis sign check, independent of the Fisher axis: slope of log reach vs
    # log beta_hat. Should be NEGATIVE (longer autocorrelation horizon at smaller beta).
    reach_beta_path_slopes = _path_slopes(rows, reach_key="reach", stability_key="beta_hat")
    reach_beta_slope_mean, reach_beta_slope_ci = _mean_ci(reach_beta_path_slopes, confidence)
    reach_usable = [r for r in rows if r["reach"] > 0 and r["beta_hat"] > 0]
    reach_log_beta_slope_pooled = (
        loglog_slope([r["beta_hat"] for r in reach_usable], [r["reach"] for r in reach_usable])
        if len(reach_usable) >= 2 else None
    )
    reach_log_beta_slope = (
        reach_beta_slope_mean
        if reach_beta_slope_mean is not None else reach_log_beta_slope_pooled
    )

    write_csv(output_dir / "front_rnn_forced_spectrum.csv", rows)
    write_csv(output_dir / "front_forced_spectrum.csv", rows)  # canonical name for the plotter
    write_csv(output_dir / "gate_spectrum_diagnostic.csv", gate_initial_diag)
    if tau_stack:
        save_arrays(output_dir / "rnn_spectra.npz",
                    tau_gelr=tau_stack,
                    beta_target=[r["beta_target"] for r in rows],
                    beta_hat=[r["beta_hat"] for r in rows])
    write_json(output_dir / "summary.json", {
        "experiment": "exp2_quarantine_forced_rnn", "modality": "rnn", "backend": "multigate_rnn_beta_realization_diagnostic",
        "claim_status": "beta-realization plus autocorrelation diagnostic; not the learnability horizon",
        "num_points": len(rows), "num_paths": num_seeds * num_replicas, "hidden_size": hidden_size,
        "gate_mode": str(rnn_config.get("gate_mode", "anchored")),
        "lambda_mode": str(rnn_config.get("lambda_mode", "uniform")),
        "beta_estimator": beta_estimator_method,
        "train_steps": int(rnn_config.get("train_steps", 0)),
        "beta_target_range": [target_front[0]["beta"], target_front[-1]["beta"]] if target_front else None,
        "reach_metric": "autocorrelation_log_memory_horizon_diagnostic",
        "fisher_metric": "analytic_S_F=beta_hat^forced_gamma (KL kept as consistency diagnostic)",
        "reach_log_beta_slope": reach_log_beta_slope,
        "reach_log_beta_slope_ci": reach_beta_slope_ci,
        "reach_log_beta_slope_pooled": reach_log_beta_slope_pooled,
        "slope_log_reach_vs_log_fisher_stability": slope,
        "pooled_slope_log_reach_vs_log_fisher_stability": pooled_slope,
        "path_slope_mean": slope_mean, "path_slope_ci": slope_ci,
        "forced_gamma": forced_gamma,
        "expected_slope": expected,                                 # forced-Pareto target -1/forced_gamma
        "expected_slope_applies_to": "analytic learnability-horizon R_N front, not autocorrelation diagnostic",
        "expected_slope_theory_envelope": expected_theory_envelope,  # full-density gamma in (2,3]; NOT the RNN target
        "expected_slope_measured_gamma": expected_measured,
        "gamma_measured": gamma_measured,
        "gamma_consistency_ok": gamma_consistency_ok,
        "absolute_slope_error": abs(slope - expected) if slope is not None else None,
        "confidence": confidence,
        "statistical_unit": "one seed_index/replica RNN quantile-homotopy path",
        "beta_absolute_error_mean": beta_err_mean,
        "gate_initial_beta_absolute_error_mean": gate_initial_err_mean,
        "gate_initial_beta_log_correlation": gate_log_corr,
        "gate_initial_beta_monotone": gate_monotone,
        "quasi_stationary_fraction": qs_frac,
        "lambda_ratio_max": lam_ratio_max,
        "lambda_ratio_raw_max": lam_ratio_raw_max,
        "note": (
            "RNN modality diagnostic, not the manuscript's learnability front. "
            "Validated axes: beta realization and autocorrelation log-memory horizon "
            "under white-noise drive. MC is retained only as a diagnostic because the "
            "controlled diagonal-reservoir baseline shows it is rank-limited. Fisher "
            "stability S_F=beta_hat^forced_gamma is analytic from beta_hat for the "
            "forced-Pareto spectrum. The expected slope -1/forced_gamma applies to the "
            "analytic learnability-horizon R_N front, NOT to the autocorrelation diagnostic. "
            "KEY DIAGNOSTIC: reach_log_beta_slope must be NEGATIVE (longer dynamical "
            "memory at smaller beta). "
            "gamma_measured is the KL-on-forced-spectrum CONSISTENCY check (should recover "
            "~forced_gamma); a genuine gamma in (2,3] needs the free-gate emergent-GELR "
            "experiment (lambda_mode=adamw). The learnability-horizon experiment is "
            "specified in the manuscript's Experimental validation section."
        ),
    })
    return {"num_points": len(rows), "slope": slope, "path_slope_ci": slope_ci,
            "expected_slope": expected, "reach_log_beta_slope": reach_log_beta_slope,
            "gamma_measured": gamma_measured, "gamma_consistency_ok": gamma_consistency_ok,
            "beta_absolute_error_mean": beta_err_mean,
            "quasi_stationary_fraction": qs_frac}
