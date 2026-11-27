"""Pure reductions of frozen-network observations, shared by collection and analysis.

The evaluation stream is the sampling unit. Correlated time rows are never
counted as independent replicates by these score summaries.
"""
from __future__ import annotations

import math
import numpy as np
from scipy.stats import t as student_t
from rstlib.core import navigation_storage as storage
from rstlib.core.rnn_reach import kernel_horizon

CONTRACT = "pooled_three_history_reach_49152_ridge_1e4"
RNG_NAMESPACE = 79700000

def summarize_scores(taus, replicate_scores, threshold, *, primary_tau=3000.0,
                     alpha=0.05, original_taus=None):
    """Conditional precision and conservative threshold bracketing.

    Student intervals are approximate with few streams; Bonferroni controls
    only the number of time constants in this network, not a chart of networks.
    Neither interval includes variation across trained networks/readout fits.
    """
    taus = np.asarray(taus, dtype=float)
    values = np.asarray(replicate_scores, dtype=float)
    if (values.ndim != 2 or values.shape[1] != len(taus) or values.shape[0] < 2
            or not np.isfinite(values).all() or not np.isfinite(taus).all()
            or np.any(taus <= 0) or np.any(np.diff(taus) <= 0)):
        raise ValueError("precision requires finite scores from >=2 complete independent streams")
    if not 0 < alpha < 1 or not np.isfinite(threshold):
        raise ValueError("invalid interval alpha or score threshold")
    matches = np.flatnonzero(taus == float(primary_tau))
    if len(matches) != 1:
        raise ValueError("primary_tau must be an observed time constant")
    n = len(values)
    mean = values.mean(axis=0)
    se = values.std(axis=0, ddof=1) / math.sqrt(n)
    point_radius = float(student_t.ppf(1 - alpha / 2, n - 1)) * se
    simultaneous_radius = float(student_t.ppf(1 - alpha / (2 * len(taus)), n - 1)) * se
    lower, upper = mean - simultaneous_radius, mean + simultaneous_radius
    labels = np.where(lower >= threshold, "pass",
                      np.where(upper < threshold, "fail", "unresolved"))
    passed = labels == "pass"
    prefix = 0
    while prefix < len(taus) and passed[prefix]:
        prefix += 1
    failed = np.flatnonzero(labels == "fail")
    upper_index = int(failed[0]) if len(failed) else None
    if prefix == len(taus):
        status = "right_censored"
    elif upper_index == 0:
        status = "left_censored"
    elif upper_index is not None:
        status = "interval" if upper_index == prefix else "uncertain_interval"
    else:
        status = "unresolved_right_tail"
    mean_horizon = kernel_horizon(taus, mean, threshold)
    interpolation = None
    if mean_horizon["status"] == "interval" and not mean_horizon["nonmonotone"]:
        j = int(np.flatnonzero(taus == mean_horizon["upper"])[0])
        fraction = (mean[j - 1] - threshold) / (mean[j - 1] - mean[j])
        interpolation = float(np.exp(np.log(taus[j - 1])
                                    + fraction * np.log(taus[j] / taus[j - 1])))
    rows = [dict(tau=float(tau), mean=float(mean[j]), standard_error=float(se[j]),
                 pointwise_interval=[float(mean[j] - point_radius[j]),
                                     float(mean[j] + point_radius[j])],
                 simultaneous_interval=[float(lower[j]), float(upper[j])],
                 threshold_classification=str(labels[j]))
            for j, tau in enumerate(taus)]
    result = dict(taus=taus.tolist(), replicate_scores=values.tolist(),
                  n_test_streams=n, scores=rows, primary_score=rows[int(matches[0])],
                  threshold=float(threshold), alpha=float(alpha),
                  degrees_of_freedom=n - 1, interval_method="approximate Student t across independent streams",
                  simultaneous_scope="Bonferroni across this network's time constants only",
                  precision_scope="conditional on this frozen network and its fitted readout; excludes training-seed and readout-fit variation",
                  mean_horizon=mean_horizon,
                  uncertainty_horizon=dict(status=status,
                      lower=None if not prefix else float(taus[prefix - 1]),
                      upper=None if upper_index is None else float(taus[upper_index]),
                      unresolved_time_constants=taus[labels == "unresolved"].tolist(),
                      lower_curve_horizon=kernel_horizon(taus, lower, threshold),
                      upper_curve_horizon=kernel_horizon(taus, upper, threshold)),
                  descriptive_log_tau_interpolation=interpolation,
                  interpolation_scope="linear score in log tau between the mean curve's adjacent crossing points; descriptive, not an uncertainty-resolved horizon")
    if original_taus is not None:
        indices = [np.flatnonzero(taus == float(tau)) for tau in original_taus]
        result["original_grid_mean_horizon"] = (
            kernel_horizon(original_taus, mean[[int(j[0]) for j in indices]], threshold)
            if all(len(j) == 1 for j in indices) else None)
    return result


def requested_prefixes(score_rows):
    """An observed violation resolves failure even if another lag is unknown."""
    result, labels = [], []
    for row in score_rows:
        labels.append(row["threshold_classification"])
        status = ("failed" if "fail" in labels else
                  "attained" if all(label == "pass" for label in labels) else "unresolved")
        result.append(dict(requested_horizon=row["tau"], status=status,
            measured_prefix=[point["tau"] for point in score_rows[:len(labels)]]))
    return result


def pooled_settings(profile, cfg):
    if profile not in ("smoke", "full"):
        raise ValueError("pooled reach requires smoke or full")
    smoke = profile == "smoke"
    original_grid = list(cfg["kernel_taus"])
    if not smoke and (original_grid != [30., 100., 300., 1000., 1780., 3000., 5620., 10000.]
                      or cfg["kernel_train_samples"] != 16384
                      or cfg["kernel_history_steps"] != 300300):
        raise ValueError("pooled amendment requires the reviewed full development recipe")
    # Retain the diagnostic's network warm-up, independent of the extended grid.
    warmup = math.ceil(cfg["task_design"]["burnin_input_steps"]
                        + cfg["kernel_warmup_times"] * max(original_grid))
    grid = original_grid + ([20., 36.] if smoke else [17800., 31600.])
    if sorted(set(grid)) != grid or cfg["kernel_history_steps"] < warmup:
        raise ValueError("invalid pooled grid or history")
    return dict(contract=CONTRACT, rng_namespace=RNG_NAMESPACE,
        input_dim=cfg["input_dim"], fitting_blocks=3,
        samples_per_block=cfg["kernel_train_samples"],
        total_fitting_samples=3 * cfg["kernel_train_samples"],
        ridge=.0001, intercept_penalized=False, taus=grid, threshold=.5, alpha=.05,
        primary_tau=original_grid[len(original_grid)//2] if smoke else 3000.,
        test_replicates=3 if smoke else 8, test_samples=512 if smoke else 200000,
        warmup_steps=warmup, history_steps=cfg["kernel_history_steps"],
        chunk_steps=128 if smoke else 4096,
        stream_design="SeedSequence([network_seed,79700000,role,stream,part]); paired across controls, independent across network seeds and fit/test roles",
        sample_budget_definition="one pooled fit on three independent histories; N is their total scored rows",
        ridge_scope="best tested diagnostic penalty, fixed before bank remeasurement; not a global optimum")


def endpoint(result):
    """Pure reduction of saved stream scores; shared by analysis and validation."""
    if result["status"] != "complete":
        return dict(kernel_measurement_status=result["status"], kernel_numerical_resolved=False,
            horizon=dict(status="unresolved", lower=None, upper=None))
    recipe = result["recipe"]
    if [r.get("stream") for r in result["evaluations"]] != list(range(recipe["test_replicates"])):
        raise storage.CheckpointIntegrityError("pooled endpoint lacks the planned evaluation streams")
    precision = summarize_scores(recipe["taus"], [r["scores"] for r in result["evaluations"]],
        recipe["threshold"], primary_tau=recipe["primary_tau"], alpha=recipe["alpha"])
    precision.update(n_fits=1, fitting_blocks=3, total_fit_samples=recipe["total_fitting_samples"],
        score_aggregation="one pooled readout", training_scores=result["training_scores"])
    return dict(kernel_measurement_status="complete", kernel_numerical_resolved=True,
        horizon=precision["mean_horizon"], reach_precision=precision,
        reach_prefix=dict(threshold=recipe["threshold"], scores=precision["scores"],
                          precision_scope=precision["precision_scope"]),
        requested_prefix_attainment=requested_prefixes(precision["scores"]),
        kernel_fit_replicates=1, kernel_train_samples_per_fit=recipe["total_fitting_samples"],
        kernel_fitting_blocks=3, kernel_samples_per_block=recipe["samples_per_block"],
        reach_endpoint_contract=CONTRACT)

