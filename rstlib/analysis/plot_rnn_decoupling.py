"""Artifact-only, seed-level report for the autonomous RNN diagnostic."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import logging
import math
from pathlib import Path
import sys

import numpy as np

from rstlib.analysis.plot_fisher_estimators import (
    _clean_json, _interval, finite_summary, holm_adjust, paired_comparison, read_rows, wilson_interval,
)
from rstlib.core.decoupling_inference import (
    REPLICATION_CONTRACT, missing_sign_sensitivity, plan, primary_time, replica_seed,
)
from rstlib.core.decoupling_population import ALL_NEURONS
from rstlib.core.io_utils import write_csv, write_json
from rstlib.core.strategy_comparison import truncated_pareto_symmetric_kl
from rstlib.analysis.plotting import DPI_SIMPLE


def number(row, key):
    try:
        return float(row.get(key))
    except (TypeError, ValueError):
        return float("nan")


def resolved(row):
    return str(row.get("valid", "")).lower() in {"true", "1"}


def endpoint_resolved(row, field):
    return str(row.get(field, row.get("valid", ""))).lower() in {"true", "1"}


LEGACY_EFFECTIVE_COUNT = "n_eff_independent_units"


def response_table(windows, cfg, *, legacy_effective_count=False):
    replication = cfg.get("inference_contract") == REPLICATION_CONTRACT
    fields = ["beta_hat", "empirical_tilt_information", "fitted_fisher_information", "variance_ratio",
              "tau_q95", "family_ks", "within_window_ks", "task_score", "boundary_hit_fraction",
              "tail_mass_given_active", "active_fraction", "population_turnover_fraction",
              "adjacent_snapshot_correlation"]
    if legacy_effective_count:
        fields.append(LEGACY_EFFECTIVE_COUNT)
    fields.append("lambda_central_ratio")
    index = {}
    for row in windows:
        key = (int(row["control_index"]), int(row["replica"]), int(row["elapsed_updates"]), row["branch"])
        if key in index:
            raise ValueError("duplicate diagnostic observation")
        index[key] = row
    output = []
    for c in range(len(cfg["control_values"])):
        for r in range(cfg["replicas"]):
            origin = index.get((c, r, 0, "origin"), {})
            for t in cfg["response_times"]:
                center = index.get((c, r, t, "center"), {})
                sham = index.get((c, r, t, "sham"), {})
                for a in cfg["amplitudes"]:
                    minus, plus = [index.get((c, r, t, f"a{a}_{sign:+d}"), {}) for sign in (-1, 1)]
                    valid = all(resolved(row) for row in (minus, center, plus))
                    item = dict(control_index=c, replica=r, elapsed_updates=t, amplitude=a, valid=valid)
                    for field in fields:
                        item[field] = number(center, field) if resolved(center) else None
                    if cfg.get("dataset") == "electricity":
                        # Forecast skill is available independently of fitted-tail resolution.
                        score = number(center, "task_score")
                        item["task_score"] = score if np.isfinite(score) else None
                    if replication:
                        for field, flag in (("tau_q95", "q95_resolved"),
                                            ("empirical_tilt_information", "tilt_resolved")):
                            item[field] = number(center, field) if endpoint_resolved(center, flag) else None
                        item["law_response_status"] = "resolved" if valid else "unresolved_local_response"
                        item["unresolved_branches"] = ",".join(name for name, row in
                            (("minus", minus), ("center", center), ("plus", plus)) if not resolved(row))
                    item["drift"] = (number(center, "beta_hat")-number(origin, "beta_hat")
                                     if resolved(center) and resolved(origin) else None)
                    if valid:
                        lo, mid, hi = [number(row, "beta_hat") for row in (minus, center, plus)]
                        gain = (hi-lo)/(2*a)
                        info = number(center, "fitted_fisher_information")
                        distance = lambda x: truncated_pareto_symmetric_kl(x, mid, cfg["tau_min"], cfg["tau_max"])
                        item.update(signed_gain=gain, signed_asymmetry=hi+lo-2*mid,
                                    fitted_motion=(distance(lo)+distance(hi))/2,
                                    fitted_pullback=info*gain**2, local_prediction=.5*info*gain**2*a*a,
                                    sham_motion=distance(number(sham, "beta_hat")) if resolved(sham) else None)
                    elif replication and resolved(center) and resolved(sham):
                        item["sham_motion"] = truncated_pareto_symmetric_kl(number(sham, "beta_hat"),
                            number(center, "beta_hat"), cfg["tau_min"], cfg["tau_max"])
                    output.append(item)
    return output


def summarize(responses, cfg):
    time = primary_time(cfg)
    replication = cfg.get("inference_contract") == REPLICATION_CONTRACT
    rng = np.random.default_rng(cfg["seed"]+90000000)
    def interval(values):
        return finite_summary([np.nan if x is None else x for x in values], rng, cfg["bootstrap"])
    cells = []
    metrics = ["signed_gain", "beta_hat", "empirical_tilt_information", "fitted_fisher_information",
               "fitted_motion", "local_prediction", "sham_motion", "tau_q95", "variance_ratio", "family_ks",
               "drift", "signed_asymmetry", "task_score", "boundary_hit_fraction", "within_window_ks",
               "tail_mass_given_active", "active_fraction", "population_turnover_fraction",
               "adjacent_snapshot_correlation"]
    # One seeded bootstrap stream is shared across metrics. Historical archives
    # sampled this diagnostic before lambda_central_ratio and the next cell.
    if responses and LEGACY_EFFECTIVE_COUNT in responses[0]:
        metrics.append(LEGACY_EFFECTIVE_COUNT)
    metrics.append("lambda_central_ratio")
    for c in range(len(cfg["control_values"])):
        for t in cfg["response_times"]:
            for a in cfg["amplitudes"]:
                rows = [r for r in responses if (r["control_index"], r["elapsed_updates"], r["amplitude"]) == (c,t,a)]
                item = dict(control_index=c, control=cfg["control_values"][c], elapsed_updates=t, amplitude=a,
                            metrics={k: interval([r.get(k) for r in rows]) for k in metrics})
                gain = item["metrics"]["signed_gain"]
                ci = gain["ci"]
                item["gain_magnitude"] = dict(mean=abs(gain["mean"]) if gain["mean"] is not None else None,
                    ci=([0. if ci[0] <= 0 <= ci[1] else min(abs(x) for x in ci), max(abs(x) for x in ci)] if ci else None),
                    n_finite=gain["n_finite"], n_planned=gain["n_planned"])
                item["gain_direction_status"] = ("negative" if ci and ci[1] < 0 else
                                                  "positive" if ci and ci[0] > 0 else "bounded_unresolved")
                cells.append(item)
    final = {(r["control_index"], r["replica"]): r for r in responses
             if r["elapsed_updates"] == time and r["amplitude"] == min(cfg["amplitudes"])}
    contrasts = []
    for name in ("oriented_gain_loss", "empirical_tilt_increase", "log_q95_broadening"):
        differences = []
        for replica in range(cfg["replicas"]):
            narrow, broad = [final[c, replica] for c in (0, len(cfg["control_values"])-1)]
            if name == "oriented_gain_loss":
                value = number(broad, "signed_gain")-number(narrow, "signed_gain")
            elif name == "empirical_tilt_increase":
                value = number(broad, "empirical_tilt_information")-number(narrow, "empirical_tilt_information")
            else:
                value = np.log(number(broad, "tau_q95")/number(narrow, "tau_q95"))
            differences.append(value)
        test = paired_comparison(differences, np.zeros(cfg["replicas"]), rng=rng, bootstrap=cfg["bootstrap"])
        contrasts.append(dict(name=name, mean_difference=test["mean_error_difference"],
                              complete=test["complete"], p_sign=test["p_sign"],
                              positive_pairs=int(sum(x > 0 for x in differences)), n_planned=cfg["replicas"]))
        if replication:
            sensitivity = missing_sign_sensitivity(differences)
            required = math.ceil(cfg["minimum_resolution_fraction"] * cfg["replicas"])
            contrasts[-1].update(missing_sensitivity=sensitivity, required_resolved=required,
                                 resolution_sufficient=cfg["replicas"]-sensitivity["n_missing"] >= required)
    for item, adjusted in zip(contrasts, holm_adjust([x["p_sign"] for x in contrasts])):
        item["p_holm"] = adjusted
    if replication:
        adjusted = holm_adjust([x["missing_sensitivity"]["p_worst"] for x in contrasts])
        negative_route = all(cell["gain_direction_status"] == "negative" for cell in cells
                             if cell["control_index"] in (0, len(cfg["control_values"])-1)
                             and cell["elapsed_updates"] == time and cell["amplitude"] == min(cfg["amplitudes"]))
        for item, p in zip(contrasts, adjusted):
            item.update(p_worst_holm=p, expected_route_resolved=(negative_route if item["name"] == "oriented_gain_loss" else True))
            item["direction_supported"] = bool(item["resolution_sufficient"] and item["expected_route_resolved"]
                and item["missing_sensitivity"]["minimum_positive_minus_negative"] > 0 and p < cfg["alpha"])
    scale_checks = []
    for c in range(len(cfg["control_values"])):
        for t in cfg["response_times"]:
            paired = {(r["replica"], r["amplitude"]): r for r in responses
                      if r["control_index"] == c and r["elapsed_updates"] == t}
            diff = [number(paired[r, max(cfg["amplitudes"])], "signed_gain")-
                    number(paired[r, min(cfg["amplitudes"])], "signed_gain") for r in range(cfg["replicas"])]
            scale_checks.append(dict(control_index=c, elapsed_updates=t, larger_minus_smaller_gain=interval(diff)))
    result = dict(cells=cells, contrasts=contrasts, scale_checks=scale_checks)
    if replication:
        checks = []
        for cell in cells:
            rows = [r for r in responses if (r["control_index"], r["elapsed_updates"], r["amplitude"]) ==
                    (cell["control_index"], cell["elapsed_updates"], cell["amplitude"])]
            excess = interval([number(r, "fitted_motion")-number(r, "sham_motion") for r in rows])
            checks.append(dict(control_index=cell["control_index"], elapsed_updates=cell["elapsed_updates"],
                               amplitude=cell["amplitude"], motion_minus_sham=excess,
                               scope="paired descriptive interval; not a null-floor subtraction or derivative certificate"))
        result.update(inference_contract=REPLICATION_CONTRACT, primary_response_time=time,
                      response_checks=checks, planning=plan(cfg),
                      primary_contrasts_supported=(cfg["profile"] == "full" and all(x["direction_supported"] for x in contrasts)),
                      claim_scope="Finite-time sign contrasts only, not a stationary derivative, trained-family Fisher "
                      "divergence, operational success, or power guarantee. Smoke is mechanics-only.")
    return result


def render(summary, cfg, root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cells = [x for x in summary["cells"] if x["elapsed_updates"] == primary_time(cfg)
             and x["amplitude"] == min(cfg["amplitudes"])]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    labels = {"gain_magnitude": r"$|\overline{\widehat g_z}|$",
              "empirical_tilt_information": r"$\widehat{\mathrm{Var}}(\log(\tau/u))$",
              "fitted_fisher_information": r"$\mathcal{I}_c(\widehat\beta_T)$ (model)",
              "tau_q95": r"$\tau_{0.95}$", "fitted_motion": "Measured fitted-law motion",
              "local_prediction": "Local quadratic reference", "sham_motion": "Sham motion"}
    for ax, keys, title in zip(axes.flat,
            [("gain_magnitude",), ("empirical_tilt_information", "fitted_fisher_information"),
             ("tau_q95",), ("fitted_motion", "local_prediction", "sham_motion")],
            ["Directional response", "Tilt information and model reference", "Observed spectral broadening", "Fitted-law control response"]):
        for key, color in zip(keys, ("#187c75", "#bd4c45", "#666666")):
            points = []
            for cell in cells:
                value = cell["gain_magnitude"] if key == "gain_magnitude" else cell["metrics"][key]
                beta = cell["metrics"]["beta_hat"]
                if beta["mean"] is None or value["mean"] is None:
                    continue
                x, y = beta["mean"], value["mean"]
                xerr = np.abs(np.array(beta["ci"])-x).reshape(2,1) if beta["ci"] else None
                yerr = np.abs(np.array(value["ci"])-y).reshape(2,1) if value["ci"] else None
                ax.errorbar(x, y, xerr=xerr, yerr=yerr, fmt="o" if value["ci"] else "x", color=color, capsize=3)
                points.append((x,y))
            if points:
                points.sort()
                ax.plot(*np.array(points).T, color=color, linestyle="--" if "fitted_fisher" in key or key == "local_prediction" else "-",
                        label=labels[key])
        ax.set(title=title, xlabel=r"Effective tail exponent $\widehat\beta_T$")
        ax.grid(alpha=.2)
        if ax.lines:
            ax.legend(fontsize=8)
        else:
            ax.text(.5,.5,"Numerically unresolved", ha="center", transform=ax.transAxes)
    axes[0,0].set_ylabel(r"Directional response $|\overline{\widehat g_z(t)}|$")
    axes[0,1].set_ylabel("Information")
    axes[1,0].set_ylabel(r"Active-population $\tau_{0.95}$")
    axes[1,1].set_ylabel("Average symmetric KL")
    label = ("Electricity, 6-hour forecasting" if cfg.get("dataset") == "electricity" else "Finite-time RNN response")
    role = f" ({cfg.get('execution_role', 'smoke')})" if cfg.get("dataset") == "electricity" else ""
    fig.suptitle(f"{label}{role}: {primary_time(cfg)} optimizer updates" if cfg.get("dataset") == "electricity"
                 else f"Finite-time RNN response: {primary_time(cfg)} updates")
    fig.savefig(root/"rnn_decoupling.png", dpi=DPI_SIMPLE)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), layout="constrained")
    for c, eta in enumerate(cfg["control_values"]):
        selected = [x for x in summary["cells"] if x["control_index"] == c
                    and x["amplitude"] == min(cfg["amplitudes"])]
        for ax, field in zip(axes, ("signed_gain", "drift", "sham_motion")):
            values = [(x["elapsed_updates"], x["metrics"][field]) for x in selected
                      if x["metrics"][field]["mean"] is not None]
            if not values:
                continue
            color = None
            for t, value in values:
                err = np.abs(np.array(value["ci"])-value["mean"]).reshape(2,1) if value["ci"] else None
                artist = ax.errorbar(t, value["mean"], yerr=err, fmt="o", color=color, capsize=3)
                color = artist.lines[0].get_color()
            ax.plot([t for t, _ in values], [v["mean"] for _, v in values], color=color,
                    label=rf"$\eta_G={eta:g}$")
    for ax, title in zip(axes, (r"Signed response $\widehat g_z(t)$",
                               r"Autonomous drift $\Delta\widehat\beta_T$", "Sham fitted-law motion")):
        ax.set(title=title, xlabel="Updates after perturbation")
        ax.axvline(primary_time(cfg), linestyle=":", color="0.5")
        ax.grid(alpha=.2)
    if axes[0].get_legend_handles_labels()[0]:
        axes[0].legend(fontsize=8)
    if cfg.get("dataset") == "electricity":
        fig.suptitle(f"Electricity, 6-hour forecasting{role}")
    fig.savefig(root/"rnn_decoupling_timecourses.png", dpi=DPI_SIMPLE)
    plt.close(fig)

    if cfg.get("dataset") == "electricity":
        fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
        for c, eta in enumerate(cfg["control_values"]):
            points = [cell for cell in summary["cells"]
                      if cell["control_index"] == c and cell["amplitude"] == min(cfg["amplitudes"])
                      and cell["metrics"]["task_score"]["mean"] is not None]
            if not points:
                continue
            times = [cell["elapsed_updates"] for cell in points]
            scores = [cell["metrics"]["task_score"]["mean"] for cell in points]
            line, = ax.plot(times, scores, "o-", label=rf"$\eta_G={eta:g}$")
            for cell in points:
                value = cell["metrics"]["task_score"]
                if value["ci"]:
                    ax.errorbar(cell["elapsed_updates"], value["mean"],
                        yerr=np.abs(np.array(value["ci"])-value["mean"]).reshape(2, 1),
                        color=line.get_color(), capsize=3)
        ax.axhline(0., color=".5", linestyle=":")
        calendar = "final-test" if cfg.get("final_test_partition_used") else "development"
        ax.set(title=f"Electricity: 6-hour {calendar} forecast skill{role}",
               xlabel="Optimizer updates after perturbation (center branch)",
               ylabel="1 − MSE / fixed training baseline MSE")
        ax.grid(alpha=.2)
        if ax.get_legend_handles_labels()[0]:
            ax.legend()
        fig.savefig(root/"electricity_forecast_skill.png", dpi=DPI_SIMPLE)
        plt.close(fig)


def _same_values(first, second):
    if isinstance(first, dict):
        return isinstance(second, dict) and first.keys() == second.keys() and all(
            _same_values(value, second[key]) for key, value in first.items())
    if isinstance(first, list):
        return isinstance(second, list) and len(first) == len(second) and all(
            _same_values(a, b) for a, b in zip(first, second))
    if isinstance(first, (int, float)) and not isinstance(first, bool):
        return isinstance(second, (int, float)) and math.isclose(first, second, rel_tol=1e-10, abs_tol=1e-12)
    return first == second


ELECTRICITY_CONTRACT = "electricity_single_head_decoupling_development_v1"
ELECTRICITY_FULL_CONTRACT = "electricity_single_head_decoupling_validation_v1"
ELECTRICITY_FULL_KEYS = frozenset(("seed", "replicas", "hidden_size", "batch_size", "train_steps",
    "measurement_steps", "measurement_snapshots", "probe_batch_size", "probe_scored_steps",
    "rayleigh_samples", "bootstrap", "control_values", "amplitudes", "response_times",
    "primary_response_time", "forecast_score_batches"))


def _archived_electricity_protocol(path):
    """Verify the fixed declaration stored inside a completed electricity archive."""
    raw = path.read_bytes()
    declared = json.loads(raw)
    if (type(declared.get("schema_version")) is not int or declared.get("schema_version") != 1 or declared.get("status") != "declared_full_validation"
            or declared.get("experiment") != "exp1_decoupling" or declared.get("dataset") != "electricity"
            or declared.get("profile") != "full" or declared.get("workflow_contract") != ELECTRICITY_FULL_CONTRACT
            or declared.get("training_partition") != "train" or declared.get("spectral_partition") != "probe"
            or declared.get("forecast_score_partition") != "test"
            or declared.get("no_outcome_adaptation") is not True or declared.get("no_automatic_retries") is not True
            or set(declared.get("overrides", {})) != ELECTRICITY_FULL_KEYS):
        raise ValueError("invalid declared electricity Exp1 full protocol")
    settings = declared["overrides"]
    expected = dict(replicas=32,hidden_size=64,batch_size=4,train_steps=2048,
        measurement_steps=8,measurement_snapshots=4,probe_batch_size=4,probe_scored_steps=128,
        rayleigh_samples=64,bootstrap=3000,control_values=[.003,.009,.027,.081],
        amplitudes=[.04,.08],response_times=[200,800,2400],primary_response_time=800,forecast_score_batches=128)
    if any(settings[key] != value or (type(value) is int and type(settings[key]) is not int)
           for key, value in expected.items()):
        raise ValueError("full electricity Exp1 protocol differs from the reviewed fixed design")
    seed = settings["seed"]
    if type(seed) is not int or not 0 <= seed < 2**31-100000000:
        raise ValueError("invalid full electricity seed")
    return declared, hashlib.sha256(raw).hexdigest()


def analyze(root, *, supplement_only=False, paper_dir=None, all_neurons=False, dataset=None):
    root = Path(root)
    cfg = json.loads((root/"resolved_config.json").read_text())
    if dataset is not None and cfg.get("dataset", "synthetic") != dataset:
        raise ValueError("requested dataset differs from the archived decoupling dataset")
    if cfg.get("dataset") == "electricity" and paper_dir is not None:
        raise ValueError("electricity figures remain in their own archive; manuscript export is disabled")
    replication = cfg.get("inference_contract") == REPLICATION_CONTRACT
    time = primary_time(cfg)
    metadata = json.loads((root/"run_metadata.json").read_text())
    if metadata["status"] != "complete":
        raise ValueError("diagnostic is still running or fatally failed; report only completed runs")
    if cfg.get("dataset") == "electricity":
        full = cfg.get("profile") == "full"
        expected_contract = ELECTRICITY_FULL_CONTRACT if full else ELECTRICITY_CONTRACT
        if (metadata.get("dataset") != "electricity" or metadata.get("data_identity") != cfg.get("data_identity")
                or metadata.get("dataset_contract") != cfg.get("dataset_contract")
                or cfg.get("dataset_contract") != expected_contract
                or cfg.get("trained_forecast_horizons_hours") != [6]
                or cfg.get("final_test_partition_used") is not full
                or type(metadata.get("final_test_partition_used")) is not bool
                or (not full and metadata["final_test_partition_used"])):
            raise ValueError("electricity archive dataset/task identity differs")
        if full:
            required_files = {"resolved_config.json","planning.json","electricity_full_protocol.json","windows.csv","failures.json"}
            artifacts = metadata.get("artifact_sha256",{})
            if (metadata.get("integrity_contract") != "sealed_source_configuration_protocol_and_tables_v1"
                    or set(artifacts) != required_files or metadata.get("final_test_partition_planned") is not True
                    or metadata.get("resolved_config_sha256") != artifacts.get("resolved_config.json")
                    or metadata.get("planning_sha256") != artifacts.get("planning.json")
                    or any(hashlib.sha256((root/name).read_bytes()).hexdigest() != digest
                           for name,digest in artifacts.items())):
                raise ValueError("full electricity archive artifact identity differs")
            if cfg.get("electricity_protocol_snapshot") != "electricity_full_protocol.json":
                raise ValueError("invalid full electricity protocol snapshot location")
            declaration, digest = _archived_electricity_protocol(root/cfg["electricity_protocol_snapshot"])
            if (digest != cfg.get("electricity_protocol_sha256") or digest != metadata.get("electricity_protocol_sha256")
                    or cfg.get("decoupling_score_split") != "test" or cfg.get("execution_role") != "full_validation"
                    or metadata.get("execution_role") != "full_validation"
                    or cfg.get("used_data_partitions") != ["train","probe","test"]
                    or any(cfg.get(key) != value for key,value in declaration["overrides"].items())
                    or any(cfg["data_identity"].get(key) != value for key,value in declaration["data_identity"].items())
                    or cfg["budget"]["maximum_optimizer_updates"] != declaration["maximum_optimizer_updates"]):
                raise ValueError("full electricity archive differs from its frozen protocol")
    if replication:
        archived_plan = json.loads((root/"planning.json").read_text())
        expected_plan = plan(cfg)
        keys = ("contract", "common_primary_time", "maximum_optimizer_updates")
        # Archives written before the rename store the seed count as "planned_ladders".
        def planned_seeds(plan_record):
            return plan_record.get("planned_seeds", plan_record.get("planned_ladders"))
        if (any(archived_plan[key] != expected_plan[key] for key in keys)
                or planned_seeds(archived_plan) != planned_seeds(expected_plan)) or any(
                not math.isclose(archived_plan["selected_scenario"][key], value, rel_tol=1e-12, abs_tol=1e-12)
                for key, value in expected_plan["selected_scenario"].items()):
            raise ValueError("archived sample planning does not match the resolved configuration")
    windows = read_rows(root/"windows.csv")
    if cfg.get("dataset") == "electricity" and cfg.get("profile") == "full":
        if (any(row.get("forecast_score_split") != "test" or int(row.get("forecast_score_windows",0)) != 512
                for row in windows) or (windows and not metadata["final_test_partition_used"])):
            raise ValueError("full electricity forecast-score access disagrees with the archive")
    manifest = json.loads((root/"failures.json").read_text())
    expected = {(c,r) for c in range(len(cfg["control_values"])) for r in range(cfg["replicas"])}
    nets = {(n["control_index"],n["replica"]): n for n in manifest["networks"]}
    if set(nets) != expected or len(nets) != len(manifest["networks"]):
        raise ValueError("incomplete or duplicate planned network manifest")
    branches = {"center": 0., "sham": cfg["sham_step"],
                **{f"a{a}_{s:+d}": s*a for a in cfg["amplitudes"] for s in (-1,1)}}
    planned = {(0, b): 0. for b in ("early", "origin")}
    planned.update({(t,b): kick for t in cfg["response_times"] for b,kick in branches.items()})
    seen = {key: set() for key in expected}
    for row in windows:
        key = (int(row["control_index"]), int(row["replica"]))
        cell = (int(row["elapsed_updates"]), row["branch"])
        if (key not in expected or cell not in planned or cell in seen[key]
                or int(row["seed"]) != replica_seed(cfg,key[1])
                or float(row["control"]) != cfg["control_values"][key[0]]
                or float(row["kick"]) != planned[cell]):
            raise ValueError("invalid or duplicate planned diagnostic observation")
        path = (root/row["spectrum"]).resolve()
        if root.resolve() not in path.parents or not path.is_file():
            raise ValueError("missing or external spectrum artifact")
        seen[key].add(cell)
    for key, net in nets.items():
        if net["status"] == "complete":
            if seen[key] != set(planned):
                raise ValueError("completed network has missing observations")
        elif net["status"] != "numerical_failure" or not any(
                (f["control_index"],f["replica"]) == key for f in manifest["failures"]):
            raise ValueError("missing network lacks a numerical-failure record")
    archived = None
    legacy_effective_count = False
    if supplement_only or all_neurons:
        archived = json.loads((root/"summary.json").read_text())
        legacy_effective_count = any(LEGACY_EFFECTIVE_COUNT in cell["metrics"] for cell in archived["cells"])
    responses = response_table(windows, cfg, legacy_effective_count=legacy_effective_count)
    summary = summarize(responses, cfg)
    if replication:
        summary["planning"] = archived_plan
    summary.update(scope=cfg["scope"], n_failures=len(manifest["failures"]),
                   n_planned_networks=len(expected), fisher_ceiling=math.log(cfg["tau_max"]/cfg["tau_min"])**2/12,
                   input_sha256={p: hashlib.sha256((root/p).read_bytes()).hexdigest() for p in
                                 ("resolved_config.json", "windows.csv", "run_metadata.json", "failures.json")})
    if cfg.get("dataset") == "electricity":
        summary.update(dataset="electricity", data_identity=cfg["data_identity"],
            execution_role=cfg["execution_role"], task_design=cfg["task_design"],
            probe_window=cfg["probe_window"], final_test_partition_used=metadata["final_test_partition_used"])
        if cfg.get("profile") == "full":
            summary["input_sha256"][cfg["electricity_protocol_snapshot"]] = cfg["electricity_protocol_sha256"]
            summary.update(task_score_role=cfg["task_score_role"],forecast_score_partition="test",
                           final_test_partition_planned=True)
    if replication:
        summary["input_sha256"]["planning.json"] = hashlib.sha256((root/"planning.json").read_bytes()).hexdigest()
    summary["numerical_failures_by_control"] = []
    for c, eta in enumerate(cfg["control_values"]):
        count = sum(f["control_index"] == c for f in manifest["failures"])
        summary["numerical_failures_by_control"].append(dict(control=eta, failures=count,
            planned=cfg["replicas"], marginal_wilson_ci=wilson_interval(count, cfg["replicas"])))
    summary["observation_status_counts"] = dict(Counter(row.get("measurement_status",
        "resolved_law" if resolved(row) else "measurement_unresolved") for row in windows))
    if archived is not None:
        if archived.get("input_sha256") != summary["input_sha256"]:
            raise ValueError("registered summary input hashes changed; supplement refused")
        for key in ("cells", "contrasts", "primary_contrasts_supported", "inference_contract",
                    "primary_response_time", "scale_checks", "response_checks"):
            if not _same_values(archived.get(key), summary.get(key)):
                raise ValueError(f"registered analysis does not reproduce ({key}); supplement refused")
        if all_neurons:
            from rstlib.analysis.rnn_population_review import write_population_review
            return write_population_review(root, windows, cfg, archived, paper_dir=paper_dir,
                                           legacy_effective_count=legacy_effective_count)
        from rstlib.analysis.rnn_decoupling_review import write_review
        write_review(root, windows, responses, cfg, archived, paper_dir=paper_dir)
        return archived
    write_csv(root/"responses.csv", _clean_json(responses))
    write_json(root/"summary.json", _clean_json(summary))
    lines = ["# Trained-RNN Decoupling Diagnostic", "", cfg["scope"], "",
             f"Profile: {cfg['profile']}; {cfg['replicas']} independent random seeds, one network per control; device: {metadata['device']}. "
             f"Numerical failures: {summary['n_failures']}/{len(expected)} planned networks.", "",
             ("Smoke checks mechanics only. Full tests the prospectively specified finite-time directional contrasts."
              if replication else "Smoke checks mechanics only. Full remains an exploratory mechanism diagnostic, not a confirmatory verdict."),
             "Intervals resample independent seeds, not neurons or snapshots. Missing cells retain their planned denominator; "
             + ("intervals describe observed subsets; primary sign tests maximize p over all missing-sign assignments."
                if replication else "intervals describe observed subsets and incomplete contrasts receive no significance test."), "",
             f"## {'Primary-Time' if replication else 'Final-Time'} Measurements ({time} updates)", "",
             "Smaller kick; center (no-kick) laws at the same training age. Gain is signed before aggregation; "
             "the figure transforms its interval to a nonnegative magnitude, retaining zero crossings.", "",
             "Cross markers in the figure have fewer than two resolved seeds, so no interval is available.", "",
             "| eta_G | beta n / gain n (planned) | beta | signed gain | empirical tilt | fitted Fisher | q95 | variance ratio | family KS |",
             "|---|---|---|---|---|---|---|---|---|"]
    if cfg.get("dataset") == "electricity":
        lines[4:4] = [
            f"Dataset: electricity; role: {cfg['execution_role']}; one trained 6-hour forecast head, "
            f"{cfg['forecast_context_hours']} hours of context. The second head is frozen and unused.",
            "Training uses train; spectral measurement uses probe; " +
            ("forecast scoring uses the final test partition, without fitting or protocol adaptation. "
             if cfg["final_test_partition_used"] else
             "forecast scoring uses development. The final test partition is untouched. ") +
            (f"Actual final-test access recorded: {metadata['final_test_partition_used']}. "
             if cfg["final_test_partition_used"] else "") +
            "Skill is normalized by a fixed training-only baseline error, "
            "not by held-out variance and not interpreted as a memory horizon.",
            f"Probe window: {cfg['probe_window']}. Prepared data SHA256: {cfg['data_identity']['prepared_sha256']}.",
            "Forecast scores remain reportable when the fitted-tail exponent is unresolved. "
            "See electricity_forecast_skill.png; intervals use network seeds, not client windows.", ""]
    for cell in summary["cells"]:
        if cell["elapsed_updates"] != time or cell["amplitude"] != min(cfg["amplitudes"]):
            continue
        metrics = cell["metrics"]
        lines.append(f"| {cell['control']} | {metrics['beta_hat']['n_finite']} / {metrics['signed_gain']['n_finite']} "
                     f"({cfg['replicas']}) | " + " | ".join(_interval(metrics[k]) for k in
                     ("beta_hat", "signed_gain", "empirical_tilt_information", "fitted_fisher_information", "tau_q95", "variance_ratio", "family_ks"))+" |")
    lines += ["", "## Planned Endpoint Contrasts", "",
              f"Broad versus narrow controls, common time {time}, smaller kick; positive differences have the predicted orientation. "
              "Gain loss assumes a negative response at both controls; inspect signed intervals. "
              "Exact two-sided paired sign tests concern direction probabilities, not mean effects. "
              "Holm correction covers all three planned contrasts, including unavailable tests.", "",
              "| Contrast | Mean difference [95% CI] | Complete pairs | "
              + ("Worst-case Holm p |" if replication else "Holm p |"),
              "|---|---|---|---|"]
    for item in summary["contrasts"]:
        interval = item["mean_difference"]
        p = item["p_worst_holm"] if replication else item["p_holm"]
        lines.append(f"| {item['name']} | {_interval(interval)} | {interval['n_finite']}/{interval['n_planned']} | "
                     f"{p if p is not None else 'unresolved'} |")
    if replication:
        lines += ["", "### Registered Missing-Sign Analysis", "",
                  "Positive, negative and tied assignments are enumerated; the maximum exact p is Holm-adjusted "
                  "across all three contrasts. At least 90% must resolve for each contrast. This bounds directional "
                  "evidence, not missing effect sizes. Observed-subset tests are supplementary and retained in summary.json.", "",
                  "| Contrast | Missing / planned | Worst-case Holm p | Direction supported |",
                  "|---|---|---|---|"]
        for item in summary["contrasts"]:
            lines.append(f"| {item['name']} | {item['missing_sensitivity']['n_missing']}/{cfg['replicas']} | "
                         f"{item['p_worst_holm']:.6g} | {item['direction_supported']} |")
        lines += ["", f"All three primary contrasts supported (full only): {summary['primary_contrasts_supported']}.",
                  summary["claim_scope"], "", "### Sample Planning", "", summary["planning"]["assumptions"],
                  f"Selected scenario: {summary['planning']['selected_scenario']}. See planning.json for the sensitivity table.",
                  "", "### Response Resolution", "",
                  "Paired motion-minus-sham intervals are descriptive, not multiplicity-adjusted qualification tests. "
                  "A zero-crossing interval does not resolve controlled motion above sham. Do not replace the "
                  "primary horizon or amplitude with whichever secondary result resolves.", "",
                  "| Control | Motion minus sham [95% CI] | Complete / planned |",
                  "|---|---|---|"]
        for check in summary["response_checks"]:
            if check["elapsed_updates"] == time and check["amplitude"] == min(cfg["amplitudes"]):
                value = check["motion_minus_sham"]
                lines.append(f"| {cfg['control_values'][check['control_index']]} | {_interval(value)} | "
                             f"{value['n_finite']}/{value['n_planned']} |")
    lines += ["", "## Failures And Measurement Status", "",
              f"Observed window statuses: {summary['observation_status_counts']}.",
              "A nonfinite training failure is distinct from an out-of-range fitted-law measurement. "
              "This diagnostic has no holding target: an unavailable exponent is not automatically 'regime lost'. "
              "Earlier valid endpoints remain usable; late failures do not erase them. Tail variance and q95 have "
              "their own numerical availability in the replication, independent of fitted-beta resolution.", "",
              "| Control | Numerical failures / planned networks | Marginal 95% Wilson interval |",
              "|---|---|---|"]
    for row in summary["numerical_failures_by_control"]:
        lines.append(f"| {row['control']} | {row['failures']}/{row['planned']} | {row['marginal_wilson_ci']} |")
    lines += ["", "## Interpretation", "",
              "Empirical tilt is Var(log(tau/u)) estimated from the observed conditional tail. It equals beta-Fisher "
              "only under the specified exponential-family section; otherwise it is information of an empirical tilt, not "
              "the actual trained-family beta-Fisher. The fitted curvature is model-implied, not an independent estimator test. "
              "Family KS and the variance ratio diagnose that distinction; neither selects or deletes response paths.",
              f"Fixed support: fitted Fisher saturates at c^2/12 = {summary['fisher_ceiling']:.6g}. No literal divergence is claimed.",
              "The last panel compares fitted-law KL with 0.5 I_c G_z^2 delta_z^2 and the sham motion. "
              "It is a consistency check within the same fitted family, not independent full-law Fisher evidence. "
              "Passive attenuation does not imply susceptibility to every noise channel or certify active control.",
              "Both kick sizes and all observation times remain in responses.csv and summary.json. Scale differences, "
              "signed asymmetry, autonomous drift, within-window motion, boundary hits, activity turnover, tail mass, "
              "dependence diagnostics and held-out task scores are reported there, without forcing a stationary asymptote. "
              "A non-significant scale difference is not a linearity certificate. The conditional iid-unit n_eff is a "
              "planning diagnostic, not the number of independent statistical replicates. Broader q95 is not measured temporal reach."]
    (root/"report.md").write_text("\n".join(lines)+"\n")
    render(summary, cfg, root)
    from rstlib.analysis.rnn_decoupling_review import write_review
    write_review(root, windows, responses, cfg, summary, paper_dir=paper_dir)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--dataset", choices=("synthetic",),
                        help="Require this dataset identity in the selected saved archive.")
    parser.add_argument("--supplement-only", action="store_true",
                        help="verify the archived verdict, then write only supplementary review artifacts")
    population = parser.add_mutually_exclusive_group()
    population.add_argument("--all-neurons", action="store_true",
                            help="verify original analysis; reanalyze all archived neurons in all_neurons/ without replacing it")
    population.add_argument("--paper-population", action="store_true",
                            help="analyze all recorded neurons directly, or apply the verified population correction to older subset archives")
    parser.add_argument("--paper-dir", type=Path, help="also export the four paper panels and shared legend as 400 dpi PNGs")
    args = parser.parse_args(argv)
    if not args.output_dir.is_dir():
        parser.error("output_dir must be an existing diagnostic directory")
    cfg = json.loads((args.output_dir/"resolved_config.json").read_text())
    if args.dataset is not None and cfg.get("dataset", "synthetic") != args.dataset:
        parser.error("requested dataset differs from the archived decoupling dataset")
    if cfg.get("dataset") == "electricity" and args.paper_dir is not None:
        parser.error("electricity figures remain in the corresponding experiment archive")
    use_correction = args.all_neurons or (args.paper_population and cfg.get("decoupling_population") != ALL_NEURONS)
    logger = logging.Logger("rnn_decoupling_analysis", logging.INFO)
    handlers = [logging.FileHandler(args.output_dir/"analysis_review.log"), logging.StreamHandler(sys.stdout)]
    for handler in handlers:
        handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        logger.addHandler(handler)
    try:
        logger.info("[start] artifact-only analysis supplement_only=%s", args.supplement_only)
        analyze(args.output_dir, supplement_only=args.supplement_only, paper_dir=args.paper_dir,
                all_neurons=use_correction, dataset=args.dataset)
        report = "all_neurons/report.md" if use_correction else "supplementary_report.md" if args.supplement_only else "report.md"
        logger.info("Report: %s", args.output_dir/report)
        logger.info("[exit] status=0")
    except Exception:
        logger.exception("[exit] status=1")
        raise SystemExit(1)
    finally:
        for handler in handlers:
            handler.close()
            logger.removeHandler(handler)


if __name__ == "__main__":
    main()
