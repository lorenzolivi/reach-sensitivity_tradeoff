"""Artifact-only audits and plotting entry points for acquisition and holding."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rstlib.analysis.seed_statistics import estimate, display, read_rows
from rstlib.core.rnn_holding import campaign_seeds, offline_review
from rstlib.core.rnn_command import (
    ALL_NEURONS, FINITE_POSITIVE_RATES, law_estimator, population_contract,
    optimizer_rate_contract, BOUNDED_TRAINING, gradient_diagnostics,
)
from rstlib.core.rnn_reach import exact_binomial_two_sided
from rstlib.core.rnn_response import FAILURE_CONTRACT, probability_interval
from rstlib.analysis.plotting import DPI_SIMPLE


def rows(path):
    result = read_rows(path)
    for row in result:
        for key, value in row.items():
            if value in ("True", "False"):
                row[key] = value == "True"
            elif value == "":
                row[key] = None
    return result


def interval(values, cfg, planned, salt=0, threshold=None):
    values = [float(x) if x is not None else float("nan") for x in values]
    result = estimate(values, cfg, cfg["seed"]+salt, threshold)
    result.update(n_planned=planned, n_unresolved=planned-result["n_independent_seeds"],
                  scope="exploratory whole-seed interval; observed-subset estimate does not remove missing planned cases")
    return result


def kernel_contrasts(kernel_rows, cfg, *, control_indices=None):
    """Paired fresh-network contrasts; Holm family never selected from outcomes."""
    by = {(int(r["control_index"]), int(r["seed"]), r["tau"]): r["score"]
          for r in kernel_rows if r["phase"] == "validation"}
    declared = cfg.get("reach_primary_taus", [])
    family = declared or cfg["kernel_taus"]
    if control_indices is None:
        control_indices = (0, len(cfg["control_values"])-1)
    result = []
    for tau in cfg["kernel_taus"]:
        values = []
        for seed in campaign_seeds(cfg, "validation"):
            lo, hi = (by.get((i, seed, tau)) for i in control_indices)
            values.append(hi-lo if lo is not None and hi is not None and np.isfinite([lo, hi]).all() else None)
        item = interval(values, cfg, cfg["evaluation_seeds"], 91)
        nonzero = [v for v in values if v is not None and v != 0]
        positive = sum(v > 0 for v in nonzero)
        pvalue = (exact_binomial_two_sided(positive, len(nonzero))
                  if nonzero and (offline_review(cfg) or not item["n_unresolved"]) else None)
        result.append(dict(tau=tau, differences=values, positive=positive, negative=len(nonzero)-positive,
                           **item, exact_two_sided_sign_p=pvalue, holm_sign_p=None, in_test_family=tau in family,
                           missing_outcome_sensitivity=sign_missing_sensitivity(values),
                           worst_case_holm_sign_p=None))
    adjusted = 0.0
    tested = sorted((r for r in result if r["in_test_family"] and r["exact_two_sided_sign_p"] is not None),
                    key=lambda r: r["exact_two_sided_sign_p"])
    for rank, item in enumerate(tested):
        adjusted = max(adjusted, min(1., (len(family)-rank)*item["exact_two_sided_sign_p"]))
        item["holm_sign_p"] = adjusted
    adjusted = 0.0
    for rank, item in enumerate(sorted((r for r in result if r["in_test_family"]),
                                       key=lambda r: r["missing_outcome_sensitivity"]["worst_case_two_sided_p"])):
        adjusted = max(adjusted, min(1., (len(family)-rank)*item["missing_outcome_sensitivity"]["worst_case_two_sided_p"]))
        item["worst_case_holm_sign_p"] = adjusted
    report = dict(cells=result, family=list(family),
                scope=("prospectively specified secondary reach cells" if declared else
                       "exploratory Holm family includes every archived tau, including saturated cells"),
                test_scope="paired sign tests concern direction probability; bootstrap CIs concern mean score differences; neither tests horizon scaling")
    if offline_review(cfg):
        report["missing_data_scope"] = "Observed-subset p-values and intervals are reported even with missing planned seeds; they are not all-seed inference. Worst-case sign-assignment p-values retain all planned seeds. No automatic claim is assigned."
    return report


def sign_missing_sensitivity(values):
    """Envelope all missing signs, including ties; never impute score magnitudes."""
    observed = [float(v) for v in values if v is not None and np.isfinite(v)]
    positive, negative = sum(v > 0 for v in observed), sum(v < 0 for v in observed)
    missing = len(values)-len(observed)
    cases = [exact_binomial_two_sided(positive+p, positive+negative+p+n)
             if positive+negative+p+n else 1.0
             for p in range(missing+1) for n in range(missing-p+1)]
    return dict(n_planned=len(values), n_unknown=missing, observed_ties=sum(v == 0 for v in observed),
                observed_subset_two_sided_p=exact_binomial_two_sided(positive, positive+negative) if positive+negative else None,
                adverse_two_sided_p=exact_binomial_two_sided(positive, positive+negative+missing) if positive+negative+missing else 1.0,
                worst_case_two_sided_p=max(cases), minimum_positive_minus_negative=positive-negative-missing,
                scope="post-run missing-sign sensitivity; all positive/negative/tied assignments, not a bound on missing score magnitudes or the mean")


def passive_comparison(passive, floors, cfg):
    lookup = {(r["control_index"], r["seed"], r["elapsed_updates"]): r for r in floors}
    for row in passive:
        sham = lookup.get((row["control_index"], row["seed"], row["elapsed_updates"]))
        floor = sham.get("divergence_floor") if sham and sham["valid"] else None
        row["sham_floor"] = floor
        row["motion_to_sham_ratio"] = row["measured_motion"]/floor if row["valid"] and floor is not None and floor > 0 else None
    result = []
    for index in sorted({r["control_index"] for r in passive}):
        for t in cfg["response_times"]:
            local = [r for r in passive if r["control_index"] == index and r["elapsed_updates"] == t]
            quantities = {k: interval([r.get(k) if r["valid"] else None for r in local], cfg, cfg["evaluation_seeds"], 93)
                          for k in ("measured_motion", "predicted_motion", "sham_floor", "signed_asymmetry")}
            means = {k: v["estimate"] for k, v in quantities.items()}
            ratios = {k: means["measured_motion"]/means[k] if means["measured_motion"] is not None and means[k] is not None and means[k] > 0 else None
                      for k in ("predicted_motion", "sham_floor")}
            result.append(dict(control_index=index, elapsed_updates=t, quantities=quantities,
                               ratio_of_means=ratios,
                               per_seed_motion_to_sham=[r["motion_to_sham_ratio"] for r in local]))
    return result


def failure_audit(path, cfg, summary):
    if cfg.get("numerical_failure_contract") != FAILURE_CONTRACT:
        return dict(status="not_recorded_in_legacy_protocol", failures=[], groups=[])
    manifest = json.loads((path/"network_manifest.json").read_text())
    registry = json.loads((path/"numerical_failures.json").read_text())
    if manifest.get("contract") != FAILURE_CONTRACT or registry.get("contract") != FAILURE_CONTRACT:
        raise ValueError("numerical failure contract mismatch")
    digest = hashlib.sha256((path/"resolved_config.json").read_bytes()).hexdigest()
    if digest != manifest["resolved_config_sha256"] or digest != summary["resolved_config_sha256"]:
        raise ValueError("resolved configuration checksum mismatch")
    if manifest["frozen_predictions_sha256"] != summary["frozen_predictions_sha256"]:
        raise ValueError("prediction checksum and network manifest disagree")
    if (manifest["source_hashes"] != summary["source_hashes"]
            or manifest["completed_training_updates"] != summary["optimizer_updates"]
            or not 0 <= summary["optimizer_updates"] <= summary["attempted_training_updates"]
                   <= summary["reserved_optimizer_updates"] <= cfg["budget"]["maximum_optimizer_updates"]):
        raise ValueError("source provenance or update accounting disagree")
    networks, failures = manifest["networks"], registry["failures"]
    key = lambda r: (r["phase"], int(r["control_index"]), int(r["seed"]))
    expected = {(phase, i, campaign_seeds(cfg, phase)[r])
                for phase, count, offset in (("fit", cfg["selection_seeds"], 300000),
                                             ("validation", cfg["evaluation_seeds"], 1000000))
                for i in range(len(cfg["control_values"])) for r in range(count)}
    if len(networks) != len(expected) or {key(r) for r in networks} != expected:
        raise ValueError("network manifest differs from the planned denominator")
    by = {key(r): r for r in networks}
    failed = [r for r in networks if r["status"] == "numerical_failure"]
    if (len(failures) != len(failed) or len(failures) != summary["n_numerical_failures"]
            or len({f["failure_id"] for f in failures}) != len(failures)
            or {key(f) for f in failures} != {key(r) for r in failed}):
        raise ValueError("numerical failure registry and network statuses disagree")
    for f in failures:
        if (f["failure_id"] != by[key(f)]["failure_id"] or f["details"]["seed"] != f["seed"]
                or f["frozen_predictions_sha256"] != summary["frozen_predictions_sha256"]):
            raise ValueError("numerical failure identity or prediction freeze mismatch")
    if any(r["status"] not in ("complete", "numerical_failure", "not_started") for r in networks):
        raise ValueError("unfinished or unknown network status")
    if summary["status"] == "complete" and any(r["status"] == "not_started" for r in networks):
        raise ValueError("completed campaign left planned networks unattempted")
    if summary["status"] == "fit_incomplete":
        if (not any(r["phase"] == "fit" for r in failed) or summary["frozen_predictions_sha256"] is not None
                or (path/"frozen_predictions.json").exists()
                or any(r["status"] != "not_started" for r in networks if r["phase"] == "validation")):
            raise ValueError("fit failure must stop before nomination and validation")
    elif any(r["phase"] == "fit" for r in failed):
        raise ValueError("fit failures cannot enter a completed nomination")
    groups = []
    for phase in ("fit", "validation"):
        for i, eta in enumerate(cfg["control_values"]):
            local = [r for r in networks if r["phase"] == phase and r["control_index"] == i]
            count = sum(r["status"] == "numerical_failure" for r in local)
            pending = sum(r["status"] == "not_started" for r in local)
            stages = {}
            for f in failures:
                if f["phase"] == phase and f["control_index"] == i:
                    stage = f["details"]["context"].get("stage", "unknown")
                    stages[stage] = stages.get(stage, 0)+1
            groups.append(dict(phase=phase, control_index=i, control_value=eta, planned=len(local),
                attempted=len(local)-pending, failed=count, completed=len(local)-pending-count, unattempted=pending,
                failure_probability_interval=probability_interval(count, pending, len(local), cfg["confidence"]),
                stages=stages))
    return dict(status="verified", groups=groups, failures=failures,
                scope="within-campaign failure counts by control and seed role; exact marginal intervals include unattempted cases as unknown; historical runs and numerical replays are not pooled")


def optimizer_rate_diagnostics(run_dir, cfg):
    contract = optimizer_rate_contract(cfg)
    if contract != FINITE_POSITIVE_RATES:
        return dict(contract=contract, groups=[],
                    scope="Historical optimizer-spread gate retained; no observations or verdicts reclassified.")
    groups = {}
    for table in ("fit_origins", "validation_origins", "fit_responses", "validation_responses", "sham_responses", "timeline"):
        for row in rows(Path(run_dir)/f"{table}.csv"):
            if row.get("failure_id") and not row.get("valid") and row.get("population_size") is None:
                continue
            resolved = row.get("optimizer_amplitudes_resolved")
            reference = row.get("lambda_spread_reference")
            if (row.get("optimizer_rate_contract") != contract
                    or resolved not in (True, False)
                    or reference != cfg["max_lambda_central_ratio"]
                    or (row.get("valid") and (not resolved or not row.get("optimizer_state_complete")))):
                raise ValueError(f"{table}: optimizer-rate validity contract mismatch")
            if resolved:
                lo, hi, ratio = (row.get(k) for k in ("optimizer_lambda_min", "optimizer_lambda_max", "lambda_central_ratio"))
                if (lo is None or hi is None or not np.isfinite([lo, hi]).all()
                        or not 0 < lo <= hi or ratio is None or np.isnan(ratio) or ratio < 1
                        or row.get("lambda_spread_exceeds_reference") != (ratio > reference)):
                    raise ValueError(f"{table}: inconsistent finite-positive optimizer diagnostics")
            elif row.get("lambda_spread_exceeds_reference") is not None:
                raise ValueError(f"{table}: unresolved projections cannot be counted as spread exceedances")
            key = (table, row.get("control_index"), row.get("strategy", ""),
                   row.get("controller_mode", ""), row.get("command_budget", ""))
            groups.setdefault(key, []).append(row)
    result = []
    for (table, index, strategy, mode, budget), records in groups.items():
        good = [r for r in records if r["optimizer_amplitudes_resolved"]]
        exceeding = [r for r in good if r["lambda_spread_exceeds_reference"]]
        finite_ratios = [r["lambda_central_ratio"] for r in good if np.isfinite(r["lambda_central_ratio"])]
        result.append(dict(table=table, control_index=index,
            control_value=cfg["control_values"][int(index)] if index is not None else None,
            strategy=strategy, controller_mode=mode, command_budget=budget,
            measured_windows=len(records), unresolved_rate_windows=len(records)-len(good),
            spread_exceedance_windows=len(exceeding),
            seeds_with_spread_exceedance=len({r["seed"] for r in exceeding}),
            median_finite_spread=float(np.median(finite_ratios)) if finite_ratios else None,
            overflow_spread_windows=len(good)-len(finite_ratios),
            optimizer_lambda_min=min(r["optimizer_lambda_min"] for r in good) if good else None,
            optimizer_lambda_max=max(r["optimizer_lambda_max"] for r in good) if good else None))
    return dict(contract=contract, reference=cfg["max_lambda_central_ratio"], groups=result,
                scope="Finite positive projections and complete optimizer state are required; spread exceedances are diagnostic only. Counts are correlated windows, not independent trials. These observations do not establish lag-uniform optimizer bounds.")


def optimizer_rate_report(diagnostics):
    lines = ["", "## Optimizer-Rate Diagnostics", "", diagnostics["scope"]]
    if not diagnostics["groups"]:
        return lines
    lines += ["", f"Spread reference: {diagnostics['reference']:g} (p99/p01). Extrema and full counts are in analysis_summary.json.", "",
              "| Records | Control / path | Windows | Above reference | Seeds above | Invalid projections |",
              "|---|---|---:|---:|---:|---:|"]
    for r in diagnostics["groups"]:
        label = str(r["control_value"]) if r["control_value"] is not None else " / ".join(
            str(r[k]) for k in ("command_budget", "strategy", "controller_mode") if r[k])
        lines.append(f"| {r['table']} | {label} | {r['measured_windows']} | {r['spread_exceedance_windows']} | {r['seeds_with_spread_exceedance']} | {r['unresolved_rate_windows']} |")
    return lines


def training_safeguard_diagnostics(run_dir, cfg):
    """Read original gradients and boundary occupancy, without screening seeds."""
    if cfg.get("training_safeguard_contract") != BOUNDED_TRAINING:
        return dict(status="not_declared", groups=[], scope="Historical training recipe; no inferred clipping or gate floor.")
    cap, bound = cfg["gradient_clip_max_norm"], cfg["gate_tau_max"]
    fit_seeds = set(campaign_seeds(cfg, "fit"))
    groups, sources = {}, {}
    for path in sorted(Path(run_dir).rglob("*.npz")):
        with np.load(path, allow_pickle=False) as data:
            if "gradient_norms" not in data:
                if "tau_all" in data:
                    raise ValueError(f"missing declared gradient archive: {path.name}")
                continue
            norms, scales = data["gradient_norms"], data["gradient_scales"]
            gradient_diagnostics(norms, scales)
            expected = np.minimum(1.0, np.divide(cap, norms, out=np.full_like(norms, np.inf), where=norms > 0))
            if not np.allclose(scales, expected, rtol=1e-12, atol=0):
                raise ValueError("archived clipping scales disagree with declared cap")
            steps = data["gradient_steps"]
            if len(steps) != len(norms) or (np.diff(steps) <= 0).any():
                raise ValueError("gradient step identities are incomplete or repeated")
            context = json.loads(str(data["gradient_context"].item()))
            seed, eta = int(data["training_seed"]), float(data["origin_control"])
            phase = "fit" if seed in fit_seeds else "validation"
            fields = {k: context.get(k, "") for k in ("stage", "strategy", "controller_mode", "command_budget", "direction")}
            key = (eta, phase, *map(str, fields.values()))
            group = groups.setdefault(key, dict(control_value=eta, phase=phase, **fields,
                norms=[], scales=[], seeds=set(), windows=0, values=0, near=0, ceiling=0, beyond=0, tail=0))
            group["norms"].append(norms.copy()); group["scales"].append(scales.copy())
            group["seeds"].add(seed)
            if "tau_all" in data:
                tau = data["tau_all"]
                if (float(data["gate_tau_max"]) != bound or tau.shape[-1] != cfg["hidden_size"]
                        or not data["mask_population"].all()):
                    raise ValueError("bounded population archive disagrees with configuration")
                effective = 1.0 / -math.log1p(-float(data["gate_floor"]))
                group["windows"] += 1; group["values"] += tau.size
                group["near"] += int((tau >= bound*(1-cfg["gate_boundary_fraction"])).sum())
                group["ceiling"] += int((tau >= effective*(1-1e-12)).sum())
                group["beyond"] += int((tau > bound*(1+1e-12)).sum())
                group["tail"] += int(((tau > cfg["tau_min"]) & (tau < cfg["tau_max"])).sum())
        sources[str(path.relative_to(run_dir))] = hashlib.sha256(path.read_bytes()).hexdigest()
    result = []
    for group in groups.values():
        summary = gradient_diagnostics(np.concatenate(group.pop("norms")), np.concatenate(group.pop("scales")))
        group["seeds"] = sorted(group["seeds"])
        values = group["values"]
        for field in ("near", "ceiling", "beyond", "tail"):
            group[field+"_fraction"] = group[field]/values if values else None
        result.append(dict(group, **summary))
    return dict(status="reported", contract=BOUNDED_TRAINING, gradient_clip_max_norm=cap,
        gate_tau_max=bound, boundary_band_fraction=cfg["gate_boundary_fraction"], groups=result,
        input_sha256=sources,
        scope="Raw finite-backward norms, including pre-failure steps; clipping changes AdamW moments. Counts are correlated training steps/windows, not independent seed evidence. Boundary mass stays in the population denominator; the fitted law describes the interior tail. No automatic acceptance threshold or heavy-tail preservation claim.")


def training_safeguard_report(diagnostics):
    if diagnostics.get("status") == "not_declared":
        return []
    lines = ["", "## Bounded Gates And Emergency Clipping", "", diagnostics["scope"], "",
        f"Global norm cap: {diagnostics['gradient_clip_max_norm']:g}; physical transport cap: {diagnostics['gate_tau_max']:g}.", "",
        "| Control | Phase / path | Steps | Clipped | Raw norm p99 / max | Min scale | Near ceiling | Interior tail |",
        "|---:|---|---:|---:|---|---:|---:|---:|"]
    for row in diagnostics["groups"]:
        label = "/".join(str(row[k]) for k in ("phase", "stage", "strategy", "controller_mode", "command_budget", "direction") if row[k] != "")
        def number(value):
            return "unavailable" if value is None else f"{value:.4g}"
        lines.append(f"| {row['control_value']:g} | {label} | {row['gradient_observed_steps']} | {row['gradient_clipped_steps']} | "
            f"{number(row['gradient_norm_p99'])} / {number(row['gradient_norm_max'])} | {number(row['gradient_min_scale'])} | "
            f"{number(row['near_fraction'])} | {number(row['tail_fraction'])} |")
    lines += ["", "Exact ceiling mass, beyond-cap counts, squared-gradient mass retained, contributing seeds and input hashes are in analysis_summary.json. A low clipping frequency alone does not establish negligible alteration of gradient tails."]
    return lines


def population_audit(run_dir, cfg):
    population = population_contract(cfg)
    if population != ALL_NEURONS:
        return dict(population_estimand=population, status="legacy_subset_contract",
                    scope="Historical gradient-median subset measurements also drove selection and feedback; post-processing cannot turn these trajectories into all-neuron control.")
    if cfg.get("law_estimator") != law_estimator(cfg):
        raise ValueError("all-neuron configuration has a different law estimator")
    count = 0
    for name in ("fit_origins", "validation_origins", "fit_responses", "validation_responses", "sham_responses", "timeline"):
        for row in rows(Path(run_dir)/f"{name}.csv"):
            if row.get("failure_id") and not row.get("valid") and row.get("beta_hat") is None and row.get("population_size") is None:
                continue
            if (row.get("population_estimand") != ALL_NEURONS
                    or row.get("population_size") != cfg["hidden_size"]
                    or row.get("n_population_units") != cfg["hidden_size"]
                    or row.get("population_fraction") != 1
                    or row.get("estimator_class") != law_estimator(cfg)):
                raise ValueError(f"{name}: measurements do not match the all-neuron contract")
            count += 1
    return dict(population_estimand=population, status="verified", measured_rows=count,
                scope="All neurons supply the fixed-interval tail fit, selection, targets and online feedback. Gradient-median masks are diagnostics only; tail mass is relative to all neurons.")


def failure_report(audit):
    if audit["status"] != "verified":
        return ["", "Numerical-failure accounting was not recorded by this historical protocol."]
    lines = ["", "## Numerical Failures", "", audit["scope"]+".",
             "Numerical failures and unattempted work are unresolved, not ordinary right-censoring or zero task scores. A warm-up failure does not establish instability of a measured operating regime.", "",
             "| Phase | eta | Completed / planned | Failed | Unattempted | Failure probability interval |",
             "|---|---:|---:|---:|---:|---|"]
    for g in audit["groups"]:
        lines.append(f"| {g['phase']} | {g['control_value']:g} | {g['completed']}/{g['planned']} | {g['failed']} | {g['unattempted']} | {display(g['failure_probability_interval'])} |")
    for f in audit["failures"]:
        d = f["details"]
        groups = [name for name, v in d.get("gradients", {}).items() if v["nonfinite"]]
        lines.append(f"- {f['failure_id']}: {f['phase']}, eta={f['control_value']:g}, seed={f['seed']}, "
                     f"stage={d['context'].get('stage', 'unknown')}/{d['stage']}, attempted update={d['attempted_update']}, "
                     f"loss={d['loss']}; nonfinite gradient groups: {', '.join(groups) or 'none'}. "
                     "Detailed tensor diagnostics and failure snapshots are retained; no replacement seed.")
    return lines


def save_figure(fig, path, dpi=None):
    """Save PNG only; explicit low-DPI overrides are for previews (default 400)."""
    fig.savefig(path, dpi=DPI_SIMPLE if dpi is None else dpi, facecolor="white")
    return [path]


def analyze(run_dir):
    from rstlib.analysis.rnn_holding import analyze as analyze_holding
    return analyze_holding(run_dir)


def plot(run_dir, output_dir, dpi=None):
    from rstlib.analysis.rnn_holding import plot as plot_holding
    return plot_holding(run_dir, output_dir, dpi)

