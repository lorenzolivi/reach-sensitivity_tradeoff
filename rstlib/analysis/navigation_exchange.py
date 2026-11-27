"""Saved-data relative exchange rate calibration; no network or refitting work.

Reach estimates H_hat always come from held-out reconstruction scores and act
as experimental proxies for temporal reach, not identities for the formal
learnability window H_N. Logarithmic reach is R_hat = log H_hat. Algebraic beta
references retain the model reach proxy and never replace measured coordinates.
Relative exchange rates use changes in log R_hat per change in log S_hat;
Fisher stability elasticity instead measures changes in log S with log beta.
Legacy ``horizon`` field and helper names remain part of the archive interface.
"""
from __future__ import annotations

from itertools import combinations
import math
from pathlib import Path

import numpy as np

from rstlib.core import navigation_storage as storage
from rstlib.core.navigation_observations import summarize_scores
from rstlib.core.navigation_storage import completed_result
from rstlib.analysis.navigation_scaling import finite_window_reference, horizon_slope


def _finite(v):
    return isinstance(v, (float, int, np.number)) and math.isfinite(v)


def exchange_interval(first, second, first_stability, second_stability):
    """Relative exchange bounds Δlog R_hat/Δlog S_hat; R_hat = log H_hat.

    Censored reach estimates remain bounds; no midpoint is imputed.
    """
    if not all(_finite(v) and v > 0 for v in (first_stability, second_stability)):
        return dict(status="unresolved_stability", lower=None, upper=None)
    denominator = math.log(second_stability/first_stability)
    if abs(denominator) < 1e-12:
        return dict(status="unresolved_equal_stability", lower=None, upper=None)
    a, b = first.get("lower"), first.get("upper")
    c, d = second.get("lower"), second.get("upper")
    low = math.log(math.log(c)/math.log(b)) if all(_finite(v) and v > 1 for v in (c, b)) else None
    high = math.log(math.log(d)/math.log(a)) if all(_finite(v) and v > 1 for v in (d, a)) else None
    lower, upper = ((low, high) if denominator > 0 else (high, low))
    return dict(status="bounded" if lower is not None and upper is not None else "open",
        lower=None if lower is None else lower/denominator,
        upper=None if upper is None else upper/denominator,
        log_stability_change=denominator,
        scope="partial-identification interval from conditional horizon brackets; not an across-seed confidence interval")


def _bootstrap_mean_intervals(rows, seed=911031, samples=2000):
    complete = [r for r in rows if _finite(r.get("lower")) and _finite(r.get("upper"))]
    result = dict(planned_pairs=len(rows), bounded_pairs=len(complete),
        unknown_pairs=len(rows)-len(complete), inferential_unit="whole paired training seed",
        scope="descriptive bootstrap of the mean interval endpoints; excludes uncertainty in fitted stability and is not an equivalence test; three calibration seeds have limited tail resolution")
    if len(complete) != len(rows) or len(complete) < 2:
        return dict(result, status="open_or_insufficient_pairs", mean_interval=None)
    bounds = np.asarray([[r["lower"], r["upper"]] for r in complete])
    indices = np.random.default_rng(seed).integers(len(rows), size=(samples, len(rows)))
    resampled = bounds[indices].mean(1)
    return dict(result, status="descriptive", mean_interval=bounds.mean(0).tolist(),
        lower_endpoint_bootstrap_interval=np.quantile(resampled[:, 0], [.025, .975]).tolist(),
        upper_endpoint_bootstrap_interval=np.quantile(resampled[:, 1], [.025, .975]).tolist(),
        bootstrap_replicates=samples)


def summarize(records, plan):
    supports = plan["spectral_support"]
    c = math.log(supports["tau_max"]/supports["tau_min"])
    rows, scores, n_contrasts, exchange = [], [], [], []
    for record in records:
        keys = {k: record[k] for k in ("candidate_id", "seed")}
        if record["status"] != "complete":
            rows.append(dict(keys, status=record["status"], budgets=[], matched_beta=None, stability=None))
            continue
        recipe = record["recipe"]
        evaluations = record["evaluations"]
        if [x["stream"] for x in evaluations] != list(range(recipe["test_replicates"])):
            raise storage.CheckpointIntegrityError("exchange lacks planned independent test streams")
        values = np.asarray([x["scores"] for x in evaluations], float)
        training = np.asarray(record["training_scores"], float)
        shape = (recipe["test_replicates"], len(recipe["total_fitting_samples"]), len(recipe["taus"]))
        if values.shape != shape or training.shape != shape[1:]:
            raise storage.CheckpointIntegrityError("exchange score arrays differ from declared budgets")
        fit = record["matched_spectrum"]["pooled_fit"]
        beta, info = fit.get("beta_hat"), fit.get("fitted_fisher_information")
        stability = 1/info if _finite(info) and info > 0 else None
        empirical_info = fit.get("empirical_tilt_information")
        budgets = []
        # Bonferroni extends the target-time-constant bands across measured N.
        # It is still conditional on this trained network and the realized fits.
        for j, n in enumerate(recipe["total_fitting_samples"]):
            precision = summarize_scores(recipe["taus"], values[:, j], recipe["threshold"],
                primary_tau=recipe["primary_tau"], alpha=recipe["alpha"]/len(recipe["total_fitting_samples"]))
            precision["simultaneous_scope"] = "Bonferroni across this network's target lags and nested budgets; not across networks"
            budgets.append(dict(total_fitting_samples=n, samples_per_block=recipe["samples_per_block"][j],
                horizon=precision["uncertainty_horizon"], descriptive_mean_horizon=precision["mean_horizon"],
                descriptive_interpolation=precision["descriptive_log_tau_interpolation"], precision=precision))
            for k, point in enumerate(precision["scores"]):
                scores.append(dict(keys, total_fitting_samples=n, tau=point["tau"],
                    held_out_mean=point["mean"], held_out_standard_error=point["standard_error"],
                    lower=point["simultaneous_interval"][0], upper=point["simultaneous_interval"][1],
                    classification=point["threshold_classification"], training_mean=float(training[j, k]),
                    training_minus_heldout=float(training[j, k]-point["mean"])))
        row = dict(keys, status="complete", matched_beta=beta, stability=stability,
            empirical_tilt_stability=1/empirical_info if _finite(empirical_info) and empirical_info > 0 else None,
            empirical_to_fitted_information_ratio=fit.get("variance_ratio"),
            family_adequate=fit.get("family_adequate"), spectral_estimator_resolved=fit.get("numerical_resolved"),
            matched_spectrum=record["matched_spectrum"], budgets=budgets,
            finite_window_reference=finite_window_reference(beta, c))
        rows.append(row)
        for smaller, larger in zip(budgets[:-1], budgets[1:]):
            n_contrasts.append(dict(keys, smaller_samples=smaller["total_fitting_samples"],
                larger_samples=larger["total_fitting_samples"], matched_beta=beta,
                **horizon_slope(smaller["horizon"], larger["horizon"], smaller["total_fitting_samples"], larger["total_fitting_samples"]),
                asymptotic_kappa2_reference=1/(2*beta) if _finite(beta) and beta > 0 else None,
                family_adequate=row["family_adequate"]))
    by_key = {(r["candidate_id"], r["seed"]): r for r in rows}
    controls = plan["settings"]["selection"]["candidate_ids"]
    seeds = sorted({r["seed"] for r in rows})
    ns = plan["settings"]["readout"]["total_fitting_samples"]
    for first, second in combinations(controls, 2):
        for seed in seeds:
            a, b = by_key.get((first, seed)), by_key.get((second, seed))
            for n in ns:
                base = dict(first_control=first, second_control=second, seed=seed, total_fitting_samples=n)
                if a is None or b is None or a["status"] != "complete" or b["status"] != "complete":
                    exchange.append(dict(base, status="unavailable_pair", lower=None, upper=None))
                    continue
                ha = next(x["horizon"] for x in a["budgets"] if x["total_fitting_samples"] == n)
                hb = next(x["horizon"] for x in b["budgets"] if x["total_fitting_samples"] == n)
                interval = exchange_interval(ha, hb, a["stability"], b["stability"])
                beta_a, beta_b = a["matched_beta"], b["matched_beta"]
                denominator = interval.get("log_stability_change")
                reference = (math.log(beta_a/beta_b)/denominator if denominator is not None
                    and all(_finite(v) and v > 0 for v in (beta_a, beta_b)) else None)
                exchange.append(dict(base, **interval, first_beta=beta_a, second_beta=beta_b,
                    first_stability=a["stability"], second_stability=b["stability"],
                    first_family_adequate=a["family_adequate"], second_family_adequate=b["family_adequate"],
                    canonical_untruncated_reference=-.5, finite_window_secant_reference=reference,
                    reference_scope="secant conditional on log(H)=A/beta at common N and common prefactor; finite-window Fisher correction only, not a finite-window reach model"))
    paired = []
    for first, second in combinations(controls, 2):
        for n in ns:
            selected = [r for r in exchange if r["first_control"] == first and r["second_control"] == second
                        and r["total_fitting_samples"] == n]
            paired.append(dict(first_control=first, second_control=second, total_fitting_samples=n,
                **_bootstrap_mean_intervals(selected)))
    return dict(contract=plan["contract"], records=rows, scores=scores, sample_budget_slopes=n_contrasts,
        paired_exchange_intervals=exchange, paired_seed_summaries=paired,
        log_time_scale_window=c, planned_origins=len(records),
        units="N is total rows pooled across three histories; H is the measured prefix crossing; R=log H",
        scope="development calibration; no success/failure gate, automatic range selection or tolerance fitting",
        limitations=["conditional score bands do not include training-seed or fit-history uncertainty",
            "paired training seeds, not neurons, budgets or test streams, are the inference units",
            "Gaussian inputs alone do not establish independent Gaussian learnability fluctuations",
            "censored horizons remain open; an interval containing a prediction does not demonstrate equivalence",
            "fitted Fisher stability is model-derived; empirical variance is a canonical tilt diagnostic, not full control-space Fisher information",
            "all declared controls and seeds retained, including inadequate family fits and unresolved spectra"],
        next_decision="review calibration together; declare a finite range, prediction model and useful precision before any held-out statistical compatibility claim")


def _figure(report, path, dpi):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    controls = list(dict.fromkeys(r["candidate_id"] for r in report["records"]))
    colors = {c: plt.get_cmap("tab10")(i) for i, c in enumerate(controls)}
    seen = set()
    for row in report["records"]:
        if row["status"] != "complete":
            continue
        color = colors[row["candidate_id"]]
        for budget in row["budgets"]:
            h, n = budget["horizon"], budget["total_fitting_samples"]
            lo, hi = h.get("lower"), h.get("upper")
            label = row["candidate_id"] if row["candidate_id"] not in seen else None
            if _finite(lo) and _finite(hi):
                axes[0].plot([n, n], [lo, hi], color=color, marker="_", alpha=.65, label=label)
            elif _finite(lo):
                axes[0].scatter(n, lo, marker="^", color=color, alpha=.65, label=label)
            elif _finite(hi):
                axes[0].scatter(n, hi, marker="v", color=color, alpha=.65, label=label)
            else:
                continue
            seen.add(row["candidate_id"])
        # Same N for all origins. Open ends are visibly censored, not fitted.
        h = row["budgets"][len(row["budgets"])//2]["horizon"]
        lo, hi, s = h.get("lower"), h.get("upper"), row["stability"]
        if _finite(s) and s > 0:
            if all(_finite(v) and v > 1 for v in (lo, hi)):
                axes[1].plot([s, s], [math.log(lo), math.log(hi)], color=color, marker="_", alpha=.7)
            elif _finite(lo) and lo > 1:
                axes[1].scatter(s, math.log(lo), marker="^", color=color)
            elif _finite(hi) and hi > 1:
                axes[1].scatter(s, math.log(hi), marker="v", color=color)
    axes[0].set(xscale="log", yscale="log", xlabel="Total pooled fitting rows N", ylabel=r"Reach estimate $\widehat{\mathcal{H}}_N$",
        title="Nested sample budgets")
    axes[1].set(xscale="log", yscale="log", xlabel=r"Fisher stability $\widehat{\mathcal{S}}_{\mathrm{F},c}$", ylabel=r"Logarithmic reach $\widehat{\mathcal{R}}_N=\log\widehat{\mathcal{H}}_N$",
        title="Reach–stability at fixed budget")
    finite_stability=[r["stability"] for r in report["records"]
                      if r["status"] == "complete" and _finite(r["stability"]) and r["stability"] > 0]
    if finite_stability:
        low,high=min(finite_stability),max(finite_stability)
        ticks=np.geomspace(low,high,3) if high > low else [low]
        axes[1].xaxis.set_major_locator(FixedLocator(ticks))
        axes[1].xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.3g}"))
    axes[1].xaxis.set_minor_formatter(NullFormatter())
    if seen:
        axes[0].legend(frameon=False, fontsize=8)
    fig.text(.5, .01, "Bars retain reach bounds; triangles retain censoring. Each mark is one trained seed. No theoretical curve is fitted to these points.",
        ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .05, 1, 1))
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def analyze_exchange(data_dir, output_dir=None, dpi=600):
    """Read verified completion summaries and recompute all statistical tables."""
    import hashlib
    data_dir, out = Path(data_dir), Path(output_dir or data_dir)
    if dpi < 400:
        raise ValueError("publication figures require at least 400 dpi")
    paths = {name: storage.resolve_artifact(data_dir/f"{name}.json")
             for name in ("results", "plan", "exchange_identity", "summary")}
    values = {k: storage.read_json(p) for k, p in paths.items()}
    completed = values["summary"]
    if completed.get("status") != "complete":
        raise storage.CheckpointIntegrityError("exchange analysis requires a completed measurement summary")
    for source_name, key in (("results", "results_sha256"), ("plan", "plan_sha256"), ("exchange_identity", "identity_sha256")):
        if hashlib.sha256(storage._canonical(values[source_name])).hexdigest() != completed.get(key):
            raise storage.CheckpointIntegrityError(f"exchange {source_name} checksum differs from completion summary")
    planned = {(r["candidate_id"], r["seed"]) for r in values["plan"]["planned_origins"]}
    observed = [(r["candidate_id"], r["seed"]) for r in values["results"]]
    if len(observed) != len(set(observed)) or set(observed) != planned:
        raise storage.CheckpointIntegrityError("exchange results differ from planned origin denominator")
    for row in values["results"]:
        directory = data_dir/"measurements"/f"{row['candidate_id']}_s{row['seed']}"
        job_identity = dict(exchange=values["exchange_identity"], candidate_id=row["candidate_id"],
            seed=row["seed"], model_sha256=row.get("model_sha256_before"))
        terminal = completed_result(directory, job_identity)
        if terminal is None or any(row.get(k) != v for k, v in terminal.items()):
            raise storage.CheckpointIntegrityError("exchange result differs from its verified terminal measurement")
    report = summarize(values["results"], values["plan"])
    out.mkdir(parents=True, exist_ok=True)
    products = [out/"navigation_exchange_analysis.json.gz", out/"navigation_exchange_scores.csv.gz",
        out/"navigation_exchange_budget_slopes.csv.gz", out/"navigation_exchange_pairs.csv.gz", out/"exp3_exchange_calibration.png"]
    storage.atomic_write_json_gz(products[0], report)
    for path, rows in zip(products[1:4], (report["scores"], report["sample_budget_slopes"], report["paired_exchange_intervals"])):
        storage.atomic_write_csv_gz(path, rows)
    _figure(report, products[-1], dpi)
    manifest = dict(contract=values["plan"]["contract"],
        sources={str(p.resolve()): storage._sha_file(p) for p in paths.values()},
        analysis_source_sha256=storage._sha_file(Path(__file__)),
        shared_analysis_sources={name: storage._sha_file(Path(__file__).resolve().parents[1]/"core"/name)
                                 for name in ("navigation_observations.py", "navigation_storage.py", "rnn_reach.py")},
        artifacts={str(p.resolve()): storage._sha_file(p) for p in products},
        scope="saved-data analysis only; original measurements unchanged")
    storage.atomic_write_json_gz(out/"navigation_exchange_figure_sources.json.gz", manifest)
    return products
