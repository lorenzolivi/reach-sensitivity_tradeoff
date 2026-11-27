"""Forward-free analysis of the sample-budget/learnability bridge diagnostic.

All measured horizons remain interval censored. Algebraic references are not
fitted observations and are never treated as validation of the exchange rate.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from rstlib.core.navigation_storage import read_json, resolve_artifact, atomic_write_json_gz, atomic_write_csv_gz


def _finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def finite_window_reference(beta, log_window):
    """Exact scalar Fisher law and its elasticity, conditional on R=A/beta."""
    if not _finite(beta) or not _finite(log_window) or beta <= 0 or log_window <= 0:
        return dict(information=None, effective_gamma=None, elasticity=None)
    x = beta * log_window
    if x < .05:
        # Analytic expansion avoids subtracting almost identical beta^-2 terms.
        c = log_window
        information = c*c/12-c**4*beta**2/240+c**6*beta**4/6048
        derivative = -c**4*beta/120+c**6*beta**3/1512
    else:
        q = math.exp(-x)
        denominator = -math.expm1(-x)
        information = beta**-2-log_window**2*q/denominator**2
        derivative = -2*beta**-3+log_window**3*q*(1+q)/denominator**3
    gamma = -beta*derivative/information
    return dict(information=information, effective_gamma=gamma,
                elasticity=-1/gamma if gamma > 0 else None,
                scope="Algebraic reference conditional on R=log(H)=A/beta; not an observed slope or a finite-window reach prediction.")


def horizon_slope(smaller, larger, n_small, n_large):
    """Partial identification of d log H / d log N from two budgets."""
    if n_small <= 0 or n_large <= n_small:
        raise ValueError("sample budgets must be positive and increasing")
    denominator = math.log(n_large/n_small)
    a, b = smaller.get("lower"), smaller.get("upper")
    c, d = larger.get("lower"), larger.get("upper")
    lower = math.log(c/b)/denominator if all(_finite(v) and v > 0 for v in (c, b)) else None
    upper = math.log(d/a)/denominator if all(_finite(v) and v > 0 for v in (d, a)) else None
    return dict(lower=lower, upper=upper,
                status="bounded" if lower is not None and upper is not None else "open",
                scope="Interval arithmetic on conditional score-band horizon brackets; not a fitted slope or a confidence interval over trained seeds.")


def _matched_beta(result):
    matched = result.get("matched_spectrum") or {}
    fit = matched.get("pooled_fit") or {}
    return fit.get("beta_hat", fit.get("beta"))


def summarize_scaling(records, *, log_window=None):
    rows, slope_rows, score_rows = [], [], []
    for record in records:
        result = record.get("result", record)
        key = dict(candidate_id=record.get("candidate_id", result.get("candidate_id")),
                   seed=record.get("seed", result.get("seed")))
        if result.get("status") != "complete" or not result.get("mean_over_fits"):
            rows.append(dict(**key, status=result.get("status", record.get("status", "unresolved")),
                             reason=result.get("reason"), numerical_resolved=False))
            continue
        beta = _matched_beta(result)
        matched = result.get("matched_spectrum") or {}
        fit = matched.get("pooled_fit") or {}
        reference = (finite_window_reference(beta, log_window) if log_window is not None
                     else dict(information=None, effective_gamma=None, elasticity=None))
        means = sorted(result["mean_over_fits"], key=lambda row: row["train_samples"])
        budgets = []
        for mean in means:
            n, precision = mean["train_samples"], mean["precision"]
            fits = [fit for fit in result.get("fits", []) if fit["train_samples"] == n]
            train = np.asarray([fit["training_scores"] for fit in fits], float)
            training_means = train.mean(axis=0).tolist() if len(train) else [None]*len(precision["scores"])
            budgets.append(dict(train_samples=n, horizon=precision["uncertainty_horizon"],
                descriptive_mean_horizon=precision.get("mean_horizon"),
                descriptive_interpolation=precision.get("descriptive_log_tau_interpolation")))
            for position, point in enumerate(precision["scores"]):
                score_rows.append(dict(**key, matched_beta=beta, train_samples=n,
                    tau=point["tau"], held_out_mean=point["mean"],
                    held_out_standard_error=point["standard_error"],
                    held_out_lower=point["simultaneous_interval"][0],
                    held_out_upper=point["simultaneous_interval"][1],
                    training_mean=training_means[position],
                    training_minus_held_out=(training_means[position]-point["mean"]
                                             if training_means[position] is not None else None),
                    classification=point["threshold_classification"]))
        for small, large in zip(budgets[:-1], budgets[1:]):
            slope_rows.append(dict(**key, matched_beta=beta,
                smaller_samples=small["train_samples"], larger_samples=large["train_samples"],
                **horizon_slope(small["horizon"], large["horizon"], small["train_samples"], large["train_samples"]),
                asymptotic_kappa2_reference=1/(2*beta) if _finite(beta) and beta > 0 else None))
        rows.append(dict(**key, status="complete", numerical_resolved=True, matched_beta=beta,
            matched_spectrum=result.get("matched_spectrum"), budgets=budgets,
            spectral_family_adequate=fit.get("family_adequate"),
            spectral_estimator_resolved=fit.get("numerical_resolved"),
            empirical_to_fitted_log_tau_variance=fit.get("variance_ratio"),
            empirical_tilt_information=fit.get("empirical_tilt_information"),
            fitted_fisher_information=fit.get("fitted_fisher_information"),
            variance_comparison_scope="Both quantities use the declared fitted-law sample/support; all-neuron raw variance is not substituted for a conditional-tail statistic.",
            finite_window_fisher_reference=reference))
    # Within-seed cross-control contrasts preserve pairing. No midpoint is used.
    cross = []
    complete = [row for row in rows if row["status"] == "complete" and _finite(row["matched_beta"]) and row["matched_beta"] > 0]
    for i, first in enumerate(complete):
        for second in complete[i+1:]:
            if first["seed"] != second["seed"] or first["matched_beta"] == second["matched_beta"]:
                continue
            a, b = sorted((first, second), key=lambda row: 1/row["matched_beta"])
            delta = 1/b["matched_beta"]-1/a["matched_beta"]
            second_budgets = {row["train_samples"]: row for row in b["budgets"]}
            for budget in a["budgets"]:
                n = budget["train_samples"]
                if n not in second_budgets:
                    continue
                ha, hb = budget["horizon"], second_budgets[n]["horizon"]
                lower = math.log(hb["lower"]/ha["upper"])/delta if all(_finite(v) and v > 0 for v in (hb.get("lower"), ha.get("upper"))) else None
                upper = math.log(hb["upper"]/ha["lower"])/delta if all(_finite(v) and v > 0 for v in (hb.get("upper"), ha.get("lower"))) else None
                cross.append(dict(seed=a["seed"], first_candidate_id=a["candidate_id"],
                    second_candidate_id=b["candidate_id"], train_samples=n, lower=lower, upper=upper,
                    asymptotic_zero_prefactor_kappa2_reference=math.log(n)/2,
                    scope="Descriptive paired secant of log H against 1/beta. Family adequacy, matched support, cutoff eligibility and a common prefactor remain separate requirements; no compatibility verdict."))
    return dict(records=rows, horizon_sample_budget_slopes=slope_rows,
        fixed_budget_cross_beta_secants=cross, scores=score_rows,
        interpretation="Calibration of the frozen-readout/learnability bridge, not a confirmatory exchange-rate test. Gaussian inputs alone do not establish kappa_alpha=2; contiguous fitting rows are correlated and fixed ridge can limit reach.",
        expected_outcome="Slower growth than the untruncated kappa_alpha=2 reference is plausible. Finite-window effects, fitting error and ridge bias are competing explanations; this comparison does not identify a cause.",
        inference_scope="Within-checkpoint intervals condition on the three realized fits and use shared independent evaluation streams. Fits are averaged, never treated as additional independent test streams. No pooled trained-seed confidence interval is inferred from a pilot.",
        exchange_rate_scope="R=log H, so the exchange elasticity is d log(log H)/d log S. The finite-window scalar Fisher reference uses -1/gamma_eff(beta), conditional on R=A/beta. Computing both axes from beta is not an empirical test.",
        compatibility_verdict="not_assessed: eligibility, common-prefactor calibration and equivalence margins must be frozen before fresh-seed validation")


def _score_figure(report, path, dpi):
    import matplotlib.pyplot as plt
    complete = [r for r in report["records"] if r["status"] == "complete"]
    if not complete:
        return None
    fig, axes = plt.subplots(len(complete), 2, figsize=(10.5, 3.5*len(complete)), squeeze=False)
    for axes_row, record in zip(axes, complete):
        points = [r for r in report["scores"] if (r["candidate_id"],r["seed"]) == (record["candidate_id"],record["seed"])]
        for n in sorted({r["train_samples"] for r in points}):
            chosen = sorted((r for r in points if r["train_samples"] == n), key=lambda r:r["tau"])
            x = [r["tau"] for r in chosen]
            line, = axes_row[0].plot(x, [r["held_out_mean"] for r in chosen], marker=".", label=f"N={n:,}")
            axes_row[0].fill_between(x, [r["held_out_lower"] for r in chosen], [r["held_out_upper"] for r in chosen], color=line.get_color(), alpha=.12)
            axes_row[1].plot(x, [r["training_minus_held_out"] for r in chosen], marker=".", color=line.get_color())
        beta = record["matched_beta"]
        title = f"{record['candidate_id']}, seed {record['seed']}"
        if _finite(beta):
            title += f"; matched β={beta:.3f}"
        axes_row[0].set(title=title, xscale="log", xlabel="Target time constant", ylabel="Mean held-out score")
        axes_row[1].set(title="Fitting gap under the fixed ridge rule", xscale="log", xlabel="Target time constant", ylabel="Training score − held-out score")
        axes_row[0].axhline(.5, color="black", ls="--", lw=.8)
        axes_row[1].axhline(0, color="black", lw=.8)
        axes_row[0].legend(frameon=False, fontsize=8)
    fig.text(.5, .005, "Bands: conditional simultaneous score intervals across target lags. Three fits share evaluation streams. Frozen-checkpoint diagnostics.", ha="center", fontsize=8)
    fig.tight_layout(rect=(0,.025,1,1))
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def _horizon_figure(report, path, dpi):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    for i, row in enumerate(report["records"]):
        if row["status"] != "complete":
            continue
        color = plt.get_cmap("tab10")(i % 10)
        for j, budget in enumerate(row["budgets"]):
            n, horizon = budget["train_samples"], budget["horizon"]
            lo, hi = horizon.get("lower"), horizon.get("upper")
            label = f"{row['candidate_id']} / {row['seed']}" if j == 0 else None
            if _finite(lo) and _finite(hi):
                ax.plot([n,n], [lo,hi], marker="_", color=color, lw=2, label=label)
            elif _finite(lo):
                ax.scatter(n, lo, marker="^", color=color, label=label)
            elif _finite(hi):
                ax.scatter(n, hi, marker="v", color=color, label=label)
        # No interpolated curve through uncertain horizon midpoints.
    ax.set(xscale="log", yscale="log", xlabel="Samples in each of three independent fits",
           ylabel="Uncertainty-aware horizon bracket (steps)", title="Sample-budget dependence with censoring retained")
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(frameon=False, fontsize=8)
    fig.text(.5,.01,"Bars are brackets, not point estimates; triangles retain open ends. No slope is fitted to censored midpoints.",ha="center",fontsize=8)
    fig.tight_layout(rect=(0,.05,1,1))
    fig.savefig(path,dpi=dpi,bbox_inches="tight",facecolor="white")
    plt.close(fig)
    return path


def analyze_scaling(data_dir, output_dir=None, dpi=600):
    """Analyze existing reports only; never load a network or perform forwards."""
    data_dir, out = Path(data_dir), Path(output_dir or data_dir)
    if dpi < 400:
        raise ValueError("Navigation publication figures require at least 400 dpi")
    out.mkdir(parents=True, exist_ok=True)
    source = resolve_artifact(data_dir/"results.json")
    payload = read_json(source)
    records = payload.get("results", payload.get("records")) if isinstance(payload, dict) else payload
    if records is None:
        raise ValueError("scaling results must contain the archived measurement records")
    plan_path = resolve_artifact(data_dir/"plan.json")
    plan = read_json(plan_path) if plan_path.exists() else {}
    identity = read_json(resolve_artifact(data_dir/"scaling_identity.json"))
    summary = read_json(resolve_artifact(data_dir/"summary.json"))
    digest = lambda value: hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    for name, value in (("results",payload),("plan",plan),("identity",identity)):
        if summary.get(name+"_sha256") != digest(value):
            raise ValueError(f"scaling {name} differs from the completion summary")
    if summary.get("status") != "complete":
        raise ValueError("scaling analysis requires a completed measurement manifest")
    cfg = plan.get("spectral_support", {})
    lower, upper = cfg.get("tau_min"), cfg.get("tau_max")
    log_window = math.log(upper/lower) if all(_finite(v) and v > 0 for v in (lower,upper)) and upper > lower else None
    report = summarize_scaling(records, log_window=log_window)
    report["log_time_scale_window"] = log_window
    paths = [out/"navigation_scaling_analysis.json.gz", out/"navigation_scaling_scores.csv.gz", out/"navigation_scaling_slopes.csv.gz"]
    atomic_write_json_gz(paths[0], report)
    atomic_write_csv_gz(paths[1], report["scores"])
    atomic_write_csv_gz(paths[2], report["horizon_sample_budget_slopes"])
    complete = [row for row in report["records"] if row["status"] == "complete"]
    for first in range(0, len(complete), 4):
        page = dict(report, records=complete[first:first+4])
        suffix = "" if len(complete) <= 4 else f"_{first//4+1:02d}"
        for plotter, stem in ((_score_figure,"exp3_scaling_scores"),(_horizon_figure,"exp3_scaling_horizons")):
            produced = plotter(page, out/f"{stem}{suffix}.png", dpi)
            if produced is not None:
                paths.append(produced)
    sources = [resolve_artifact(data_dir/name) for name in ("plan.json","results.json","scaling_identity.json","summary.json")]
    manifest = out/"navigation_scaling_figure_sources.json.gz"
    atomic_write_json_gz(manifest, dict(dpi=dpi,
        source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sources if p.exists()},
        analysis_source_sha256={Path(__file__).name:hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
        artifact_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        scope="Artifact-only analysis; no training, forward replay, reselection or implicit compatibility test."))
    return paths+[manifest]
