"""Read-only comparison of a spectral retention proxy with measured probe reach.

This adds a spectrum-to-readout bridge to the existing CCDF evidence. It does
not reconstruct the optimizer-weighted coupling envelope or fit a Fisher
exponent. Calibration uses one constant across controls and sample budgets;
predictions leave the whole training seed out of calibration.
"""
from __future__ import annotations

from itertools import combinations
import math

import numpy as np

from diagnostics import retention_bridge as model


def finite(x):
    return isinstance(x, (int, float, np.number)) and not isinstance(x, bool) and math.isfinite(x)


def _average(values):
    return float(np.mean(values)) if values else math.nan


def analyze(sources, bundle, *, kappa, replicates, rng, tail_quantities, bootstrap):
    """Use all modes for prediction; condition only for the declared comparisons."""
    records, curves, scales = [], {}, {}
    tau_min, tau_max = bundle["window"]
    for source in sources["records"]:
        row = {k: v for k, v in source.items() if k != "taus"}
        tau = np.asarray(source.get("taus") if source.get("taus") is not None else [], float).ravel()
        row.setdefault("measurement_set", "navigation_bank")
        row.setdefault("curve_id", f"{row['measurement_set']}:{row['control_id']}:{row['seed']}")
        row["full_mode_count"] = int(tau.size)
        row["retention_available"] = bool(tau.size and np.isfinite(tau).all() and (tau > 0).all()
                                          and finite(row.get("budget")) and row["budget"] > 0)
        if not row["retention_available"]:
            row["retention_reason"] = row.get("status") or "missing_or_invalid_spectrum"
            records.append(row)
            continue
        # No mode clipping, winsorization, or replacement of the full spectrum.
        cid = row["curve_id"]
        curves[cid] = model.empirical_curve(tau)
        scales[cid] = float(tau.max())
        q = tail_quantities(tau, tau_min, tau_max,
                           ks_tolerance=bundle["ks_tolerance"],
                           beta_floor=bundle["beta_floor"], beta_upper=bundle["beta_upper"])
        row.update(spectrum_beta=q["beta"], spectrum_fit_resolved=q["resolved"],
                   spectrum_family_flag=q["flagged"], spectrum_ks=q["ks"],
                   spectrum_window_mass=q["window_mass"], full_tau_max=float(tau.max()),
                   stability_spectrum=1/q["information"] if q["resolved"] else math.nan,
                   log_b_observed=math.nan)
        inside = tau[(tau > tau_min) & (tau < tau_max)]
        if inside.size:
            curves[cid+":window"] = model.empirical_window_curve(tau, tau_min, tau_max)
            scales[cid+":window"] = float(inside.max())
        if q["resolved"]:
            curves[cid+":canonical"] = model.canonical_curve(q["beta"], tau_min, tau_max)
            scales[cid+":canonical"] = tau_max
        if finite(row.get("horizon")) and row["horizon"] > 1 and not row.get("horizon_censored", True):
            row["log_b_observed"] = curves[cid](row["horizon"])+math.log(row["budget"])/kappa
        records.append(row)

    predictions, calibrations = [], []
    for measurement_set in sorted({r["measurement_set"] for r in records}):
        members = [r for r in records if r["measurement_set"] == measurement_set]
        usable = [r for r in members if r["retention_available"]]
        calibration = model.fit_common_log_b(usable, curves, kappa=kappa)
        calibration.update(measurement_set=measurement_set, planned_records=len(members),
                           spectra_available=len(usable), kappa=kappa)
        calibrations.append(calibration)
        crossfit = model.leave_one_seed_out(usable, curves, kappa=kappa, scales=scales)
        heldout = [{**usable[p["record_index"]], **p} for p in crossfit["predictions"]]
        calibration["held_out_folds"] = [dict(held_out_seed=f["held_out_seed"],
            log_b=f["calibration"]["log_b"], calibration_seed_ids=f["calibration"]["calibration_seed_ids"],
            point_records=f["calibration"]["n_point_records"]) for f in crossfit["folds"]]
        # Every unavailable planned record stays visible alongside the predictions.
        heldout.extend(dict(r, prediction_status="unavailable_spectrum", predicted_horizon=math.nan,
                            common_log_b=math.nan) for r in members if not r["retention_available"])
        for row in heldout:
            row["model_log_error"] = math.nan
            row["model_minus_measured_log_reach"] = math.nan
            observed, predicted = row.get("horizon"), row.get("predicted_horizon")
            if finite(predicted) and predicted > 0:
                row["predicted_above_tau_max"] = predicted > row["full_tau_max"]
                row["predicted_below_censor_bound"] = (
                    predicted < row["horizon_lower"] if row.get("horizon_censored")
                    and finite(row.get("horizon_lower")) else None)
                lower, upper = row.get("uncertainty_lower"), row.get("uncertainty_upper")
                row["prediction_below_score_bound"] = predicted < lower if finite(lower) else None
                row["prediction_above_score_bound"] = predicted > upper if finite(upper) else None
                if finite(observed) and observed > 1 and not row.get("horizon_censored", True):
                    row["model_log_error"] = math.log(predicted/observed)
                    if predicted > 1:
                        row["model_minus_measured_log_reach"] = math.log(math.log(predicted)/math.log(observed))
            for variant in ("window", "canonical"):
                curve_key = row["curve_id"]+":"+variant
                result = {"status": "unavailable", "horizon": math.nan}
                if curve_key in curves and finite(row.get("common_log_b")):
                    result = model.retention_horizon(row["common_log_b"]-math.log(row["budget"])/kappa,
                        curves[curve_key], scale=scales[curve_key])
                row[variant+"_prediction_status"] = result["status"]
                row[variant+"_predicted_horizon"] = result["horizon"]
                row[variant+"_log_error"] = (math.log(result["horizon"]/observed)
                    if finite(result["horizon"]) and result["horizon"] > 0 and finite(observed)
                    and observed > 1 and not row.get("horizon_censored", True) else math.nan)
            predictions.append(row)

    # These intervals describe variation across held-out seeds, conditional on
    # the computed calibrations. They do not bootstrap fitting/test histories.
    summaries = []
    keys = sorted({(r["measurement_set"], r["control_id"], r["budget"]) for r in predictions})
    for key in keys:
        members = [r for r in predictions if (r["measurement_set"], r["control_id"], r["budget"]) == key]
        item = dict(measurement_set=key[0], control_id=key[1], budget=key[2], planned=len(members),
                    predicted=sum(finite(r.get("predicted_horizon")) for r in members),
                    uncensored=sum(finite(r.get("model_log_error")) for r in members),
                    right_censored=sum(r.get("horizon_status") == "right_censored" for r in members),
                    predictions_below_censor_bound=sum(r.get("predicted_below_censor_bound") is True for r in members),
                    spectrum_beta=_average([r["spectrum_beta"] for r in members if r.get("spectrum_fit_resolved")]),
                    spectrum_fits_resolved=sum(bool(r.get("spectrum_fit_resolved")) for r in members),
                    registered_beta=_average([r["beta_reset"] for r in members if finite(r.get("beta_reset"))]),
                    spectrum_window_mass=_average([r["spectrum_window_mass"] for r in members if finite(r.get("spectrum_window_mass"))]))
        for field in ("model_log_error", "window_log_error", "canonical_log_error"):
            values = {r["seed"]: r[field] for r in members if finite(r.get(field))}
            boot = bootstrap(sorted(values), lambda picked: _average([values[u] for u in picked]), replicates, rng)
            item[field], item[field+"_lower"], item[field+"_upper"] = boot["estimate"], boot["lower"], boot["upper"]
        errors = [r["model_log_error"] for r in members if finite(r.get("model_log_error"))]
        item["rms_log_error"] = math.sqrt(_average([e*e for e in errors])) if errors else math.nan
        summaries.append(item)

    exchange = []
    for measurement_set, budget in sorted({(r["measurement_set"], r["budget"]) for r in predictions}):
        members = [r for r in predictions if (r["measurement_set"], r["budget"]) == (measurement_set, budget)]
        controls = [c for c in bundle["front"] if any(r["control_id"] == c for r in members)]
        for first, second in combinations(controls, 2):
            left = {r["seed"]: r for r in members if r["control_id"] == first}
            right = {r["seed"]: r for r in members if r["control_id"] == second}
            planned = sorted(set(left)|set(right))
            for axis in ("registered", "spectrum"):
                stability = "stability_"+axis
                paired = [u for u in planned if u in left and u in right
                    and all(finite(r.get(stability)) and r[stability] > 0
                            and finite(r.get("predicted_horizon")) and r["predicted_horizon"] > 1
                            for r in (left[u], right[u]))]
                uncensored = [u for u in paired if all(finite(r.get("horizon")) and r["horizon"] > 1
                    and not r.get("horizon_censored", True) for r in (left[u], right[u]))]
                def secant(units, horizon_field):
                    if not units:
                        return math.nan
                    denominator = _average([math.log(right[u][stability]/left[u][stability]) for u in units])
                    if denominator == 0:
                        return math.nan
                    return _average([math.log(math.log(right[u][horizon_field])/math.log(left[u][horizon_field]))
                                     for u in units])/denominator
                item = dict(measurement_set=measurement_set, budget=budget, first_control=first, second_control=second,
                            stability_axis=axis, planned_pairs=len(planned), predicted_pairs=len(paired),
                            uncensored_pairs=len(uncensored),
                            model_exchange_all_pairs=secant(paired, "predicted_horizon"))
                for label, statistic in (
                    ("measured_exchange", lambda picked: secant(picked, "horizon")),
                    ("model_exchange", lambda picked: secant(picked, "predicted_horizon")),
                    ("exchange_residual", lambda picked: secant(picked, "horizon")-secant(picked, "predicted_horizon")),
                    ("delta_log_stability", lambda picked: _average([math.log(right[u][stability]/left[u][stability]) for u in picked]))):
                    boot = bootstrap(uncensored, statistic, replicates, rng)
                    item[label], item[label+"_lower"], item[label+"_upper"] = boot["estimate"], boot["lower"], boot["upper"]
                item["stability_interval_contains_zero"] = (item["delta_log_stability_lower"] <= 0 <= item["delta_log_stability_upper"])
                exchange.append(item)

    return dict(predictions=predictions, calibrations=calibrations, summaries=summaries, exchange=exchange,
                metadata=dict(kappa=kappa, kappa_scope="fixed concentration reference, not inferred from Gaussian inputs",
                    model="equal-weight full-spectrum retention mixture, M(l)=mean exp(-l/tau)",
                    horizon_equation="log M(H_model)=log b-log N/kappa",
                    calibration="one balanced log b across controls and budgets; whole-seed leave-one-out predictions",
                    calibration_scope="resolved descriptive crossings fit the point constant; censored bounds remain reported",
                    uncertainty="whole-seed summaries conditional on computed cross-fits; excludes readout-history uncertainty and calibration refitting",
                    source_conventions=sources["metadata"],
                    saturation="no hard cap at the largest time scale; no imposed broad-edge elasticity limit",
                    interpretation="modeling adequacy review; no automatic compatibility decision or gamma adjustment"))


def report_lines(result, fmt, interval):
    lines = ["## Experimental quantities and the spectrum-to-reach bridge", "",
        r"The experimental quantities use hats: $\widehat{\mathcal R}_N=\log \widehat{\mathcal H}_N$, "
        r"$\widehat{\mathcal S}_{\mathrm F,c}=1/\mathcal I_c(\widehat\beta_T)$, and "
        r"$\widehat{\mathcal E}_{ab}=\Delta\log\widehat{\mathcal R}_N/\Delta\log\widehat{\mathcal S}_{\mathrm F,c}$. "
        "The deltas average paired seed differences before taking the ratio. "
        "$\\widehat{\\mathcal H}_N$ is the largest target-filter time constant supported at the declared score threshold (0.5) and readout budget. "
        "The retention proxy varies a decay lag instead; calibration tests the relation between these two horizon definitions.", "",
        "The experiments already display CCDFs as evidence about spectral shape. This additional calculation uses the full "
        "archived time-scale population to ask whether that spectrum predicts the readout horizon; it adds no duplicate CCDF plot. "
        "The retention proxy M(l)=mean_i exp(-l/tau_i) integrates the empirical spectral law with equal mode weights. "
        "It is not a reconstruction of the optimizer-weighted coupling envelope, and its relation to the readout is being checked.", "",
        f"Model horizons solve M(H_model)=b N^(-1/kappa), with fixed kappa={fmt(result['metadata']['kappa'])}. "
        "A single log b is calibrated across controls and budgets, balancing budgets within controls and controls within seeds. "
        "Each seed is predicted with every record of that seed excluded from calibration. The all-data fit is descriptive only. "
        "Censored horizons supply bounds on b and checks on predictions; they are never replaced by the largest lag in point calibration.", "",
        "The Fisher window is a conditioning convention, not a removal of neurons from the readout. "
        "The full-spectrum prediction is primary. Window-only empirical and conditioned-canonical predictions use the same "
        "calibrated b without refitting, separating the effect of conditioning from canonical shape approximation. "
        "An unresolved beta prevents only the canonical comparison, not the full-spectrum prediction. "
        "Model horizons may exceed max(tau). Neither a zero limiting elasticity nor a constant -1/gamma is imposed.", "",
        "The registered stability axis keeps the navigation spectrum convention. The spectrum axis recomputes information "
        "from the spectrum used by the retention model. Current long-drive Lyapunov spectra use the same frozen weights "
        "as the reach probe but independent input trajectories; the source table identifies this distinction. "
        "Optional pooled nested-budget data use their own calibration and exactly matched readout spectra.", "",
        "| Measurement set | spectra / planned | calibration seeds | common log b (all-data descriptive fit) |",
        "|---|---|---|---|"]
    for fit in result["calibrations"]:
        contributions = fit.get("per_seed_log_b", {})
        lines.append(f"| {fit['measurement_set']} | {fit['spectra_available']}/{fit['planned_records']} | "
                     f"{len(contributions)} | {fmt(fit.get('log_b'))} |")
    lines += ["", "### Predictions with the whole seed held out", "",
        "Log errors are log(H_model/H_probe); zero means agreement. Intervals resample whole held-out seeds, conditional "
        "on the calculated calibrations, and do not include fitting-stream/test-stream uncertainty or recalibrate b in each draw. "
        "The right-censor column counts predictions below an observed lower bound, not failures of an experimental endpoint. "
        "These are descriptive model checks, with no pass/fail threshold.", "",
        "| set | control | N | predicted/planned | uncensored | full-spectrum log error [CI] | window log error [CI] | canonical log error [CI] | below right-censor bound |",
        "|---|---|---|---|---|---|---|---|---|---|"]
    for row in result["summaries"]:
        intervals = " | ".join(interval(row[f], row[f+"_lower"], row[f+"_upper"], 2)
                               for f in ("model_log_error", "window_log_error", "canonical_log_error"))
        lines.append(f"| {row['measurement_set']} | {row['control_id']} | {fmt(row['budget'], 0)} | {row['predicted']}/{row['planned']} | "
                     f"{row['uncensored']} | {intervals} | {row['predictions_below_censor_bound']}/{row['right_censored']} |")
    lines += ["", "### Exchange predicted by the calibrated retention model", "",
        "Measured and modeled secants use identical uncensored seed pairs and the same stability axis. "
        "Their difference is a check of the independently predicted horizon changes, beyond the algebraic decomposition "
        "of the measured exchange. Model-only secants on all available pairs are retained separately in the CSV. "
        "The spectrum axis can be unavailable when its fitted order parameter is unresolved. "
        "Nearly equal stability coordinates make ratios unstable, even if reach is measured precisely.", "",
        "| set | N | pair | stability axis | paired/planned | measured $\\widehat{\\mathcal E}_{ab}$ [CI] | predicted E [CI] | measured minus predicted [CI] |",
        "|---|---|---|---|---|---|---|---|"]
    for row in result["exchange"]:
        values = " | ".join(interval(row[f], row[f+"_lower"], row[f+"_upper"], 2)
                            for f in ("measured_exchange", "model_exchange", "exchange_residual"))
        lines.append(f"| {row['measurement_set']} | {fmt(row['budget'], 0)} | {row['first_control']} → {row['second_control']} | "
                     f"{row['stability_axis']} | {row['uncensored_pairs']}/{row['planned_pairs']} | {values} |")
    lines += ["", "Multiple budgets test whether the same calibration transfers in N. With only one available budget, "
        "kappa and the budget law remain untested. The original unbounded references below remain useful comparators, "
        "but they are not substituted for this experimental measurement model.", ""]
    return lines


def plot(result, output):
    from rstlib.analysis import plotting
    plt = plotting.plt
    rows = [r for r in result["predictions"] if r.get("measurement_set") == "navigation_bank"
            and finite(r.get("predicted_horizon")) and r["predicted_horizon"] > 1]
    if not rows:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
    clear = [r for r in rows if finite(r.get("model_log_error"))]
    censored = [r for r in rows if r.get("horizon_status") == "right_censored" and finite(r.get("horizon_lower"))]
    if clear:
        axes[0].scatter([r["horizon"] for r in clear], [r["predicted_horizon"] for r in clear],
                        s=10, alpha=.6, color="#2563a8", label="resolved mean crossing")
    if censored:
        axes[0].scatter([r["horizon_lower"] for r in censored], [r["predicted_horizon"] for r in censored],
                        s=25, marker="$\\rightarrow$", alpha=.5, color="#b35c00", label="observed lower bound")
    values = [r["predicted_horizon"] for r in rows]+[r["horizon"] for r in clear]+[r["horizon_lower"] for r in censored]
    lo, hi = min(values)*.8, max(values)*1.2
    axes[0].plot([lo, hi], [lo, hi], "k--", lw=.8, label="equal horizons")
    axes[0].set(xscale="log", yscale="log", xlabel="$\\widehat{\\mathcal H}_N$", ylabel="$H_N^{\\mathrm{model}}$",
                title="Full-spectrum prediction; seed held out")
    axes[0].legend(fontsize=6, frameon=False)
    styles = (("model_log_error", "#2563a8", "o", "full spectrum"),
              ("window_log_error", "#b35c00", "s", "conditioned empirical"),
              ("canonical_log_error", "#4f8854", "^", "conditioned canonical"))
    for field, color, marker, label in styles:
        points = [r for r in result["summaries"] if r["measurement_set"] == "navigation_bank"
                  and finite(r.get(field)) and finite(r.get("registered_beta"))]
        axes[1].scatter([r["registered_beta"] for r in points], [r[field] for r in points],
                        color=color, marker=marker, s=16, label=label)
    axes[1].axhline(0, color="k", ls="--", lw=.8)
    axes[1].set(xlabel="registered order parameter $\\widehat\\beta_T$",
                ylabel="$\\log(H_N^{\\mathrm{model}}/\\widehat{\\mathcal H}_N)$",
                title="Same calibration; control means, uncensored")
    axes[1].legend(fontsize=6, frameon=False)
    for ax in axes:
        plotting.style_axes(ax)
    fig.tight_layout()
    plotting.save_png(fig, output/"retention_bridge.png", plotting.DPI_COMPLEX)
