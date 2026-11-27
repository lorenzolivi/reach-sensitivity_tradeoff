"""Post-run descriptive review; never filters responses or changes claim rules."""

from datetime import datetime, timezone
import hashlib
import math
from pathlib import Path
import shutil
import sys

import numpy as np

from rstlib.analysis.plot_fisher_estimators import _clean_json, holm_adjust, wilson_interval
from rstlib.analysis.plotting import DPI_SIMPLE
from rstlib.core.decoupling_inference import missing_sign_sensitivity, primary_time, replica_seed
from rstlib.core.decoupling_population import population_tau
from rstlib.core.io_utils import write_csv, write_json


TURNOVER_THRESHOLD = .2
SCOPE = (
    "Exploratory, post-run descriptive supplement. All planned seeds retained; "
    "no transition-excluded estimate, new primary test, or revised verdict. "
    "Turnover > 0.2 is a post-hoc screening flag, not a transition certificate "
    "or a definition of regime loss."
)


def number(row, field):
    try:
        return float(row.get(field))
    except (TypeError, ValueError):
        return float("nan")


def branches(cfg):
    return ["center", "sham"] + [f"a{a}_{s:+d}" for a in cfg["amplitudes"] for s in (-1, 1)]


def median_interval(values, rng, bootstrap, confidence):
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    ci = None
    if finite.size > 1:
        draws = rng.choice(finite, size=(bootstrap, finite.size), replace=True)
        ci = np.quantile(np.median(draws, axis=1), [(1-confidence)/2, (1+confidence)/2]).tolist()
    return dict(median=float(np.median(finite)) if finite.size else None, ci=ci,
                n_finite=int(finite.size), n_planned=int(values.size))


def empirical_w1(first, second):
    """Exact integral of the absolute empirical-CDF difference, in one dimension."""
    a, b = np.sort(first), np.sort(second)
    if not a.size or not b.size or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("W1 requires nonempty finite samples")
    edges = np.sort(np.concatenate((a, b)))
    difference = np.searchsorted(a, edges[:-1], side="right")/a.size - np.searchsorted(b, edges[:-1], side="right")/b.size
    return float(np.dot(np.abs(difference), np.diff(edges)))


def model_mean_log(beta, width):
    if not np.isfinite(beta) or beta < 0:
        return float("nan")
    if beta*width < 1e-4:
        return width/2-beta*width**2/12+beta**3*width**4/720
    return 1/beta-width/np.expm1(beta*width)


def fit_free_review(root, windows, cfg):
    """Fixed post-run check on raw spectra; no family, bandwidth or seed selection."""
    time, h = primary_time(cfg), min(cfg["amplitudes"])
    index = {(int(w["control_index"]), int(w["replica"]), w["branch"]): w for w in windows
             if int(w["elapsed_updates"]) == time}
    hashes, residuals, rows = {}, [], []
    width = math.log(cfg["tau_max"]/cfg["tau_min"])
    def samples(row):
        if not row:
            return None
        path = (root/row["spectrum"]).resolve()
        if root.resolve() not in path.parents:
            raise ValueError("external spectrum artifact")
        hashes[row["spectrum"]] = hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path, allow_pickle=False) as data:
            active = population_tau(data, cfg)
        complete = str(row.get("optimizer_state_complete", row.get("valid", ""))).lower() in {"true", "1"}
        if not complete or not np.isfinite(active).all() or np.any(active <= 0):
            return None
        inside = (active > cfg["tau_min"]) & (active < cfg["tau_max"])
        if (active.shape[1] < cfg["minimum_active_units"] or inside.sum() < cfg["minimum_active_units"]
                or np.any(inside, axis=0).sum() < cfg.get("minimum_tail_units", cfg["minimum_active_units"])):
            return None
        y = np.log(active[inside]/cfg["tau_min"])
        if str(row.get("valid", "")).lower() in {"true", "1"}:
            residual = model_mean_log(number(row, "beta_hat"), width)-float(np.mean(y))
            if np.isfinite(residual):
                residuals.append(abs(residual))
        return y
    for c, control in enumerate(cfg["control_values"]):
        for replica in range(cfg["replicas"]):
            ys = {name: samples(index.get((c, replica, branch), {})) for name, branch in
                  (("center", "center"), ("sham", "sham"), ("minus", f"a{h}_-1"), ("plus", f"a{h}_+1"))}
            item = dict(control_index=c, control=control, replica=replica, seed=replica_seed(cfg, replica))
            for field in ("signed_mean_gain", "absolute_mean_gain", "w1", "w1_per_control", "sham_w1",
                          "w1_over_mean_displacement", "w1_minus_sham", "opposite_exponent_sign"):
                item[field] = None
            for name, y in ys.items():
                item[f"n_{name}"] = int(len(y)) if y is not None else 0
                item[f"mean_log_{name}"] = float(np.mean(y)) if y is not None else None
            if ys["center"] is not None and ys["sham"] is not None:
                item["sham_w1"] = empirical_w1(ys["center"], ys["sham"])
            if ys["minus"] is not None and ys["plus"] is not None:
                delta = item["mean_log_plus"]-item["mean_log_minus"]
                distance = empirical_w1(ys["plus"], ys["minus"])
                item.update(signed_mean_gain=delta/(2*h), absolute_mean_gain=abs(delta)/(2*h),
                            w1=distance, w1_per_control=distance/(2*h),
                            w1_over_mean_displacement=distance/abs(delta) if abs(delta) > 1e-12 else None)
                if item["sham_w1"] is not None:
                    item["w1_minus_sham"] = distance-item["sham_w1"]
                beta_delta = number(index.get((c, replica, f"a{h}_+1"), {}), "beta_hat")-number(
                    index.get((c, replica, f"a{h}_-1"), {}), "beta_hat")
                if np.isfinite(beta_delta) and abs(beta_delta) > 1e-12 and abs(delta) > 1e-12:
                    item["opposite_exponent_sign"] = bool(delta*beta_delta < 0)
            rows.append(item)
    rng = np.random.default_rng(cfg["seed"]+92000000)
    cells = []
    fields = ("signed_mean_gain", "absolute_mean_gain", "w1", "w1_per_control", "sham_w1",
              "w1_over_mean_displacement", "w1_minus_sham")
    for c, control in enumerate(cfg["control_values"]):
        chosen = [r for r in rows if r["control_index"] == c]
        cells.append(dict(control_index=c, control=control, metrics={field: median_interval(
            [number(r, field) for r in chosen], rng, cfg["bootstrap"], cfg["confidence"]) for field in fields},
            n_motion_above_sham=int(sum(number(r, "w1_minus_sham") > 0 for r in chosen)),
            n_sham_comparisons=int(sum(np.isfinite(number(r, "w1_minus_sham")) for r in chosen))))
    contrasts = []
    for field in ("absolute_mean_gain", "w1_per_control"):
        narrow = np.array([number(r, field) for r in rows if r["control_index"] == 0])
        broad = np.array([number(r, field) for r in rows if r["control_index"] == len(cfg["control_values"])-1])
        diff = narrow-broad
        finite = np.isfinite(diff)
        sensitivity = missing_sign_sensitivity(diff)
        ratio, ci = None, None
        if finite.sum() > 1 and np.median(broad[finite]) > 1e-12:
            ratio = float(np.median(narrow[finite])/np.median(broad[finite]))
            indices = rng.integers(0, finite.sum(), size=(cfg["bootstrap"], finite.sum()))
            denominator = np.median(broad[finite][indices], axis=1)
            if np.all(denominator > 1e-12):
                ci = np.quantile(np.median(narrow[finite][indices], axis=1)/denominator,
                                 [(1-cfg["confidence"])/2, (1+cfg["confidence"])/2]).tolist()
        contrasts.append(dict(name=field, missing_sensitivity=sensitivity,
            median_paired_difference=median_interval(diff, rng, cfg["bootstrap"], cfg["confidence"]),
            ratio_of_medians=ratio, ratio_ci=ci, ratio_n_complete=int(finite.sum())))
    for contrast, p in zip(contrasts, holm_adjust([c["missing_sensitivity"]["p_worst"] for c in contrasts])):
        contrast["p_worst_holm"] = p
    return dict(scope="Post-run, fit-free descriptive check; mean shift is only a first-moment response. W1 is not Fisher information. Two supplementary sign tests form their own Holm family; original verdict unchanged.",
                rows=rows, cells=cells, contrasts=contrasts, spectrum_sha256=hashes,
                max_mean_matching_residual=max(residuals) if residuals else None,
                n_mean_matching_checks=len(residuals))


def turnover_census(windows, cfg):
    index = {(int(w["control_index"]), int(w["replica"]), w["branch"], int(w["elapsed_updates"])): w
             for w in windows}
    if len(index) != len(windows):
        raise ValueError("duplicate observation in turnover census")
    times = sorted(cfg["response_times"])
    census, events = [], []
    for c, control in enumerate(cfg["control_values"]):
        states = {}
        for replica in range(cfg["replicas"]):
            for branch in branches(cfg):
                values = [number(index.get((c, replica, branch, t), {}), "population_turnover_fraction")
                          for t in times]
                available = [bool(np.isfinite(v) and 0 <= v <= 1) for v in values]
                flags = [ok and v > TURNOVER_THRESHOLD for v, ok in zip(values, available)]
                states[replica, branch] = (available, flags)
                if any(flags):
                    first = flags.index(True)
                    row = index[c, replica, branch, times[first]]
                    origin = index.get((c, replica, "origin", 0), {})
                    event = dict(control_index=c, control=control, replica=replica,
                                 seed=replica_seed(cfg, replica), branch=branch,
                                 first_observed_time=times[first],
                                 previous_observation_time=times[first-1] if first else 0,
                                 origin_beta=number(origin, "beta_hat"))
                    for field in ("population_turnover_fraction", "beta_hat", "all_beta_diagnostic",
                                  "cohort_beta_diagnostic", "task_score", "tail_mass_given_active",
                                  "family_ks", "tau_q95"):
                        event[field] = number(row, field)
                    events.append(event)
        for i, t in enumerate(times):
            event_states = {key: any(flags[:i+1]) for key, (_, flags) in states.items()}
            unknown_states = {key: not event_states[key] and not all(available[:i+1])
                              for key, (available, _) in states.items()}
            event_seeds = sum(any(event_states[r, b] for b in branches(cfg)) for r in range(cfg["replicas"]))
            unknown_seeds = sum(not any(event_states[r, b] for b in branches(cfg))
                                  and any(unknown_states[r, b] for b in branches(cfg))
                                  for r in range(cfg["replicas"]))
            # Branches are paired clones. Only independent seeds receive intervals.
            lower = wilson_interval(event_seeds, cfg["replicas"])[0]
            upper = wilson_interval(event_seeds+unknown_seeds, cfg["replicas"])[1]
            census.append(dict(control_index=c, control=control, elapsed_updates=t,
                branches_planned=len(states), branches_flagged_at_time=sum(flags[i] for _, flags in states.values()),
                branches_unavailable_at_time=sum(not a[i] for a, _ in states.values()),
                branches_flagged_cumulative=sum(event_states.values()),
                branches_unknown_cumulative=sum(unknown_states.values()), seeds_planned=cfg["replicas"],
                seeds_flagged_cumulative=event_seeds, seeds_unknown_cumulative=unknown_seeds,
                seed_event_fraction_bounds=[event_seeds/cfg["replicas"],
                                              (event_seeds+unknown_seeds)/cfg["replicas"]],
                marginal_95_wilson_missing_assignment_envelope=[lower, upper]))
    return census, events


def pullback_summary(primary, cfg):
    """Descriptive fitted-law metric; no new test or change to primary inference."""
    values = np.full((len(cfg["control_values"]), cfg["replicas"]), np.nan)
    for row in primary:
        values[row["control_index"], row["replica"]] = number(row, "fitted_pullback")
    if np.any(values[np.isfinite(values)] < 0):
        raise ValueError("fitted pullback must be nonnegative")
    paired = np.isfinite(values[0]) & np.isfinite(values[-1])
    narrow, broad = values[0, paired], values[-1, paired]
    ratio, ci, undefined_draws = None, None, 0
    seed = cfg["seed"] + 93000000
    rng = np.random.default_rng(seed)
    # Draw the paired endpoint ratio first, preserving the manuscript calculation.
    if broad.size and np.median(broad) > 0:
        ratio = float(np.median(narrow)/np.median(broad))
        if broad.size > 1:
            indices = rng.integers(0, broad.size, size=(cfg["bootstrap"], broad.size))
            denominator = np.median(broad[indices], axis=1)
            undefined_draws = int(np.count_nonzero(denominator <= 0))
            if not undefined_draws:
                ci = np.quantile(np.median(narrow[indices], axis=1)/denominator,
                    [(1-cfg["confidence"])/2, (1+cfg["confidence"])/2]).tolist()
    cells = [dict(control_index=c, control=control, fitted_pullback=median_interval(
        values[c], rng, cfg["bootstrap"], cfg["confidence"]))
        for c, control in enumerate(cfg["control_values"])]
    return dict(scope="Post-run descriptive fitted-law directional metric I_c(beta_hat)*signed_gain^2; "
        "not independent Fisher evidence or a primary test. All planned seeds retained; "
        "ratio uses complete endpoint pairs only, with no missing-outcome claim.",
        primary_time=primary_time(cfg), amplitude=min(cfg["amplitudes"]),
        source_column="responses.csv:fitted_pullback", bootstrap_seed=seed,
        bootstrap_replicates=cfg["bootstrap"], confidence=cfg["confidence"], cells=cells,
        endpoint_ratio=dict(ratio_of_medians=ratio, ci=ci,
            n_complete=int(paired.sum()), n_planned=cfg["replicas"],
            n_missing=int((~paired).sum()), n_decreases=int(np.count_nonzero(narrow > broad)),
            undefined_bootstrap_draws=undefined_draws))


def summarize_review(windows, responses, cfg, registered):
    if cfg.get("decoupling_population") == "all_neurons":
        windows = [{**row, "population_turnover_fraction": row.get(
            "gradient_subset_population_turnover_fraction", row.get("population_turnover_fraction"))}
            for row in windows]
    time, amplitude = primary_time(cfg), min(cfg["amplitudes"])
    census, events = turnover_census(windows, cfg)
    marked = {(x["control_index"], x["replica"]) for x in events if x["first_observed_time"] <= time}
    rng = np.random.default_rng(cfg["seed"]+91000000)
    primary, cells = [], []
    for c, control in enumerate(cfg["control_values"]):
        rows = [r for r in responses if (r["control_index"], r["elapsed_updates"], r["amplitude"]) == (c, time, amplitude)]
        by_replica = {r["replica"]: r for r in rows}
        if len(rows) != len(by_replica) or set(by_replica) - set(range(cfg["replicas"])):
            raise ValueError("invalid replica identities in supplementary response table")
        rows = [by_replica.get(r, {}) for r in range(cfg["replicas"])]
        for replica, row in enumerate(rows):
            item = dict(control_index=c, control=control, replica=replica, seed=replica_seed(cfg, replica),
                        high_turnover_by_primary=(c, replica) in marked)
            for field in ("signed_gain", "beta_hat", "empirical_tilt_information", "fitted_fisher_information",
                          "variance_ratio", "family_ks", "tau_q95", "fitted_motion", "sham_motion", "fitted_pullback"):
                item[field] = number(row, field)
            primary.append(item)
        cells.append(dict(control_index=c, control=control,
            signed_gain=median_interval([number(r, "signed_gain") for r in rows], rng, cfg["bootstrap"], cfg["confidence"])))
    return dict(scope=SCOPE, primary_time=time, amplitude=amplitude, turnover_threshold=TURNOVER_THRESHOLD,
        median_confidence=cfg["confidence"], median_bootstrap_replicates=cfg["bootstrap"],
        median_scope="Pointwise seed-bootstrap intervals for medians; observed subsets if missing, no exclusions or new significance test.",
        census_scope="Flags at sampled windows, not continuous event times. Cumulative counts deduplicate branches and seeds. Unknown is not event-free.",
        registered_primary_contrasts_supported=registered.get("primary_contrasts_supported"),
        cells=cells, primary_rows=primary, turnover_census=census, turnover_events=events,
        pullback=pullback_summary(primary, cfg))


def render_review(review, windows, cfg, registered, root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    files = []
    def save(fig, name):
        path = root/f"{name}.png"
        fig.savefig(path, dpi=DPI_SIMPLE)
        files.append(path.name)
        plt.close(fig)

    colors = {False: "#247a78", True: "#bc433d"}
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.8), layout="constrained")
    fields = ["signed_gain", "signed_gain", "variance_ratio", "empirical_tilt_information", "tau_q95", "fitted_motion"]
    titles = ["Signed response: all seeds", "Signed response: central zoom", "Family mismatch",
              "Log-time variance and model curvature", "Observed broadening", "Fitted-law motion and sham"]
    labels = [r"$\widehat g_z(800)$".replace("800", str(review["primary_time"]))]*2 + [
        r"$\widehat{\mathrm{Var}}(\log(\tau/u))/\mathcal{I}_c$", "Variance / model curvature",
        r"$\tau_{0.95}$", "Average symmetric KL"]
    for ax, field, title, label in zip(axes.flat, fields, titles, labels):
        for row in review["primary_rows"]:
            x = row["control_index"] + .24*((row["replica"]+.5)/cfg["replicas"]-.5)
            y = row[field]
            if np.isfinite(y) and (field not in ("tau_q95", "fitted_motion") or y > 0):
                ax.scatter(x, y, s=18, color=colors[row["high_turnover_by_primary"]], alpha=.65)
            if field in ("empirical_tilt_information", "fitted_motion"):
                extra = row["fitted_fisher_information" if field == "empirical_tilt_information" else "sham_motion"]
                if np.isfinite(extra) and extra > 0:
                    ax.scatter(x, extra, s=15, marker="x", color="0.5", alpha=.45)
        ax.set(title=title, ylabel=label, xlabel=r"Gate diffusion $\eta_G$")
        ax.set_xticks(range(len(cfg["control_values"])), [f"{v:g}" for v in cfg["control_values"]])
        ax.grid(alpha=.18)
    for ax in axes[0, :2]:
        ax.axhline(0, color="0.6", linewidth=.8)
        for cell in review["cells"]:
            c, median = cell["control_index"], cell["signed_gain"]
            source = next(x for x in registered["cells"] if (x["control_index"], x["elapsed_updates"], x["amplitude"])
                          == (c, review["primary_time"], review["amplitude"]))
            for x, estimate, ci, marker, color in ((c-.17, source["metrics"]["signed_gain"]["mean"],
                    source["metrics"]["signed_gain"]["ci"], "s", "black"),
                    (c+.17, median["median"], median["ci"], "D", "#80629a")):
                if estimate is not None:
                    ax.plot(x, estimate, marker=marker, color=color, markersize=4)
                    if ci:
                        ax.vlines(x, *ci, color=color, linewidth=1.4)
    gains = [r["signed_gain"] for r in review["primary_rows"] if np.isfinite(r["signed_gain"])]
    if gains:
        low, high = np.quantile(gains, [.05, .95])
        pad = max((high-low)*.15, .01)
        axes[0, 1].set_ylim(low-pad, high+pad)
        clipped = sum(g < low-pad or g > high+pad for g in gains)
        axes[0, 1].set_title(f"Central zoom ({clipped} points outside; all at left)", fontsize=10)
    axes[0, 2].axhline(1, linestyle="--", color="0.5")
    for ax in axes[1, 1:]:
        ax.set_yscale("log")
    axes[1, 0].text(.02, .97, "Gray crosses: fitted curvature", va="top", transform=axes[1, 0].transAxes, fontsize=8)
    axes[1, 2].legend(handles=[Line2D([], [], marker="x", linestyle="", color="0.5", label="Sham motion")],
                      loc="upper right", fontsize=8)
    handles = [Line2D([], [], marker=m, linestyle="", color=color, label=label) for m, color, label in
        [("o", colors[False], "No observed high-turnover flag by primary time"),
         ("o", colors[True], "High-turnover flag; retained"), ("s", "black", "Registered mean / CI"),
         ("D", "#80629a", "Supplementary median / CI")]]
    fig.legend(handles=handles, loc="outside upper center", ncol=2, fontsize=8)
    save(fig, "rnn_decoupling_seed_review")

    marked = sorted({(x["control_index"], x["replica"]) for x in review["primary_rows"] if x["high_turnover_by_primary"]})
    for c, replica in marked:
        selected = [w for w in windows if int(w["control_index"]) == c and int(w["replica"]) == replica]
        origin = next((w for w in selected if w["branch"] == "origin"), {})
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), layout="constrained")
        for branch, color in zip(branches(cfg), ("black", "0.5", "#236da5", "#c44840", "#247a78", "#9564ad")):
            label = "No kick" if branch == "center" else "Sham"
            if branch.startswith("a"):
                amplitude, sign = branch[1:].split("_")
                label = rf"$\Delta z={float(amplitude)*int(sign):+.2f}$"
            rows = sorted((w for w in selected if w["branch"] == branch), key=lambda w: int(w["elapsed_updates"]))
            for ax, field in zip(axes, ("beta_hat", "population_turnover_fraction", "task_score")):
                times = [int(w["elapsed_updates"]) for w in rows]
                values = [number(w, field) for w in rows]
                if field != "population_turnover_fraction" and origin:
                    times, values = [0]+times, [number(origin, field)]+values
                ax.plot(times, values, marker="o", markersize=3, color=color,
                        linestyle="--" if branch == "sham" or branch.startswith(f"a{max(cfg['amplitudes'])}_") else "-", label=label)
        for ax, label in zip(axes, (r"Fitted exponent $\widehat\beta_T$", "Recorded population turnover", "Held-out task score")):
            ax.set(xlabel="Updates after perturbation", ylabel=label)
            ax.axvline(review["primary_time"], color="0.6", linestyle=":")
            ax.grid(alpha=.18)
        axes[1].axhline(TURNOVER_THRESHOLD, color="0.5", linestyle="--")
        axes[0].legend(fontsize=7, ncol=2)
        fig.suptitle(f"Exploratory trajectory: control {cfg['control_values'][c]:g}, replica {replica}, seed {replica_seed(cfg, replica)}")
        save(fig, f"rnn_decoupling_trajectory_c{c}_r{replica}")
    return files


def render_paper_panels(review, cfg, registered, root, paper_dir=None):
    """Four panels and a shared control key; signed outliers remain visible."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    cells = sorted((c for c in registered["cells"] if c["elapsed_updates"] == review["primary_time"]
                    and c["amplitude"] == review["amplitude"]), key=lambda c: c["control_index"])
    colors = ("#247a78", "#ce7730", "#725c9c", "#336eaa")
    xmax = max([.8]+[1.06*r["beta_hat"] for r in review["primary_rows"] if np.isfinite(r["beta_hat"])])
    files = []
    with plt.rc_context({"font.size": 10, "axes.labelsize": 11, "legend.fontsize": 8,
                         "font.family": "serif", "mathtext.fontset": "stix"}):
        legend_fig = plt.figure(figsize=(8.6, .36))
        handles = [Line2D([], [], linestyle="none", marker="o", color=color,
                          label=rf"$\eta_G={cfg['control_values'][c['control_index']]:g}$")
                   for c, color in zip(cells, colors)]
        legend_fig.legend(handles=handles, loc="center", ncol=len(handles),
                          frameon=False, fontsize=11, handletextpad=.5, columnspacing=2.)
        legend_path = root/"exp1_control_legend.png"
        legend_fig.savefig(legend_path, dpi=DPI_SIMPLE)
        files.append(legend_path.name)
        plt.close(legend_fig)
        for name in ("spectrum", "information", "response", "law_motion"):
            fig, ax = plt.subplots(figsize=(4.3, 3.3), layout="constrained")
            ax.set_xlabel(r"$\widehat\beta_T$")
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(alpha=.17)

            def point(c, estimate, color, marker="o", label=None, statistic="mean", offset=0.):
                x = c["metrics"]["beta_hat"]["mean"]
                value = estimate[statistic]
                if x is None or value is None:
                    return
                ci = estimate["ci"]
                yerr = [[value-ci[0]], [ci[1]-value]] if ci else None
                ax.errorbar(x+offset, value, yerr=yerr, fmt=marker, color=color,
                            markersize=5, capsize=2.5, linewidth=1.1, label=label, zorder=4)

            if name == "spectrum":
                for c, color in zip(cells, colors):
                    rows = [r for r in review["primary_rows"] if r["control_index"] == c["control_index"]]
                    ax.scatter([r["beta_hat"] for r in rows], [r["tau_q95"] for r in rows],
                               color=color, alpha=.35, s=12)
                    point(c, c["metrics"]["tau_q95"], color)
                ax.set_yscale("log")
                ax.set_ylabel(r"$\tau_{0.95}$")
                if not any(c["metrics"]["tau_q95"]["mean"] is not None and
                           c["metrics"]["beta_hat"]["mean"] is not None for c in cells):
                    ax.set_ylim(1., 10.)
                    ax.text(.5, .5, "Not resolved", transform=ax.transAxes, ha="center")
            elif name == "information":
                from rstlib.core.measurement import truncated_pareto_fisher
                beta = np.linspace(0., xmax, 250)
                fisher = [truncated_pareto_fisher(b, cfg["tau_min"], cfg["tau_max"]) for b in beta]
                ax.plot(beta, fisher, "--", color="0.45", label=r"$\mathcal{I}_c$")
                ceiling = math.log(cfg["tau_max"]/cfg["tau_min"])**2/12
                ax.axhline(ceiling, color="0.65", linestyle=":", label="Model ceiling")
                for c, color in zip(cells, colors):
                    rows = [r for r in review["primary_rows"] if r["control_index"] == c["control_index"]]
                    ax.scatter([r["beta_hat"] for r in rows], [r["empirical_tilt_information"] for r in rows],
                               color=color, alpha=.3, s=12)
                    point(c, c["metrics"]["empirical_tilt_information"], color)
                ax.set_ylabel(r"$\widehat V$")
                ax.set_ylim(0, ceiling*1.24)
                ax.legend(loc="upper right", frameon=False)
            elif name == "response":
                for c, med, color in zip(cells, review["cells"], colors):
                    rows = [r for r in review["primary_rows"] if r["control_index"] == c["control_index"]]
                    for r in rows:
                        flagged = r["high_turnover_by_primary"] and cfg.get("decoupling_population") != "all_neurons"
                        ax.scatter(r["beta_hat"], r["signed_gain"], s=23 if flagged else 12,
                                   color="#b83331" if flagged else color,
                                   marker="x" if flagged else "o", alpha=.6, zorder=3)
                    point(c, med["signed_gain"], "black", "D", "Median" if c == cells[0] else None, "median")
                    point(c, c["metrics"]["signed_gain"], "0.5", "s", "Mean" if c == cells[0] else None, offset=.014)
                ax.axhline(0, color="0.55", linewidth=.8)
                ax.set_yscale("symlog", linthresh=.1, linscale=1.)
                ax.set_yticks([-.5, -.2, -.1, 0., .1, .5, 1., 5.], labels=["−0.5", "−0.2", "−0.1", "0", "0.1", "0.5", "1", "5"])
                ax.set_ylabel(r"$\widehat g_z$")
                if ax.get_legend_handles_labels()[0]:
                    ax.legend(loc="upper left", frameon=False)
            else:
                for field, color, marker, label in (
                    ("absolute_mean_gain", "#247a78", "o", r"$\widehat r_\mu$"),
                    ("w1_per_control", "#ce7730", "s", r"$\widehat r_W$")):
                    x, y = [], []
                    for c, cell in zip(cells, review["fit_free"]["cells"]):
                        estimate = cell["metrics"][field]
                        point(c, estimate, color, marker, label if c == cells[0] else None, "median")
                        x.append(c["metrics"]["beta_hat"]["mean"])
                        y.append(estimate["median"])
                    ax.plot(x, y, color=color, linewidth=.8, alpha=.6)
                ax.set_ylabel(r"$\widehat r_\mu,\ \widehat r_W$")
                ax.set_ylim(bottom=0.)
                if ax.get_legend_handles_labels()[0]:
                    ax.legend(loc="upper right", frameon=False)
            ax.set_xlim(-.025, xmax+.02)
            if xmax == .8:
                ax.set_xticks([0., .2, .4, .6, .8])
            path = root/f"exp1_{name}.png"
            fig.savefig(path, dpi=DPI_SIMPLE)
            files.append(path.name)
            plt.close(fig)
    if paper_dir is not None:
        destination = Path(paper_dir)
        destination.mkdir(parents=True, exist_ok=True)
        for name in files:
            if name.endswith(".png") and (root/name).resolve() != (destination/name).resolve():
                shutil.copyfile(root/name, destination/name)
    return files


def write_review(root, windows, responses, cfg, registered, paper_dir=None):
    root = Path(root)
    review = summarize_review(windows, responses, cfg, registered)
    review["fit_free"] = fit_free_review(root, windows, cfg)
    figures = render_review(review, windows, cfg, registered, root)
    figures += render_paper_panels(review, cfg, registered, root, paper_dir)
    write_csv(root/"supplementary_seed_responses.csv", _clean_json(review["primary_rows"]))
    write_csv(root/"supplementary_turnover_census.csv", _clean_json(review["turnover_census"]))
    write_csv(root/"supplementary_turnover_events.csv", _clean_json(review["turnover_events"]))
    write_csv(root/"supplementary_law_motion.csv", _clean_json(review["fit_free"]["rows"]))
    repo = Path(__file__).resolve().parents[2]
    sources = ("rstlib/analysis/rnn_decoupling_review.py", "rstlib/analysis/plot_rnn_decoupling.py",
               "rstlib/analysis/plot_fisher_estimators.py", "rstlib/analysis/plotting.py",
               "rstlib/core/decoupling_inference.py", "rstlib/core/decoupling_population.py", "rstlib/core/io_utils.py",
               "rstlib/core/strategy_comparison.py", "rstlib/core/measurement.py")
    inputs = ("resolved_config.json", "planning.json", "windows.csv", "run_metadata.json", "failures.json",
              "summary.json", "responses.csv", "report.md")
    review["provenance"] = dict(created_utc=datetime.now(timezone.utc).isoformat(), python=sys.version,
        numpy=np.__version__, original_simulation_metadata_unchanged=True,
        input_sha256={name: hashlib.sha256((root/name).read_bytes()).hexdigest() for name in inputs if (root/name).is_file()},
        source_sha256={name: hashlib.sha256((repo/name).read_bytes()).hexdigest() for name in sources})
    review["figure_files"] = figures
    review["paper_panels"] = dict(png_dpi=DPI_SIMPLE,
        exported_directory=str(Path(paper_dir).resolve()) if paper_dir is not None else None,
        sha256={name: hashlib.sha256((root/name).read_bytes()).hexdigest() for name in figures if name.startswith("exp1_")})
    write_json(root/"supplementary_summary.json", _clean_json(review))
    lines = ["# Decoupling: Supplementary Artifact Review", "", SCOPE, "",
        f"Registered all-three-contrast verdict: **{review['registered_primary_contrasts_supported']}** (unchanged).",
        f"Common primary time: {review['primary_time']}; kick: {review['amplitude']}.", "",
        "## All-Seed Response Distribution", "", review["median_scope"],
        f"Confidence level: {100*review['median_confidence']:g}%; bootstrap draws: {review['median_bootstrap_replicates']}.",
        "A sign test concerns direction probabilities, not the mean. Neither medians nor turnover flags repair an unresolved mean-response or local-derivative interpretation.", "",
        "| Control | Finite / planned | Signed-gain median [pointwise CI] |",
        "|---|---|---|"]
    for cell in review["cells"]:
        m = cell["signed_gain"]
        estimate = f"{m['median']:.5g}" if m["median"] is not None else "not evaluated"
        ci = f"[{m['ci'][0]:.5g}, {m['ci'][1]:.5g}]" if m["ci"] else "CI unavailable"
        lines.append(f"| {cell['control']:g} | {m['n_finite']}/{m['n_planned']} | {estimate} {ci} |")
    def interval(x):
        if x["median"] is None:
            return "not evaluated"
        ci = f" [{x['ci'][0]:.4g}, {x['ci'][1]:.4g}]" if x["ci"] else " (CI unavailable)"
        return f"{x['median']:.4g}"+ci
    pullback = review["pullback"]
    lines += ["", "## Derived Fitted-Law Pullback", "", pullback["scope"],
        f"Source: `{pullback['source_column']}`; time: {pullback['primary_time']}; kick: {pullback['amplitude']}. "
        f"Bootstrap seed: {pullback['bootstrap_seed']}; draws: {pullback['bootstrap_replicates']}; "
        f"confidence: {100*pullback['confidence']:g}%.", "",
        "| Control | Finite / planned | Pullback median [pointwise CI] |", "|---|---|---|"]
    for cell in pullback["cells"]:
        x = cell["fitted_pullback"]
        lines.append(f"| {cell['control']:g} | {x['n_finite']}/{x['n_planned']} | {interval(x)} |")
    ratio = pullback["endpoint_ratio"]
    lines += ["", "Narrow / broad ratio of medians [paired-bootstrap CI]: "
        f"{interval(dict(median=ratio['ratio_of_medians'], ci=ratio['ci']))}. "
        f"Complete pairs: {ratio['n_complete']}/{ratio['n_planned']}; missing: {ratio['n_missing']}; "
        f"paired decreases: {ratio['n_decreases']}/{ratio['n_planned']}. "
        f"Undefined bootstrap ratios: {ratio['undefined_bootstrap_draws']}. "
        "Endpoint pairs are resampled together; undefined ratios are not silently dropped."]
    fit_free = review["fit_free"]
    lines += ["", "## Fit-Free Distribution Check", "", fit_free["scope"],
        "This analysis was specified after the run and after exploratory feedback, not before observing its outcomes. "
        "At the original primary time and smaller kick, the population declared in resolved_config is conditioned on the original open tail interval. "
        "Here y = log(tau/u), Delta mean = mean(y_plus)-mean(y_minus), and W1 is the exact integral of the absolute empirical-CDF difference. "
        "The W1 / absolute mean-shift ratio is unavailable when the mean shift is at numerical zero (1e-12). "
        "All planned seeds remain; intervals resample whole seeds, not pooled snapshots or units. "
        "Magnitude summaries can be noise-inflated; the paired sham distances and signed summaries are reported alongside them.",
        f"Maximum mean-matching residual: {fit_free['max_mean_matching_residual']} across {fit_free['n_mean_matching_checks']} valid fitted laws. "
        "Thus the exponent and the mean log time scale are monotone reparameterizations of the same statistic, not independent evidence. "
        "Under the truncated family d m_c / d beta = -I_c; that conversion does not identify empirical variance with the true trained-family Fisher information.", "",
        "| Control | Signed mean response [CI] | Absolute mean response [CI] | W1 / (2h) [CI] | W1 / absolute mean shift [CI] | Raw sham W1 [CI] | Kick W1 > sham / compared |",
        "|---|---|---|---|---|---|---|"]
    for cell in fit_free["cells"]:
        lines.append(f"| {cell['control']:g} | " + " | ".join(interval(cell["metrics"][field]) for field in
            ("signed_mean_gain", "absolute_mean_gain", "w1_per_control", "w1_over_mean_displacement", "sham_w1"))
            + f" | {cell['n_motion_above_sham']}/{cell['n_sham_comparisons']} |")
    lines += ["", "Narrow-minus-broad contrasts: exact two-sided paired sign tests, Holm-adjusted across these two supplementary tests only. "
              "Ratio intervals use paired resampling of complete seeds; the sign tests assign missing signs adversely.", "",
              "| Statistic | Positive / planned | Missing | Median paired difference [CI] | Ratio of medians [CI] | Holm p |",
              "|---|---|---|---|---|---|"]
    for c in fit_free["contrasts"]:
        s = c["missing_sensitivity"]
        lines.append(f"| {c['name']} | {s['n_positive']}/{s['n_planned']} | {s['n_missing']} | "
            f"{interval(c['median_paired_difference'])} | {c['ratio_of_medians']} {c['ratio_ci']} | {c['p_worst_holm']:.6g} |")
    lines += ["", "The empirical log-time variance and the truncated-model curvature are different measurements. "
              "The model's c^2/12 ceiling is not an upper bound for arbitrary distributions on this support. "
              "Fit-free curves need not be monotone at intermediate controls. Endpoint attenuation does not identify a Fisher matrix or certify infinitesimal response."]
    lines += ["", "## Exploratory Turnover Census", "", review["census_scope"],
        "At-time and cumulative counts are distinct. The threshold was chosen after inspecting outcomes. "
        "It does not establish a tipping transition, its cause, or regime loss. All seed-level estimates retain flagged observations.",
        "Cloned branches are correlated; branch counts are descriptive only. Marginal 95% Wilson intervals refer to independent seeds, "
        "with unknown seeds assigned both ways to bound missingness. They are descriptive, not simultaneous or confirmatory tests.", "",
        "| Control | Time | Branches flagged at time / planned | Branches flagged by time / planned | Unknown by time | Seeds flagged / planned | Unknown seeds | Seed-rate interval |",
        "|---|---|---|---|---|---|---|---|"]
    for x in review["turnover_census"]:
        lo, hi = x["marginal_95_wilson_missing_assignment_envelope"]
        lines.append(f"| {x['control']:g} | {x['elapsed_updates']} | {x['branches_flagged_at_time']}/{x['branches_planned']} | "
            f"{x['branches_flagged_cumulative']}/{x['branches_planned']} | {x['branches_unknown_cumulative']} | "
            f"{x['seeds_flagged_cumulative']}/{x['seeds_planned']} | {x['seeds_unknown_cumulative']} | [{lo:.3f}, {hi:.3f}] |")
    lines += ["", "## Interpretation And Artifacts", "",
        "Trajectory panels include every seed with an observed turnover flag at or before the primary horizon, "
        "regardless of control or gain direction. No top-outlier selection is used. Events first observed later remain in the census and event CSV.",
        "The event CSV archives the first flagged window per branch, including active-tail, fixed-cohort and all-unit exponent diagnostics. "
        "Unavailable diagnostics remain unavailable. The event's exact onset between sampled windows is not known.",
        "The central gain zoom displays only a labeled central range; its companion shows every finite gain. "
        "Red points remain in the means and medians. Missing measurements retain their planned denominator. "
        "Log-axis panels omit nonpositive values, not scientific observations from tables.",
        f"Nonpositive finite sham values omitted on the log axis: {sum(np.isfinite(r['sham_motion']) and r['sham_motion'] <= 0 for r in review['primary_rows'])}.",
        "Measured log-time variance and model Fisher curvature remain distinct; their ratio is shown explicitly. Broadening is not measured reach. "
        "Population turnover alone does not imply failure to hold a commanded population law.", "",
        "Original report, verdict and simulation provenance are not replaced by this supplement. "
        "Supplementary source and input hashes are in supplementary_summary.json.", ""]
    lines.extend(f"- [{name}]({name})" for name in figures if name.endswith(".png"))
    (root/"supplementary_report.md").write_text("\n".join(lines)+"\n")
    return review
