"""Reports and figures for local exchange on the navigation development chart.

This module consumes the diagnostic's in-memory reduction only. It does not
load archives, select controls, alter an experimental endpoint or impose a
compatibility threshold.
"""
from __future__ import annotations

from collections import Counter
import math
from pathlib import Path

import numpy as np


def _number(value):
    if value is None or isinstance(value, bool):
        return math.nan
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def _finite(value):
    return math.isfinite(_number(value))


def _fmt(value, digits=3):
    value = _number(value)
    if math.isnan(value):
        return "—"
    if math.isinf(value):
        return "−∞" if value < 0 else "+∞"
    if value == 0:
        return "0"
    return f"{value:.{digits}g}"


def _interval(row, stem):
    return f"[{_fmt(row.get(stem+'_lower'))}, {_fmt(row.get(stem+'_upper'))}]"


def _percentage(value):
    return f"{100*_number(value):.1f}%" if _finite(value) else "—"


def report_lines(result):
    """Return a self-contained Markdown account of every control and edge."""
    controls = result.get("controls", [])
    contrasts = result.get("contrasts", [])
    metadata = result.get("metadata", {})
    directions = Counter(r.get("path_axis") for r in contrasts)
    n_spectra = sum(int(r.get("n_spectrum", 0)) for r in controls)
    lines = [
        "# Local effective exchange in Experiment 3", "",
        "Development diagnostic; update the same comparisons on independent validation networks. "
        "Here effective means local to neighboring operating points and the direction of the control change. "
        "It does not mean a new universal exponent.", "",
        f"The diagnostic retains all {len(controls)} controls ({n_spectra} measured spectra), "
        f"with {directions.get('diffusion', 0)} adjacent diffusion contrasts at fixed drift and "
        f"{directions.get('drift', 0)} adjacent drift contrasts at fixed diffusion. "
        "These are finite control intervals, not infinitesimal derivatives. "
        "Most chart segments are not Pareto-front segments; front membership is marked separately.", "",
        "## What is measured and what is predicted", "",
        r"The experimental reach is $\widehat{\mathcal R}_N=\log \widehat{\mathcal H}_N$, "
        r"and fitted stability is $\widehat{\mathcal S}_{\mathrm F,c}=1/\mathcal I_c(\widehat\beta_T)$. "
        r"For each neighboring pair, $\widehat{\mathcal E}_{ab}=\overline{\Delta\log\widehat{\mathcal R}_N}/"
        r"\overline{\Delta\log\widehat{\mathcal S}_{\mathrm F,c}}$. "
        "The numerator and denominator average the same paired seeds before division.", "",
        r"The idealized unbounded power-law front has exchange $-1/\gamma$ "
        r"($-1/2$ for the canonical model; the modeled bracket $\gamma\in[2,3]$ gives $[-1/2,-1/3]$). "
        "That bracket is a theoretical reference, not an acceptance interval. "
        r"Keeping its reach proxy $\mathcal R_N=A_N/\beta$ while using the actual finite-window "
        r"stability coordinate instead gives the pair-specific reference "
        r"$-\overline{\Delta\log\widehat\beta_T}/\overline{\Delta\log\widehat{\mathcal S}_{\mathrm F,c}}"
        r"=-1/\gamma_{c,\rm sec}$. This is a different reference at each operating interval.", "",
        r"The decomposition $\widehat{\mathcal E}_{ab}=-r_H/\gamma_{c,\rm sec}$ separates "
        "the observed local change in reach from finite-window compression of the stability axis. "
        "It is an identity, not an independent prediction of reach. The stability floor "
        r"$\mathcal S_0=12/c^2$ identifies proximity to the ceiling of fitted information; "
        "it does not itself imply saturation of the measured reach.", "",
        "## Uncertainty and censoring", "",
        "Complete-pair point estimates and their seed-only intervals use the networks whose original "
        "mean score curves have an interpolated horizon at both controls. When this is fewer than "
        "the planned seeds, that point describes a selected subset. The reach and information elasticities in that row use the same complete pairs. "
        "The displayed finite-window reference uses all available spectral pairs, independently of horizon censoring.", "",
        "The all-planned uncertainty calculation resamples whole training seeds and whole evaluation "
        "streams within each seed. The same stream indices are used across controls and time constants, preserving "
        "the paired design. Each draw recomputes the mean score curve and its horizon. These intervals "
        "include evaluation-stream uncertainty conditional on the archived pooled fit; they do not "
        "refit the readout or reconstruct uncertainty from new fitting histories.", "",
        "Censored horizons remain one-sided and nonmonotone or unavailable measurements remain "
        "explicit. Bounds extending to infinity are not clipped into estimates or dropped from the "
        "bootstrap. A small stability difference can make a local ratio unstable. All-planned bounds "
        "and complete-pair point estimates therefore need not describe the same estimand. "
        "Intervals are pointwise descriptive bootstrap uncertainty, not simultaneous confidence bands "
        "over the chart or automatic validity decisions.", "",
        "## Coverage and stability headroom", "",
        r"Headroom is $\widehat{\mathcal S}_{\mathrm F,c}-\mathcal S_0$; relative headroom is "
        r"$(\widehat{\mathcal S}_{\mathrm F,c}-\mathcal S_0)/\widehat{\mathcal S}_{\mathrm F,c}$. "
        "Means retain every available planned network, independently of family-fit flags.", "",
        "| control | drift | diffusion | spectra/planned | point horizons | right/left censored | nonmonotone | mean β | mean stability | mean headroom | relative headroom |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in controls:
        lines.append(f"| {r['control_id']} | {_fmt(r.get('kappa'))} | {_fmt(r.get('eta'))} | "
            f"{r.get('n_spectrum', 0)}/{r.get('n_planned', 0)} | {r.get('n_point_horizons', 0)} | "
            f"{r.get('n_right_censored', 0)}/{r.get('n_left_censored', 0)} | {r.get('n_nonmonotone', 0)} | "
            f"{_fmt(r.get('mean_beta'))} | {_fmt(r.get('mean_stability'))} | "
            f"{_fmt(r.get('mean_stability_headroom'))} | {_percentage(r.get('mean_relative_headroom'))} |")
    lines += ["", "## Every adjacent local contrast", "",
        "A star marks adjacent controls that both belong to the registered conservative front. "
        "‘Finite draws’ is the fraction of all-planned nested draws in which the point rate is resolved, "
        "not a completion fraction or an acceptance threshold. Open bounds retain censoring. "
        "The figure displays the all-planned bounds, never the narrower seed-only intervals as full uncertainty.", "",
        "| adjacent controls | direction (fixed control) | complete/planned | complete-pair exchange [seed-only interval] | all-planned nested bounds | all-spectral-pair proxy reference | r_H | γ_c,sec | finite draws | status |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in contrasts:
        fixed = "κ" if r.get("path_axis") == "diffusion" else "η"
        mark = " ★" if r.get("front_pair") else ""
        lines.append(f"| {r['first_control']} → {r['second_control']}{mark} | "
            f"{r.get('path_axis')} ({fixed}={_fmt(r.get('fixed_control_value'))}) | "
            f"{r.get('n_complete_pairs', 0)}/{r.get('n_planned', 0)} | "
            f"{_fmt(r.get('point_exchange'))} {_interval(r, 'point_exchange')} | "
            f"{_interval(r, 'nested_exchange')} | {_fmt(r.get('allpairs_model_reference'))} {_interval(r, 'allpairs_model_reference')} | "
            f"{_fmt(r.get('point_r_H'))} | {_fmt(r.get('point_gamma_c'))} | "
            f"{_percentage(r.get('nested_point_resolved_fraction'))} | {r.get('nested_exchange_status', '—')} |")
    lines += ["", "## Why a local rate can remain unresolved", "",
        "The following components use all planned spectral pairs and the nested measurement draws. "
        "The diagnostic reports the sources of lost resolution without relabeling them as zero exchange. "
        "The unbounded-reach proxy predicts a zero residual Δ log R̃ + Δ log β; "
        "these residual bounds compare that prediction without dividing by a small stability difference.", "",
        "| adjacent controls | Δ log stability [interval] | Δ log reach bounds | reach-proxy residual bounds | stability interval includes zero | censored draws | nonmonotone draws | unavailable draws |",
        "|---|---:|---:|---:|---|---:|---:|---:|",
    ]
    for r in contrasts:
        lines.append(f"| {r['first_control']} → {r['second_control']} | "
            f"{_fmt(r.get('delta_log_stability'))} {_interval(r, 'delta_log_stability')} | "
            f"{_interval(r, 'nested_delta_log_reach')} | {_interval(r, 'nested_proxy_residual')} | "
            f"{r.get('denominator_interval_contains_zero', '—')} | "
            f"{_percentage(r.get('nested_censored_fraction'))} | "
            f"{_percentage(r.get('nested_nonmonotone_fraction'))} | "
            f"{_percentage(r.get('nested_unavailable_fraction'))} |")
    lines += ["", "## Typical-network exchange: secondary robustness check", "",
        "This check reports the median of the planned networks' individual local exchange rates. "
        "It answers a typical-network question and is not the ratio of mean increments reported above. "
        "All neighboring pairs are evaluated; the estimator is not selected separately for favorable pairs. "
        "Censoring is propagated through each per-network ratio and then through the median, so a "
        "typical rate can remain bounded when a minority of horizons has an open bound. "
        "A point is printed only when the original mean curves identify the planned-seed median. "
        "The reference is the median of the corresponding per-network finite-window proxy rates. "
        "Nested intervals retain seed and paired evaluation-stream variation, conditional on the saved readouts. "
        "They are pointwise descriptive intervals, not a multiplicity-adjusted family of tests.", "",
        "| adjacent controls | median point | original-curve median bounds | nested median bounds | median proxy reference [seed interval] | status |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for r in contrasts:
        mark = " ★" if r.get("front_pair") else ""
        lines.append(f"| {r['first_control']} → {r['second_control']}{mark} | "
            f"{_fmt(r.get('median_per_seed_exchange'))} | {_interval(r, 'median_mean_curve_point')} | "
            f"{_interval(r, 'nested_median_exchange')} | "
            f"{_fmt(r.get('median_model_reference'))} {_interval(r, 'median_model_reference')} | "
            f"{r.get('nested_median_exchange_status', '—')} |")
    lines += ["", "## Grid-restricted exchange: a separate descriptive quantity", "",
        "This supplementary calculation caps the horizon at the largest measured lag, 31,600 "
        "for the full recipe, and recomputes that capped endpoint in each draw. It therefore asks "
        "about reach within the measured grid. It is not an estimate of the uncensored horizon or "
        "of the unbounded theoretical exchange. Two capped horizons can give a zero numerator "
        "even when their true horizons differ.", "",
        "| adjacent controls | capped-pair seed count | grid-restricted exchange [nested interval] |",
        "|---|---:|---:|",
    ]
    for r in contrasts:
        lines.append(f"| {r['first_control']} → {r['second_control']} | "
            f"{r.get('restricted_capped_seed_count', '—')} | "
            f"{_fmt(r.get('restricted_exchange'))} {_interval(r, 'restricted_exchange')} |")
    lines += ["", "## Interpretation and independent validation", "",
        "A negative local exchange records a reach–stability trade-off along that control interval. "
        "A positive value describes joint improvement or joint deterioration in the chosen direction, "
        "so it is not a local Pareto-front trade-off. The signs must be read with their uncertainty. "
        "Broad operating points with open horizon bounds do not establish a flat reach curve. "
        "Likewise, matching an idealized reference inside a wide or open interval is not affirmative "
        "evidence that the reference predicts the data.", "",
        "A useful next check is to keep these development control pairs and local coefficients fixed, "
        "then compare their predicted reach increments with independent validation networks. "
        "Reproducibility of such local empirical costs is distinct from validation of the idealized "
        "unbounded reach law. No selection rule, requirement, experimental gate or hypothesis-test "
        "denominator is changed by this diagnostic.", "",
        "![Local effective exchange across the navigation chart](exp3_local_exchange.png)", "",
        "The figure uses a signed logarithmic vertical scale away from zero. Colored circles are "
        "complete-pair point estimates; open circles indicate fewer complete pairs than planned. "
        "Diamonds are the finite-window stability / unbounded-reach proxy reference on all available spectral pairs. "
        "Vertical bars show all-planned nested bounds; arrows mark open or display-truncated bounds. "
        "Stars identify the registered front pairs. The gray strip is the idealized unbounded "
        "−1/γ range, not a compatibility band. Exact bounds and point availability are in the tables.", "",
    ]
    if metadata:
        lines += ["Run and source metadata are recorded alongside the tables; the source archives are unchanged.", ""]
    mean_finite = [r for r in contrasts if all(_finite(r.get('nested_exchange'+s)) for s in ('_lower', '_upper'))]
    median_finite = [r for r in contrasts if all(_finite(r.get('nested_median_exchange'+s)) for s in ('_lower', '_upper'))]
    median_negative = [r for r in contrasts if _number(r.get('nested_median_exchange_upper')) < 0]
    restricted_negative = [r for r in contrasts if _number(r.get('restricted_exchange_upper')) < 0]
    conclusions = ["## What the current data establish", "",
        f"The all-planned mean-exchange diagnostic has {len(mean_finite)} finite two-sided intervals "
        f"among {len(contrasts)} neighboring control pairs after censoring and evaluation-stream "
        "variation are propagated. Complete-pair point estimates alone therefore do not establish "
        "accurate uncensored mean exchange rates across this chart.", "",
        f"The separate typical-network median diagnostic has {len(median_negative)} pointwise intervals "
        f"entirely below zero, of which {len(median_finite)} have finite lower and upper bounds. "
        "These local comparisons support a reach–stability cost for a typical network on parts of "
        "the chart; they are not a simultaneous significance claim or a replacement for the mean-rate analysis.", ""]
    for r in median_finite:
        conclusions.append(f"- {r['first_control']} → {r['second_control']}: typical local exchange "
            f"{_fmt(r.get('median_per_seed_exchange'))} {_interval(r, 'nested_median_exchange')}, "
            f"against the matched idealized proxy reference {_fmt(r.get('median_model_reference'))}.")
    conclusions += ["",
        "At the resolved typical-network comparisons, the measured rates can be compared numerically "
        "with the idealized reference, using the same local stability coordinate. A difference "
        "describes the experimental probe's reach response; it does not identify a new universal γ "
        "or establish a failure of the finite-window Fisher formula.", "",
        f"The grid-restricted supplementary coordinate has {len(restricted_negative)} pointwise intervals "
        "below zero. It concerns reach inside the measured lag range: caps or open uncensored bounds "
        "must not be interpreted as evidence of a physical reach plateau. Independent validation "
        "will determine whether these development-local effects reproduce.", ""]
    insertion = lines.index("## What is measured and what is predicted")
    lines[insertion:insertion] = conclusions
    return lines


def plot(result, output_dir):
    """Plot local estimates, full nested bounds and pair-specific references."""
    from rstlib.analysis import plotting
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    plt = plotting.plt
    controls = {r["control_id"]: r for r in result.get("controls", [])}
    contrasts = result.get("contrasts", [])
    if not controls or not contrasts:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 6.3), sharey=True)
    palette = ["#3569a8", "#d28523", "#358064", "#96549e", "#b75046", "#5c8e93", "#7a7651"]
    displayed = [_number(r.get(k)) for r in contrasts for k in ("point_exchange", "allpairs_model_reference")
                 if _finite(r.get(k))]
    ylow = -min(100., max(1.1, 1.2*abs(min([0.]+displayed))))
    yhigh = min(100., max(.6, 1.2*max([0.]+displayed)))
    path_legends = []
    for ax, direction, title in zip(axes, ("diffusion", "drift"),
            ("(a) Local diffusion changes", "(b) Local drift changes")):
        rows = [r for r in contrasts if r.get("path_axis") == direction]
        fixed_values = sorted({_number(r.get("fixed_control_value")) for r in rows})
        colors = {v: palette[j % len(palette)] for j, v in enumerate(fixed_values)}
        ax.set_yscale("symlog", linthresh=.5, linscale=1.)
        ax.axhspan(-.5, -1/3, color="0.85", alpha=.65, zorder=0)
        ax.axhline(0, color="0.55", lw=.7)
        ax.set_ylim(ylow, yhigh)
        for row in rows:
            left, right = controls.get(row["first_control"], {}), controls.get(row["second_control"], {})
            betas = [_number(r.get("mean_beta")) for r in (left, right)]
            if not all(math.isfinite(x) and x > 0 for x in betas):
                continue
            x = math.sqrt(betas[0]*betas[1])
            color = colors[_number(row["fixed_control_value"])]
            lower, upper = (_number(row.get("nested_exchange"+suffix)) for suffix in ("_lower", "_upper"))
            if not math.isnan(lower) and not math.isnan(upper):
                lo, hi = max(lower, ylow), min(upper, yhigh)
                if lo <= hi:
                    ax.vlines(x, lo, hi, color=color, alpha=.45, linewidth=1., zorder=1)
                    for value, clipped, marker in ((lower, lo, "v"), (upper, hi, "^")):
                        if math.isinf(value) or value < ylow or value > yhigh:
                            ax.scatter([x], [clipped], marker=marker, s=22, color=color, clip_on=False, zorder=2)
                        else:
                            ax.plot([x-.0016, x+.0016], [value, value], color=color, lw=1., alpha=.7)
            point = _number(row.get("point_exchange"))
            if math.isfinite(point):
                ypos = min(max(point, ylow), yhigh)
                partial = row.get("n_complete_pairs", 0) < row.get("n_planned", 0)
                marker = "o" if ylow <= point <= yhigh else ("v" if point < ylow else "^")
                ax.scatter([x], [ypos], marker=marker, s=36, edgecolor=color,
                           facecolor="white" if partial else color, linewidth=1.3, zorder=4)
                if row.get("front_pair"):
                    ax.scatter([x], [ypos], marker="*", s=150, facecolor="none", edgecolor="black", linewidth=.9, zorder=5)
            reference = _number(row.get("allpairs_model_reference"))
            if math.isfinite(reference):
                ax.scatter([x], [min(max(reference, ylow), yhigh)], marker="D", s=22,
                           facecolor="white", edgecolor=color, linewidth=1., zorder=3)
        symbol = r"\kappa_{\rm act}" if direction == "diffusion" else r"\eta_G"
        handles = [Line2D([], [], color=colors[v], lw=2, label=rf"${symbol}={v:.4g}$") for v in fixed_values]
        path_legends.append(ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, -.22),
                                      ncol=2 if len(handles)>3 else 3, frameon=False, fontsize=9))
        ax.set_title(title, fontsize=12)
        ax.set_xlabel(r"geometric midpoint of $\widehat\beta_T$", fontsize=11)
        ax.tick_params(labelsize=10)
        ax.grid(axis="y", color="0.9", linewidth=.5)
    axes[0].set_ylabel(r"local exchange $\widehat{\mathcal{E}}_{ab}$", fontsize=12)
    shared = [
        Line2D([], [], marker="o", ls="", color="0.2", label="complete-pair point"),
        Line2D([], [], marker="o", ls="", color="0.2", markerfacecolor="white", label="point from fewer planned pairs"),
        Line2D([], [], marker="D", ls="", color="0.2", markerfacecolor="white", label="finite-window proxy reference"),
        Line2D([], [], marker="*", ls="", color="0.2", markerfacecolor="none", markersize=10, label="registered front pair"),
        Line2D([], [], marker="|", ls="-", color="0.4", label="all-planned nested bounds"),
        Patch(facecolor="0.85", edgecolor="none", label=r"unbounded $-1/\gamma$ reference"),
    ]
    fig.legend(handles=shared, loc="upper center", bbox_to_anchor=(.5, 1.01), ncol=3, frameon=False, fontsize=9)
    fig.text(.5, .015, "Arrows: open or display-truncated bounds. Signed-log scale outside ±0.5. Full values in the report.",
             ha="center", fontsize=9)
    fig.subplots_adjust(top=.80, bottom=.31, left=.08, right=.985, wspace=.11)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir/"exp3_local_exchange.png"
    fig.savefig(path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    return path
