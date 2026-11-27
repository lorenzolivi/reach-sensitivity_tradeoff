"""Artifact-only views of a measured, finite-grid navigation front.

Certified prefix lengths are deliberately not interpolated into exact horizons.
The displayed front orders conservative coordinates, not unknown population
means. Its uncertainty intervals are pointwise and do not certify a whole front.
"""
from __future__ import annotations

import math
import numpy as np


def _finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def prefix_bounds(summary):
    """Supported prefix and first ruled-out lag; open bounds stay open."""
    prefix = summary.get("reach_prefix")
    if prefix is None:
        bounds = summary["metrics"]["reach"]["new_seed_prediction_interval"]
        return dict(lower=math.exp(bounds[0]) if _finite(bounds[0]) else None,
                    upper=math.exp(bounds[1]) if _finite(bounds[1]) else None,
                    endpoint="legacy descriptive horizon", grid=None)
    threshold = prefix.get("threshold", .5)
    lower, upper, uninterrupted = None, None, True
    for point in prefix["scores"]:
        lo, hi = point["new_seed_prediction_interval"]
        if uninterrupted and _finite(lo) and lo >= threshold:
            lower = point["tau"]
        else:
            uninterrupted = False
        if upper is None and _finite(hi) and hi < threshold:
            upper = point["tau"]
    return dict(lower=lower, upper=upper,
                endpoint="supported measured prefix at the un-slacked score threshold",
                grid=[row["tau"] for row in prefix["scores"]])


def summarize_front(development, candidates, frozen=None, evaluation=None):
    chart = {c["candidate_id"]: c for c in candidates}
    rows = []
    for summary in development["candidates"]:
        key = summary["candidate_id"]
        metrics, gain = summary["metrics"], summary["gain"]
        stability = metrics["stability"]
        reach = prefix_bounds(summary)
        rows.append(dict(candidate_id=key, qualified=summary["admissible"],
            physical_chart_interior=chart[key].get("interior"),
            kappa_act=chart[key]["kappa_act"], eta_G=chart[key]["eta_G"],
            n_planned=summary["n_planned"],
            n_origin_resolved=summary.get("origin_resolution", {}).get("n_resolved"),
            beta_mean_interval=metrics["beta"]["mean_interval"],
            beta_prediction_interval=metrics["beta"]["new_seed_prediction_interval"],
            reach=reach, stability_mean_interval=stability["mean_interval"],
            stability_mean_confidence_interval=stability["mean_confidence_interval"],
            stability_prediction_interval=stability["new_seed_prediction_interval"],
            bank_gain=gain.get("norm_of_mean_vector"),
            bank_gain_confidence_interval=gain.get("mean_vector_norm_confidence_interval"),
            conservative_coordinate=[reach["lower"], stability["new_seed_prediction_interval"][0]]))
    known = [r for r in rows if r["qualified"] is True
             and all(_finite(v) for v in r["conservative_coordinate"])]
    for row in rows:
        point = row["conservative_coordinate"]
        row["conservative_coordinate_dominated_by"] = []
        if row in known:
            row["conservative_coordinate_dominated_by"] = [other["candidate_id"] for other in known
                if other is not row
                and all(a >= b for a, b in zip(other["conservative_coordinate"], point))
                and any(a > b for a, b in zip(other["conservative_coordinate"], point))]
        row["on_conservative_coordinate_front"] = bool(row in known and not row["conservative_coordinate_dominated_by"])
    return dict(rows=rows,
        conservative_front_candidate_ids=[r["candidate_id"] for r in rows if r["on_conservative_coordinate_front"]],
        uncertainty_scope="Pointwise empirical new-seed prediction bounds conditional on resolved origins; not simultaneous confidence for a population Pareto front.",
        front_scope="Nondominance of supported measured prefix and lower predicted stability among qualified chart controls. Equal supported prefixes do not establish equal latent horizons; no interpolated reach is used for selection.",
        physical_interior_scope="An interior operating regime can be realized on a physical control-grid boundary.",
        selections=(frozen or {}).get("selections", []),
        first_stage_navigation=(frozen or {}).get("first_stage_navigation"),
        fiber_protocol=(frozen or {}).get("fiber_protocol"),
        prediction_coverage=(frozen or {}).get("development_prediction_coverage"),
        fiber_validation=(evaluation or {}).get("fiber_validation"))


def front_figure(report, path, dpi):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    cmap = plt.get_cmap("viridis")
    markers = {}
    for choice in report["selections"]:
        for name, marker in (("anchor_candidate_id", "s"), ("reach_first_candidate_id", "D"),
                             ("selected_candidate_id", "*")):
            key = choice.get(name)
            if key is not None:
                markers.setdefault(key, set()).add((marker, name))
    front = []
    skipped = 0
    for row in report["rows"]:
        beta = row["beta_mean_interval"]
        beta = float(np.mean(beta)) if all(_finite(x) for x in beta) else None
        color = cmap(np.clip(beta, 0, 1)) if beta is not None else "#999999"
        reach, stability = row["conservative_coordinate"]
        lo, hi = row["stability_prediction_interval"]
        if _finite(reach) and _finite(stability):
            if _finite(hi):
                axes[0].plot([reach, reach], [stability, hi], color=color, alpha=.35, lw=1)
            axes[0].scatter(reach, stability, c=[color], s=38,
                marker="o" if row["qualified"] is True else "x", alpha=.8)
            if row["on_conservative_coordinate_front"]:
                front.append((reach, stability))
            for marker, _ in sorted(markers.get(row["candidate_id"], set())):
                axes[0].scatter(reach, stability, s=110 if marker == "*" else 85,
                    facecolors="none", edgecolors="black", marker=marker, linewidths=1.)
        else:
            skipped += 1
        gain, bounds = row["bank_gain"], row["bank_gain_confidence_interval"] or [None, None]
        if beta is not None and _finite(gain):
            axes[1].scatter(beta, gain, c=[color], s=38,
                            marker="o" if row["qualified"] is True else "x")
            if all(_finite(x) for x in bounds):
                axes[1].plot([beta, beta], bounds, color=color, alpha=.5)
            for marker, _ in sorted(markers.get(row["candidate_id"], set())):
                axes[1].scatter(beta, gain, s=110 if marker == "*" else 85,
                    facecolors="none", edgecolors="black", marker=marker, linewidths=1.)
    if front:
        x, y = zip(*sorted(front))
        axes[0].plot(x, y, color="#444444", ls="--", lw=1, label="Front of conservative coordinates")
        axes[0].legend(frameon=False, fontsize=8)
    axes[0].set(xscale="log", xlabel="Supported measured prefix (steps)",
        ylabel=r"Lower predicted stability $1/\mathcal{I}_c$", title="Finite-grid capability and stability")
    axes[1].set(xlabel="Training-condition fitted β", ylabel="Norm of the bank mean response",
                title="Physical realizations and steerability")
    note = ("○ Qualified; × unqualified. Bars: prediction bounds (left), bank-mean confidence bounds (right). "
            "Equal prefix lengths are resolution ties.")
    if markers:
        note += "\n□ Stability-first anchor; ◇ reach-first comparison; ☆ final realization."
    if skipped:
        note += f"\n{skipped} controls have no resolved coordinate pair; all remain in the report."
    fig.text(.5, .01, note, ha="center", va="bottom", fontsize=8)
    fig.tight_layout(rect=(0, .12 if markers or skipped else .07, 1, 1))
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def fiber_table(frozen, evaluation=None):
    rows = []
    for choice in frozen.get("selections", []):
        fiber = choice.get("fiber")
        if not fiber:
            continue
        for comparison in fiber.get("comparisons", []):
            rows.append(dict(stage="development", requirement_id=choice["requirement_id"],
                anchor_candidate_id=fiber["anchor_candidate_id"],
                selected_candidate_id=fiber["selected_candidate_id"], **comparison))
    for comparison in (evaluation or {}).get("fiber_validation", {}).get("comparisons", []):
        row = dict(stage="validation", **comparison)
        categorical = comparison.get("categorical_secondary")
        if categorical is not None:
            counts = categorical["both_prefix_attainment"]
            row.update(categorical_requested_prefix=categorical["requested_prefix"],
                both_prefix_n_planned=counts["n_planned"],
                both_prefix_attained=counts["attained"],
                both_prefix_not_attained=counts["not_attained"],
                both_prefix_unresolved=counts["unresolved"],
                both_prefix_probability_lower=counts["empirical_probability_bounds"][0],
                both_prefix_probability_upper=counts["empirical_probability_bounds"][1],
                both_prefix_confidence_lower=counts["confidence_interval"][0],
                both_prefix_confidence_upper=counts["confidence_interval"][1],
                categorical_matched_beta_stability_and_response=categorical["matched_beta_stability_and_response"])
        rows.append(row)
    return rows


def fiber_validation_figure(frozen, evaluation, path, dpi):
    """Keep equivalence, retained objectives and response improvement separate."""
    import matplotlib.pyplot as plt
    rows = evaluation.get("fiber_validation", {}).get("comparisons", [])
    if not rows:
        return None
    cfg = frozen["config"]
    categorical_present=any(row.get("categorical_secondary") is not None for row in rows)
    columns=5 if categorical_present else 4
    fig,axes=plt.subplots(1,columns,figsize=(16 if categorical_present else 13, max(3.5,len(rows)*.8)),sharey=True)
    metrics=[("beta_difference","Paired β difference"),
             ("reach_difference","Paired prefix-score difference"),
             ("stability_relative_difference","Relative stability difference"),
             ("gain_difference","Difference in bank response norms")]
    for i,row in enumerate(rows):
        for ax,(key,label) in zip(axes,metrics):
            point=row[key]
            interval=point.get("confidence_interval",point.get("mean_confidence_interval"))
            mean=point.get("mean_difference")
            if mean is None:
                bounds=point.get("mean_interval",[None,None])
                mean=float(np.mean(bounds)) if all(_finite(x) for x in bounds) else None
            color="#336eaa" if row.get("prespecified_secondary") else "#888888"
            if mean is not None and all(_finite(x) for x in interval):
                ax.plot(interval,[i,i],color=color,lw=2)
                ax.scatter(mean,i,color=color,s=35)
            else:
                ax.text(.5,i,"unresolved",transform=ax.get_yaxis_transform(),ha="center",fontsize=8)
            ax.set_xlabel(label,fontsize=9)
            ax.axvline(0,color="#444444",lw=.8)
        if categorical_present:
            ax=axes[4]
            categorical=row.get("categorical_secondary")
            if categorical is None:
                ax.text(.5,i,"not declared",transform=ax.get_yaxis_transform(),ha="center",fontsize=8)
            else:
                counts=categorical["both_prefix_attainment"]
                lower,upper=counts["confidence_interval"]
                empirical=counts["empirical_probability_bounds"]
                if all(_finite(x) for x in (lower,upper,*empirical)):
                    ax.plot([lower,upper],[i,i],color="#336eaa",lw=2)
                    ax.scatter(empirical[0],i,color="#336eaa",s=35,zorder=4)
                    if counts["unresolved"]:
                        ax.plot(empirical,[i,i],color="#cf8d36",lw=5,alpha=.65)
                ax.text(.02,i+.23,
                    f"{counts['attained']}/{counts['n_planned']} attain; "
                    f"{counts['not_attained']} do not; {counts['unresolved']} unknown",
                    transform=ax.get_yaxis_transform(),ha="left",va="center",fontsize=7)
            ax.set(xlim=(-.03,1.03),xticks=[0,.5,1.])
            ax.set_xlabel("Both attain requested prefix",fontsize=9)
    margin=cfg["fiber_beta_equivalence_margin"]
    axes[0].axvspan(-margin,margin,color="#a2c1a3",alpha=.18)
    axes[1].axvline(-cfg["fiber_reach_loss_margin"],ls="--",color="#a45237",lw=1)
    axes[2].axvline(-cfg["fiber_stability_relative_loss_margin"],ls="--",color="#a45237",lw=1)
    axes[0].set(yticks=range(len(rows)),yticklabels=[f"{r['requirement_id']}{' *' if r.get('prespecified_secondary') else ''}\n{r['selected_candidate_id']} − {r['comparator_candidate_id']}" for r in rows])
    if categorical_present:
        axes[0].set_ylim(-.5,len(rows)-.5)
    fig.suptitle("Frozen approximate-fiber comparisons on fresh networks")
    note=("First four panels: paired whole-seed intervals conditional on jointly resolved planned pairs. * Prespecified secondary; other contrasts descriptive.\n"
        "Shading: β equivalence tolerance; dashed lines: allowed reach/stability loss. Preservation against the anchor is also reported in JSON.")
    if categorical_present:
        note+=("\nFinal panel: confidence intervals over all planned pairs; dot = observed attainment fraction; orange = unknown-outcome range. "
               "No new success threshold; the continuous-score test is retained.")
    fig.text(.5,.01,note,ha="center",fontsize=8)
    fig.tight_layout(rect=(0,.17 if categorical_present else .13,1,.93))
    fig.savefig(path,dpi=dpi,bbox_inches="tight",facecolor="white")
    plt.close(fig)
    return path
