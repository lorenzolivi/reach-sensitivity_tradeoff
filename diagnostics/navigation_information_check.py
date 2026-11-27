"""Read-only information-model quality checks on the navigation chart.

The independent observable is the variance of log time scales. Its equality
with Fisher information is a property of the canonical tilt family, not an
assumption about arbitrary empirical spectra. Adjacent-control comparisons
use exact finite-window information secants, never an imposed exponent of 2.
"""
from __future__ import annotations

from collections import defaultdict
import math
from pathlib import Path

import numpy as np


def _number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def _finite(value):
    return math.isfinite(_number(value))


def _true(value):
    return value is True or str(value).lower() in {"true", "1"}


def _clean(value):
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_clean(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def _valid(row):
    return row is not None and _true(row.get("resolved")) and all(
        _finite(row.get(k)) and float(row[k]) > 0 for k in ("beta", "variance", "information"))


def _interval(values):
    finite = np.asarray(values, float)
    finite = finite[np.isfinite(finite)]
    return tuple(float(v) for v in np.percentile(finite, [2.5, 97.5])) if len(finite) >= 2 else (math.nan, math.nan)


def _summarize_controls(members, supplied, planned_seeds, replicates, rng):
    """Keep supplied control intervals, otherwise bootstrap their seed means."""
    result = []
    for cid in sorted(set(members) | set(supplied)):
        rows, group = members.get(cid, {}), supplied.get(cid, {})
        first = next(iter(rows.values()), group)
        good = [row for _, row in sorted(rows.items()) if _valid(row)]
        item = dict(control_id=cid, kappa=_number(first.get("kappa")), eta=_number(first.get("eta")),
                    n_planned=max(len(planned_seeds), int(_number(group.get("n_planned"))) if _finite(group.get("n_planned")) else 0),
                    n_present=len(rows), n_resolved=sum(_true(r.get("resolved")) for r in rows.values()),
                    n_usable=len(good), planned_seed_ids=list(planned_seeds),
                    usable_seed_ids=[int(r["seed"]) for r in good],
                    family_adequate=(_true(group["family_adequate"]) if group.get("family_adequate") not in (None, "") else None),
                    flagged_fraction=float(np.mean([_true(r.get("flagged")) for r in good])) if good else math.nan)
        columns = ("beta", "ratio", "variance", "information", "ks", "local_gamma_c")
        matrix = np.array([[float(r["variance"])/float(r["information"]) if k == "ratio" else _number(r.get(k))
                            for k in columns] for r in good], float).reshape((-1, len(columns)))
        picks = rng.integers(0, len(good), size=(replicates, len(good))) if len(good) >= 2 else None
        for j, column in enumerate(columns):
            values = matrix[:, j]
            values_finite = values[np.isfinite(values)]
            estimate = float(np.mean(values_finite)) if len(values_finite) else math.nan
            draws = np.mean(values[picks], axis=1) if picks is not None and np.isfinite(values).all() else []
            lower, upper = _interval(draws)
            name = "mean_"+column
            for suffix, value in (("", estimate), ("_lower", lower), ("_upper", upper)):
                item[name+suffix] = _number(group[name+suffix]) if _finite(group.get(name+suffix)) else value
        for suffix in ("", "_lower", "_upper"):
            item["relative_variance_error_percent"+suffix] = 100*(item["mean_ratio"+suffix]-1)
        result.append(item)
    return sorted(result, key=lambda r: (r["kappa"], r["eta"], r["control_id"]))


def analyze(rows, groups=None, *, replicates=2000, seed=901109):
    """Compare all primary navigation controls without an adequacy filter.

    Inputs are canonical_networks/canonical_groups dictionaries, in memory or
    from their CSVs. Outputs are JSON-serializable controls, adjacent contrasts
    and every planned per-seed pair. This function performs no file writes.
    """
    if isinstance(replicates, bool) or int(replicates) != replicates or replicates < 2:
        raise ValueError("replicates must be an integer of at least two")
    replicates = int(replicates)
    members = defaultdict(dict)
    for row in rows:
        if row.get("experiment") != "navigation" or row.get("kind") != "frozen":
            continue
        cid, sid = row["control_id"], int(row["seed"])
        if sid in members[cid]:
            raise ValueError(f"duplicate navigation control/seed: {cid}/{sid}")
        members[cid][sid] = row
    supplied = {g["control_id"]: g for g in groups or []
                if g.get("experiment") == "navigation" and g.get("kind") == "frozen"}
    planned_seeds = sorted({sid for values in members.values() for sid in values})
    controls = _summarize_controls(members, supplied, planned_seeds, replicates, np.random.default_rng(seed))
    by_kappa = defaultdict(list)
    for control in controls:
        by_kappa[control["kappa"]].append(control)
    rng = np.random.default_rng(seed+1)
    contrasts, paired = [], []
    for kappa, path in sorted(by_kappa.items()):
        for first, second in zip(path, path[1:]):
            cid0, cid1 = first["control_id"], second["control_id"]
            matrix, usable, midpoint = [], [], []
            for sid in planned_seeds:
                a, b = members.get(cid0, {}).get(sid), members.get(cid1, {}).get(sid)
                valid = _valid(a) and _valid(b)
                item = dict(kappa=kappa, first_control=cid0, second_control=cid1, seed=sid,
                            planned=True, first_present=a is not None, second_present=b is not None,
                            usable=valid, status="usable" if valid else "missing_network" if a is None or b is None else "unresolved_or_invalid_spectrum")
                for label, row in (("first", a), ("second", b)):
                    for name in ("beta", "variance", "information"):
                        item[label+"_"+name] = _number(row.get(name)) if row is not None else math.nan
                deltas = [math.log(float(b[k]))-math.log(float(a[k])) for k in ("beta", "variance", "information")] if valid else [math.nan]*3
                item.update(dict(zip(("delta_log_beta", "delta_log_variance", "delta_log_information"), deltas)))
                paired.append(item)
                if valid:
                    matrix.append(deltas)
                    usable.append(sid)
                    midpoint.append(.5*(math.log(float(a["beta"]))+math.log(float(b["beta"]))))
            values = np.asarray(matrix, float).reshape((-1, 3))
            mean = np.mean(values, axis=0) if len(values) else np.full(3, math.nan)
            draws = np.mean(values[rng.integers(0, len(values), (replicates, len(values)))], axis=1) if len(values) >= 2 else np.empty((0, 3))
            with np.errstate(divide="ignore", invalid="ignore"):
                gv, gi = -mean[1:]/mean[0]
                boot_v, boot_i = (-draws[:, 1:]/draws[:, 0, None]).T
            boot_v = np.where(np.isfinite(boot_v), boot_v, np.nan)
            boot_i = np.where(np.isfinite(boot_i), boot_i, np.nan)
            gv, gi = (float(x) if np.isfinite(x) else math.nan for x in (gv, gi))
            item = dict(kappa=kappa, first_control=cid0, second_control=cid1, first_eta=first["eta"], second_eta=second["eta"],
                        n_planned=max(first["n_planned"], second["n_planned"]), n_usable=len(usable), planned_seed_ids=list(planned_seeds),
                        usable_seed_ids=usable, beta_midpoint=math.exp(float(np.mean(midpoint))) if midpoint else math.nan,
                        first_family_adequate=first["family_adequate"], second_family_adequate=second["family_adequate"])
            statistics = (("gamma_variance_secant", gv, boot_v), ("gamma_information_secant", gi, boot_i),
                          ("elasticity_difference", gv-gi, boot_v-boot_i), ("delta_log_beta", mean[0], draws[:, 0]))
            for name, point, samples in statistics:
                lower, upper = _interval(samples)
                item.update({name: point, name+"_lower": lower, name+"_upper": upper,
                             name+"_undefined_replicates": int(np.count_nonzero(~np.isfinite(samples)))})
            item["denominator_interval_contains_zero"] = (bool(item["delta_log_beta_lower"] <= 0 <= item["delta_log_beta_upper"])
                if _finite(item["delta_log_beta_lower"]) and _finite(item["delta_log_beta_upper"]) else None)
            joint = np.column_stack((boot_v, boot_i, boot_v-boot_i))
            joint = joint[np.isfinite(joint).all(axis=1)]
            item["joint_bootstrap_covariance"] = np.cov(joint, rowvar=False).tolist() if len(joint) >= 2 else None
            item["joint_finite_replicates"] = len(joint)
            contrasts.append(item)
    return _clean(dict(controls=controls, adjacent_contrasts=contrasts, paired_components=paired,
        metadata=dict(experiment="navigation", kind="frozen", control_count=len(controls), contrast_count=len(contrasts),
            planned_seed_ids=planned_seeds, replicates=replicates, seed=int(seed),
            control_scope="all navigation controls; no family-adequacy or front-membership filter",
            observation="empirical variance of log time scales, not an independently estimated Fisher matrix",
            expected="exact finite-window fitted-information secant on each identical control/seed pair",
            statistic="gamma_V=-mean Delta log V/mean Delta log beta; gamma_I=-mean Delta log I_c/mean Delta log beta",
            uncertainty="pointwise 95% whole-seed paired bootstrap; same draws for model, variance and difference; no simultaneous multiplicity correction",
            missingness="every available planned seed ID retained; supplied planned counts preserved; unknown rows do not receive fabricated measurements",
            interpretation="descriptive quality check, no scientific gates, fitting or tuning")))


def _fmt(value, digits=2):
    return f"{float(value):.{digits}f}" if _finite(value) else "—"


def _ci(row, field):
    return f"{_fmt(row[field])} [{_fmt(row[field+'_lower'])}, {_fmt(row[field+'_upper'])}]"


def report_lines(result):
    """A self-contained report block; uncertainty is pointwise, not global."""
    controls, contrasts = result["controls"], result["adjacent_contrasts"]
    errors = [c["relative_variance_error_percent"] for c in controls if _finite(c["relative_variance_error_percent"])]
    lines = ["## Navigation information-model quality across the full chart", "",
        f"This check uses all {len(controls)} primary navigation controls and {len(contrasts)} adjacent diffusion contrasts along fixed-drift paths, "
        "including the added fiber control. No control is removed by family adequacy or front membership. "
        "The independent observable is the empirical variance V of log time scales. Within the canonical tilt family V equals I_c; "
        "outside that family it is a variance proxy, not an independent Fisher-information estimate. "
        "The expected scaling for each pair is the exact secant of finite-window I_c at that pair's fitted order parameters, "
        "not the unbounded exponent 2 or a local derivative substituted across a finite interval.", "",
        "For the same paired seeds, gamma_V=-mean Delta log V/mean Delta log beta and "
        "gamma_I=-mean Delta log I_c/mean Delta log beta. The table reports their paired difference. "
        "Positive differences mean that the empirical spread changes more steeply than the fitted-family information. "
        "Intervals are pointwise 95% whole-seed bootstraps using the same resamples for both elasticities; "
        "they are not simultaneous confidence statements over the chart. A denominator interval containing zero identifies an unstable ratio, not a new qualification gate.", ""]
    if errors:
        lines += [f"Across the controls, mean relative variance error 100(mean(V/I_c)-1) ranges from {_fmt(min(errors), 1)}% to {_fmt(max(errors), 1)}%. "
                  "The existing CCDFs address spectral shape; this additional figure checks variance magnitude and adjacent-control scaling without duplicating them.", ""]
    lines += ["| fixed drift | diffusion contrast | paired/planned | fitted-information secant gamma_I [CI] | empirical-variance secant gamma_V [CI] | gamma_V − gamma_I [CI] | denominator CI includes zero |",
              "|---|---|---|---|---|---|---|"]
    for r in contrasts:
        zero = "unknown" if r["denominator_interval_contains_zero"] is None else "yes" if r["denominator_interval_contains_zero"] else "no"
        lines.append(f"| {r['kappa']:g} | {r['first_control']} → {r['second_control']} | {r['n_usable']}/{r['n_planned']} | "
                     f"{_ci(r, 'gamma_information_secant')} | {_ci(r, 'gamma_variance_secant')} | {_ci(r, 'elasticity_difference')} | {zero} |")
    lines += ["", "Control-level tables retain beta, the local model elasticity, KS distances, existing adequacy annotations, "
              "and relative variance errors with seed intervals. No fitted gamma, automatic compatibility verdict, "
              "or change to experimental selection follows from this check.", ""]
    return lines


def plot(result, output_dir):
    """Write one compact two-panel figure; callers own the output directory."""
    from rstlib.analysis import plotting
    from matplotlib.lines import Line2D

    plt = plotting.plt
    controls, contrasts = result["controls"], result["adjacent_contrasts"]
    if not controls:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 4.5))
    kappas = sorted({r["kappa"] for r in controls})
    palette = ["#3569a8", "#d28523", "#358064"]
    colors = {k: palette[i % len(palette)] for i, k in enumerate(kappas)}

    def error(row, field):
        value, lower, upper = (row.get(field+s) for s in ("", "_lower", "_upper"))
        return np.array([[max(0., value-lower)], [max(0., upper-value)]]) if all(_finite(x) for x in (value, lower, upper)) else None

    for r in controls:
        if not (_finite(r["mean_beta"]) and _finite(r["mean_ratio"])):
            continue
        axes[0].errorbar(r["mean_beta"], r["mean_ratio"], xerr=error(r, "mean_beta"), yerr=error(r, "mean_ratio"),
            fmt="o", color=colors[r["kappa"]], ms=4.5, capsize=2, elinewidth=.8,
            markerfacecolor="white" if r["family_adequate"] is False else colors[r["kappa"]], zorder=3)
    axes[0].axhline(1, color="0.25", ls="--", lw=1)
    axes[0].set(xlabel=r"order parameter $\widehat\beta_T$", ylabel=r"variance ratio $\widehat{V}/\mathcal{I}_c$",
                title="(a) Variance magnitude")
    finite_values = []
    for r in contrasts:
        x, y = r["gamma_information_secant"], r["gamma_variance_secant"]
        if not (_finite(x) and _finite(y)):
            continue
        axes[1].errorbar(x, y, xerr=error(r, "gamma_information_secant"), yerr=error(r, "gamma_variance_secant"),
            fmt="o", color=colors[r["kappa"]], ms=4.5, capsize=2, elinewidth=.8,
            markerfacecolor="white" if r["first_family_adequate"] is False or r["second_family_adequate"] is False else colors[r["kappa"]], zorder=3)
        finite_values.extend(float(r[f+s]) for f in ("gamma_information_secant", "gamma_variance_secant")
                             for s in ("", "_lower", "_upper") if _finite(r.get(f+s)))
    if finite_values:
        low, high = min(0., min(finite_values)), max(finite_values)
        pad = max(.1, .07*(high-low))
        axes[1].plot([low-pad, high+pad], [low-pad, high+pad], "--", color="0.25", lw=1)
        axes[1].set(xlim=(low-pad, high+pad), ylim=(low-pad, high+pad))
    axes[1].set(xlabel=r"model secant $\gamma_{c,\mathrm{sec}}$",
                ylabel=r"empirical variance secant $\gamma_{V,\mathrm{sec}}$",
                title="(b) Adjacent diffusion contrasts")
    for ax in axes:
        ax.tick_params(labelsize=11)
        ax.xaxis.label.set_size(12)
        ax.yaxis.label.set_size(12)
        ax.title.set_size(12)
    handles = [Line2D([], [], marker="o", ls="", color=colors[k], label=rf"$\kappa_{{\rm act}}={k:g}$") for k in kappas]
    handles.append(Line2D([], [], ls="--", color="0.25", label="canonical-family equality"))
    handles.append(Line2D([], [], marker="o", ls="", color="0.3", markerfacecolor="white", label="family-fit flag"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, 1.03), ncol=3, fontsize=10.5, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .88))
    path = Path(output_dir)/"exp3_information_quality.png"
    fig.savefig(path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    return path
