"""Render the empirical Pareto front, physical sampling grid and adjacent exchange rates."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from rstlib.analysis import plotting
from rstlib.analysis.navigation_front_figure import _inverse_log, _number, _range, _sha
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, MultipleLocator


BOUNDARY = "#26724d"
MEASURED = "#225b88"
MODEL = "#9b5a23"
SEED = "#78838d"

# Label all six controls in the same order in the map, key, and exchange plot.
REGISTERED = {
    "k002_e000": "P1",
    "k002_e001": "P2",
    "k002_e002": "P3",
}
OFFSETS = {
    "k002_e000": (11, 5),
    "k002_e001": (5, -23),
    "k002_e002": (-12, -14),
    "k001_e000": (12, 14),
    "k001_e001": (14, 14),
    "k002_e003": (10, 20),
}


def _labels(report):
    boundary = report["boundary"]
    ordered = boundary + [r["control_id"] for r in report["controls"] if r["control_id"] not in boundary]
    return dict(zip(ordered, "ABCDEF", strict=True))


def _name(cid, labels):
    return labels[cid] + (f" ({REGISTERED[cid]})" if cid in REGISTERED else "")


def _sampled_grid(report):
    rows = report["sampled_controls"]
    measured = {r["control_id"]: (r["kappa"], r["eta"]) for r in report["controls"]}
    coords = [(r["kappa"], r["eta"]) for r in rows]
    if (len({r["control_id"] for r in rows}) != len(rows) or len(set(coords)) != len(rows)
            or not all(math.isfinite(v) and v > 0 for pair in coords for v in pair)
            or any(type(r["remeasured"]) is not bool for r in rows)):
        raise ValueError("invalid or duplicate sampled control")
    subset = {r["control_id"]: point for r, point in zip(rows, coords) if r["remeasured"]}
    if subset != measured:
        raise ValueError("sampled grid and remeasured controls disagree")
    return rows


def _plot_grid(ax, rows, labels):
    """Index physical settings individually so the added fiber has its own row."""
    kappas = sorted({r["kappa"] for r in rows})
    etas = sorted({r["eta"] for r in rows})
    for measured in (False, True):
        group = [r for r in rows if r["remeasured"] == measured]
        xs = [kappas.index(r["kappa"]) for r in group]
        ys = [etas.index(r["eta"]) for r in group]
        if measured:
            ax.scatter(xs, ys, s=30, marker="o", color=BOUNDARY, zorder=3)
            for x, y, r in zip(xs, ys, group):
                ax.annotate(labels[r["control_id"]], (x, y), xytext=(6, 0),
                            textcoords="offset points", ha="left", va="center",
                            color=BOUNDARY, fontsize=10.5)
        else:
            ax.scatter(xs, ys, s=29, marker="s", edgecolors=SEED,
                       facecolors="white", linewidths=.95, zorder=3)
    rounded = lambda values: [f"{v:.5f}".rstrip("0").rstrip(".") for v in values]
    ax.set_xticks(range(len(kappas)), rounded(kappas))
    ax.set_yticks(range(len(etas)), rounded(etas))
    ax.set(xlim=(-.35, len(kappas)-.58), ylim=(-.52, len(etas)-.48),
           xlabel=r"Drift $\kappa_{\rm act}$", ylabel=r"Diffusion $\eta_G$")
    ax.grid(color=".90", linewidth=.55)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=10)
    plotting.style_axes(ax)
    n = len(labels)
    letters = sorted(labels.values())
    control_label = f"Controls {letters[0]}–{letters[-1]}" if n > 1 else f"Control {letters[0]}"
    return [
        Line2D([], [], marker="o", ls="", mfc=BOUNDARY, mec=BOUNDARY, ms=4.5,
               label=f"{control_label} ({n})"),
        Line2D([], [], marker="s", ls="", mfc="white", mec=SEED, ms=4.5,
               label=f"Other sampled controls ({len(rows)-n})"),
    ]


def _bounds(row, prefix, *, transform=False):
    values = [_number(row.get(prefix + "_" + end)) for end in ("lower", "upper")]
    # Preserve the open lower end in log coordinates instead of plotting exp(-inf)
    # as though zero were a measured finite endpoint.
    return tuple(_inverse_log(v) if transform and math.isfinite(v) else v for v in values)


def _anchor(point, bounds):
    return next((v for v in (point, *bounds) if math.isfinite(v)), math.nan)


def _interval(ax, bounds, at, *, horizontal, color, width=1, cap=5.5,
              step=0, limits=None):
    """Draw capped finite ends and outward arrows at open ends, without a point."""
    lo, hi = bounds
    if any(math.isnan(v) for v in (lo, hi, at)):
        return
    if limits is None and not any(map(math.isfinite, bounds)):
        limits = ax.get_xlim() if horizontal else ax.get_ylim()
    left = lo if math.isfinite(lo) else (limits[0] if limits else hi - step)
    right = hi if math.isfinite(hi) else (limits[1] if limits else lo + step)
    def position(value):
        return (value, at) if horizontal else (at, value)
    if all(map(math.isfinite, bounds)):
        ax.plot(*zip(position(left), position(right)), linewidth=width, color=color)
    else:
        style = "<->" if math.isinf(lo) and math.isinf(hi) else "<-" if math.isinf(lo) else "->"
        ax.annotate("", xy=position(right), xytext=position(left), arrowprops=dict(
            arrowstyle=style, color=color, lw=width, shrinkA=0, shrinkB=0))
        ax.update_datalim([position(left), position(right)])
    finite_ends = [position(v) for v in bounds if math.isfinite(v)]
    if finite_ends:
        ax.plot(*zip(*finite_ends), "|" if horizontal else "_", color=color, ms=cap)


def _front(report):
    fig = plotting.plt.figure(figsize=(7.7, 4.4), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=[1.7, 1], height_ratios=[1,.19], wspace=.075)
    ax, context = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])
    ax.set_title("Empirical Pareto front", loc="left", fontsize=12)
    context.set_title("Sampled control settings", loc="left", fontsize=12)
    controls = {row["control_id"]: row for row in report["controls"]}
    labels = _labels(report)
    points = report["network_points"]
    observed = [row for row in points if row["status"] == "point"]
    ax.scatter([_inverse_log(r["log_stability"]) for r in observed],
               [_inverse_log(r["log_reach"]) for r in observed],
               s=10, c=SEED, alpha=.34, linewidths=0, zorder=1)
    missing_networks = sum(not math.isfinite(_inverse_log(r["log_stability"])) for r in observed)
    for row in points:
        if row["status"] in ("point", "right_censored"):
            continue
        x = _inverse_log(row["log_stability"])
        lo, hi = _bounds(row, "log_reach", transform=True)
        if math.isfinite(x) and math.isfinite(lo) and math.isfinite(hi):
            ax.vlines(x, lo, hi, linewidth=1, color=SEED)
        elif math.isfinite(x) and lo == -math.inf and math.isfinite(hi):
            _interval(ax, (lo, hi), x, horizontal=False, color=SEED, step=.23)
        else:
            missing_networks += 1

    # Compare the six controls with the same extended instrument.
    positions = {cid: (_inverse_log(r["median_log_stability"]),
                       _inverse_log(r["median_log_reach"])) for cid, r in controls.items()}
    # Missing median coordinates are NaN, which breaks a guide at that vertex.
    boundary = [positions[cid] for cid in report["boundary"]]
    if len(boundary) > 1:
        ax.plot(*zip(*boundary), lw=2.8, color=BOUNDARY, zorder=2.2)
    missing_controls = []
    for cid, row in controls.items():
        x, y = positions[cid]
        xci, yci = (_bounds(row, "median_log_" + coord, transform=True)
                    for coord in ("stability", "reach"))
        xb, yb = (_bounds(row, "median_log_" + coord + "_point", transform=True)
                  for coord in ("stability", "reach"))
        xa, ya = _anchor(x, xb), _anchor(y, yb)
        if not all(map(math.isfinite, (xa, ya))):
            missing_controls.append(labels[cid])
            continue
        color = BOUNDARY if cid in report["boundary"] else MEASURED
        if all(map(math.isfinite, (x, y, *xci, *yci))) and xci[0] <= x <= xci[1] and yci[0] <= y <= yci[1]:
            ax.errorbar(x, y, xerr=[[x - xci[0]], [xci[1] - x]], yerr=[[y - yci[0]], [yci[1] - y]],
                        fmt="none", ecolor=color, elinewidth=.9, capsize=2.1, zorder=3)
        else:
            for ci, bounds, point, fixed, horizontal, step in (
                (xci, xb, x, ya, True, .025), (yci, yb, y, xa, False, .23)
            ):
                _interval(ax, ci, fixed, horizontal=horizontal, color=color, width=.75, step=step)
                if not math.isfinite(point):
                    _interval(ax, bounds, fixed, horizontal=horizontal, color=color, width=2, step=step)
        if all(map(math.isfinite, (x, y))):
            ax.plot(x, y, marker="o", ms=5.2, color=color, mfc="white", mew=1.1, zorder=4)
        dx, dy = OFFSETS[cid]
        ax.annotate(_name(cid, labels), (xa, ya), (dx, dy), textcoords="offset points",
                    va="bottom" if dy > 0 else "top", ha="left" if dx > 0 else "right",
                    fontsize=10.5, color=color,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=.88, pad=.4),
                    arrowprops=dict(arrowstyle="-", lw=.62, color=color, shrinkA=1, shrinkB=4.4),
                    zorder=5)
    notes = []
    if missing_networks:
        notes.append(f"Networks without plottable coordinates: {missing_networks}")
    if missing_controls:
        notes.append("Controls without plottable coordinates: " + ", ".join(missing_controls))
    if notes:
        ax.text(.02, .02, "\n".join(notes), transform=ax.transAxes, fontsize=8,
                ha="left", va="bottom", bbox=dict(facecolor="white", edgecolor="none"))
    ax.margins(x=.09, y=.065)
    ax.xaxis.set_major_locator(MultipleLocator(.1))
    ax.yaxis.set_major_locator(MultipleLocator(1))
    ax.set_xlabel(r"Fisher stability $\widehat{\mathcal{S}}_{\mathrm{F},c}$")
    ax.set_ylabel(r"Logarithmic reach $\widehat{\mathcal{R}}_N=\log\widehat{\mathcal{H}}_N$")
    handles = [
        Line2D([], [], marker="o", linestyle="-", color=BOUNDARY, markerfacecolor="white",
               markersize=4.5, label="Pareto front (medians, 95% intervals)"),
        Line2D([], [], marker="o", linestyle="", markerfacecolor=SEED, markeredgecolor="none",
               alpha=.55, markersize=3.5, label="Individual networks")]
    if any(cid not in report["boundary"] for cid in positions):
        handles.append(Line2D([], [], marker="o", ls="", color=MEASURED, mfc="white",
                              ms=4.5, label="Other controls"))
    context_handles = _plot_grid(context, report["sampled_controls"], labels)
    for col, entries in enumerate((handles, context_handles)):
        legend = fig.add_subplot(grid[1, col])
        legend.set_axis_off()
        legend.legend(handles=entries, loc="upper left", borderaxespad=0, frameon=False,
                      fontsize=9.6, handlelength=1.65, labelspacing=.25)
    ax.grid(color=".92", linewidth=.55)
    ax.set_axisbelow(True)
    plotting.style_axes(ax)
    return fig


def _exchange(report):
    rows = report["front_contrasts"]
    labels = _labels(report)
    fig, ax = plotting.plt.subplots(figsize=(6.3, 3.4), layout="constrained")
    y_values = range(len(rows))
    colors = {"median_per_seed_exchange": MEASURED, "median_model_reference": MODEL}
    fields = ("median_per_seed_exchange", "median_mean_curve_point_lower", "median_mean_curve_point_upper",
              "nested_median_exchange_lower", "nested_median_exchange_upper", "median_model_reference",
              "median_model_reference_lower", "median_model_reference_upper")
    plotted_values = [0.] + [_number(row.get(k)) for row in rows for k in fields]
    limits = (_range(plotted_values, fraction=.045)
              if any(math.isfinite(v) and v != 0 for v in plotted_values) else (-1, 1))
    measured_bounds = False
    for row, y in zip(rows, y_values, strict=True):
        for key, prefix, offset, marker in (
            ("median_per_seed_exchange", "nested_median_exchange", -.12, "o"),
            ("median_model_reference", "median_model_reference", .12, "D"),
        ):
            point, lo, hi = (_number(row[field]) for field in (key, prefix+"_lower", prefix+"_upper"))
            color = colors[key]
            if row.get("n_valid_denominators") == 0 or (
                key == "median_per_seed_exchange" and row.get("n_unavailable") == row.get("n_planned", 24)
            ) or all(math.isnan(v) for v in (point, lo, hi)):
                ax.text(sum(limits)/2, y + offset, "unavailable", color=color,
                        ha="center", va="center", fontsize=8.5)
                continue
            _interval(ax, (lo, hi), y + offset, horizontal=True, color=color, width=1.55, limits=limits)
            if math.isfinite(point):
                ax.plot(point, y + offset, marker=marker, ms=5.6, color=color,
                        mfc=color if marker == "o" else "white", zorder=3)
            elif key == "median_per_seed_exchange":
                bounds = _bounds(row, "median_mean_curve_point")
                _interval(ax, bounds, y + offset, horizontal=True, color=color, width=3.5, cap=0, limits=limits)
                measured_bounds = True
    ax.axvline(0, color=".45", lw=.95, ls=(0, (3, 3)))
    ax.set_yticks(y_values, [f"{labels[r['first_control']]}  →  {labels[r['second_control']]}"
                             for r in rows])
    for y, row in zip(y_values, rows):
        lo, hi = _bounds(row, "nested_median_exchange")
        if math.isfinite(lo) and math.isfinite(hi) and lo <= 0 <= hi:
            ax.annotate("direction unresolved", (0, y - .12), (-6, 7),
                        textcoords="offset points", ha="right", va="bottom",
                        color=MEASURED, fontsize=9)
    ax.tick_params(axis="y", length=0, pad=7, labelsize=10.4)
    ax.set_ylim(max(.55, len(rows) - .45), -.65)
    if not rows:
        ax.text(.5, .5, "No identified adjacent controls", transform=ax.transAxes,
                ha="center", va="center")
    ax.set_xlim(*limits)
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.set_xlabel(r"Relative exchange rate  $\Delta\log\widehat{\mathcal{R}}_N"
                  r"\,/\,\Delta\log\widehat{\mathcal{S}}_{\mathrm{F},c}$")
    ax.grid(axis="x", color=".92", lw=.6)
    ax.set_axisbelow(True)
    plotting.style_axes(ax)
    handles = [
        Line2D([], [], marker="o", color=MEASURED, ms=5, label="Measured (95% interval)"),
        Line2D([], [], marker="D", color=MODEL, ms=5, mfc="white",
               label="Finite-window reference (95% interval)")]
    if measured_bounds:
        handles.append(Line2D([], [], color=MEASURED, lw=3.5, label="Median bounds"))
    fig.legend(handles=handles, loc="outside lower center",
               ncol=2, frameon=False, fontsize=10.2, handlelength=1.6, columnspacing=1.3)
    return fig


def render(source, *, dpi=600):
    if dpi < 400:
        raise ValueError("manuscript figures require at least 400 dpi")
    source = Path(source).resolve()
    source_hash = _sha(source)
    report = json.loads(source.read_text())
    controls = report["controls"]
    if len(controls) != 6 or {r["control_id"] for r in controls} != set(OFFSETS):
        raise ValueError("expected the six declared validation controls")
    edges = report["front_contrasts"]
    boundary = report["boundary"]
    if len(set(boundary)) != len(boundary) or not set(boundary).issubset(OFFSETS):
        raise ValueError("boundary contains unknown or duplicate controls")
    if [(r["first_control"], r["second_control"]) for r in edges] != list(zip(boundary, boundary[1:])):
        raise ValueError("rate rows must match successive controls on the Pareto front")
    sampled = _sampled_grid(report)
    output = source.parent / "figures"
    output.mkdir(parents=True, exist_ok=True)
    images = []
    with plotting.plt.rc_context({"font.family": "serif", "mathtext.fontset": "stix",
                                  "font.size": 11, "axes.labelsize": 12, "axes.linewidth": .8}):
        for name, draw in (("exp3_pareto_front.png", _front), ("exp3_relative_exchange.png", _exchange)):
            path = output / name
            figure = draw(report)
            figure.savefig(path, dpi=dpi, facecolor="white")
            plotting.plt.close(figure)
            images.append(path)
    if _sha(source) != source_hash:
        raise RuntimeError("paired analysis changed during figure rendering")
    receipt = dict(input_file=source.name, input_sha256=source_hash, dpi=dpi,
                   plotting_source_sha256=_sha(__file__),
                   boundary=report["boundary"], control_labels=_labels(report), controls=len(controls),
                   sampled_control_ids=[r["control_id"] for r in sampled],
                   context_only_control_ids=[r["control_id"] for r in sampled if not r["remeasured"]],
                   networks=len(report["network_points"]), comparisons=len(edges),
                   directions=[[r["first_control"], r["second_control"]] for r in edges],
                   artifact_sha256={p.name: _sha(p) for p in images})
    (output / "figure_sources.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return images


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="paired_analysis/reach_validation.json")
    parser.add_argument("--dpi", type=int, default=600)
    for image in render(**vars(parser.parse_args())):
        print(image)
