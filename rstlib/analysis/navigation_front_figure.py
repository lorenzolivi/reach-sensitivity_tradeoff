"""Present all measured navigation controls and registered-front exchanges.

Only saved estimates are displayed. No smoothing or synthetic operating points
add apparent experimental resolution. The front uses S and R=log H; the separate
relative-exchange panel uses log R and log S. Panel lettering belongs to LaTeX.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path


def _number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def _true(value):
    return value is True or str(value).lower() == "true"


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _inverse_log(value):
    """Undo one log, preserving open bounds and unavailable estimates."""
    try:
        return math.exp(_number(value))
    except OverflowError:
        return math.inf


def _coordinate(row):
    """Archived log-S/log-R coordinates for monotone dominance comparisons."""
    return tuple(_number(row.get(key)) for key in (
        "median_log_stability", "median_log_reach",
        "median_log_reach_point_lower", "median_log_reach_point_upper"))


def _display_coordinate(row):
    """Linear stability and logarithmic horizon, not double-log plot axes."""
    return tuple(_inverse_log(value) for value in _coordinate(row))


def _stability_bounds(row):
    """Original median identification bounds, with older point-table fallback."""
    point = _number(row.get("median_log_stability"))
    bounds = [_number(row.get("median_log_stability_point_"+side))
              for side in ("lower", "upper")]
    return tuple(point if math.isnan(value) else value for value in bounds)


def _resolved_boundary(controls):
    """Identified medians not possibly dominated within original point bounds.

    This is descriptive, not a population dominance test. Unresolved
    competitors remain in every comparison.
    """
    points = [(r, *_coordinate(r), *_stability_bounds(r)) for r in controls]
    result = []
    tol = 1e-12
    for row, x, y, low, high, xlow, xhigh in points:
        if (not all(math.isfinite(v) for v in (x, y, low, high, xlow, xhigh))
                or abs(high-low) > tol or abs(xhigh-xlow) > tol):
            continue
        possible_dominator = any(
            other["control_id"] != row["control_id"]
            and (math.isnan(oxhi) or oxhi >= x-tol)
            and (math.isnan(ohi) or ohi >= y-tol)
            and (math.isnan(oxhi) or math.isnan(ohi) or oxhi > x+tol or ohi > y+tol)
            for other, ox, oy, olo, ohi, oxlo, oxhi in points)
        if not possible_dominator:
            result.append(row)
    return sorted(result, key=lambda r: _coordinate(r)[0], reverse=True)


def _registered_path_segments(controls, edges):
    """Connect declared neighbors only when both median coordinates are identified."""
    by_id = {r["control_id"]: r for r in controls}
    segments = []
    for edge in edges:
        endpoints = [by_id[edge[key]] for key in ("first_control", "second_control")]
        identified = True
        for row in endpoints:
            x, y, low, high = _coordinate(row)
            xlow, xhigh = _stability_bounds(row)
            if (not all(math.isfinite(v) for v in (x, y, low, high, xlow, xhigh))
                    or abs(high-low) > 1e-12 or abs(xhigh-xlow) > 1e-12):
                identified = False
        if identified:
            segments.append(endpoints)
    return segments


def _network_points(seed_pairs):
    """Each planned control/seed appears once despite multiple graph edges."""
    found = {}
    for pair in seed_pairs:
        for side in ("first", "second"):
            row = dict(control_id=pair[side+"_control"], seed=str(pair["seed"]),
                present=_true(pair.get(side+"_present")),
                status=pair.get(side+"_horizon_status", "unavailable"),
                stability=_number(pair.get(side+"_stability")),
                reach=_inverse_log(pair.get(side+"_log_reach")),
                lower=_inverse_log(pair.get(side+"_log_reach_lower")),
                upper=_inverse_log(pair.get(side+"_log_reach_upper")))
            key = row["control_id"], row["seed"]
            # Stable NaN encoding also compares unavailable observations.
            if key in found and json.dumps(found[key], sort_keys=True) != json.dumps(row, sort_keys=True):
                raise ValueError(f"inconsistent repeated network observation: {key}")
            found[key] = row
    return [found[key] for key in sorted(found)]


def _status(row):
    lo, hi = (_number(row.get("nested_median_exchange"+s)) for s in ("_lower", "_upper"))
    if math.isnan(lo) or math.isnan(hi):
        return "unavailable"
    if math.isfinite(lo) and math.isfinite(hi):
        return "finite"
    if math.isfinite(lo) != math.isfinite(hi):
        return "one_sided"
    return "open"


def prepare_display(controls, contrasts, seed_pairs=(), network_points=None):
    """Validate coverage and prepare presentation without changing estimates."""
    by_id = {r["control_id"]: r for r in controls}
    if not controls or len(by_id) != len(controls):
        raise ValueError("control table must contain unique operating points")
    if any(r["first_control"] not in by_id or r["second_control"] not in by_id for r in contrasts):
        raise ValueError("an edge endpoint is absent from the control table")
    networks = _network_points(seed_pairs)
    if network_points is not None:
        supplied = {(r["control_id"], str(r["seed"])): r for r in network_points}
        if len(supplied) != len(network_points):
            raise ValueError("duplicate all-network observation")
        for row in networks:
            key = row["control_id"], row["seed"]
            if key not in supplied:
                raise ValueError("all-network table omits a paired observation")
            other = supplied[key]
            if (row["status"] != other["status"] or row["present"] != other["present"]
                    or any(not (a == b or math.isnan(a) and math.isnan(b)
                                or math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12))
                           for a, b in ((row[k], other[k]) for k in ("stability", "reach", "lower", "upper")))):
                raise ValueError("all-network table differs from a paired observation")
        networks = [supplied[key] for key in sorted(supplied)]
    if any(r["control_id"] not in by_id for r in networks):
        raise ValueError("a network observation is absent from the control table")
    registered = sorted((r for r in controls if _true(r.get("on_registered_front"))),
        key=lambda r: r["control_id"])
    labels = {r["control_id"]: f"P{i+1}" for i, r in enumerate(registered)}
    # The front, not the sign or precision of the measured rate, sets the rows.
    selected = [r for r in contrasts if _true(r.get("front_pair"))]
    if any(r["first_control"] not in labels or r["second_control"] not in labels for r in selected):
        raise ValueError("a registered-front edge has an unregistered endpoint")
    return dict(controls=list(controls), contrasts=list(contrasts), networks=networks,
        front_edges=selected, labels=labels, boundary=_resolved_boundary(controls))


def _anchor(point, lower, upper):
    if math.isfinite(point):
        return point
    return next((x for x in (lower, upper) if math.isfinite(x) and x > 0), math.nan)


def _range(values, *, fraction=.08, nonnegative=False):
    finite = [v for v in values if math.isfinite(v)]
    if not finite:
        return (0., 1.)
    low, high = min(finite), max(finite)
    span = max(high-low, .1*max(abs(low), abs(high)), 1e-6)
    return (max(0., low-fraction*span) if nonnegative else low-fraction*span,
            high+fraction*span)


def _vertical_interval(ax, x, low, high, limits, color, *, linewidth=.7):
    if math.isnan(low) or math.isnan(high):
        return
    bottom, top = max(low, limits[0]), min(high, limits[1])
    if bottom > top:
        return
    ax.plot([x, x], [bottom, top], color=color, lw=linewidth, zorder=1)
    offset = .025*(limits[1]-limits[0])
    for value, bound, direction in ((high, limits[1], -1), (low, limits[0], 1)):
        if (direction == -1 and value > bound) or (direction == 1 and value < bound):
            ax.annotate("", xy=(x, bound), xytext=(x, bound+direction*offset),
                arrowprops=dict(arrowstyle="->", color=color, lw=linewidth), zorder=1)


def render(source, output_dir=None, *, dpi=600):
    """Render two publication panels; return the front path and both receipts."""
    from rstlib.analysis import plotting

    with plotting.plt.rc_context({"font.family": "serif", "mathtext.fontset": "stix",
                                  "font.size": 11, "axes.linewidth": .8}):
        return _render(source, output_dir, dpi=dpi)


def _render(source, output_dir=None, *, dpi=600):
    from rstlib.analysis import plotting
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    if dpi < 400:
        raise ValueError("manuscript Pareto-front figures require at least 400 dpi")
    source = Path(source).resolve()
    output_dir = Path(output_dir).resolve() if output_dir is not None else source
    paths = [source/name for name in ("local_exchange_controls.csv",
        "local_exchange_contrasts.csv", "local_exchange_metadata.json")]
    with paths[0].open() as handle:
        controls = list(csv.DictReader(handle))
    with paths[1].open() as handle:
        contrasts = list(csv.DictReader(handle))
    metadata = json.loads(paths[2].read_text())
    seed_file = source/"local_exchange_seed_pairs.csv"
    seed_pairs = []
    if seed_file.is_file():
        with seed_file.open() as handle:
            seed_pairs = list(csv.DictReader(handle))
        paths.append(seed_file)
    network_file = source / "local_exchange_networks.csv"
    network_points = None
    if network_file.is_file():
        with network_file.open() as handle:
            network_points = [dict(control_id=r["control_id"], seed=str(r["seed"]),
                present=_true(r["present"]), status=r["status"],
                **{key: _number(r[key]) for key in ("stability", "reach", "lower", "upper")})
                for r in csv.DictReader(handle)]
        paths.append(network_file)
    display = prepare_display(controls, contrasts, seed_pairs, network_points)
    networks, selected, labels = (display[k] for k in ("networks", "front_edges", "labels"))
    plt = plotting.plt
    # Equal physical heights and font sizes at the manuscript's 0.57/0.40 widths.
    # Fixed canvases keep the axes aligned when the independent PNGs are placed
    # beside one another; titles, counts and interpretation belong to the caption.
    front_figure, chart = plt.subplots(figsize=(5.25, 4.6))
    exchange_figure, forest = plt.subplots(figsize=(5.25*.40/.57, 4.6))
    blue, green, gray = "#2563a8", "#33745f", "#7c8794"
    path_color = "#725c9c"
    xs, ys = [], []
    for row in controls:
        x, point, low, high = _display_coordinate(row)
        xs.extend([x, *(_inverse_log(row.get("median_log_stability"+s)) for s in ("_lower", "_upper"))])
        xs.extend(_inverse_log(v) for v in _stability_bounds(row))
        if math.isfinite(_anchor(point, low, high)):
            ys.extend([point, low, high])
    for row in networks:
        xs.append(row["stability"])
        if row["status"] != "unavailable":
            ys.extend([row["reach"], row["lower"], row["upper"]])
    xlimits = _range(xs, nonnegative=True)
    ylimits = _range(ys, fraction=.13, nonnegative=True)
    chart.set_xlim(xlimits)
    chart.set_ylim(ylimits)
    network_visible = 0
    for row in networks:
        x, y, lo, hi = (row[k] for k in ("stability", "reach", "lower", "upper"))
        if not row["present"] or not math.isfinite(x) or row["status"] == "unavailable":
            continue
        if math.isfinite(y):
            chart.scatter([x], [y], s=9, color=gray, alpha=.28, linewidths=0, zorder=1)
            network_visible += 1
        elif math.isfinite(lo) and hi == math.inf:
            chart.scatter([x], [lo], s=10, marker="^", color=gray, alpha=.22, linewidths=0, zorder=1)
            network_visible += 1
        elif math.isfinite(lo) and math.isfinite(hi):
            chart.plot([x, x], [lo, hi], color=gray, lw=.45, alpha=.22, zorder=1)
            network_visible += 1
    unavailable, interval_controls = [], []
    for row in controls:
        x, point, low, high = _display_coordinate(row)
        anchor = _anchor(point, low, high)
        xlo, xhi = (_inverse_log(v) for v in _stability_bounds(row))
        if not math.isfinite(x) and all(math.isfinite(v) for v in (xlo, xhi, anchor)):
            # Draw the bounded region; neither endpoint nor midpoint is a median.
            interval_controls.append(row["control_id"])
            chart.plot([xlo, xhi], [anchor, anchor], color=blue, lw=1.5, zorder=4)
            chart.plot([xlo, xhi], [anchor, anchor], "|", color=blue, ms=6, zorder=4)
            if high == math.inf:
                stop = min(anchor+.065*(ylimits[1]-ylimits[0]), ylimits[1])
                for edge in (xlo, xhi):
                    chart.annotate("", xy=(edge, stop), xytext=(edge, anchor),
                        arrowprops=dict(arrowstyle="->", color=blue, lw=.85), zorder=4)
            elif math.isfinite(low) and math.isfinite(high):
                chart.plot([xlo, xhi, xhi, xlo, xlo], [low, low, high, high, low],
                           color=blue, lw=1.2, zorder=4)
            continue
        if not math.isfinite(x) or not math.isfinite(anchor):
            unavailable.append(row["control_id"])
            continue
        xl, xu = (_inverse_log(row.get("median_log_stability"+s)) for s in ("_lower", "_upper"))
        if math.isfinite(xl) and math.isfinite(xu):
            chart.plot([xl, xu], [anchor, anchor], color="#b6bfc9", lw=.85, zorder=2)
        yl, yu = (_inverse_log(row.get("median_log_reach"+s)) for s in ("_lower", "_upper"))
        _vertical_interval(chart, x, yl, yu, ylimits, "#b6bfc9", linewidth=.85)
        registered = row["control_id"] in labels
        marker = "*" if registered else "o" if math.isfinite(point) else "^" if high == math.inf else "|"
        chart.scatter([x], [anchor], marker=marker, s=135 if registered else 37,
            facecolor="white", edgecolor="#26394b" if registered else blue,
            linewidth=1.2, zorder=5 if registered else 4)
        if high == math.inf and not math.isfinite(point):
            offset = .065*(ylimits[1]-ylimits[0])
            chart.annotate("", xy=(x, min(anchor+offset, ylimits[1])), xytext=(x, anchor+.1*offset),
                arrowprops=dict(arrowstyle="->", color=blue, lw=.85), zorder=4)
        elif not math.isfinite(point) and math.isfinite(low) and math.isfinite(high):
            chart.plot([x, x], [low, high], color=blue, lw=1.4, zorder=4)
            chart.plot([x, x], [low, high], "_", color=blue, ms=5, zorder=4)
        if registered:
            chart.annotate(labels[row["control_id"]], (x, anchor), xytext=(9, 8),
                textcoords="offset points", fontsize=11, color="#26394b", fontweight="bold",
                zorder=6)
    boundary = display["boundary"]
    if len(boundary) > 1:
        chart.plot([_display_coordinate(r)[0] for r in boundary],
            [_display_coordinate(r)[1] for r in boundary], color=green, lw=2.6, zorder=3)
    registered_segments = _registered_path_segments(controls, selected)
    for endpoints in registered_segments:
        # Shared segments retain visible green edges and gaps; coordinates are unchanged.
        chart.plot([_display_coordinate(r)[0] for r in endpoints],
            [_display_coordinate(r)[1] for r in endpoints], color=path_color,
            lw=1.35, ls=(0, (4.5, 3)), zorder=3.5)
    chart.set_xlabel(r"Fisher stability $\widehat{\mathcal{S}}_{\mathrm{F},c}$", fontsize=12)
    chart.set_ylabel(r"Logarithmic reach $\widehat{\mathcal{R}}_N$", fontsize=12)
    chart.xaxis.set_major_locator(MaxNLocator(6))
    chart.yaxis.set_major_locator(MaxNLocator(6))
    chart.grid(color=".93", linewidth=.65)
    counts = {key: sum(_status(r) == key for r in selected)
              for key in ("finite", "one_sided", "open", "unavailable")}
    rate_values = [0.]
    for row in selected:
        rate_values.extend(_number(row.get(key)) for key in ("median_per_seed_exchange",
            "median_model_reference", "nested_median_exchange_lower", "nested_median_exchange_upper"))
    xmin, xmax = _range(rate_values, fraction=.18)
    forest.set_xlim(xmin, xmax)
    forest.axvline(0, color=".55", lw=.8, ls=(0, (3, 3)))
    for i, row in enumerate(selected):
        status = _status(row)
        color = blue if status in ("finite", "one_sided") else gray
        lo, hi = (_number(row.get("nested_median_exchange"+s)) for s in ("_lower", "_upper"))
        if status == "finite":
            forest.plot([lo, hi], [i, i], color=color, lw=2.1)
            forest.plot([lo, hi], [i, i], "|", color=color, ms=9, mew=1.5)
        elif status != "unavailable":
            start, stop = max(lo, xmin), min(hi, xmax)
            style = "<->" if status == "open" else "<-" if lo == -math.inf else "->"
            forest.annotate("", xy=(stop, i), xytext=(start, i),
                arrowprops=dict(arrowstyle=style, color=color, lw=2., mutation_scale=12))
            for endpoint in (lo, hi):
                if math.isfinite(endpoint):
                    forest.plot([endpoint], [i], "|", color=color, ms=9, mew=1.5)
        else:
            forest.text((xmin+xmax)/2, i, "unavailable", ha="center", va="center", color=gray, fontsize=11.5)
        point, reference = (_number(row.get(key)) for key in ("median_per_seed_exchange", "median_model_reference"))
        if math.isfinite(point):
            forest.scatter([point], [i], color=color, s=43, zorder=4)
        if math.isfinite(reference):
            forest.scatter([reference], [i], marker="D", s=48,
                facecolor="white", edgecolor="#26394b", linewidth=1.3, zorder=5)
    forest.set_yticks(range(len(selected)))
    forest.set_yticklabels([f"{labels[r['first_control']]} → {labels[r['second_control']]}" for r in selected], fontsize=11)
    forest.set_ylim(max(len(selected)-.45, .55), -.65)
    if not selected:
        forest.text(.5, .5, "No neighboring registered-front\ncomparison in this archive",
            transform=forest.transAxes, ha="center", va="center", fontsize=11.5)
    forest.set_xlabel("Relative exchange rate\n" +
        r"$\Delta\log\widehat{\mathcal{R}}_N\,/\,\Delta\log\widehat{\mathcal{S}}_{\mathrm{F},c}$", fontsize=12)
    forest.xaxis.set_major_locator(MaxNLocator(3))
    forest.grid(axis="x", color=".93", linewidth=.65)
    for ax in (chart, forest):
        plotting.style_axes(ax)
        ax.tick_params(labelsize=11)
    chart_handles = [
        Line2D([], [], marker="o", ls="", color=gray, markersize=3, alpha=.5, label="Networks"),
        Line2D([], [], marker="o", ls="", color=blue, markerfacecolor="white", markersize=5, label="Control summaries"),
        Line2D([], [], marker="*", ls=(0, (4.5, 3)) if registered_segments else "",
            color=path_color, markeredgecolor="#26394b", markerfacecolor="white", markersize=9,
            lw=1.35, label="Selected path" if registered_segments else "Selected controls"),
        Line2D([], [], marker="^", ls="", color=blue, markerfacecolor="white", markersize=5, label="Reach lower bounds"),
    ]
    if len(boundary) > 1:
        chart_handles.insert(2, Line2D([], [], color=green, lw=2.6, label="Empirical boundary"))
    if interval_controls:
        chart_handles.append(Line2D([], [], marker="|", ls="-", color=blue,
            markersize=6, label="Stability intervals"))
    front_figure.legend(handles=chart_handles, loc="lower center", bbox_to_anchor=(.54, .02),
        ncol=2, frameon=False, fontsize=10, handletextpad=.6, columnspacing=1.25)
    has_rate_point = any(math.isfinite(_number(r.get("median_per_seed_exchange"))) for r in selected)
    rate_handle = (Line2D([], [], marker="o", ls="-", color=blue, markersize=5, label="Paired median (95% interval)")
                   if has_rate_point else
                   Line2D([], [], marker="|", ls="-", color=blue, markersize=8, label="Paired median (95% interval)"))
    exchange_figure.legend(handles=[
        rate_handle,
        Line2D([], [], marker="D", ls="", color="#26394b", markerfacecolor="white", markersize=5,
            label="Finite-window reference"),
    ], loc="lower center", bbox_to_anchor=(.54, .02), frameon=False, fontsize=10, handletextpad=.6)
    phase = str(metadata.get("phase", metadata.get("stage", "development")))
    front_figure.subplots_adjust(top=.97, bottom=.32, left=.145, right=.975)
    exchange_figure.subplots_adjust(top=.97, bottom=.32, left=.25, right=.965)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir/"exp3_pareto_front.png"
    exchange_path = output_dir/"exp3_relative_exchange.png"
    front_figure.savefig(path, dpi=dpi)
    exchange_figure.savefig(exchange_path, dpi=dpi)
    plt.close(front_figure)
    plt.close(exchange_figure)
    provenance = dict(kind="navigation_empirical_front_figure", generated_utc=datetime.now(timezone.utc).isoformat(),
        source_directory=str(source), image=str(path), dpi=dpi, phase=phase,
        images=dict(front=str(path), exchange=str(exchange_path)),
        image_sha256={p.name: _sha(p) for p in (path, exchange_path)},
        layout="separate front and relative-exchange PNGs; panel letters and explanatory text supplied by manuscript subcaptions",
        controls=len(controls), displayed_control_ids=[r["control_id"] for r in controls],
        unavailable_coordinate_control_ids=unavailable, edges=len(contrasts), front_edges=len(selected),
        interval_coordinate_control_ids=interval_controls,
        interval_coordinate_glyph="original median stability interval crossed with reach bounds; endpoint arrows indicate open upper reach, not point medians",
        displayed_networks=network_visible, planned_network_observations=len(networks), interval_counts=counts,
        panel_a_coordinates="linear S=exp(median log S) and R=exp(median log log H)=log H; inverse-transformed archived coordinate medians and bounds",
        panel_a_boundary="identified original medians not possibly dominated by any control's original median bounds; descriptive summary boundary, not population dominance",
        resolved_boundary_control_ids=[r["control_id"] for r in boundary],
        registered_path_segments=[[r["control_id"] for r in endpoints] for endpoints in registered_segments],
        registered_path_rule=f"dashed guide between identified {phase} medians of declared front_pair neighbors; fixed control choices, not a claim of nondominance in this phase or measured intermediate controls; interval/unavailable endpoints are not connected",
        individual_networks="unique control/seed observations from saved network table or paired table; censored and unavailable planned observations retained; not extra operating controls",
        grid_resolution="all existing operating controls; straight segments only connect identified summaries, no synthetic operating points or smoothed frontier",
        panel_b_rule="all front_pair comparisons, selected by the registered development front independently of measured sign or interval resolution",
        coordinate_vs_exchange="panel a slopes are dR/dS; panel b paired ratios use dlogR/dlogS; neither geometric summary slope equals a median paired network rate",
        uncertainty="pointwise 95% paired seed/evaluation-stream bounds conditional on saved readouts",
        estimator="median of per-network local exchange ratios; separate from ratio of mean increments",
        inputs_sha256={str(p): _sha(p) for p in paths}, source_sha256={str(Path(__file__).resolve()): _sha(__file__)},
        control_labels=labels,
        edge_labels=[dict(label=f"{labels[r['first_control']]} → {labels[r['second_control']]}",
            first_control=r["first_control"], second_control=r["second_control"], path_axis=r["path_axis"],
            interval_status=_status(r)) for r in selected])
    (output_dir/"pareto_front_figure_sources.json").write_text(json.dumps(provenance, indent=2, allow_nan=False)+"\n")
    return path, provenance


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="directory containing saved local_exchange_*.csv tables")
    parser.add_argument("--output-dir", type=Path, help="defaults to the source table directory")
    parser.add_argument("--dpi", type=int, default=600)
    args = parser.parse_args(argv)
    path, _ = render(args.source, args.output_dir, dpi=args.dpi)
    print(path)


if __name__ == "__main__":
    main()
