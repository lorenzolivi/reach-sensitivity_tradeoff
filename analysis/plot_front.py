"""V2 figure: prescribed front plus finite-spectrum estimator diagnostics."""

from __future__ import annotations

import math
from pathlib import Path

from analysis.plotting import COLORS, DPI_COMPLEX, read_csv, read_json, save_png, style_axes
import matplotlib.pyplot as plt


def _line_through_centroid(xs, ys, slope):
    """Return (x_line, y_line) for a log-log line of given slope through the
    geometric centroid of the (xs, ys) cloud."""
    lx = [math.log(x) for x in xs]
    ly = [math.log(y) for y in ys]
    cx = sum(lx) / len(lx)
    cy = sum(ly) / len(ly)
    x0, x1 = min(xs), max(xs)
    xa = [x0, x1]
    ya = [math.exp(cy + slope * (math.log(x) - cx)) for x in xa]
    return xa, ya


def _unique_by_beta(rows):
    unique = {}
    for row in rows:
        unique[row["beta_target"]] = row
    return [unique[key] for key in sorted(unique)]


def plot(results_dir: Path, fig_dir: Path, dpi: int | None = None) -> list[Path]:
    dpi = dpi or DPI_COMPLEX
    rows = read_csv(results_dir / "front_forced_spectrum.csv")
    summary = read_json(results_dir / "summary.json")
    modality = summary.get("modality", "theory")
    front_rows = rows if modality == "rnn" else _unique_by_beta(rows)
    x = [r["fisher_stability"] for r in front_rows]
    y = [r["reach"] for r in front_rows]
    color_by = [r["beta_target"] for r in front_rows]

    slope = summary["slope_log_reach_vs_log_fisher_stability"]
    expected = summary["expected_slope"]
    ci = summary.get("slope_ci95")

    fig, (ax, ax_diag) = plt.subplots(1, 2, figsize=(12.2, 4.8), constrained_layout=True)
    point_size = 12 if modality == "rnn" else 34
    alpha = 0.55 if modality == "rnn" else 1.0
    sc = ax.scatter(
        x, y, c=color_by, cmap="viridis", s=point_size, alpha=alpha,
        edgecolor="none", zorder=3
    )
    cbar = fig.colorbar(sc, ax=[ax, ax_diag], fraction=0.046, pad=0.02)
    cbar.set_label(r"$\beta_{\mathrm{target}}$")

    xa, ya = _line_through_centroid(x, y, slope)
    ax.plot(xa, ya, color=COLORS["reach"], lw=2.2,
            label=f"measured slope = {slope:.3f}")
    if ci and ci[0] is not None:
        xa_lo, ya_lo = _line_through_centroid(x, y, ci[0])
        xa_hi, ya_hi = _line_through_centroid(x, y, ci[1])
        ax.fill_between(xa_lo, ya_lo, ya_hi, color=COLORS["reach"], alpha=0.15,
                        label=f"95% CI [{ci[0]:.3f}, {ci[1]:.3f}]")
    if modality == "rnn":
        # The RNN modality currently shows the autocorrelation reach diagnostic,
        # not the manuscript's learnability-horizon R_N front. Do not draw the
        # -1/gamma target here; that target belongs to V2b once H_N is measured.
        ax.text(
            0.03,
            0.04,
            "diagnostic only: autocorrelation reach,\nnot the $R_N$ learnability front",
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=8.5,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.75),
        )
    else:
        xe, ye = _line_through_centroid(x, y, expected)
        ax.plot(xe, ye, color=COLORS["boundary"], lw=1.8, ls="--",
                label=f"theory $-1/\\gamma$ = {expected:.3f}")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Fisher stability $\mathcal{S}_{\mathrm{F}}=1/\mathcal{I}$ (log)")
    y_label = (
        r"autocorr log-horizon diagnostic (log axis)"
        if modality == "rnn" else r"log-reach $\mathcal{R}_{N}$ (log axis)"
    )
    ax.set_ylabel(y_label)
    title = "RNN beta-realization + dynamical diagnostic (V2a)" if modality == "rnn" else "Forced-spectrum reach--Fisher front (V2)"
    ax.set_title(title, loc="left", fontsize=11, weight="bold")
    style_axes(ax)
    ax.legend(loc="best", frameon=False, fontsize=8.5)

    # Right panel: finite-spectrum estimator diagnostic. This is not the front
    # definition; it shows whether the constructed spectrum recovers beta_target
    # at the current profile size.
    beta_target = [r["beta_target"] for r in rows]
    beta_hat = [r["beta_hat"] for r in rows]
    ax_diag.scatter(
        beta_target,
        beta_hat,
        c=beta_target,
        cmap="viridis",
        s=10,
        alpha=0.45,
        edgecolor="none",
        zorder=3,
    )
    lo = min(min(beta_target), min(beta_hat))
    hi = max(max(beta_target), max(beta_hat))
    ax_diag.plot([lo, hi], [lo, hi], color=COLORS["boundary"], ls="--", lw=1.5,
                 label=r"ideal $\hat\beta=\beta_{\mathrm{target}}$")
    ax_diag.set_xscale("log")
    ax_diag.set_yscale("log")
    ax_diag.set_xlabel(r"prescribed $\beta_{\mathrm{target}}$ (log)")
    ax_diag.set_ylabel(r"estimated $\hat\beta$ (log)")
    ax_diag.set_title("Estimator diagnostic, not the front definition", loc="left",
                      fontsize=11, weight="bold")
    if modality == "rnn":
        diagnostic_text = (
            f"{summary.get('num_paths')} RNN paths, {summary.get('num_points')} runs\n"
            f"path slope = {summary.get('path_slope_mean'):.3f}\n"
            f"reach-vs-beta = {summary.get('reach_log_beta_slope'):.3f}\n"
            f"mean |$\\hat\\beta-\\beta$| = {summary.get('beta_absolute_error_mean'):.3f}"
        )
    else:
        diagnostic_text = (
            f"{summary.get('num_paths')} paths, {summary.get('num_points')} points\n"
            f"proxy slope = {summary.get('slope_log_reach_proxy_vs_log_fisher_stability'):.3f}"
        )
    ax_diag.text(
        0.03,
        0.97,
        diagnostic_text,
        transform=ax_diag.transAxes,
        va="top",
        ha="left",
        fontsize=8.5,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.72),
    )
    style_axes(ax_diag)
    ax_diag.legend(loc="lower right", frameon=False, fontsize=8.5)

    return [save_png(fig, fig_dir / "v2_reach_fisher_front.png", dpi)]
