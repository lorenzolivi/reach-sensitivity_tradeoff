"""Controlled-spectrum RNN front figure.

Left  : reach--Fisher front from trained RNNs whose gate spectrum targets beta.
Right : log learnability horizon vs 1 / measured beta.

Invalid diagnostic points are shown, but fitted/theory lines are drawn only from
rows marked ``valid_front_point`` by the experiment.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt

from rstlib.analysis.plotting import COLORS, DPI_COMPLEX, read_csv, read_json, save_png, style_axes


def _line_loglog(xs, ys, slope):
    lx = [math.log(x) for x in xs]
    ly = [math.log(y) for y in ys]
    cx = sum(lx) / len(lx)
    cy = sum(ly) / len(ly)
    xa = [min(xs), max(xs)]
    return xa, [math.exp(cy + slope * (math.log(x) - cx)) for x in xa]


def plot(results_dir: Path, fig_dir: Path, dpi: int | None = None) -> list[Path]:
    dpi = dpi or DPI_COMPLEX
    rows = read_csv(results_dir / "controlled_front.csv")
    summary = read_json(results_dir / "summary.json")
    rows = [r for r in rows if r.get("log_horizon") == r.get("log_horizon")]
    if not rows:
        raise FileNotFoundError("no finite controlled-RNN points to plot")

    valid = [r for r in rows if int(r.get("valid_front_point", 0)) == 1]
    s_f = [r["fisher_stability"] for r in rows]
    h_n = [math.exp(r["log_horizon"]) for r in rows]
    beta = [r["beta_hat"] for r in rows]
    beta_err = [r.get("beta_error", float("nan")) for r in rows]

    fig, (ax, ax_h) = plt.subplots(1, 2, figsize=(12.2, 4.8), constrained_layout=True)

    sc = ax.scatter(s_f, h_n, c=beta, cmap="viridis", s=42, edgecolor="none", zorder=3)
    cbar = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.02)
    cbar.set_label(r"measured $\hat\beta$")
    slope = summary.get("reach_fisher_front_slope")
    expected = summary.get("predicted_reach_fisher_front_slope")
    if slope is not None and len(valid) >= 2:
        xs = [r["fisher_stability"] for r in valid]
        ys = [math.exp(r["log_horizon"]) for r in valid]
        xa, ya = _line_loglog(xs, ys, slope)
        ax.plot(xa, ya, color=COLORS["reach"], lw=2.2, label=f"measured slope = {slope:.3f}")
    if expected is not None and len(valid) >= 2:
        xs = [r["fisher_stability"] for r in valid]
        ys = [math.exp(r["log_horizon"]) for r in valid]
        xe, ye = _line_loglog(xs, ys, expected)
        ax.plot(xe, ye, color=COLORS["boundary"], lw=1.8, ls="--",
                label=f"theory = {expected:.3f}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Fisher stability $\mathcal{S}_{\mathrm{F}}=\hat\beta^\gamma$ (log)")
    ax.set_ylabel(r"learnability horizon $\hat H_N$ (log)")
    ax.set_title("Controlled-spectrum reach--Fisher front", loc="left", fontsize=11, weight="bold")
    style_axes(ax)
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(handles, labels, loc="best", frameon=False, fontsize=8.5)

    inv_beta = [1.0 / b for b in beta]
    scr = ax_h.scatter(inv_beta, [r["log_horizon"] for r in rows], c=beta_err,
                       cmap="magma", s=42, edgecolor="none", zorder=3)
    cbar2 = fig.colorbar(scr, ax=ax_h, fraction=0.046, pad=0.02)
    cbar2.set_label(r"$|\hat\beta-\beta_{\mathrm{target}}|$")
    meas = summary.get("inv_beta_horizon_slope")
    pred = summary.get("predicted_inv_beta_horizon_slope")
    if len(valid) >= 2:
        valid_x = [1.0 / r["beta_hat"] for r in valid]
        valid_y = [r["log_horizon"] for r in valid]
        xa = [min(valid_x), max(valid_x)]
        if meas is not None:
            cx = sum(valid_x) / len(valid_x)
            cy = sum(valid_y) / len(valid_y)
            ax_h.plot(xa, [cy + meas * (x - cx) for x in xa],
                      color=COLORS["reach"], lw=2.2, label=f"measured slope = {meas:.3f}")
        if pred is not None:
            cx = sum(valid_x) / len(valid_x)
            cy = sum(valid_y) / len(valid_y)
            ax_h.plot(xa, [cy + pred * (x - cx) for x in xa],
                      color=COLORS["boundary"], lw=1.8, ls="--",
                      label=f"theory = {pred:.3f}")
    ax_h.set_xlabel(r"$1/\hat\beta$")
    ax_h.set_ylabel(r"$\log \hat H_N$ (= $R_N$)")
    ax_h.set_title("Controlled learnability scaling", loc="left", fontsize=11, weight="bold")
    info = f"N = {summary.get('primary_sample_budget_N')}, valid points = {summary.get('num_valid_front_points')}"
    rng = summary.get("valid_beta_hat_range")
    if rng:
        info += f"\nvalid $\\hat\\beta \\in$ [{rng[0]:.3f}, {rng[1]:.3f}]"
    status = summary.get("claim_status")
    if status:
        info += f"\nstatus: {status}"
    ax_h.text(0.03, 0.97, info, transform=ax_h.transAxes, va="top", ha="left",
              fontsize=8.5, bbox=dict(facecolor="white", edgecolor="none", alpha=0.72))
    style_axes(ax_h)
    handles, labels = ax_h.get_legend_handles_labels()
    if handles:
        ax_h.legend(handles, labels, loc="lower right", frameon=False, fontsize=8.5)

    return [save_png(fig, fig_dir / "controlled_reach_fisher.png", dpi)]
