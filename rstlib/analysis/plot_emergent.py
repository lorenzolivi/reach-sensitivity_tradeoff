"""Emergent-RNN figure.

Left  : diagnostic analytic projection, log R_N = log Hat_H_N versus
        log S_F,ref = gamma log beta_hat. This is not an empirical Fisher axis.
Right : learnability horizon log Hat_H_N vs 1/beta_hat, with the predicted slope
        (log N)/kappa_alpha; points coloured by the effective-rank guard so a
        rank-collapsed operating point is visible rather than silently trusted.

Reads emergent_front.csv + summary.json only (no regeneration).
"""

from __future__ import annotations

import math
from pathlib import Path

from rstlib.analysis.plotting import COLORS, DPI_COMPLEX, read_csv, read_json, save_png, style_axes
import matplotlib.pyplot as plt


def _line(xs, ys, slope):
    lx = [math.log(x) for x in xs]; ly = [math.log(y) for y in ys]
    cx = sum(lx) / len(lx); cy = sum(ly) / len(ly)
    xa = [min(xs), max(xs)]
    return xa, [math.exp(cy + slope * (math.log(x) - cx)) for x in xa]


def plot(results_dir: Path, fig_dir: Path, dpi: int | None = None) -> list[Path]:
    dpi = dpi or DPI_COMPLEX
    rows = read_csv(results_dir / "emergent_front.csv")
    summary = read_json(results_dir / "summary.json")
    rows = [r for r in rows if r.get("log_horizon") == r.get("log_horizon")]  # drop nan
    if not rows:
        raise FileNotFoundError("no finite-horizon emergent operating points to plot")

    s_f = [r["fisher_stability"] for r in rows]
    log_h = [r["log_horizon"] for r in rows]
    h_n = [math.exp(v) for v in log_h]
    beta = [r["beta_hat"] for r in rows]
    rank = [r.get("effective_rank", float("nan")) for r in rows]
    valid_rows = [r for r in rows if int(r.get("valid_front_point", 0)) == 1]

    fig, (ax, ax_h) = plt.subplots(1, 2, figsize=(12.2, 4.8), constrained_layout=True)

    # --- Left: reach--Fisher front ---------------------------------------- #
    sc = ax.scatter(s_f, h_n, c=beta, cmap="viridis", s=40, edgecolor="none", zorder=3)
    cbar = fig.colorbar(sc, ax=[ax, ax_h], fraction=0.046, pad=0.02)
    cbar.set_label(r"emergent $\hat\beta$")
    slope = summary.get("reach_fisher_front_slope")
    expected = summary.get("predicted_reach_fisher_front_slope")
    if slope is not None and len(valid_rows) >= 2:
        xs = [r["fisher_stability"] for r in valid_rows]
        ys = [math.exp(r["log_horizon"]) for r in valid_rows]
        xa, ya = _line(xs, ys, slope)
        ax.plot(xa, ya, color=COLORS["reach"], lw=2.2, label=f"measured slope = {slope:.3f}")
    if expected is not None and len(valid_rows) >= 2:
        xs = [r["fisher_stability"] for r in valid_rows]
        ys = [math.exp(r["log_horizon"]) for r in valid_rows]
        xe, ye = _line(xs, ys, expected)
        ax.plot(xe, ye, color=COLORS["boundary"], lw=1.8, ls="--",
                label=f"theory $-1/\\gamma$ = {expected:.3f}")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"analytic reference $\mathcal{S}_{\mathrm{F,ref}}=\hat\beta^{\gamma}$ (log)")
    ax.set_ylabel(r"learnability horizon $\hat H_N$ (log)")
    ax.set_title("Emergent reach with analytic Fisher reference", loc="left", fontsize=11, weight="bold")
    ax.text(
        0.03, 0.04, "diagnostic only; Fisher is not estimated in this complement",
        transform=ax.transAxes, fontsize=7.5, color=COLORS["boundary"],
    )
    style_axes(ax)
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(handles, labels, loc="best", frameon=False, fontsize=8.5)

    # --- Right: horizon vs 1/beta with predicted slope -------------------- #
    inv_beta = [1.0 / b for b in beta]
    scr = ax_h.scatter(inv_beta, log_h, c=rank, cmap="magma", s=40, edgecolor="none", zorder=3)
    cbar2 = fig.colorbar(scr, ax=ax_h, fraction=0.046, pad=0.02)
    cbar2.set_label("effective rank (guard)")
    meas = summary.get("inv_beta_horizon_slope")
    pred = summary.get("predicted_inv_beta_horizon_slope")
    valid_inv_beta = [1.0 / r["beta_hat"] for r in valid_rows]
    valid_log_h = [r["log_horizon"] for r in valid_rows]
    xa = [min(valid_inv_beta), max(valid_inv_beta)] if len(valid_inv_beta) >= 2 else [min(inv_beta), max(inv_beta)]
    if meas is not None and len(valid_inv_beta) >= 2:
        cx = sum(valid_inv_beta) / len(valid_inv_beta); cy = sum(valid_log_h) / len(valid_log_h)
        ax_h.plot(xa, [cy + meas * (x - cx) for x in xa], color=COLORS["reach"], lw=2.2,
                  label=f"measured slope = {meas:.3f}")
    if pred is not None and len(valid_inv_beta) >= 2:
        cx = sum(valid_inv_beta) / len(valid_inv_beta); cy = sum(valid_log_h) / len(valid_log_h)
        ax_h.plot(xa, [cy + pred * (x - cx) for x in xa], color=COLORS["boundary"], lw=1.8,
                  ls="--", label=f"theory $(\\log N)/\\kappa_\\alpha$ = {pred:.3f}")
    ax_h.set_xlabel(r"$1/\hat\beta$")
    ax_h.set_ylabel(r"$\log \hat H_N$ (= $R_N$)")
    ax_h.set_title("Learnability horizon scaling", loc="left", fontsize=11, weight="bold")
    rng = summary.get("beta_hat_range")
    info = f"N = {summary.get('primary_sample_budget_N')}, $\\kappa_\\alpha$ = {summary.get('kappa_alpha'):.3f}"
    if rng:
        info += f"\nemergent $\\hat\\beta \\in$ [{rng[0]:.3f}, {rng[1]:.3f}]"
    info += f"\nvalid front points: {summary.get('num_valid_front_points', 0)}"
    ax_h.text(0.03, 0.97, info, transform=ax_h.transAxes, va="top", ha="left",
              fontsize=8.5, bbox=dict(facecolor="white", edgecolor="none", alpha=0.72))
    style_axes(ax_h)
    handles, labels = ax_h.get_legend_handles_labels()
    if handles:
        ax_h.legend(handles, labels, loc="lower right", frameon=False, fontsize=8.5)

    return [save_png(fig, fig_dir / "emergent_reach_fisher.png", dpi)]
