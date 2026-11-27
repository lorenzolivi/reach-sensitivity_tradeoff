#!/usr/bin/env python3
"""Generate toy reach-sensitivity and Pareto-front figures.

The figures are schematic. They visualize the one-dimensional
reach-sensitivity band by sweeping beta in (beta_min, 1), using
simple monotone toy laws consistent with the manuscript:

  R_N(beta) ~ 1 / beta,
  S_F(beta) ~ beta^gamma,
  G(beta) ~ beta / (beta + beta_0),
  M_L(beta) = 1 - beta.

Outputs use serif text, STIX mathematics and PNG files at 600 dpi by default.
"""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

# Avoid writing matplotlib/fontconfig cache files into the user's home
# directory, which may be read-only in sandboxed environments.
_CACHE_ROOT = Path(tempfile.gettempdir()) / "reach_sensitivity_figure_cache"
(_CACHE_ROOT / "matplotlib").mkdir(parents=True, exist_ok=True)
(_CACHE_ROOT / "xdg").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_CACHE_ROOT / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(_CACHE_ROOT / "xdg"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTDIR = REPOSITORY_ROOT / "latex" / "figures"


COLORS = {
    "reach": "#2563a8",
    "stability": "#2f8f46",
    "steer": "#d97706",
    "boundary": "#b91c1c",
    "band": "#d9f2df",
    "gray": "#525252",
}


def normalized(values: np.ndarray) -> np.ndarray:
    """Scale positive values to [0, 1]."""
    values = np.asarray(values, dtype=float)
    return (values - values.min()) / (values.max() - values.min())


def toy_quantities(
    beta: np.ndarray,
    gamma: float = 2.5,
    kappa_alpha: float = 1.0,
    beta0: float = 0.12,
) -> dict[str, np.ndarray]:
    """Return toy reach, Fisher stability, steerability, and margin."""
    reach = 1.0 / (kappa_alpha * beta)
    fisher_stability = beta**gamma
    steerability = beta / (beta + beta0)
    lyapunov_margin = 1.0 - beta
    return {
        "reach": reach,
        "fisher_stability": fisher_stability,
        "steerability": steerability,
        "lyapunov_margin": lyapunov_margin,
    }


def style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", length=3, width=0.8)


def plot_tradeoff_curves(
    ax: plt.Axes,
    beta_min: float = 0.28,
    gamma: float = 2.5,
    panel_label: str | None = None,
    legend_below: bool = False,
) -> None:
    """Plot schematic reach, Fisher stability, and steerability vs beta."""
    beta = np.linspace(0.035, 1.0, 800)
    q = toy_quantities(beta, gamma=gamma)

    # Normalize over the displayed finite interval without clipping.  The
    # annotation below indicates the continued divergence as beta -> 0.
    reach = 0.08 + 0.88 * normalized(q["reach"])
    fisher_stability = 0.08 + 0.80 * normalized(q["fisher_stability"])
    steerability = 0.08 + 0.72 * normalized(q["steerability"])

    ax.axvspan(beta_min, 1.0, color=COLORS["band"], zorder=0)
    ax.axvline(beta_min, color=COLORS["boundary"], ls="--", lw=1.2)
    ax.axvline(1.0, color=COLORS["boundary"], ls="--", lw=1.2)

    ax.plot(beta, reach, color=COLORS["reach"], lw=2.4, label=r"reach $\mathcal{R}_N$")
    ax.plot(
        beta,
        fisher_stability,
        color=COLORS["stability"],
        lw=2.4,
        label=r"Fisher stability $\mathcal{S}_{\mathrm{F}}$",
    )
    ax.plot(
        beta,
        steerability,
        color=COLORS["steer"],
        lw=2.4,
        label=r"steerability $\mathcal{G}$",
    )

    ax.text(
        beta_min,
        -0.19,
        r"$\beta_{\mathrm{floor}}$",
        ha="center",
        va="top",
        color=COLORS["boundary"],
        fontsize=8.5,
        transform=ax.get_xaxis_transform(),
    )
    ax.text(
        1.0,
        -0.19,
        r"$\beta=1$",
        ha="center",
        va="top",
        color=COLORS["boundary"],
        fontsize=9,
        transform=ax.get_xaxis_transform(),
    )
    ax.text(
        (beta_min + 1.0) / 2,
        0.97,
        r"RSB $\mathcal{N}^*$",
        ha="center",
        va="top",
        color="#1f6b35",
        fontsize=9,
        weight="bold",
    )
    ax.annotate(
        r"$\mathcal{R}_N$",
        xy=(beta[0], reach[0]),
        xytext=(0.115, 0.985),
        arrowprops=dict(arrowstyle="->", color=COLORS["reach"], lw=1.1),
        color=COLORS["reach"],
        fontsize=9,
        ha="left",
        va="top",
    )

    ax.set_xlim(0.0, 1.06)
    ax.set_ylim(0.0, 1.05)
    ax.set_xticks([0.0, 0.5, 1.0])
    ax.set_yticks([])
    ax.set_xlabel(r"$\beta$")
    ax.set_ylabel("qualitative trend")
    if legend_below:
        handles, labels = ax.get_legend_handles_labels()
        ax.figure.legend(handles, labels, loc="lower center",
                         bbox_to_anchor=(0.52, 0.005), ncol=2,
                         frameon=False, fontsize=8, handlelength=1.2,
                         columnspacing=0.8, labelspacing=0.25)
    else:
        ax.legend(loc="upper right", frameon=False, fontsize=8.5)
    style_axes(ax)


def plot_pareto_projection(
    ax: plt.Axes,
    beta_min: float = 0.28,
    gamma: float = 2.5,
    panel_label: str | None = None,
) -> None:
    """Plot the toy reach-Fisher-stability Pareto projection."""
    beta = np.linspace(beta_min, 1.0, 600)
    q = toy_quantities(beta, gamma=gamma)
    x = q["fisher_stability"]
    y = q["reach"]

    # Normalize only for visual comparability.
    x_vis = normalized(x)
    y_vis = normalized(y)

    ax.plot(x_vis, y_vis, color=COLORS["reach"], lw=2.5)
    scatter = ax.scatter(
        x_vis[::12],
        y_vis[::12],
        c=beta[::12],
        cmap="viridis",
        s=18,
        edgecolor="none",
        zorder=3,
    )

    ax.annotate(
        "higher reach\nlower Fisher stability",
        xy=(x_vis[40], y_vis[40]),
        xytext=(0.46, 0.76),
        arrowprops=dict(arrowstyle="->", color=COLORS["reach"], lw=1),
        color=COLORS["reach"],
        fontsize=8,
        ha="center",
    )
    ax.annotate(
        "higher Fisher stability\nlower reach",
        xy=(x_vis[-60], y_vis[-60]),
        xytext=(0.68, 0.30),
        arrowprops=dict(arrowstyle="->", color=COLORS["stability"], lw=1),
        color=COLORS["stability"],
        fontsize=8,
        ha="center",
    )

    ax.text(
        x_vis[0] + 0.045,
        y_vis[0] - 0.045,
        r"$\beta_{\mathrm{floor}}$",
        ha="left",
        va="top",
        color=COLORS["boundary"],
        fontsize=9,
    )
    ax.text(
        x_vis[-1] - 0.04,
        y_vis[-1] + 0.06,
        r"$\beta=1$",
        ha="right",
        va="bottom",
        color=COLORS["boundary"],
        fontsize=9,
    )
    ax.text(
        0.55,
        0.58,
        "Pareto front",
        color=COLORS["gray"],
        fontsize=8.5,
        rotation=-20,
        rotation_mode="anchor",
        ha="center",
        va="center",
    )

    cbar = plt.colorbar(scatter, ax=ax, fraction=0.046, pad=0.02)
    cbar.ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(.1))
    cbar.set_label(r"$\beta$", rotation=0, labelpad=5)
    cbar.ax.tick_params(labelsize=8)

    ax.set_xlim(-0.04, 1.04)
    ax.set_ylim(-0.04, 1.05)
    ax.set_xlabel(r"$\mathcal{S}_{\mathrm{F}}$")
    ax.set_ylabel(r"$\mathcal{R}_N$")
    style_axes(ax)


def plot_tradeoff_curves_extended(
    ax: plt.Axes,
    beta_min: float = 0.28,
    gamma: float = 2.0,
    beta_max: float = 1.6,
    panel_label: str | None = None,
) -> None:
    """Extended range across beta=1: single-curve reach/stability plus a
    shaded steerability RANGE (bounded-family region), per the pointwise RSB.

    The steerability is not a function of beta: on level sets it varies, and
    on compact interior control families it is confined to a bounded nonzero
    range for beta away from 0. We therefore draw a representative route
    inside a shaded region that collapses only at the broadening edge.
    (The word "envelope" is reserved in the paper for the coupling profile
    f(ell); do not use it for this region.)
    """
    beta = np.linspace(0.055, beta_max, 900)
    reach = 1.0 / beta
    # Normalize over the displayed finite interval without clipping.  The
    # annotation below indicates the continued divergence as beta -> 0.
    reach = 0.08 + 0.88 * normalized(reach)
    stability = 0.06 + 0.80 * normalized(beta**gamma)

    g_rep = beta / (beta + 0.12)
    g_lo = 0.55 * g_rep
    g_hi = np.minimum(1.25 * g_rep, 1.02 * g_rep.max())
    scale = 0.72 / g_rep.max()
    g_rep, g_lo, g_hi = (0.06 + scale * g for g in (g_rep, g_lo, g_hi))

    ax.axvspan(beta_min, 1.0, color=COLORS["band"], zorder=0)
    ax.axvline(beta_min, color=COLORS["boundary"], ls="--", lw=1.1)
    ax.axvline(1.0, color=COLORS["boundary"], ls="--", lw=1.4)

    ax.plot(beta, reach, color=COLORS["reach"], lw=2.4,
            label=r"reach $\mathcal{R}_N$")
    ax.plot(beta, stability, color=COLORS["stability"], lw=2.4,
            label=r"Fisher stability $\mathcal{S}_{\mathrm{F}}$")
    ax.fill_between(beta, g_lo, g_hi, color=COLORS["steer"], alpha=0.22,
                    lw=0, label=r"steerability range (compact families)")
    ax.plot(beta, g_rep, color=COLORS["steer"], lw=1.8, ls="-",
            label=r"representative route $\mathcal{G}$")

    ax.text(beta_min, -0.13, r"$\beta_{\mathrm{floor}}$", ha="center",
            va="top", color=COLORS["boundary"], fontsize=9,
            transform=ax.get_xaxis_transform())
    ax.text(1.0, -0.13, r"$\beta=1$", ha="center",
            va="top", color=COLORS["boundary"], fontsize=9,
            transform=ax.get_xaxis_transform())
    ax.text((beta_min + 1.0) / 2, 0.97, r"RSB $\mathcal{N}^*$",
            ha="center", va="top", color="#1f6b35", fontsize=10,
            weight="bold")
    ax.text(1.0 + 0.52 * (beta_max - 1.0), 0.97, "concentrated side",
            ha="center", va="top", color=COLORS["gray"], fontsize=9)
    ax.annotate(
        r"$\mathcal{R}_N$",
        xy=(beta[0], reach[0]),
        xytext=(0.16, 0.90),
        arrowprops=dict(arrowstyle="->", color=COLORS["reach"], lw=1.1),
        color=COLORS["reach"],
        fontsize=9,
        ha="left",
        va="center",
    )

    ax.set_xlim(0.0, beta_max * 1.03)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel(r"$\beta$")
    ax.set_ylabel("qualitative trend")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22),
              ncol=2, fontsize=9, frameon=False)
    style_axes(ax)


def save_standalone(
    outdir: Path,
    dpi: int,
    beta_min: float,
    gamma: float,
) -> None:
    # Fig. 1 is printed at 52 mm high: use a near-print-size canvas so
    # eight-point labels survive the manuscript's image scaling.
    with plt.rc_context({"font.size": 8, "axes.labelsize": 9,
                         "xtick.labelsize": 8, "ytick.labelsize": 8}):
        fig, ax = plt.subplots(figsize=(2.75, 2.05))
        fig.subplots_adjust(left=.16, right=.98, bottom=.37, top=.97)
        plot_tradeoff_curves(ax, beta_min=beta_min, gamma=gamma, legend_below=True)
        fig.savefig(outdir / "reach_sensitivity_curves.png", dpi=dpi)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    plot_tradeoff_curves_extended(ax, beta_min=beta_min, gamma=2.0)
    fig.savefig(outdir / "reach_sensitivity_curves_extended.png", dpi=dpi,
                bbox_inches="tight")
    plt.close(fig)

    with plt.rc_context({"font.size": 8, "axes.labelsize": 9,
                         "xtick.labelsize": 8, "ytick.labelsize": 8}):
        fig, ax = plt.subplots(figsize=(3.40, 2.05))
        fig.subplots_adjust(left=.14, right=.87, bottom=.20, top=.96)
        plot_pareto_projection(ax, beta_min=beta_min, gamma=gamma)
        fig.savefig(outdir / "toy_pareto_projection.png", dpi=dpi)
        plt.close(fig)

    save_tail_channel_consistency(outdir, dpi)


def save_tail_channel_consistency(outdir: Path, dpi: int) -> None:
    """Truth-known illustration of the tail-channel Fisher relations.

    Deterministic quadrature (rstlib.core.tail_channel); the rows are also
    written as CSV next to the figure so the plotted numbers are auditable.
    """
    from rstlib.core.io_utils import write_csv
    from rstlib.core.tail_channel import tail_channel_consistency
    from rstlib.analysis.plot_fisher_estimators import plot_tail_channel

    rows = tail_channel_consistency()
    write_csv(outdir / "tail_channel_consistency.csv", rows)
    plot_tail_channel(rows, outdir, dpi=dpi)


def save_combined_panel(
    outdir: Path,
    dpi: int,
    beta_min: float,
    gamma: float,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.7), constrained_layout=True)
    plot_tradeoff_curves(axes[0], beta_min=beta_min, gamma=gamma, panel_label="(a)")
    plot_pareto_projection(axes[1], beta_min=beta_min, gamma=gamma, panel_label="(b)")
    fig.suptitle(
        "Reach--sensitivity trade-off and toy Pareto-front projection",
        fontsize=12,
        weight="bold",
    )
    fig.savefig(outdir / "reach_sensitivity_pareto_panel.png", dpi=dpi)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate schematic reach-sensitivity Pareto figures.",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=DEFAULT_OUTDIR,
        help=f"Output directory (default: {DEFAULT_OUTDIR})",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=600,
        help="PNG resolution in dots per inch (default: 600).",
    )
    parser.add_argument(
        "--beta-min",
        type=float,
        default=0.28,
        help="Toy lower RSB boundary beta_min (default: 0.28).",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=2.5,
        help="Toy Fisher scaling exponent gamma (default: 2.5).",
    )
    parser.add_argument(
        "--combined-panel",
        action="store_true",
        help="Also write the optional combined projection, which the manuscript does not use.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family": "serif", "mathtext.fontset": "stix"}):
        save_standalone(args.outdir, args.dpi, args.beta_min, args.gamma)
        if args.combined_panel:
            save_combined_panel(args.outdir, args.dpi, args.beta_min, args.gamma)
    print(f"Wrote figures to {args.outdir}")


if __name__ == "__main__":
    main()
