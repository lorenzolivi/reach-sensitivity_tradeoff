#!/usr/bin/env python3
"""Generate toy reach-sensitivity and Pareto-front figures.

The figures are schematic. They visualize the one-dimensional
reach-sensitivity band by sweeping beta in (beta_min, 1), using
simple monotone toy laws consistent with the manuscript:

  R_N(beta) ~ 1 / beta,
  S_F(beta) ~ beta^gamma,
  G(beta) ~ beta / (beta + beta_0),
  M_L(beta) = 1 - beta.

Outputs are PNG files at 400 dpi by default.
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

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTDIR = ROOT / "latex" / "figures"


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

    reach = 0.08 + 0.88 * normalized(np.minimum(q["reach"], np.quantile(q["reach"], 0.985)))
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
        -0.13,
        r"$\beta_{\min}$",
        ha="center",
        va="top",
        color=COLORS["boundary"],
        fontsize=9,
        transform=ax.get_xaxis_transform(),
    )
    ax.text(
        1.0,
        -0.13,
        r"$1$",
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
        fontsize=10,
        weight="bold",
    )

    ax.annotate(
        "broader spectra\nmore reach",
        xy=(0.12, 0.85),
        xytext=(0.34, 0.68),
        arrowprops=dict(arrowstyle="->", color=COLORS["reach"], lw=1),
        color=COLORS["reach"],
        fontsize=8.5,
        ha="center",
    )
    ax.annotate(
        "more Fisher-stable\nand steerable",
        xy=(0.82, 0.63),
        xytext=(0.62, 0.30),
        arrowprops=dict(arrowstyle="->", color=COLORS["stability"], lw=1),
        color=COLORS["stability"],
        fontsize=8.5,
        ha="center",
    )

    ax.set_xlim(0.0, 1.06)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel(r"spectral exponent $\beta$")
    ax.set_ylabel("normalized schematic value")
    title = "Quantities along the RSB"
    if panel_label:
        title = f"{panel_label} {title}"
    ax.set_title(title, loc="left", fontsize=11, weight="bold")
    if legend_below:
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20),
                  ncol=3, frameon=False, fontsize=8.5,
                  handlelength=1.8, columnspacing=1.4)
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
        xytext=(0.23, 0.70),
        arrowprops=dict(arrowstyle="->", color=COLORS["reach"], lw=1),
        color=COLORS["reach"],
        fontsize=8.5,
        ha="center",
    )
    ax.annotate(
        "higher Fisher stability\nlower reach",
        xy=(x_vis[-60], y_vis[-60]),
        xytext=(0.72, 0.28),
        arrowprops=dict(arrowstyle="->", color=COLORS["stability"], lw=1),
        color=COLORS["stability"],
        fontsize=8.5,
        ha="center",
    )

    ax.text(
        x_vis[0] + 0.045,
        y_vis[0] - 0.045,
        r"$\beta_{\min}$",
        ha="left",
        va="top",
        color=COLORS["boundary"],
        fontsize=9,
    )
    ax.text(
        x_vis[-1] - 0.04,
        y_vis[-1] + 0.06,
        r"$\beta\to1$",
        ha="right",
        va="bottom",
        color=COLORS["boundary"],
        fontsize=9,
    )
    ax.text(
        0.44,
        0.55,
        r"$R_N\asymp\mathcal{S}_{\mathrm{F}}^{-1/\gamma}$",
        color=COLORS["gray"],
        fontsize=10,
        rotation=-28,
        ha="center",
    )

    cbar = plt.colorbar(scatter, ax=ax, fraction=0.046, pad=0.02)
    cbar.set_label(r"$\beta$", rotation=0, labelpad=8)
    cbar.ax.tick_params(labelsize=8)

    ax.set_xlim(-0.04, 1.04)
    ax.set_ylim(-0.04, 1.05)
    ax.set_xlabel(r"Fisher stability $\mathcal{S}_{\mathrm{F}}$ (normalized)")
    ax.set_ylabel(r"log-reach $R_N$ (normalized)")
    title = "2D toy Pareto projection"
    if panel_label:
        title = f"{panel_label} {title}"
    ax.set_title(title, loc="left", fontsize=11, weight="bold")
    style_axes(ax)


def save_standalone(
    outdir: Path,
    dpi: int,
    beta_min: float,
    gamma: float,
) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    plot_tradeoff_curves(ax, beta_min=beta_min, gamma=gamma, legend_below=True)
    fig.savefig(outdir / "reach_sensitivity_curves.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.2, 4.2), constrained_layout=True)
    plot_pareto_projection(ax, beta_min=beta_min, gamma=gamma)
    fig.savefig(outdir / "toy_pareto_projection.png", dpi=dpi)
    plt.close(fig)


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
        default=400,
        help="PNG resolution in dots per inch (default: 400).",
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
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    save_standalone(args.outdir, args.dpi, args.beta_min, args.gamma)
    save_combined_panel(args.outdir, args.dpi, args.beta_min, args.gamma)
    print(f"Wrote figures to {args.outdir}")


if __name__ == "__main__":
    main()
