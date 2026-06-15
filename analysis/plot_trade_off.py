"""V1 figure: susceptibility decoupling (steerability vs Fisher information)."""

from __future__ import annotations

from pathlib import Path

from analysis.plotting import COLORS, DPI_SIMPLE, read_csv, read_json, save_png, style_axes
import matplotlib.pyplot as plt


def plot(results_dir: Path, fig_dir: Path, dpi: int | None = None) -> list[Path]:
    dpi = dpi or DPI_SIMPLE
    rows = read_csv(results_dir / "trade_off_decoupling.csv")
    rows.sort(key=lambda r: r["beta"])
    beta = [r["beta"] for r in rows]
    steer = [r["steerability"] for r in rows]
    fisher = [r["fisher_information"] for r in rows]

    fig, ax = plt.subplots(figsize=(6.4, 4.3))
    ax.plot(beta, steer, color=COLORS["steer"], lw=2.4, marker="o", ms=4,
            label=r"steerability $\mathcal{G}=\|\nabla_\omega\beta\|$")
    ax.set_xlabel(r"spectral exponent $\beta$")
    ax.set_ylabel(r"steerability $\mathcal{G}$", color=COLORS["steer"])
    ax.tick_params(axis="y", labelcolor=COLORS["steer"])
    ax.set_ylim(bottom=0.0)

    ax2 = ax.twinx()
    ax2.plot(beta, fisher, color=COLORS["stability"], lw=2.4, marker="s", ms=4,
             label=r"Fisher information $\mathcal{I}(\beta)=\beta^{-\gamma}$")
    ax2.set_yscale("log")
    ax2.set_ylabel(r"Fisher information $\mathcal{I}(\beta)$ (log)", color=COLORS["stability"])
    ax2.tick_params(axis="y", labelcolor=COLORS["stability"])
    ax2.spines["top"].set_visible(False)

    ax.annotate("broadening edge\n$\\mathcal{G}\\to 0,\\ \\mathcal{I}\\to\\infty$",
                xy=(beta[0], steer[0]), xytext=(beta[0] + 0.18, steer[0] + 0.15 * (max(steer) - min(steer) + 1e-9)),
                arrowprops=dict(arrowstyle="->", color=COLORS["boundary"], lw=1),
                color=COLORS["boundary"], fontsize=8.5, ha="left")

    summary = read_json(results_dir / "summary.json")
    held = summary.get("decoupling_holds")
    ax.set_title(f"Susceptibility decoupling (V1) — decoupling_holds={held}",
                 loc="left", fontsize=11, weight="bold")
    style_axes(ax)

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper center",
              bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False, fontsize=8.5)

    return [save_png(fig, fig_dir / "v1_decoupling.png", dpi)]
