"""Analytic endpoint-reduction figure (scalar Fisher / closure surrogate)."""

from __future__ import annotations

from pathlib import Path

from rstlib.analysis.plotting import COLORS, DPI_COMPLEX, read_csv, save_png, style_axes
import matplotlib.pyplot as plt


def plot(results_dir: Path, fig_dir: Path, dpi: int | None = None) -> list[Path]:
    dpi = dpi or DPI_COMPLEX
    rows = read_csv(results_dir / "endpoint_diagnostics.csv")
    rows.sort(key=lambda r: r["beta"])
    beta = [r["beta"] for r in rows]
    fisher = [r["scalar_fisher_information"] for r in rows]
    chi = [r["chi_max_closure_surrogate"] for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3), constrained_layout=True)

    # Lower endpoint: the uncapped scalar Fisher response is boundary-seeking.
    axL = axes[0]
    axL.plot(beta, fisher, color=COLORS["stability"], lw=2.4, marker="o", ms=4)
    axL.set_yscale("log")
    axL.set_xlabel(r"spectral exponent $\beta$")
    axL.set_ylabel(r"scalar $\mathcal{I}(\beta)$ (log)")
    axL.set_title("Lower endpoint: uncapped scalar Fisher criterion",
                  loc="left", fontsize=10.5, weight="bold")
    axL.annotate("broadening edge", xy=(beta[0], fisher[0]),
                 xytext=(beta[0] + 0.2, fisher[0] * 0.5),
                 arrowprops=dict(arrowstyle="->", color=COLORS["boundary"], lw=1),
                 color=COLORS["boundary"], fontsize=8.5)
    style_axes(axL)

    # Upper endpoint: largest Lyapunov exponent -> 0 as beta -> 1.
    axR = axes[1]
    axR.plot(beta, chi, color=COLORS["reach"], lw=2.4, marker="s", ms=4)
    axR.axhline(0.0, color=COLORS["boundary"], ls="--", lw=1.2)
    axR.axvline(1.0, color=COLORS["gray"], ls=":", lw=1.0)
    axR.set_xlabel(r"spectral exponent $\beta$")
    axR.set_ylabel(r"$\chi_{\max}$ closure surrogate")
    axR.set_title("Upper endpoint: one-coordinate Lyapunov closure",
                  loc="left", fontsize=10.5, weight="bold")
    style_axes(axR)

    fig.suptitle("Analytic endpoint reductions", fontsize=12, weight="bold", x=0.01, ha="left")
    return [save_png(fig, fig_dir / "endpoint_reductions.png", dpi)]
