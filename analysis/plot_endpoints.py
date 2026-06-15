"""V3 figure: endpoint reductions (Fisher determinant / Lyapunov exponent)."""

from __future__ import annotations

from pathlib import Path

from analysis.plotting import COLORS, DPI_COMPLEX, read_csv, save_png, style_axes
import matplotlib.pyplot as plt


def plot(results_dir: Path, fig_dir: Path, dpi: int | None = None) -> list[Path]:
    dpi = dpi or DPI_COMPLEX
    rows = read_csv(results_dir / "endpoint_diagnostics.csv")
    rows.sort(key=lambda r: r["beta"])
    beta = [r["beta"] for r in rows]
    det_f = [r["det_f_tail_surrogate"] for r in rows]
    lam = [r["lambda_hat_surrogate"] for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3), constrained_layout=True)

    # Lower endpoint: Fisher determinant diverges as beta -> beta_min.
    axL = axes[0]
    axL.plot(beta, det_f, color=COLORS["stability"], lw=2.4, marker="o", ms=4)
    axL.set_yscale("log")
    axL.set_xlabel(r"spectral exponent $\beta$")
    axL.set_ylabel(r"$\det F$ surrogate (log)")
    axL.set_title("Lower endpoint $\\to$ Fisher EoC ($\\det F\\to\\infty$)",
                  loc="left", fontsize=10.5, weight="bold")
    axL.annotate("broadening edge", xy=(beta[0], det_f[0]),
                 xytext=(beta[0] + 0.2, det_f[0] * 0.5),
                 arrowprops=dict(arrowstyle="->", color=COLORS["boundary"], lw=1),
                 color=COLORS["boundary"], fontsize=8.5)
    style_axes(axL)

    # Upper endpoint: largest Lyapunov exponent -> 0 as beta -> 1.
    axR = axes[1]
    axR.plot(beta, lam, color=COLORS["reach"], lw=2.4, marker="s", ms=4)
    axR.axhline(0.0, color=COLORS["boundary"], ls="--", lw=1.2)
    axR.axvline(1.0, color=COLORS["gray"], ls=":", lw=1.0)
    axR.set_xlabel(r"spectral exponent $\beta$")
    axR.set_ylabel(r"$\hat\Lambda$ surrogate")
    axR.set_title("Upper endpoint $\\to$ Lyapunov EoC ($\\Lambda\\to 0$)",
                  loc="left", fontsize=10.5, weight="bold")
    style_axes(axR)

    fig.suptitle("Endpoint reductions (V3)", fontsize=12, weight="bold", x=0.01, ha="left")
    return [save_png(fig, fig_dir / "v3_endpoint_reductions.png", dpi)]
