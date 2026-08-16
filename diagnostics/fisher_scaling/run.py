#!/usr/bin/env python3
"""Independently check the Fisher-scaling bracket used in the manuscript.

This diagnostic is intentionally separate from the main exp1/exp2/exp3
validation grid.  It numerically evaluates the appendix's improper integrals,
fits their broadening-edge exponents, checks quadrature convergence, and writes
CSV/JSON artifacts plus a high-resolution figure.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import tempfile

from diagnostics.fisher_scaling.model import evaluate_fisher_scaling_bracket
from rstlib.core.io_utils import ensure_dir, write_csv, write_json


DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent


def _parse_a_values(raw: str) -> tuple[float, ...]:
    try:
        values = tuple(float(item.strip()) for item in raw.split(",") if item.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("a-values must be comma-separated numbers") from exc
    if not values or any(not 0.0 <= value <= 1.0 for value in values):
        raise argparse.ArgumentTypeError("a-values must be nonempty and lie in [0, 1]")
    return values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Destination for CSV, JSON, and PNG artifacts.",
    )
    parser.add_argument("--a-values", type=_parse_a_values, default=(0, 0.25, 0.5, 0.75, 1))
    parser.add_argument("--beta-min", type=float, default=1.0e-4)
    parser.add_argument("--beta-max", type=float, default=2.0e-1)
    parser.add_argument("--fit-beta-max", type=float, default=1.0e-2)
    parser.add_argument("--num-beta", type=int, default=60)
    parser.add_argument("--cutoff", type=float, default=1.0, help="Tail cutoff M.")
    parser.add_argument("--coarse-points", type=int, default=5_001)
    parser.add_argument("--fine-points", type=int, default=50_001)
    parser.add_argument("--u-max", type=float, default=50.0)
    parser.add_argument("--gamma-tolerance", type=float, default=1.0e-2)
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument("--no-plot", action="store_true")
    return parser.parse_args()


def _plot(result: dict[str, object], output_dir: Path, dpi: int) -> Path:
    os.environ.setdefault("XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "rsb_analysis_cache"))
    import numpy as np

    from rstlib.analysis.plotting import COLORS, save_png, style_axes
    import matplotlib.pyplot as plt

    curve_rows = result["curve_rows"]
    fit_rows = result["fit_rows"]
    config = result["config"]

    fig, (ax_curve, ax_gamma) = plt.subplots(1, 2, figsize=(10.5, 4.1))
    colors = plt.cm.viridis(np.linspace(0.08, 0.9, len(fit_rows)))

    for color, fit in zip(colors, fit_rows):
        a = float(fit["a"])
        rows = [row for row in curve_rows if float(row["a"]) == a]
        betas = np.asarray([float(row["beta"]) for row in rows])
        moments = np.asarray([float(row["score_moment"]) for row in rows])
        ax_curve.loglog(
            betas,
            moments,
            color=color,
            lw=1.8,
            label=rf"$a={a:g}$, $\widehat{{\gamma}}={float(fit['gamma_hat']):.3f}$",
        )

    ax_curve.axvspan(
        float(config["beta_min"]),
        float(config["fit_beta_max"]),
        color=COLORS["band"],
        alpha=0.55,
        zorder=0,
        label="fit window",
    )
    ax_curve.set_xlabel(r"spectral exponent $\beta$")
    ax_curve.set_ylabel(r"tail score moment $J_a(\beta)$")
    ax_curve.set_title("Numerical broadening-edge scaling")
    ax_curve.legend(frameon=False, fontsize=8)
    style_axes(ax_curve)

    a_values = np.asarray([float(row["a"]) for row in fit_rows])
    expected = np.asarray([float(row["expected_gamma"]) for row in fit_rows])
    estimated = np.asarray([float(row["gamma_hat"]) for row in fit_rows])
    ax_gamma.axhspan(2.0, 3.0, color=COLORS["band"], alpha=0.8, label=r"bracket $[2,3]$")
    ax_gamma.plot(a_values, expected, color=COLORS["boundary"], lw=1.8, label=r"prediction $3-a$")
    ax_gamma.scatter(a_values, estimated, color=COLORS["reach"], s=38, zorder=3, label=r"numerical $\widehat{\gamma}$")
    ax_gamma.set_xlabel(r"tail-prefactor exponent $a$")
    ax_gamma.set_ylabel(r"fitted exponent $\widehat{\gamma}$")
    ax_gamma.set_xlim(-0.04, 1.04)
    ax_gamma.set_ylim(1.9, 3.1)
    ax_gamma.set_title("Recovered scaling bracket")
    ax_gamma.legend(frameon=False, fontsize=8)
    style_axes(ax_gamma)

    fig.suptitle(
        "Fisher-scaling consistency diagnostic",
        fontsize=12,
        y=1.01,
    )
    fig.tight_layout()
    return save_png(fig, output_dir / "fisher_scaling_diagnostic.png", dpi)


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir
    ensure_dir(output_dir)

    result = evaluate_fisher_scaling_bracket(
        a_values=args.a_values,
        beta_min=args.beta_min,
        beta_max=args.beta_max,
        fit_beta_max=args.fit_beta_max,
        num_beta=args.num_beta,
        cutoff=args.cutoff,
        u_max=args.u_max,
        coarse_points=args.coarse_points,
        fine_points=args.fine_points,
        gamma_tolerance=args.gamma_tolerance,
    )

    write_csv(output_dir / "fisher_scaling_curves.csv", result["curve_rows"])
    write_csv(output_dir / "fisher_scaling_fits.csv", result["fit_rows"])
    write_json(
        output_dir / "summary.json",
        {
            "config": result["config"],
            **result["summary"],
        },
    )
    figure_path = None if args.no_plot else _plot(result, output_dir, args.dpi)

    print("a      gamma_hat   expected   abs_error      R^2")
    for row in result["fit_rows"]:
        print(
            f"{float(row['a']):.2f}   {float(row['gamma_hat']):.6f}   "
            f"{float(row['expected_gamma']):.6f}   "
            f"{float(row['absolute_error']):.3e}   "
            f"{float(row['r_squared']):.9f}"
        )
    summary = result["summary"]
    print(f"max |gamma_hat-(3-a)|: {float(summary['max_gamma_absolute_error']):.3e}")
    print(f"max coarse/fine error: {float(summary['max_grid_relative_error']):.3e}")
    print(f"canonical beta^-2 error: {float(summary['canonical_max_relative_error']):.3e}")
    print(f"artifacts: {output_dir}")
    if figure_path is not None:
        print(f"figure: {figure_path}")
    print(f"scope: {summary['scope']}")


if __name__ == "__main__":
    main()
