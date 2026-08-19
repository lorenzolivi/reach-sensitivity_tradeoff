"""Pooled time-scale spectra overlays from archived raw spectra (exp1 rnn).

Worked example of the artifact contract: produced from persisted artifacts
alone -- ``strategy_spectra.npz`` (raw pooled tau spectra archived per
trajectory block) plus ``strategy_selection.csv`` (selected operating
points).  Nothing here imports experiment code or torch; rerunning the
experiment is not required to change this figure because its inputs are
already archived.

Precondition: a run in which comparison trajectories actually executed.
Calibration-only runs and gate-blocked (unresolved) smokes archive no block
spectra by design, and this module then reports what is missing instead of
rendering.

Not wired into the ``plot.py`` dispatch on purpose: it documents the recipe
for one-off/manuscript-support figures.  Usage:

    python -m rstlib.analysis.plot_spectra_overlay results/exp1_smoke/rnn

Writes ``spectra_overlay.png`` into the run directory (override with
``--output-dir``).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from rstlib.analysis.plotting import DPI_COMPLEX, read_csv, save_png, style_axes


def _ccdf(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.sort(values[np.isfinite(values) & (values > 0.0)])
    if x.size == 0:
        return np.array([]), np.array([])
    return x, 1.0 - np.arange(x.size) / x.size


def _grouped_blocks(archive: "np.lib.npyio.NpzFile") -> dict:
    """keys strategy/condition/mode/seedN/trajN/blockNNNN -> nested groups."""
    groups: dict[tuple[str, str, str], dict[int, list[str]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for key in archive.files:
        parts = key.split("/")
        if len(parts) != 6 or not parts[5].startswith("block"):
            continue  # baseline/... entries and any future layouts
        strategy, condition, mode = parts[0], parts[1], parts[2]
        block = int(parts[5].removeprefix("block"))
        groups[(strategy, condition, mode)][block].append(key)
    return groups


def plot(run_dir: Path, output_dir: Path, dpi: int | None = None) -> list[Path]:
    import matplotlib.pyplot as plt

    run_dir, output_dir = Path(run_dir), Path(output_dir)
    archive_path = run_dir / "strategy_spectra.npz"
    if not archive_path.is_file():
        raise FileNotFoundError(
            f"{archive_path} (raw spectra are archived by comparison-phase "
            "runs; calibration-only runs do not simulate strategy trajectories)"
        )
    archive = np.load(archive_path)
    groups = _grouped_blocks(archive)
    if not groups:
        raise FileNotFoundError(
            f"no trajectory-block spectra in {archive_path}: the run archived "
            "baseline laws only, i.e. comparison trajectories never executed "
            "(gate-blocked/unresolved smoke or calibration-only run)"
        )

    selected_beta: dict[str, float] = {}
    selection_path = run_dir / "strategy_selection.csv"
    if selection_path.is_file():
        for row in read_csv(selection_path):
            try:
                selected_beta[str(row["strategy"])] = float(row["beta"])
            except (KeyError, TypeError, ValueError):
                continue

    strategies = sorted({strategy for strategy, _, _ in groups})
    modes = sorted({mode for _, _, mode in groups})
    fig, axes = plt.subplots(
        len(strategies), len(modes),
        figsize=(4.2 * len(modes), 3.4 * len(strategies)),
        squeeze=False,
    )
    for i, strategy in enumerate(strategies):
        for j, mode in enumerate(modes):
            ax = axes[i][j]
            conditions = sorted(
                c for (s, c, m) in groups if s == strategy and m == mode
            )
            for condition in conditions:
                blocks = groups[(strategy, condition, mode)]
                first, last = min(blocks), max(blocks)
                for block, style in ((first, "--"), (last, "-")):
                    pooled = np.concatenate(
                        [np.asarray(archive[k], dtype=float) for k in blocks[block]]
                    )
                    x, ccdf = _ccdf(pooled)
                    if x.size:
                        ax.loglog(
                            x, ccdf, style, linewidth=1.2, alpha=0.85,
                            label=f"{condition} block {block:d}",
                        )
            beta = selected_beta.get(strategy)
            if beta is not None and np.isfinite(beta) and beta > 0:
                xs = np.array(ax.get_xlim())
                if xs[1] > xs[0] > 0:
                    ref = (xs / xs[0]) ** (-beta)
                    ax.loglog(
                        xs, ref, ":", color="gray", linewidth=1.0,
                        label=rf"slope $-\beta_{{sel}}={beta:.3g}$",
                    )
            ax.set_title(f"{strategy} / controller {mode}")
            ax.set_xlabel(r"pooled time scale $\tau$")
            ax.set_ylabel(r"CCDF")
            ax.legend(fontsize=6, frameon=False)
            style_axes(ax)
    fig.suptitle("Archived pooled spectra: first vs last block", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return [save_png(fig, output_dir / "spectra_overlay.png", dpi or DPI_COMPLEX)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--dpi", type=int, default=None)
    args = parser.parse_args()
    for path in plot(args.run_dir, args.output_dir or args.run_dir, args.dpi):
        print(f"[ok] {path}")


if __name__ == "__main__":
    main()
