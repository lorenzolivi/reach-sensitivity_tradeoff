#!/usr/bin/env python3
"""Figure/analysis dispatcher for the reach--sensitivity validation.

Called by ``plot_all.sh``. Reads the artifacts that ``run.py`` wrote under
``results/<experiment>_<profile>/<modality>/`` and renders the figures back into
that same folder. It never regenerates data. Figures are PNG at >=400 dpi (600
for complex multi-panel/scatter figures; override with --dpi).
"""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path

from rstlib.core.io_utils import experiment_run_name


# (experiment, modality) -> plot module (None = nothing to plot for that cell).
PLOTTERS = {
    ("exp1", "theory"): "rstlib.analysis.plot_robustness",
    ("exp1", "rnn"): "rstlib.analysis.plot_robustness",
    ("exp2", "theory"): "rstlib.analysis.plot_front",
    ("exp2", "rnn"): "rstlib.analysis.plot_controlled",
    ("exp3", "theory"): "rstlib.analysis.plot_endpoints",
    ("emergent", "rnn"): "rstlib.analysis.plot_emergent",
}

EXPERIMENTS = sorted({exp for exp, _ in PLOTTERS} | {"exp3"})


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment", required=True, choices=EXPERIMENTS)
    p.add_argument("--modality", default="theory", choices=("theory", "rnn"))
    p.add_argument("--profile", default="smoke", choices=("smoke", "full"))
    p.add_argument("--results-root", default="results")
    p.add_argument(
        "--run-role",
        default="standard",
        choices=("standard", "power_pilot"),
        help="Select the standard artifacts or the disjoint Exp1 power pilot.",
    )
    p.add_argument("--dpi", type=int, default=None, help="Override DPI (default 400/600).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    key = (args.experiment, args.modality)
    try:
        run_name = experiment_run_name(
            args.experiment,
            args.profile,
            power_pilot=args.run_role == "power_pilot",
        )
    except ValueError as error:
        raise SystemExit(str(error)) from error
    run_dir = Path(args.results_root) / run_name / args.modality

    if key not in PLOTTERS:
        print(f"[skip] no plotter for {args.experiment}/{args.modality}")
        return
    if not run_dir.exists():
        print(f"[skip] no artifacts at {run_dir}; run rst.sh first")
        return

    module = importlib.import_module(PLOTTERS[key])
    try:
        paths = module.plot(run_dir, run_dir, args.dpi)
    except FileNotFoundError as exc:
        print(f"[skip] {args.experiment}/{args.modality}: missing artifact ({exc})")
        return
    for path in paths:
        print(f"[ok] {args.experiment}/{args.modality}/{args.profile} -> {path}")


if __name__ == "__main__":
    main()
