#!/usr/bin/env python3
"""Analysis + plotting entry point (separate from data generation).

This stage only READS the per-run folder results/<experiment>_<modality>_<profile>/ and
renders figures into that same folder (data and figures live together). It never
runs an experiment, so it is fast and local. Generate data first, then plot:

    python run.py     --experiment front --modality theory --profile full
    python analyze.py --experiment front --modality theory --profile full

Figures are PNG at >=400 dpi; complex figures (scatter/colorbar/multi-panel)
default to 600 dpi. Override with --dpi.
"""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path


PLOTTERS = {
    "trade_off": "analysis.plot_trade_off",
    "front": "analysis.plot_front",
    "endpoints": "analysis.plot_endpoints",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment",
        required=True,
        choices=sorted(PLOTTERS) + ["all"],
        help="Which experiment's artifacts to plot (or 'all').",
    )
    parser.add_argument("--profile", default="smoke", choices=("smoke", "pilot", "full"))
    parser.add_argument(
        "--modality",
        default="theory",
        choices=("theory", "rnn"),
        help="'theory' plots the validated analytic runs; 'rnn' is only for legacy/quarantined artifacts.",
    )
    parser.add_argument("--results-root", default="results")
    parser.add_argument(
        "--dpi",
        type=int,
        default=None,
        help="Override DPI for all figures (default: 400 simple / 600 complex).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    experiments = sorted(PLOTTERS) if args.experiment == "all" else [args.experiment]

    for experiment in experiments:
        run_name = f"{experiment}_{args.modality}_{args.profile}"
        run_dir = Path(args.results_root) / run_name
        if not run_dir.exists():
            print(f"[skip] no artifacts for {run_name} ({run_dir}); run.py first")
            continue
        # Figures live alongside the data, in the same per-run folder.
        module = importlib.import_module(PLOTTERS[experiment])
        try:
            paths = module.plot(run_dir, run_dir, args.dpi)
        except FileNotFoundError as exc:
            print(f"[skip] {run_name}: missing artifact ({exc})")
            continue
        for path in paths:
            print(f"[ok] {run_name} -> {path}")


if __name__ == "__main__":
    main()
