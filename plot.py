#!/usr/bin/env python3
"""Figure/analysis dispatcher for the reach--sensitivity validation.

Called by ``plot_all.sh``. Reads the artifacts that ``run.py`` wrote under
the named experiment folders and renders the figures back into
that same folder. It never regenerates data. Figures are PNG at >=400 dpi (600
for complex multi-panel/scatter figures; override with --dpi).
"""

from __future__ import annotations

import argparse
import importlib
import os
from pathlib import Path

from rstlib.core.io_utils import decoupling_run_name, experiment_run_name, resolve_navigation_run


EXPERIMENT_ALIASES = {
    "decoupling": "exp0",
    "maintenance": "exp1",
    "navigation": "exp2",
}


PLOTTERS = {
    ("exp1", "rnn"): "rstlib.analysis.plot_rnn_response",
    ("exp2", "rnn"): "rstlib.analysis.plot_rnn_navigation",
}


def navigation_stage(value: str) -> str:
    if value in {"coverage", "measurement", "scaling", "audit"}:
        raise argparse.ArgumentTypeError(f"navigation stage {value!r} is retired from the Exp3 pipeline")
    return value


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment", required=True,
                   choices=("decoupling", "maintenance", "navigation", "exp0", "exp1", "exp2"),
                   help="Semantic experiment name; exp0/exp1/exp2 retain their historical meanings.")
    p.add_argument("--modality", default="rnn", choices=("rnn",))
    p.add_argument("--profile", default="smoke", choices=("smoke", "full"))
    p.add_argument("--results-root", default="results")
    p.add_argument("--dataset", default="synthetic", choices=("synthetic",))
    p.add_argument("--decoupling-source", type=Path,
                   help="Select an explicit saved decoupling archive when several exist.")
    p.add_argument("--run-role", default="standard", choices=("standard", "rnn_arm"),
                   help="Maintenance RNN analysis is the default for exp1.")
    p.add_argument("--dpi", type=int, default=None,
                   help="Override maintenance/navigation DPI (default 400/600); decoupling uses fixed resolutions.")
    p.add_argument("--navigation-stage", default="plan", type=navigation_stage,
                   choices=("plan", "pilot", "readout", "reach", "fiber", "precision", "exchange", "mechanism", "development", "freeze", "validation"))
    return p.parse_args()


def resolve_decoupling_run(results_root, profile, dataset, *, source=None):
    """Find one physical saved bank without choosing between distinct archives."""
    if source is not None:
        selected = Path(source)
        if not (selected / "windows.csv").is_file():
            raise ValueError(f"decoupling source has no windows.csv: {selected}")
        return selected.resolve()
    canonical = decoupling_run_name(profile, dataset)
    legacy = canonical.replace("exp1_decoupling", "rnn_decoupling", 1)
    root = Path(results_root)
    candidates = [root / canonical, *root.glob(f"{canonical}_*"), *root.glob(f"{legacy}_*")]
    archives = {candidate.resolve() for candidate in candidates if (candidate / "windows.csv").is_file()}
    if len(archives) != 1:
        raise ValueError(
            f"found {len(archives)} decoupling {dataset}/{profile} archives; "
            "set --decoupling-source or X_DECOUPLING_SOURCE to the intended run directory"
        )
    return archives.pop()


def resolve_maintenance_run(root, profile):
    canonical = Path(root) / experiment_run_name("exp1", profile, rnn_arm=True, dataset="synthetic") / "rnn"
    legacy = Path(root) / f"exp1_rnn_{profile}" / "rnn"
    if canonical.exists() and legacy.exists() and canonical.resolve() != legacy.resolve():
        raise ValueError(f"ambiguous maintenance archives: {canonical} and {legacy}")
    return canonical if canonical.exists() or not legacy.exists() else legacy


def main() -> None:
    args = parse_args()
    args.experiment = EXPERIMENT_ALIASES.get(args.experiment, args.experiment)
    key = (args.experiment, args.modality)
    navigation = args.experiment == "exp2"
    decoupling = args.experiment == "exp0"
    if (navigation or decoupling) and args.run_role != "standard":
        raise SystemExit("--run-role rnn_arm applies to maintenance (historical exp1) only")
    if args.dpi is not None and args.dpi <= 0:
        raise SystemExit("--dpi must be a positive integer")
    source = getattr(args, "decoupling_source", None)
    if source is not None and not decoupling:
        raise SystemExit("--decoupling-source applies to decoupling only")
    if decoupling:
        if args.dpi is not None:
            raise SystemExit("decoupling uses fixed figure resolutions; --dpi applies to maintenance/navigation")
        try:
            run_dir = resolve_decoupling_run(
                args.results_root, args.profile, args.dataset,
                source=source or os.environ.get("X_DECOUPLING_SOURCE"),
            )
        except ValueError as error:
            raise SystemExit(str(error)) from error
        module = importlib.import_module("rstlib.analysis.plot_rnn_decoupling")
        module.main([str(run_dir), "--dataset", args.dataset, "--paper-population"])
        return
    try:
        run_name = experiment_run_name(
            args.experiment, args.profile, rnn_arm=not navigation,
            dataset=args.dataset,
            navigation_stage=args.navigation_stage if navigation else None,
        )
    except ValueError as error:
        raise SystemExit(str(error)) from error
    run_dir = Path(args.results_root) / run_name / args.modality
    if navigation:
        try:
            run_dir = resolve_navigation_run(args.results_root, args.navigation_stage, args.profile)
        except ValueError as error:
            raise SystemExit(str(error)) from error
    else:
        try:
            run_dir = resolve_maintenance_run(args.results_root, args.profile)
        except ValueError as error:
            raise SystemExit(str(error)) from error
    if not run_dir.is_dir():
        raise SystemExit(f"missing experiment archive at {run_dir}; run rst.sh first")
    module = importlib.import_module(PLOTTERS[key])
    paths = module.plot(run_dir, run_dir, args.dpi)
    for path in paths:
        print(f"[ok] {args.experiment}/{args.modality}/{args.profile} -> {path}")


if __name__ == "__main__":
    main()
