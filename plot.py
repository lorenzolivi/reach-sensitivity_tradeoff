#!/usr/bin/env python3
"""Figure/analysis dispatcher for the reach--sensitivity validation.

Called by ``plot_all.sh``. Reads the artifacts that ``run.py`` wrote under
the named experiment folders and renders the figures back into
that same folder. It never regenerates data. Figures are PNG at >=400 dpi (600
for complex multi-panel/scatter figures; override with --dpi).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil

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
    p.add_argument("--dataset", default="synthetic", choices=("synthetic", "electricity"))
    p.add_argument("--preflight", action="store_true", help="Analyze the separate electricity preflight archive.")
    p.add_argument("--decoupling-source", type=Path,
                   help="Select an explicit saved decoupling archive when several exist.")
    p.add_argument("--run-role", default="standard", choices=("standard", "rnn_arm"),
                   help="Maintenance RNN analysis is the default for exp1.")
    p.add_argument("--dpi", type=int, default=None,
                   help="Override maintenance/navigation DPI (default 400/600); decoupling uses fixed resolutions.")
    p.add_argument("--navigation-stage", default="plan", type=navigation_stage,
                   choices=("plan", "pilot", "readout", "reach", "fiber", "precision", "exchange", "mechanism", "development", "freeze", "validation"))
    return p.parse_args()


def resolve_decoupling_run(results_root, profile, dataset, *, preflight=False, source=None):
    """Find one physical saved bank without choosing between distinct archives."""
    if source is not None:
        selected = Path(source)
        if not (selected / "windows.csv").is_file():
            raise ValueError(f"decoupling source has no windows.csv: {selected}")
        return selected.resolve()
    role = "preflight" if preflight else profile
    canonical = decoupling_run_name(profile, dataset).removesuffix(f"_{profile}") + f"_{role}"
    legacy = canonical.replace("exp1_decoupling", "rnn_decoupling", 1)
    root = Path(results_root)
    candidates = [root / canonical, *root.glob(f"{canonical}_*"), *root.glob(f"{legacy}_*")]
    archives = {candidate.resolve() for candidate in candidates if (candidate / "windows.csv").is_file()}
    if len(archives) != 1:
        raise ValueError(
            f"found {len(archives)} decoupling {dataset}/{role} archives; "
            "set --decoupling-source or X_DECOUPLING_SOURCE to the intended run directory"
        )
    return archives.pop()


def export_response_figures(paths, run_dir, destination):
    """Publish returned PNGs; keep their provenance in the run."""
    by_name = {Path(p).name: Path(p) for p in paths}
    names = [f"exp2_rnn_{name}.png" for name in ("responses", "adaptive_commands")]
    if not all(name in by_name for name in names):
        return []
    destination.mkdir(parents=True, exist_ok=True)
    exported = []
    for name in names:
        target = destination/name
        shutil.copyfile(by_name[name], target)
        exported.append(target)
    sources = [Path(run_dir)/name for name in ("resolved_config.json", "source_hashes.json",
               "frozen_predictions.json", "analysis_summary.json")]
    manifest = Path(run_dir)/"exp2_acquisition_maintenance_figure_sources.json"
    manifest.write_text(json.dumps(dict(
        run_directory=str(Path(run_dir).resolve()),
        source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        figure_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in exported},
        scope="Artifact-only PNG publication export; the source run's analysis contract and verdict are unchanged."),
        indent=2, sort_keys=True)+"\n")
    return exported+[manifest]


def main() -> None:
    args = parse_args()
    args.experiment = EXPERIMENT_ALIASES.get(args.experiment, args.experiment)
    key = (args.experiment, args.modality)
    navigation = args.experiment == "exp2"
    decoupling = args.experiment == "exp0"
    preflight = getattr(args, "preflight", False)
    if preflight and (navigation or args.dataset != "electricity" or args.profile != "smoke"):
        raise SystemExit("--preflight requires decoupling or maintenance electricity smoke")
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
                args.results_root, args.profile, args.dataset, preflight=preflight,
                source=source or os.environ.get("X_DECOUPLING_SOURCE"),
            )
        except ValueError as error:
            raise SystemExit(str(error)) from error
        module = importlib.import_module("rstlib.analysis.plot_rnn_decoupling")
        arguments = [str(run_dir), "--dataset", args.dataset]
        if args.dataset == "synthetic":
            arguments.append("--all-neurons")
        module.main(arguments)
        return
    try:
        run_name = experiment_run_name(
            args.experiment, args.profile, rnn_arm=not navigation,
            dataset=args.dataset,
            navigation_stage=args.navigation_stage if navigation else None,
        )
    except ValueError as error:
        raise SystemExit(str(error)) from error
    if preflight:
        run_name = run_name.removesuffix("_smoke") + "_preflight"
    run_dir = Path(args.results_root) / run_name / args.modality
    if navigation:
        try:
            run_dir = resolve_navigation_run(args.results_root, args.navigation_stage, args.profile)
        except ValueError as error:
            raise SystemExit(str(error)) from error
    else:
        # Imported archives may still use the historical command numbering.
        # Selecting between two distinct banks requires moving the unintended
        # one out of this results root, never silently choosing newer spelling.
        legacy_prefix = "exp1_electricity_rnn" if args.dataset == "electricity" else "exp1_rnn"
        legacy = Path(args.results_root) / f"{legacy_prefix}_{args.profile}" / args.modality
        if not preflight and run_dir.exists() and legacy.exists() and run_dir.resolve() != legacy.resolve():
            raise SystemExit(f"ambiguous maintenance archives: {run_dir} and {legacy}; use a results root containing only the intended bank")
        if not preflight and not run_dir.exists() and legacy.exists():
            run_dir = legacy
    if not run_dir.exists():
        print(f"[skip] no artifacts at {run_dir}; run rst.sh first")
        return
    module_path = PLOTTERS[key]
    if not navigation and args.dataset == "electricity":
        module_path = ("rstlib.analysis.plot_rnn_response_electricity_full" if args.profile == "full"
                       else "rstlib.analysis.plot_rnn_response_electricity")
    module = importlib.import_module(module_path)
    try:
        paths = module.plot(run_dir, run_dir, args.dpi)
    except FileNotFoundError as exc:
        print(f"[skip] {args.experiment}/{args.modality}: missing artifact ({exc})")
        return
    # Smoke, previews and other datasets must not overwrite the paper's full-run figures.
    if (key == ("exp1", "rnn") and args.profile == "full"
            and args.dataset == "synthetic" and (args.dpi is None or args.dpi >= 400)):
        paths += export_response_figures(paths, run_dir, Path(__file__).resolve().parent/"latex/figures")
    for path in paths:
        print(f"[ok] {args.experiment}/{args.modality}/{args.profile} -> {path}")


if __name__ == "__main__":
    main()
