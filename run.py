#!/usr/bin/env python3
"""Data-generation dispatcher for the reach--sensitivity validation.

Called by ``rst.sh``. Selects an experiment, a modality, and a profile, builds
the config from ``rstlib.profiles`` (with optional ``--set section.key=value``
overrides from the launcher), runs the experiment, and writes its artifacts to

    results/<experiment>_<profile>/<modality>/

An Experiment 1 calibration-only run instead writes
``results/exp1_calibration_<profile>/<modality>/``.
A disjoint publication-profile power pilot writes
``results/exp1_power_pilot_full/<modality>/``.

The three experiments map one-to-one to the manuscript's three results:
  exp1 : task-preserving command authority of RSB selection versus
         Fisher-critical selection, first canonically and then in DiagGate + AdamW.
  exp2 : the navigable Pareto front (moving along beta on the 2D reach--Fisher
         projection P_{R,S}, slope -1/gamma).
  exp3 : the endpoint reductions (uncapped scalar Fisher response at beta->0;
         Lyapunov marginality under the stated closure at beta->1).
The free-gate ``emergent`` complement is also available.
"""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path

from rstlib.core.io_utils import experiment_run_name, ensure_dir, write_json
from rstlib.profiles import apply_override, load_profile


# (experiment, modality) -> "module:run_callable" (None = not yet implemented).
DISPATCH = {
    ("exp1", "theory"): "rstlib.experiments.robustness",       # canonical prescription comparison
    ("exp1", "rnn"): "rstlib.experiments.robustness_rnn",      # DiagGate + AdamW comparison
    ("exp2", "theory"): "rstlib.experiments.front_theory",     # analytic reach--Fisher front
    ("exp2", "rnn"): "rstlib.experiments.controlled",          # controlled-injection front placement
    ("exp3", "theory"): "rstlib.experiments.endpoints_theory", # analytic endpoint reductions
    ("exp3", "rnn"): None,                          # Fisher-response + Lyapunov estimators (planned)
    ("emergent", "rnn"): "rstlib.experiments.emergent",        # free-gate ecological complement
}

EXPERIMENTS = sorted({exp for exp, _ in DISPATCH})
GENERATED_ARTIFACT_SUFFIXES = {
    ".csv", ".json", ".npy", ".npz", ".pdf", ".png", ".svg"
}


def clear_generated_artifacts(output_dir: Path) -> list[str]:
    """Remove artifacts owned by an earlier run while preserving logs and PIDs."""
    removed = []
    for path in Path(output_dir).iterdir():
        if path.is_file() and path.suffix.lower() in GENERATED_ARTIFACT_SUFFIXES:
            path.unlink()
            removed.append(path.name)
    return sorted(removed)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment", required=True, choices=EXPERIMENTS)
    p.add_argument("--modality", default="theory", choices=("theory", "rnn"))
    p.add_argument("--profile", default="smoke", choices=("smoke", "full"))
    p.add_argument("--output-root", default="results")
    p.add_argument(
        "--set", dest="overrides", action="append", default=[],
        metavar="section.key=value",
        help="Override a profile value (repeatable); e.g. --set controlled.num_beta=8",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    key = (args.experiment, args.modality)
    if key not in DISPATCH:
        supported = ", ".join(f"{e}/{m}" for e, m in sorted(DISPATCH))
        raise SystemExit(f"Unsupported {args.experiment}/{args.modality}. Supported: {supported}")

    module_path = DISPATCH[key]
    config = load_profile(args.profile)
    for spec in args.overrides:
        apply_override(config, spec)
    is_exp1 = args.experiment == "exp1"
    exp1_config = config.get("exp1", {}) if is_exp1 else {}
    calibration_only = bool(
        is_exp1 and exp1_config.get("calibration_only", False)
    )
    power_pilot = bool(
        is_exp1 and exp1_config.get("power_pilot", False)
    )
    calibration_schedule_frozen = bool(
        is_exp1 and exp1_config.get("calibration_schedule_frozen", False)
    )
    confirmatory = bool(is_exp1 and exp1_config.get("confirmatory", False))
    preregistration_frozen = bool(
        is_exp1 and exp1_config.get("preregistration_frozen", False)
    )
    disturbance_mode = str(exp1_config.get("disturbance_calibration_mode", ""))
    command_mode = str(exp1_config.get("command_cadence_calibration_mode", ""))
    command_reference = exp1_config.get("rnn_command_reference_log_displacement")
    try:
        command_reference_ready = float(command_reference) > 0.0
    except (TypeError, ValueError):
        command_reference_ready = False
    if calibration_only and confirmatory:
        raise SystemExit("calibration-only runs cannot be confirmatory")
    if power_pilot and confirmatory:
        raise SystemExit("power-pilot runs cannot be confirmatory")
    if power_pilot and preregistration_frozen:
        raise SystemExit("the power pilot must precede the confirmatory freeze")
    if confirmatory and args.profile != "full":
        raise SystemExit("Experiment 1 confirmatory runs require the full profile")
    if (
        is_exp1 and args.profile == "full"
        and not calibration_only
        and not power_pilot
        and not confirmatory
    ):
        raise SystemExit("an Exp1 full run must declare calibration, power-pilot, or confirmatory role")
    if calibration_only and preregistration_frozen:
        raise SystemExit("the final preregistration freeze blocks recalibration")
    if calibration_only and calibration_schedule_frozen:
        raise SystemExit(
            "unfreeze calibration_schedule_frozen before rerunning Experiment 1 "
            "calibration"
        )
    if calibration_only and (
        disturbance_mode != "calibrate" or command_mode != "calibrate"
    ):
        raise SystemExit("calibration-only runs require both calibration modes")
    if power_pilot and not calibration_schedule_frozen:
        raise SystemExit(
            "the Experiment 1 power pilot is blocked until the publication "
            "calibration is reviewed and calibration_schedule_frozen is true"
        )
    if power_pilot and (
        disturbance_mode != "frozen" or command_mode != "frozen"
    ):
        raise SystemExit("the power pilot requires both reviewed frozen schedules")
    if power_pilot and not command_reference_ready:
        raise SystemExit(
            "the power pilot requires the reviewed strategy-blind command "
            "reference displacement"
        )
    if confirmatory and (
        not calibration_schedule_frozen or not preregistration_frozen
    ):
        raise SystemExit(
            "the Experiment 1 confirmatory run is blocked until both the "
            "calibration schedule and final preregistration are frozen"
        )
    if confirmatory and (
        disturbance_mode != "frozen" or command_mode != "frozen"
    ):
        raise SystemExit("the confirmatory run requires both frozen schedules")
    if confirmatory and not command_reference_ready:
        raise SystemExit(
            "the confirmatory run requires the reviewed strategy-blind command "
            "reference displacement"
        )
    try:
        run_name = experiment_run_name(
            args.experiment,
            args.profile,
            calibration_only=calibration_only,
            power_pilot=power_pilot,
        )
    except ValueError as error:
        raise SystemExit(str(error)) from error
    run_role = (
        "calibration_only" if calibration_only
        else "power_pilot" if power_pilot
        else "standard"
    )
    output_dir = Path(args.output_root) / run_name / args.modality
    ensure_dir(output_dir)
    removed_artifacts = clear_generated_artifacts(output_dir)

    if module_path is None:
        # Wired but not yet implemented: leave a clear marker so the launcher
        # continues and the gap is visible in the results tree.
        msg = (
            f"{args.experiment}/{args.modality} estimators are not yet implemented "
            f"(see the manuscript's Experimental validation section). "
            "No data generated."
        )
        write_json(output_dir / "NOT_IMPLEMENTED.json", {"experiment": args.experiment,
                   "modality": args.modality, "status": "planned", "note": msg})
        print(f"[skip] {msg}")
        return

    module = importlib.import_module(module_path)
    result = module.run(config=config, output_dir=output_dir)
    resolver = getattr(module, "resolved_config", None)
    resolved_path = output_dir / "resolved_config.json"
    if resolved_path.exists():
        resolved_config = json.loads(resolved_path.read_text())
    else:
        resolved_config = resolver(config) if resolver is not None else config

    write_json(output_dir / "run_metadata.json", {
        "experiment": args.experiment, "modality": args.modality,
        "profile": args.profile, "run_role": run_role, "module": module_path,
        "output_dir": str(output_dir),
        "removed_stale_artifacts": removed_artifacts,
        "requested_config": config,
        "config": resolved_config,
        "result": result,
    })
    print(f"[ok] {args.experiment}/{args.modality}/{args.profile} -> {output_dir}")


if __name__ == "__main__":
    main()
