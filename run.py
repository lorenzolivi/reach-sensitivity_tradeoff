#!/usr/bin/env python3
"""Generate decoupling, maintenance and navigation experiment artifacts.

Select the task by its semantic name and the data with --dataset. Historical
exp0/exp1/exp2 aliases retain their original mapping. Analysis runs separately
through plot_all.sh; output directories use the paper's experiment numbering.
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
import importlib
import json
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

from rstlib.core.io_utils import decoupling_run_name, experiment_run_name, resolve_navigation_run, ensure_dir, write_json
from rstlib.profiles import apply_dataset, apply_override, load_profile

DISPATCH = {
    ("exp1", "rnn"): "rstlib.experiments.rnn_response",
    ("exp2", "rnn"): "rstlib.experiments.rnn_navigation",
}
EXPERIMENT_ALIASES = {"decoupling": "exp0", "maintenance": "exp1", "navigation": "exp2",
                      "exp0": "exp0", "exp1": "exp1", "exp2": "exp2"}


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment", required=True, choices=tuple(EXPERIMENT_ALIASES))
    p.add_argument("--modality", default="rnn", choices=("rnn",))
    p.add_argument("--profile", default="smoke", choices=("smoke", "full"))
    p.add_argument("--output-root", default="results")
    p.add_argument("--dataset", choices=("synthetic", "electricity"), default=None)
    p.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default=None,
                   help="Decoupling device; other experiments use --set <section>.device=...")
    p.add_argument("--data-path", type=Path, help="Prepared electricity data for decoupling.")
    p.add_argument("--plan-only", action="store_true",
                   help="Validate decoupling/maintenance settings and destination, print JSON; no training or files.")
    p.add_argument("--preflight", action="store_true", help="Bounded electricity smoke execution check in a separate preflight folder.")
    p.add_argument("--resume", action="store_true", help="Resume the same interrupted navigation stage.")
    p.add_argument("--rnn-arm", action="store_true", help="Explicitly select the maintenance RNN workflow (already the default).")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="section.key=value")
    return p.parse_args(argv)


def require_empty_output(output_dir):
    if output_dir.exists() or output_dir.is_symlink():
        if not output_dir.is_dir() or any(output_dir.iterdir()):
            raise SystemExit("experiment requires an empty output directory; no automatic retry or overwrite")


def run_decoupling(args):
    from rstlib.experiments import rnn_decoupling as experiment
    if args.resume or args.rnn_arm:
        raise SystemExit("decoupling does not accept --resume or --rnn-arm")
    request = {"decoupling": {}}
    allowed = {"dataset", "device", "seed", "data_path", "electricity_preflight", "protocol_path"}
    for spec in args.overrides:
        if spec.split("=", 1)[0] not in {f"decoupling.{key}" for key in allowed}:
            raise SystemExit("decoupling accepts only dataset/device/seed/data_path/electricity_preflight/protocol_path overrides")
        apply_override(request, spec)
    settings = request["decoupling"]
    for key, value in (("dataset", args.dataset), ("device", args.device), ("data_path", args.data_path)):
        if value is None:
            continue
        previous = settings.get(key, value)
        conflict = (Path(previous).resolve() != Path(value).resolve() if key == "data_path" else previous != value)
        if conflict:
            raise SystemExit(f"conflicting {key} declarations")
        settings[key] = value
    if args.preflight and settings.get("electricity_preflight", True) is not True:
        raise SystemExit("conflicting preflight declarations")
    configured_preflight = settings.pop("electricity_preflight", False)
    preflight = args.preflight or configured_preflight
    if type(preflight) is not bool:
        raise SystemExit("electricity_preflight must be true or false")
    if settings.get("device", "auto") not in {"auto", "cpu", "cuda", "mps"}:
        raise SystemExit("unsupported decoupling device")
    if "seed" in settings and type(settings["seed"]) is not int:
        raise SystemExit("decoupling seed must be an integer")
    try:
        cfg = experiment.configuration(args.profile, preflight=preflight, **settings)
        if not 0 <= cfg["seed"] or experiment.replica_seed(cfg, cfg["replicas"]-1) >= 2**31-50000000:
            raise ValueError("seed outside supported range")
        dataset = settings.get("dataset", "synthetic")
        run_name = decoupling_run_name(args.profile, dataset)
        if preflight:
            run_name = run_name.removesuffix("_smoke") + "_preflight"
        output_dir = (Path(args.output_root)/run_name).resolve()
        require_empty_output(output_dir)
        experiment.validate_run(cfg, output_dir)
    except (ValueError, FileNotFoundError, FileExistsError, KeyError) as error:
        raise SystemExit(str(error)) from error
    if args.plan_only:
        print(json.dumps(dict(experiment="decoupling", legacy_experiment="exp0", dataset=dataset,
            profile=args.profile, output_dir=str(output_dir), config=cfg, planning=experiment.plan(cfg)), indent=2))
        return
    ensure_dir(output_dir)
    with (output_dir/"run.log").open("x") as log, \
            redirect_stdout(experiment.Tee(sys.stdout, log)), redirect_stderr(experiment.Tee(sys.stderr, log)):
        print(f"[start] {datetime.now(timezone.utc).isoformat()} output={output_dir}", flush=True)
        try:
            experiment.run(cfg, output_dir)
        except BaseException:
            traceback.print_exc()
            print("[exit] status=1", flush=True)
            raise
        print(f"[ok] decoupling/{dataset}/{args.profile} -> {output_dir}\n[exit] status=0", flush=True)


def main() -> None:
    args = parse_args()
    # Older programmatic callers supply a Namespace for the legacy interface.
    args.device = getattr(args, "device", None)
    args.data_path = getattr(args, "data_path", None)
    args.plan_only = getattr(args, "plan_only", False)
    named_maintenance = args.experiment == "maintenance"
    args.experiment = EXPERIMENT_ALIASES[args.experiment]
    if args.experiment == "exp0":
        run_decoupling(args)
        return
    navigation = args.experiment == "exp2"
    if args.device is not None or args.data_path is not None:
        raise SystemExit("--device and --data-path apply to decoupling; use section overrides for maintenance/navigation")
    if navigation and args.plan_only:
        raise SystemExit("--plan-only applies to decoupling and maintenance; navigation has its existing plan stage")
    section = "navigation" if navigation else "rnn_arm"
    if args.resume and not navigation:
        raise SystemExit("--resume is implemented for navigation only")
    if navigation and args.rnn_arm:
        raise SystemExit("navigation has its own stages; --rnn-arm applies to exp1")
    if any(not spec.startswith(section + ".") for spec in args.overrides):
        raise SystemExit(f"{args.experiment} accepts only {section}.* overrides")
    retired = {"rnn_arm.candidate_bank_only", "rnn_arm.preparation_only", "rnn_arm.preparation_bank"}
    if any(spec.split("=", 1)[0] in retired for spec in args.overrides):
        raise SystemExit("candidate-bank and preparation roles have been retired")
    if any(spec.split("=", 1)[0] in {"rnn_arm.tau_min", "rnn_arm.tau_max"} for spec in args.overrides):
        raise SystemExit("use measurement_tau_* for declared measurement support")
    config = load_profile(args.profile)
    for spec in args.overrides:
        apply_override(config, spec)
    if navigation and config["navigation"]["stage"] in {"coverage", "measurement", "scaling", "audit"}:
        raise SystemExit(f"navigation stage {config['navigation']['stage']!r} is retired from the Exp3 pipeline")
    if navigation and config["navigation"]["stage"] == "pilot":
        branches = config["navigation"].get("pilot_response_branches")
        if branches == "center" or branches == ["center"]:
            raise SystemExit("the center-only coverage pilot is retired from the Exp3 pipeline")
    dataset = args.dataset or str(config[section].get("dataset", "synthetic"))
    if args.dataset is not None and any(
        spec.startswith(section + ".dataset=") and spec.split("=", 1)[1] != dataset
        for spec in args.overrides
    ):
        raise SystemExit("conflicting dataset declarations")
    if navigation and dataset != "synthetic":
        raise SystemExit("navigation requires synthetic development; electricity needs separate qualification")
    if dataset == "electricity":
        if args.profile == "full":
            from rstlib.experiments.rnn_response_electricity_full import default_request
            config = default_request()
        else:
            config = load_profile(args.profile)
            apply_dataset(config, section, dataset)
        for spec in args.overrides:
            apply_override(config, spec)
        if named_maintenance and not any(spec.startswith("rnn_arm.data_path=") for spec in args.overrides):
            config["rnn_arm"]["data_path"] = str(Path(__file__).resolve().parent / "data/electricity.npz")
    preflight = args.preflight or config[section].get("electricity_preflight", False)
    if not isinstance(preflight, bool) or (preflight and (navigation or dataset != "electricity" or args.profile != "smoke")):
        raise SystemExit("--preflight requires paper Exp2 electricity smoke")
    if preflight:
        config[section]["electricity_preflight"] = True
    config[section]["dataset"] = dataset
    calibrated_smoke = None
    if named_maintenance and dataset == "electricity" and args.profile == "smoke" and not preflight:
        from rstlib.experiments import electricity_calibrated_smoke as calibrated
        operational = {"rnn_arm.dataset", "rnn_arm.device", "rnn_arm.data_path", "rnn_arm.num_threads",
                       "rnn_arm.electricity_preflight"}
        if any(spec.split("=", 1)[0] not in operational for spec in args.overrides):
            raise SystemExit("named electricity maintenance smoke uses its calibrated protocol; only operational overrides may vary")
        settings = config["rnn_arm"]
        try:
            prepared = calibrated.prepare_request(calibrated.DEFAULT_PROTOCOL,
                settings.get("data_path") or calibrated.ROOT/"data/electricity.npz", args.output_root,
                device=settings.get("device", "cpu"), num_threads=settings.get("num_threads"))
        except (ValueError, FileNotFoundError, FileExistsError) as error:
            raise SystemExit(str(error)) from error
        config, calibrated_resolved, raw, digest = prepared
        calibrated_smoke = (calibrated, calibrated_resolved, raw, digest)
    module_path = DISPATCH[(args.experiment, args.modality)]
    if not navigation and dataset == "electricity":
        module_path = ("rstlib.experiments.rnn_response_electricity_full" if args.profile == "full"
                       else "rstlib.experiments.rnn_response_electricity")
    if navigation:
        if args.resume:
            config["navigation"]["resume"] = True
        output_dir = resolve_navigation_run(args.output_root, str(config["navigation"]["stage"]), args.profile)
        # Navigation owns its locks, atomic metadata and checkpoint recovery.
        module = importlib.import_module(module_path)
        module.run(config=config, output_dir=output_dir)
        print(f"[ok] exp2/rnn/{args.profile} -> {output_dir}")
        return
    run_name = experiment_run_name("exp1", args.profile, rnn_arm=True, dataset=dataset)
    if preflight:
        run_name = run_name.removesuffix("_smoke") + "_preflight"
    run_role = "rnn_arm"
    output_dir = Path(args.output_root) / run_name / "rnn"
    module = importlib.import_module(module_path)
    resolver = getattr(module, "resolved_config", None)
    resolved = (calibrated_smoke[1] if calibrated_smoke is not None else
                resolver(config) if resolver is not None else config)
    if args.profile == "full":
        from rstlib.core.campaign_provenance import assert_fresh_campaign
        try:
            assert_fresh_campaign(config["rnn_arm"], [Path(args.output_root), Path(__file__).resolve().parent / "results"])
        except ValueError as error:
            raise SystemExit(str(error)) from error
    require_empty_output(output_dir)
    if args.plan_only:
        print(json.dumps(dict(experiment="maintenance", legacy_experiment="exp1", dataset=dataset,
            profile=args.profile, output_dir=str(output_dir), requested_config=config, config=resolved), indent=2))
        return
    if calibrated_smoke is not None:
        calibrated, cfg, raw, digest = calibrated_smoke
        calibrated.write_protocol_snapshot(calibrated.DEFAULT_PROTOCOL, args.output_root, cfg, raw, digest)
    ensure_dir(output_dir)

    metadata = {
        "experiment": args.experiment, "modality": args.modality,
        "profile": args.profile, "run_role": run_role, "module": module_path,
        "dataset": dataset,
        "output_dir": str(output_dir), "removed_stale_artifacts": [],
        "requested_config": config, "status": "running",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "config": resolved,
    }
    write_json(output_dir / "run_metadata.json", metadata)
    try:
        result = module.run(config=config, output_dir=output_dir)
    except BaseException as error:
        metadata.update(status="failed", error=f"{type(error).__name__}: {error}",
                        finished_at=datetime.now(timezone.utc).isoformat())
        if hasattr(error, "details"):
            metadata["training_failure"] = error.details
        write_json(output_dir / "run_metadata.json", metadata)
        raise
    resolved_path = output_dir / "resolved_config.json"
    if resolved_path.exists():
        resolved_config = json.loads(resolved_path.read_text())
    else:
        resolved_config = resolver(config) if resolver is not None else config

    status = (result.get("status", "complete")
              if dataset == "electricity" and args.profile == "full" and isinstance(result, dict)
              else "complete")
    write_json(output_dir / "run_metadata.json", {**metadata,
        "status": status, "finished_at": datetime.now(timezone.utc).isoformat(),
        "config": resolved_config,
        "result": result,
    })
    print(f"[{'ok' if status == 'complete' else status}] {args.experiment}/{args.modality}/{args.profile} -> {output_dir}")


if __name__ == "__main__":
    main()
