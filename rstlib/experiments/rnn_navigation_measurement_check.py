"""Readout fitting-stream and equal-window checks on current Exp2 pilot origins.

This diagnostic never trains a backbone, changes the parent archive, chooses a
new primary endpoint, or automatically changes the development probe.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

from rstlib.core import navigation_storage as storage
from rstlib.core.navigation_storage import completed_result
from rstlib.experiments import rnn_navigation as navigation
from rstlib.experiments.navigation_audit_io import AuditJob
from rstlib.experiments.rnn_navigation_audit import origin_payload, restore_model, verify_parent


CONTRACT = "exp2_current_pilot_measurement_sensitivity"


def measurement_sources():
    root = Path(__file__).resolve().parents[2]
    paths = [Path(__file__), Path(__file__).with_name("navigation_readout_sensitivity.py"),
             Path(__file__).with_name("navigation_window_diagnostic.py"),
             Path(__file__).with_name("rnn_navigation_audit.py")]
    return {**navigation.source_hashes(),
            **{str(p.relative_to(root)): storage._sha_file(p) for p in paths}}


def measurement_settings(profile, cfg, overrides=None):
    """Keep the current probe recipe, varying only fitting stream and sample N."""
    if cfg.get("kernel_fit_replicates", 1) != 1:
        raise ValueError("legacy measurement sensitivity check requires a single-fit archive; multi-fit navigation recipes need an explicitly matched diagnostic")
    if profile not in {"smoke", "full"}:
        raise ValueError("measurement profile must be smoke or full")
    smoke = profile == "smoke"
    warmup = math.ceil(cfg["task_design"]["burnin_input_steps"]
                       + cfg["kernel_warmup_times"] * max(cfg["kernel_taus"]))
    settings = dict(readout=dict(
        fitting_seeds=[911000101, 911000102, 911000103], evaluation_seed=911000201,
        train_samples=[cfg["kernel_train_samples"], 4 * cfg["kernel_train_samples"]],
        ridge=cfg["kernel_ridge"], taus=list(cfg["kernel_taus"]),
        test_replicates=cfg["kernel_test_replicates"], test_samples=cfg["kernel_test_samples"],
        history_steps=cfg["kernel_history_steps"], warmup_input_steps=warmup,
        chunk_steps=cfg["kernel_chunk_steps"],
        primary_tau=cfg["kernel_taus"][-2] if smoke else 3000.,
        threshold=cfg["kernel_threshold"], alpha=.05),
        spectrum=dict(probe_seed=911000301, trajectories=2 if smoke else 8,
            warmup_steps=[8, 32] if smoke else [300, 131072],
            window_steps=[8, 16, 32, 64] if smoke else [128, 4096, 32768, 131072],
            chunk_steps=32 if smoke else 1024, checkpoint_chunks=4))
    # Measurement overrides are intentionally separate from navigation/training
    # overrides. Scientific identity pins their exact resolved values on resume.
    for key, value in (overrides or {}).items():
        section, separator, name = key.partition(".")
        if not separator or section not in settings or name not in settings[section]:
            raise ValueError(f"unknown measurement setting: {key}")
        if section == "readout" and name in {"ridge", "taus", "threshold", "history_steps", "warmup_input_steps"}:
            raise ValueError(f"measurement check preserves the archived probe setting: {key}")
        settings[section][name] = copy.deepcopy(value)
    for section, options in settings.items():
        for key, value in options.items():
            list_key = key in {"fitting_seeds", "train_samples", "taus", "warmup_steps", "window_steps"}
            if isinstance(value, list) != list_key:
                raise ValueError(f"measurement setting has incorrect scalar/list shape: {section}.{key}")
            values = value if isinstance(value, list) else [value]
            if not values or any(isinstance(v, bool) or not isinstance(v, (int, float))
                                 or not math.isfinite(v) or v <= 0 for v in values):
                raise ValueError(f"positive finite measurement values required: {section}.{key}")
            if key not in {"ridge", "taus", "primary_tau", "threshold", "alpha"} and any(int(v) != v for v in values):
                raise ValueError(f"measurement counts/seeds must be integers: {section}.{key}")
    readout, spectrum = settings["readout"], settings["spectrum"]
    for key in ("fitting_seeds", "train_samples"):
        if not isinstance(readout[key], list) or len(readout[key]) < 2 or len(set(readout[key])) != len(readout[key]):
            raise ValueError(f"readout.{key} requires distinct values")
    if readout["train_samples"] != sorted(readout["train_samples"]) or readout["train_samples"][0] != cfg["kernel_train_samples"]:
        raise ValueError("sample budgets must increase from the archived fitting budget")
    if readout["evaluation_seed"] in readout["fitting_seeds"] or spectrum["probe_seed"] in readout["fitting_seeds"] + [readout["evaluation_seed"]]:
        raise ValueError("measurement seed roles must be distinct")
    if readout["primary_tau"] not in readout["taus"] or not 0 < readout["alpha"] < 1:
        raise ValueError("primary tau/alpha differs from the measurement contract")
    if readout["test_replicates"] < 2 or spectrum["trajectories"] < 2:
        raise ValueError("at least two independent input trajectories are required")
    for key in ("warmup_steps", "window_steps"):
        if not isinstance(spectrum[key], list) or len(spectrum[key]) < 2 or spectrum[key] != sorted(set(spectrum[key])):
            raise ValueError(f"spectrum.{key} requires distinct increasing values")
    return settings


def representative_records(records):
    """Choose physical-chart representatives without ranking measured outcomes."""
    if not records:
        raise ValueError("pilot has no records")
    seeds = {r["seed"] for r in records}
    if len(seeds) != 1:
        raise ValueError("measurement check expects the current single-seed pilot")
    kappas = sorted({float(r["kappa_act"]) for r in records})
    etas = sorted({float(r["eta_G"]) for r in records})
    if len(kappas) < 3 or len(etas) < 3:
        raise ValueError("measurement check needs the three-by-three or larger navigation pilot chart")
    interior_eta = min(etas, key=lambda e: (abs(math.log(e / .027)), e))
    targets = [("narrow", kappas[-1], etas[0]),
               ("interior", kappas[len(kappas)//2], interior_eta),
               ("broad_corner", kappas[0], etas[-1])]
    selected = []
    for role, kappa, eta in targets:
        matches = [r for r in records if r["kappa_act"] == kappa and r["eta_G"] == eta]
        if len(matches) != 1:
            raise ValueError(f"pilot must contain exactly one physical representative: {role}")
        selected.append(dict(matches[0], measurement_role=role))
    return selected


def forward_budget(settings, count):
    readout, spectrum = settings["readout"], settings["spectrum"]
    fits, tests = len(readout["fitting_seeds"]), readout["test_replicates"]
    reach_steps = ((fits + tests) * readout["warmup_input_steps"]
                   + fits * max(readout["train_samples"]) + tests * readout["test_samples"])
    spectrum_steps = spectrum["trajectories"] * sum(
        warmup + max(spectrum["window_steps"]) for warmup in spectrum["warmup_steps"])
    return dict(optimizer_updates=0, per_checkpoint=dict(
        readout_forward_input_steps=reach_steps, spectrum_forward_input_steps=spectrum_steps,
        readout_refits=fits * len(readout["train_samples"])),
        total_forward_input_steps=count * (reach_steps + spectrum_steps),
        scope="trajectory-input steps, including warmup; batched trajectories need not cost separate launches; ridge solves and storage add work")


def reference_readout(source, record, cfg):
    path = Path(source) / "measurements" / f"{record['candidate_id']}_s{record['seed']}_kernel.npz"
    with np.load(path, allow_pickle=False) as saved:
        if str(saved["model_sha256"].item()) != record["origin_model_sha256"]:
            raise storage.CheckpointIntegrityError("saved readout does not match the origin checkpoint")
        if int(saved["train_samples"]) != cfg["kernel_train_samples"] or not math.isclose(float(saved["ridge"]), cfg["kernel_ridge"], rel_tol=1e-12):
            raise storage.CheckpointIntegrityError("saved readout N/ridge differs from the archived recipe")
        if not np.array_equal(saved["taus"], cfg["kernel_taus"]):
            raise storage.CheckpointIntegrityError("saved readout time constants differ from the archived recipe")
        weights = np.asarray(saved["readout_weights"], dtype=float)
        fit_count = int(saved["fit_replicates"]) if "fit_replicates" in saved else 1
        if fit_count != 1 or weights.ndim != 2:
            raise storage.CheckpointIntegrityError("legacy measurement sensitivity check requires a single-fit archive; multi-fit navigation recipes need an explicitly matched diagnostic")
        if weights.shape != (cfg["hidden_size"] + 1, len(cfg["kernel_taus"])) or not np.isfinite(weights).all():
            raise storage.CheckpointIntegrityError("saved readout weights are invalid")
    return dict(weights=weights, train_samples=cfg["kernel_train_samples"], ridge=cfg["kernel_ridge"],
                source_sha256=storage._sha_file(path))




def run(source, output, profile, *, device="cpu", resume=False, overrides=None, plan_only=False):
    source, output = Path(source).resolve(), Path(output).resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("measurement output must be separate from the completed pilot")
    cfg, parent, records = verify_parent(source, profile)
    settings = measurement_settings(profile, cfg["shared"], overrides)
    selected = representative_records(records)
    selected_metadata = [{key: row[key] for key in ("candidate_id", "seed", "kappa_act", "eta_G", "measurement_role")}
                         for row in selected]
    plan = dict(contract=CONTRACT, profile=profile, source=str(source), output=str(output),
        optimizer_updates=0, planned_origins=len(selected), selected_origins=selected_metadata,
        settings=settings, budget=forward_budget(settings, len(selected)),
        scope="current-pilot measurement sensitivity only; no old cohort, training, selection, freeze, or validation",
        protocol_decision="manual review required; fitting-stream spread is not training-seed spread and no sample budget is selected automatically")
    if plan_only:
        return plan
    from rstlib.experiments.navigation_readout_sensitivity import run_readout_sensitivity
    from rstlib.experiments.navigation_window_diagnostic import run_window_diagnostic
    torch = navigation.shared._torch()
    selected_device = navigation.shared._select_device(device)
    if str(selected_device).startswith("mps"):
        raise ValueError("measurement checks use CPU or CUDA")
    threads = torch.get_num_threads()
    flags = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    rng = navigation._rng_state()
    try:
        if str(selected_device) == "cpu":
            torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        environment = navigation._runtime_environment(torch, selected_device)
        identity = dict(plan=plan, device=str(selected_device), environment=environment,
            parent_manifest_sha256=storage._sha_file(source/"network_manifest.json.gz"),
            sources=measurement_sources())
        output.mkdir(parents=True, exist_ok=True)
        with storage.exclusive_lock(output, filename=".measurement.lock"):
            identity_path = output / "measurement_identity.json.gz"
            if identity_path.exists():
                if not resume:
                    raise ValueError("measurement output exists; use --resume")
                if storage.read_json(identity_path) != identity:
                    raise storage.IdentityMismatch("measurement source/settings/backend differ from the interrupted run")
            else:
                lock_files = {".measurement.lock", ".measurement.lock.owner.json.gz"}
                if any(p.name not in lock_files for p in output.iterdir()):
                    raise ValueError("measurement check needs an empty output directory")
                storage.atomic_write_json_gz(identity_path, identity)
                storage.atomic_write_json_gz(output/"plan.json.gz", plan)
            started, results = time.monotonic(), []
            for index, record in enumerate(selected):
                name = f"{record['candidate_id']}_s{record['seed']}"
                metadata = dict(candidate_id=record["candidate_id"], seed=record["seed"],
                                measurement_role=record["measurement_role"])
                if not record.get("origin_model_sha256"):
                    results.extend(dict(metadata, phase=phase, status="unavailable_parent_origin", optimizer_updates=0)
                                   for phase in ("readout", "spectrum"))
                    storage.atomic_write_json_gz(output/"results.json.gz", results)
                    continue
                payload, provenance = origin_payload(source, parent, record)
                model = restore_model(payload, cfg["shared"], selected_device, record)
                del payload
                baseline = reference_readout(source, record, cfg["shared"])
                state = dict(model=model, seed=record["seed"], device=selected_device, reference_readout=baseline)
                for phase, engine in (("readout", run_readout_sensitivity), ("spectrum", run_window_diagnostic)):
                    options = settings[phase]
                    job_identity = dict(measurement=identity, origin=provenance,
                        **metadata, settings=options, reference_readout_sha256=baseline["source_sha256"])
                    directory = output / "measurements" / name / phase
                    result = completed_result(directory, job_identity) if resume else None
                    if result is None:
                        job = AuditJob(directory, job_identity, resume=resume)
                        print(f"measurement origin={index+1}/{len(selected)} {name} phase={phase}", flush=True)
                        try:
                            result = engine(state, cfg["shared"], options, job)
                        except FloatingPointError as error:
                            # Defensive terminality if an engine raises before
                            # writing its own detailed numerical-failure result.
                            result = dict(status="numerical_failure", reason=str(error),
                                          optimizer_updates=0, retry_policy="terminal_no_retry")
                            job.state["result"] = result
                            job.commit()
                        result = dict(result, elapsed_seconds=job.state.get("_elapsed_seconds", 0.))
                    if navigation.model_fingerprint(model) != record["origin_model_sha256"]:
                        raise storage.CheckpointIntegrityError("measurement changed the frozen origin model")
                    row = dict(result, **metadata, phase=phase)
                    storage.atomic_write_json_gz(directory/"report.json.gz", navigation._clean(row))
                    results.append(row)
                    storage.atomic_write_json_gz(output/"results.json.gz", navigation._clean(results))
                del model, state
            counts = {status: sum(row["status"] == status for row in results)
                      for status in sorted({row["status"] for row in results})}
            summary = dict(status="complete", contract=CONTRACT, optimizer_updates=0,
                planned_origins=len(selected), planned_jobs=2*len(selected), measurement_jobs=len(results),
                selected_origins=selected_metadata, settings=settings, status_counts=counts,
                elapsed_this_invocation_seconds=time.monotonic()-started, resume=resume,
                environment=environment, interpretation=plan["protocol_decision"],
                scope="completion includes terminal unavailable/failed measurements; inspect job statuses and diagnostics")
            storage.atomic_write_json_gz(output/"summary.json.gz", navigation._clean(summary))
            return summary
    finally:
        navigation._restore_rng(rng)
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = flags
        torch.set_num_threads(threads)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("smoke", "full"), required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cpu")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=JSON_VALUE")
    args = parser.parse_args(argv)
    overrides = {}
    for item in args.set:
        key, separator, value = item.partition("=")
        if not separator or key in overrides:
            parser.error("--set requires unique SECTION.KEY=JSON_VALUE entries")
        try:
            overrides[key] = json.loads(value)
        except ValueError:
            parser.error(f"invalid JSON setting: {key}")
    source = args.source or Path(f"results/exp2_pilot_{args.profile}/rnn")
    output = args.output or Path(f"results/exp2_measurement_{args.profile}/rnn")
    print(json.dumps(run(source, output, args.profile, device=args.device, resume=args.resume,
                         overrides=overrides, plan_only=args.plan_only), indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
