"""Historical separate-fit sample-budget implementation; its CLI is retired.

The current Exp3 sample-budget workflow uses pooled-readout exchange. Helpers
remain available for checking archived calculations and their tests.
"""
from __future__ import annotations

import copy
import math
import time
from pathlib import Path

from rstlib.core import navigation_storage as storage
from rstlib.experiments import rnn_navigation as navigation
from rstlib.experiments.navigation_audit_io import AuditJob
from rstlib.experiments.rnn_navigation_audit import origin_payload, restore_model
from rstlib.experiments.rnn_navigation_measurement_check import completed_result
from rstlib.experiments.navigation_scaling_probe import measurement_settings as validate_recipe

CONTRACT = "exp2_frozen_origin_sample_budget_compatibility_calibration"


def scaling_sources():
    root = Path(__file__).resolve().parents[2]
    paths = [Path(__file__), Path(__file__).with_name("navigation_scaling_probe.py"),
             Path(__file__).with_name("rnn_navigation_audit.py"),
             Path(__file__).with_name("rnn_navigation_measurement_check.py")]
    return {**navigation.source_hashes(),
            **{str(path.relative_to(root)): storage._sha_file(path) for path in paths}}


def verify_parent(source, profile):
    # The amendment records exact reviewed historical source identities. It is
    # not a general switch for ignoring changed model/measurement source code.
    from rstlib.experiments.navigation_amendment import verify_parent as verify
    return verify(source, profile, stages=("pilot", "development"))


def scaling_settings(profile, cfg, overrides=None):
    if profile not in {"smoke", "full"}:
        raise ValueError("scaling profile must be smoke or full")
    smoke = profile == "smoke"
    recipe = dict(fitting_seeds=[911010101, 911010102, 911010103], evaluation_seed=911010201,
        train_samples=[64, 128, 256, 512] if smoke else [4096, 8192, 16384, 32768],
        ridge=cfg["kernel_ridge"], taus=list(cfg["kernel_taus"]),
        test_replicates=3 if smoke else 8, test_samples=512 if smoke else 200000,
        history_steps=cfg["kernel_history_steps"],
        warmup_input_steps=math.ceil(cfg["task_design"]["burnin_input_steps"]
            + cfg["kernel_warmup_times"] * max(cfg["kernel_taus"])),
        chunk_steps=128 if smoke else 4096,
        primary_tau=cfg["kernel_taus"][-2] if smoke else 3000.,
        threshold=cfg["kernel_threshold"], alpha=.05)
    selection = dict(all_candidates=False, candidate_ids=[])
    fixed = {"ridge", "taus", "threshold", "history_steps", "warmup_input_steps", "fitting_seeds", "evaluation_seed"}
    for key, value in (overrides or {}).items():
        if key in selection:
            selection[key] = copy.deepcopy(value)
        elif key in recipe and key not in fixed:
            recipe[key] = copy.deepcopy(value)
        else:
            raise ValueError(f"unknown or fixed scaling setting: {key}")
    if type(selection["all_candidates"]) is not bool:
        raise ValueError("all_candidates must be Boolean")
    ids = selection["candidate_ids"]
    if (not isinstance(ids, list) or any(not isinstance(v, str) or not v for v in ids)
            or len(ids) != len(set(ids)) or (ids and selection["all_candidates"])):
        raise ValueError("candidate_ids must be distinct names, separate from all_candidates")
    checked = validate_recipe(cfg, recipe)
    checked.pop("input_dim")
    return dict(readout=checked, selection=selection)


def selected_records(records, settings):
    """Select physical controls independently of outcomes, across every seed."""
    if not records:
        raise ValueError("parent bank has no records")
    ids = settings["selection"]["candidate_ids"]
    available = {r["candidate_id"] for r in records}
    if set(ids) - available:
        raise ValueError("requested scaling controls are absent from the parent bank")
    if ids or settings["selection"]["all_candidates"]:
        wanted = set(ids) if ids else available
        return [dict(row, measurement_role="declared_control") for row in records if row["candidate_id"] in wanted]
    kappas = sorted({float(row["kappa_act"]) for row in records})
    etas = sorted({float(row["eta_G"]) for row in records})
    if min(len(kappas), len(etas)) < 3:
        raise ValueError("default representatives require at least three controls per axis")
    middle_eta = min(etas, key=lambda eta: (abs(math.log(eta / .027)), eta))
    targets = [("narrow", kappas[-1], etas[0]),
               ("interior", kappas[len(kappas)//2], middle_eta),
               ("broad_corner", kappas[0], etas[-1])]
    seeds = {row["seed"] for row in records}
    selected = []
    for role, kappa, eta in targets:
        matched = [row for row in records if row["kappa_act"] == kappa and row["eta_G"] == eta]
        if len(matched) != len(seeds) or {row["seed"] for row in matched} != seeds:
            raise ValueError(f"missing or duplicated physical representative: {role}")
        selected.extend(dict(row, measurement_role=role) for row in matched)
    return selected


def forward_budget(settings, count):
    r = settings["readout"]
    fits, tests = len(r["fitting_seeds"]), r["test_replicates"]
    steps = (fits+tests)*r["warmup_input_steps"] + fits*max(r["train_samples"]) + tests*r["test_samples"]
    return dict(optimizer_updates=0, per_checkpoint_forward_input_steps=steps,
        total_forward_input_steps=count*steps, per_checkpoint_readout_refits=fits*len(r["train_samples"]),
        scope="one forward pass for each fitting/evaluation stream; all N values share its features; includes state warmup, excludes CPU target-history filtering and linear algebra")


def run(source, output, profile, *, device="cpu", resume=False, overrides=None, plan_only=False):
    source, output = Path(source).resolve(), Path(output).resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("scaling output must be separate from the completed parent")
    cfg, parent, records, source_review = verify_parent(source, profile)
    settings = scaling_settings(profile, cfg["shared"], overrides)
    selected = selected_records(records, settings)
    metadata = [{key: row[key] for key in ("candidate_id", "seed", "kappa_act", "eta_G", "measurement_role")}
                for row in selected]
    plan = dict(contract=CONTRACT, profile=profile, source=str(source), output=str(output),
        parent_stage=parent["stage"], optimizer_updates=0, planned_origins=len(selected),
        selected_origins=metadata, settings=settings, source_review=source_review,
        spectral_support={key: cfg["shared"][key] for key in ("tau_min", "tau_max", "beta_resolution_floor", "family_ks_tolerance")},
        budget=forward_budget(settings, len(selected)),
        expected_outcome="growth slower than the asymptotic Gaussian-fluctuation bridge is plausible in this finite-window chart; measurement alone does not identify its cause",
        protocol_decision="calibration only; freeze eligible controls, finite-window model, prefactor assumptions and compatibility margins before fresh-seed testing",
        scope="saved-backbone forward measurements with nested contiguous fitting budgets; no training, automatic protocol change, or validation claim")
    if plan_only:
        return plan
    from rstlib.experiments.navigation_scaling_probe import run_scaling
    torch = navigation.shared._torch()
    selected_device = navigation.shared._select_device(device)
    if str(selected_device).startswith("mps"):
        raise ValueError("scaling measurements support CPU or CUDA")
    threads = torch.get_num_threads()
    flags = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    rng = navigation._rng_state()
    try:
        if str(selected_device) == "cpu":
            torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        environment = navigation._runtime_environment(torch, selected_device)
        identity = dict(plan=plan, device=str(selected_device), environment=environment,
            parent_manifest_sha256=storage._sha_file(source/"network_manifest.json.gz"),
            sources=scaling_sources())
        output.mkdir(parents=True, exist_ok=True)
        with storage.exclusive_lock(output, filename=".scaling.lock"):
            path = output/"scaling_identity.json.gz"
            if path.exists():
                if not resume:
                    raise ValueError("scaling output exists; use --resume")
                if storage.read_json(path) != identity:
                    raise storage.IdentityMismatch("scaling sources/settings/parent/backend changed")
            else:
                lock_files = {".scaling.lock", ".scaling.lock.owner.json.gz"}
                if any(p.name not in lock_files for p in output.iterdir()):
                    raise ValueError("scaling requires an empty output directory")
                storage.atomic_write_json_gz(path, identity)
                storage.atomic_write_json_gz(output/"plan.json.gz", plan)
            started, results = time.monotonic(), []
            for index, record in enumerate(selected):
                if scaling_sources() != identity["sources"]:
                    raise storage.IdentityMismatch("scaling sources changed during the measurement campaign")
                fields = metadata[index]
                name = f"{record['candidate_id']}_s{record['seed']}"
                if not record.get("origin_model_sha256"):
                    results.append(dict(fields, status="unavailable_parent_origin", optimizer_updates=0))
                    storage.atomic_write_json_gz(output/"results.json.gz", results)
                    continue
                payload, provenance = origin_payload(source, parent, record)
                model = restore_model(payload, cfg["shared"], selected_device, record)
                del payload
                job_identity = dict(scaling=identity, origin=provenance, **fields)
                directory = output/"measurements"/name/"scaling"
                result = completed_result(directory, job_identity) if resume else None
                if result is None:
                    job = AuditJob(directory, job_identity, resume=resume)
                    print(f"scaling origin={index+1}/{len(selected)} {name} optimizer_updates=0", flush=True)
                    result = run_scaling(dict(model=model, seed=record["seed"], device=selected_device),
                        cfg["shared"], settings["readout"], job)
                    result = dict(result, elapsed_seconds=job.state.get("_elapsed_seconds", 0.))
                if navigation.model_fingerprint(model) != record["origin_model_sha256"]:
                    raise storage.CheckpointIntegrityError("scaling changed frozen model weights")
                row = navigation._clean(dict(result, **fields, phase="scaling"))
                storage.atomic_write_json_gz(directory/"report.json.gz", row)
                results.append(row)
                storage.atomic_write_json_gz(output/"results.json.gz", results)
                del model
            if scaling_sources() != identity["sources"]:
                raise storage.IdentityMismatch("scaling sources changed during the measurement campaign")
            summary = dict(contract=CONTRACT, status="complete", optimizer_updates=0,
                planned_origins=len(selected), measurement_jobs=len(results),
                status_counts={status: sum(row["status"] == status for row in results)
                    for status in sorted({row["status"] for row in results})},
                results_sha256=navigation._digest(results), plan_sha256=navigation._digest(plan),
                identity_sha256=navigation._digest(identity),
                elapsed_this_invocation_seconds=time.monotonic()-started,
                scope="completion includes terminal unavailable/failed origins; all planned origins remain reported")
            storage.atomic_write_json_gz(output/"summary.json.gz", summary)
            return summary
    finally:
        navigation._restore_rng(rng)
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = flags
        torch.set_num_threads(threads)


def main(argv=None):
    raise SystemExit(
        "The separate-fit scaling stage is retired from the Exp3 pipeline; "
        "use the declared pooled-readout exchange workflow."
    )


if __name__ == "__main__":
    main()
