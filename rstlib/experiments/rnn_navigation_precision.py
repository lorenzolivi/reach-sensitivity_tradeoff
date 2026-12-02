"""Prospective precision extension of the existing narrow-point readouts.

Full: ten original development origins, their original eight held-out streams,
and twenty-four additional streams. The primary validation instrument is not
changed and no freeze is written by this stage.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import os
import time
from pathlib import Path

import numpy as np

from rstlib.core import navigation_storage as storage
from rstlib.core.navigation_artifacts import precision_records as select_records, _original_pin
from rstlib.experiments import rnn_navigation as nav
from rstlib.experiments.navigation_audit_io import AuditJob
from rstlib.experiments.navigation_precision import CONTRACT, settings, forward_budget, run_extension
from rstlib.experiments.navigation_reach_endpoint import load_endpoint, assert_prospective
from rstlib.experiments.rnn_navigation_audit import origin_payload, restore_model
from rstlib.experiments.rnn_navigation_measurement_check import completed_result
from rstlib.experiments.rnn_navigation_reach import sources as reach_sources


def sources():
    root = Path(__file__).resolve().parents[2]
    files = [Path(__file__), Path(__file__).with_name("navigation_precision.py")]
    return {**reach_sources(), **{str(p.relative_to(root)): storage._sha_file(p) for p in files}}








def _prepare(source, reach, output, profile, *, prospective=True):
    merged, provenance, cfg, parent = load_endpoint(source, reach, profile)
    selected = select_records(merged, parent, profile)
    original_rows = storage.read_json(reach / "results.json.gz")
    originals = {(r["candidate_id"], r["seed"]): r for r in original_rows}
    source_recipe = provenance["recipe"]
    recipe = settings(profile, source_recipe)
    pins = [_original_pin(reach, originals[r["candidate_id"], r["seed"]]) for r in selected]
    fields = [{k: r[k] for k in ("candidate_id", "seed", "kappa_act", "eta_G")} for r in selected]
    plan = dict(contract=CONTRACT, profile=profile, source=str(source), reach_source=str(reach),
        output=str(output), parent_relative_path=os.path.relpath(source, output),
        reach_relative_path=os.path.relpath(reach, output), planned_origins=fields,
        original_measurements=pins, source_recipe=source_recipe, recipe=recipe,
        parent_manifest_sha256=storage._sha_file(storage.resolve_artifact(source / "network_manifest.json")),
        reach_source_sha256={name: storage._sha_file(reach/name) for name in
            ["reach_identity.json.gz", "plan.json.gz", "summary.json.gz", "results.json.gz"]},
        negative_requirement=dict(minimum_horizon=recipe["taus"][-1], minimum_stability=.40),
        budget=forward_budget(recipe, source_recipe, len(selected)), optimizer_updates=0,
        source_review=provenance["source_review"],
        denominator_policy="All planned narrow-point origins retained; no replacement or scientific retry",
        measurement_policy="Retain the original pooled readout and all original evaluation streams; append the fixed additional streams without outcome-dependent stopping",
        inference_scope="Development-side chart-exclusion precision diagnostic; primary nearest-candidate validation remains unchanged; no automatic freeze or endpoint import",
        validation_scope="An enlarged-stream narrow-point validation check requires a separately declared secondary protocol before validation",
        prospective_review=assert_prospective(source, cfg) if prospective else None)
    return plan, selected, originals, cfg, parent


def _job_identity(identity, row, pin):
    return dict(precision=identity, candidate_id=row["candidate_id"], seed=row["seed"],
                model_sha256=row.get("origin_model_sha256"), original_measurement=pin)


def read_weights(reach, original, pin, hidden_size):
    path = reach / "measurements" / f"{original['candidate_id']}_s{original['seed']}" / pin["weights_artifact"]
    if storage._sha_file(path) != pin["weights_sha256"]:
        raise storage.CheckpointIntegrityError("readout weights changed after precision planning")
    with np.load(path, allow_pickle=False) as z:
        weights = np.asarray(z["weights"], dtype=np.float64)
        recipe = original["recipe"]
        if (weights.shape != (hidden_size+1, len(recipe["taus"])) or not np.isfinite(weights).all()
                or int(z["count"]) != recipe["total_fitting_samples"]
                or float(z["ridge"]) != recipe["ridge"] or not np.array_equal(z["taus"], recipe["taus"])):
            raise storage.CheckpointIntegrityError("readout weights or fitting recipe differ")
    return weights


def run(source, output, profile, *, reach_source=None, device="cpu", resume=False, plan_only=False):
    source, output = Path(source).resolve(), Path(output).resolve()
    reach = Path(reach_source or f"results/exp2_reach_{profile}/rnn").resolve()
    for parent_path in (source, reach):
        if output == parent_path or output in parent_path.parents or parent_path in output.parents:
            raise ValueError("precision output must be separate from both source archives")
    plan, selected, originals, cfg, parent = _prepare(source, reach, output, profile)
    if plan_only:
        return plan
    torch = nav.shared._torch()
    selected_device = nav.shared._select_device(device)
    if str(selected_device).startswith("mps"):
        raise ValueError("precision uses CPU or CUDA")
    threads = torch.get_num_threads()
    flags = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    rng = nav._rng_state()
    try:
        if str(selected_device) == "cpu":
            torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        identity = dict(plan=plan, device=str(selected_device),
            environment=nav._runtime_environment(torch, selected_device), sources=sources())
        output.mkdir(parents=True, exist_ok=True)
        with storage.exclusive_lock(output, filename=".precision.lock"):
            path = output / "precision_identity.json.gz"
            if path.exists():
                if not resume:
                    raise ValueError("precision output exists; use --resume")
                if storage.read_json(path) != identity:
                    raise storage.IdentityMismatch("precision identity changed")
                if not (output / "plan.json.gz").exists():
                    storage.atomic_write_json_gz(output / "plan.json.gz", plan)
            else:
                if any(p.name not in {".precision.lock", ".precision.lock.owner.json.gz"} for p in output.iterdir()):
                    raise ValueError("precision requires an empty output directory")
                storage.atomic_write_json_gz(path, identity)
                storage.atomic_write_json_gz(output / "plan.json.gz", plan)
            started, results = time.monotonic(), []
            for i, (row, pin) in enumerate(zip(selected, plan["original_measurements"])):
                if sources() != identity["sources"]:
                    raise storage.IdentityMismatch("precision sources changed during execution")
                original = originals[row["candidate_id"], row["seed"]]
                folder = output / "measurements" / f"{row['candidate_id']}_s{row['seed']}"
                job_identity = _job_identity(identity, row, pin)
                result = completed_result(folder, job_identity) if resume else None
                if result is None:
                    job = AuditJob(folder, job_identity, resume=resume)
                    print(f"precision origin={i+1}/{len(selected)} {row['candidate_id']}_s{row['seed']} optimizer_updates=0 readout_refits=0", flush=True)
                    if original["status"] != "complete" or not row.get("origin_model_sha256"):
                        job.state["result"] = dict(contract=CONTRACT, status="unavailable_parent_measurement",
                            seed=row["seed"], recipe=plan["recipe"], source_recipe=plan["source_recipe"],
                            original_result_sha256=pin["result_sha256"], optimizer_updates=0, readout_refits=0,
                            no_retry=True, reason="original pooled readout or origin unavailable")
                        job.commit()
                    else:
                        weights = read_weights(reach, original, pin, cfg["shared"]["hidden_size"])
                        payload, _ = origin_payload(source, parent, row)
                        model = restore_model(payload, cfg["shared"], selected_device, row)
                        del payload
                        run_extension(dict(model=model, device=selected_device), original, plan["recipe"],
                                      weights, pin["weights_sha256"], row["seed"], job)
                        if nav.model_fingerprint(model) != row["origin_model_sha256"]:
                            raise storage.CheckpointIntegrityError("precision changed the frozen origin")
                        del model
                    result = dict(job.state["result"], elapsed_seconds=job.state["_elapsed_seconds"])
                result = nav._clean(dict(result, **plan["planned_origins"][i]))
                results.append(result)
                storage.atomic_write_json_gz(folder / "report.json.gz", result)
                storage.atomic_write_json_gz(output / "results.json.gz", results)
            if sources() != identity["sources"]:
                raise storage.IdentityMismatch("precision sources changed during execution")
            summary = dict(contract=CONTRACT, status="complete", planned_origins=len(selected),
                optimizer_updates=0, readout_refits=0,
                status_counts={s: sum(r["status"] == s for r in results) for s in sorted({r["status"] for r in results})},
                elapsed_this_invocation_seconds=time.monotonic()-started,
                cumulative_measurement_seconds=sum(r["elapsed_seconds"] for r in results),
                results_sha256=nav._digest(results), plan_sha256=nav._digest(plan))
            storage.atomic_write_json_gz(output / "summary.json.gz", summary)
            return summary
    finally:
        nav._restore_rng(rng)
        torch.set_num_threads(threads)
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = flags


def load_precision(source, reach_source, directory, profile, *, verify_chunks=False):
    """Verify a completed diagnostic without changing or silently merging endpoints.

    Returns (measurement rows, provenance, development config, parent manifest).
    Light imports verify every terminal receipt and the original readout files;
    verify_chunks also hashes every new raw chunk.
    """
    source, reach, directory = map(lambda p: Path(p).resolve(), (source, reach_source, directory))
    expected, selected, originals, cfg, parent = _prepare(source, reach, directory, profile, prospective=False)
    identity = storage.read_json(directory / "precision_identity.json.gz")
    plan = storage.read_json(directory / "plan.json.gz")
    summary = storage.read_json(directory / "summary.json.gz")
    results = storage.read_json(directory / "results.json.gz")
    from rstlib.experiments.navigation_amendment import source_review, preserve_historical_review
    import_review = source_review(identity.get("sources"), sources(), purpose="measurement")
    expected["source_review"] = preserve_historical_review(plan["source_review"], parent["source_hashes"])
    # Source/output locations and the recorded prospective scan are
    # metadata. Their archived bytes remain pinned; relocation does not edit them.
    portable = lambda p: {k: v for k, v in p.items() if k not in
        {"source", "reach_source", "output", "parent_relative_path", "reach_relative_path", "prospective_review"}}
    if (identity.get("plan") != plan or portable(plan) != portable(expected)
            or summary.get("status") != "complete" or summary.get("contract") != CONTRACT
            or summary.get("planned_origins") != len(selected)
            or summary.get("plan_sha256") != nav._digest(plan)
            or summary.get("results_sha256") != nav._digest(results)):
        raise storage.CheckpointIntegrityError("precision plan, source, recipe or result identity differs")
    from rstlib.core.navigation_artifacts import load_precision as read_precision
    rows, provenance, cfg, parent = read_precision(source, reach, directory, profile,
                                                  verify_chunks=verify_chunks)
    provenance["import_source_review"] = import_review
    return rows, provenance, cfg, parent

def main(argv=None):
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("smoke", "full"), required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--reach-source", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cpu")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args(argv)
    result = run(args.source or Path(f"results/exp2_development_{args.profile}/rnn"),
        args.output or Path(f"results/exp2_precision_{args.profile}/rnn"), args.profile,
        reach_source=args.reach_source, device=args.device, resume=args.resume, plan_only=args.plan_only)
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
