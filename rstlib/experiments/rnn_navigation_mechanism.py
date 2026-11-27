"""Read-only driven Lyapunov mechanism diagnostic on nine development origins."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from rstlib.core import navigation_storage as storage
from rstlib.core.io_utils import resolve_navigation_run
from rstlib.experiments import rnn_navigation as navigation
from rstlib.experiments.navigation_amendment import verify_parent
from rstlib.experiments.navigation_audit_io import AuditJob
from rstlib.experiments.rnn_navigation_audit import origin_payload, restore_model
from rstlib.experiments.rnn_navigation_measurement_check import completed_result
from rstlib.experiments.navigation_lyapunov_mechanism import CONTRACT, CHANNELS, run_mechanism


def sources():
    root = Path(__file__).resolve().parents[2]
    names = ("rnn_navigation_mechanism.py", "navigation_lyapunov_mechanism.py",
             "navigation_audit_lyapunov.py", "navigation_matched_spectrum.py",
             "navigation_audit_io.py", "rnn_navigation_audit.py",
             "rnn_navigation_measurement_check.py", "navigation_amendment.py")
    return {**navigation.source_hashes(), **{str(Path(__file__).with_name(n).relative_to(root)):
        storage._sha_file(Path(__file__).with_name(n)) for n in names}}


def settings(profile):
    if profile not in ("smoke", "full"):
        raise ValueError("mechanism profile must be smoke or full")
    smoke = profile == "smoke"
    return dict(dtype="float64", trajectories=2 if smoke else 4, tangent_orientations=2,
        state_washout=32 if smoke else 8192, tangent_warmup=32 if smoke else 8192,
        scored_steps=256 if smoke else 524288, block_steps=32 if smoke else 32768,
        chunk_steps=32 if smoke else 1024, checkpoint_chunks=4,
        absolute_tolerance=1e-6, relative_tolerance=.05, sign_margin=1e-6)


def select_records(records):
    """Physical corners/centre and seed positions; no outcome-based filtering."""
    kappas = sorted({r["kappa_act"] for r in records})
    etas = sorted({r["eta_G"] for r in records})
    seeds = sorted({r["seed"] for r in records})
    if min(len(kappas), len(etas), len(seeds)) < 3:
        raise ValueError("mechanism requires a three-by-three chart and at least three planned seeds")
    chosen_seeds = (seeds[0], seeds[len(seeds)//2], seeds[-1])
    targets = (("broad_corner", kappas[0], etas[-1]),
               ("chart_centre", kappas[len(kappas)//2], etas[len(etas)//2]),
               ("narrow_corner", kappas[-1], etas[0]))
    selected = []
    for role, kappa, eta in targets:
        rows = [dict(r, measurement_role=role) for r in records
                if r["kappa_act"] == kappa and r["eta_G"] == eta and r["seed"] in chosen_seeds]
        if len(rows) != 3 or {r["seed"] for r in rows} != set(chosen_seeds):
            raise ValueError("missing or duplicate planned mechanism origin")
        selected.extend(sorted(rows, key=lambda r: r["seed"]))
    return selected


def run(source, output, profile, *, device="cpu", resume=False, plan_only=False):
    source, output = Path(source).resolve(), Path(output).resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("mechanism output must be outside its parent archive")
    cfg, parent, records, review = verify_parent(source, profile, stages=("development",))
    recipe = settings(profile)
    selected = select_records(records)
    metadata = [{k: r[k] for k in ("candidate_id", "seed", "kappa_act", "eta_G", "measurement_role")}
                for r in selected]
    per_trajectory = recipe["state_washout"] + recipe["tangent_warmup"] + recipe["scored_steps"]
    plan = dict(contract=CONTRACT, profile=profile, source=str(source), output=str(output),
        planned_origins=len(selected), selected_origins=metadata, recipe=recipe,
        source_review=review, spectral_support=cfg["shared"], optimizer_updates=0,
        channels=list(CHANNELS),
        selection_rule="min-kappa/max-eta corner, median-kappa/median-eta grid point, max-kappa/min-eta corner; first/middle/last sorted development seeds; no replacements",
        budget=dict(per_origin_state_steps=per_trajectory * recipe["trajectories"],
                    total_state_steps=len(selected) * per_trajectory * recipe["trajectories"],
                    cocycles=len(CHANNELS), paired_tangent_orientations=recipe["tangent_orientations"],
                    optimizer_updates=0),
        interpretation="Mechanism study on existing driven networks. Reduced tangent cocycles do not define altered-network Lyapunov exponents. No new closure or crossing is declared automatically.")
    if plan_only:
        return plan
    torch = navigation.shared._torch()
    selected_device = navigation.shared._select_device(device)
    if str(selected_device).startswith("mps"):
        raise ValueError("mechanism requires CPU or CUDA float64")
    threads = torch.get_num_threads()
    flags = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    rng = navigation._rng_state()
    try:
        if str(selected_device) == "cpu":
            torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        identity = dict(plan=plan, device=str(selected_device),
            environment=navigation._runtime_environment(torch, selected_device), sources=sources(),
            parent_manifest_sha256=storage._sha_file(source / "network_manifest.json.gz"))
        output.mkdir(parents=True, exist_ok=True)
        with storage.exclusive_lock(output, filename=".mechanism.lock"):
            identity_path = output / "mechanism_identity.json.gz"
            if identity_path.exists():
                if not resume:
                    raise ValueError("mechanism output exists; use --resume")
                if storage.read_json(identity_path) != identity:
                    raise storage.IdentityMismatch("mechanism identity changed")
            else:
                if any(p.name not in {".mechanism.lock", ".mechanism.lock.owner.json.gz"} for p in output.iterdir()):
                    raise ValueError("mechanism requires a fresh output directory")
                storage.atomic_write_json_gz(identity_path, identity)
                storage.atomic_write_json_gz(output / "plan.json.gz", plan)
            if not (output / "plan.json.gz").exists():
                # Recover an interruption between the two campaign metadata writes.
                storage.atomic_write_json_gz(output / "plan.json.gz", plan)
            started, results = time.monotonic(), []
            for position, record in enumerate(selected):
                if sources() != identity["sources"]:
                    raise storage.IdentityMismatch("mechanism sources changed during execution")
                fields = metadata[position]
                name = f"{record['candidate_id']}_s{record['seed']}"
                if not record.get("origin_model_sha256"):
                    results.append(dict(fields, status="unavailable_parent_origin", optimizer_updates=0))
                    storage.atomic_write_json_gz(output / "results.json.gz", results)
                    continue
                payload, provenance = origin_payload(source, parent, record)
                model = restore_model(payload, cfg["shared"], selected_device, record)
                del payload
                # Casting changes the serialization fingerprint, not the represented
                # float32 weight values. Preserve both source and measurement hashes.
                model.double()
                measurement_hash = navigation.model_fingerprint(model)
                job_identity = dict(mechanism=identity, origin=provenance, **fields,
                                    measurement_model_sha256=measurement_hash)
                directory = output / "measurements" / name
                result = completed_result(directory, job_identity) if resume else None
                if result is None:
                    job = AuditJob(directory, job_identity, resume=resume)
                    print(f"mechanism origin={position+1}/{len(selected)} {name} optimizer_updates=0", flush=True)
                    result = run_mechanism(model, recipe, record["seed"] + 911040101, job,
                                           spectrum_config=cfg["shared"])
                    result = dict(result, elapsed_seconds=job.state.get("_elapsed_seconds", 0.))
                if navigation.model_fingerprint(model) != measurement_hash:
                    raise storage.CheckpointIntegrityError("mechanism changed the frozen model")
                row = navigation._clean(dict(result, **fields,
                    source_model_sha256=record["origin_model_sha256"], measurement_model_sha256=measurement_hash,
                    model_unchanged=True, origin_provenance=provenance))
                results.append(row)
                storage.atomic_write_json_gz(directory / "report.json.gz", row)
                storage.atomic_write_json_gz(output / "results.json.gz", results)
                del model
            if sources() != identity["sources"]:
                raise storage.IdentityMismatch("mechanism sources changed during execution")
            summary = dict(contract=CONTRACT, status="complete", planned_origins=len(selected), optimizer_updates=0,
                status_counts={s: sum(r["status"] == s for r in results) for s in sorted({r["status"] for r in results})},
                elapsed_this_invocation_seconds=time.monotonic()-started,
                cumulative_measurement_seconds=sum(r.get("elapsed_seconds", 0.) for r in results),
                results_sha256=navigation._digest(results), plan_sha256=navigation._digest(plan),
                identity_sha256=navigation._digest(identity))
            storage.atomic_write_json_gz(output / "summary.json.gz", summary)
            return summary
    finally:
        navigation._restore_rng(rng)
        torch.set_num_threads(threads)
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = flags


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("smoke", "full"), required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cpu")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args(argv)
    result = run(args.source or resolve_navigation_run("results", "development", args.profile),
                 args.output or resolve_navigation_run("results", "mechanism", args.profile), args.profile,
                 device=args.device, resume=args.resume, plan_only=args.plan_only)
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
