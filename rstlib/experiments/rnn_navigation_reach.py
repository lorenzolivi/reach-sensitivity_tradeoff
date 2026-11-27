"""Remeasure every planned development origin with the fixed pooled endpoint."""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

from rstlib.core import navigation_storage as storage
from rstlib.experiments import rnn_navigation as nav
from rstlib.experiments.navigation_amendment import verify_parent
from rstlib.experiments.navigation_audit_io import AuditJob
from rstlib.experiments.navigation_pooled_reach import CONTRACT, settings, forward_budget, run_probe
from rstlib.experiments.navigation_reach_endpoint import DECLARATION, assert_prospective
from rstlib.experiments.rnn_navigation_audit import origin_payload, restore_model
from rstlib.experiments.rnn_navigation_measurement_check import completed_result


def sources():
    root = Path(__file__).resolve().parents[2]
    names = ["rnn_navigation_reach.py", "navigation_pooled_reach.py", "navigation_reach_endpoint.py",
             "navigation_reach_amendment.json", "navigation_readout_comparison.py",
             "rnn_navigation_audit.py", "rnn_navigation_measurement_check.py"]
    return {**nav.source_hashes(), **{str(Path(__file__).with_name(n).relative_to(root)):
        storage._sha_file(Path(__file__).with_name(n)) for n in names}}


def run(source, output, profile, *, device="cpu", resume=False, plan_only=False):
    source, output = Path(source).resolve(), Path(output).resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("reach output must be separate from its parent bank")
    cfg, parent, records, review = verify_parent(source, profile, stages=("development",))
    recipe = settings(profile, cfg["shared"])
    fields = [{k: r[k] for k in ("candidate_id", "seed", "kappa_act", "eta_G")} for r in records]
    plan = dict(contract=CONTRACT, profile=profile, source=str(source), output=str(output),
        parent_relative_path=os.path.relpath(source, output), parent_records_sha256=nav._digest(records),
        planned_origins=fields, recipe=recipe, budget=forward_budget(recipe, len(records)),
        source_review=review, amendment=storage.read_json(DECLARATION),
        prospective_review=assert_prospective(source, cfg), optimizer_updates=0,
        denominator_policy="All planned origins retained; numerical failures terminal; no replacements",
        inference="plot_all.sh rebuilds the map; requirements and fibers must be reviewed again before freeze")
    if plan_only:
        return plan
    torch = nav.shared._torch()
    selected_device = nav.shared._select_device(device)
    if str(selected_device).startswith("mps"):
        raise ValueError("use CPU or CUDA")
    threads = torch.get_num_threads()
    flags = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    rng = nav._rng_state()
    try:
        if str(selected_device) == "cpu":
            torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        identity = dict(plan=plan, device=str(selected_device),
            environment=nav._runtime_environment(torch, selected_device),
            parent_manifest_sha256=storage._sha_file(storage.resolve_artifact(source / "network_manifest.json")),
            sources=sources())
        output.mkdir(parents=True, exist_ok=True)
        with storage.exclusive_lock(output, filename=".reach.lock"):
            path = output / "reach_identity.json.gz"
            if path.exists():
                if not resume:
                    raise ValueError("reach output exists; use --resume")
                if storage.read_json(path) != identity:
                    raise storage.IdentityMismatch("reach identity changed")
                if not (output / "plan.json.gz").exists():
                    storage.atomic_write_json_gz(output / "plan.json.gz", plan)
            else:
                if any(p.name not in {".reach.lock", ".reach.lock.owner.json.gz"} for p in output.iterdir()):
                    raise ValueError("reach requires an empty output directory")
                storage.atomic_write_json_gz(path, identity)
                storage.atomic_write_json_gz(output / "plan.json.gz", plan)
            started = time.monotonic()
            results = []
            for position, record in enumerate(records):
                if sources() != identity["sources"]:
                    raise storage.IdentityMismatch("reach sources changed during execution")
                name = f"{record['candidate_id']}_s{record['seed']}"
                folder = output / "measurements" / name
                job_identity = dict(reach=identity, candidate_id=record["candidate_id"], seed=record["seed"],
                                    model_sha256=record.get("origin_model_sha256"))
                result = completed_result(folder, job_identity) if resume else None
                if result is None:
                    job = AuditJob(folder, job_identity, resume=resume)
                    print(f"reach origin={position+1}/{len(records)} {name} optimizer_updates=0", flush=True)
                    if not record.get("origin_model_sha256"):
                        job.state["result"] = dict(contract=CONTRACT, status="unavailable_parent_origin",
                            seed=record["seed"], recipe=recipe, optimizer_updates=0)
                        job.commit()
                    else:
                        payload, _ = origin_payload(source, parent, record)
                        model = restore_model(payload, cfg["shared"], selected_device, record)
                        del payload
                        run_probe(dict(model=model, device=selected_device), recipe, record["seed"], job)
                        if nav.model_fingerprint(model) != record["origin_model_sha256"]:
                            raise storage.CheckpointIntegrityError("reach changed the frozen origin")
                        del model
                    result = dict(job.state["result"], elapsed_seconds=job.state["_elapsed_seconds"])
                row = nav._clean(dict(result, **fields[position]))
                results.append(row)
                storage.atomic_write_json_gz(folder / "report.json.gz", row)
                storage.atomic_write_json_gz(output / "results.json.gz", results)
            if sources() != identity["sources"]:
                raise storage.IdentityMismatch("reach sources changed during execution")
            summary = dict(contract=CONTRACT, status="complete", planned_origins=len(records), optimizer_updates=0,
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


def main(argv=None):
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("smoke", "full"), required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cpu")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args(argv)
    result = run(args.source or Path(f"results/exp2_development_{args.profile}/rnn"),
        args.output or Path(f"results/exp2_reach_{args.profile}/rnn"), args.profile,
        device=args.device, resume=args.resume, plan_only=args.plan_only)
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
