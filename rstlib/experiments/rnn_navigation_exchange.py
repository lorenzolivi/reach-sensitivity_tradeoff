"""Separate, resumable pooled-reach exchange calibration on development origins.

No optimizer is constructed. This stage does not alter the navigation bank,
freeze, validation protocol, historical scaling archive or manuscript.
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

from rstlib.core import navigation_storage as storage
from rstlib.core.io_utils import resolve_navigation_run
from rstlib.experiments import rnn_navigation as nav
from rstlib.experiments.navigation_amendment import verify_parent
from rstlib.experiments.navigation_audit_io import AuditJob
from rstlib.experiments.navigation_pooled_reach import settings as pooled_settings
from rstlib.experiments.navigation_exchange_probe import CONTRACT, RNG_NAMESPACE, validate_recipe, run_probe
from rstlib.experiments.rnn_navigation_audit import origin_payload, restore_model
from rstlib.experiments.rnn_navigation_measurement_check import completed_result


def sources():
    root = Path(__file__).resolve().parents[2]
    names = ("rnn_navigation_exchange.py", "navigation_exchange_probe.py", "navigation_pooled_reach.py",
        "navigation_readout_comparison.py", "navigation_scaling_probe.py", "navigation_matched_spectrum.py",
        "navigation_audit_io.py", "rnn_navigation_audit.py", "rnn_navigation_measurement_check.py")
    return {**nav.source_hashes(), **{str(Path(__file__).with_name(n).relative_to(root)):
        storage._sha_file(Path(__file__).with_name(n)) for n in names}}


def settings(profile, cfg, overrides=None):
    recipe = pooled_settings(profile, cfg)
    recipe.update(contract=CONTRACT, rng_namespace=RNG_NAMESPACE,
        samples_per_block=[32, 64, 128, 256] if profile == "smoke" else [4096, 8192, 16384, 32768],
        stream_design="SeedSequence([network_seed,79800000,fit_or_test,stream,part]); paired across controls, nested across budgets",
        sample_budget_definition="N=3n total scored rows in one pooled fit across three independent histories")
    selection = dict(candidate_ids=["k002_e000", "k002_e001", "k002_e002"], seed_count=3)
    for key, value in (overrides or {}).items():
        if key in selection:
            selection[key] = copy.deepcopy(value)
        elif key in {"samples_per_block", "test_replicates", "test_samples", "chunk_steps"}:
            recipe[key] = copy.deepcopy(value)
        else:
            raise ValueError(f"unknown or fixed exchange setting: {key}")
    ids = selection["candidate_ids"]
    if (not isinstance(ids, list) or len(ids) < 2 or any(not isinstance(v, str) or not v for v in ids)
            or len(ids) != len(set(ids))):
        raise ValueError("candidate_ids must name at least two distinct physical controls")
    if type(selection["seed_count"]) is not int or selection["seed_count"] < 2:
        raise ValueError("seed_count must be an integer >=2")
    return dict(readout=validate_recipe(recipe), selection=selection)


def selected_records(records, configured):
    ids = configured["selection"]["candidate_ids"]
    if set(ids)-{r["candidate_id"] for r in records}:
        raise ValueError("declared exchange controls are absent from the parent")
    all_seeds = sorted({r["seed"] for r in records})
    count = configured["selection"]["seed_count"]
    if count > len(all_seeds):
        raise ValueError("requested paired seed count exceeds the planned parent bank")
    # Deterministic positions, not selection by scores, convergence or fits.
    positions = [int(i*(len(all_seeds)-1)/(count-1)+.5) for i in range(count)]
    seeds = [all_seeds[i] for i in positions]
    rows = {(r["candidate_id"], r["seed"]): r for r in records}
    if len(rows) != len(records) or any((c, s) not in rows for c in ids for s in seeds):
        raise ValueError("exchange requires complete planned pairing at the declared controls")
    return [dict(rows[c, s], measurement_role="declared_front_calibration") for c in ids for s in seeds]


def forward_budget(recipe, count, hidden_size=None):
    steps = ((3+recipe["test_replicates"])*recipe["warmup_steps"]
             + 3*max(recipe["samples_per_block"])+recipe["test_replicates"]*recipe["test_samples"])
    # Dense Gram matrices dominate raw storage. Compression is data dependent.
    stats_bytes = (3*len(recipe["samples_per_block"])*(hidden_size+1)*(hidden_size+2)//2*8
                   if hidden_size is not None else None)
    return dict(optimizer_updates=0, per_origin_forward_steps=steps, total_forward_steps=count*steps,
        pooled_fits_per_origin=len(recipe["samples_per_block"]),
        per_origin_uncompressed_gram_bytes=stats_bytes,
        storage_note="compressed packed-upper-triangle fitting Gram/cross statistics, compact held-out error/rate sums and two checkpoint generations; no hidden-feature or per-row prediction archives")


def run(source, output, profile, *, device="cpu", resume=False, plan_only=False, overrides=None):
    source, output = Path(source).resolve(), Path(output).resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("exchange output must be separate from its completed parent")
    cfg, parent, records, review = verify_parent(source, profile, stages=("development",))
    configured = settings(profile, cfg["shared"], overrides)
    selected = selected_records(records, configured)
    fields = [{key: row[key] for key in ("candidate_id", "seed", "kappa_act", "eta_G", "measurement_role")}
              for row in selected]
    plan = dict(contract=CONTRACT, profile=profile, source=str(source), output=str(output),
        planned_origins=fields, settings=configured, optimizer_updates=0,
        source_review=review, parent_records_sha256=nav._digest(records),
        spectral_support={k: cfg["shared"][k] for k in ("tau_min", "tau_max", "beta_resolution_floor", "family_ks_tolerance")},
        budget=forward_budget(configured["readout"], len(selected), cfg["shared"]["hidden_size"]),
        seed_selection="equally spaced positions including first and last in sorted planned development seeds; default three selects first, middle, last",
        selection_scope="physical controls fixed before this measurement; front controls informed by prior development, no claim of held-out selection",
        denominator_policy="all declared origins retained, including unavailable origins and terminal numerical failures; no replacements",
        prospective_scope="development calibration only; no validation archive is opened or used, no automatic hypothesis, range or tolerance selection",
        protocol_decision="review the measured range, family diagnostics, censoring and precision before declaring any future held-out exchange test",
        inference="R=log H; the exchange elasticity is d log(log H)/d log S. Neither R nor observed H is calculated from fitted beta.")
    if plan_only:
        return plan
    torch = nav.shared._torch()
    selected_device = nav.shared._select_device(device)
    if str(selected_device).startswith("mps"):
        raise ValueError("exchange supports CPU or CUDA")
    threads, rng = torch.get_num_threads(), nav._rng_state()
    flags = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    try:
        if str(selected_device) == "cpu":
            torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        identity = dict(plan=plan, device=str(selected_device), environment=nav._runtime_environment(torch, selected_device),
            parent_manifest_sha256=storage._sha_file(storage.resolve_artifact(source/"network_manifest.json")), sources=sources())
        output.mkdir(parents=True, exist_ok=True)
        with storage.exclusive_lock(output, filename=".exchange.lock"):
            identity_path = output/"exchange_identity.json.gz"
            if identity_path.exists():
                if not resume:
                    raise ValueError("exchange output exists; use --resume")
                if storage.read_json(identity_path) != identity:
                    raise storage.IdentityMismatch("exchange parent, settings, sources or backend changed")
            else:
                if any(p.name not in {".exchange.lock", ".exchange.lock.owner.json.gz"} for p in output.iterdir()):
                    raise ValueError("exchange requires an empty output directory")
                storage.atomic_write_json_gz(identity_path, identity)
                storage.atomic_write_json_gz(output/"plan.json.gz", plan)
            if not (output/"plan.json.gz").exists():
                storage.atomic_write_json_gz(output/"plan.json.gz", plan)
            started, results = time.monotonic(), []
            for i, row in enumerate(selected):
                if sources() != identity["sources"]:
                    raise storage.IdentityMismatch("exchange sources changed during execution")
                folder = output/"measurements"/f"{row['candidate_id']}_s{row['seed']}"
                job_identity = dict(exchange=identity, candidate_id=row["candidate_id"], seed=row["seed"],
                    model_sha256=row.get("origin_model_sha256"))
                result = completed_result(folder, job_identity) if resume else None
                if result is None:
                    job = AuditJob(folder, job_identity, resume=resume)
                    print(f"exchange origin={i+1}/{len(selected)} {row['candidate_id']}_s{row['seed']} optimizer_updates=0", flush=True)
                    if not row.get("origin_model_sha256"):
                        job.state["result"] = dict(contract=CONTRACT, status="unavailable_parent_origin", optimizer_updates=0,
                            seed=row["seed"], recipe=configured["readout"])
                        job.commit()
                    else:
                        payload, _ = origin_payload(source, parent, row)
                        model = restore_model(payload, cfg["shared"], selected_device, row)
                        del payload
                        run_probe(dict(model=model, device=selected_device), configured["readout"], row["seed"], cfg["shared"], job)
                        if nav.model_fingerprint(model) != row["origin_model_sha256"]:
                            raise storage.CheckpointIntegrityError("exchange changed frozen origin weights")
                        del model
                    result = dict(job.state["result"], elapsed_seconds=job.state["_elapsed_seconds"])
                measured = nav._clean(dict(result, **fields[i]))
                results.append(measured)
                storage.atomic_write_json_gz(folder/"report.json.gz", measured)
                storage.atomic_write_json_gz(output/"results.json.gz", results)
            if sources() != identity["sources"]:
                raise storage.IdentityMismatch("exchange sources changed during execution")
            summary = dict(contract=CONTRACT, status="complete", planned_origins=len(selected), optimizer_updates=0,
                status_counts={s: sum(r["status"] == s for r in results) for s in sorted({r["status"] for r in results})},
                elapsed_this_invocation_seconds=time.monotonic()-started,
                cumulative_measurement_seconds=sum(r["elapsed_seconds"] for r in results),
                results_sha256=nav._digest(results), plan_sha256=nav._digest(plan), identity_sha256=nav._digest(identity))
            storage.atomic_write_json_gz(output/"summary.json.gz", summary)
            return summary
    finally:
        nav._restore_rng(rng)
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
    parser.add_argument("--set", action="append", default=[], metavar="KEY=JSON_VALUE")
    args = parser.parse_args(argv)
    overrides = {}
    for entry in args.set:
        key, separator, value = entry.partition("=")
        if not separator or key in overrides:
            parser.error("--set requires unique KEY=JSON_VALUE entries")
        try:
            overrides[key] = json.loads(value)
        except ValueError:
            parser.error(f"invalid JSON setting: {key}")
    result = run(args.source or resolve_navigation_run("results", "development", args.profile),
        args.output or resolve_navigation_run("results", "exchange", args.profile), args.profile,
        device=args.device, resume=args.resume, plan_only=args.plan_only, overrides=overrides)
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
