"""Separate longer-horizon measurements on frozen navigation checkpoints.

The primary pooled fitting budget, ridge and input law stay fixed.
No training or alteration of a completed navigation archive occurs here.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import time

from rstlib.core import navigation_storage as storage
from rstlib.core import navigation_reach_extension_artifacts as artifacts
from rstlib.experiments import rnn_navigation as nav
from rstlib.experiments.navigation_amendment import verify_parent
from rstlib.experiments.navigation_audit_io import AuditJob
from rstlib.experiments.navigation_exchange_probe import run_probe, validate_recipe
from rstlib.experiments.navigation_pooled_reach import settings as pooled_settings
from rstlib.experiments.rnn_navigation_audit import origin_payload, restore_model
from rstlib.experiments.rnn_navigation_exchange import forward_budget, selected_records, sources as exchange_sources

CONTRACT = artifacts.CONTRACT
PROTOCOL = "navigation_reach_extension_protocol_v1"


def sources():
    root = Path(__file__).resolve().parents[2]
    return {**exchange_sources(), **{str(p.relative_to(root)): storage._sha_file(p)
            for p in (Path(__file__), Path(artifacts.__file__))}}


def configured_protocol(protocol, profile, shared):
    p = copy.deepcopy(protocol)
    allowed = {"contract", "phase", "selection", "readout", "calibration_evidence", "notes"}
    if set(p)-allowed or p.get("contract") != PROTOCOL or p.get("phase") not in ("calibration", "validation"):
        raise ValueError("invalid longer-reach protocol contract, phase or fields")
    selection = p.get("selection", {})
    if set(selection) != {"candidate_ids", "seed_count"}:
        raise ValueError("selection requires candidate_ids and seed_count (null means all)")
    ids, count = selection["candidate_ids"], selection["seed_count"]
    if not isinstance(ids, list) or len(ids) < 2 or len(set(ids)) != len(ids) or any(not isinstance(v, str) or not v for v in ids):
        raise ValueError("declare at least two unique candidate IDs")
    if count is not None and (type(count) is not int or count < 2):
        raise ValueError("seed_count must be null or an integer >=2")
    if p["phase"] == "validation" and count is not None:
        raise ValueError("validation must retain all planned seeds (seed_count=null)")
    original = pooled_settings(profile, shared)
    r = copy.deepcopy(original)
    options = p.get("readout", {})
    required = {"taus", "test_samples", "test_replicates", "warmup_times", "history_times"}
    if set(options) != required:
        raise ValueError("readout requires taus, test_samples, test_replicates, warmup_times and history_times")
    taus = options["taus"]
    if (not isinstance(taus, list) or len(taus) < 2 or any(isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t) or t <= 1 for t in taus)
            or taus != sorted(set(taus)) or not set(original["taus"]).issubset(taus) or max(taus) <= max(original["taus"])):
        raise ValueError("extended taus must retain every original target and add longer targets")
    for key in ("test_samples", "test_replicates"):
        if type(options[key]) is not int or options[key] < original[key]:
            raise ValueError(f"{key} cannot shorten the original instrument")
    for key in ("warmup_times", "history_times"):
        if isinstance(options[key], bool) or not isinstance(options[key], (int, float)) or not math.isfinite(options[key]) or options[key] < 1:
            raise ValueError(f"{key} must be a finite multiplier >=1")
    if options["history_times"] < options["warmup_times"]:
        raise ValueError("target history must cover the network warm-up")
    n = original["total_fitting_samples"] // 3
    r.update(taus=taus, samples_per_block=[n],
        test_samples=options["test_samples"], test_replicates=options["test_replicates"],
        warmup_steps=max(original["warmup_steps"], math.ceil(max(taus)*options["warmup_times"])),
        history_steps=max(original["history_steps"], math.ceil(max(taus)*options["history_times"])),
        stream_design="Original pooled seed namespace; independent histories, paired controls; longer warm-up is explicitly remeasured",
        sample_budget_definition="Primary N unchanged; three independent fitting histories, one pooled fit")
    # Keep the original pooled stream namespace, ridge, threshold and primary tau.
    r = validate_recipe(r)
    return dict(readout=r, selection=selection, primary_total_fitting_samples=original["total_fitting_samples"])


def calibration_evidence(protocol, configured, protocol_path):
    if protocol["phase"] == "calibration":
        if protocol.get("calibration_evidence") is not None:
            raise ValueError("a calibration protocol cannot claim validation evidence")
        return None
    evidence = protocol.get("calibration_evidence")
    if not isinstance(evidence, dict) or set(evidence) != {"summary", "sha256"}:
        raise ValueError("validation requires a completed calibration summary and its SHA256")
    path = Path(evidence["summary"])
    if not path.is_absolute():
        path = protocol_path.parent/path
    if (path.resolve() != (path.parent/"summary.json.gz").resolve()
            or not path.is_file() or storage._sha_file(path) != evidence["sha256"]):
        raise storage.CheckpointIntegrityError("calibration evidence missing or changed")
    verified = artifacts.load(path.parent)
    summary, plan, identity, results = (verified[k] for k in ("summary", "plan", "reach_extension_identity", "results"))
    if (summary.get("contract") != CONTRACT or summary.get("status") != "complete"
            or plan.get("phase") != "calibration" or summary.get("plan_sha256") != nav._digest(plan)
            or summary.get("identity_sha256") != nav._digest(identity) or identity.get("plan") != plan
            or summary.get("results_sha256") != nav._digest(results)
            or not any(r.get("status") == "complete" for r in results)
            or plan["settings"]["readout"] != configured["readout"]
            or plan["settings"]["selection"]["candidate_ids"] != configured["selection"]["candidate_ids"]):
        raise storage.CheckpointIntegrityError("validation protocol differs from completed calibration")
    return dict(summary=str(path.resolve()), sha256=evidence["sha256"], plan_sha256=summary["plan_sha256"])


def prepare(source, output, profile, protocol_path):
    source, output, protocol_path = (Path(p).resolve() for p in (source, output, protocol_path))
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("reach extension output must be separate from its parent")
    protocol = json.loads(protocol_path.read_text())
    stage = "validation" if protocol.get("phase") == "validation" else "development"
    manifest = storage.read_json(source/"network_manifest.json")
    refinement = manifest.get("contract") == "supplemental_navigation_front_refinement_v1"
    if refinement:
        from rstlib.core.navigation_refinement_artifacts import load_refinement
        from rstlib.experiments.navigation_amendment import source_review
        cfg, parent, records, review = load_refinement(source, profile)
        expected = "confirmation" if stage == "validation" else "calibration"
        if review["stage"] != expected:
            raise ValueError("reach protocol phase differs from supplemental refinement phase")
        current = nav.source_hashes()
        source_review({k: v for k, v in parent["source_hashes"].items() if k in current}, current, purpose="measurement")
    else:
        cfg, parent, records, review = verify_parent(source, profile, stages=(stage,))
    configured = configured_protocol(protocol, profile, cfg["shared"])
    evidence = calibration_evidence(protocol, configured, protocol_path)
    if evidence:
        calibration = Path(evidence["summary"]).resolve().parent
        if output == calibration or calibration in output.parents or output in calibration.parents:
            raise ValueError("reach extension output overlaps its calibration archive")
    if stage == "validation" and not refinement:
        frozen = storage.read_json(source/"frozen_navigation.json")
        if (frozen.get("sha256") != nav._digest(frozen["payload"])
                or parent.get("frozen_sha256") != frozen["sha256"]
                or parent["source_hashes"] != frozen["payload"].get("source_hashes")):
            raise storage.CheckpointIntegrityError("validation parent differs from its frozen identity")
    selected_settings = copy.deepcopy(configured)
    if selected_settings["selection"]["seed_count"] is None:
        selected_settings["selection"]["seed_count"] = len(parent["planned_seeds"])
    indexed = {(r["candidate_id"], r["seed"]): r for r in records}
    selected = [indexed[r["candidate_id"], r["seed"]] for r in selected_records(records, selected_settings)]
    fields = [{k: row.get(k) for k in ("candidate_id", "seed", "kappa_act", "eta_G", "origin_model_sha256")} for row in selected]
    # Verify small committed case receipts before trusting selected rows.
    for row in selected:
        terminal = storage.read_json(source/"checkpoints"/"terminal"/f"{row['candidate_id']}_s{row['seed']}.json.gz")
        network = next(n for n in parent["networks"] if (n["candidate_id"], n["seed"]) == (row["candidate_id"], row["seed"]))
        body = terminal["payload"]
        fields_to_match = ("contract", "scientific_config_sha256", "source_hashes", "stage", "planned_seeds", "frozen_sha256", "device")
        if (terminal.get("sha256") != nav._digest(body) or body.get("records") != [row]
                or body.get("network") != network
                or any(body.get("identity", {}).get(k) != parent.get(k) for k in fields_to_match)):
            raise storage.CheckpointIntegrityError("reach extension parent case receipt differs")
    budget = forward_budget(configured["readout"], len(selected), cfg["shared"]["hidden_size"])
    plan = dict(contract=CONTRACT, profile=profile, phase=protocol["phase"], source=str(source), output=str(output),
        protocol=protocol, protocol_sha256=nav._digest(protocol), settings=configured, calibration_evidence=evidence,
        planned_origins=fields, parent_records_sha256=nav._digest(records), source_review=review,
        spectral_support={k: cfg["shared"][k] for k in ("tau_min", "tau_max", "beta_resolution_floor", "family_ks_tolerance")},
        budget=budget, optimizer_updates=0,
        scope="Supplementary frozen-backbone measurements; original reach endpoints and frozen primary validation unchanged",
        transfer="Parent metadata, selected terminal case receipts and intact selected origin checkpoint directories; no original reach chunks needed",
        denominator_policy="All declared control/seed cases retained, including failures; no result-dependent replacements")
    return plan, cfg, parent, selected


def run(source, output, profile, *, protocol, device="cpu", resume=False, plan_only=False):
    plan, cfg, parent, selected = prepare(source, output, profile, protocol)
    if plan_only:
        return plan
    source, output = Path(source).resolve(), Path(output).resolve()
    torch = nav.shared._torch()
    selected_device = nav.shared._select_device(device)
    if str(selected_device).startswith("mps"):
        raise ValueError("reach extension supports CPU or CUDA")
    threads, rng = torch.get_num_threads(), nav._rng_state()
    flags = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    try:
        if str(selected_device) == "cpu":
            torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        identity = dict(plan=plan, device=str(selected_device), environment=nav._runtime_environment(torch, selected_device),
            parent_manifest_sha256=storage._sha_file(storage.resolve_artifact(source/"network_manifest.json")), sources=sources())
        if resume and not (output/"reach_extension_identity.json.gz").is_file():
            raise storage.IdentityMismatch("resume requires an existing reach extension identity")
        output.mkdir(parents=True, exist_ok=True)
        with storage.exclusive_lock(output, filename=".reach_extension.lock"):
            marker = output/"reach_extension_identity.json.gz"
            if marker.exists():
                if not resume or storage.read_json(marker) != identity:
                    raise storage.IdentityMismatch("use resume only with the unchanged extension identity")
            else:
                if any(p.name not in {".reach_extension.lock", ".reach_extension.lock.owner.json.gz"} for p in output.iterdir()):
                    raise ValueError("reach extension requires a fresh output directory")
                storage.atomic_write_json_gz(marker, identity)
            storage.atomic_write_json_gz(output/"plan.json.gz", plan)
            started, results = time.monotonic(), []
            for index, row in enumerate(selected):
                if sources() != identity["sources"]:
                    raise storage.IdentityMismatch("reach extension code changed during execution")
                folder = output/"measurements"/f"{row['candidate_id']}_s{row['seed']}"
                job_identity = dict(reach_extension=identity, **plan["planned_origins"][index])
                measured = storage.completed_result(folder, job_identity) if resume else None
                if measured is None:
                    job = AuditJob(folder, job_identity, resume=resume)
                    print(f"reach extension origin={index+1}/{len(selected)} {row['candidate_id']}_s{row['seed']} optimizer_updates=0", flush=True)
                    if not row.get("origin_model_sha256"):
                        job.state["result"] = dict(status="unavailable_parent_origin", seed=row["seed"], optimizer_updates=0,
                            recipe=plan["settings"]["readout"])
                        job.commit()
                    else:
                        payload, _ = origin_payload(source, parent, row)
                        model = restore_model(payload, cfg["shared"], selected_device, row)
                        del payload
                        run_probe(dict(model=model, device=selected_device), plan["settings"]["readout"], row["seed"], cfg["shared"], job)
                        if nav.model_fingerprint(model) != row["origin_model_sha256"]:
                            raise storage.CheckpointIntegrityError("reach extension changed its frozen model")
                        del model
                    measured = dict(job.state["result"], elapsed_seconds=job.state.get("_elapsed_seconds", 0.))
                results.append(nav._clean(dict(measured, **plan["planned_origins"][index])))
                storage.atomic_write_json_gz(output/"results.json.gz", results)
            if sources() != identity["sources"]:
                raise storage.IdentityMismatch("reach extension sources changed")
            summary = dict(contract=CONTRACT, status="complete", phase=plan["phase"], optimizer_updates=0,
                planned_origins=len(selected), elapsed_this_invocation_seconds=time.monotonic()-started,
                cumulative_measurement_seconds=sum(r.get("elapsed_seconds", 0.) for r in results),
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
    for name in ("source", "output", "protocol"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cpu")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args(argv)
    print(json.dumps(run(args.source, args.output, args.profile, protocol=args.protocol,
        device=args.device, resume=args.resume, plan_only=args.plan_only), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
