"""Declared, forward-only Lyapunov remeasurement of completed saved origins.

No optimizer is constructed and no parent archive is written. A JSON protocol
fixes selection and measurement settings; validation additionally requires a
hash-verified completed development calibration with the same instrument.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
import time

from rstlib.core import navigation_storage as storage
from rstlib.core.navigation_artifacts import verify_parent as read_parent, FIBER_CONTRACT
from rstlib.experiments import rnn_navigation as navigation
from rstlib.experiments.navigation_amendment import source_review
from rstlib.experiments.navigation_audit_io import AuditJob
from rstlib.experiments.navigation_audit_lyapunov import _settings, run_lyapunov
from rstlib.experiments.rnn_navigation_audit import origin_payload, restore_model


CONTRACT = "saved_origin_lyapunov_extension_v1"
SEED_OFFSET = 90000000
MEASUREMENT_KEYS = {"dtype", "trajectories", "tangent_orientations", "state_washout",
    "tangent_warmup", "scored_steps", "block_steps", "chunk_steps", "checkpoint_chunks",
    "absolute_tolerance", "relative_tolerance", "sign_margin", "checkpoints"}
INTEGER_KEYS = {"trajectories", "tangent_orientations", "state_washout", "tangent_warmup",
    "scored_steps", "block_steps", "chunk_steps", "checkpoint_chunks"}
CPU_THREAD_ENV = ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "VECLIB_MAXIMUM_THREADS",
                  "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS")


def sources():
    root = Path(__file__).resolve().parents[2]
    names = (Path(__file__), Path(__file__).with_name("rnn_navigation_audit.py"),
             Path(__file__).with_name("navigation_audit_io.py"),
             Path(__file__).with_name("navigation_amendment.py"))
    return {**navigation.source_hashes(), **{str(p.relative_to(root)): storage._sha_file(p) for p in names}}


def _separate(source, output):
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("extension output must be disjoint from its parent archive")


def _hash_artifact(source, name):
    return storage._sha_file(storage.resolve_artifact(source / name))


def baseline_settings(cfg):
    """The archived native FP32 recipe is the default calibration instrument."""
    return navigation.long_lyapunov_settings(cfg["navigation"], "float32")


def normalize_protocol(protocol, cfg):
    if not isinstance(protocol, dict):
        raise ValueError("protocol must be a JSON object")
    allowed = {"contract", "phase", "measurement", "selection", "validation_selection", "closure", "development_evidence", "description"}
    if set(protocol) - allowed or protocol.get("contract") != CONTRACT:
        raise ValueError("unknown protocol fields or extension contract")
    if protocol.get("phase") not in ("development_calibration", "validation_confirmation"):
        raise ValueError("protocol phase must be development_calibration or validation_confirmation")
    raw = protocol.get("measurement", {})
    if not isinstance(raw, dict) or set(raw) - MEASUREMENT_KEYS:
        raise ValueError("unknown Lyapunov measurement setting")
    settings = dict(baseline_settings(cfg), **raw)
    # Recompute standard checkpoints if the duration was explicitly changed.
    if "scored_steps" in raw and "checkpoints" not in raw:
        settings["checkpoints"] = [settings["scored_steps"] // n for n in (8, 4, 2, 1)]
    for key in INTEGER_KEYS:
        if type(settings.get(key)) is not int:
            raise ValueError(f"measurement {key} must be an integer")
    for key in ("absolute_tolerance", "relative_tolerance", "sign_margin"):
        value = settings.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"measurement {key} must be finite")
    points = settings.get("checkpoints", [])
    if not isinstance(points, list) or any(type(x) is not int or x <= 0 or x > settings["scored_steps"] for x in points):
        raise ValueError("checkpoints must be positive integer scored-step counts within the duration")
    recipe = _settings(settings)
    if recipe["trajectories"] < 2 or recipe["scored_steps"] < 4 * recipe["block_steps"]:
        raise ValueError("extension requires at least two input trajectories and four scored blocks")
    for name in ("selection", "validation_selection"):
        if name == "validation_selection" and name not in protocol:
            continue
        selection = protocol.get(name)
        if not isinstance(selection, dict) or set(selection) != {"candidate_ids", "paired_seeds"}:
            raise ValueError(f"{name} must declare candidate_ids and paired_seeds")
        for key, kind in (("candidate_ids", str), ("paired_seeds", int)):
            value = selection[key]
            if value == "all":
                continue
            if (not isinstance(value, list) or not value or any(type(v) is not kind for v in value)
                    or len(set(value)) != len(value)):
                raise ValueError(f"{name} {key} must be all or a nonempty unique list")
    closure = protocol.get("closure", {})
    closure_defaults = dict(bootstrap_replicates=1000, bootstrap_seed=20261117,
                            confidence_level=.95, beta_boundary_tolerance=.05)
    if not isinstance(closure, dict) or set(closure) - set(closure_defaults):
        raise ValueError("unknown closure setting")
    closure = dict(closure_defaults, **closure)
    for name in ("bootstrap_replicates", "bootstrap_seed"):
        if type(closure[name]) is not int or closure[name] < (2 if name == "bootstrap_replicates" else 0):
            raise ValueError(f"invalid closure {name}")
    if any(type(closure[k]) not in (float, int) or not math.isfinite(closure[k]) for k in
           ("confidence_level", "beta_boundary_tolerance")):
        raise ValueError("closure confidence and boundary tolerance must be numbers")
    if not (0 < closure["confidence_level"] < 1) or not (0 < closure["beta_boundary_tolerance"] < math.inf):
        raise ValueError("closure confidence and boundary tolerance must be finite and positive")
    normalized = copy.deepcopy(protocol)
    normalized.update(measurement=recipe, closure=closure)
    return normalized, recipe


def select_records(records, selection):
    ids = sorted({r["candidate_id"] for r in records}) if selection["candidate_ids"] == "all" else sorted(selection["candidate_ids"])
    seeds = sorted({r["seed"] for r in records}) if selection["paired_seeds"] == "all" else sorted(selection["paired_seeds"])
    by_key = {(r["candidate_id"], r["seed"]): r for r in records}
    if len(by_key) != len(records):
        raise storage.CheckpointIntegrityError("parent contains duplicate candidate/seed records")
    keys = [(candidate, seed) for candidate in ids for seed in seeds]
    if not keys or any(key not in by_key for key in keys):
        raise ValueError("selected controls require the same complete planned paired-seed ledger")
    if any(Path(candidate).name != candidate or candidate in (".", "..") for candidate in ids):
        raise ValueError("candidate IDs must be local names")
    return [by_key[key] for key in keys]


def verify_parent(source, profile):
    cfg, manifest, records, _ = read_parent(source, profile, stages=("development", "validation"))
    if manifest.get("contract") == FIBER_CONTRACT:
        from rstlib.experiments.rnn_navigation_fiber import sources as fiber_sources
        current = fiber_sources()
        identity = storage.read_json(source / "fiber_identity.json.gz")
        plan = storage.read_json(source / "plan.json.gz")
        instrument = storage.read_json(source / "fiber_instrument.json.gz")
        if (identity.get("plan") != plan or identity.get("sources") != manifest["source_hashes"]
                or instrument.get("sha256") != navigation._digest(instrument.get("payload"))
                or instrument["sha256"] != manifest.get("frozen_sha256")
                or instrument["payload"].get("plan_sha256") != navigation._digest(plan)
                or instrument["payload"].get("sources") != manifest["source_hashes"]
                or instrument["payload"].get("scientific_config_sha256") != manifest["scientific_config_sha256"]):
            raise storage.CheckpointIntegrityError("fiber parent plan or instrument identity differs")
    else:
        current = navigation.source_hashes()
    review = source_review(manifest["source_hashes"], current, purpose="measurement")
    if manifest["stage"] == "validation":
        frozen = storage.read_json(source / "frozen_navigation.json.gz")
        if (frozen.get("sha256") != navigation._digest(frozen.get("payload"))
                or frozen["sha256"] != manifest.get("frozen_sha256")):
            raise storage.CheckpointIntegrityError("validation frozen artifact differs from the completed bank")
    return cfg, manifest, records, review


def verify_selected_receipts(source, manifest, selected):
    hashes = {}
    for record in selected:
        name = f"{record['candidate_id']}_s{record['seed']}"
        path = source / "checkpoints" / "terminal" / f"{name}.json.gz"
        envelope = storage.read_json(path)
        receipt = envelope.get("payload", {})
        if (envelope.get("sha256") != navigation._digest(receipt) or receipt.get("records") != [record]
                or any(receipt.get("identity", {}).get(k) != manifest.get(k) for k in
                       ("contract", "scientific_config_sha256", "source_hashes", "stage", "planned_seeds", "frozen_sha256"))):
            raise storage.CheckpointIntegrityError(f"parent terminal receipt differs: {name}")
        hashes[name] = storage._sha_file(path)
        if record.get("origin_model_sha256"):
            directory = source / "checkpoints" / "origins" / name
            if not (directory / "identity.json.gz").is_file() or not list(directory.glob("generation-*.manifest.json.gz")):
                raise storage.CheckpointIntegrityError(f"saved origin checkpoint missing: {name}")
    return hashes


def verify_development_evidence(protocol, recipe, selected, source):
    evidence = protocol.get("development_evidence")
    if not isinstance(evidence, dict) or set(evidence) != {"archive", "summary_sha256", "protocol_sha256", "validation_outcomes_used", "reviewed_sufficient", "review_note"}:
        raise ValueError("validation requires a declared development_evidence archive, hashes and validation_outcomes_used=false")
    if evidence["validation_outcomes_used"] is not False:
        raise ValueError("validation settings must be calibrated without validation outcomes")
    if (evidence["reviewed_sufficient"] is not True or not isinstance(evidence["review_note"], str)
            or not evidence["review_note"].strip()):
        raise ValueError("validation requires an explicit calibration sufficiency review and a nonempty note; completion alone is insufficient")
    directory = Path(evidence["archive"]).expanduser().resolve()
    _separate(directory, source)
    if _hash_artifact(directory, "summary.json") != evidence["summary_sha256"]:
        raise storage.CheckpointIntegrityError("development evidence summary hash differs")
    summary = storage.read_json(directory / "summary.json")
    plan = storage.read_json(directory / "plan.json")
    identity = storage.read_json(directory / "extension_identity.json")
    results = storage.read_json(directory / "results.json")
    if (summary.get("status") != "complete" or summary.get("contract") != CONTRACT
            or summary.get("results_sha256") != navigation._digest(results)
            or summary.get("plan_sha256") != navigation._digest(plan)
            or summary.get("identity_sha256") != navigation._digest(identity)
            or identity.get("plan") != plan
            or plan.get("protocol", {}).get("phase") != "development_calibration"
            or plan.get("stage") != "development"
            or navigation._digest(plan["protocol"]) != evidence["protocol_sha256"]
            or plan.get("recipe") != recipe):
        raise storage.CheckpointIntegrityError("development evidence identity or calibrated recipe differs")
    if (protocol["selection"] != plan["protocol"].get("validation_selection")
            or protocol["closure"] != plan["protocol"]["closure"]):
        raise ValueError("validation selection and analysis must match the development-declared plan")
    if {r["seed"] for r in selected} & {r["seed"] for r in plan["selected_origins"]}:
        raise ValueError("validation requires fresh network seeds relative to development evidence")
    # Verify every claimed completed measurement, not just the summary envelope.
    expected = {(row["candidate_id"], row["seed"]) for row in plan["selected_origins"]}
    actual = [(row["candidate_id"], row["seed"]) for row in results]
    if len(set(actual)) != len(actual) or set(actual) != expected:
        raise storage.CheckpointIntegrityError("development evidence result ledger differs from its plan")
    if not any(row.get("status") == "measured" for row in results):
        raise ValueError("development evidence contains no measured calibration origin")
    for row in results:
        if row.get("status") == "unavailable_parent_origin":
            continue
        folder = directory / "measurements" / f"{row['candidate_id']}_s{row['seed']}"
        if row["measurement_identity"].get("extension") != identity:
            raise storage.CheckpointIntegrityError("development measurement names another campaign")
        result = storage.completed_result(folder, row["measurement_identity"])
        if result is None or any(row.get(k) != v for k, v in result.items()):
            raise storage.CheckpointIntegrityError("development measurement receipt differs")
    return dict(evidence, archive=str(directory), evidence_scope="declared development calibration; no automatic validation tuning")


def budget(recipe, origins, hidden_size):
    r, o, steps = recipe["trajectories"], recipe["tangent_orientations"], recipe["scored_steps"]
    total = recipe["state_washout"] + recipe["tangent_warmup"] + steps
    chunks = math.ceil(steps / recipe["chunk_steps"]) + 2 * len(recipe["checkpoints"])
    # Uncompressed numerical payload estimate, excluding compression/NPZ headers,
    # rolling checkpoints, reports and matched-spectrum arrays. Not a disk bound.
    payload = origins * (steps * r * o * 8 + chunks * (r * hidden_size * 8 + r * 2 * 8))
    return dict(planned_origins=origins, optimizer_updates=0,
        unique_state_steps=origins*r*total, executed_state_steps=origins*r*o*total,
        tangent_steps=origins*r*o*total,
        normalized_tangent_steps=origins*r*o*(recipe["tangent_warmup"] + steps),
        scored_log_norms=origins*r*o*steps, estimated_uncompressed_chunk_bytes=payload,
        storage_scope="estimate of score chunk arrays; compression, filesystem allocation, checkpoints and spectrum files excluded")


def run(source, output, profile, *, protocol, device="cpu", cpu_threads=1,
        resume=False, plan_only=False):
    if isinstance(cpu_threads, bool) or not isinstance(cpu_threads, int) or cpu_threads < 1:
        raise ValueError("cpu_threads must be a positive integer")
    if device not in ("cpu", "cuda", "auto"):
        raise ValueError("device must be cpu, cuda or auto")
    if device == "cuda" and cpu_threads != 1:
        raise ValueError("nondefault cpu_threads requires CPU execution")
    source, output = Path(source).resolve(), Path(output).resolve()
    _separate(source, output)
    cfg, parent, records, review = verify_parent(source, profile)
    protocol, recipe = normalize_protocol(protocol, cfg)
    validation = parent["stage"] == "validation"
    if validation != (protocol["phase"] == "validation_confirmation"):
        raise ValueError("protocol phase differs from parent stage")
    selected = select_records(records, protocol["selection"])
    receipts = verify_selected_receipts(source, parent, selected)
    evidence = verify_development_evidence(protocol, recipe, selected, source) if validation else None
    if evidence is not None:
        _separate(Path(evidence["archive"]), output)
    metadata = [{k: row[k] for k in ("candidate_id", "seed", "kappa_act", "eta_G")} for row in selected]
    parent_hashes = {name: _hash_artifact(source, name) for name in
                     ("resolved_config.json", "network_manifest.json", "bank_records.json", "source_hashes.json")}
    if validation:
        parent_hashes["frozen_navigation.json"] = _hash_artifact(source, "frozen_navigation.json")
    plan = dict(contract=CONTRACT, profile=profile, stage=parent["stage"], source=str(source), output=str(output),
        protocol=protocol, protocol_sha256=navigation._digest(protocol), recipe=recipe,
        baseline_recipe=baseline_settings(cfg), selected_origins=metadata, planned_origins=len(selected),
        parent_artifact_sha256=parent_hashes, parent_terminal_sha256=receipts, source_review=review,
        development_evidence=evidence, spectral_support=cfg["shared"], optimizer_updates=0,
        execution=dict(requested_device=device, cpu_threads=cpu_threads,
            scope="CPU intra-operation limit; native BLAS limits are set before Python startup and recorded at execution"),
        budget=budget(recipe, len(selected), int(cfg["shared"]["hidden_size"])),
        seed_policy="native network_seed+90000000; role/trajectory-index streams; orientations paired within each input trajectory",
        comparison_scope="common input/orientation prefixes are matched; changing batch size or backend can change floating-point rounding; existing measurements are not appended",
        scope="separate secondary saved-origin measurement; original training, selection and validation endpoints unchanged")
    if plan_only:
        return plan
    torch = navigation.shared._torch()
    selected_device = navigation.shared._select_device(device)
    if str(selected_device).startswith("mps"):
        raise ValueError("extension requires CPU or CUDA")
    if str(selected_device) != "cpu" and cpu_threads != 1:
        raise ValueError("nondefault cpu_threads requires CPU execution")
    threads, rng = torch.get_num_threads(), navigation._rng_state()
    flags = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    try:
        if str(selected_device) == "cpu":
            torch.set_num_threads(cpu_threads)
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        identity = dict(plan=plan, device=str(selected_device),
            environment=navigation._runtime_environment(torch, selected_device), sources=sources())
        if str(selected_device) == "cpu":
            identity["cpu_execution"] = dict(intraop_threads=torch.get_num_threads(),
                interop_threads=torch.get_num_interop_threads(),
                thread_environment={name: os.environ.get(name) for name in CPU_THREAD_ENV})
        output.mkdir(parents=True, exist_ok=True)
        with storage.exclusive_lock(output, filename=".lyapunov_extension.lock"):
            identity_path = output / "extension_identity.json.gz"
            if identity_path.exists():
                if not resume:
                    raise ValueError("extension output exists; use --resume for the identical protocol")
                if storage.read_json(identity_path) != identity:
                    raise storage.IdentityMismatch("extension protocol, parent, source or backend changed")
            else:
                if resume:
                    raise ValueError("cannot resume without an extension identity")
                if any(p.name not in {".lyapunov_extension.lock", ".lyapunov_extension.lock.owner.json.gz"} for p in output.iterdir()):
                    raise ValueError("extension requires a fresh output directory")
                storage.atomic_write_json_gz(identity_path, identity)
            plan_path = output / "plan.json.gz"
            if plan_path.exists() and storage.read_json(plan_path) != plan:
                raise storage.CheckpointIntegrityError("extension plan differs from identity")
            storage.atomic_write_json_gz(plan_path, plan)
            started, results = time.monotonic(), []
            for index, record in enumerate(selected):
                if sources() != identity["sources"] or any(_hash_artifact(source, name) != digest for name, digest in parent_hashes.items()):
                    raise storage.IdentityMismatch("extension sources or archived parent changed during measurement")
                fields = metadata[index]
                if not record.get("origin_model_sha256"):
                    results.append(dict(fields, status="unavailable_parent_origin", optimizer_updates=0))
                    storage.atomic_write_json_gz(output / "results.json.gz", results)
                    continue
                payload, provenance = origin_payload(source, parent, record)
                model = restore_model(payload, cfg["shared"], selected_device, record)
                del payload
                model.to(dtype=getattr(torch, recipe["dtype"]))
                measured_hash = navigation.model_fingerprint(model)
                job_identity = dict(extension=identity, origin=provenance, **fields,
                                    measurement_model_sha256=measured_hash)
                directory = output / "measurements" / f"{record['candidate_id']}_s{record['seed']}"
                result = storage.completed_result(directory, job_identity) if resume else None
                if result is None:
                    job = AuditJob(directory, job_identity, resume=resume)
                    print(f"lyapunov extension origin={index+1}/{len(selected)} {directory.name} optimizer_updates=0", flush=True)
                    run_lyapunov(model, recipe, record["seed"] + SEED_OFFSET, job, spectrum_config=cfg["shared"])
                    result = storage.completed_result(directory, job_identity)
                    if result is None:
                        raise storage.CheckpointIntegrityError("Lyapunov measurement did not commit a terminal result")
                if navigation.model_fingerprint(model) != measured_hash:
                    raise storage.CheckpointIntegrityError("Lyapunov extension changed frozen model weights")
                row = navigation._clean(dict(result, **fields, source_model_sha256=record["origin_model_sha256"],
                    measurement_model_sha256=measured_hash, origin_provenance=provenance, model_unchanged=True,
                    native_seed=record["seed"] + SEED_OFFSET, measurement_identity=job_identity))
                results.append(row)
                storage.atomic_write_json_gz(directory / "report.json.gz", row)
                storage.atomic_write_json_gz(output / "results.json.gz", results)
                del model
            if sources() != identity["sources"] or any(_hash_artifact(source, name) != digest for name, digest in parent_hashes.items()):
                raise storage.IdentityMismatch("extension sources or archived parent changed during measurement")
            summary = dict(contract=CONTRACT, status="complete", optimizer_updates=0, planned_origins=len(selected),
                status_counts={s: sum(r["status"] == s for r in results) for s in sorted({r["status"] for r in results})},
                elapsed_this_invocation_seconds=time.monotonic()-started,
                results_sha256=navigation._digest(results), plan_sha256=navigation._digest(plan), identity_sha256=navigation._digest(identity),
                protocol_sha256=navigation._digest(protocol), interpretation="completion does not establish convergence, a zero crossing, or a boundary closure")
            storage.atomic_write_json_gz(output / "summary.json.gz", summary)
            return summary
    finally:
        navigation._restore_rng(rng)
        torch.set_num_threads(threads)
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = flags


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("smoke", "full"), required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--cpu-threads", type=int, default=1,
        help="CPU intra-operation threads (default: 1); set native BLAS limits before Python startup")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args(argv)
    protocol = storage.read_json(args.protocol)
    print(json.dumps(run(args.source, args.output, args.profile, protocol=protocol,
        device=args.device, cpu_threads=args.cpu_threads, resume=args.resume,
        plan_only=args.plan_only), indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
