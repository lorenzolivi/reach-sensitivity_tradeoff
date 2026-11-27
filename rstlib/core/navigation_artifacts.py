"""Verified, read-only navigation archives, independent of the training checkout.

These readers verify archived identities, parent links, ledgers and receipts.
They do not authorize continuing a run under changed code. Runtime importers add
current-source and prospective-design checks before using these same readers.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

from rstlib.core import navigation_storage as storage
from rstlib.core.navigation_observations import CONTRACT, endpoint, pooled_settings as settings
from rstlib.core.navigation_storage import completed_result

RUNTIME_ONLY = {"stage", "development_dir", "requirements_file", "frozen_file",
                "reviewed_requirements", "archive_root", "save_origin_checkpoints", "resume",
                "checkpoint_interval_updates", "checkpoint_interval_forward_chunks"}
DECLARATION = Path(__file__).resolve().parents[1] / "experiments/navigation_reach_amendment.json"
REACH_FIELDS = {"horizon", "reach_precision", "reach_prefix", "requested_prefix_attainment",
    "kernel_measurement_status", "kernel_numerical_resolved", "kernel_numerical_failure",
    "kernel_fit_replicates", "kernel_train_samples_per_fit", "kernel_fitting_blocks",
    "kernel_samples_per_block", "reach_endpoint_contract"}
FIBER_CONTRACT = "paired_single_control_fiber_development"
PRECISION_CONTRACT = "pooled_readout_precision_extension_32_streams"
CANDIDATE_ID = "fiber_k0025_e00490"


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def _archive_review(sources):
    return dict(status="verified_archive", purpose="analysis", archived_source_hashes=sources,
        scope="Archived identity verified; current training source equality is not required for saved-data analysis.")

def scientific_config(cfg):
    """Freeze simulation/measurement/inference settings, excluding file paths."""
    return {"profile": cfg["profile"],
            "shared": {k: v for k, v in cfg["shared"].items() if k != "budget"},
            "navigation": {k: v for k, v in cfg["navigation"].items() if k not in RUNTIME_ONLY}}


def verify_parent(source, profile, *, stages=("pilot", "development")):
    """Verify a completed bank against its own archived scientific identity."""
    source = Path(source).resolve()
    cfg = storage.read_json(source / "resolved_config.json")
    manifest = storage.read_json(source / "network_manifest.json")
    records = storage.read_json(source / "bank_records.json")
    if cfg["profile"] != profile or manifest.get("stage") not in stages or manifest.get("status") != "complete":
        raise ValueError("measurement requires a completed pilot or development bank with the matching profile")
    if manifest.get("bank_records_sha256") != _digest(records):
        raise storage.CheckpointIntegrityError("parent bank records checksum differs")
    if manifest.get("scientific_config_sha256") != _digest(scientific_config(cfg)):
        raise storage.CheckpointIntegrityError("parent scientific configuration checksum differs")
    archived = storage.read_json(source / "source_hashes.json")
    if manifest.get("source_hashes") != archived:
        raise storage.CheckpointIntegrityError("parent source ledger differs from the completed manifest")
    review = _archive_review(archived)
    keys = [(r["candidate_id"], r["seed"]) for r in records]
    planned = [(r["candidate_id"], r["seed"]) for r in manifest["networks"]]
    if len(set(keys)) != len(keys) or len(set(planned)) != len(planned) or set(keys) != set(planned):
        raise storage.CheckpointIntegrityError("parent bank differs from its planned network ledger")
    return cfg, manifest, records, review


def merge_record(original, measurement, provenance):
    if ((original["candidate_id"], original["seed"]) != (measurement["candidate_id"], measurement["seed"])):
        raise storage.CheckpointIntegrityError("reach candidate/seed differs")
    if measurement["status"] in {"complete", "numerical_failure"}:
        model = original.get("origin_model_sha256")
        if not model or any(measurement.get(k) != model for k in ("model_sha256_before", "model_sha256_after")):
            raise storage.CheckpointIntegrityError("reach model fingerprint differs from development")
    elif measurement["status"] != "unavailable_parent_origin" or original.get("origin_model_sha256"):
        raise storage.CheckpointIntegrityError("invalid unavailable reach origin")
    merged = copy.deepcopy(original)
    merged["original_reach"] = {k: merged.pop(k) for k in REACH_FIELDS if k in merged}
    merged.update(endpoint(measurement))
    merged["reach_provenance"] = copy.deepcopy(provenance)
    return merged


def load_endpoint(development, directory, profile, *, request=None, verify_chunks=False, declaration=DECLARATION):
    """Require a terminal result for every planned origin, including unknowns.

    A light analysis import verifies all receipt/result hashes. The freeze also
    verifies the raw chunks. No hash is replaced by trusting a file name.
    """
    if request is not None and (request.get("id") != CONTRACT or request.get("reviewed") is not True):
        raise ValueError("reach import requires its named reviewed reach_amendment")
    development, directory = Path(development).resolve(), Path(directory).resolve()
    if development == directory or development in directory.parents or directory in development.parents:
        raise ValueError("reach archive must be separate from development")
    cfg, parent, records, review = verify_parent(development, profile, stages=("development",))
    identity = storage.read_json(directory / "reach_identity.json.gz")
    plan = storage.read_json(directory / "plan.json.gz")
    summary = storage.read_json(directory / "summary.json.gz")
    measured = storage.read_json(directory / "results.json.gz")
    recipe = settings(profile, cfg["shared"])
    if (summary.get("status") != "complete" or summary.get("contract") != CONTRACT
            or identity.get("plan") != plan or plan.get("recipe") != recipe
            or plan.get("contract") != CONTRACT or plan.get("profile") != profile
            or plan.get("amendment") != storage.read_json(declaration)
            or identity.get("parent_manifest_sha256") != storage._sha_file(storage.resolve_artifact(development / "network_manifest.json"))
            or plan.get("parent_records_sha256") != _digest(records)
            or summary.get("results_sha256") != _digest(measured)
            or summary.get("plan_sha256") != _digest(plan)):
        raise storage.CheckpointIntegrityError("reach manifest, recipe, declaration or parent identity differs")
    keys = [(r["candidate_id"], r["seed"]) for r in records]
    actual = [(r["candidate_id"], r["seed"]) for r in measured]
    planned = [(r["candidate_id"], r["seed"]) for r in plan["planned_origins"]]
    if (len(set(actual)) != len(actual) or set(actual) != set(keys) or planned != keys
            or summary.get("planned_origins") != len(keys)):
        raise storage.CheckpointIntegrityError("reach bank lacks planned origins or duplicates them")
    metadata = dict(contract=CONTRACT, recipe=recipe,
        original_records_sha256=_digest(records), results_sha256=_digest(measured),
        reach_identity_sha256=storage._sha_file(directory / "reach_identity.json.gz"),
        amendment_sha256=storage._sha_file(declaration),
        measurement_sources=identity["sources"], source_review=review,
        original_archive_rewritten=False)
    by_key = {(r["candidate_id"], r["seed"]): r for r in measured}
    merged = []
    receipts = {}
    for original in records:
        row = by_key[(original["candidate_id"], original["seed"])]
        if row.get("recipe") != recipe or row.get("contract") != CONTRACT:
            raise storage.CheckpointIntegrityError("mixed reach recipes in bank")
        name = f"{original['candidate_id']}_s{original['seed']}"
        folder = directory / "measurements" / name
        receipt = storage.read_json(folder / "terminal.json.gz")
        job_identity = dict(reach=identity, candidate_id=original["candidate_id"], seed=original["seed"],
                            model_sha256=original.get("origin_model_sha256"))
        state = receipt["state"]
        if (receipt.get("identity_sha256") != hashlib.sha256(storage._canonical(job_identity)).hexdigest()
                or receipt.get("state_sha256") != hashlib.sha256(storage._canonical(state)).hexdigest()
                or row != dict(state["result"], candidate_id=original["candidate_id"],
                    kappa_act=original["kappa_act"], eta_G=original["eta_G"],
                    elapsed_seconds=state.get("_elapsed_seconds", 0.))):
            raise storage.CheckpointIntegrityError("reach terminal identity or result differs")
        if verify_chunks:
            completed_result(folder, job_identity)
        receipts[name] = storage._sha_file(folder / "terminal.json.gz")
        merged.append(merge_record(original, row, dict(contract=CONTRACT,
            result_sha256=_digest(row), original_record_sha256=_digest(original),
            terminal_sha256=receipts[name], original_records_sha256=_digest(records))))
    metadata.update(merged_records_sha256=_digest(merged), terminal_sha256=receipts)
    return merged, metadata, cfg, parent


def load_fiber(source, reach, directory, profile, *, verify_chunks=False):
    """Verify the standalone extension without admitting it to any frozen chart."""
    source, reach, directory = (Path(p).resolve() for p in (source, reach, directory))
    _, parent_provenance, _, parent = load_endpoint(source, reach, profile)
    plan = storage.read_json(directory / "plan.json.gz")
    cfg = storage.read_json(directory / "resolved_config.json.gz")
    identity = storage.read_json(directory / "fiber_identity.json.gz")
    witness = plan.get("prospective_review")
    if not isinstance(witness, dict) or witness.get("validation_outcomes_used") is not False:
        raise storage.CheckpointIntegrityError("fiber lacks its prospective authorization witness")
    if (plan.get("profile") != profile or plan.get("contract") != FIBER_CONTRACT
            or plan.get("parent_manifest_sha256") != storage._sha_file(storage.resolve_artifact(source / "network_manifest.json"))
            or plan.get("parent_records_sha256") != parent_provenance["original_records_sha256"]
            or plan.get("pooled_parent_identity_sha256") != parent_provenance["reach_identity_sha256"]
            or plan.get("pooled_parent_results_sha256") != parent_provenance["results_sha256"]
            or plan.get("recipe") != parent_provenance["recipe"]
            or plan.get("planned_seeds") != parent["planned_seeds"]
            or storage.read_json(directory / "candidates.json.gz") != plan.get("candidates")
            or [r.get("candidate_id") for r in plan.get("candidates", [])] != [CANDIDATE_ID]):
        raise storage.CheckpointIntegrityError("fiber plan differs from its archived parents or paired ledger")
    import_review = _archive_review(identity.get("sources"))
    manifest = storage.read_json(directory / "network_manifest.json.gz")
    summary = storage.read_json(directory / "summary.json.gz")
    records = storage.read_json(directory / "bank_records.json.gz")
    if (identity.get("plan") != plan
            or identity.get("scientific_config_sha256") != _digest(scientific_config(cfg))
            or manifest.get("scientific_config_sha256") != identity["scientific_config_sha256"]
            or manifest.get("source_hashes") != identity["sources"]
            or storage.read_json(directory / "source_hashes.json.gz") != identity["sources"]
            or manifest.get("status") != "complete" or summary.get("status") != "complete"
            or manifest.get("stage") != "development" or manifest.get("contract") != FIBER_CONTRACT
            or manifest.get("bank_records_sha256") != _digest(records)
            or manifest.get("planned_seeds") != plan["planned_seeds"]):
        raise storage.CheckpointIntegrityError("fiber archive identity, recipe, source or completed records differ")
    # A completed archive is read with the reviewed historical sources. The
    # runtime's resume validator deliberately continues to require exact sources.
    instrument = storage.read_json(directory / "fiber_instrument.json.gz")
    instrument_payload = instrument["payload"]
    if (instrument.get("sha256") != _digest(instrument_payload)
            or instrument_payload.get("contract") != FIBER_CONTRACT
            or instrument_payload.get("plan_sha256") != _digest(plan)
            or instrument_payload.get("sources") != identity["sources"]
            or instrument_payload.get("scientific_config_sha256") != _digest(scientific_config(cfg))):
        raise storage.CheckpointIntegrityError("fiber archived instrument differs from its exact plan and sources")
    if manifest.get("frozen_sha256") != instrument["sha256"]:
        raise storage.CheckpointIntegrityError("fiber measurement descriptor differs from the manifest")
    expected_keys = {(CANDIDATE_ID, seed) for seed in plan["planned_seeds"]}
    keys = [(r["candidate_id"], r["seed"]) for r in records]
    if len(set(keys)) != len(keys) or set(keys) != expected_keys:
        raise storage.CheckpointIntegrityError("fiber records differ from the full planned paired ledger")
    terminal_hashes = {}
    for record in records:
        name = f"{CANDIDATE_ID}_s{record['seed']}"
        path = directory / "checkpoints" / "terminal" / (name + ".json.gz")
        receipt = storage.read_json(path)
        payload = receipt["payload"]
        if (receipt.get("sha256") != _digest(payload)
                or payload["records"] != [record]
                or any(payload["identity"].get(key) != manifest.get(key) for key in
                       ("contract", "scientific_config_sha256", "source_hashes", "stage", "planned_seeds", "frozen_sha256"))):
            raise storage.CheckpointIntegrityError("fiber terminal receipt differs from the completed bank")
        terminal_hashes[name] = storage._sha_file(path)
        if record.get("origin_model_sha256"):
            folder = directory / "measurements" / (name + "_pooled_reach")
            if (folder / "terminal.json.gz").exists():
                envelope = storage.read_json(folder / "terminal.json.gz")
                job_identity = storage.read_json(folder / "checkpoint" / "identity.json.gz")["identity"]
                if (job_identity.get("recipe") != plan["recipe"]
                        or job_identity.get("model_sha256") != record["origin_model_sha256"]
                        or job_identity.get("network_seed") != record["seed"]
                        or job_identity.get("frozen_endpoint") != instrument["payload"]["reach_endpoint"]):
                    raise storage.CheckpointIntegrityError("fiber pooled receipt does not match its origin and instrument")
                if verify_chunks:
                    completed_result(folder, job_identity)
                else:
                    import hashlib
                    if (envelope.get("identity_sha256") != hashlib.sha256(storage._canonical(job_identity)).hexdigest()
                            or envelope.get("state_sha256") != hashlib.sha256(storage._canonical(envelope["state"])).hexdigest()):
                        raise storage.CheckpointIntegrityError("fiber pooled receipt checksum differs")
                result = envelope["state"]["result"]
                if any(result.get(k) != record["origin_model_sha256"] for k in ("model_sha256_before", "model_sha256_after")):
                    raise storage.CheckpointIntegrityError("fiber pooled measurement changed its origin")
                measured = endpoint(result)
                # Interval quantiles can differ by floating-point roundoff
                # across SciPy versions; compare numeric leaves tolerantly.
                def agrees(left, right):
                    import math
                    if isinstance(left, dict):
                        return isinstance(right, dict) and left.keys() == right.keys() and all(agrees(v, right[k]) for k, v in left.items())
                    if isinstance(left, list):
                        return isinstance(right, list) and len(left) == len(right) and all(agrees(a, b) for a, b in zip(left, right))
                    if isinstance(left, (int, float)) and not isinstance(left, bool):
                        return isinstance(right, (int, float)) and math.isclose(left, right, rel_tol=1e-11, abs_tol=1e-12)
                    return left == right
                if any(not agrees(value, record.get(key)) for key, value in measured.items()):
                    raise storage.CheckpointIntegrityError("fiber endpoint differs from its pooled measurement")
            elif record.get("kernel_measurement_status") == "complete":
                raise storage.CheckpointIntegrityError("completed fiber reach lacks its terminal receipt")
    provenance = dict(contract=FIBER_CONTRACT, plan_sha256=_digest(plan),
        identity_sha256=storage._sha_file(directory / "fiber_identity.json.gz"),
        records_sha256=_digest(records), terminal_sha256=terminal_hashes,
        original_records_unchanged=True, import_source_review=import_review,
        chart_merge="verified records only; chart admission requires a separate reviewed followup declaration")
    return records, provenance, cfg, manifest


def precision_records(records, manifest, profile):
    """Physical narrow corner, all planned seeds; never select by performance."""
    if not records:
        raise ValueError("precision requires the completed development chart")
    kappa = max(r["kappa_act"] for r in records)
    eta = min(r["eta_G"] for r in records)
    selected = [r for r in records if r["kappa_act"] == kappa and r["eta_G"] == eta]
    planned = list(manifest["planned_seeds"])
    expected_count = 3 if profile == "smoke" else 10
    if (len(selected) != expected_count or len(planned) != expected_count
            or {r["seed"] for r in selected} != set(planned)
            or len({r["candidate_id"] for r in selected}) != 1
            or kappa != .005 or eta != .003):
        raise ValueError("precision requires all original narrow-point planned seeds at (.005,.003)")
    by_seed = {r["seed"]: r for r in selected}
    return [by_seed[seed] for seed in planned]


def _original_pin(reach, row):
    folder = reach / "measurements" / f"{row['candidate_id']}_s{row['seed']}"
    receipt = storage.read_json(folder / "terminal.json.gz")
    pin = dict(candidate_id=row["candidate_id"], seed=row["seed"],
        result_sha256=_digest(row), terminal_sha256=storage._sha_file(folder / "terminal.json.gz"),
        model_sha256=row.get("model_sha256_before"), status=row["status"],
        weights_artifact=None, weights_sha256=None)
    if row["status"] == "complete":
        name = row["weights_artifact"]
        if Path(name).name != name or Path(name).suffix != ".npz":
            raise storage.CheckpointIntegrityError("original readout weight path is invalid")
        expected = receipt["state"].get("_artifacts", {}).get(name)
        if not expected or storage._sha_file(folder/name) != expected:
            raise storage.CheckpointIntegrityError("original readout weights checksum differs")
        pin.update(weights_artifact=name, weights_sha256=expected)
    return pin


def _job_identity(identity, row, pin):
    return dict(precision=identity, candidate_id=row["candidate_id"], seed=row["seed"],
                model_sha256=row.get("origin_model_sha256"), original_measurement=pin)


def load_precision(source, reach_source, directory, profile, *, verify_chunks=False):
    """Verify a completed diagnostic without changing or silently merging endpoints.

    Returns (measurement rows, provenance, development config, parent manifest).
    Light imports verify every terminal receipt and the original readout files;
    verify_chunks also hashes every new raw chunk.
    """
    source, reach, directory = map(lambda p: Path(p).resolve(), (source, reach_source, directory))
    merged, parent_provenance, cfg, parent = load_endpoint(source, reach, profile)
    selected = precision_records(merged, parent, profile)
    originals = {(r["candidate_id"], r["seed"]): r for r in storage.read_json(reach / "results.json.gz")}
    identity = storage.read_json(directory / "precision_identity.json.gz")
    plan = storage.read_json(directory / "plan.json.gz")
    summary = storage.read_json(directory / "summary.json.gz")
    results = storage.read_json(directory / "results.json.gz")
    pins = [_original_pin(reach, originals[r["candidate_id"], r["seed"]]) for r in selected]
    expected_recipe = copy.deepcopy(parent_provenance["recipe"])
    expected_recipe["test_replicates"] = 6 if profile == "smoke" else 32
    fields = [{k: r[k] for k in ("candidate_id", "seed", "kappa_act", "eta_G")} for r in selected]
    witness = plan.get("prospective_review")
    if not isinstance(witness, dict) or witness.get("validation_outcomes_used") is not False:
        raise storage.CheckpointIntegrityError("precision lacks its prospective authorization witness")
    if (identity.get("plan") != plan or plan.get("profile") != profile
            or plan.get("contract") != PRECISION_CONTRACT
            or plan.get("parent_manifest_sha256") != storage._sha_file(storage.resolve_artifact(source / "network_manifest.json"))
            or plan.get("reach_source_sha256") != {name: storage._sha_file(reach / name) for name in
                ("reach_identity.json.gz", "plan.json.gz", "summary.json.gz", "results.json.gz")}
            or plan.get("original_measurements") != pins or plan.get("planned_origins") != fields
            or plan.get("source_recipe") != parent_provenance["recipe"] or plan.get("recipe") != expected_recipe
            or summary.get("status") != "complete" or summary.get("contract") != PRECISION_CONTRACT
            or summary.get("planned_origins") != len(selected)
            or summary.get("plan_sha256") != _digest(plan)
            or summary.get("results_sha256") != _digest(results)):
        raise storage.CheckpointIntegrityError("precision plan, source, recipe or result identity differs")
    import_review = _archive_review(identity.get("sources"))
    keys = [(r["candidate_id"], r["seed"]) for r in selected]
    if [(r["candidate_id"], r["seed"]) for r in results] != keys:
        raise storage.CheckpointIntegrityError("precision lacks planned origins or duplicates them")
    receipts = {}
    for row, result, pin in zip(selected, results, plan["original_measurements"]):
        name = f"{row['candidate_id']}_s{row['seed']}"
        folder = directory / "measurements" / name
        receipt = storage.read_json(folder / "terminal.json.gz")
        state = receipt["state"]
        job_identity = _job_identity(identity, row, pin)
        fields = {k: row[k] for k in ("candidate_id", "seed", "kappa_act", "eta_G")}
        if (receipt.get("identity_sha256") != hashlib.sha256(storage._canonical(job_identity)).hexdigest()
                or receipt.get("state_sha256") != hashlib.sha256(storage._canonical(state)).hexdigest()
                or result != dict(state["result"], elapsed_seconds=state.get("_elapsed_seconds", 0.), **fields)
                or result.get("recipe") != plan["recipe"]
                or result.get("contract") != PRECISION_CONTRACT
                or result.get("original_result_sha256") != pin["result_sha256"]):
            raise storage.CheckpointIntegrityError("precision terminal result differs")
        original = originals[row["candidate_id"], row["seed"]]
        if result["status"] in {"complete", "numerical_failure"}:
            if (any(result.get(k) != row.get("origin_model_sha256") for k in
                    ("model_sha256_before", "model_sha256_after"))
                    or result.get("weights_sha256") != pin["weights_sha256"]
                    or result.get("evaluations", [])[:plan["source_recipe"]["test_replicates"]] != original["evaluations"]):
                raise storage.CheckpointIntegrityError("precision altered the original model, readout or streams")
            if result["status"] == "complete" and [r["stream"] for r in result["evaluations"]] != list(range(plan["recipe"]["test_replicates"])):
                raise storage.CheckpointIntegrityError("precision does not contain every planned stream")
        elif result["status"] != "unavailable_parent_measurement" or original["status"] == "complete":
            raise storage.CheckpointIntegrityError("invalid unavailable precision measurement")
        if verify_chunks:
            completed_result(folder, job_identity)
        receipts[name] = storage._sha_file(folder / "terminal.json.gz")
    provenance = dict(contract=PRECISION_CONTRACT, plan_sha256=_digest(plan),
        results_sha256=_digest(results), precision_identity_sha256=storage._sha_file(directory / "precision_identity.json.gz"),
        terminal_sha256=receipts, original_measurements=plan["original_measurements"],
        source_sha256=plan["reach_source_sha256"], sources=identity["sources"],
        scope=plan["inference_scope"], negative_requirement=plan["negative_requirement"],
        source_recipe=plan["source_recipe"], recipe=plan["recipe"], original_archives_rewritten=False,
        import_source_review=import_review)
    return results, provenance, cfg, parent

