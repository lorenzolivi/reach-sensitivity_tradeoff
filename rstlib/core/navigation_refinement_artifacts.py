"""Read completed supplemental refinement archives without training imports."""
from __future__ import annotations

import math
from pathlib import Path

from rstlib.core import navigation_storage as storage
from rstlib.core.navigation_artifacts import scientific_config
from rstlib.core.navigation_observations import endpoint
from rstlib.core.rnn_navigation import content_hash

CONTRACT = "supplemental_navigation_front_refinement_v1"


def _same(left, right):
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_same(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_same(a, b) for a, b in zip(left, right))
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return math.isclose(left, right, rel_tol=1e-11, abs_tol=1e-12)
    return left == right


def load_refinement(directory, profile, *, verify_chunks=False):
    """Return cfg, manifest, records and a verification receipt; never qualify."""
    directory = Path(directory).resolve()
    read = lambda name: storage.read_json(directory / (name + ".json"))
    identity, plan, design = [read(n) for n in ("refinement_identity", "plan", "refinement_design")]
    cfg, manifest, records = [read(n) for n in ("resolved_config", "network_manifest", "bank_records")]
    instrument, summary = read("refinement_instrument"), read("summary")
    body = instrument["payload"]
    stage = plan.get("refinement_stage")
    expected_candidates = design["payload"]["candidates"] + (design["payload"]["anchors"] if stage == "confirmation" else [])
    if (identity.get("contract") != CONTRACT or plan.get("contract") != CONTRACT
            or plan.get("profile") != profile or stage not in ("calibration", "confirmation")
            or design.get("sha256") != content_hash(design["payload"])
            or plan.get("design_sha256") != design["sha256"] or identity.get("plan") != plan
            or plan.get("candidates") != expected_candidates
            or plan.get("planned_seeds") != design["payload"].get(stage + "_seeds")
            or plan.get("recipe") != design["payload"].get("recipe")
            or read("candidates") != plan["candidates"]
            or identity.get("scientific_config_sha256") != content_hash(scientific_config(cfg))
            or manifest.get("scientific_config_sha256") != identity["scientific_config_sha256"]
            or manifest.get("source_hashes") != identity["sources"] or read("source_hashes") != identity["sources"]
            or manifest.get("status") != "complete" or summary.get("status") != "complete"
            or manifest.get("contract") != CONTRACT or manifest.get("stage") != "development"
            or manifest.get("bank_records_sha256") != content_hash(records)
            or manifest.get("planned_seeds") != plan["planned_seeds"]
            or instrument.get("sha256") != content_hash(body) or body.get("contract") != CONTRACT
            or body.get("plan_sha256") != content_hash(plan) or body.get("sources") != identity["sources"]
            or body.get("scientific_config_sha256") != identity["scientific_config_sha256"]
            or manifest.get("frozen_sha256") != instrument["sha256"]
            or body.get("reach_endpoint") != plan["provenance"]):
        raise storage.CheckpointIntegrityError("refinement archive identity, design or completed records differ")
    chart = {c["candidate_id"]: c for c in plan["candidates"]}
    expected = {(cid, seed) for cid in chart for seed in plan["planned_seeds"]}
    keys = [(r["candidate_id"], r["seed"]) for r in records]
    network_keys = [(r["candidate_id"], r["seed"]) for r in manifest["networks"]]
    if (len(keys) != len(expected) or set(keys) != expected or len(network_keys) != len(expected)
            or set(network_keys) != expected or len(chart) != len(plan["candidates"])):
        raise storage.CheckpointIntegrityError("refinement must retain every planned case, including failures")
    network_by_key = {(r["candidate_id"], r["seed"]): r for r in manifest["networks"]}
    hashes = {}
    for row in records:
        cid, seed = row["candidate_id"], row["seed"]
        if any(row.get(k) != chart[cid][k] for k in ("kappa_act", "eta_G")):
            raise storage.CheckpointIntegrityError("refinement control coordinates changed")
        name = f"{cid}_s{seed}"
        terminal_path = directory / "checkpoints" / "terminal" / (name + ".json.gz")
        receipt = storage.read_json(terminal_path)
        payload = receipt["payload"]
        network = network_by_key[cid, seed]
        if (receipt.get("sha256") != content_hash(payload) or payload.get("records") != [row]
                or payload.get("network") != network or network.get("status") not in ("complete", "numerical_failure")
                or any(payload.get("identity", {}).get(k) != manifest.get(k) for k in
                       ("contract", "scientific_config_sha256", "source_hashes", "stage", "planned_seeds", "frozen_sha256"))):
            raise storage.CheckpointIntegrityError("refinement terminal case receipt differs")
        hashes[name] = storage._sha_file(terminal_path)
        folder = directory / "measurements" / (name + "_pooled_reach")
        pooled_path = folder / "terminal.json.gz"
        if not pooled_path.exists():
            if row.get("kernel_measurement_status") is not None or row.get("status") != "numerical_failure" or row.get("origin_model_sha256"):
                raise storage.CheckpointIntegrityError("refinement reach terminal receipt is missing")
            continue
        pooled = storage.read_json(pooled_path)
        job = storage.read_json(folder / "checkpoint" / "identity.json.gz")["identity"]
        if (job.get("recipe") != plan["recipe"] or job.get("network_seed") != seed
                or job.get("model_sha256") != row.get("origin_model_sha256")
                or job.get("frozen_endpoint") != body["reach_endpoint"]
                or not job.get("source_hashes")
                or any(identity["sources"].get(k) != v for k, v in job["source_hashes"].items())
                or pooled.get("identity_sha256") != content_hash(job)
                or pooled.get("state_sha256") != content_hash(pooled["state"])):
            raise storage.CheckpointIntegrityError("refinement pooled receipt identity differs")
        measured = pooled["state"]["result"]
        if (measured.get("seed") != seed or measured.get("recipe") != plan["recipe"]
                or any(measured.get(k) != row.get("origin_model_sha256") for k in ("model_sha256_before", "model_sha256_after"))
                or any(not _same(row.get(k), v) for k, v in endpoint(measured).items())):
            raise storage.CheckpointIntegrityError("refinement pooled result differs from saved scores")
        if verify_chunks:
            storage.completed_result(folder, job)
    return cfg, manifest, records, dict(contract=CONTRACT, stage=stage, design_sha256=design["sha256"],
        identity_sha256=storage._sha_file(directory / "refinement_identity.json.gz"),
        records_sha256=content_hash(records), terminal_sha256=hashes,
        qualification_status=plan["qualification_status"], raw_chunks_verified=verify_chunks)
