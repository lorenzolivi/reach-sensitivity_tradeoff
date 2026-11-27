"""Explicit admission of the paired control and development-only precision data."""
from __future__ import annotations

import copy
from pathlib import Path

from rstlib.core import navigation_storage as storage
from rstlib.experiments.navigation_reach_endpoint import REACH_FIELDS, assert_prospective

CONTRACT = "fiber_and_precision_validation_readiness"


def reviewed_request(request):
    fields = {"id", "reviewed", "fiber_directory", "precision_directory",
              "admit_fiber_unconditionally", "precision_scope"}
    if (not isinstance(request, dict) or set(request) != fields
            or request.get("id") != CONTRACT or request.get("reviewed") is not True
            or request.get("admit_fiber_unconditionally") is not True
            or request.get("precision_scope") != "development_negative_only"
            or not request.get("fiber_directory") or not request.get("precision_directory")):
        raise ValueError("followup_amendment requires its named reviewed declaration, both directories, unconditional fiber admission and development_negative_only precision scope")


def augmented_candidates(original, cfg, metadata):
    """Reconstruct the sole authorized addition, independently of its outcomes."""
    from rstlib.experiments.rnn_navigation_fiber import _candidate
    reviewed_request(metadata.get("reviewed_request"))
    if metadata.get("contract") != CONTRACT:
        raise ValueError("unknown navigation followup contract")
    addition = _candidate(cfg)
    if (metadata.get("added_candidate") != addition
            or metadata.get("planned_development_seeds") != cfg["navigation"]["development_seeds"]
            or any(row["candidate_id"] == addition["candidate_id"] for row in original)):
        raise ValueError("followup candidate or paired development design differs")
    return [*copy.deepcopy(original), addition]


def load_followups(development, reach, records, candidates, profile, request, *, verify_chunks=False):
    """Return positive records/chart, a separate negative overlay, and provenance.

    Inclusion is unconditional. Scientific eligibility is assessed later by the
    unchanged selection contract, never by filtering the imported control.
    """
    from rstlib.experiments import rnn_navigation as nav
    from rstlib.experiments.rnn_navigation_fiber import load_fiber
    from rstlib.experiments.rnn_navigation_precision import load_precision
    from rstlib.experiments.navigation_pooled_reach import endpoint
    reviewed_request(request)
    fiber_dir, precision_dir = Path(request["fiber_directory"]), Path(request["precision_directory"])
    extra, fiber_provenance, _, _ = load_fiber(development, reach, fiber_dir, profile, verify_chunks=verify_chunks)
    measured, precision_provenance, cfg, parent = load_precision(
        development, reach, precision_dir, profile, verify_chunks=verify_chunks)
    plan = storage.read_json(fiber_dir / "plan.json.gz")
    seeds = nav.phase_seeds(cfg, "development")
    expected_count = 3 if profile == "smoke" else 10
    if (len(seeds) != expected_count or parent["planned_seeds"] != seeds
            or plan["planned_seeds"] != seeds or len(plan["candidates"]) != 1):
        raise storage.CheckpointIntegrityError("followups require every original planned paired development seed")
    metadata = dict(contract=CONTRACT, reviewed_request=copy.deepcopy(request),
        added_candidate=copy.deepcopy(plan["candidates"][0]), planned_development_seeds=len(seeds),
        fiber=fiber_provenance, precision=precision_provenance,
        admission="added control enters the chart unconditionally, regardless of eligibility or scientific outcome",
        precision_scope="development_negative_only",
        validation_instrument="unchanged pooled readout with original evaluation stream count",
        original_archives_rewritten=False, prospective_review=assert_prospective(development, cfg))
    chart = augmented_candidates(candidates, cfg, metadata)
    combined = [*copy.deepcopy(records), *copy.deepcopy(extra)]
    expected = {(candidate["candidate_id"], seed) for candidate in chart for seed in seeds}
    keys = [(row["candidate_id"], row["seed"]) for row in combined]
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise storage.CheckpointIntegrityError("augmented chart lacks a planned origin or repeats one")
    # Reach changes are held in a separate bank used exclusively for the
    # development negative query. Neither caller input nor positive fields move.
    negative = copy.deepcopy(combined)
    by_key = {(row["candidate_id"], row["seed"]): row for row in negative}
    measured_keys = [(row["candidate_id"], row["seed"]) for row in measured]
    narrow = min(candidates, key=lambda row: (-row["kappa_act"], row["eta_G"]))["candidate_id"]
    if len(measured_keys) != len(set(measured_keys)) or set(measured_keys) != {(narrow, seed) for seed in seeds}:
        raise storage.CheckpointIntegrityError("precision must cover exactly every planned original narrow-point seed")
    for measurement in measured:
        row = by_key[(measurement["candidate_id"], measurement["seed"])]
        for field in REACH_FIELDS:
            row.pop(field, None)
        row.update(endpoint(measurement))
        row["negative_reach_provenance"] = dict(contract=precision_provenance["contract"],
            precision_identity_sha256=precision_provenance["precision_identity_sha256"],
            result_sha256=nav._digest(measurement), scope="development_negative_only")
    metadata.update(positive_records_sha256=nav._digest(combined),
        negative_records_sha256=nav._digest(negative), negative_requirement=precision_provenance["negative_requirement"],
        original_candidate_count=len(candidates), augmented_candidate_count=len(chart))
    return combined, chart, negative, metadata
