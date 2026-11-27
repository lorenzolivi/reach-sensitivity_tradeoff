"""Explicit, verified reach amendment; the original bank is never overwritten."""
from __future__ import annotations

import copy
import hashlib
from pathlib import Path

from rstlib.core import navigation_storage as storage
from rstlib.core.navigation_artifacts import merge_record, REACH_FIELDS
from rstlib.experiments.navigation_pooled_reach import CONTRACT, endpoint, settings

DECLARATION = Path(__file__).with_name("navigation_reach_amendment.json")



def assert_prospective(development, cfg):
    from rstlib.experiments import rnn_navigation as nav
    root = Path(development).resolve().parents[1]
    seeds = set(nav.phase_seeds(cfg, "validation"))
    checked = []
    for p in root.rglob("network_manifest.json*"):
        if p.name not in {"network_manifest.json", "network_manifest.json.gz"}:
            continue
        manifest = storage.read_json(p)
        if manifest.get("stage") == "validation":
            checked.append(str(p))
            if seeds & {r["seed"] for r in manifest.get("networks", [])}:
                raise ValueError("reach amendment is prospective: planned validation seeds already have an archive")
    return dict(validation_scan_scope=str(root), checked_validation_archives=checked,
                validation_outcomes_used=False)




def load_endpoint(development, directory, profile, *, request=None, prospective=False, verify_chunks=False):
    """Import an immutable endpoint for runtime use under an exact source review."""
    from rstlib.core.navigation_artifacts import load_endpoint as read_endpoint
    from rstlib.experiments.navigation_amendment import verify_parent, source_review
    from rstlib.experiments.rnn_navigation_reach import sources
    cfg, _, _, review = verify_parent(development, profile, stages=("development",))
    identity = storage.read_json(Path(directory) / "reach_identity.json.gz")
    source_review(identity.get("sources"), sources(), purpose="measurement")
    records, metadata, cfg, parent = read_endpoint(development, directory, profile,
        request=request, verify_chunks=verify_chunks, declaration=DECLARATION)
    metadata["source_review"] = review
    if prospective:
        metadata["prospective_review"] = assert_prospective(development, cfg)
    return records, metadata, cfg, parent

def validation_scan(state, recipe, prefix, journal, frozen_endpoint):
    """Use the frozen instrument on a newly trained origin, with its own journal."""
    import time
    import numpy as np
    from rstlib.experiments import rnn_navigation as nav
    from rstlib.experiments.navigation_audit_io import AuditJob
    from rstlib.experiments.navigation_pooled_reach import run_probe, forward_budget
    from rstlib.experiments.rnn_navigation_measurement_check import completed_result
    folder = prefix.with_name(prefix.name + "_pooled_reach")
    identity = dict(contract=CONTRACT, recipe=recipe, network_seed=state["seed"],
        frozen_endpoint=frozen_endpoint, model_sha256=nav.model_fingerprint(state["model"]),
        source_hashes=nav.source_hashes())
    started = time.monotonic()
    result = completed_result(folder, identity)
    if result is None:
        job = AuditJob(folder, identity, resume=folder.exists())
        torch = nav.shared._torch()
        flags = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
            result = run_probe(state, recipe, state["seed"], job)
        finally:
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = flags
    journal.data["timings"]["kernel_seconds"] += time.monotonic() - started
    # This counter is committed with the parent phase transition. A terminal
    # measurement is never replayed if the outer journal rolls back.
    if result["status"] == "complete":
        journal.data["kernel_forward_steps"] += forward_budget(recipe, 1)["per_origin_forward_steps"]
    values = endpoint(result)
    if result["status"] != "complete":
        return (np.full(len(recipe["taus"]), np.nan), values["horizon"],
            dict(kernel_numerical_failure=dict(reason=result.get("failure", result["status"])),
                 failure_receipt=str(folder / "terminal.json.gz"), pooled_endpoint=values))
    scores = np.asarray([r["scores"] for r in result["evaluations"]])
    storage.atomic_save_npz(prefix.with_name(prefix.name + "_kernel.npz"),
        taus=np.asarray(recipe["taus"]), scores=scores,
        train_samples=recipe["total_fitting_samples"], fit_replicates=1,
        fitting_blocks=3, samples_per_block=recipe["samples_per_block"],
        model_sha256=np.asarray(result["model_sha256_after"]),
        evaluation_contract=CONTRACT, ridge=recipe["ridge"])
    return scores.mean(0), values["horizon"], dict(precision=values["reach_precision"], pooled_endpoint=values)
