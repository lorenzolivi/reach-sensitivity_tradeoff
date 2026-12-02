"""Reviewed transitions from immutable Exp2 archives to prospective analyses.

This is not a resume bypass. Only the exact reviewed source sets are imported;
training/model primitives must still agree, and validation pins the new sources.
"""
from __future__ import annotations

import json
from pathlib import Path

from rstlib.core import navigation_storage as storage

AMENDMENT = "stability_first_fiber_navigation"
REVIEWED = Path(__file__).with_name("navigation_reviewed_sources.json")
CHANGED_SOURCES = {
    "rstlib/core/measurement.py": "2026-11-12 cleanup: remove unused historical response regressions; active transport and spectrum estimators unchanged",
    "rstlib/core/mechanism_pilot.py": "2026-11-12 cleanup: retain identical task-score helper; remove obsolete reflected-process simulator",
    "rstlib/core/navigation_storage.py": "2026-11-12 cleanup: move terminal-receipt verification from runtime to shared storage without changing checksum logic",
    "rstlib/core/rnn_command.py": "2026-11-12 cleanup: remove unused placement and iid-neuron uncertainty calculations; support counts, covariance arrays and fitted measurements unchanged",
    "rstlib/core/rnn_holding.py": "2026-12-02: share the identical fit-bank nomination and budget recipe with the artifact-only reader",
    "rstlib/core/rnn_navigation.py": "prospective stability-first selection, approximate fibers and paired inference",
    "rstlib/core/rnn_reach.py": "2026-11-12 cleanup: remove unused acquisition-power and legacy replicate summary helpers; current probe calculations unchanged",
    "rstlib/core/rnn_response.py": "2026-11-12 cleanup: remove retired acquisition-only and origin-sensitivity helpers; current holding response unchanged",
    "rstlib/core/strategy_comparison.py": "2026-11-12 cleanup: retain identical fixed-window law and seed-statistic helpers; remove retired workflows",
    "rstlib/experiments/decoupling_rnn.py": "2026-11-12 cleanup: retain identical actuator and CPU tensor conversion; remove obsolete driver/calibration branches",
    "rstlib/experiments/emergent.py": "2026-11-12 cleanup: retain identical network construction and AdamW projection; remove obsolete driver/training branches",
    "rstlib/experiments/navigation_amendment.py": "2026-11-12 cleanup: share artifact integrity reader and record exact cleanup source transition; strict changed-source resume remains prohibited",
    "rstlib/experiments/navigation_audit_reach.py": "archived pilot precedes explicit multi-fit audit guard; 2026-11-12 cleanup: extract unchanged stream score reduction into core/navigation_observations.py",
    "rstlib/experiments/navigation_fit_precision.py": "three-fit score summaries added after the archived single-fit pilot; frozen models unchanged; 2026-11-12 cleanup: extract unchanged prefix reduction into core/navigation_observations.py",
    "rstlib/experiments/navigation_pilot_report.py": "archived pilot precedes three-fit descriptive reporting",
    "rstlib/experiments/navigation_pooled_reach.py": "2026-11-12 cleanup: extract unchanged recipe and endpoint reduction into core/navigation_observations.py",
    "rstlib/experiments/navigation_reach_endpoint.py": "read-only named reviewed-source transition for completed pooled measurements; endpoint recipe unchanged; 2026-11-12 cleanup: share archived endpoint integrity checks with analysis; runtime import still requires reviewed sources",
    "rstlib/experiments/rnn_command.py": "2026-11-12 cleanup: remove retired candidate preparation and frozen-readout paths; current learner, measurement arrays and scientific configurations verified unchanged",
    "rstlib/experiments/rnn_navigation.py": "freeze/provenance integration and explicit pooled-reach validation dispatch; training and original measurement implementation retained; 2026-11-12 cleanup: extract unchanged scientific-configuration identity and pin shared artifact/observation modules; training and inference recipes unchanged",
    "rstlib/experiments/rnn_navigation_fiber.py": "read-only completed-archive import across the reviewed inference transition; training and resume retain exact source identity; 2026-11-12 cleanup: share pure archive integrity checks; preserve exact runtime plan and source checks; 2026-12-02: permit relocation of hash-verified completed parents",
    "rstlib/experiments/rnn_navigation_measurement_check.py": "2026-11-12 cleanup: move unchanged completed-result verification to shared storage",
    "rstlib/experiments/rnn_navigation_precision.py": "read-only completed-archive import across the reviewed inference transition; measurement and resume retain exact source identity; 2026-11-12 cleanup: share pure archive integrity and original-readout checks; preserve exact runtime plan and source checks; 2026-12-02: permit relocation of hash-verified completed parents",
    "rstlib/experiments/rnn_response.py": "2026-11-12 cleanup: remove retired out-and-return branch; current acquisition-and-hold campaign and resolved settings unchanged; 2026-12-02: move the pure freeze_predictions recipe to core/rnn_holding"
}
ADDED_SOURCES = {"rstlib/core/navigation_artifacts.py", "rstlib/core/navigation_observations.py",
                 "rstlib/core/mesoscopic_diagnostics.py", "rstlib/experiments/navigation_amendment.py",
                 "rstlib/experiments/navigation_reviewed_sources.json",
                 "rstlib/experiments/navigation_pooled_reach.py",
                 "rstlib/experiments/navigation_reach_endpoint.py",
                 "rstlib/experiments/navigation_reach_amendment.json",
                 "rstlib/experiments/navigation_readout_comparison.py",
                 "rstlib/experiments/navigation_followup_import.py",
                 "rstlib/experiments/rnn_navigation_fiber.py",
                 "rstlib/experiments/rnn_navigation_precision.py",
                 "rstlib/experiments/navigation_precision.py",
                 "rstlib/experiments/rnn_navigation_measurement_check.py"}
# These are the only new inference settings admitted by this amendment. Every
# pre-existing scientific setting, including qualification and slack, stays pinned.
AMENDED_SETTINGS = {"fiber_beta_equivalence_margin", "fiber_reach_loss_margin",
                    "fiber_stability_relative_loss_margin", "minimum_informative_fibers"}


def source_review(archived, current, *, purpose):
    if archived == current:
        return dict(status="identical", purpose=purpose, changed_sources={})
    approved = json.loads(REVIEWED.read_text())
    baselines = approved["baselines"]
    baseline = next((b for b in baselines if b["source_hashes"] == archived
                     and purpose in b["purposes"]), None)
    if baseline is None:
        raise storage.IdentityMismatch("unreviewed parent source identity; no generic source-hash bypass")
    changes = {k for k in set(archived) | set(current) if archived.get(k) != current.get(k)}
    allowed = set(CHANGED_SOURCES) | ADDED_SOURCES
    if changes - allowed or any(k not in current for k in archived):
        raise storage.IdentityMismatch("model/measurement sources changed outside the reviewed inference transition")
    # Pin the approved destination too: these mixed-purpose modules contain
    # training code as well as inference. A future edit needs a fresh review.
    for path in changes - {"rstlib/experiments/navigation_reviewed_sources.json"}:
        if current.get(path) != approved.get("approved_target_hashes", {}).get(path):
            raise storage.IdentityMismatch("unreviewed target implementation for the archived-source transition")
    if current.get("rstlib/experiments/navigation_reviewed_sources.json") != storage._sha_file(REVIEWED):
        raise storage.IdentityMismatch("source ledger differs from the reviewed transition artifact")
    return dict(status="reviewed_transition", purpose=purpose, amendment=AMENDMENT,
        reviewed_baseline=baseline["name"], review_sha256=storage._sha_file(REVIEWED),
        original_source_hashes=archived, current_source_hashes=current,
        changed_sources={k: dict(original=archived.get(k), current=current.get(k),
            reason=CHANGED_SOURCES.get(k, "explicit archive-transition provenance")) for k in sorted(changes)},
        parent_identity_rewritten=False)


def verify_parent(source, profile, *, stages=("pilot", "development")):
    """Add current-source authorization to the shared archive integrity checks."""
    from rstlib.core.navigation_artifacts import verify_parent as read_parent
    from rstlib.experiments import rnn_navigation as navigation
    cfg, manifest, records, _ = read_parent(source, profile, stages=stages)
    review = source_review(manifest["source_hashes"], navigation.source_hashes(), purpose="measurement")
    return cfg, manifest, records, review


def preserve_historical_review(archived_review, parent_sources):
    """Verify, then preserve the review bytes pinned by an existing child plan.

    A later ledger revision is not a change to the original measurement plan.
    Both its original parent and its historical destination must nevertheless
    be exact source sets admitted by the current named review ledger.
    """
    from rstlib.experiments import rnn_navigation as navigation
    if not isinstance(archived_review, dict) or archived_review.get("purpose") != "measurement":
        raise storage.CheckpointIntegrityError("archived source review lacks its measurement purpose")
    source_review(parent_sources, navigation.source_hashes(), purpose="measurement")
    if archived_review.get("status") == "identical":
        if archived_review.get("changed_sources") != {}:
            raise storage.CheckpointIntegrityError("identical archived source review contains changes")
    elif archived_review.get("status") == "reviewed_transition":
        if archived_review.get("original_source_hashes") != parent_sources:
            raise storage.CheckpointIntegrityError("archived source review names a different parent")
        source_review(archived_review.get("current_source_hashes"), navigation.source_hashes(), purpose="measurement")
    else:
        raise storage.CheckpointIntegrityError("unknown archived source review status")
    return archived_review


def review_freeze(development, archived_cfg, cfg, manifest, request):
    """Authorize this named prospective amendment, never an altered simulation."""
    from rstlib.experiments import rnn_navigation as navigation
    if navigation._read(Path(development) / "source_hashes.json") != manifest["source_hashes"]:
        raise storage.CheckpointIntegrityError("development source ledger differs from its completed manifest")
    review = source_review(manifest["source_hashes"], navigation.source_hashes(), purpose="freeze")
    if not isinstance(request, dict) or request.get("id") != AMENDMENT or request.get("reviewed") is not True:
        raise ValueError("changed development sources require reviewed protocol_amendment.id=stability_first_fiber_navigation")
    old = navigation.development_scientific_config(archived_cfg)
    new = navigation.development_scientific_config(cfg)
    for recipe in (old, new):
        recipe["navigation"] = {k: v for k, v in recipe["navigation"].items() if k not in AMENDED_SETTINGS}
    if navigation._digest(old) != navigation._digest(new):
        raise ValueError("development and amended freeze measurement recipe configurations differ")
    # This scan makes the prospective restriction executable within the available
    # results tree. It does not claim knowledge of archives on other machines.
    seeds = set(navigation.phase_seeds(cfg, "validation"))
    root = Path(development).resolve().parents[1] if Path(development).name == "rnn" else Path(development).resolve().parent
    checked = []
    for path in sorted(set(root.rglob("network_manifest.json*"))):
        if not path.is_file() or path.name not in {"network_manifest.json", "network_manifest.json.gz"}:
            continue
        other = navigation._read(path)
        if other.get("stage") != "validation":
            continue
        checked.append(str(path))
        if seeds & {r["seed"] for r in other.get("networks", [])}:
            raise ValueError("prospective amendment refused: planned validation seeds already have an archive")
    return dict(review, reviewed_request=request, validation_archives_checked=checked,
        validation_scan_scope=str(root), validation_outcomes_used=False,
        amended_settings={k: dict(development=archived_cfg["navigation"].get(k), freeze=cfg["navigation"].get(k))
                          for k in sorted(AMENDED_SETTINGS)})
