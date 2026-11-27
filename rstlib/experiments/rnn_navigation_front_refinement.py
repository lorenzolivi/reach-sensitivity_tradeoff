"""Prospective supplemental objective mapping near a measured development front.

The default command writes/validates an explicit design and reports a budget.
Only --execute trains. Calibration and fresh confirmation are separate banks;
neither modifies the frozen navigation chart or establishes response eligibility.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
from pathlib import Path

from rstlib.core import navigation_artifacts as archives
from rstlib.core import navigation_storage as storage
from rstlib.core.io_utils import resolve_navigation_run
from rstlib.experiments import rnn_navigation as nav
from rstlib.experiments import rnn_navigation_fiber as fiber
from rstlib.experiments.navigation_pooled_reach import forward_budget
from rstlib.experiments.navigation_reach_endpoint import load_endpoint

CONTRACT = "supplemental_navigation_front_refinement_v1"
QUALIFICATION = "not_measured; response, task retention and response stationarity require a separate qualification campaign"


def sources():
    root = Path(__file__).resolve().parents[2]
    paths = (Path(__file__), root / "rstlib/core/navigation_refinement_artifacts.py")
    return {**fiber.sources(), **{str(path.relative_to(root)): storage._sha_file(path) for path in paths}}


def _read_front(directory, profile, seeds, provenance, fiber_provenance, records):
    directory = Path(directory).resolve()
    ledger = storage.read_json(directory / "pareto_front_provenance.json")
    if (ledger.get("status") != "complete" or ledger.get("phase") != "development"
            or ledger.get("profile") != profile or ledger.get("planned_seeds") != seeds):
        raise storage.IdentityMismatch("refinement requires a completed paired development front")
    for name in ("local_exchange_controls.csv", "local_exchange_metadata.json", "pareto_front_figure_sources.json"):
        if storage._sha_file(directory / name) != ledger.get("artifact_sha256", {}).get(name):
            raise storage.CheckpointIntegrityError("development front artifact changed: " + name)
    verification = ledger["archive_verification"]
    for key in ("original_records_sha256", "reach_identity_sha256", "results_sha256"):
        if verification["pooled"].get(key) != provenance.get(key):
            raise storage.IdentityMismatch("front table uses a different pooled parent")
    for key in ("identity_sha256", "records_sha256", "plan_sha256"):
        if verification["fiber"].get(key) != fiber_provenance.get(key):
            raise storage.IdentityMismatch("front table uses a different fiber parent")
    with (directory / "local_exchange_controls.csv").open(newline="") as handle:
        controls = list(csv.DictReader(handle))
    original = {r["candidate_id"]: (r["kappa_act"], r["eta_G"]) for r in records}
    actual = {r["control_id"]: (float(r["kappa"]), float(r["eta"])) for r in controls}
    if actual != original or len(actual) != len(controls):
        raise storage.IdentityMismatch("front controls differ from the verified development banks")
    figure = storage.read_json(directory / "pareto_front_figure_sources.json")
    ids = figure["resolved_boundary_control_ids"]
    if len(ids) != 5 or len(set(ids)) != 5 or not set(ids) <= set(actual):
        raise ValueError("this targeted design requires the five identified development boundary vertices")
    by_id = {r["control_id"]: r for r in controls}
    for cid in ids:
        row = by_id[cid]
        if (row.get("median_log_reach_point_identified") != "True"
                or not math.isfinite(float(row["median_log_stability"]))
                or not math.isfinite(float(row["median_log_reach"]))):
            raise ValueError("a design anchor has unresolved coordinates")
    return controls, ids, dict(provenance_sha256=storage._sha_file(directory / "pareto_front_provenance.json"),
        controls_sha256=storage._sha_file(directory / "local_exchange_controls.csv"),
        boundary_ids=ids, selection="descriptive identified development boundary; not the registered front")


def targeted_controls(controls, boundary_ids, cfg):
    """Twelve log-segment controls and four two-sided nearby probes, all new.

    Interpolation chooses physical settings only. No predicted objective value
    is assigned, and no selected setting is promised to lie on the new front.
    """
    existing = {(float(r["kappa"]), float(r["eta"])) for r in controls}
    by_id = {r["control_id"]: r for r in controls}
    lower = [min(p[i] for p in existing) for i in (0, 1)]
    upper = [max(p[i] for p in existing) for i in (0, 1)]
    occupied, result = list(existing), []

    def add(cid, xy, kind, gap, fraction=None):
        # Preserve exact shared coordinate values, so downstream physical-chart
        # adjacency recognizes an unchanged kappa or eta as the same axis.
        pair = tuple(next((old[i] for old in existing if math.isclose(math.exp(v), old[i], rel_tol=1e-14)),
                          math.exp(v)) for i, v in enumerate(xy))
        if any(all(math.isclose(a, b, rel_tol=1e-10) for a, b in zip(pair, old)) for old in occupied):
            raise ValueError("targeted control duplicates an existing or planned control")
        if not all(lower[i] <= pair[i] * (1 + 1e-12) and pair[i] <= upper[i] * (1 + 1e-12) for i in (0, 1)):
            raise ValueError("targeted control leaves the measured physical chart bounds")
        occupied.append(pair)
        result.append(dict(candidate_id=cid, kappa_act=pair[0], eta_G=pair[1],
            kappa_index=None, eta_index=None, interior=all(lower[i] < pair[i] < upper[i] for i in (0, 1)),
            supplemental_control=True, design_kind=kind, anchor_gap=list(gap), fraction=fraction,
            physical_chart_geometry="prospective log-control refinement; objective coordinates unmeasured",
            log_coordinates=nav._contract().log_control_coordinates(*pair,
                cfg["navigation"]["kappa_reference"], cfg["navigation"]["eta_reference"])))

    for index, gap in enumerate(zip(boundary_ids[:-1], boundary_ids[1:])):
        a, b = [[math.log(float(by_id[cid][name])) for name in ("kappa", "eta")] for cid in gap]
        delta = [b[i] - a[i] for i in (0, 1)]
        for j, fraction in enumerate((.25, .5, .75)):
            add(f"refine_g{index:02d}_q{j+1}", [a[i] + fraction * delta[i] for i in (0, 1)], "gap", gap, fraction)
        norm = math.hypot(*delta)
        if not norm:
            raise ValueError("boundary anchors have identical control settings")
        # Alternate sides prospectively; at a chart edge choose the inward side.
        midpoint = [(a[i] + b[i]) / 2 for i in (0, 1)]
        normal = [-delta[1] / norm, delta[0] / norm]
        distance = min(.12, .2 * norm)
        sign = 1 if index % 2 == 0 else -1
        options = [[midpoint[i] + side * distance * normal[i] for i in (0, 1)] for side in (sign, -sign)]
        probe = next((p for p in options if all(math.log(lower[i]) - 1e-12 <= p[i] <= math.log(upper[i]) + 1e-12 for i in (0, 1))), None)
        if probe is None:
            raise ValueError("no neighboring probe fits within the measured chart")
        add(f"refine_g{index:02d}_probe", probe, "neighbor_probe", gap)
    return result


def _parents(source, reach, fiber_source, profile):
    rows, provenance, cfg, manifest = load_endpoint(source, reach, profile)
    added, fiber_provenance, _, fiber_manifest = archives.load_fiber(source, reach, fiber_source, profile)
    seeds = manifest["planned_seeds"]
    if seeds != nav.phase_seeds(cfg, "development") or fiber_manifest["planned_seeds"] != seeds:
        raise storage.IdentityMismatch("parent banks do not share all paired development seeds")
    return rows + added, provenance, fiber_provenance, cfg, manifest


def draft_design(source, reach_source, fiber_source, front_source, profile, *, parent_data=None):
    rows, provenance, fiber_provenance, cfg, manifest = (parent_data if parent_data is not None
        else _parents(source, reach_source, fiber_source, profile))
    seeds = manifest["planned_seeds"]
    controls, ids, front = _read_front(front_source, profile, seeds, provenance, fiber_provenance, rows)
    candidates = targeted_controls(controls, ids, cfg)
    anchors = [dict(candidate_id=cid, kappa_act=next(r["kappa_act"] for r in rows if r["candidate_id"] == cid),
        eta_G=next(r["eta_G"] for r in rows if r["candidate_id"] == cid), supplemental_anchor=True,
        kappa_index=None, eta_index=None, interior=False) for cid in ids]
    payload = dict(contract=CONTRACT, profile=profile, front=front, candidates=candidates, anchors=anchors,
        calibration_seeds=list(seeds), confirmation_seeds=[s + 1_000_000_000 for s in seeds],
        confirmation_candidate_ids=[c["candidate_id"] for c in candidates],
        parent_manifest_sha256=storage._sha_file(storage.resolve_artifact(Path(source) / "network_manifest.json")),
        fiber_manifest_sha256=storage._sha_file(storage.resolve_artifact(Path(fiber_source) / "network_manifest.json")),
        parent_records_sha256=provenance["original_records_sha256"],
        pooled_parent_identity_sha256=provenance["reach_identity_sha256"],
        pooled_parent_results_sha256=provenance["results_sha256"], recipe=provenance["recipe"],
        fixed_hidden_size=cfg["shared"]["hidden_size"],
        selection_policy="All sixteen predeclared settings retained, whether dominated, nondominated, censored or failed. No response qualification or frozen-front admission.",
        confirmation_policy="Fresh paired seeds repeat every new control and five anchors; existing validation cannot confirm a new control.",
        qualification_status=QUALIFICATION, validation_outcomes_used=False)
    return dict(payload=payload, sha256=nav._digest(payload))


def _validate_design(design, expected):
    if design.get("sha256") != nav._digest(design.get("payload")):
        raise storage.CheckpointIntegrityError("refinement design digest differs")
    if design != expected:
        raise storage.IdentityMismatch("design differs from the verified development-only targeted plan")


def _config(original, plan, output, device, resume):
    cfg = copy.deepcopy(original)
    recipe = plan["recipe"]
    seeds = plan["planned_seeds"]
    cfg["workflow_contract"] = CONTRACT
    cfg["navigation"].update(stage="development", device=str(device), resume=resume,
        seed=seeds[0] - cfg["navigation"]["development_seed_offset"],
        development_seeds=len(seeds), seed_stride=seeds[1] - seeds[0],
        kappa_values=sorted({c["kappa_act"] for c in plan["candidates"]}),
        eta_values=sorted({c["eta_G"] for c in plan["candidates"]}),
        frozen_file=str(output / "refinement_instrument.json.gz"),
        lyapunov_enabled=False, long_lyapunov_enabled=False, capture_persistence_checkpoints=False,
        save_origin_checkpoints=True, refinement_stage=plan["refinement_stage"],
        refinement_design_sha256=plan["design_sha256"], qualification_status=QUALIFICATION)
    cfg["shared"].update(device=str(device), kernel_taus=recipe["taus"],
        kernel_train_samples=recipe["total_fitting_samples"], kernel_fit_replicates=1,
        kernel_fit_stream_ids=[0], kernel_ridge=recipe["ridge"],
        kernel_test_replicates=recipe["test_replicates"], kernel_test_samples=recipe["test_samples"],
        kernel_aggregation="one pooled readout on three independent fitting histories", kernel_evaluation_contract=recipe["contract"])
    return cfg


def _probe_storage(recipe, hidden_size, origins):
    """Uncompressed retained-array subtotal for navigation_pooled_reach.

    _features adds a float64 intercept column. run_probe saves float32 inputs,
    float64 targets/predictions and full statistics, but not hidden features or
    warm-up histories. np.savez_compressed changes physical disk usage by an
    unknown amount; rolling checkpoint copies are outside this subtotal.
    """
    dimension, targets = int(hidden_size) + 1, len(recipe["taus"])
    fitting, tests = int(recipe["total_fitting_samples"]), int(recipe["test_samples"])
    blocks, streams = int(recipe["fitting_blocks"]), int(recipe["test_replicates"])
    test_chunks = streams * math.ceil(tests / recipe["chunk_steps"])
    components = dict(
        fitting_raw_inputs_targets=fitting * (4 * recipe["input_dim"] + 8 * targets),
        test_raw_inputs_targets_predictions=streams * tests * (4 * recipe["input_dim"] + 16 * targets),
        full_gram_matrices=blocks * 8 * dimension ** 2,
        fitting_cross_target_squares_counts=blocks * (8 * dimension * targets + 8 * targets + 8),
        test_chunk_error_summaries=test_chunks * 2 * targets * 8,
        readout_weights_and_scalars=8 * dimension * targets + 8 * targets + 16)
    per_origin = int(sum(components.values()))
    total = int(origins) * per_origin
    return dict(estimator="retained_pooled_probe_uncompressed_array_shapes_v1",
        assumption="Every planned origin reaches the completed pooled probe; failed cases can write less.",
        per_origin_components_bytes=components, per_origin_uncompressed_payload_bytes=per_origin,
        all_origins_uncompressed_payload_bytes=total, all_origins_uncompressed_payload_gib=total / 2**30,
        planned_origins=int(origins), feature_dimension_including_intercept=dimension,
        interpretation="Lower-bound subtotal of retained uncompressed payload, not a disk reservation or a lower bound on compressed disk usage.",
        excluded=["unknown compression ratio", "NPZ headers and filesystem overhead", "model and optimizer checkpoints",
                  "rolling/recovery checkpoint copies and retention", "training/frozen-spectrum/task artifacts",
                  "JSON/CSV ledgers, receipts and duplicate small kernel summary arrays"],
        actual_disk_usage_estimated=False)


def _budget(cfg, plan):
    base = cfg["shared"]
    count = len(plan["candidates"]) * len(plan["planned_seeds"])
    origin = base["train_steps"] + base["frozen_settle_steps"] + 2 * base["measurement_steps"]
    forward = forward_budget(plan["recipe"], count)
    return dict(contract=CONTRACT, n_candidates=len(plan["candidates"]), planned_networks=count,
        origin_optimizer_updates=origin, optimizer_updates_per_network=origin,
        maximum_optimizer_updates=count * origin, by_stage=dict(development=count * origin),
        response_branches=[], response_optimizer_updates=0, lyapunov_input_steps=0,
        pooled_reach=forward, storage=_probe_storage(plan["recipe"], base["hidden_size"], count), qualification_status=QUALIFICATION,
        scope="Only this supplemental objective-map stage; frozen spectrum and task-scoring forward work is additional.")


def _seed_guard(cfg, output, seeds, parents):
    allowed = set()
    for path, digest in parents:
        marker = storage.resolve_artifact(Path(path) / "network_manifest.json").resolve()
        if storage._sha_file(marker) != digest:
            raise storage.CheckpointIntegrityError("paired parent manifest changed")
        manifest = storage.read_json(marker)
        if manifest.get("stage") != "development" or manifest.get("status") != "complete" or manifest.get("planned_seeds") != seeds:
            raise storage.IdentityMismatch("paired exception requires the exact completed development seeds")
        allowed.add(marker)
    cls = type(Path())

    class GuardPath(cls):
        def rglob(self, pattern, **kwargs):
            return (p for p in super().rglob(pattern, **kwargs) if p.resolve() not in allowed)

    runtime = fiber._new_runtime()
    runtime.Path = GuardPath
    runtime._check_no_seed_reuse(cfg, GuardPath(output), seeds)


def _runtime(plan, parents):
    runtime = fiber._new_runtime()
    runtime.CONTRACT = CONTRACT
    runtime.candidate_grid = lambda cfg: copy.deepcopy(plan["candidates"])
    runtime.source_hashes = sources
    runtime._check_no_seed_reuse = lambda cfg, out, seeds: _seed_guard(cfg, out, seeds, parents)
    runtime.validation_response_candidates = lambda instrument, candidates: set()
    runtime.planned_budget = lambda cfg, *args, **kwargs: _budget(cfg, plan)
    original_finish = runtime._finish_response_record

    def finish(record, probes, cfg):
        original_finish(record, probes, cfg)
        record.update(refinement_stage=plan["refinement_stage"], qualification_status=QUALIFICATION,
            response_status="not_planned_objective_map", admissibility_status="not_qualified")

    runtime._finish_response_record = finish

    def validate(path, cfg):
        envelope = storage.read_json(path)
        body = envelope["payload"]
        if (envelope.get("sha256") != nav._digest(body) or body.get("contract") != CONTRACT
                or body.get("plan_sha256") != nav._digest(plan) or body.get("sources") != sources()
                or body.get("scientific_config_sha256") != nav._digest(runtime.scientific_config(cfg))):
            raise storage.IdentityMismatch("refinement instrument, sources or configuration changed")
        return envelope

    runtime.validated_freeze = validate
    return runtime


def _completed_calibration(directory, design):
    from rstlib.core.navigation_refinement_artifacts import load_refinement
    directory = Path(directory)
    _, _, _, proof = load_refinement(directory, design["payload"]["profile"])
    if proof["design_sha256"] != design["sha256"] or proof["stage"] != "calibration":
        raise storage.IdentityMismatch("confirmation requires the complete matching calibration bank, including failed cases")
    return storage._sha_file(directory / "refinement_identity.json.gz")


def run(source, reach_source, output, profile, *, design, front_source, fiber_source=None,
        stage="calibration", calibration_source=None, device="cpu", resume=False, plan_only=True):
    source, reach_source, output, front_source = map(lambda p: Path(p).resolve(), (source, reach_source, output, front_source))
    fiber_source = Path(fiber_source).resolve() if fiber_source else resolve_navigation_run(source.parents[1], "fiber", profile)
    for parent in (source, reach_source, fiber_source, front_source):
        fiber._separate(parent, parent, output)
    if stage not in ("calibration", "confirmation"):
        raise ValueError("unknown refinement stage")
    parent_data = _parents(source, reach_source, fiber_source, profile)
    expected = draft_design(source, reach_source, fiber_source, front_source, profile, parent_data=parent_data)
    _validate_design(design, expected)
    _, provenance, _, original, _ = parent_data
    body = design["payload"]
    candidates = copy.deepcopy(body["candidates"] + (body["anchors"] if stage == "confirmation" else []))
    seeds = body[stage + "_seeds"]
    provenance = {k: v for k, v in provenance.items() if k != "merged_records_sha256"}
    plan = dict(contract=CONTRACT, profile=profile, refinement_stage=stage, design_sha256=design["sha256"],
        candidates=candidates, planned_seeds=seeds, recipe=body["recipe"], provenance=provenance,
        parent_relative_paths={name: os.path.relpath(path, output) for name, path in
            (("development", source), ("reach", reach_source), ("fiber", fiber_source), ("front", front_source))},
        qualification_status=QUALIFICATION, confirmatory_scope="supplemental fresh objective map only" if stage == "confirmation" else "development calibration")
    if stage == "confirmation":
        if not calibration_source:
            raise ValueError("confirmation requires --calibration-source")
        plan["calibration_identity_sha256"] = _completed_calibration(calibration_source, design)
        plan["parent_relative_paths"]["calibration"] = os.path.relpath(Path(calibration_source).resolve(), output)
        known = nav.rng_seed_intervals(original, nav.phase_seeds(original, "validation") + body["calibration_seeds"])
        proposed = nav.rng_seed_intervals(original, seeds)
        if any(a["start"] <= b["end"] and b["start"] <= a["end"] for a in known for b in proposed):
            raise ValueError("fresh confirmation overlaps original development or validation RNG roles")
    parents = [(source, body["parent_manifest_sha256"]), (fiber_source, body["fiber_manifest_sha256"])] if stage == "calibration" else []
    cfg = _config(original, plan, output, device, resume)
    nav._check_disjoint_rng_intervals(nav.rng_seed_intervals(cfg, seeds))
    _seed_guard(cfg, output, seeds, parents)
    plan["budget"] = _budget(cfg, plan)
    if plan_only:
        return plan
    torch = nav.shared._torch()
    selected = nav.shared._select_device(device)
    if str(selected).startswith("mps"):
        raise ValueError("refinement training supports CPU or CUDA")
    runtime = _runtime(plan, parents)
    cfg = _config(original, plan, output, selected, resume)
    cfg["budget"] = plan["budget"]
    identity = dict(contract=CONTRACT, plan=plan, sources=sources(),
        scientific_config_sha256=nav._digest(runtime.scientific_config(cfg)), device=str(selected),
        environment=nav._runtime_environment(torch, selected))
    payload = dict(contract=CONTRACT, plan_sha256=nav._digest(plan), sources=sources(),
        scientific_config_sha256=identity["scientific_config_sha256"], reach_endpoint=provenance)
    instrument = dict(payload=payload, sha256=nav._digest(payload))
    output.mkdir(parents=True, exist_ok=True)
    with storage.exclusive_lock(output):
        marker = output / "refinement_identity.json.gz"
        if marker.exists():
            if not resume:
                raise ValueError("refinement output exists; use --resume")
            if storage.read_json(marker) != identity:
                raise storage.IdentityMismatch("refinement identity changed")
        else:
            allowed = {".navigation.lock", ".navigation.lock.owner.json.gz"}
            if any(p.name not in allowed for p in output.iterdir()):
                raise ValueError("refinement requires a new empty output directory")
            storage.atomic_write_json_gz(marker, identity)
        metadata = dict(plan=plan, refinement_design=design, resolved_config=cfg, planned_budget=cfg["budget"],
            candidates=candidates, source_hashes=sources(), refinement_instrument=instrument)
        for name, value in metadata.items():
            path = output / (name + ".json.gz")
            if path.exists():
                old = storage.read_json(path)
                if name == "resolved_config":
                    old = copy.deepcopy(old)
                    old["navigation"]["resume"] = resume
                if old != value:
                    raise storage.IdentityMismatch("refinement metadata changed: " + name)
            else:
                if not runtime._metadata_only_directory(output):
                    raise storage.CheckpointIntegrityError("missing refinement metadata alongside simulation evidence: " + name)
                storage.atomic_write_json_gz(path, value)
        threads, rng = torch.get_num_threads(), nav._rng_state()
        try:
            summary = runtime._run_bank(cfg, output, instrument)
            summary.update(refinement_stage=stage, qualification_status=QUALIFICATION,
                frozen_navigation_chart_changed=False, confirmation_is_supplemental=stage == "confirmation")
            storage.atomic_write_json_gz(output / "summary.json.gz", summary)
            return summary
        finally:
            torch.set_num_threads(threads)
            nav._restore_rng(rng)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("smoke", "full"), required=True)
    for name in ("source", "reach-source", "front-source", "design", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--fiber-source", type=Path)
    parser.add_argument("--stage", choices=("calibration", "confirmation"), default="calibration")
    parser.add_argument("--calibration-source", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cpu")
    parser.add_argument("--resume", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan-only", action="store_true")
    mode.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    if not args.design.exists():
        if args.execute:
            parser.error("--execute requires an existing reviewed design file; generate it with --plan-only first")
        fiber_source = args.fiber_source or resolve_navigation_run(args.source.resolve().parents[1], "fiber", args.profile)
        design = draft_design(args.source, args.reach_source, fiber_source, args.front_source, args.profile)
        args.design.parent.mkdir(parents=True, exist_ok=True)
        args.design.write_text(json.dumps(design, indent=2, sort_keys=True) + "\n")
    design = storage.read_json(args.design)
    result = run(args.source, args.reach_source, args.output, args.profile, design=design,
        front_source=args.front_source, fiber_source=args.fiber_source, stage=args.stage,
        calibration_source=args.calibration_source, device=args.device, resume=args.resume, plan_only=not args.execute)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
