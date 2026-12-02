"""A prospective, paired single-control addition to the Exp2 development bank.

The existing learner runs in an isolated module namespace. Its training,
response branches, Lyapunov measurement and checkpoint machinery are unchanged;
only the explicit candidate list, paired-parent exception and pinned measurement
instrument are injected. No old archive or shared module global is rewritten.
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import os
import pickle
from pathlib import Path
from types import SimpleNamespace

from rstlib.core import navigation_storage as storage
from rstlib.experiments import rnn_navigation as nav
from rstlib.experiments.navigation_pooled_reach import forward_budget, endpoint
from rstlib.experiments.navigation_reach_endpoint import load_endpoint, assert_prospective
from rstlib.experiments.rnn_navigation_audit import _load_frozen_origin
from rstlib.experiments.rnn_navigation_reach import sources as reach_sources

CONTRACT = "paired_single_control_fiber_development"
CANDIDATE_ID = "fiber_k0025_e00490"
KAPPA = .0025
ETA = .00490


def sources():
    root = Path(__file__).resolve().parents[2]
    return {**reach_sources(), str(Path(__file__).relative_to(root)): storage._sha_file(__file__)}


def _candidate(cfg):
    kappas, etas = cfg["navigation"]["kappa_values"], cfg["navigation"]["eta_values"]
    return dict(candidate_id=CANDIDATE_ID, kappa_act=KAPPA, eta_G=ETA,
        kappa_index=None, eta_index=None,
        interior=bool(min(kappas) < KAPPA < max(kappas) and min(etas) < ETA < max(etas)),
        supplemental_control=True, physical_chart_geometry="single added control; interior is relative to the parent Cartesian chart bounds",
        log_coordinates=nav._contract().log_control_coordinates(KAPPA, ETA,
            cfg["navigation"]["kappa_reference"], cfg["navigation"]["eta_reference"]))


def _separate(source, reach, output):
    for parent in (source, reach):
        if parent == output or parent in output.parents or output in parent.parents:
            raise ValueError("fiber output must be separate from both parent archives")


def _parent_plan(source, reach, output, profile, *, prospective=True):
    source, reach, output = (Path(p).resolve() for p in (source, reach, output))
    _separate(source, reach, output)
    records, provenance, original, manifest = load_endpoint(source, reach, profile)
    # The original bytes and receipts are stable across platforms. A digest of
    # locally re-reduced Student intervals is not: SciPy quantile rounding may
    # differ by a few ulps between the DGX and the analysis Mac.
    provenance = {k: v for k, v in provenance.items() if k != "merged_records_sha256"}
    seeds = manifest["planned_seeds"]
    expected = 3 if profile == "smoke" else 10
    if len(seeds) != expected or seeds != nav.phase_seeds(original, "development"):
        raise ValueError("fiber requires all three smoke or ten full paired development seeds")
    if any(r["kappa_act"] == KAPPA and r["eta_G"] == ETA for r in records):
        raise ValueError("fiber control already exists in the source bank")
    candidate = _candidate(original)
    plan = dict(contract=CONTRACT, profile=profile,
        parent_relative_path=os.path.relpath(source, output),
        reach_relative_path=os.path.relpath(reach, output),
        parent_manifest_sha256=storage._sha_file(storage.resolve_artifact(source / "network_manifest.json")),
        parent_records_sha256=provenance["original_records_sha256"],
        pooled_parent_identity_sha256=provenance["reach_identity_sha256"],
        pooled_parent_results_sha256=provenance["results_sha256"],
        planned_seeds=list(seeds), candidates=[candidate], recipe=provenance["recipe"],
        anchor_candidate_id="k002_e002", reference_candidate_id="k001_e001",
        requirement=dict(minimum_horizon=12. if profile == "smoke" else 10000.,
                         minimum_stability=.01 if profile == "smoke" else .19),
        placement_scope="Fixed eta=.00490 from a local finite-response extrapolation; no promise of beta equivalence or eligibility.",
        role="development extension; not a validation bank, automatic chart merge or freeze",
        seed_policy="All planned paired development seeds retained; no replacement or result-dependent candidate adjustment.",
        paired_parent_exception="Only the hash-verified source development archive may share training/RNG seed roles.",
        prospective_review=assert_prospective(source, original) if prospective else None,
        provenance=provenance)
    return plan, original, manifest


def _paired_seed_guard(cfg, output, seeds, source, expected_manifest_sha256):
    """Retain the shared collision guard, excluding exactly one verified parent.

    The original guard is run in its own namespace with a Path facade that
    filters only that parent's manifest from rglob. All its existing legacy RNG
    overlap checks remain active, including against other candidate extensions.
    """
    source = Path(source).resolve()
    parent_marker = storage.resolve_artifact(source / "network_manifest.json").resolve()
    if storage._sha_file(parent_marker) != expected_manifest_sha256:
        raise storage.CheckpointIntegrityError("paired parent manifest changed")
    parent = storage.read_json(parent_marker)
    if parent.get("stage") != "development" or parent.get("status") != "complete" or set(parent["planned_seeds"]) != set(seeds):
        raise storage.IdentityMismatch("paired exception does not match the completed development seeds")
    cls = type(Path())

    class GuardPath(cls):
        def rglob(self, pattern, **kwargs):
            return (p for p in super().rglob(pattern, **kwargs)
                    if p.resolve() != parent_marker)

    isolated = _new_runtime()
    isolated.Path = GuardPath
    # Existing output-path roots must also have the filtered Path type.
    isolated._check_no_seed_reuse(cfg, GuardPath(output), seeds)


def _new_runtime():
    spec = importlib.util.spec_from_file_location("rstlib.experiments._fiber_navigation_runtime", nav.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # Public pathlib compatibility also applies to a transferred extension's
    # campaign checkpoints; hashes are still verified before unpickling.
    module.pickle = SimpleNamespace(dump=pickle.dump, load=_load_frozen_origin)
    return module


def _config(original, plan, output, device, resume):
    cfg = copy.deepcopy(original)
    cfg["workflow_contract"] = CONTRACT
    cfg["navigation"].update(stage="development", device=str(device), resume=resume,
        kappa_values=[KAPPA], eta_values=[ETA], development_seeds=len(plan["planned_seeds"]),
        frozen_file=str(output / "fiber_instrument.json.gz"),
        fiber_extension_contract=CONTRACT, fiber_candidate_id=CANDIDATE_ID,
        paired_parent_manifest_sha256=plan["parent_manifest_sha256"],
        fiber_recipe=copy.deepcopy(plan["recipe"]))
    recipe = plan["recipe"]
    cfg["shared"].update(device=str(device), kernel_taus=recipe["taus"],
        kernel_train_samples=recipe["total_fitting_samples"], kernel_fit_replicates=1,
        kernel_fit_stream_ids=[0], kernel_ridge=recipe["ridge"],
        kernel_test_replicates=recipe["test_replicates"], kernel_test_samples=recipe["test_samples"],
        kernel_aggregation="one pooled readout on three independent fitting histories",
        kernel_evaluation_contract=recipe["contract"])
    return cfg


def _runtime(plan, source, output):
    runtime = _new_runtime()
    runtime.CONTRACT = CONTRACT
    runtime.candidate_grid = lambda cfg: copy.deepcopy(plan["candidates"])
    runtime.source_hashes = sources
    runtime._check_no_seed_reuse = lambda cfg, out, seeds: _paired_seed_guard(
        cfg, out, seeds, source, plan["parent_manifest_sha256"])
    runtime.validation_response_candidates = lambda instrument, candidates: {c["candidate_id"] for c in candidates}
    original_budget = runtime.planned_budget

    def budget(cfg, response_candidate_count=None):
        result = original_budget(cfg, response_candidate_count)
        # The extension executes development only. Inherited validation power
        # tables are neither this stage's design nor a stable byte identity:
        # SciPy binomial tails may differ by a few ulps across analysis hosts.
        for key in ("prospective_power", "prospective_power_negative_class",
                    "prospective_power_joint_reference_requires_equal_class_thresholds"):
            result.pop(key, None)
        recipe = plan["recipe"]
        measured = forward_budget(recipe, len(plan["planned_seeds"]))
        result["forward_only_per_network"].update(kernel_input_steps=measured["per_origin_forward_steps"],
            kernel_target_history_input_steps=(3 + recipe["test_replicates"]) * recipe["history_steps"],
            kernel_fit_replicates=1, kernel_fitting_blocks=3,
            kernel_train_samples_per_fit=recipe["total_fitting_samples"],
            kernel_total_fitting_samples=recipe["total_fitting_samples"],
            kernel_evaluation_forward_passes=recipe["test_replicates"])
        result.update(scope="This stage executes the single paired development addition only; validation columns are unexecuted projections.",
                      extension_optimizer_updates=result["by_stage"]["development"],
                      extension_pooled_forward_steps=measured["total_forward_steps"])
        return result

    runtime.planned_budget = budget

    def validate_instrument(path, cfg):
        envelope = storage.read_json(path)
        payload = envelope["payload"]
        if (envelope.get("sha256") != nav._digest(payload)
                or payload.get("contract") != CONTRACT
                or payload.get("plan_sha256") != nav._digest(plan)
                or payload.get("sources") != sources()
                or payload.get("scientific_config_sha256") != nav._digest(runtime.scientific_config(cfg))):
            raise storage.IdentityMismatch("fiber instrument, source or scientific configuration changed")
        return envelope

    # _run_bank's existing frozen-instrument hook is reused without claiming a
    # validation freeze: stage remains development and this descriptor has its
    # own contract, source pin and verifier, not a frozen_navigation artifact.
    runtime.validated_freeze = validate_instrument
    return runtime


def run(source, reach_source, output, profile, *, device="cpu", resume=False, plan_only=False):
    source, reach_source, output = (Path(p).resolve() for p in (source, reach_source, output))
    plan, original, _ = _parent_plan(source, reach_source, output, profile)
    runtime = _runtime(plan, source, output)
    planning_cfg = _config(original, plan, output, device, resume)
    plan["budget"] = runtime.planned_budget(planning_cfg, 1)
    _paired_seed_guard(planning_cfg, output, plan["planned_seeds"], source, plan["parent_manifest_sha256"])
    if plan_only:
        return plan
    torch = nav.shared._torch()
    selected_device = nav.shared._select_device(device)
    if str(selected_device).startswith("mps"):
        raise ValueError("fiber training supports CPU or CUDA")
    cfg = _config(original, plan, output, selected_device, resume)
    cfg["budget"] = runtime.planned_budget(cfg, 1)
    environment = nav._runtime_environment(torch, selected_device)
    identity = dict(contract=CONTRACT, plan=plan, sources=sources(),
        scientific_config_sha256=nav._digest(runtime.scientific_config(cfg)),
        device=str(selected_device), environment=environment)
    payload = dict(contract=CONTRACT, plan_sha256=nav._digest(plan), sources=sources(),
        scientific_config_sha256=identity["scientific_config_sha256"],
        reach_endpoint=copy.deepcopy(plan["provenance"]))
    instrument = dict(payload=payload, sha256=nav._digest(payload))
    output.mkdir(parents=True, exist_ok=True)
    with storage.exclusive_lock(output):
        marker = output / "fiber_identity.json.gz"
        if marker.exists():
            if not resume:
                raise ValueError("fiber output exists; use --resume")
            if storage.read_json(marker) != identity:
                raise storage.IdentityMismatch("fiber identity changed")
        else:
            allowed = {".navigation.lock", ".navigation.lock.owner.json.gz"}
            if any(p.name not in allowed for p in output.iterdir()):
                raise ValueError("fiber requires a new empty directory")
            storage.atomic_write_json_gz(marker, identity)
        metadata = {"plan": plan, "resolved_config": cfg, "planned_budget": cfg["budget"],
                    "candidates": plan["candidates"], "source_hashes": sources(),
                    "fiber_instrument": instrument}
        for name, value in metadata.items():
            path = output / (name + ".json.gz")
            if path.exists():
                old = storage.read_json(path)
                if name == "resolved_config":
                    old = copy.deepcopy(old)
                    old["navigation"]["resume"] = resume
                if old != value:
                    raise storage.IdentityMismatch(f"fiber metadata changed: {name}")
            else:
                if not runtime._metadata_only_directory(output):
                    raise storage.CheckpointIntegrityError(f"missing fiber metadata alongside simulation evidence: {name}")
                storage.atomic_write_json_gz(path, value)
        threads, rng = torch.get_num_threads(), nav._rng_state()
        try:
            summary = runtime._run_bank(cfg, output, instrument)
            return dict(summary, fiber_contract=CONTRACT, candidate_id=CANDIDATE_ID)
        finally:
            torch.set_num_threads(threads)
            nav._restore_rng(rng)


def load_fiber(source, reach, directory, profile, *, verify_chunks=False):
    """Verify the standalone extension without admitting it to any frozen chart."""
    source, reach, directory = (Path(p).resolve() for p in (source, reach, directory))
    expected, original, parent = _parent_plan(source, reach, directory, profile, prospective=False)
    plan = storage.read_json(directory / "plan.json.gz")
    runtime = _runtime(expected, source, directory)
    cfg = storage.read_json(directory / "resolved_config.json.gz")
    witness = plan.get("prospective_review")
    if not isinstance(witness, dict) or witness.get("validation_outcomes_used") is not False:
        raise storage.CheckpointIntegrityError("fiber lacks its prospective authorization witness")
    expected["prospective_review"] = witness
    expected["budget"] = runtime.planned_budget(_config(original, expected, directory,
                                                       cfg["shared"]["device"], cfg["navigation"]["resume"]), 1)
    identity = storage.read_json(directory / "fiber_identity.json.gz")
    from rstlib.experiments.navigation_amendment import source_review, preserve_historical_review
    import_review = source_review(identity.get("sources"), sources(), purpose="measurement")
    expected["provenance"]["source_review"] = preserve_historical_review(
        plan["provenance"]["source_review"], parent["source_hashes"])
    # The archived plan and the supplied parents are hash-verified below.
    # Moving a completed bank can change both relative paths.
    for field in ("parent_relative_path", "reach_relative_path"):
        expected[field] = plan[field]
    if plan != expected:
        raise storage.CheckpointIntegrityError("fiber archive differs from the declared plan")
    from rstlib.core.navigation_artifacts import load_fiber as read_fiber
    records, provenance, cfg, manifest = read_fiber(source, reach, directory, profile,
                                                 verify_chunks=verify_chunks)
    provenance["import_source_review"] = import_review
    return records, provenance, cfg, manifest

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("smoke", "full"), required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--reach-source", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cpu")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args(argv)
    result = run(args.source or Path(f"results/exp2_development_{args.profile}/rnn"),
        args.reach_source or Path(f"results/exp2_reach_{args.profile}/rnn"),
        args.output or Path(f"results/exp2_fiber_{args.profile}/rnn"), args.profile,
        device=args.device, resume=args.resume, plan_only=args.plan_only)
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
