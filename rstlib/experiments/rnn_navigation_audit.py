"""Remeasure saved Exp2 pilot origins without training or changing their archive.

Run through ``X_NAV_STAGE=audit ./rst.sh exp2 smoke|full``. This is a
development measurement audit, not a new primary endpoint or a freeze.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import pathlib
import pickle
import time
from pathlib import Path

import numpy as np

from rstlib.core import navigation_storage as storage
from rstlib.experiments import rnn_navigation as navigation
from rstlib.experiments.navigation_audit_io import AuditJob

CONTRACT = "exp2_saved_origin_measurement_audit"


def audit_sources():
    root = Path(__file__).resolve().parents[2]
    paths = [Path(__file__), *Path(__file__).parent.glob("navigation_audit_*.py")]
    return {**navigation.source_hashes(),
            **{str(p.relative_to(root)): storage._sha_file(p) for p in paths}}


def audit_settings(profile, shared, overrides=None):
    if shared.get("kernel_fit_replicates", 1) != 1:
        raise ValueError("legacy saved-pilot audit requires a single-fit archive; multi-fit navigation recipes need an explicitly matched audit")
    smoke = profile == "smoke"
    settings = dict(lyapunov_all=not smoke, lyapunov_state_washout=128 if smoke else 8192,
        lyapunov_tangent_warmup=128 if smoke else 8192,
        lyapunov_scored_steps=512 if smoke else 524288,
        lyapunov_block_steps=64 if smoke else 32768,
        lyapunov_chunk_steps=64 if smoke else 1024,
        lyapunov_trajectories=4, lyapunov_tangent_orientations=2,
        lyapunov_absolute_tolerance=1e-6, lyapunov_relative_tolerance=.05,
        reach_test_samples=2 * shared["kernel_test_samples"],
        refined_test_samples=shared["kernel_test_samples"],
        test_replicates=shared["kernel_test_replicates"], checkpoint_chunks=4,
        primary_tau=shared["kernel_taus"][-2] if smoke else 3000.)
    overrides = overrides or {}
    if set(overrides) - set(settings):
        raise ValueError(f"unknown audit settings: {sorted(set(overrides) - set(settings))}")
    settings.update(overrides)
    if type(settings["lyapunov_all"]) is not bool:
        raise ValueError("lyapunov_all must be true or false")
    for key, value in settings.items():
        if key == "lyapunov_all":
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"invalid positive audit setting: {key}")
        if key not in ("primary_tau", "lyapunov_absolute_tolerance", "lyapunov_relative_tolerance") and int(value) != value:
            raise ValueError(f"audit count must be an integer: {key}")
    if settings["test_replicates"] < 2 or settings["lyapunov_trajectories"] < 2 or settings["lyapunov_tangent_orientations"] < 2:
        raise ValueError("at least two streams and tangent orientations are required")
    if settings["lyapunov_scored_steps"] < 4 * settings["lyapunov_block_steps"]:
        raise ValueError("Lyapunov measurement needs at least four blocks")
    if settings["reach_test_samples"] < shared["kernel_test_samples"]:
        raise ValueError("retained-readout audit cannot shorten the original holdout")
    if settings["primary_tau"] not in shared["kernel_taus"]:
        raise ValueError("primary time constant must exist in the saved probe")
    return settings


def verify_parent(source, profile):
    source = Path(source).resolve()
    cfg = storage.read_json(source / "resolved_config.json.gz")
    manifest = storage.read_json(source / "network_manifest.json.gz")
    records = storage.read_json(source / "bank_records.json.gz")
    if cfg["profile"] != profile or manifest.get("stage") != "pilot" or manifest.get("status") != "complete":
        raise ValueError("audit requires a completed pilot with the matching profile")
    if manifest["bank_records_sha256"] != navigation._digest(records):
        raise storage.CheckpointIntegrityError("parent bank records checksum differs")
    if manifest["scientific_config_sha256"] != navigation._digest(navigation.scientific_config(cfg)):
        raise storage.CheckpointIntegrityError("parent scientific configuration checksum differs")
    if manifest["source_hashes"] != navigation.source_hashes():
        raise storage.IdentityMismatch("parent model/measurement sources differ; review before reusing saved origins")
    keys = [(r["candidate_id"], r["seed"]) for r in records]
    planned = [(r["candidate_id"], r["seed"]) for r in manifest["networks"]]
    if len(set(keys)) != len(keys) or set(keys) != set(planned):
        raise storage.CheckpointIntegrityError("parent bank does not match its planned network ledger")
    return cfg, manifest, records


class _FrozenOriginUnpickler(pickle.Unpickler):
    """Decode trusted origin checkpoints across pathlib's module relocation.

    Python 3.13 pickles paths as pathlib._local.PosixPath; Python 3.11 has
    the same public class at pathlib.PosixPath. Map only the standard public
    path classes, without installing module aliases or editing archive bytes.
    CheckpointStore still verifies identity, SHA-256 and gzip CRC, and the
    restored model must still match its archived fingerprint.
    """

    def find_class(self, module, name):
        if module == "pathlib._local" and name in {
                "Path", "PosixPath", "WindowsPath",
                "PurePath", "PurePosixPath", "PureWindowsPath"}:
            return getattr(pathlib, name)
        return super().find_class(module, name)


def _load_frozen_origin(handle):
    return _FrozenOriginUnpickler(handle).load()


def origin_payload(source, manifest, record):
    name = f"{record['candidate_id']}_s{record['seed']}"
    directory = Path(source) / "checkpoints" / "origins" / name
    envelope = storage.read_json(directory / "identity.json.gz")
    identity = envelope["identity"]
    for key in ("scientific_config_sha256", "source_hashes", "stage", "planned_seeds", "contract", "device"):
        if identity.get(key) != manifest.get(key):
            raise storage.IdentityMismatch(f"parent origin identity differs: {key}")
    if identity.get("candidate_id") != record["candidate_id"] or identity.get("seed") != record["seed"]:
        raise storage.IdentityMismatch("parent origin candidate or seed differs")
    store = storage.CheckpointStore(directory, identity)
    loaded = store.load_latest(_load_frozen_origin)
    if loaded is None:
        raise storage.CheckpointIntegrityError(f"parent origin missing: {name}")
    marker = directory / f"generation-{loaded[2]:012d}.manifest.json.gz"
    return loaded[0], dict(manifest_sha256=storage._sha_file(marker),
                           recovery=store.last_recovery, model_sha256=record["origin_model_sha256"])


def restore_model(payload, cfg, device, record):
    """Instantiate the architecture and load weights; never create an optimizer."""
    shared = navigation.shared
    torch = shared._torch()
    model = shared._build_free_gate_rnn(cfg["input_dim"], cfg["hidden_size"],
        cfg["recurrent_scale"], 1., device, record["seed"], tau_init_max=cfg["tau_init_max"],
        gate_input_scale=cfg["gate_input_scale"], gate_recurrent_scale=cfg["gate_recurrent_scale"],
        gate_tau_max=cfg.get("gate_tau_max"))
    model.long_readout = torch.nn.Linear(cfg["hidden_size"], 1).to(device)
    model.load_state_dict(payload["model"], strict=True)
    model.eval().requires_grad_(False)
    if navigation.model_fingerprint(model) != record["origin_model_sha256"]:
        raise storage.CheckpointIntegrityError("restored origin weights differ from parent measurement")
    return model


def representative_keys(records, all_points=False):
    ordered = sorted((r for r in records if r.get("origin_model_sha256") and
                      isinstance(r.get("beta"), (int, float)) and math.isfinite(r["beta"])),
                     key=lambda r: (r["beta"], r["candidate_id"], r["seed"]))
    selected = ordered if all_points else [ordered[i] for i in sorted({0, len(ordered)//2, len(ordered)-1})] if ordered else []
    return {(r["candidate_id"], r["seed"]) for r in selected}


def reach_settings(settings, cfg, kernel, mode, profile):
    result = dict(mode=mode, saved_kernel_path=str(kernel), primary_tau=settings["primary_tau"],
        test_replicates=settings["test_replicates"], checkpoint_chunks=settings["checkpoint_chunks"],
        test_samples=settings["reach_test_samples" if mode == "retained_readout" else "refined_test_samples"])
    if mode == "refined_grid":
        taus = cfg["kernel_taus"]
        added = [math.sqrt(a*b) for a, b in zip(taus, taus[1:])] + [taus[-1]*2] if profile == "smoke" else [56.,178.,562.,1780.,5620.,17800.,31600.]
        result["taus"] = sorted(set(taus + added))
    return result


def lyapunov_settings(settings, dtype):
    result = {key.removeprefix("lyapunov_"): value for key, value in settings.items()
              if key.startswith("lyapunov_") and key != "lyapunov_all"}
    maximum = result["scored_steps"]
    first = max(result["block_steps"]*2, maximum//8)
    points = []
    while first < maximum:
        points.append(first)
        first *= 2
    result.update(dtype=dtype, checkpoint_chunks=settings["checkpoint_chunks"], checkpoints=points+[maximum])
    return result


def measurement_review(results, settings):
    """Expose paired arithmetic checks separately from convergence diagnostics."""
    indexed = {}
    for row in results:
        indexed.setdefault((row["candidate_id"], row["seed"]), {})[row.get("phase", "unavailable")] = row
    precision, reach = [], []
    for (candidate, seed), phases in sorted(indexed.items()):
        first, second = phases.get("lyapunov_float32"), phases.get("lyapunov_float64")
        if first is not None and second is not None:
            resolved = first.get("status") == second.get("status") == "measured"
            row = dict(candidate_id=candidate, seed=seed, both_measured=resolved,
                both_convergence_diagnostics_pass=bool(first.get("converged") and second.get("converged")))
            if resolved:
                paired = (first["input_chunks"] == second["input_chunks"] and
                          first["initial_tangent_sha256"] == second["initial_tangent_sha256"])
                if not paired:
                    raise storage.CheckpointIntegrityError("precision modes did not use identical canonical inputs/tangents")
                difference = abs(first["late_exponent"] - second["late_exponent"])
                row.update(canonical_inputs_and_tangents_match=True,
                    late_exponent_float32=first["late_exponent"], late_exponent_float64=second["late_exponent"],
                    absolute_late_exponent_difference=difference,
                    below_absolute_resolution_margin=difference <= settings["lyapunov_absolute_tolerance"],
                    float32_sign_diagnostic=first["sign_resolution"], float64_sign_diagnostic=second["sign_resolution"])
            precision.append(row)
        first, second = phases.get("retained_readout"), phases.get("refined_grid")
        if first is not None:
            row = dict(candidate_id=candidate, seed=seed, retained_status=first["status"],
                retained_primary_score=first.get("primary_score"),
                original_prefix_comparison=first.get("original_prefix_comparison"))
            if second is not None:
                row.update(refined_status=second["status"], refined_primary_score=second.get("primary_score"),
                    refined_horizon=second.get("uncertainty_horizon"))
            reach.append(row)
    return dict(precision_comparisons=precision, reach_comparisons=reach,
        caveats=["Precision agreement does not establish asymptotic convergence.",
                 "Refinement changes warmup/history and refits the readout; its score contrast is not an isolated precision effect.",
                 "Probe intervals condition on the frozen network and fitted readout; no fresh-network inference or selection is performed."])


def run(source, output, profile, *, device="cpu", resume=False, overrides=None, plan_only=False):
    source, output = Path(source).resolve(), Path(output).resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("audit output must be separate from the completed pilot")
    cfg, parent, records = verify_parent(source, profile)
    settings = audit_settings(profile, cfg["shared"], overrides)
    selected = representative_keys(records, settings["lyapunov_all"])
    plan = dict(contract=CONTRACT, profile=profile, source=str(source), output=str(output),
        optimizer_updates=0, settings=settings, planned_origins=len(records),
        lyapunov_origins=[dict(candidate_id=c, seed=s) for c,s in sorted(selected)],
        scope="exploratory measurement audit; no selection, freeze, training or validation",
        reach_modes=["retained_readout", "refined_grid"],
        lyapunov_dtypes=["float32", "float64"])
    if plan_only:
        return plan
    from rstlib.experiments.navigation_audit_lyapunov import run_lyapunov
    from rstlib.experiments.navigation_audit_reach import run_reach
    torch = navigation.shared._torch()
    selected_device = navigation.shared._select_device(device)
    if str(selected_device).startswith("mps"):
        raise ValueError("the paired float64 audit requires CPU or CUDA")
    if str(selected_device) == "cpu":
        torch.set_num_threads(1)
    # Both precision paths use the same represented weights and canonical
    # inputs; disable reduced-precision matmul for the FP32 reference.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    environment = navigation._runtime_environment(torch, selected_device)
    identity = dict(plan=plan, device=str(selected_device), environment=environment,
        parent_manifest_sha256=storage._sha_file(source / "network_manifest.json.gz"),
        sources=audit_sources())
    output.mkdir(parents=True, exist_ok=True)
    with storage.exclusive_lock(output, filename=".audit.lock"):
        identity_path = output / "audit_identity.json.gz"
        if identity_path.exists():
            if not resume:
                raise ValueError("audit output exists; use --resume")
            if storage.read_json(identity_path) != identity:
                raise storage.IdentityMismatch("audit source/settings/backend differ from the interrupted run")
        else:
            unexpected = [p for p in output.iterdir() if not p.name.startswith(".audit.lock")]
            if unexpected:
                raise ValueError("audit needs an empty output directory")
            storage.atomic_write_json_gz(identity_path, identity)
        results = []
        started = time.monotonic()
        for index, record in enumerate(records):
            name = f"{record['candidate_id']}_s{record['seed']}"
            kernel = source / "measurements" / f"{name}_kernel.npz"
            if not record.get("origin_model_sha256") or not kernel.exists():
                results.append(dict(candidate_id=record["candidate_id"], seed=record["seed"],
                    status="unavailable_parent_origin_or_probe", optimizer_updates=0))
                continue
            payload, provenance = origin_payload(source, parent, record)
            model = restore_model(payload, cfg["shared"], selected_device, record)
            del payload
            state = dict(model=model, seed=record["seed"], device=selected_device)
            kernel_sha = storage._sha_file(kernel)
            for mode in ("retained_readout", "refined_grid"):
                options = reach_settings(settings, cfg["shared"], kernel, mode, profile)
                job_identity = dict(audit=identity, origin=provenance, kernel_sha256=kernel_sha,
                                    candidate_id=record["candidate_id"], seed=record["seed"], settings=options)
                job = AuditJob(output / "measurements" / name / mode, job_identity, resume=resume)
                print(f"audit origin={index+1}/{len(records)} {name} phase={mode}", flush=True)
                result = run_reach(state, cfg["shared"], options, record["seed"], job)
                result = dict(result, candidate_id=record["candidate_id"], seed=record["seed"],
                    phase=mode, elapsed_seconds=job.state.get("_elapsed_seconds", 0.))
                storage.atomic_write_json_gz(job.directory / "report.json.gz", navigation._clean(result))
                results.append(result)
            if (record["candidate_id"], record["seed"]) in selected:
                for dtype in ("float32", "float64"):
                    options = lyapunov_settings(settings, dtype)
                    job_identity = dict(audit=identity, origin=provenance, candidate_id=record["candidate_id"],
                                        seed=record["seed"], settings=options)
                    job = AuditJob(output / "measurements" / name / f"lyapunov_{dtype}", job_identity, resume=resume)
                    print(f"audit origin={index+1}/{len(records)} {name} phase=lyapunov_{dtype}", flush=True)
                    measured_model = copy.deepcopy(model).to(dtype=getattr(torch, dtype))
                    result = run_lyapunov(measured_model, options, record["seed"] + 190000000, job)
                    result = dict(result, candidate_id=record["candidate_id"], seed=record["seed"],
                        phase=f"lyapunov_{dtype}", elapsed_seconds=job.state.get("_elapsed_seconds", 0.))
                    storage.atomic_write_json_gz(job.directory / "report.json.gz", navigation._clean(result))
                    results.append(result)
                    del measured_model
            if navigation.model_fingerprint(model) != record["origin_model_sha256"]:
                raise storage.CheckpointIntegrityError("measurement changed the frozen model")
            storage.atomic_write_json_gz(output / "results.json.gz", navigation._clean(results))
        storage.atomic_write_json_gz(output / "results.json.gz", navigation._clean(results))
        review = measurement_review(results, settings)
        storage.atomic_write_json_gz(output / "measurement_review.json.gz", navigation._clean(review))
        summary = dict(status="complete", contract=CONTRACT, optimizer_updates=0,
            planned_origins=len(records), measurement_jobs=len(results), settings=settings,
            lyapunov_origins=plan["lyapunov_origins"], elapsed_this_invocation_seconds=time.monotonic()-started,
            status_counts={s:sum(r.get("status")==s for r in results) for s in sorted({r.get("status", "unknown") for r in results})},
            interpretation="completion is not convergence or attainment; inspect per-job diagnostics",
            resume=resume, environment=environment)
        storage.atomic_write_json_gz(output / "summary.json.gz", navigation._clean(summary))
        return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("smoke", "full"), required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=JSON_VALUE")
    args = parser.parse_args(argv)
    overrides = {}
    for item in args.set:
        key, separator, value = item.partition("=")
        if not separator or key in overrides:
            parser.error("--set requires unique KEY=JSON_VALUE entries")
        try:
            overrides[key] = json.loads(value)
        except ValueError:
            parser.error(f"invalid JSON setting: {key}")
    source = args.source or Path(f"results/exp2_pilot_{args.profile}/rnn")
    output = args.output or Path(f"results/exp2_audit_{args.profile}/rnn")
    print(json.dumps(run(source, output, args.profile, device=args.device, resume=args.resume,
                         overrides=overrides, plan_only=args.plan_only), indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
