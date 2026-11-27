"""Prospective Exp2 navigation on the physical drift--diffusion control chart.

Planning and freezing are artifact-only.  Development and validation are
explicit, separate campaigns; validation never fits its selection rule.  The
shared Exp1 learner supplies adaptive readouts, all-neuron measurement, paired
actuator randomness, variance-normalized task scores and numerical safeguards.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import random
import time
import gzip
import pickle
import shutil
from pathlib import Path

import numpy as np

from rstlib.core import navigation_storage as storage
from rstlib.core.navigation_artifacts import scientific_config, RUNTIME_ONLY
save_arrays = storage.atomic_save_npz


def write_json(path, value):
    path = Path(path)
    storage.atomic_write_json_gz(path if str(path).endswith(".gz") else Path(str(path) + ".gz"), value)


def write_csv(path, rows):
    path = Path(path)
    storage.atomic_write_csv_gz(path if str(path).endswith(".gz") else Path(str(path) + ".gz"), rows)
from rstlib.core.rnn_command import optimizer_rates_valid, window_law
from rstlib.experiments import rnn_command as shared
from rstlib.experiments import rnn_response as response


CONTRACT = "physical_two_control_frozen_front_navigation_v3"
BRANCHES = ("center", "kappa_minus", "kappa_plus", "eta_minus", "eta_plus")
STAGES = ("plan", "pilot", "development", "freeze", "validation")

# These prospective design choices may be reviewed after development, before
# any validation network exists. A named, separately verified inference amendment
# can import the existing bank; it never authorizes changed-source training resume.
DEVELOPMENT_DESIGN_ONLY = {"validation_seeds", "validation_seed_count"}


def _contract():
    from rstlib.core import rnn_navigation
    return rnn_navigation


def _clean(value):
    """JSON null means unavailable; never emit NaN as a measured coordinate."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_clean(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def _digest(value):
    return hashlib.sha256(json.dumps(_clean(value), sort_keys=True,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _read(path):
    path = Path(path)
    if not path.exists() and Path(str(path) + ".gz").exists():
        path = Path(str(path) + ".gz")
    return storage.read_json(path)


def source_hashes():
    root = Path(__file__).resolve().parents[2]
    paths = [Path(__file__), root / "rstlib/core/rnn_navigation.py",
             root / "rstlib/experiments/rnn_response.py",
             root / "rstlib/experiments/rnn_command.py",
             root / "rstlib/experiments/decoupling_rnn.py",
             root / "rstlib/experiments/emergent.py",
             root / "rstlib/core/rnn_command.py", root / "rstlib/core/rnn_reach.py",
             root / "rstlib/core/rnn_response.py", root / "rstlib/core/rnn_holding.py",
             root / "rstlib/core/strategy_comparison.py", root / "rstlib/core/forced_spectrum.py",
             root / "rstlib/core/measurement.py", root / "rstlib/core/mechanism_pilot.py",
             root / "rstlib/core/navigation_storage.py",
             root / "rstlib/core/navigation_observations.py",
             root / "rstlib/core/navigation_artifacts.py",
             root / "rstlib/core/mesoscopic_diagnostics.py",
             root / "rstlib/experiments/navigation_audit_io.py",
             root / "rstlib/experiments/navigation_matched_spectrum.py",
             root / "rstlib/experiments/navigation_spectrum_comparison.py",
             root / "rstlib/experiments/navigation_pilot_report.py",
             root / "rstlib/experiments/navigation_fit_precision.py",
             root / "rstlib/experiments/navigation_audit_reach.py",
             root / "rstlib/experiments/navigation_audit_lyapunov.py",
             root / "rstlib/experiments/navigation_amendment.py",
             root / "rstlib/experiments/navigation_pooled_reach.py",
             root / "rstlib/experiments/navigation_reach_endpoint.py",
             root / "rstlib/experiments/navigation_followup_import.py",
             root / "rstlib/experiments/rnn_navigation_fiber.py",
             root / "rstlib/experiments/rnn_navigation_precision.py",
             root / "rstlib/experiments/navigation_precision.py",
             root / "rstlib/experiments/navigation_reach_amendment.json",
             root / "rstlib/experiments/navigation_readout_comparison.py",
             root / "rstlib/experiments/rnn_navigation_measurement_check.py",
             root / "rstlib/experiments/navigation_reviewed_sources.json"]
    coverage = root / "rstlib/experiments/rnn_navigation_coverage.py"
    if coverage.exists():
        paths.append(coverage)
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def candidate_grid(cfg):
    nav = cfg["navigation"]
    if nav["stage"] == "pilot" and nav.get("pilot_response_branches") == ["center"]:
        kappas, etas = nav["kappa_values"], nav["eta_values"]
        if (len(kappas) != 2 or len(etas) != 2
                or any(a >= b for axis in (kappas, etas) for a, b in zip(axis, axis[1:]))):
            raise ValueError("center-only upper-edge coverage requires a two-by-two increasing chart")
        return [dict(candidate_id=f"k{i:03d}_e{j:03d}", kappa_act=float(k), eta_G=float(e),
            kappa_index=i, eta_index=j, interior=False, outside_navigation_chart=True,
            log_coordinates=_contract().log_control_coordinates(k, e,
                nav["kappa_reference"], nav["eta_reference"]))
            for i, k in enumerate(kappas) for j, e in enumerate(etas)]
    return _contract().physical_chart(nav["kappa_values"], nav["eta_values"],
        kappa_reference=nav["kappa_reference"], eta_reference=nav["eta_reference"])


def phase_seeds(cfg, phase):
    nav = cfg["navigation"]
    if phase not in ("pilot", "development", "validation"):
        raise ValueError("unknown seed manifest phase")
    return [nav["seed"] + nav[f"{phase}_seed_offset"] + i * nav["seed_stride"]
            for i in range(nav[f"{phase}_seeds"])]


def rng_seed_intervals(cfg, seeds):
    """Torch scalar-seed namespaces; kernel streams use tagged SeedSequence."""
    nav, base = cfg["navigation"], cfg["shared"]
    span = base["train_steps"] + base["frozen_settle_steps"] + 2 * base["measurement_steps"] + nav["response_updates"]
    roles = [("initialization", 0, 0), ("actuator", 70000, 70000),
             ("training", 10000000, 10000000 + span - 1),
             ("origin_spectrum", 30000000, 30000000),
             ("task_scoring", 40000000, 40000000 + base["evaluation_batches"] - 1)]
    roles += [(f"frozen_spectrum_{i}", 110000000 + i * 1000, 110000000 + i * 1000)
              for i in range(nav["frozen_spectrum_snapshots"])]
    if nav["lyapunov_enabled"]:
        roles.append(("lyapunov", 90000000, 90000000))
    return [dict(seed=seed, role=role, start=seed + start, end=seed + end)
            for seed in seeds for role, start, end in roles]


def _check_disjoint_rng_intervals(intervals):
    latest = None
    for current in sorted(intervals, key=lambda row: (row["start"], row["end"])):
        if latest is not None and current["start"] <= latest["end"]:
            raise ValueError(f"RNG seed roles overlap: seed {latest['seed']} {latest['role']} and "
                             f"seed {current['seed']} {current['role']}")
        latest = current




def development_scientific_config(cfg):
    """Pin the development recipe while allowing a prospective validation review."""
    scientific = scientific_config(cfg)
    scientific["navigation"] = {k: v for k, v in scientific["navigation"].items()
                                if k not in DEVELOPMENT_DESIGN_ONLY}
    return scientific


def _pin_reference_variances(cfg, archived):
    """Use archived analytic constants after a narrowly bounded rounding check.

    This is not tolerance for experimental settings. Only the analytically
    computed target variances may differ by four binary64 ULPs; every other
    task-design field must be identical and the usual configuration hashes still
    check the rest of the recipe. Runtime calculations use the pinned values.
    """
    current = cfg["shared"]["task_design"]
    original = archived["shared"]["task_design"]
    field = "reference_variances"
    if {k: v for k, v in current.items() if k != field} != {
            k: v for k, v in original.items() if k != field}:
        raise ValueError("task design differs from the archived scientific recipe")
    old, new = original[field], current[field]
    if len(old) != len(new) or any(isinstance(v, bool) or not isinstance(v, (int, float))
                                  or not math.isfinite(v) or v <= 0 for v in [*old, *new]):
        raise ValueError("invalid analytic reference variances")
    if any(abs(a-b) > 4*max(math.ulp(a), math.ulp(b)) for a, b in zip(old, new)):
        raise ValueError("analytic reference variance differs beyond the declared four-ULP rounding allowance")
    current[field] = copy.deepcopy(old)
    return dict(field="shared.task_design.reference_variances", archived_values=copy.deepcopy(old),
        locally_recomputed_values=copy.deepcopy(new), rounding_adjusted=old != new,
        allowance="four binary64 ULPs for analytically recomputed constants only; all task-design settings exact",
        runtime_values="archived values, not the locally rounded recomputation")


def planned_budget(cfg, response_candidate_count=None, *, candidate_count=None):
    nav, base = cfg["navigation"], cfg["shared"]
    points = len(candidate_grid(cfg)) if candidate_count is None else int(candidate_count)
    if points < 1:
        raise ValueError("navigation chart must contain candidates")
    origin = base["train_steps"] + base["frozen_settle_steps"] + 2 * base["measurement_steps"]
    probes = len(BRANCHES) * nav["response_updates"]
    per_network = origin + probes
    pilot_branches = nav.get("pilot_response_branches", list(BRANCHES))
    pilot_per_network = origin + len(pilot_branches) * nav["response_updates"]
    response_points = points if response_candidate_count is None else int(response_candidate_count)
    if not 0 <= response_points <= points:
        raise ValueError("response candidate count leaves the chart")
    by_stage = dict(pilot=points * nav["pilot_seeds"] * pilot_per_network,
        development=points * nav["development_seeds"] * per_network,
        validation=nav["validation_seeds"] * (points * origin + response_points * probes))
    total = by_stage["development"] + by_stage["validation"]
    warmup = math.ceil(base["task_design"]["burnin_input_steps"]
                       + base["kernel_warmup_times"] * max(base["kernel_taus"]))
    fit_replicates = base["kernel_fit_replicates"]
    kernel_steps = (fit_replicates + base["kernel_test_replicates"]) * warmup \
        + fit_replicates * base["kernel_train_samples"] \
        + base["kernel_test_replicates"] * base["kernel_test_samples"]
    spectrum_steps = nav["frozen_spectrum_snapshots"] * base["probe_batch_size"] * (
        base["task_design"]["burnin_input_steps"] + base["probe_scored_steps"])
    lyapunov_steps = (nav["lyapunov_trajectories"] * nav["lyapunov_steps"]
                      if nav["lyapunov_enabled"] else 0)
    if nav["lyapunov_enabled"] and nav.get("long_lyapunov_enabled"):
        lyapunov_steps = nav["lyapunov_trajectories"] * len(nav["long_lyapunov_precisions"]) * (
            nav["long_lyapunov_state_washout"] + nav["long_lyapunov_tangent_warmup"]
            + nav["long_lyapunov_scored_steps"])
    return dict(contract=CONTRACT, n_candidates=points, origin_optimizer_updates=origin,
        response_branches=list(BRANCHES), response_updates_per_branch=nav["response_updates"],
        optimizer_updates_per_network=per_network, by_stage=by_stage,
        maximum_optimizer_updates=total,
        pilot_optimizer_updates=by_stage["pilot"],
        pilot_response_branches=pilot_branches,
        pilot_optimizer_updates_per_network=pilot_per_network,
        maximum_optimizer_updates_including_pilot=total + by_stage["pilot"],
        validation_response_candidates=response_points,
        validation_seeds=nav["validation_seeds"],
        optimizer_updates_per_additional_validation_seed=points * origin + response_points * probes,
        validation_response_policy="frozen selected + comparators + development-admissible union",
        validation_response_count_is_upper_bound=response_candidate_count is None,
        exp1_completed_optimizer_updates_reference=1761633,
        relative_to_exp1=total / 1761633,
        forward_only_per_network=dict(kernel_input_steps=kernel_steps,
            kernel_target_history_input_steps=(fit_replicates + base["kernel_test_replicates"]) * base["kernel_history_steps"],
            kernel_fit_replicates=fit_replicates,
            kernel_train_samples_per_fit=base["kernel_train_samples"],
            kernel_total_fitting_samples=fit_replicates * base["kernel_train_samples"],
            kernel_evaluation_forward_passes=base["kernel_test_replicates"],
            frozen_spectrum_input_steps=(1 + len(BRANCHES)) * spectrum_steps,
            lyapunov_input_steps=lyapunov_steps,
            lyapunov_tangent_orientations=(nav["long_lyapunov_orientations"]
                if nav.get("long_lyapunov_enabled") else 1),
            spectrum_also_projects_optimizer_rates=True,
            kernel_ridge_dimension=base["hidden_size"] + 1,
            task_scoring_and_training_window_probes_are_additional=True),
        scope="optimizer count is a reservation, not a wall-time forecast; forward work is separate",
        no_automatic_retries_or_grid_extension=True,
        checkpointing=dict(optimizer_update_interval=nav["checkpoint_interval_updates"],
            forward_chunk_interval=nav["checkpoint_interval_forward_chunks"],
            forward_chunk_steps=base["kernel_chunk_steps"], numerical_failures_never_retried=True),
        prospective_power=_contract().prospective_power(planned=nav["validation_seeds"],
            null_accuracy=nav["positive_accuracy_threshold"], alpha=nav["alpha"]),
        prospective_power_negative_class=_contract().prospective_power(planned=nav["validation_seeds"],
            null_accuracy=nav["negative_accuracy_threshold"], alpha=nav["alpha"]),
        prospective_power_joint_reference_requires_equal_class_thresholds=True,
        candidate_grid_alternatives=[dict(candidate_count=n,
            development_optimizer_updates=n * nav["development_seeds"] * per_network,
            validation_optimizer_updates=n * nav["validation_seeds"] * per_network,
            total_optimizer_updates=n * (nav["development_seeds"] + nav["validation_seeds"]) * per_network)
            for n in (15, 21, 27, 35)],
        persistence=dict(capture_offsets=persistence_offsets(nav),
            scheduled_measurement_subset="navigation selections, Fisher comparator and separately planned upper-edge controls",
            later_checkpoint_measurements_included=False,
            training_updates_added_by_capture=0),
        optional_end_to_end_trained_horizon="not implemented; off and outside this budget")


def resolved_config(config):
    supplied = copy.deepcopy(config.get("navigation", {}))
    if "validation_seed_count" in supplied and supplied["validation_seed_count"] != supplied.get("validation_seeds", 24):
        raise ValueError("use navigation.validation_seeds; validation_seed_count must agree when supplied")
    nav = {**_contract().navigation_config(), **supplied}
    profile = config.get("profile", {}).get("name", "unspecified")
    smoke = profile == "smoke"
    defaults = dict(stage="plan", kappa_values=[.00125, .0025, .005],
        eta_values=[.003, .005196152423, .009, .015588457268, .027, .046765371804, .081],
        kappa_reference=.0025, eta_reference=.009, development_seeds=10,
        pilot_seeds=1, pilot_seed_offset=2700000, resume=False, checkpoint_interval_updates=100,
        checkpoint_interval_forward_chunks=16,
        validation_seeds=24, seed=802610050, seed_stride=100000,
        development_seed_offset=0, validation_seed_offset=5000000,
        response_updates=800, probe_log_step=.08, development_dir=None,
        requirements_file=None, frozen_file=None, reviewed_requirements=False,
        save_origin_checkpoints=True, frozen_spectrum_snapshots=4,
        lyapunov_enabled=True, lyapunov_trajectories=4, lyapunov_steps=1024,
        lyapunov_washout=128, lyapunov_convergence_stride=64,
        lyapunov_convergence_tol=.02, archive_root=None, device=None,
        dataset="synthetic", learner_overrides={}, pilot_response_branches=list(BRANCHES),
        capture_persistence_checkpoints=True, long_lyapunov_enabled=True,
        long_lyapunov_precisions=["float32", "float64"] if nav.get("stage") == "pilot" else ["float32"],
        long_lyapunov_state_washout=128 if smoke else 8192,
        long_lyapunov_tangent_warmup=128 if smoke else 8192,
        long_lyapunov_scored_steps=512 if smoke else 524288,
        long_lyapunov_block_steps=64 if smoke else 32768,
        long_lyapunov_chunk_steps=64 if smoke else 1024,
        long_lyapunov_checkpoint_chunks=4,
        long_lyapunov_orientations=2, long_lyapunov_absolute_tolerance=1e-6,
        long_lyapunov_relative_tolerance=.05, long_lyapunov_sign_margin=1e-6,
        spectrum_beta_agreement_tolerance=.02, spectrum_log_tau_agreement_tolerance=math.log(1.5))
    for key, value in defaults.items():
        nav.setdefault(key, value)
    # One public sample-size control drives inference and the exact seed ledger.
    nav["validation_seed_count"] = nav["validation_seeds"]
    unknown = set(nav) - (set(defaults) | set(_contract().navigation_config()))
    if unknown:
        raise ValueError(f"unknown navigation settings: {sorted(unknown)}")
    if nav["dataset"] != "synthetic":
        raise ValueError("physical navigation currently supports the synthetic task only")
    for key in ("kappa_values", "eta_values"):
        if isinstance(nav[key], str):
            nav[key] = [float(v) for v in nav[key].split(",")]
    _contract().navigation_config(**{k: nav[k] for k in _contract().navigation_config()})
    if nav["stage"] not in STAGES:
        raise ValueError(f"navigation.stage must be one of {STAGES}")
    if nav["stage"] in ("freeze", "validation") and profile != "full":
        raise ValueError("prospective freeze and validation require the full profile; smoke is developmental")
    source = copy.deepcopy(config)
    # The shared dispatcher establishes the original Exp1 numerical/task
    # contracts.  Its command schedule is unused and cannot authorize a run.
    source["rnn_arm"]["seed"] = nav["seed"]
    source["rnn_arm"]["adaptive_readouts"] = False
    # Exp2 averages independently fitted readout scores. The shared Exp1
    # configuration and its historical 4096-sample probe remain unchanged.
    source["rnn_arm"]["kernel_train_samples"] = 256 if smoke else 16384
    if nav["device"] is not None:
        source["rnn_arm"]["device"] = nav["device"]
    for key, value in nav.get("learner_overrides", {}).items():
        if key in {"population_estimand", "optimizer_rate_contract", "adaptive_readouts",
                   "gate_tau_max", "gradient_clip_max_norm", "training_safeguard_contract"}:
            raise ValueError(f"navigation cannot override the shared safeguard {key}")
        source["rnn_arm"][key] = value
    base = response.resolved_config(source)
    base.update(kernel_fit_replicates=3, kernel_fit_stream_ids=[0, 1001, 1002],
        kernel_aggregation="mean_individual_readout_scores",
        kernel_evaluation_contract="three_fit_mean_shared_holdout")
    if base["kernel_test_replicates"] >= 1001:
        raise ValueError("kernel test streams overlap the independent fitting streams")
    for key in ("development_seeds", "validation_seeds", "pilot_seeds", "seed", "seed_stride",
                "checkpoint_interval_updates", "checkpoint_interval_forward_chunks",
                "response_updates", "frozen_spectrum_snapshots", "lyapunov_trajectories",
                "lyapunov_steps", "lyapunov_convergence_stride"):
        if isinstance(nav[key], bool) or int(nav[key]) != nav[key] or nav[key] < 1:
            raise ValueError(f"navigation.{key} must be a positive integer")
    for key in ("pilot_seed_offset", "development_seed_offset", "validation_seed_offset", "lyapunov_washout"):
        if isinstance(nav[key], bool) or int(nav[key]) != nav[key] or nav[key] < 0:
            raise ValueError(f"navigation.{key} must be a nonnegative integer")
    if nav["pilot_seeds"] != 1:
        raise ValueError("the chart timing pilot uses exactly one disjoint seed")
    if nav["validation_seeds"] < 24:
        raise ValueError("the prospective validation manifest requires at least 24 seeds")
    if nav["stage"] in ("freeze", "validation") and nav["development_seeds"] < 10:
        raise ValueError("full freeze and validation require at least ten development seeds")
    if nav["development_seeds"] < 3 or nav["frozen_spectrum_snapshots"] < 2:
        raise ValueError("development and frozen spectrum require replication")
    if (not 0 < nav["probe_log_step"] <= base["max_log_step"]
            or nav["response_updates"] < base["measurement_steps"]
            or not 0 <= nav["lyapunov_washout"] < nav["lyapunov_steps"]
            or nav["lyapunov_trajectories"] < 2):
        raise ValueError("invalid navigation probe or Lyapunov budget")
    for key in ("lyapunov_enabled", "save_origin_checkpoints", "reviewed_requirements", "resume",
                "capture_persistence_checkpoints", "long_lyapunov_enabled"):
        if not isinstance(nav[key], bool):
            raise ValueError(f"navigation.{key} must be boolean")
    if nav["capture_persistence_checkpoints"] and nav["response_updates"] < 2 * base["measurement_steps"]:
        raise ValueError("persistence midpoint must precede the final training measurement window")
    if isinstance(nav["pilot_response_branches"], str):
        nav["pilot_response_branches"] = nav["pilot_response_branches"].split(",")
    if nav["pilot_response_branches"] not in (list(BRANCHES), ["center"]):
        raise ValueError("pilot_response_branches must be all five branches or ['center']")
    if nav["stage"] not in ("plan", "pilot") and nav["pilot_response_branches"] != list(BRANCHES):
        raise ValueError("center-only response branches are restricted to the pilot")
    if isinstance(nav["long_lyapunov_precisions"], str):
        nav["long_lyapunov_precisions"] = nav["long_lyapunov_precisions"].split(",")
    if nav["long_lyapunov_precisions"] not in (["float32"], ["float32", "float64"]):
        raise ValueError("long_lyapunov_precisions must be ['float32'] or ['float32','float64']")
    for key in ("long_lyapunov_state_washout", "long_lyapunov_tangent_warmup",
                "long_lyapunov_scored_steps", "long_lyapunov_block_steps", "long_lyapunov_chunk_steps",
                "long_lyapunov_checkpoint_chunks", "long_lyapunov_orientations"):
        if isinstance(nav[key], bool) or int(nav[key]) != nav[key] or nav[key] < 1:
            raise ValueError(f"navigation.{key} must be a positive integer")
    if (nav["long_lyapunov_orientations"] < 2
            or nav["long_lyapunov_scored_steps"] < 4 * nav["long_lyapunov_block_steps"]):
        raise ValueError("long Lyapunov measurement needs two orientations and four late blocks")
    for key in ("long_lyapunov_absolute_tolerance", "long_lyapunov_relative_tolerance",
                "long_lyapunov_sign_margin", "spectrum_beta_agreement_tolerance",
                "spectrum_log_tau_agreement_tolerance"):
        if not np.isfinite(nav[key]) or nav[key] <= 0:
            raise ValueError(f"navigation.{key} must be finite and positive")
    if (nav["spectrum_beta_agreement_tolerance"] != .02
            or nav["spectrum_log_tau_agreement_tolerance"] != math.log(1.5)):
        raise ValueError("paired spectrum agreement margins are fixed at .02 and log(1.5)")
    base.update(workflow_contract=CONTRACT, run_role="physical_navigation",
        control_chart="omega=(log(kappa_act/kappa_ref),log(eta_G/eta_ref))",
        adaptive_readouts=True)
    cfg = dict(navigation=nav, shared=base, profile=profile, workflow_contract=CONTRACT)
    candidates = candidate_grid(cfg)
    if any(not base["eta_min"] < c["eta_G"] * math.exp(-nav["probe_log_step"])
           < c["eta_G"] * math.exp(nav["probe_log_step"]) < base["eta_max"] for c in candidates):
        raise ValueError("physical eta probes leave the declared actuator domain")
    span = base["train_steps"] + base["frozen_settle_steps"] + 2 * base["measurement_steps"] \
        + nav["response_updates"]
    seeds = sorted(phase_seeds(cfg, "pilot") + phase_seeds(cfg, "development") + phase_seeds(cfg, "validation"))
    if any(b - a <= span for a, b in zip(seeds, seeds[1:])):
        raise ValueError("navigation network training streams overlap across phases or seeds")
    _check_disjoint_rng_intervals(rng_seed_intervals(cfg, seeds))
    cfg["budget"] = planned_budget(cfg)
    return cfg


def model_fingerprint(model):
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        value = tensor.detach().cpu().contiguous().numpy()
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(value.shape).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def persistence_offsets(nav):
    """Scheduled update offsets on the unperturbed continuation, not new runs."""
    return sorted({0, nav["response_updates"] // 2, nav["response_updates"]})


def planned_response_branches(nav):
    return tuple(nav["pilot_response_branches"]) if nav["stage"] == "pilot" else BRANCHES


def long_lyapunov_settings(nav, precision):
    return dict(dtype=precision, trajectories=nav["lyapunov_trajectories"],
        tangent_orientations=nav["long_lyapunov_orientations"],
        **{name: nav["long_lyapunov_" + name] for name in (
            "state_washout", "tangent_warmup", "scored_steps", "block_steps", "chunk_steps",
            "checkpoint_chunks", "absolute_tolerance", "relative_tolerance", "sign_margin")},
        checkpoints=[nav["long_lyapunov_scored_steps"] // factor for factor in (8, 4, 2, 1)])


def native_long_lyapunov(state, cfg, journal, precision):
    """Restartable diagnostic clone; measurement cannot advance training RNGs."""
    from rstlib.experiments.navigation_audit_io import AuditJob
    from rstlib.experiments.navigation_audit_lyapunov import run_lyapunov
    torch = shared._torch()
    nav = cfg["navigation"]
    network = journal.data["networks"][journal.active["network_index"]]
    fingerprint = model_fingerprint(state["model"])
    settings = long_lyapunov_settings(nav, precision)
    directory = journal.out / "jobs" / "lyapunov" / f"{network['candidate_id']}_s{network['seed']}" / f"origin_{precision}"
    identity = dict(journal.identity, candidate_id=network["candidate_id"], seed=network["seed"],
                    model_sha256=fingerprint, measurement="matched_driven_origin", settings=settings)
    refusal = directory / "diagnostic_integrity_failure.json.gz"
    if refusal.exists():
        raise storage.CheckpointIntegrityError("diagnostic fingerprint failure is terminal; refusing to reuse its receipt")
    job = AuditJob(directory, identity, resume=directory.exists())
    rng = _rng_state()
    tf32 = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        clone = copy.deepcopy(state["model"]).to(dtype=getattr(torch, precision))
        clone.eval()
        clone_fingerprint = model_fingerprint(clone)
        result = run_lyapunov(clone, settings, state["seed"] + 90000000, job,
                              spectrum_config=cfg["shared"])
        if (model_fingerprint(clone) != clone_fingerprint or
                model_fingerprint(state["model"]) != fingerprint):
            storage.atomic_write_json_gz(refusal, dict(identity=identity,
                reason="diagnostic changed its frozen clone or training model", retry_policy="terminal"))
            raise RuntimeError("long driven diagnostic changed its frozen clone or training model")
        return dict(result, diagnostic_model_sha256=clone_fingerprint,
                    origin_model_sha256=fingerprint, diagnostic_job=str(directory.relative_to(journal.out)),
                    training_rng_isolated=True, tf32_disabled=True)
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32
        _restore_rng(rng)


def frozen_spectrum(state, cfg, nav, path):
    """All-neuron spectrum at one fixed model, with no optimizer updates."""
    before = model_fingerprint(state["model"])
    snapshots = []
    for index in range(nav["frozen_spectrum_snapshots"]):
        local = {**cfg, "seed": state["seed"] + 80000000 + 1000 * index}
        tau, rates, rms, info = shared.snapshot(state, local)
        snapshots.append(tau)
    row, arrays = window_law(snapshots, rms, rates, state["cohort"], state["previous"], cfg)
    row["optimizer_state_complete"] = bool(info["optimizer_state_complete"])
    row["valid"] = bool(row["numerical_resolved"] and row["optimizer_state_complete"]
                        and row["population_size"] >= cfg["minimum_active_units"]
                        and optimizer_rates_valid(row, cfg))
    row.update(model_sha256=before, spectrum_contract="frozen_weights_independent_input_batches",
               step=state["step"])
    tau = np.asarray(arrays["tau_all"])
    cap = cfg["gate_tau_max"]
    floor = state["model"].gate_floor
    effective_cap = 1 / -math.log1p(-floor)
    row.update(transport_boundary_fraction=float(np.mean(tau >= cap * (1 - cfg["gate_boundary_fraction"]))),
               transport_ceiling_fraction=float(np.mean(tau >= effective_cap * (1 - 1e-12))),
               transport_cap_violation_fraction=float(np.mean(tau > cap * (1 + 1e-12))))
    if model_fingerprint(state["model"]) != before:
        raise RuntimeError("frozen spectral measurement changed the model")
    save_arrays(path, **arrays, model_sha256=np.asarray(before),
                spectrum_contract=np.asarray(row["spectrum_contract"]))
    return row, arrays


def _diag_gate_step(model, hidden, current, tangent, return_gate=False):
    """Exact Jacobian-vector product including the physical gate floor."""
    torch = shared._torch()
    logits = current @ model.w_gate.T + hidden @ model.u_gate.T + model.gate_logit
    raw_gate = torch.sigmoid(logits)
    floor = float(getattr(model, "gate_floor", 0.))
    gate = model.gate_from_logit(logits) if hasattr(model, "gate_from_logit") else floor + (1 - floor) * raw_gate
    derivative = (1 - floor) * raw_gate * (1 - raw_gate)
    proposal = torch.tanh(current @ model.w_in.T + hidden @ model.w_rec.T + model.bias)
    propagated = ((1 - gate) * tangent + gate * (1 - proposal.square()) * (tangent @ model.w_rec.T)
                  + (proposal - hidden) * derivative * (tangent @ model.u_gate.T))
    updated = (1 - gate) * hidden + gate * proposal
    return (updated, propagated, gate) if return_gate else (updated, propagated)


def conditional_lyapunov(model, nav, seed):
    """Secondary frozen-network conditional exponent, never a primary gate."""
    torch = shared._torch()
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    n, steps, washout = nav["lyapunov_trajectories"], nav["lyapunov_steps"], nav["lyapunov_washout"]
    dtype, device = model.gate_logit.dtype, model.gate_logit.device
    inputs = torch.randn(n, steps, model.input_dim, generator=generator, dtype=dtype).to(device)
    tangent = torch.randn(n, model.hidden_size, generator=generator, dtype=dtype).to(device)
    tangent /= torch.linalg.vector_norm(tangent, dim=1, keepdim=True)
    hidden = torch.zeros_like(tangent)
    sums = torch.zeros(n, dtype=torch.float64, device=device)
    convergence_steps, convergence = [], []
    with torch.no_grad():
        for step in range(steps):
            hidden, propagated = _diag_gate_step(model, hidden, inputs[:, step], tangent)
            norms = torch.linalg.vector_norm(propagated, dim=1)
            if not bool(torch.isfinite(norms).all()) or bool((norms <= 0).any()):
                return dict(exponent=None, converged=False, status="nonfinite_or_zero_tangent",
                            input_convention="conditional_iid_standard_normal", trajectory_exponents=[])
            tangent = propagated / norms[:, None]
            if step >= washout:
                sums += torch.log(norms).double()
                count = step - washout + 1
                if count % nav["lyapunov_convergence_stride"] == 0 or step == steps - 1:
                    convergence_steps.append(count)
                    convergence.append(float((sums / count).mean().cpu()))
    exponents = (sums / (steps - washout)).cpu().numpy()
    change = abs(convergence[-1] - convergence[len(convergence) // 2]) if len(convergence) >= 3 else float("inf")
    return dict(exponent=float(exponents.mean()),
        standard_error=float(exponents.std(ddof=1) / math.sqrt(n)), trajectory_exponents=exponents,
        convergence_steps=convergence_steps, convergence_means=convergence, convergence_change=change,
        converged=bool(np.isfinite(exponents).all() and change <= nav["lyapunov_convergence_tol"]),
        status="measured", input_convention="conditional_iid_standard_normal",
        jacobian="exact_trained_diag_gate_with_physical_gate_floor", renormalization="every_step")


def observe_window(state, cfg, budget, path):
    """Reuse Exp1 measurement, committing its archive atomically before cursor advancement."""
    row, arrays = response.observe(state, cfg, budget, None)
    storage.atomic_save_npz(path, **arrays)
    return row, arrays


def response_branches(initial, base, cfg, nav, budget, prefix, progress, journal=None):
    """Five clones share origin weights, optimizer and actuator RNG state."""
    if journal is not None:
        return _resumable_response_branches(initial, base, cfg, nav, budget, prefix, progress, journal)
    for branch in planned_response_branches(nav):
        state = shared.clone_state(initial, cfg)
        state.update(failure_prefix=prefix.with_name(prefix.name + "_" + branch),
            training_context=dict(stage="navigation_response", branch=branch, candidate_id=base["candidate_id"]))
        axis, sign = (branch.rsplit("_", 1) if branch != "center" else (None, None))
        direction = -1 if sign == "minus" else 1
        if axis == "kappa":
            state["actuator"].kappa_act *= math.exp(direction * nav["probe_log_step"])
        elif axis == "eta":
            state["actuator"].eta_g *= math.exp(direction * nav["probe_log_step"])
        state["training_context"].update(kappa_act=state["actuator"].kappa_act, eta_G=state["actuator"].eta_g)
        branch_cfg = {**cfg, "kappa_act": state["actuator"].kappa_act}
        shared.train(state, nav["response_updates"] - cfg["measurement_steps"], branch_cfg, budget)
        row, _ = observe_window(state, branch_cfg, budget, prefix.with_name(prefix.name + f"_{branch}_window.npz"))
        fixed, arrays = frozen_spectrum(state, branch_cfg, nav, prefix.with_name(prefix.name + f"_{branch}_frozen.npz"))
        scores, raw = shared.score(state, branch_cfg, state["seed"] + 40000000)
        save_arrays(prefix.with_name(prefix.name + f"_{branch}_tasks.npz"), targets=raw[0], predictions=raw[1])
        progress.append(dict(candidate_id=base["candidate_id"], seed=state["seed"], branch=branch,
            status="complete", beta=_clean(fixed["beta_hat"]) if fixed["valid"] else None,
            beta_diagnostic=_clean(fixed["beta_hat"]), numerical_resolved=bool(fixed["valid"]),
            task_score=float(scores[0]), long_task_score=float(scores[1]),
            within_window_stationary=bool(row["within_window_ks"] <= cfg["stationarity_ks_tolerance"]),
            elapsed_updates=nav["response_updates"], kappa_act=state["actuator"].kappa_act,
            eta_G=state["actuator"].eta_g, model_sha256=fixed["model_sha256"],
            origin_model_sha256=base["origin_model_sha256"],
            gradient_observed_steps=row.get("gradient_observed_steps"),
            gradient_clipped_steps=row.get("gradient_clipped_steps"),
            gradient_min_scale=row.get("gradient_min_scale"),
            gradient_norm_max=row.get("gradient_norm_max"),
            numerical_failure=fixed.get("numerical_failure"),
            transport_boundary_fraction=fixed.get("transport_boundary_fraction"),
            transport_ceiling_fraction=fixed.get("transport_ceiling_fraction")))


def _finish_response_record(record, probes, cfg):
    nav = cfg["navigation"]
    by_branch = {p["branch"]: p for p in probes}
    center = by_branch.get("center", {})
    origin_score, central_score = record.get("origin_task_score"), center.get("task_score")
    record["task_score"] = origin_score
    record["central_task_score"] = central_score
    record["central_long_task_score"] = center.get("long_task_score")
    record["task_retention_passed"] = (central_score >= max(nav["task_min_score"],
        origin_score - nav["task_retention_margin"]) if central_score is not None and origin_score is not None else None)
    checks = [record.get("origin_stationary"), center.get("within_window_stationary")]
    record["response_stationary"] = False if False in checks else (True if all(x is True for x in checks) else None)
    record["stationary"] = record.get("origin_stationary")
    for axis in ("kappa", "eta"):
        minus, plus = by_branch.get(axis + "_minus", {}), by_branch.get(axis + "_plus", {})
        usable = all(p.get("numerical_resolved") and p.get("beta") is not None for p in (minus, plus))
        record["gain_" + axis] = ((plus["beta"] - minus["beta"]) / (2 * nav["probe_log_step"])) if usable else None
    gains = [record["gain_kappa"], record["gain_eta"]]
    record["gain_norm"] = float(np.linalg.norm(gains)) if all(x is not None for x in gains) else None
    if record.get("information") is not None and record["gain_norm"] is not None:
        record["scalar_pullback_trace"] = record["information"] * record["gain_norm"] ** 2


def _unavailable_record(identity, failure_id):
    return dict(identity, status="numerical_failure", failure_id=failure_id, beta=None, information=None,
        information_source="fitted_truncated_pareto_scalar",
        origin_task_score=None, task_score=None, stationary=None, gain_kappa=None, gain_eta=None,
        numerical_resolved=None, support_valid=None, optimizer_state_complete=None,
        horizon=dict(status="unresolved", lower=None, upper=None, nonmonotone=None))


def _check_no_seed_reuse(cfg, out, seeds):
    roots = {out.parent.resolve(), (Path.cwd() / "results").resolve()}
    if out.name == "rnn":
        roots.add(out.parents[1].resolve())
    if cfg["navigation"].get("archive_root"):
        roots.add(Path(cfg["navigation"]["archive_root"]).resolve())
    planned_intervals = rng_seed_intervals(cfg, seeds)
    inspected = set()
    for root in roots:
        if not root.exists():
            continue
        for path in list(root.rglob("network_manifest.json")) + list(root.rglob("network_manifest.json.gz")):
            if path.resolve() in inspected or path.parent.resolve() == out.resolve():
                continue
            inspected.add(path.resolve())
            manifest = _read(path)
            previous = {int(row["seed"]) for row in manifest.get("networks", []) if "seed" in row}
            overlap = set(seeds) & previous
            if overlap:
                raise ValueError(f"planned seed already reserved in {path}: {min(overlap)}; no retry or seed reuse")
            prior_intervals = manifest.get("rng_seed_intervals", [])
            if not prior_intervals and ((path.parent / "resolved_config.json").exists() or (path.parent / "resolved_config.json.gz").exists()):
                old = _read(path.parent / "resolved_config.json")
                if "navigation" in old and "shared" in old:
                    prior_intervals = rng_seed_intervals(old, sorted(previous))
                elif all(k in old for k in ("train_steps", "frozen_settle_steps", "measurement_steps")):
                    # Legacy Exp1 scalar namespaces; kernel streams remain
                    # separately tagged. Include preparation/readout roles
                    # conservatively when the old manifest lacks a role ledger.
                    span = old["train_steps"] + old["frozen_settle_steps"] + 2 * old["measurement_steps"] + max(
                        max(old.get("response_times", [0])),
                        (old.get("blocks_per_phase", 0) + old.get("command_hold_blocks", 0)) * old.get("command_block_steps", 0))
                    offsets = [0, 70000, 10000000, 20000000, 21000000, 30000000,
                               40000000, 50000000, 70000000, 71000000]
                    prior_intervals = [dict(seed=seed, role=f"legacy_{offset}", start=seed + offset,
                        end=seed + offset + (span if offset == 10000000 else
                            max(old.get("evaluation_batches", 1), old.get("readout_batches", 1))
                            * (old.get("blocks_per_phase", 1) + old.get("command_hold_blocks", 0))))
                        for seed in previous for offset in offsets]
                    if "seed" in old:
                        prior_intervals.append(dict(seed=old["seed"], role="legacy_common_spectrum",
                                                    start=old["seed"] + 30000000, end=old["seed"] + 30000000))
            for current in planned_intervals:
                if any(current["start"] <= prior["end"] and prior["start"] <= current["end"]
                       for prior in prior_intervals):
                    raise ValueError(f"navigation RNG role {current['role']} overlaps archived seed streams in {path}")


def _freeze(cfg, out):
    nav = cfg["navigation"]
    if not nav["development_dir"] or not nav["requirements_file"] or not nav["reviewed_requirements"]:
        raise ValueError("freeze requires development_dir, requirements_file and reviewed_requirements=true")
    development = Path(nav["development_dir"])
    manifest, records = _read(development / "network_manifest.json"), _read(development / "bank_records.json")
    if manifest.get("stage") != "development" or manifest.get("status") != "complete":
        raise ValueError("freeze requires a completed development manifest")
    development_config = _read(development / "resolved_config.json")
    constant_review = _pin_reference_variances(cfg, development_config)
    if (manifest.get("scientific_config_sha256") != _digest(scientific_config(development_config))
            or manifest.get("development_scientific_config_sha256")
               != _digest(development_scientific_config(development_config))):
        raise ValueError("development configuration does not match its completed manifest")
    original_validation_count = development_config["navigation"]["validation_seeds"]
    if nav["validation_seeds"] < original_validation_count:
        raise ValueError("the validation bank may be enlarged prospectively, not reduced below its development plan")
    if manifest.get("bank_records_sha256") != _digest(records):
        raise ValueError("development bank records changed after completion")
    requirement_file = _read(nav["requirements_file"])
    amendment = None
    same_sources = manifest.get("source_hashes") == source_hashes()
    same_recipe = manifest.get("development_scientific_config_sha256") == _digest(development_scientific_config(cfg))
    if same_sources and not same_recipe:
        raise ValueError("development and freeze scientific recipe configurations differ")
    if not same_sources:
        from rstlib.experiments.navigation_amendment import review_freeze
        amendment = review_freeze(development, development_config, cfg, manifest,
            requirement_file.get("protocol_amendment") if isinstance(requirement_file, dict) else None)
    if not same_recipe and amendment is None:
        raise ValueError("development and freeze scientific recipe configurations differ")
    original_records_sha256 = _digest(records)
    reach_endpoint = None
    reach_request = requirement_file.get("reach_amendment") if isinstance(requirement_file, dict) else None
    if reach_request is not None:
        from rstlib.experiments.navigation_reach_endpoint import load_endpoint
        if not isinstance(reach_request, dict) or not reach_request.get("directory"):
            raise ValueError("reach_amendment requires its reviewed directory and ID")
        records, reach_endpoint, _, _ = load_endpoint(development, reach_request["directory"], cfg["profile"],
            request=reach_request, prospective=True, verify_chunks=True)
        reach_endpoint["reviewed_request"] = reach_request
        write_json(out / "development_records_with_reach.json", _clean(records))
    requirements = requirement_file["requirements"] if isinstance(requirement_file, dict) else requirement_file
    candidates, negative_records, followups = candidate_grid(cfg), None, None
    followup_request = requirement_file.get("followup_amendment") if isinstance(requirement_file, dict) else None
    if followup_request is not None:
        if reach_endpoint is None:
            raise ValueError("followup amendment requires the explicitly imported pooled reach endpoint")
        from rstlib.experiments.navigation_followup_import import load_followups
        records, candidates, negative_records, followups = load_followups(
            development, reach_request["directory"], records, candidates, cfg["profile"], followup_request,
            verify_chunks=True)
        negative = next(row for row in requirements if row["kind"] == "infeasible")
        if any(negative.get(key) != value for key, value in followups["negative_requirement"].items()):
            raise ValueError("precision import is declared only for its prospectively fixed negative requirement")
        write_json(out / "development_records_with_followups.json", _clean(records))
        write_json(out / "development_negative_records_with_precision.json", _clean(negative_records))
    inference = {k: nav[k] for k in _contract().navigation_config()}
    frozen = _contract().freeze_navigation(records, candidates, requirements,
        phase_seeds(cfg, "development"), phase_seeds(cfg, "validation"), inference, reviewed=True,
        lyapunov_review=requirement_file.get("lyapunov_review") if isinstance(requirement_file, dict) else None,
        power_review=requirement_file.get("power_review") if isinstance(requirement_file, dict) else None,
        negative_records=negative_records,
        fiber_secondary=requirement_file.get("fiber_secondary") if isinstance(requirement_file, dict) else None)
    frozen_budget = planned_budget(cfg, len(_contract().validation_response_candidates(frozen)),
                                  candidate_count=len(candidates))
    payload = dict(contract=CONTRACT, frozen=frozen,
        scientific_config=scientific_config(cfg), scientific_config_sha256=_digest(scientific_config(cfg)),
        source_hashes=source_hashes(), development_records_sha256=_digest(records),
        original_development_records_sha256=original_records_sha256, reach_endpoint=reach_endpoint,
        followup_amendment=followups,
        requirements_sha256=_digest(requirements), reviewed_requirement_file_sha256=_digest(requirement_file),
        validation_seeds=phase_seeds(cfg, "validation"),
        frozen_budget=frozen_budget,
        development_scientific_config_sha256=manifest["development_scientific_config_sha256"],
        development_manifest_sha256=storage._sha_file(storage.resolve_artifact(development / "network_manifest.json")),
        protocol_amendment=amendment,
        derived_constant_rounding_review=constant_review,
        prospective_validation_design_review=dict(
            originally_planned_validation_seeds=original_validation_count,
            frozen_validation_seeds=nav["validation_seeds"],
            enlarged_before_validation=nav["validation_seeds"] > original_validation_count,
            reviewed_fields={k: dict(development=development_config["navigation"].get(k), freeze=nav.get(k))
                             for k in sorted(DEVELOPMENT_DESIGN_ONLY)
                             if development_config["navigation"].get(k) != nav.get(k)},
            no_post_validation_seed_replacement=True))
    envelope = dict(payload=payload, sha256=_digest(payload))
    write_json(out / "resolved_config.json", _clean(cfg))
    write_json(out / "frozen_navigation.json", _clean(envelope))
    write_json(out / "candidates.json", _clean(candidates))
    write_json(out / "planned_budget.json", _clean(frozen_budget))
    summary = dict(status="frozen", stage="freeze", workflow_contract=CONTRACT,
                   frozen_sha256=envelope["sha256"], optimizer_updates=0,
                   validation_seeds=nav["validation_seeds"],
                   validation_response_candidates=frozen_budget["validation_response_candidates"],
                   planned_validation_optimizer_updates=frozen_budget["by_stage"]["validation"],
                   optimizer_updates_per_additional_validation_seed=
                       frozen_budget["optimizer_updates_per_additional_validation_seed"])
    write_json(out / "summary.json", summary)
    return summary


def validated_freeze(path, cfg):
    envelope = _read(path)
    payload = envelope["payload"]
    if envelope.get("sha256") != _digest(payload) or payload.get("contract") != CONTRACT:
        raise ValueError("navigation freeze hash or contract is invalid")
    if _digest(payload["scientific_config"]) != payload["scientific_config_sha256"]:
        raise ValueError("frozen scientific configuration does not match its digest")
    _pin_reference_variances(cfg, payload["scientific_config"])
    if payload["scientific_config_sha256"] != _digest(scientific_config(cfg)):
        raise ValueError("validation settings differ from the frozen scientific configuration")
    if payload["source_hashes"] != source_hashes():
        raise ValueError("validation implementation differs from the frozen source hashes")
    if payload.get("reach_endpoint") is not None:
        from rstlib.experiments.navigation_pooled_reach import CONTRACT as REACH_CONTRACT, settings as reach_settings
        endpoint = payload["reach_endpoint"]
        if (endpoint.get("contract") != REACH_CONTRACT
                or endpoint.get("recipe") != reach_settings(cfg["profile"], cfg["shared"])):
            raise ValueError("frozen pooled reach recipe differs from the declared instrument")
    if payload["validation_seeds"] != phase_seeds(cfg, "validation"):
        raise ValueError("validation seed manifest differs from freeze")
    frozen = payload["frozen"]
    expected_candidates = candidate_grid(cfg)
    if payload.get("followup_amendment") is not None:
        from rstlib.experiments.navigation_followup_import import augmented_candidates
        expected_candidates = augmented_candidates(expected_candidates, cfg, payload["followup_amendment"])
        if payload.get("reach_endpoint") is None or frozen.get("negative_development_records_sha256") is None:
            raise ValueError("followup freeze lacks the original pooled instrument or negative precision identity")
    inference = {k: cfg["navigation"][k] for k in _contract().navigation_config()}
    if (frozen["candidates"] != expected_candidates or frozen["config"] != inference
            or frozen["development_seeds"] != phase_seeds(cfg, "development")
            or frozen["validation_seeds"] != phase_seeds(cfg, "validation")):
        raise ValueError("frozen selection contract differs from the runtime chart, seeds or inference settings")
    _contract().validate_freeze(frozen)
    expected_budget = planned_budget(cfg, len(_contract().validation_response_candidates(frozen)),
                                    candidate_count=len(expected_candidates))
    budget_identity = lambda value: {k: v for k, v in value.items() if k != "checkpointing"}
    if budget_identity(payload.get("frozen_budget", {})) != budget_identity(expected_budget):
        raise ValueError("frozen validation budget differs from its candidate subset or seed count")
    return envelope


def _pack_state(state):
    """Restart state, including actuator diagnostics and all RNG streams."""
    torch = shared._torch()
    actuator = {k: shared._cpu_tree(v) for k, v in state["actuator"].__dict__.items()
                if k not in {"model", "generator"}}
    metadata = {k: shared._cpu_tree(v) for k, v in state.items()
                if k not in {"model", "optimizer", "actuator", "device"}}
    return dict(metadata=metadata, model=shared._cpu_tree(state["model"].state_dict()),
        optimizer=shared._cpu_tree(state["optimizer"].state_dict()), actuator=actuator,
        actuator_rng=state["actuator"].generator.get_state().clone(),
        requires_grad={k: p.requires_grad for k, p in state["model"].named_parameters()})


def _restore_state(payload, cfg, device):
    state = shared.new_state(cfg, device, payload["actuator"]["eta_g"], payload["metadata"]["seed"])
    state["model"].load_state_dict(payload["model"])
    state["optimizer"].load_state_dict(payload["optimizer"])
    for name, parameter in state["model"].named_parameters():
        parameter.requires_grad_(payload["requires_grad"][name])
    state.update(payload["metadata"])
    state["actuator"].__dict__.update(copy.deepcopy(payload["actuator"]))
    state["actuator"].generator.set_state(payload["actuator_rng"])
    if state["actuator"]._zeta_pre_optimizer is not None:
        state["actuator"]._zeta_pre_optimizer = state["actuator"]._zeta_pre_optimizer.to(device)
    return state


def _rng_state():
    torch = shared._torch()
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def _restore_rng(payload):
    torch = shared._torch()
    random.setstate(payload["python"])
    np.random.set_state(payload["numpy"])
    torch.set_rng_state(payload["torch"])
    if payload["cuda"] is not None:
        torch.cuda.set_rng_state_all(payload["cuda"])


def _runtime_environment(torch, device):
    """Audit execution settings without claiming deterministic GPU replay."""
    backends = getattr(torch, "backends", None)
    cudnn = getattr(backends, "cudnn", None)
    matmul = getattr(getattr(backends, "cuda", None), "matmul", None)
    deterministic = getattr(torch, "are_deterministic_algorithms_enabled", None)
    warn_only = getattr(torch, "is_deterministic_algorithms_warn_only_enabled", None)
    return dict(device=str(device), torch_version=getattr(torch, "__version__", None),
        cuda_version=getattr(getattr(torch, "version", None), "cuda", None),
        deterministic_algorithms=bool(deterministic()) if deterministic else None,
        deterministic_warn_only=bool(warn_only()) if warn_only else None,
        cudnn_deterministic=getattr(cudnn, "deterministic", None),
        cudnn_benchmark=getattr(cudnn, "benchmark", None),
        cudnn_allow_tf32=getattr(cudnn, "allow_tf32", None),
        cuda_matmul_allow_tf32=getattr(matmul, "allow_tf32", None),
        cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        bitwise_replay_guaranteed=False)


def _record_resume(journal, torch, recovered_failures):
    """Commit an audit before continuation; survive later checkpoint fallback.

    A completed receipt or terminal numerical failure is not a resumed model
    trajectory. A continuation event is an attempted resumption: an immediate
    second crash may occur before additional work, and is retained as such.
    """
    path = journal.out / "resume_events.json.gz"
    events = list(journal.data.get("resume_events", []))
    if path.exists():
        envelope = _read(path)
        payload = envelope.get("payload", {})
        if envelope.get("sha256") != _digest(payload) or payload.get("identity") != journal.identity:
            raise RuntimeError("resume event audit identity or digest differs")
        durable_events = payload["events"]
        durable_ids = {event["event_id"] for event in durable_events}
        if any(event["event_id"] not in durable_ids for event in events):
            raise RuntimeError("resume event audit lost committed events")
        events = durable_events
    active = journal.active
    if active is not None:
        network = journal.data["networks"][active["network_index"]]
        key = (network["candidate_id"], network["seed"])
        if (network["status"] not in ("complete", "numerical_failure")
                and active["phase"] != "complete" and key not in recovered_failures):
            kernel = active.get("kernel", {})
            event = dict(event_kind="continuation_from_checkpoint", candidate_id=key[0], seed=key[1],
                stage=journal.cfg["navigation"]["stage"], phase=active["phase"],
                origin_stage=active.get("origin_stage"), branch=active.get("branch"),
                branch_stage=active.get("branch_stage"), checkpoint_generation=journal.generation,
                optimizer_step=(journal.state.get("step") if journal.state is not None else 0
                    if active["phase"] == "origin" else
                    journal.cfg["shared"]["train_steps"] + journal.cfg["shared"]["frozen_settle_steps"]
                    + 2 * journal.cfg["shared"]["measurement_steps"]),
                kernel_cursor={k: kernel.get(k) for k in ("stream", "part", "offset")} if kernel else None,
                completed_campaign_updates=journal.budget.completed,
                resumed_at_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                resumed_at_unix_ns=time.time_ns(), runtime_environment=_runtime_environment(torch, journal.device),
                interpretation="same planned network resumed; nondeterministic kernels may change replayed values")
            event["event_id"] = _digest(event)
            events.append(event)
    payload = dict(identity=journal.identity, events=events)
    # Write before any training resumes, independently of the rolling cursor.
    write_json(path, dict(payload=payload, sha256=_digest(payload)))
    journal.data["resume_events"] = events
    for network in journal.data["networks"]:
        ids = [event["event_id"] for event in events
               if event["candidate_id"] == network["candidate_id"] and event["seed"] == network["seed"]]
        if ids:
            network.update(resumed=True, resume_event_ids=ids)


def _metadata_only_directory(out):
    progress_paths = [out / "network_manifest.json", out / "network_manifest.json.gz",
                      out / "bank_records.json", out / "bank_records.json.gz",
                      out / "summary.json", out / "summary.json.gz"]
    progress_dirs = [out / "measurements", out / "checkpoints" / "terminal", out / "checkpoints" / "origins"]
    manifests = out / "checkpoints" / "campaign"
    return (not any(path.exists() for path in progress_paths)
            and not any(path.exists() and any(path.rglob("*")) for path in progress_dirs)
            and not (manifests.exists() and any(manifests.glob("*.manifest.json*"))))


class _Journal:
    """One committed campaign cursor; partial work is never counted twice.

    Frozen origin model states live in immutable compressed checkpoints. Kernel
    checkpoints contain only the recurrent carry, stream cursor and probe data,
    so a read-only chunk never rewrites the large model/optimizer payload.
    """
    def __init__(self, out, cfg, budget, device, identity, data):
        self.out, self.cfg, self.budget, self.device = out, cfg, budget, device
        self.store = storage.CheckpointStore(out / "checkpoints" / "campaign", identity, retain=2)
        self.identity, self.data = identity, data
        self.state = None
        self.generation = 0
        self.last_clock = time.perf_counter()
        if cfg["navigation"]["resume"]:
            latest = self.store.load_latest(pickle.load)
            if latest is None:
                # No training can precede the first committed campaign cursor.
                # Recover an interruption after initial metadata creation only;
                # any downstream evidence without its cursor fails closed.
                if not _metadata_only_directory(out):
                    raise ValueError("no committed campaign checkpoint but simulation evidence exists; refusing any retry")
                self.data["metadata_only_initialization_recovered"] = True
                self.commit()
                return
            payload, _, self.generation = latest
            self.data = payload["data"]
            for key, value in payload["budget"].items():
                setattr(budget, key, value)
            if payload["state"] is not None:
                self.state = _restore_state(payload["state"], self.local_config(), device)
            _restore_rng(payload["rng"])
            self.last_clock = time.perf_counter()

    @property
    def active(self):
        return self.data["active"]

    def local_config(self):
        if self.active is None:
            return self.cfg["shared"]
        network = self.data["networks"][self.active["network_index"]]
        local = {**self.cfg["shared"], "seed": network["seed"], "kappa_act": network["kappa_act"]}
        if self.active.get("branch") is not None and self.state is not None:
            local["kappa_act"] = self.state["actuator"].kappa_act
        return local

    def commit(self):
        now = time.perf_counter()
        self.data["elapsed_wall_seconds"] += now - self.last_clock
        self.last_clock = now
        payload = dict(data=self.data, state=_pack_state(self.state) if self.state is not None else None,
            budget={k: getattr(self.budget, k) for k in ("maximum", "used", "completed", "attempted")},
            rng=_rng_state())
        result = self.store.save(lambda handle: pickle.dump(payload, handle, protocol=5),
            dict(active_network_index=self.active["network_index"] if self.active else None,
                 phase=self.active.get("phase") if self.active else "between_networks",
                 completed_updates=self.budget.completed))
        self.generation = result.get("generation", self.generation + 1)

    def origin_store(self):
        network = self.data["networks"][self.active["network_index"]]
        identity = {**self.identity, "candidate_id": network["candidate_id"], "seed": network["seed"]}
        return storage.CheckpointStore(self.out / "checkpoints" / "origins" /
            f"{network['candidate_id']}_s{network['seed']}", identity, retain=2)

    def seal_origin(self):
        payload = _pack_state(self.state)
        self.origin_store().save(lambda handle: pickle.dump(payload, handle, protocol=5),
                                 dict(purpose="frozen_origin_restart", step=self.state["step"]))
        self.active["origin_saved"] = True
        if self.cfg["navigation"]["capture_persistence_checkpoints"]:
            self.seal_diagnostic(0)

    def seal_diagnostic(self, offset):
        """Retain an immutable model-only clone at a committed training cursor."""
        if not self.cfg["navigation"]["capture_persistence_checkpoints"]:
            return
        network = self.data["networks"][self.active["network_index"]]
        key = (network["candidate_id"], network["seed"], offset)
        model_hash = model_fingerprint(self.state["model"])
        rows = self.data.setdefault("persistence_checkpoints", [])
        previous = next((r for r in rows if (r["candidate_id"], r["seed"], r["offset_updates"]) == key), None)
        if previous is not None:
            if previous.get("status") != "captured" or previous["model_sha256"] != model_hash:
                raise RuntimeError("immutable persistence checkpoint conflicts with continuation")
            return
        metadata = dict(candidate_id=key[0], seed=key[1], offset_updates=offset,
            optimizer_step=self.state["step"], model_sha256=model_hash,
            status="captured", input_convention="conditional_iid_standard_normal",
            diagnostic_clone_only=True, additional_optimizer_updates=0)
        if offset == 0:
            metadata.update(artifact=str(self.origin_store().directory.relative_to(self.out)),
                            artifact_kind="existing_full_origin_checkpoint")
        else:
            path = self.out / "checkpoints" / "persistence" / f"{key[0]}_s{key[1]}" / f"offset_{offset:08d}"
            identity = dict(self.identity, candidate_id=key[0], seed=key[1],
                            offset_updates=offset, purpose="immutable_diagnostic_model")
            checkpoint = storage.CheckpointStore(path, identity)
            existing = checkpoint.load_latest(pickle.load)
            if existing is None:
                payload = dict(model=shared._cpu_tree(self.state["model"].state_dict()), metadata=metadata,
                    requires_grad={k: p.requires_grad for k, p in self.state["model"].named_parameters()})
                checkpoint.save(lambda handle: pickle.dump(payload, handle, protocol=5), metadata)
            elif existing[0]["metadata"] != metadata:
                raise RuntimeError("saved persistence model differs from committed training cursor")
            metadata.update(artifact=str(path.relative_to(self.out)), artifact_kind="compressed_model_only")
        rows.append(metadata)

    def load_origin(self):
        result = self.origin_store().load_latest(pickle.load)
        if result is None:
            raise RuntimeError("committed frozen origin checkpoint is missing")
        before = _rng_state()
        state = _restore_state(result[0], self.local_config(), self.device)
        _restore_rng(before)
        return state

    def train_to(self, target, cfg):
        interval = self.cfg["navigation"]["checkpoint_interval_updates"]
        middle = None
        if (self.cfg["navigation"]["capture_persistence_checkpoints"]
                and self.active.get("branch") == "center"):
            middle = self.active["branch_origin_step"] + self.cfg["navigation"]["response_updates"] // 2
            if self.state["step"] == middle:
                self.seal_diagnostic(middle - self.active["branch_origin_step"])
        while self.state["step"] < target:
            started = time.perf_counter()
            next_target = min(target, self.state["step"] + interval)
            if middle is not None and self.state["step"] < middle <= next_target:
                next_target = middle
            shared.train(self.state, next_target - self.state["step"], cfg, self.budget)
            self.data["timings"]["training_seconds"] += time.perf_counter() - started
            self.commit()
            if middle is not None and self.state["step"] == middle:
                self.seal_diagnostic(middle - self.active["branch_origin_step"])
                self.commit()

    def timed(self, name, function):
        started = time.perf_counter()
        value = function()
        self.data["timings"][name] += time.perf_counter() - started
        return value


def resumable_origin(cfg, device, eta, seed, budget, prefix, journal):
    active = journal.active
    if journal.state is None:
        journal.state = shared.new_state(cfg, device, eta, seed)
        journal.state.update(failure_prefix=prefix,
            training_context={"stage": "origin", "artifact_prefix": str(prefix)})
        active["origin_stage"] = "train"
        journal.commit()
    if active["origin_stage"] == "train":
        journal.train_to(cfg["train_steps"] + cfg["frozen_settle_steps"], cfg)
        active["origin_stage"] = "early"
        journal.commit()
    for tag, following in (("early", "late"), ("late", "score")):
        if active["origin_stage"] == tag:
            row, arrays = journal.timed("origin_measurement_seconds", lambda: observe_window(
                journal.state, cfg, budget, prefix.with_name(prefix.name + f"_{tag}.npz")))
            active[f"origin_{tag}"] = (row, arrays)
            active["origin_stage"] = following
            journal.commit()
    if active["origin_stage"] == "score":
        first, fa = active["origin_early"]
        row, la = active["origin_late"]
        row.update(between_window_ks=response.empirical_ks_distance(
            response.law_samples(response.population_tau(fa, cfg), cfg),
            response.law_samples(response.population_tau(la, cfg), cfg)),
            beta_drift_per_update=(row["beta_hat"] - first["beta_hat"]) / cfg["measurement_steps"])
        journal.state["cohort"] = journal.state["previous"].copy()
        scores, raw = journal.timed("origin_measurement_seconds", lambda: shared.score(journal.state, cfg, seed + 40000000))
        storage.atomic_save_npz(prefix.with_name(prefix.name + "_tasks.npz"), targets=raw[0], predictions=raw[1])
        row.update(task_score=float(scores[0]), reach_task_score=float(scores[1]), seed=seed)
        active["original"] = row
        del active["origin_early"], active["origin_late"]
        active["origin_stage"] = "complete"
        journal.commit()
    return journal.state, active["original"]


def _resumable_response_branches(initial, base, cfg, nav, budget, prefix, progress, journal):
    for branch in planned_response_branches(nav):
        if any(row["branch"] == branch for row in progress):
            continue
        active = journal.active
        if active.get("branch") != branch:
            journal.state = shared.clone_state(initial, cfg)
            state = journal.state
            state.update(failure_prefix=prefix.with_name(prefix.name + "_" + branch),
                training_context=dict(stage="navigation_response", branch=branch, candidate_id=base["candidate_id"]))
            axis, sign = branch.rsplit("_", 1) if branch != "center" else (None, None)
            multiplier = math.exp((-1 if sign == "minus" else 1) * nav["probe_log_step"])
            if axis == "kappa":
                state["actuator"].kappa_act *= multiplier
            elif axis == "eta":
                state["actuator"].eta_g *= multiplier
            state["training_context"].update(kappa_act=state["actuator"].kappa_act, eta_G=state["actuator"].eta_g)
            active.update(branch=branch, branch_stage="train", branch_origin_step=initial["step"])
            journal.commit()
        state = journal.state
        branch_cfg = {**cfg, "kappa_act": state["actuator"].kappa_act}
        if active["branch_stage"] == "train":
            journal.train_to(active["branch_origin_step"] + nav["response_updates"] - cfg["measurement_steps"], branch_cfg)
            active["branch_stage"] = "measurement"
            journal.commit()
        if active["branch_stage"] == "measurement":
            active["branch_row"], _ = journal.timed("response_measurement_seconds", lambda: observe_window(
                state, branch_cfg, budget, prefix.with_name(prefix.name + f"_{branch}_window.npz")))
            active["branch_stage"] = "frozen"
            journal.commit()
        if branch == "center":
            journal.seal_diagnostic(nav["response_updates"])
        row = active["branch_row"]
        fixed, _ = journal.timed("response_measurement_seconds", lambda: frozen_spectrum(
            state, branch_cfg, nav, prefix.with_name(prefix.name + f"_{branch}_frozen.npz")))
        scores, raw = journal.timed("response_measurement_seconds", lambda: shared.score(state, branch_cfg, state["seed"] + 40000000))
        storage.atomic_save_npz(prefix.with_name(prefix.name + f"_{branch}_tasks.npz"), targets=raw[0], predictions=raw[1])
        progress.append(dict(candidate_id=base["candidate_id"], seed=state["seed"], branch=branch,
            status="complete", beta=_clean(fixed["beta_hat"]) if fixed["valid"] else None,
            beta_diagnostic=_clean(fixed["beta_hat"]), numerical_resolved=bool(fixed["valid"]),
            task_score=float(scores[0]), long_task_score=float(scores[1]),
            within_window_stationary=bool(row["within_window_ks"] <= cfg["stationarity_ks_tolerance"]),
            elapsed_updates=nav["response_updates"], kappa_act=state["actuator"].kappa_act,
            eta_G=state["actuator"].eta_g, model_sha256=fixed["model_sha256"],
            origin_model_sha256=base["origin_model_sha256"],
            gradient_observed_steps=row.get("gradient_observed_steps"),
            gradient_clipped_steps=row.get("gradient_clipped_steps"),
            gradient_min_scale=row.get("gradient_min_scale"), gradient_norm_max=row.get("gradient_norm_max"),
            numerical_failure=fixed.get("numerical_failure"),
            transport_boundary_fraction=fixed.get("transport_boundary_fraction"),
            transport_ceiling_fraction=fixed.get("transport_ceiling_fraction")))
        active.update(branch=None, branch_stage=None)
        active.pop("branch_row", None)
        journal.state = None
        journal.commit()


class KernelMeasurementNumericsError(FloatingPointError):
    """A terminal numerical failure of the forward-only reach measurement."""


def resumable_kernel_scan(state, cfg, prefix, journal):
    """Persist numerical failure before advancing the resumable bank cursor.

    Only linear-algebra failure or explicitly detected nonfinite values are
    terminal here. I/O, configuration errors and interruptions still propagate.
    A failed probe leaves origin/response measurements available and is never
    retried, including after fallback to an older rolling checkpoint.
    """
    failure_path = prefix.with_name(prefix.name + "_kernel_failure.json.gz")
    identity = dict(model_sha256=model_fingerprint(state["model"]), seed=state["seed"],
        recipe={key: cfg[key] for key in sorted(cfg) if key.startswith("kernel_")},
        input_dim=cfg["input_dim"], burnin_input_steps=cfg["task_design"]["burnin_input_steps"])
    if failure_path.exists():
        receipt = _read(failure_path)
        payload = receipt.get("payload", {})
        if receipt.get("sha256") != _digest(payload) or payload.get("identity") != identity:
            raise storage.CheckpointIntegrityError("kernel numerical failure receipt identity or digest differs")
        failure = payload["failure"]
    else:
        try:
            return _resumable_kernel_scan_impl(state, cfg, prefix, journal)
        except (np.linalg.LinAlgError, KernelMeasurementNumericsError) as error:
            work = journal.active.get("kernel", {})
            failure = dict(type=type(error).__name__, reason=str(error),
                stream=work.get("stream"), part=work.get("part"), offset=work.get("offset"),
                retry_policy="terminal; retain planned network and continue independent measurements",
                origin_measurements_preserved=True, optimizer_updates_added=0)
            payload = dict(identity=identity, failure=failure)
            storage.atomic_write_json_gz(failure_path, dict(payload=payload, sha256=_digest(payload)))
    return (np.full(len(cfg["kernel_taus"]), np.nan),
            dict(status="unresolved", lower=None, upper=None, nonmonotone=None),
            dict(kernel_numerical_failure=failure, failure_receipt=str(failure_path)))


def _resumable_kernel_scan_impl(state, cfg, prefix, journal):
    """Restartable independent ridge fits scored on shared evaluation features.

    The endpoint averages individual readout scores, not predictions. Only one
    recurrent forward pass is made per test stream, irrespective of fit count.
    """
    torch = shared._torch()
    taus, n_train, n_test = cfg["kernel_taus"], cfg["kernel_train_samples"], cfg["kernel_test_samples"]
    n_fits = cfg.get("kernel_fit_replicates", 1)
    fit_ids = list(cfg.get("kernel_fit_stream_ids", [0, *range(1001, 1000 + n_fits)]))[:n_fits]
    if len(fit_ids) != n_fits or len(set(fit_ids)) != n_fits or set(fit_ids) & set(range(1, cfg["kernel_test_replicates"] + 1)):
        raise ValueError("kernel fitting streams must be distinct from shared evaluation streams")
    streams = [("fit", index, stream) for index, stream in enumerate(fit_ids)] + [
        ("test", index, index + 1) for index in range(cfg["kernel_test_replicates"])]
    burn = int(math.ceil(cfg["task_design"]["burnin_input_steps"] + cfg["kernel_warmup_times"] * max(taus)))
    history_steps, chunk = cfg["kernel_history_steps"], cfg["kernel_chunk_steps"]
    variances = np.asarray(response.kernel_reference_variances(taus))
    work = journal.active.setdefault("kernel", dict(stream=0, part="warmup", offset=0, hidden=None,
        training_features=[], predictions=[], targets=[], test_inputs=[], current_predictions=[], history_hashes=[],
        weights=[], train_inputs=[], train_targets=[], training_scores=[]))
    chunks_since_save = 0
    while work["stream"] < len(streams):
        role, index, stream_id = streams[work["stream"]]
        history, inputs = response.kernel_input_stream(state["seed"], stream_id, cfg["input_dim"], history_steps,
                                                       n_train if role == "fit" else n_test)
        values = history[-burn:] if work["part"] == "warmup" else inputs
        h = work["hidden"].to(state["device"]) if work["hidden"] is not None else None
        with torch.no_grad():
            while work["offset"] < len(values):
                started = time.perf_counter()
                start = work["offset"]
                x = torch.from_numpy(values[start:start + chunk]).to(state["device"])[None]
                states, h = state["model"].hidden_states(x, initial_state=h, return_state=True)
                if not bool(torch.isfinite(h).all()):
                    raise KernelMeasurementNumericsError("nonfinite recurrent carry in kernel probe")
                if work["part"] == "scored":
                    features = states[0].cpu().numpy().astype(float)
                    features = np.c_[features, np.ones(len(features))]
                    if not np.isfinite(features).all():
                        raise KernelMeasurementNumericsError("nonfinite kernel features")
                    if role == "test":
                        work["current_predictions"].append(np.asarray([features @ weights for weights in work["weights"]]))
                    else:
                        work["training_features"].append(features)
                work["offset"] += len(x[0])
                work["hidden"] = h.detach().cpu()
                journal.data["timings"]["kernel_seconds"] += time.perf_counter() - started
                journal.data["kernel_forward_steps"] += len(x[0])
                chunks_since_save += 1
                if chunks_since_save >= journal.cfg["navigation"]["checkpoint_interval_forward_chunks"]:
                    journal.commit()
                    chunks_since_save = 0
        if work["part"] == "warmup":
            work.update(part="scored", offset=0)
            journal.commit()
            continue
        started = time.perf_counter()
        u = np.tanh(np.concatenate([history[:, 0], inputs[:, 0]]).astype(float))
        y = response.kernel_targets(u, taus)[history_steps:]
        work["history_hashes"].append(hashlib.sha256(history.tobytes()).hexdigest())
        if role == "fit":
            features = np.concatenate(work["training_features"])
            penalty = np.eye(features.shape[1]) * cfg["kernel_ridge"] * len(features)
            penalty[-1, -1] = 0
            weights = np.linalg.solve(features.T @ features + penalty, features.T @ y)
            if not np.isfinite(weights).all():
                raise KernelMeasurementNumericsError("nonfinite kernel ridge weights")
            work["weights"].append(weights)
            work["train_inputs"].append(inputs)
            work["train_targets"].append(y)
            work["training_scores"].append(1 - ((features @ weights - y) ** 2).mean(axis=0) / variances)
        else:
            work["predictions"].append(np.concatenate(work["current_predictions"], axis=1))
            work["targets"].append(y)
            work["test_inputs"].append(inputs)
        work.update(stream=work["stream"] + 1, part="warmup", offset=0, hidden=None,
                    current_predictions=[], training_features=[])
        journal.data["timings"]["kernel_seconds"] += time.perf_counter() - started
        journal.commit()
    targets = np.asarray(work["targets"])
    predictions = np.asarray(work["predictions"]).swapaxes(0, 1)
    fit_scores = 1 - ((predictions - targets[None]) ** 2).mean(axis=2) / variances
    if not np.isfinite(fit_scores).all():
        raise KernelMeasurementNumericsError("nonfinite held-out kernel scores")
    replicate_scores = fit_scores.mean(axis=0)
    zero_scores = 1 - (targets ** 2).mean(axis=1) / variances
    training_mean = np.asarray(work["train_targets"]).mean(axis=1)
    mean_scores = 1 - ((targets[None] - training_mean[:, None, None, :]) ** 2).mean(axis=2) / variances
    scores = replicate_scores.mean(axis=0)
    details = dict(scores=replicate_scores, fit_scores=fit_scores, zero_scores=zero_scores,
        training_mean_scores=mean_scores.mean(axis=0), fit_training_mean_scores=mean_scores,
        training_scores=np.asarray(work["training_scores"]),
        between_fit_standard_deviation=fit_scores.mean(axis=1).std(axis=0, ddof=1) if n_fits > 1 else np.zeros(len(taus)))
    storage.atomic_save_npz(prefix.with_name(prefix.name + "_kernel.npz"), targets=targets, predictions=predictions,
        train_inputs=np.asarray(work["train_inputs"]), train_targets=np.asarray(work["train_targets"]),
        test_inputs=np.asarray(work["test_inputs"]), training_mean=training_mean,
        history_sha256=np.asarray(work["history_hashes"]), readout_weights=np.asarray(work["weights"]),
        taus=np.asarray(taus), reference_variances=variances, warmup_input_steps=burn, history_steps=history_steps,
        train_samples=n_train, total_fitting_samples=n_fits * n_train, fit_replicates=n_fits,
        fit_stream_ids=np.asarray(fit_ids), test_stream_ids=np.arange(1, cfg["kernel_test_replicates"] + 1),
        test_samples=n_test, test_replicates=cfg["kernel_test_replicates"], ridge=cfg["kernel_ridge"],
        evaluation_contract="mean_individual_readout_scores_shared_evaluation_streams",
        fit_score_axes="fit,evaluation_stream,tau", prediction_axes="fit,evaluation_stream,time,tau",
        model_sha256=np.asarray(model_fingerprint(state["model"])), **details)
    if n_fits > 1:
        from rstlib.experiments.navigation_fit_precision import summarize_fit_scores
        primary_tau = 3000. if 3000. in taus else float(taus[len(taus) // 2])
        details["precision"] = summarize_fit_scores(taus, fit_scores, cfg["kernel_threshold"], primary_tau=primary_tau)
    return scores, response.kernel_horizon(taus, scores, cfg["kernel_threshold"]), details


def validation_response_candidates(frozen, candidates):
    if frozen is None:
        return {c["candidate_id"] for c in candidates}
    return set(_contract().validation_response_candidates(frozen["payload"]["frozen"]))


def _recovered_failure_budget(budget, details):
    """Recover global counters from reservations, regardless of branch cursor.

    Successful checkpoint boundaries have used-completed equal to unused
    reservations from previously finalized numerical failures. The forensic
    report supplies the absolute campaign reservation and the successful work
    in the failed call, so it also accounts for a completed preceding branch
    that was lost when falling back from a corrupt newest checkpoint.
    """
    names = ("reserved_campaign_updates", "updates_reserved_for_call", "successful_updates_this_call")
    values = {}
    for name in names:
        value = details.get(name)
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or int(value) != value or value < 0):
            raise RuntimeError("numerical forensic reservation counters are invalid; refusing any retry")
        values[name] = int(value)
    reserved, call, success = (values[name] for name in names)
    previous_gap = budget.used - budget.completed
    previous_failed_attempts = budget.attempted - budget.completed
    completed = reserved - previous_gap - (call - success)
    attempted = completed + previous_failed_attempts + 1
    if (not 0 <= success < call or previous_gap < 0 or previous_failed_attempts < 0
            or not budget.used <= reserved <= budget.maximum
            or completed < budget.completed or attempted < budget.attempted
            or not completed <= attempted <= reserved):
        raise RuntimeError("numerical forensic counters contradict the checkpoint; refusing any retry")
    return dict(used=reserved, completed=completed, attempted=attempted)


def _pilot_timing_report(cfg, data):
    completed = [n for n in data["networks"] if n["status"] == "complete"]
    measured = data["timings"]
    count = len(completed)
    report = dict(status="measured_pilot", successful_networks=count,
        planned_networks=len(data["networks"]), wall_seconds=data["elapsed_wall_seconds"],
        component_seconds=measured, completed_kernel_forward_steps=data["kernel_forward_steps"],
        includes_checkpoint_and_compression_overhead=True,
        scope="one disjoint seed across chart; timing extrapolation is conditional on this hardware and recipe",
        freeze_blocked_until="development qualification and reviewed requirements", projections=[])
    if (count == len(data["networks"]) and count
            and nav_full_branches(cfg)):
        for responses in sorted({0, 3, 5, 7, count}):
            if responses > count:
                continue
            training_full = measured["training_seconds"] / count
            origin_fraction = cfg["budget"]["origin_optimizer_updates"] / cfg["budget"]["optimizer_updates_per_network"]
            # Training throughput is measured, while origin/branch attribution
            # remains an explicit update-ratio approximation.
            origin = training_full * origin_fraction
            branch = training_full * (1 - origin_fraction)
            origin += (measured["origin_measurement_seconds"] + measured["kernel_seconds"] + measured["lyapunov_seconds"]) / count
            branch += measured["response_measurement_seconds"] / count
            residual = max(0., data["elapsed_wall_seconds"] - sum(measured.values())) / count
            per_dev = count * (origin + branch + residual)
            per_val = count * (origin + residual) + responses * branch
            seconds = cfg["navigation"]["development_seeds"] * per_dev + cfg["navigation"]["validation_seeds"] * per_val
            report["projections"].append(dict(validation_response_candidates=responses,
                development_plus_validation_seconds=seconds, development_plus_validation_days=seconds / 86400,
                inference="linear measured component extrapolation; not a guaranteed completion time"))
    else:
        report["projection_unavailable_reason"] = (
            "center-only coverage pilot does not measure all five response branches"
            if not nav_full_branches(cfg) else
            "failed or incomplete pilot points cannot stand in for successful network timing")
    return report


def nav_full_branches(cfg):
    return tuple(cfg["navigation"]["pilot_response_branches"]) == BRANCHES


def _run_bank(cfg, out, frozen=None):
    nav, base = cfg["navigation"], cfg["shared"]
    phase, seeds, candidates = nav["stage"], phase_seeds(cfg, nav["stage"]), candidate_grid(cfg)
    if phase == "validation":
        candidates = copy.deepcopy(frozen["payload"]["frozen"]["candidates"])
    _check_no_seed_reuse(cfg, out, seeds)
    torch = shared._torch()
    torch.set_num_threads(base["num_threads"])
    device = shared._select_device(base["device"])
    response_ids = validation_response_candidates(frozen, candidates)
    actual_budget = (planned_budget(cfg, len(response_ids), candidate_count=len(candidates))
                     if phase == "validation" else planned_budget(cfg, len(response_ids)))
    write_json(out / "planned_budget.json", _clean(actual_budget))
    budget = shared.Budget({**base, "budget": {"maximum_optimizer_updates": actual_budget["by_stage"][phase]}})
    networks = [dict(stage=phase, candidate_id=c["candidate_id"], seed=seed,
        kappa_act=c["kappa_act"], eta_G=c["eta_G"], status="not_started",
        response_planned=c["candidate_id"] in response_ids) for c in candidates for seed in seeds]
    hashes, config_hash = source_hashes(), _digest(scientific_config(cfg))
    identity = dict(contract=CONTRACT, scientific_config_sha256=config_hash, source_hashes=hashes,
        development_scientific_config_sha256=_digest(development_scientific_config(cfg)),
        frozen_sha256=frozen["sha256"] if frozen else None, stage=phase, planned_seeds=seeds,
        device=str(device), torch_version=torch.__version__)
    data = dict(networks=networks, records=[], probes=[], origins=[], kernels=[], lyapunov=[], failures=[],
        persistence_checkpoints=[],
        active=None, elapsed_wall_seconds=0., kernel_forward_steps=0,
        runtime_environment=_runtime_environment(torch, device), resume_events=[],
        timings={name: 0. for name in ("training_seconds", "origin_measurement_seconds", "kernel_seconds",
                                      "lyapunov_seconds", "response_measurement_seconds")})
    journal = _Journal(out, cfg, budget, device, identity, data)
    data, networks = journal.data, journal.data["networks"]
    if getattr(journal.store, "last_recovery", None):
        data.setdefault("checkpoint_recovery_audit", []).append(journal.store.last_recovery)
    # Independently committed terminal receipts survive a fallback to an older
    # rolling checkpoint. They prevent a completed or numerically failed path
    # from ever being retrained after checkpoint corruption.
    receipt_root = out / "checkpoints" / "terminal"
    for index, network in enumerate(networks):
        receipt_path = receipt_root / f"{network['candidate_id']}_s{network['seed']}.json.gz"
        if network["status"] in ("complete", "numerical_failure") or not receipt_path.exists():
            continue
        receipt = _read(receipt_path)
        payload = receipt["payload"]
        if receipt["sha256"] != _digest(payload) or payload["identity"] != identity:
            raise RuntimeError("terminal receipt identity or digest differs; refusing to retry network")
        key = (network["candidate_id"], network["seed"])
        network.update(payload["network"])
        for collection in ("records", "probes", "origins", "kernels", "lyapunov", "failures", "persistence_checkpoints"):
            data[collection] = [r for r in data[collection] if (r.get("candidate_id"), r.get("seed")) != key]
            data[collection].extend(payload[collection])
        for name, value in payload["budget"].items():
            setattr(budget, name, max(getattr(budget, name), value))
        if data["active"] and data["active"]["network_index"] == index:
            data["active"], journal.state = None, None
        data["elapsed_wall_seconds"] = max(data["elapsed_wall_seconds"], payload["elapsed_wall_seconds"])
        for name, value in payload["timings"].items():
            data["timings"][name] = max(data["timings"][name], value)
    recovered_failures = {}
    if nav["resume"]:
        for network in networks:
            if network["status"] in ("complete", "numerical_failure"):
                continue
            prefix = f"{network['candidate_id']}_s{network['seed']}"
            paths = list((out / "measurements").glob(prefix + "*_training_failure.json*"))
            if paths:
                payloads = {_digest(_read(path)): _read(path) for path in paths}
                if len(payloads) != 1:
                    raise RuntimeError("ambiguous numerical failure forensics; refusing any retry")
                details = next(iter(payloads.values()))
                if (details.get("seed") != network["seed"]
                        or details.get("completed_updates") is None
                        or details.get("reserved_campaign_updates") is None):
                    raise RuntimeError("failure forensic identity/counters invalid; refusing any retry")
                context = details.get("context", {})
                if context.get("candidate_id", network["candidate_id"]) != network["candidate_id"]:
                    raise RuntimeError("failure forensic candidate identity differs")
                recovered_failures[(network["candidate_id"], network["seed"])] = details
        _record_resume(journal, torch, recovered_failures)
        journal.commit()

    def persist(status):
        if _digest(scientific_config(cfg)) != config_hash or source_hashes() != hashes:
            raise RuntimeError("navigation source or scientific settings changed during campaign")
        if frozen and validated_freeze(nav["frozen_file"], cfg)["sha256"] != frozen["sha256"]:
            raise RuntimeError("frozen navigation artifact changed during validation")
        write_json(out / "bank_records.json", _clean(data["records"]))
        write_json(out / "persistence_checkpoints.json", _clean(dict(
            scheduled_offsets=persistence_offsets(nav), checkpoints=data["persistence_checkpoints"],
            measurement_subset="navigation selections, Fisher comparator and separately planned upper-edge controls",
            selection_rule_fixed_before_development=True,
            measurements_at_later_checkpoints="captured_only; selected-subset measurement remains separate")))
        write_json(out / "lyapunov.json", _clean(data["lyapunov"]))
        from rstlib.experiments.navigation_spectrum_comparison import summarize_comparisons, paired_precision_report
        write_json(out / "matched_spectrum_review.json", _clean(summarize_comparisons(data["lyapunov"],
            planned_networks=networks, precisions=nav["long_lyapunov_precisions"])))
        write_json(out / "precision_review.json", _clean(paired_precision_report(data["lyapunov"],
            nav["long_lyapunov_absolute_tolerance"])))
        from rstlib.experiments.navigation_pilot_report import reach_precision_report
        write_json(out / "reach_precision.json", _clean(reach_precision_report(out, cfg, data["records"], networks)))
        for name, key in (("bank_records", "records"), ("origin_diagnostics", "origins"),
                           ("response_probes", "probes"), ("kernel_curves", "kernels"), ("lyapunov", "lyapunov")):
            write_csv(out / f"{name}.csv", _clean(data[key]))
        write_json(out / "numerical_failures.json", _clean(dict(contract=CONTRACT, failures=data["failures"])))
        write_json(out / "network_manifest.json", _clean(dict(identity, status=status, networks=networks,
            rng_seed_intervals=rng_seed_intervals(cfg, seeds),
            kernel_rng_namespace=(frozen["payload"]["reach_endpoint"]["recipe"]["stream_design"]
                if frozen and frozen["payload"].get("reach_endpoint") else
                "NumPy SeedSequence([network_seed,74000000,stream,part])"),
            reach_endpoint_contract=(frozen["payload"]["reach_endpoint"]["contract"]
                if frozen and frozen["payload"].get("reach_endpoint") else
                "mean_individual_readout_scores_shared_evaluation_streams"),
            bank_records_sha256=_digest(data["records"]),
            completed_training_updates=budget.completed, attempted_training_updates=budget.attempted,
            reserved_optimizer_updates=budget.used, checkpoint_generation=journal.generation,
            validation_response_candidate_ids=sorted(response_ids),
            elapsed_wall_seconds=data["elapsed_wall_seconds"], timings=data["timings"],
            runtime_environment=data.get("runtime_environment"), resume_events=data.get("resume_events", []),
            checkpoint_recovery_audit=data.get("checkpoint_recovery_audit", []))))

    if not nav["resume"]:
        journal.commit()
    persist("running")
    for index, network in enumerate(networks):
        if network["status"] in ("complete", "numerical_failure"):
            continue
        identity_row = {k: network[k] for k in ("stage", "candidate_id", "seed", "kappa_act", "eta_G")}
        if journal.active is None:
            network["status"] = "running"
            data["active"] = dict(network_index=index, phase="origin", progress=[], record=None)
            journal.commit()
            persist("running")
        elif journal.active["network_index"] != index:
            raise RuntimeError("restart cursor differs from first unfinished planned network")
        active = journal.active
        local = {**base, "seed": network["seed"], "kappa_act": network["kappa_act"]}
        prefix = out / "measurements" / f"{network['candidate_id']}_s{network['seed']}"
        prefix.parent.mkdir(parents=True, exist_ok=True)
        try:
            recovered = recovered_failures.pop((network["candidate_id"], network["seed"]), None)
            if recovered is not None:
                for name, value in _recovered_failure_budget(budget, recovered).items():
                    setattr(budget, name, value)
                recovered["recovered_from_forensic_without_retry"] = True
                raise shared.TrainingNumericsError(recovered)
            if active["phase"] == "origin":
                state, original = resumable_origin(local, device, network["eta_G"], network["seed"], budget, prefix, journal)
                active["phase"] = "origin_frozen"
                journal.commit()
            if active["phase"] == "origin_frozen":
                state, original = journal.state, active["original"]
                fixed, arrays = journal.timed("origin_measurement_seconds", lambda: frozen_spectrum(
                    state, local, nav, prefix.with_name(prefix.name + "_frozen.npz")))
                data["origins"].extend([dict(identity_row, measurement_kind="training_window", **original),
                    dict(identity_row, measurement_kind="frozen_origin", **fixed)])
                fingerprint = fixed["model_sha256"]
                record = dict(identity_row, status="complete", beta=_clean(fixed["beta_hat"]) if fixed["valid"] else None,
                    beta_diagnostic=_clean(fixed["beta_hat"]),
                    information=_clean(fixed.get("fitted_fisher_information")) if fixed["valid"] else None,
                    information_diagnostic=_clean(fixed.get("fitted_fisher_information")),
                    information_source="fitted_truncated_pareto_scalar",
                    empirical_information=_clean(fixed.get("empirical_tilt_information")),
                    numerical_resolved=bool(fixed["valid"]), optimizer_state_complete=fixed["optimizer_state_complete"],
                    support_valid=bool(fixed["transport_cap_violation_fraction"] == 0),
                    family_adequate=_clean(fixed.get("family_adequate")),
                    numerical_failure=fixed.get("numerical_failure"),
                    origin_task_score=_clean(original["task_score"]), origin_long_task_score=_clean(original["reach_task_score"]),
                    origin_stationary=bool(original["within_window_ks"] <= local["stationarity_ks_tolerance"]
                        and original["between_window_ks"] <= local["stationarity_ks_tolerance"]),
                    origin_model_sha256=fingerprint,
                    transport_boundary_fraction=fixed["transport_boundary_fraction"],
                    transport_ceiling_fraction=fixed["transport_ceiling_fraction"],
                    family_ks=_clean(fixed.get("family_ks")))
                for field in ("all_unit_interval_mass", "tail_mass_given_population", "fraction_at_or_above_upper",
                              "fraction_at_or_below_lower", "variance_ratio", "lambda_central_ratio"):
                    record[field] = _clean(fixed.get(field))
                record.update(task_score=record["origin_task_score"], stationary=record["origin_stationary"],
                    origin_numerical_resolved=record["numerical_resolved"], response_planned=network["response_planned"],
                    horizon=dict(status="unresolved", lower=None, upper=None))
                active["record"] = record
                journal.seal_origin()
                journal.state = None
                active["phase"] = "kernel"
                journal.commit()
            record = active["record"]
            if active["phase"] == "kernel":
                state = journal.load_origin()
                reach_endpoint = frozen["payload"].get("reach_endpoint") if frozen else None
                if reach_endpoint is not None:
                    from rstlib.experiments.navigation_reach_endpoint import validation_scan
                    scores, bounds, kernel_details = validation_scan(state, reach_endpoint["recipe"], prefix, journal, reach_endpoint)
                    kernel_recipe = dict(local, kernel_taus=reach_endpoint["recipe"]["taus"],
                        kernel_train_samples=reach_endpoint["recipe"]["total_fitting_samples"], kernel_fit_replicates=1)
                else:
                    scores, bounds, kernel_details = resumable_kernel_scan(state, local, prefix, journal)
                    kernel_recipe = local
                record["horizon"] = bounds
                if "kernel_numerical_failure" in kernel_details:
                    record["kernel_measurement_status"] = "numerical_failure"
                    record["kernel_numerical_resolved"] = False
                    record["kernel_numerical_failure"] = kernel_details["kernel_numerical_failure"]
                    network["kernel_status"] = "numerical_failure"
                    network["kernel_failure_receipt"] = str(Path(kernel_details["failure_receipt"]).relative_to(out))
                    print(f"[kernel numerical failure] {phase} {network['candidate_id']} seed={network['seed']}: "
                          f"{kernel_details['kernel_numerical_failure']['reason']}; reach unavailable; continue independent measurements", flush=True)
                else:
                    record["kernel_measurement_status"] = "complete"
                    record["kernel_numerical_resolved"] = True
                    network["kernel_status"] = "complete"
                if "precision" in kernel_details:
                    from rstlib.experiments.navigation_pilot_report import requested_prefixes
                    record["reach_precision"] = _clean(kernel_details["precision"])
                    record["reach_prefix"] = dict(threshold=local["kernel_threshold"],
                        scores=record["reach_precision"]["scores"],
                        precision_scope=record["reach_precision"]["precision_scope"])
                    record["requested_prefix_attainment"] = requested_prefixes(kernel_details["precision"]["scores"])
                    record["kernel_fit_replicates"] = local["kernel_fit_replicates"]
                    record["kernel_train_samples_per_fit"] = local["kernel_train_samples"]
                if "pooled_endpoint" in kernel_details:
                    record.update(kernel_details["pooled_endpoint"])
                    record["reach_provenance"] = dict(contract=reach_endpoint["contract"],
                        recipe=reach_endpoint["recipe"], frozen_development_results_sha256=reach_endpoint["results_sha256"])
                data["kernels"].extend(dict(identity_row, tau=tau, score=_clean(score),
                    status=record["kernel_measurement_status"],
                    model_sha256=record["origin_model_sha256"], train_samples=kernel_recipe["kernel_train_samples"],
                    test_samples=local["kernel_test_samples"], test_replicates=local["kernel_test_replicates"],
                    fit_replicates=kernel_recipe["kernel_fit_replicates"],
                    total_fitting_samples=kernel_recipe["kernel_fit_replicates"] * kernel_recipe["kernel_train_samples"])
                    for tau, score in zip(kernel_recipe["kernel_taus"], scores))
                active.pop("kernel", None)
                active["phase"] = "lyapunov"
                journal.commit()
            if active["phase"] == "lyapunov":
                if nav["lyapunov_enabled"]:
                    state = journal.load_origin()
                    if nav["long_lyapunov_enabled"]:
                        for precision in nav["long_lyapunov_precisions"]:
                            if any(r["candidate_id"] == network["candidate_id"] and r["seed"] == network["seed"]
                                   and r.get("dtype") == precision for r in data["lyapunov"]):
                                continue
                            result = journal.timed("lyapunov_seconds", lambda: native_long_lyapunov(
                                state, cfg, journal, precision))
                            from rstlib.experiments.navigation_spectrum_comparison import compare_reset_spectrum
                            result["spectrum_comparison"] = compare_reset_spectrum(result.get("matched_spectrum"),
                                prefix.with_name(prefix.name + "_frozen.npz"), cfg["shared"],
                                expected_model_sha256=record["origin_model_sha256"])
                            if precision == "float32":
                                record.update(lyapunov_exponent=_clean(result.get("late_exponent")),
                                    lyapunov_converged=result["converged"],
                                    lyapunov_measurement_contract="matched_late_window_driven_conditional")
                            data["lyapunov"].append(dict(identity_row, model_sha256=record["origin_model_sha256"],
                                **_clean(result)))
                            journal.commit()
                    else:
                        result = journal.timed("lyapunov_seconds", lambda: conditional_lyapunov(
                            state["model"], nav, network["seed"] + 90000000))
                        storage.atomic_save_npz(prefix.with_name(prefix.name + "_lyapunov.npz"),
                            **{k: np.asarray(v) for k, v in result.items() if isinstance(v, (list, np.ndarray))},
                            model_sha256=np.asarray(record["origin_model_sha256"]))
                        record.update(lyapunov_exponent=_clean(result["exponent"]), lyapunov_converged=result["converged"],
                            lyapunov_measurement_contract="legacy_short_finite_time_diagnostic")
                        data["lyapunov"].append(dict(identity_row, model_sha256=record["origin_model_sha256"],
                            **{k: _clean(v) for k, v in result.items() if not isinstance(v, (list, np.ndarray))}))
                active["phase"] = "responses"
                journal.commit()
            if active["phase"] == "responses":
                if network["response_planned"]:
                    state = journal.load_origin()
                    response_branches(state, record, local, nav, budget, prefix, active["progress"], journal)
                else:
                    record["response_status"] = "not_planned_by_frozen_union"
                active["phase"] = "complete"
                journal.commit()
            network["status"] = "complete"
        except shared.TrainingNumericsError as error:
            report_path = error.details.get("report_path")
            if report_path and Path(report_path).exists() and not str(report_path).endswith(".gz"):
                report = Path(report_path)
                compressed = Path(str(report) + ".gz")
                storage.atomic_write_json_gz(compressed, _read(report))
                report.unlink()
                error.details["report_path"] = str(compressed)
            failure_id = f"numerical_{len(data['failures']) + 1:04d}"
            data["failures"].append(dict(identity_row, failure_id=failure_id, details=error.details,
                                          phase=active["phase"], branch=active.get("branch")))
            network.update(status="numerical_failure", failure_id=failure_id)
            record = active["record"] or _unavailable_record(identity_row, failure_id)
            active["record"] = record
            record.update(status="numerical_failure", failure_id=failure_id)
            if network["response_planned"]:
                for branch in planned_response_branches(nav):
                    if not any(p["branch"] == branch for p in active["progress"]):
                        active["progress"].append(dict(identity_row, branch=branch,
                            status="unavailable_after_numerical_failure", failure_id=failure_id,
                            beta=None, task_score=None, numerical_resolved=None))
            if not any(k["candidate_id"] == network["candidate_id"] and k["seed"] == network["seed"] for k in data["kernels"]):
                data["kernels"].extend(dict(identity_row, tau=tau, score=None, failure_id=failure_id,
                    status="unavailable_after_numerical_failure") for tau in local["kernel_taus"])
            print(f"[numerical failure] {phase} {network['candidate_id']} seed={network['seed']}: {error}; retain planned case", flush=True)
            if nav["capture_persistence_checkpoints"]:
                for offset in persistence_offsets(nav):
                    if not any(r["candidate_id"] == network["candidate_id"] and r["seed"] == network["seed"]
                               and r["offset_updates"] == offset for r in data["persistence_checkpoints"]):
                        data["persistence_checkpoints"].append(dict(identity_row, offset_updates=offset,
                            status="unavailable_after_numerical_failure", failure_id=failure_id))
        _finish_response_record(active["record"], active["progress"], cfg)
        data["records"].append(active["record"])
        data["probes"].extend(active["progress"])
        key = (network["candidate_id"], network["seed"])
        receipt = dict(identity=journal.identity, network=network,
            **{name: [r for r in data[name] if (r.get("candidate_id"), r.get("seed")) == key]
               for name in ("records", "probes", "origins", "kernels", "lyapunov", "failures", "persistence_checkpoints")},
            budget={name: getattr(budget, name) for name in ("used", "completed", "attempted")},
            elapsed_wall_seconds=data["elapsed_wall_seconds"], timings=data["timings"])
        write_json(receipt_root / f"{network['candidate_id']}_s{network['seed']}.json", _clean(
            dict(payload=receipt, sha256=_digest(receipt))))
        journal.state = None
        data["active"] = None
        journal.commit()
        persist("running")
        print(f"navigation {phase} {network['candidate_id']} seed={network['seed']} updates={budget.completed}", flush=True)
    persist("complete")
    if not nav["save_origin_checkpoints"] and not nav["capture_persistence_checkpoints"]:
        # Restart requires these states while a network is active. Once every
        # terminal receipt is committed they are optional archival material.
        for network in networks:
            path = out / "checkpoints" / "origins" / f"{network['candidate_id']}_s{network['seed']}"
            if path.exists():
                shutil.rmtree(path)
    summary = dict(status="complete", stage=phase, workflow_contract=CONTRACT,
        planned_networks=len(networks), completed_networks=sum(n["status"] == "complete" for n in networks),
        numerical_failures=len(data["failures"]),
        kernel_numerical_failures=sum(n.get("kernel_status") == "numerical_failure" for n in networks),
        optimizer_updates=budget.completed,
        attempted_training_updates=budget.attempted, reserved_optimizer_updates=budget.used,
        confirmatory=phase == "validation", primary_denominator_seeds=len(seeds),
        no_seed_removal=True, source_hashes=hashes, elapsed_wall_seconds=data["elapsed_wall_seconds"],
        validation_response_candidate_ids=sorted(response_ids), checkpoint_generation=journal.generation,
        resumed_networks=sum(bool(n.get("resumed")) for n in networks),
        resume_events=len(data.get("resume_events", [])),
        replay_reproducibility="checkpoint state and RNG restored; nondeterministic GPU kernels preclude a bitwise guarantee",
        update_accounting="committed logical trajectory; after a crash up to one uncommitted chunk may be replayed",
        maximum_replayed_updates_per_crash=max(nav["checkpoint_interval_updates"], base["measurement_steps"]),
        maximum_replayed_kernel_steps_per_crash=nav["checkpoint_interval_forward_chunks"] * base["kernel_chunk_steps"],
        integrity_fallback_maximum_replayed_updates=2 * max(nav["checkpoint_interval_updates"], base["measurement_steps"]),
        integrity_fallback_maximum_replayed_kernel_steps=2 * nav["checkpoint_interval_forward_chunks"] * base["kernel_chunk_steps"],
        replay_bound_scope="ordinary interruption: one uncommitted chunk; corrupt-newest fallback: one additional committed chunk")
    if frozen:
        summary["analysis_status"] = "pending plot_all.sh; frozen design and raw bank retained"
    if phase == "pilot":
        write_json(out / "pilot_timing_report.json", _clean(_pilot_timing_report(cfg, data)))
    write_json(out / "summary.json", summary)
    return summary

def run(config, output_dir):
    cfg = resolved_config(config)
    out, stage = Path(output_dir), cfg["navigation"]["stage"]
    out.mkdir(parents=True, exist_ok=True)
    resume = cfg["navigation"]["resume"]
    if resume and stage not in ("pilot", "development", "validation"):
        raise ValueError("resume applies only to simulation stages")
    frozen = None
    if stage == "validation":
        if not cfg["navigation"]["frozen_file"]:
            raise ValueError("validation requires a reviewed, hashed frozen_file")
        frozen = validated_freeze(cfg["navigation"]["frozen_file"], cfg)
        cfg["budget"] = copy.deepcopy(frozen["payload"]["frozen_budget"])
    runtime_candidates = (frozen["payload"]["frozen"]["candidates"] if stage == "validation" else candidate_grid(cfg))
    with storage.exclusive_lock(out):
        lock_names = {".navigation.lock", ".navigation.lock.owner.json.gz"}
        existing = [p for p in out.iterdir() if p.name not in lock_names and not p.name.startswith(".writer")]
        if resume:
            previous = _read(out / "resolved_config.json")
            old, new = copy.deepcopy(previous), copy.deepcopy(cfg)
            old["navigation"].pop("resume", None)
            new["navigation"].pop("resume", None)
            if _digest(old) != _digest(new):
                raise ValueError("resume settings differ from the archived resolved configuration")
            source_path = out / "source_hashes.json"
            if not source_path.exists() and not Path(str(source_path) + ".gz").exists():
                if not _metadata_only_directory(out):
                    raise ValueError("source identity is missing alongside simulation evidence; refusing resume")
                write_json(source_path, source_hashes())
            elif _read(source_path) != source_hashes():
                raise ValueError("resume source differs from the archived implementation")
            if _metadata_only_directory(out):
                # Initial metadata writes can themselves be interrupted. Fill
                # only missing files before the first simulation checkpoint.
                for filename, value in (("planned_budget.json", cfg["budget"]), ("candidates.json", runtime_candidates)):
                    path = out / filename
                    if not path.exists() and not Path(str(path) + ".gz").exists():
                        write_json(path, _clean(value))
                if frozen and not (out / "frozen_navigation.json.gz").exists():
                    write_json(out / "frozen_navigation.json", frozen)
        elif existing:
            raise ValueError("navigation requires a new empty output directory; use explicit resume for a checkpointed campaign")
        if not resume:
            write_json(out / "resolved_config.json", _clean(cfg))
            write_json(out / "planned_budget.json", _clean(cfg["budget"]))
            write_json(out / "candidates.json", runtime_candidates)
            write_json(out / "source_hashes.json", source_hashes())
            if frozen:
                write_json(out / "frozen_navigation.json", frozen)
        if stage == "plan":
            summary = dict(status="planned_only", stage=stage, workflow_contract=CONTRACT,
                optimizer_updates=0, planned_budget=cfg["budget"], pilot_seeds=phase_seeds(cfg, "pilot"),
                development_seeds=phase_seeds(cfg, "development"), validation_seeds=phase_seeds(cfg, "validation"),
                validation_blocked_until="completed development, reviewed requirements and verified freeze")
            write_json(out / "summary.json", _clean(summary))
            return summary
        if stage == "freeze":
            return _freeze(cfg, out)
        return _run_bank(cfg, out, frozen)
