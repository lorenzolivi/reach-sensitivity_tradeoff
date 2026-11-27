"""Frozen electricity Exp2 replication with development selection and test scoring.

The calibrated architecture and training clock remain fixed. More network seeds
provide replication; the final calendar is never used for fitting or selection.
This module leaves historical smoke and navigation implementations unchanged.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from rstlib.core import rnn_holding as holding
from rstlib.core.io_utils import save_arrays, write_csv, write_json
from rstlib.core.real_data import split_bounds
from rstlib.experiments import rnn_command as shared
from rstlib.experiments import rnn_response as response
from rstlib.experiments import rnn_response_electricity as development

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROTOCOL = ROOT/"protocols/exp2/electricity_full.json"
CONTRACT = "electricity_acquisition_hold_full_v1"
SCOPE = ("Declared electricity acquisition/holding replication across network seeds, conditional on "
         "one fixed client panel and calendar. Fit selection uses development; fresh task scoring uses "
         "the final test calendar. No test-period training, adaptive protocol changes or automatic scientific verdict.")
TABLES = development.TABLES
file_hash = development.file_hash
OPERATIONAL_KEYS = frozenset(("data_path", "device", "num_threads"))
FEASIBILITY_RULE = "require_both_nominations_before_fresh_evaluation"


def read_protocol():
    raw = DEFAULT_PROTOCOL.read_bytes()
    value = json.loads(raw)
    if (value.get("schema_version") != 1 or value.get("workflow_contract") != CONTRACT
            or value.get("profile") != "full" or value.get("dataset") != "electricity"
            or value.get("status") != "declared" or not isinstance(value.get("settings"), dict)
            or value.get("feasibility_rule") != FEASIBILITY_RULE):
        raise ValueError("electricity full requires its declared protocol")
    return value, raw


def default_request(data_path=None, device="auto", num_threads=1):
    """Build the declared request, without inheriting synthetic full defaults."""
    protocol, _ = read_protocol()
    settings = copy.deepcopy(protocol["settings"])
    settings.update(data_path=str(Path(data_path or ROOT/"data/electricity.npz").resolve()),
                    device=device, num_threads=num_threads)
    return {"profile": {"name": "full"}, "rnn_arm": settings}


def source_hashes():
    names = set(development.source_hashes()) | {
        "rstlib/experiments/rnn_response_electricity_full.py",
        "rstlib/analysis/plot_rnn_response_electricity_full.py",
        "rstlib/analysis/rnn_holding.py", "rstlib/core/rnn_reach.py",
        "diagnostics/electricity_full.py", "run.py", "plot.py", "plot_all.sh",
    }
    return {name: file_hash(ROOT/name) for name in sorted(names)}


def resolved_config(config):
    protocol, raw = read_protocol()
    profile = config.get("profile", {})
    profile = profile.get("name") if isinstance(profile, dict) else profile
    if profile != "full":
        raise ValueError("electricity full adapter requires profile=full")
    settings = config.get("rnn_arm", {})
    scientific = {k: v for k, v in settings.items() if k not in OPERATIONAL_KEYS}
    if scientific != protocol["settings"]:
        raise ValueError("electricity full settings differ from the frozen protocol; only data_path/device/num_threads may vary")
    cfg = development.resolved_config({"profile": {"name": "smoke"}, "rnn_arm": copy.deepcopy(settings)})
    for key in ("prepared_sha256", "prepared_manifest_sha256"):
        if cfg["data_identity"][key] != protocol["data_identity"].get(key):
            raise ValueError("electricity full data identity differs from the protocol")
    lo, hi = split_bounds(cfg, "test")
    if hi-lo < cfg["forecast_context_hours"]+max(cfg["forecast_horizons"]):
        raise ValueError("final test partition cannot support the declared forecasting context")
    if (cfg["evaluation_seeds"] != protocol["primary_inference"]["planned_seed_pairs"]
            or cfg["minimum_evaluation_seeds"] != protocol["primary_inference"]["minimum_resolved_pairs"]):
        raise ValueError("electricity full seed counts differ from the declared inference")
    cfg.update(profile="full", workflow_contract=CONTRACT, confirmatory=True,
        run_role="electricity_full", scope=SCOPE,
        real_evaluation_split="test", final_test_partition_planned=True,
        used_data_partitions=["train", "probe", "development", "test"], unused_data_partitions=["pilot"],
        phase_meanings={"fit": "fit-network development calibration", "validation": "fresh-seed final-calendar replication"},
        thresholds_scope="Declared electricity development thresholds; evidence assessed jointly, never an automatic scientific verdict",
        protocol_sha256=hashlib.sha256(raw).hexdigest(), protocol_source=str(DEFAULT_PROTOCOL.resolve()),
        feasibility_rule=protocol["feasibility_rule"],
        primary_inference=copy.deepcopy(protocol["primary_inference"]))
    cfg["task_design"].update(score_partition="development for fit; test for fresh networks",
        inference_unit="network seed, conditional on fixed calendar and clients")
    return cfg


def freeze_predictions(bases, responses, cfg):
    frozen = development.freeze_predictions(bases, responses, cfg)
    frozen.update(workflow_contract=CONTRACT, calendar_partition="development",
        fresh_network_phase="fresh-seed final-test evaluation", scope=SCOPE,
        protocol_sha256=cfg["protocol_sha256"], frozen_before_test_access=True)
    return frozen


def origin(cfg, device, eta, seed, budget, prefix, *, phase, frozen_hash, before_test_score=None):
    if phase not in ("fit", "validation") or (phase == "validation" and not frozen_hash):
        raise ValueError("final-calendar scoring requires frozen development predictions")
    state = shared.new_state(cfg, device, eta, seed)
    state.update(data_score_split="development" if phase == "fit" else "test",
        failure_prefix=prefix, training_context={"stage": "origin", "artifact_prefix": str(prefix)})
    shared.train(state, cfg["train_steps"]+cfg["frozen_settle_steps"], cfg, budget)
    first, fa = response.observe(state, cfg, budget, prefix.with_name(prefix.name+"_early.npz"))
    row, la = response.observe(state, cfg, budget, prefix.with_name(prefix.name+"_late.npz"))
    row.update(between_window_ks=response.empirical_ks_distance(
        response.law_samples(response.population_tau(fa, cfg), cfg),
        response.law_samples(response.population_tau(la, cfg), cfg)),
        beta_drift_per_update=(row["beta_hat"]-first["beta_hat"])/cfg["measurement_steps"])
    state["cohort"] = state["previous"].copy()
    if phase == "validation" and before_test_score is not None:
        before_test_score(seed)
    scores, raw = shared.score(state, cfg, seed+40000000)
    save_arrays(prefix.with_name(prefix.name+"_tasks.npz"), targets=raw[0], predictions=raw[1])
    row.update(task_score=float(scores[0]), reach_task_score=float(scores[1]), seed=seed,
               forecast_score_split=state["data_score_split"])
    return state, row


def run(config, output_dir):
    cfg = resolved_config(config)
    out = Path(output_dir)
    if out.exists() and any(p.name != "run_metadata.json" for p in out.iterdir()):
        raise ValueError("electricity full requires empty output; no overwrite or implicit resume")
    out.mkdir(parents=True, exist_ok=True)
    torch = shared._torch()
    torch.set_num_threads(cfg["num_threads"])
    device, budget = shared._select_device(cfg["device"]), shared.Budget(cfg)
    started = time.monotonic()
    write_json(out/"resolved_config.json",cfg)
    protocol, protocol_bytes = read_protocol()
    (out/"protocol.json").write_bytes(protocol_bytes)
    write_json(out/"planned_budget.json",cfg["budget"])
    hashes = source_hashes()
    write_json(out/"source_hashes.json",hashes)
    config_hash = file_hash(out/"resolved_config.json")
    tables = {name:[] for name in TABLES}
    networks = [dict(phase=phase,control_index=i,control_value=eta,replica=r,seed=seed,status="not_started")
        for phase in ("fit","validation") for i,eta in enumerate(cfg["control_values"])
        for r,seed in enumerate(holding.campaign_seeds(cfg,phase))]
    failures, frozen, frozen_hash, test_access_events = [], None, None, []

    def mark_test_access(seed):
        if not frozen_hash or file_hash(out/"frozen_predictions.json") != frozen_hash:
            raise ValueError("final-calendar access requires intact frozen development predictions")
        test_access_events.append(dict(seed=seed, control_index=network["control_index"],
                                       before="origin_task_score", frozen_predictions_sha256=frozen_hash))
        persist()

    def persist():
        if source_hashes() != hashes:
            raise ValueError("electricity full source changed during execution")
        if file_hash(out/"protocol.json") != cfg["protocol_sha256"]:
            raise ValueError("electricity full protocol changed during execution")
        if file_hash(out/"resolved_config.json") != config_hash:
            raise ValueError("electricity resolved configuration changed during execution")
        if frozen_hash and file_hash(out/"frozen_predictions.json") != frozen_hash:
            raise ValueError("electricity fit-only predictions changed after freezing")
        for name, rows in tables.items():
            write_csv(out/f"{name}.csv",rows)
        write_json(out/"test_access.json", dict(events=test_access_events, protocol_sha256=cfg["protocol_sha256"],
            semantics="Conservative access record written immediately before each fresh-origin test score; retained if scoring or later saving fails"))
        write_json(out/"numerical_failures.json",dict(contract=response.FAILURE_CONTRACT,failures=failures))
        write_json(out/"network_manifest.json",dict(workflow_contract=CONTRACT,dataset="electricity",
            networks=networks,resolved_config_sha256=config_hash,frozen_predictions_sha256=frozen_hash,
            completed_training_updates=budget.completed,attempted_training_updates=budget.attempted,
            reserved_optimizer_updates=budget.used,device=str(device),torch_version=torch.__version__,
            source_hashes=hashes,scope=SCOPE))

    def finish(status):
        persist()
        floors=response.divergence_floors(tables["fit_responses"]+tables["validation_responses"],tables["sham_responses"],cfg)
        write_csv(out/"divergence_floors.csv",floors)
        small=["protocol.json", "test_access.json", "resolved_config.json","planned_budget.json","source_hashes.json","network_manifest.json",
               "numerical_failures.json","divergence_floors.csv",*[f"{name}.csv" for name in TABLES]]
        if frozen_hash:
            small.append("frozen_predictions.json")
        summary=dict(status=status,workflow_contract=CONTRACT,dataset="electricity",profile="full",
            run_role=cfg["run_role"],confirmatory=True,scope=SCOPE,
            protocol_sha256=cfg["protocol_sha256"],
            final_calendar_test_used=bool(test_access_events),
            n_planned_seed_pairs=cfg["evaluation_seeds"],n_planned_networks=len(networks),
            n_numerical_failures=len(failures),n_trials=len(tables["trials"]),n_timeline_rows=len(tables["timeline"]),
            optimizer_updates=budget.completed,attempted_optimizer_updates=budget.attempted,
            maximum_optimizer_updates=budget.maximum,wall_seconds=time.monotonic()-started,
            n_measurement_windows=(len(list((out/"measurements").glob("*_early.npz")))
                +len(list((out/"measurements").glob("*_late.npz")))
                +len(list((out/"responses").glob("*.npz")))
                +len(list((out/"commands").rglob("seed*_block*.npz")))),
            commands_exercised=bool(tables["timeline"]),
            device=str(device),torch_version=torch.__version__,
            resolved_config_sha256=config_hash,frozen_predictions_sha256=frozen_hash,source_hashes=hashes,
            prepared_data_sha256=cfg["data_identity"]["prepared_sha256"],
            prepared_manifest_sha256=cfg["data_identity"]["prepared_manifest_sha256"],
            artifact_sha256={name:file_hash(out/name) for name in small},
            verification_scope="Metadata and tabular artifacts hashed; raw arrays retained but not rehashed by this summary")
        write_json(out/"summary.json",summary)
        return summary

    persist()
    print(f"electricity {cfg['run_role']} device={device}; cap={budget.maximum} optimizer updates; test access follows frozen fit selection",flush=True)
    try:
        for network in networks:
            identity={k:network[k] for k in ("phase","control_index","control_value","replica","seed")}
            phase,index,eta,seed=[identity[k] for k in ("phase","control_index","control_value","seed")]
            if phase=="validation" and frozen is None:
                frozen=freeze_predictions(tables["fit_origins"],tables["fit_responses"],cfg)
                write_json(out/"frozen_predictions.json",frozen)
                frozen_hash=file_hash(out/"frozen_predictions.json")
                if not all(frozen["selection"].get(strategy) for strategy in ("fisher", "rsb")):
                    print("electricity full fit feasibility unresolved; final test untouched; no automatic refit", flush=True)
                    return finish("nomination_incomplete")
            selected=[s for s in ("fisher","rsb") if frozen and frozen["selection"].get(s) is not None
                      and frozen["selection"][s]["control_index"]==index]
            command_configs=[("primary",{**cfg,"command_budget":"primary"})]
            secondary=frozen["command_budgets"]["secondary"] if frozen else None
            if secondary:
                command_configs.append(("secondary",{**holding.budget_config(cfg,secondary["multiplier"]),"command_budget":"secondary"}))
            network["status"]="running"
            persist()
            print(f"electricity {phase} control={eta} replica={identity['replica']+1} updates={budget.completed}",flush=True)
            prefix=out/"measurements"/f"{phase}_c{index}_s{seed}"
            state,base,failure_id=None,None,None
            responses,sham,progress=[],[],dict(trials=[],timeline=[])
            try:
                state,base=origin(cfg,device,eta,seed,budget,prefix,phase=phase,frozen_hash=frozen_hash,
                                  before_test_score=mark_test_access)
                base.update(identity)
                if phase=="fit" or selected:
                    response.response_paths(state,base,index,cfg,budget,out/"responses",phase,progress=(responses,sham))
                for strategy in selected:
                    for name,command_cfg in command_configs:
                        response.commands(state,base,strategy,frozen["models"][str(index)],command_cfg,budget,
                                          out/"commands"/name,progress=progress)
                network["status"]="complete"
            except shared.TrainingNumericsError as error:
                failure_id=f"numerical_{len(failures)+1:04d}"
                failures.append(dict(identity,failure_id=failure_id,details=error.details,frozen_predictions_sha256=frozen_hash))
                network.update(status="numerical_failure",failure_id=failure_id)
                if base is None:
                    base={**identity,"valid":0,"failure_id":failure_id,"status":"numerical_failure",
                          "beta_hat":None,"task_score":None,"reach_task_score":None,"fitted_fisher_information":None}
                if progress.get("task_arrays"):
                    raw=np.stack(progress["task_arrays"])
                    save_arrays(progress["task_path"],targets=raw[:,0],predictions=raw[:,1])
                if phase=="fit" or selected:
                    for direction in [0,-1,1]+([response.SHAM_DIRECTION] if phase in cfg["sham_phases"] else []):
                        rows=sham if direction==response.SHAM_DIRECTION else responses
                        for duration in cfg["response_times"]:
                            if not any(r["direction"]==direction and r["elapsed_updates"]==duration for r in rows):
                                rows.append(dict(identity,direction=direction,elapsed_updates=duration,valid=0,beta_hat=None,
                                    origin_beta=base["beta_hat"],amplitude=None,failure_id=failure_id))
                for strategy in selected:
                    for name,command_cfg in command_configs:
                        for mode in holding.budget_modes(name):
                            matches=lambda row: row["strategy"]==strategy and row["controller_mode"]==mode and row.get("command_budget")==name
                            if not any(matches(row) for row in progress["trials"]):
                                observed=[row for row in progress["timeline"] if matches(row)]
                                progress["trials"].append(response.hold_trial(base,strategy,mode,observed,command_cfg,failure_id=failure_id))
                print(f"[numerical failure] {phase} control={eta} seed={seed}: {error}; no replacement",flush=True)
            tables[f"{phase}_origins"].append(base)
            tables[f"{phase}_responses"].extend(responses)
            tables["sham_responses"].extend(sham)
            tables["trials"].extend(progress["trials"])
            for row in progress["timeline"]:
                row["forecast_score_split"] = "test"
            tables["timeline"].extend(progress["timeline"])
            for strategy in selected:
                tables["baselines"].append(dict(base,strategy=strategy,nominal_task_score=base["task_score"],nominal_reach_task_score=base["reach_task_score"]))
            del state
            persist()
            if failure_id and phase=="fit":
                return finish("fit_incomplete")
    except BaseException:
        finish("failed")
        raise
    return finish("complete")
