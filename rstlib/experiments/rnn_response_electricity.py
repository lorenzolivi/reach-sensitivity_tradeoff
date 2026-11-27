"""Offline electricity acquisition/holding smoke; isolated from frozen campaigns.

The model, paired perturbations and command law reuse unchanged primitives.
All task training uses the training partition, spectra use the probe partition,
and task scoring uses development data. The fresh-network phase is not a held-out
calendar test. Synthetic lag/kernel probes are deliberately absent.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

from rstlib.core import rnn_holding as holding
from rstlib.core.io_utils import save_arrays, write_csv, write_json
from rstlib.core.real_data import SPLITS, load_dataset, split_bounds
from rstlib.experiments import rnn_command as shared
from rstlib.experiments import rnn_response as response
from rstlib.profiles import ELECTRICITY_TASK, load_profile

CONTRACT = "electricity_acquisition_hold_v1"
SCOPE = ("Offline electricity smoke/development measurements; fresh network seeds share the "
         "development calendar partition. Final calendar test unused; no confirmatory claim.")
TABLES = ("fit_origins", "fit_responses", "validation_origins", "validation_responses",
          "sham_responses", "trials", "timeline", "baselines")


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_hashes():
    root = Path(__file__).resolve().parents[2]
    paths = set(response.source_hashes()) | {
        "rstlib/experiments/rnn_response_electricity.py",
        "rstlib/analysis/plot_rnn_response_electricity.py", "rstlib/core/real_data.py",
        "rstlib/core/io_utils.py",
    }
    return {name: file_hash(root / name) for name in sorted(paths)}


def resolved_config(config):
    """Validate the real task before any output directory or network exists."""
    profile = config.get("profile", {})
    profile = profile.get("name") if isinstance(profile, dict) else profile
    if profile != "smoke":
        raise ValueError("electricity acquisition/maintenance currently supports smoke only; full protocol needs development review")
    requested = copy.deepcopy(config)
    raw = requested["rnn_arm"]
    if raw.get("dataset") != "electricity":
        raise ValueError("electricity adapter requires an explicit electricity dataset")
    for key, value in ELECTRICITY_TASK.items():
        raw.setdefault(key, copy.deepcopy(value))
    if raw["seed"] == load_profile("smoke")["rnn_arm"]["seed"]:
        raise ValueError("electricity requires its distinct seed identity; apply_dataset before explicit overrides")
    # A second preflight in the same process must not trust cached old bytes.
    load_dataset.cache_clear()
    manifest_path=Path(raw["data_path"]).resolve().with_suffix(".json")
    manifest=json.loads(manifest_path.read_text())
    if (manifest.get("dataset")!="electricity" or manifest.get("splits")!={key:list(value) for key,value in SPLITS.items()}):
        raise ValueError("prepared electricity manifest has the wrong dataset or chronological partitions")
    preflight = raw.get("electricity_preflight", False)
    if not isinstance(preflight, bool):
        raise ValueError("electricity_preflight must be boolean")
    if preflight:
        # A separate bounded execution protocol, never a smaller scientific bank.
        raw.update(train_steps=2, frozen_settle_steps=2,
            control_values=[.003, .027, .081], selection_seeds=2, response_evaluation_seeds=3,
            evaluation_seeds=3, calibration_seeds=2, minimum_evaluation_seeds=3,
            measurement_steps=4, measurement_snapshots=4,
            response_times=[4, 8, 12, 16],
            command_block_steps=4, blocks_per_phase=2, command_hold_blocks=1,
            prediction_margin_blocks=1, energy_budget=3*.08**2)
    if raw.get("forecast_horizons") not in ([6, 24], "6,24") or raw.get("forecast_context_hours") != 168:
        raise ValueError("this declared electricity smoke uses 6/24-hour forecasts and 168-hour context")
    if raw.get("real_evaluation_split") not in ("test", "development"):
        raise ValueError("offline electricity smoke does not support another evaluation calendar")
    # No rolling reveal or test-period adaptation is part of this protocol.
    raw["real_evaluation_split"] = "development"
    cfg = shared.resolved_config(requested)
    cfg["data_path"] = str(Path(cfg["data_path"]).resolve())
    values, valid, timestamps, _ = load_dataset(cfg["data_path"])
    if (values.ndim != 2 or values.shape[1] < 1 or valid.shape != values.shape
            or valid.dtype != np.bool_ or not np.isfinite(values[valid]).all()
            or timestamps.shape != (len(values),) or not np.isfinite(timestamps).all()
            or np.any(np.diff(timestamps) != 60)):
        raise ValueError("invalid prepared electricity shape or chronological timestamps")
    cfg["data_identity"]["prepared_manifest_sha256"]=file_hash(manifest_path)
    for split in ("train", "probe", "development"):
        lo, hi = split_bounds(cfg, split)
        needed = cfg["forecast_context_hours"] + cfg["probe_scored_steps"] + max(cfg["forecast_horizons"])
        if hi-lo < needed:
            raise ValueError(f"electricity {split} partition cannot support the declared measurement window")
    for key in ("response_times", "secondary_budget_multipliers", "sham_phases"):
        if isinstance(cfg[key], str):
            cast = str if key == "sham_phases" else float
            cfg[key] = [cast(x) for x in cfg[key].split(",") if x]
    times = cfg["response_times"]
    if (len(times) < 4 or any(not np.isfinite(t) or int(t) != t or t < 1 for t in times)
            or any(b-a < cfg["measurement_steps"] for a,b in zip([0, *times], times))):
        raise ValueError("response times must contain four increasing complete measurement windows")
    cfg["response_times"] = list(map(int, times))
    for key in ("command_block_steps", "command_hold_blocks", "network_seed_stride",
                "prediction_margin_blocks", "response_evaluation_seeds"):
        if not np.isfinite(cfg[key]) or int(cfg[key]) != cfg[key] or cfg[key] < 1:
            raise ValueError(f"invalid electricity {key}")
    if (cfg["command_block_steps"] < cfg["measurement_steps"]
            or times[-1] < cfg["blocks_per_phase"]*cfg["command_block_steps"]
            or cfg["prediction_margin_blocks"] >= cfg["blocks_per_phase"]
            or not 0 < cfg["validation_probe_scale"] <= 1
            or any(p not in ("fit", "validation") for p in cfg["sham_phases"])
            or cfg["response_aggregation"] != "median"
            or not 0 < cfg["sham_kick_log_step"] < cfg["probe_log_step"]):
        raise ValueError("invalid electricity response/holding schedule")
    if (not cfg["secondary_budget_multipliers"]
            or any(not np.isfinite(v) or v <= 1 for v in cfg["secondary_budget_multipliers"])
            or any(a >= b for a,b in zip(cfg["secondary_budget_multipliers"],cfg["secondary_budget_multipliers"][1:]))):
        raise ValueError("secondary budget multipliers must be ordered above one")
    for eta in cfg["control_values"]:
        if not cfg["eta_min"] < eta*math.exp(-cfg["probe_log_step"]) < eta*math.exp(cfg["probe_log_step"]) < cfg["eta_max"]:
            raise ValueError("response probes leave the declared actuator domain")
    cfg.update(profile="smoke", electricity_preflight=preflight,
        workflow_contract=CONTRACT, numerical_failure_contract=response.FAILURE_CONTRACT,
        adaptive_readouts=True, evaluation_seeds=cfg["response_evaluation_seeds"],
        readout_contract="joint_adamw_train_reference_normalized_6h_24h_forecasts",
        controller_contract="common_log_error_P_negative_route_sign",
        command_primary_contract=holding.HOLD_CONTRACT,
        command_schedule="fixed_deadline_then_fixed_hold_no_return",
        measurement_validity_contract="numerical_fitted_section_with_reported_family_adequacy",
        response_requirements=[], confirmatory=False,
        selection_scope="fit-network development forecasts and finite-time response proxies",
        scientific_interpretation="offline_joint_review", scope=SCOPE,
        phase_meanings={"fit":"fit-network development calibration",
                        "validation":"fresh-seed development check; same development calendar"},
        used_data_partitions=["train", "probe", "development"], unused_data_partitions=["pilot", "test"],
        synthetic_memory_probes=False, forecast_horizon_is_theoretical_reach=False,
        task_score_fields={"task_score":"6-hour forecast skill", "reach_task_score":"24-hour forecast skill",
                           "short_score":"6-hour forecast skill", "long_score":"24-hour forecast skill"},
        thresholds_scope="Provisional execution-check settings; synthetic numerical defaults are not electricity calibration",
        run_role="electricity_preflight" if preflight else "electricity_smoke")
    cfg["task_design"].update(controller_clock="optimizer_updates", primary_horizon_hours=6,
        secondary_horizon_hours=24, score_partition="development", primary_task="6-hour forecasting",
        probe_context_hours=cfg["forecast_context_hours"]-1+cfg["probe_scored_steps"],
        probe_scored_hours=cfg["probe_scored_steps"])
    holding.offline_review(cfg)
    if cfg["evaluation_seeds"] < cfg["minimum_evaluation_seeds"]:
        raise ValueError("insufficient fresh-network seeds for the declared smoke")
    baseline = cfg["train_steps"]+cfg["frozen_settle_steps"]+2*cfg["measurement_steps"]
    span = baseline+max(times[-1], (cfg["blocks_per_phase"]+cfg["command_hold_blocks"])*cfg["command_block_steps"])
    seeds = sorted(holding.campaign_seeds(cfg,"fit")+holding.campaign_seeds(cfg,"validation"))
    if any(b-a <= span for a,b in zip(seeds,seeds[1:])) or seeds[-1]+span+100000000 >= 2**31:
        raise ValueError("electricity network/minibatch seed intervals overlap or overflow")
    n, fit, fresh = len(cfg["control_values"]), cfg["selection_seeds"], cfg["evaluation_seeds"]
    counts = dict(response_training=n*fit*(baseline+(3+("fit" in cfg["sham_phases"]))*times[-1]),
        fresh_origins=n*fresh*baseline,
        fresh_passive=2*fresh*(3+("validation" in cfg["sham_phases"]))*times[-1],
        commands=6*fresh*(cfg["blocks_per_phase"]+cfg["command_hold_blocks"])*cfg["command_block_steps"])
    cfg["budget"] = dict(by_stage=counts, maximum_optimizer_updates=sum(counts.values()),
        forward_only_scoring_and_spectra_not_in_update_count=True, no_automatic_retries=True)
    return cfg


def freeze_predictions(bases, responses, cfg):
    """Reuse the same selection/response law without synthetic horizon requests."""
    frozen = response.freeze_predictions(bases, responses, cfg)
    frozen.update(workflow_contract=CONTRACT, dataset="electricity", calendar_partition="development",
        fresh_network_phase="development check, not final calendar-test validation", scope=SCOPE)
    for row in frozen["selection"]["candidates"]:
        row["reach_scope"] = "1/beta nomination proxy only; no measured electricity memory horizon"
    for name in ("fisher", "rsb"):
        if frozen["selection"].get(name):
            frozen["selection"][name]["reach_scope"] = "1/beta nomination proxy only; no measured electricity memory horizon"
    return frozen


def run(config, output_dir):
    cfg = resolved_config(config)
    out = Path(output_dir)
    if out.exists() and any(p.name != "run_metadata.json" for p in out.iterdir()):
        raise ValueError("electricity smoke requires empty output; no overwrite or implicit resume")
    out.mkdir(parents=True, exist_ok=True)
    torch = shared._torch()
    torch.set_num_threads(cfg["num_threads"])
    device, budget = shared._select_device(cfg["device"]), shared.Budget(cfg)
    started = time.monotonic()
    write_json(out/"resolved_config.json",cfg)
    write_json(out/"planned_budget.json",cfg["budget"])
    hashes = source_hashes()
    write_json(out/"source_hashes.json",hashes)
    config_hash = file_hash(out/"resolved_config.json")
    tables = {name:[] for name in TABLES}
    networks = [dict(phase=phase,control_index=i,control_value=eta,replica=r,seed=seed,status="not_started")
        for phase in ("fit","validation") for i,eta in enumerate(cfg["control_values"])
        for r,seed in enumerate(holding.campaign_seeds(cfg,phase))]
    failures, frozen, frozen_hash = [], None, None

    def persist():
        if file_hash(out/"resolved_config.json") != config_hash:
            raise ValueError("electricity resolved configuration changed during execution")
        if frozen_hash and file_hash(out/"frozen_predictions.json") != frozen_hash:
            raise ValueError("electricity fit-only predictions changed after freezing")
        for name, rows in tables.items():
            write_csv(out/f"{name}.csv",rows)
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
        small=["resolved_config.json","planned_budget.json","source_hashes.json","network_manifest.json",
               "numerical_failures.json","divergence_floors.csv",*[f"{name}.csv" for name in TABLES]]
        if frozen_hash:
            small.append("frozen_predictions.json")
        summary=dict(status=status,workflow_contract=CONTRACT,dataset="electricity",profile="smoke",
            run_role=cfg["run_role"],confirmatory=False,scope=SCOPE,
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
    print(f"electricity {cfg['run_role']} device={device}; cap={budget.maximum} optimizer updates; final test unused",flush=True)
    try:
        for network in networks:
            identity={k:network[k] for k in ("phase","control_index","control_value","replica","seed")}
            phase,index,eta,seed=[identity[k] for k in ("phase","control_index","control_value","seed")]
            if phase=="validation" and frozen is None:
                frozen=freeze_predictions(tables["fit_origins"],tables["fit_responses"],cfg)
                write_json(out/"frozen_predictions.json",frozen)
                frozen_hash=file_hash(out/"frozen_predictions.json")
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
                state,base=response.origin(cfg,device,eta,seed,budget,prefix)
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
