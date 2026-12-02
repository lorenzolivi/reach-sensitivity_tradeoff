"""Artifact-only final-calendar electricity Exp2 inference and PNG reports."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from rstlib.core.io_utils import write_csv, write_json
from rstlib.core import rnn_holding as holding
from rstlib.core.rnn_reach import acquisition_contrast, acquisition_missing_sensitivity
from rstlib.core.rnn_response import command_target
from rstlib.core.strategy_comparison import truncated_pareto_symmetric_kl
from rstlib.analysis.rnn_holding import binary_summary, sample_summary, replay_equal
from rstlib.analysis.plotting import plt, save_png, DPI_COMPLEX

CONTRACT = "electricity_acquisition_hold_full_v1"


def _read(path):
    return json.loads(Path(path).read_text())


def _rows(path):
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def _number(value):
    try:
        number=float(value)
        return number if np.isfinite(number) else None
    except (TypeError,ValueError):
        return None


def _event(value):
    if value is True or str(value).lower() in ("true","1","1.0"):
        return True
    if value is False or str(value).lower() in ("false","0","0.0"):
        return False
    return None


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _typed(row):
    def decode(value):
        if value == "":
            return None
        if value in ("True", "False"):
            return value == "True"
        try:
            return json.loads(value)
        except (ValueError, TypeError):
            # csv.writer uses lowercase nan/inf for non-finite floats. Keep
            # those numeric so the shared finite-value checks retain unknown
            # outcomes instead of receiving a truthy string or raising.
            try:
                return float(value)
            except (ValueError, TypeError):
                return value
    return {key: decode(value) for key,value in row.items()}


def _normalized_missing(value):
    if isinstance(value,dict):
        return {key:_normalized_missing(item) for key,item in value.items()}
    if isinstance(value,list):
        return [_normalized_missing(item) for item in value]
    if isinstance(value,np.generic):
        value=value.item()
    return None if isinstance(value,float) and not np.isfinite(value) else value


def audit_endpoints(root, cfg, summary, frozen, tables):
    """Replay fit decisions and primary endpoint definitions from saved tables."""
    if frozen is None:
        return
    from rstlib.experiments.rnn_response import freeze_predictions
    fit=[_typed(row) for row in tables["fit_origins"]]
    responses=[_typed(row) for row in _rows(root/"fit_responses.csv")]
    replayed=freeze_predictions(fit,responses,cfg)
    # Reconstruct the additional fields recorded by the v1 electricity protocol.
    replayed.update(
        workflow_contract=CONTRACT, dataset="electricity", calendar_partition="development",
        fresh_network_phase="fresh-seed final-test evaluation",
        scope=("Declared electricity acquisition/holding replication across network seeds, conditional on "
               "one fixed client panel and calendar. Fit selection uses development; fresh task scoring uses "
               "the final test calendar. No test-period training, adaptive protocol changes or automatic scientific verdict."),
        protocol_sha256=cfg["protocol_sha256"], frozen_before_test_access=True,
    )
    selection = replayed["selection"]
    for candidate in [*selection["candidates"], selection.get("fisher"), selection.get("rsb")]:
        if candidate:
            candidate["reach_scope"] = "1/beta nomination proxy only; no measured electricity memory horizon"
    if not replay_equal(_normalized_missing(replayed),_normalized_missing(frozen),cfg["epsilon_kl"]):
        raise ValueError("electricity frozen nominations or budgets do not replay from fit data")
    selected={strategy:frozen["selection"].get(strategy) for strategy in ("fisher","rsb")}
    budgets=["primary"]+(["secondary"] if frozen["command_budgets"].get("secondary") else [])
    expected={(budget,seed,strategy,mode) for budget in budgets
              for seed in holding.campaign_seeds(cfg,"validation")
              for strategy,point in selected.items() if point is not None
              for mode in holding.budget_modes(budget)}
    key=lambda row:(row["command_budget"],int(row["seed"]),row["strategy"],row["controller_mode"])
    trials=[_typed(row) for row in tables["trials"]]
    timeline=[_typed(row) for row in tables["timeline"]]
    found={key(row) for row in trials}
    if len(found)!=len(trials) or not found <= expected or (summary["status"]=="complete" and found!=expected):
        raise ValueError("electricity command trial denominator differs from frozen nominations")
    seen=set()
    for row in timeline:
        identity=key(row)+(row["block"],)
        if identity in seen or key(row) not in found:
            raise ValueError("duplicate or unplanned command observation")
        seen.add(identity)
        if row.get("observation_status") != holding.observation_state(row,row.get("target_beta"),cfg):
            raise ValueError("electricity observation classification differs from saved measurement")
    bases={(int(row["control_index"]),int(row["seed"])):_typed(row) for row in tables["validation_origins"]}
    for trial in trials:
        budget,seed,strategy,mode=key(trial)
        base=bases[(int(selected[strategy]["control_index"]),seed)]
        local=sorted((row for row in timeline if key(row)==key(trial)),key=lambda row:row["block"])
        if [row["block"] for row in local] != list(range(1,len(local)+1)):
            raise ValueError("electricity command observations are not a consecutive prefix")
        if not trial.get("failure_id") and len(local)!=cfg["blocks_per_phase"]+cfg["command_hold_blocks"]:
            raise ValueError("electricity incomplete trajectory lacks a recorded numerical failure")
        expected_target=command_target(base["beta_hat"],cfg) if holding.finite(base.get("beta_hat")) else None
        for row in local:
            if not replay_equal(row.get("target_beta"),expected_target,cfg["epsilon_kl"]):
                raise ValueError("electricity command target differs from its own origin")
            beta=row.get("beta_hat")
            expected_loss=(truncated_pareto_symmetric_kl(beta,expected_target,cfg["tau_min"],cfg["tau_max"])
                           if holding.finite(beta) and beta > 0 and expected_target else None)
            if not replay_equal({"symmetric_kl":row.get("symmetric_kl")},
                                {"symmetric_kl":expected_loss},cfg["epsilon_kl"]):
                raise ValueError("electricity command loss differs from its fitted beta and frozen target")
        expected_endpoint=holding.joint_endpoint(local,base,cfg)
        if any(trial.get(field)!=value for field,value in expected_endpoint.items()):
            raise ValueError("electricity saved endpoint differs from its command observations")


def read_archive(data_dir):
    root=Path(data_dir)
    cfg, summary, manifest=(_read(root/name) for name in
                            ("resolved_config.json","summary.json","network_manifest.json"))
    if any(row.get("workflow_contract")!=CONTRACT or row.get("dataset")!="electricity"
           for row in (cfg,summary,manifest)):
        raise ValueError("analysis requires the electricity acquisition/holding contract, not a renamed synthetic archive")
    if (cfg.get("used_data_partitions")!=["train","probe","development","test"]
            or cfg.get("forecast_horizons")!=[6,24]
            or cfg.get("forecast_horizon_is_theoretical_reach") is not False
            or cfg.get("synthetic_memory_probes") is not False):
        raise ValueError("electricity task/partition declaration differs")
    expected=summary.get("artifact_sha256",{})
    required={"protocol.json","test_access.json","resolved_config.json","source_hashes.json","network_manifest.json","trials.csv",
              "timeline.csv","fit_origins.csv","fit_responses.csv","validation_origins.csv"}
    if not required<=set(expected):
        raise ValueError("electricity archive lacks its tabular integrity manifest")
    for name,digest in expected.items():
        if Path(name).name!=name or _sha(root/name)!=digest:
            raise ValueError(f"electricity archived artifact checksum differs: {name}")
    if (summary["resolved_config_sha256"]!=_sha(root/"resolved_config.json")
            or manifest["resolved_config_sha256"]!=summary["resolved_config_sha256"]
            or _read(root/"source_hashes.json")!=summary["source_hashes"]
            or manifest["source_hashes"]!=summary["source_hashes"]
            or summary["prepared_data_sha256"]!=cfg["data_identity"]["prepared_sha256"]
            or summary["prepared_manifest_sha256"]!=cfg["data_identity"]["prepared_manifest_sha256"]):
        raise ValueError("electricity provenance identity differs")
    protocol=_read(root/"protocol.json")
    if (cfg.get("profile") != "full" or summary.get("profile") != "full"
            or protocol.get("workflow_contract") != CONTRACT
            or _sha(root/"protocol.json") != cfg.get("protocol_sha256")
            or summary.get("protocol_sha256") != cfg.get("protocol_sha256")
            or cfg.get("feasibility_rule") != protocol.get("feasibility_rule")
            or cfg.get("primary_inference") != protocol.get("primary_inference")):
        raise ValueError("electricity full protocol identity differs")
    if (any(cfg.get(key) != value for key,value in protocol["settings"].items())
            or any(cfg["data_identity"].get(key) != value for key,value in protocol["data_identity"].items())):
        raise ValueError("electricity resolved settings or data differ from the declared full protocol")
    frozen=_read(root/"frozen_predictions.json") if summary.get("frozen_predictions_sha256") else None
    if frozen is not None and (summary["frozen_predictions_sha256"]!=_sha(root/"frozen_predictions.json")
            or manifest["frozen_predictions_sha256"]!=summary["frozen_predictions_sha256"]
            or frozen.get("workflow_contract")!=CONTRACT or frozen.get("frozen_before_validation") is not True
            or frozen.get("frozen_before_test_access") is not True
            or frozen.get("protocol_sha256") != cfg["protocol_sha256"]):
        raise ValueError("electricity frozen fit-only predictions differ")
    actual={(r["phase"],r["control_index"],r["seed"]) for r in manifest["networks"]}
    planned={(phase,index,seed) for phase in ("fit","validation")
             for index in range(len(cfg["control_values"])) for seed in holding.campaign_seeds(cfg,phase)}
    if actual!=planned or len(actual)!=len(manifest["networks"]):
        raise ValueError("electricity archive does not retain every planned network")
    names=("fit_origins","validation_origins","trials","timeline")
    tables={name:_rows(root/f"{name}.csv") for name in names}
    for phase, split in (("fit", "development"), ("validation", "test")):
        if any(r.get("forecast_score_split") != split and not
               (r.get("status")=="numerical_failure" and not r.get("forecast_score_split") and not r.get("task_score"))
               for r in tables[f"{phase}_origins"]):
            raise ValueError("electricity full origin uses the wrong calendar")
    access=_read(root/"test_access.json")
    if access.get("protocol_sha256") != cfg["protocol_sha256"] or bool(access["events"]) != summary["final_calendar_test_used"]:
        raise ValueError("electricity final-calendar access record differs")
    if any(e.get("frozen_predictions_sha256") != summary["frozen_predictions_sha256"]
           or e.get("seed") not in holding.campaign_seeds(cfg,"validation") for e in access["events"]):
        raise ValueError("final-calendar access lacks frozen predictions or planned seeds")
    if summary["status"] == "nomination_incomplete" and (access["events"] or tables["validation_origins"]
            or any(r["status"] != "not_started" for r in manifest["networks"] if r["phase"] == "validation")):
        raise ValueError("unresolved fit nominations must stop before fresh evaluation")
    if (tables["validation_origins"] or tables["trials"]) and frozen is None:
        raise ValueError("fresh evaluation lacks frozen development predictions")
    if any(r.get("forecast_score_split") != "test" for r in tables["timeline"]):
        raise ValueError("electricity full commands must score the test calendar")
    audit_endpoints(root,cfg,summary,frozen,tables)
    return cfg,summary,manifest,frozen,tables


def summarize_trials(trials,cfg,*,secondary_planned=False):
    """Every planned fresh seed stays in the denominator, even without a nomination."""
    seeds=holding.campaign_seeds(cfg,"validation")
    by={}
    for row in trials:
        key=(row["strategy"],row["controller_mode"],row.get("command_budget","primary"),int(row["seed"]))
        if (key in by or key[0] not in ("fisher","rsb") or key[1] not in ("off","on") or key[3] not in seeds
                or key[2] not in ("primary","secondary")
                or (key[2]=="secondary" and (not secondary_planned or key[1]!="on"))):
            raise ValueError("duplicate or unplanned electricity trial")
        by[key]=row
    arms=[]
    for strategy in ("fisher","rsb"):
        for budget,mode in [("primary","off"),("primary","on")]+([("secondary","on")] if secondary_planned else []):
            observed=[by.get((strategy,mode,budget,seed),{}) for seed in seeds]
            for endpoint in ("acquisition_event","hold_success","hold_task_success","joint_success"):
                values=[_event(row.get(endpoint)) for row in observed]
                yes=sum(value is True for value in values)
                unknown=sum(value is None for value in values)
                arms.append(dict(strategy=strategy,controller_mode=mode,command_budget=budget,endpoint=endpoint,
                    n_planned=len(seeds),n_success=yes,n_failure=len(seeds)-yes-unknown,n_unknown=unknown,
                    success_fraction_lower=yes/len(seeds),success_fraction_upper=(yes+unknown)/len(seeds)))
    paired=[]
    for strategy in ("fisher","rsb"):
        for budget in ["primary"]+(["secondary"] if secondary_planned else []):
            for seed in seeds:
                off=_event(by.get((strategy,"off","primary",seed),{}).get("joint_success"))
                on=_event(by.get((strategy,"on",budget,seed),{}).get("joint_success"))
                paired.append(dict(strategy=strategy,seed=seed,command_budget=budget,off=off,on=on,
                    baseline="same primary autonomous trajectory",
                    on_minus_off=int(on)-int(off) if on is not None and off is not None else None))
    return arms,paired


def primary_inference(trials, cfg):
    """One predeclared paired binary comparison; all absent outcomes stay unknown."""
    seeds = holding.campaign_seeds(cfg, "validation")
    by = {}
    for row in trials:
        if row.get("command_budget") != "primary" or row.get("controller_mode") != "on":
            continue
        key = (int(row["seed"]), row["strategy"])
        if key in by or key[0] not in seeds or key[1] not in ("rsb", "fisher"):
            raise ValueError("duplicate or unplanned primary electricity endpoint")
        by[key] = _event(row.get("joint_success"))
    pairs = [dict(seed=seed, rsb_event=by.get((seed,"rsb")),
                  fisher_event=by.get((seed,"fisher")), rsb_time=1, fisher_time=1) for seed in seeds]
    result = acquisition_contrast(pairs)
    for key in ("rsb_faster", "fisher_faster", "time_exact_two_sided_p"):
        result.pop(key, None)
    alpha = cfg["primary_inference"]["alpha"]
    sensitivity = acquisition_missing_sensitivity(pairs, alpha)
    differences = [int(p["rsb_event"])-int(p["fisher_event"])
                   if p["rsb_event"] is not None and p["fisher_event"] is not None else None for p in pairs]
    required = cfg["primary_inference"]["minimum_resolved_pairs"]
    result.update(pairs=pairs, contrast="RSB-on minus Fisher-on joint success; primary budget",
        difference=sample_summary(differences,cfg,salt=41003),
        difference_interval_scope="Seed-paired percentile bootstrap on resolved pairs only; selection/missingness uncertainty is not repaired by this interval",
        rsb_arm=binary_summary([p["rsb_event"] for p in pairs],cfg),
        fisher_arm=binary_summary([p["fisher_event"] for p in pairs],cfg),
        missing_outcome_sensitivity=sensitivity, required_resolved=required,
        resolution_requirement_met=result["n_resolved"] >= required,
        declared_criterion_met=result["n_resolved"] >= required and sensitivity["supported_for_every_assignment"],
        alpha=alpha, multiplicity="One declared primary test; other comparisons are supporting",
        scope="Network-seed inference conditional on one fixed calendar and client panel; criterion audit is not an automatic scientific verdict")
    return result


def plot(data_dir,output_dir=None,dpi=None):
    root=Path(data_dir)
    cfg,summary,manifest,frozen,tables=read_archive(root)
    out=Path(output_dir or root)
    out.mkdir(parents=True,exist_ok=True)
    secondary_planned=bool(frozen and frozen["command_budgets"].get("secondary"))
    arms,paired=summarize_trials(tables["trials"],cfg,secondary_planned=secondary_planned)
    report=dict(workflow_contract=CONTRACT,dataset="electricity",run_role=cfg["run_role"],
        status=summary["status"],confirmatory=True,source=str(root.resolve()),
        forecast_horizons_hours=[6,24],score_definition=cfg["task_design"]["score_estimator"],
        score_reference=cfg["task_design"]["reference_scope"],planned_data_partitions=cfg["used_data_partitions"],
        used_data_partitions=[p for p in cfg["used_data_partitions"] if p != "test" or summary["final_calendar_test_used"]],
        final_calendar_test_used=summary["final_calendar_test_used"],
        independent_calendar_replicates=False,primary_inference=primary_inference(tables["trials"],cfg),
        selection_status=frozen["selection"]["status"] if frozen else "fit_not_completed",
        nomination_available=bool(frozen and frozen["selection"].get("nomination_available")),
        planned_networks=len(manifest["networks"]),planned_fresh_seed_pairs=cfg["evaluation_seeds"],
        network_status_counts={status:sum(r["status"]==status for r in manifest["networks"])
                               for status in sorted({r["status"] for r in manifest["networks"]})},
        optimizer_updates=summary["optimizer_updates"],wall_seconds=summary["wall_seconds"],
        primary_arms=[r for r in arms if r["command_budget"]=="primary"],
        secondary_arms=[r for r in arms if r["command_budget"]=="secondary"],
        secondary_planned=secondary_planned,paired_joint_outcomes=paired,
        scope="Declared final-calendar replication across network seeds. Inference is conditional on one fixed client panel and calendar; unknown cases stay in denominators. No automatic scientific verdict.",
        verification="Archived metadata/table hashes checked; raw arrays not rehashed")
    for arm in arms:
        arm["confidence_interval"] = binary_summary(
            [True]*arm["n_success"]+[False]*arm["n_failure"]+[None]*arm["n_unknown"],cfg)["confidence_interval"]
    paths=[out/"electricity_analysis_summary.json",out/"electricity_primary_outcomes.csv",out/"electricity_paired_outcomes.csv"]
    write_json(paths[0],report)
    write_csv(paths[1],report["primary_arms"])
    write_csv(paths[2],paired)
    if secondary_planned:
        paths.append(out/"electricity_secondary_outcomes.csv")
        write_csv(paths[-1],report["secondary_arms"])
    fig,axes=plt.subplots(1,3,figsize=(14,4.2),layout="constrained")
    colors={"fit":"#6b7280","validation":"#2563eb"}
    for phase in ("fit","validation"):
        rows=tables[f"{phase}_origins"]
        for field,marker,label in (("task_score","o","6 h"),("reach_task_score","^","24 h")):
            available=[r for r in rows if _number(r.get(field)) is not None]
            axes[0].scatter([float(r["control_value"]) for r in available],
                            [float(r[field]) for r in available],color=colors[phase],marker=marker,s=22,
                            alpha=.65,label=f"{'fit, development' if phase=='fit' else 'fresh seed, test'}: {label}")
    axes[0].set(xscale="log",xlabel="Actuator control",ylabel="Forecast skill (fixed training reference)",title="Electricity origin forecasts")
    axes[0].axhline(cfg["task_min_score"],color="#b91c1c",ls=":",lw=1,label="Declared 6 h requirement")
    axes[0].legend(fontsize=7)
    joint=[r for r in arms if r["endpoint"]=="joint_success" and r["command_budget"]=="primary"]
    for i,row in enumerate(joint):
        lower,upper=row["success_fraction_lower"],row["success_fraction_upper"]
        axes[1].plot([i,i],[lower,upper],color="#94a3b8",lw=8)
        axes[1].scatter(i,lower,color="#2563eb",s=28,zorder=3)
    axes[1].set(xticks=range(4),xticklabels=[f"{r['strategy']}\n{r['controller_mode']}" for r in joint],
                ylim=(-.05,1.08),ylabel="Success fraction / unknown envelope",title="Acquire + hold + retain 6 h skill")
    timeline=[r for r in tables["timeline"] if r.get("command_budget")=="primary"]
    any_trace=False
    for strategy,color in (("fisher","#d97706"),("rsb","#2563eb")):
        for mode,style in (("off","--"),("on","-")):
            xs,ys=[],[]
            for block in range(1,cfg["blocks_per_phase"]+cfg["command_hold_blocks"]+1):
                # One value per seed per block; summarize trajectories without treating blocks as replicas.
                group=[r for r in timeline if r["strategy"]==strategy and r["controller_mode"]==mode and int(r["block"])==block]
                vals=[_number(r.get("short_score")) for r in group]
                vals=[v for v in vals if v is not None]
                if vals:
                    xs.append(block*cfg["command_block_steps"]);ys.append(float(np.median(vals)))
            if xs:
                axes[2].plot(xs,ys,style,color=color,label=f"{strategy}: {mode}")
                any_trace=True
    axes[2].set(xlabel="Optimizer updates after command",ylabel="Median 6 h forecast skill",title="Paired command trajectories")
    axes[2].axvline(cfg["blocks_per_phase"]*cfg["command_block_steps"],color="#6b7280",ls=":",lw=1)
    if any_trace:
        axes[2].legend(fontsize=8)
    else:
        axes[2].text(.5,.5,"No command trajectories available\nSelection unresolved or run incomplete",ha="center",va="center",transform=axes[2].transAxes)
    phase_title="final-calendar replication" if summary["final_calendar_test_used"] else "fit feasibility; final test unused"
    fig.suptitle(f"Electricity acquisition/maintenance — {phase_title}",fontsize=12)
    figure=save_png(fig,out/"exp2_electricity_acquisition_maintenance.png",dpi or DPI_COMPLEX)
    paths.append(figure)
    text=out/"electricity_report.md"
    text.write_text("# Electricity acquisition and maintenance\n\n"
        f"Run: **{cfg['run_role']}**; status: **{summary['status']}**.\n\n"
        f"Final calendar test accessed: **{summary['final_calendar_test_used']}**. "
        + ("Fresh validation was not run because one or both fit-only nominations were unresolved. "
           "All planned fresh outcomes remain unknown; no automatic retry or substitution is allowed.\n\n"
           if summary["status"] == "nomination_incomplete" else "\n\n") +
        f"Selection: `{report['selection_status']}`. {cfg['evaluation_seeds']} fresh-network seeds are planned per control. "
        "Missing nominations and measurements remain unknown in the displayed denominators.\n\n"
        "The primary task is 6-hour forecasting; 24-hour forecasting is secondary. Skill uses a fixed training-only "
        "reference MSE, not held-out R². Both heads train only on the training partition. Spectra use probe data; "
        "fit-only selection uses development, and fresh-network task scores use the untouched final calendar after "
        "nominations and command budgets were frozen. The test calendar does not update weights or select protocols.\n\n"
        "The sole primary contrast is RSB-on minus Fisher-on joint acquisition, holding and 6-hour task retention, "
        f"at the primary budget. Its exact paired test and every-assignment missingness sensitivity retain all {cfg['evaluation_seeds']} "
        f"planned seed pairs; at least {cfg['primary_inference']['minimum_resolved_pairs']} must resolve. Seed-paired bootstrap intervals describe the resolved subset. "
        "The sample size does not guarantee power. Inference is conditional on one fixed calendar and client panel; "
        "windows, time blocks and heads are not additional independent replications.\n\n"
        "Controller-on/off comparisons, 24-hour performance and fit-selected secondary budgets are supporting "
        "analyses. Command time is optimizer updates; forecast hours are not a measured memory horizon. "
        "No nomination or favorable conclusion is forced when measurements are unresolved.\n\n"
        f"Completed optimizer updates: {summary['optimizer_updates']}; wall time: {summary['wall_seconds']:.1f} s.\n")
    paths.append(text)
    provenance=out/"electricity_figure_sources.json"
    write_json(provenance,dict(source_directory=str(root.resolve()),workflow_contract=CONTRACT,
        input_sha256=summary["artifact_sha256"],output_sha256={p.name:_sha(p) for p in paths},
        analysis_source_sha256={"rstlib/analysis/plot_rnn_response_electricity_full.py":_sha(Path(__file__))},
        prepared_data_sha256=summary["prepared_data_sha256"],
        scope="Saved-data electricity full analysis; no training or additional test-calendar evaluation"))
    return paths+[provenance]
