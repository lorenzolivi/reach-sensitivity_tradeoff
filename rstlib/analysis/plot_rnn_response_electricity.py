"""Saved-data reports for the isolated electricity acquisition/holding smoke."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from rstlib.core.io_utils import write_csv, write_json
from rstlib.core import rnn_holding as holding
from rstlib.analysis.plotting import plt, save_png, DPI_COMPLEX

CONTRACT = "electricity_acquisition_hold_v1"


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


def read_archive(data_dir):
    root=Path(data_dir)
    cfg, summary, manifest=(_read(root/name) for name in
                            ("resolved_config.json","summary.json","network_manifest.json"))
    if any(row.get("workflow_contract")!=CONTRACT or row.get("dataset")!="electricity"
           for row in (cfg,summary,manifest)):
        raise ValueError("analysis requires the electricity acquisition/holding contract, not a renamed synthetic archive")
    if (cfg.get("used_data_partitions")!=["train","probe","development"]
            or cfg.get("forecast_horizons")!=[6,24]
            or cfg.get("forecast_horizon_is_theoretical_reach") is not False
            or cfg.get("synthetic_memory_probes") is not False):
        raise ValueError("electricity task/partition declaration differs")
    expected=summary.get("artifact_sha256",{})
    required={"resolved_config.json","source_hashes.json","network_manifest.json","trials.csv",
              "timeline.csv","fit_origins.csv","validation_origins.csv"}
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
    frozen=_read(root/"frozen_predictions.json") if summary.get("frozen_predictions_sha256") else None
    if frozen is not None and (summary["frozen_predictions_sha256"]!=_sha(root/"frozen_predictions.json")
            or manifest["frozen_predictions_sha256"]!=summary["frozen_predictions_sha256"]
            or frozen.get("workflow_contract")!=CONTRACT or frozen.get("frozen_before_validation") is not True):
        raise ValueError("electricity frozen fit-only predictions differ")
    actual={(r["phase"],r["control_index"],r["seed"]) for r in manifest["networks"]}
    planned={(phase,index,seed) for phase in ("fit","validation")
             for index in range(len(cfg["control_values"])) for seed in holding.campaign_seeds(cfg,phase)}
    if actual!=planned or len(actual)!=len(manifest["networks"]):
        raise ValueError("electricity archive does not retain every planned network")
    names=("fit_origins","validation_origins","trials","timeline")
    tables={name:_rows(root/f"{name}.csv") for name in names}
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


def plot(data_dir,output_dir=None,dpi=None):
    root=Path(data_dir)
    cfg,summary,manifest,frozen,tables=read_archive(root)
    out=Path(output_dir or root)
    out.mkdir(parents=True,exist_ok=True)
    secondary_planned=bool(frozen and frozen["command_budgets"].get("secondary"))
    arms,paired=summarize_trials(tables["trials"],cfg,secondary_planned=secondary_planned)
    report=dict(workflow_contract=CONTRACT,dataset="electricity",run_role=cfg["run_role"],
        status=summary["status"],confirmatory=False,source=str(root.resolve()),
        forecast_horizons_hours=[6,24],score_definition=cfg["task_design"]["score_estimator"],
        score_reference=cfg["task_design"]["reference_scope"],used_data_partitions=cfg["used_data_partitions"],
        final_calendar_test_used=False,fresh_networks_are_new_calendar_data=False,
        selection_status=frozen["selection"]["status"] if frozen else "fit_not_completed",
        nomination_available=bool(frozen and frozen["selection"].get("nomination_available")),
        planned_networks=len(manifest["networks"]),planned_fresh_seed_pairs=cfg["evaluation_seeds"],
        network_status_counts={status:sum(r["status"]==status for r in manifest["networks"])
                               for status in sorted({r["status"] for r in manifest["networks"]})},
        optimizer_updates=summary["optimizer_updates"],wall_seconds=summary["wall_seconds"],
        primary_arms=[r for r in arms if r["command_budget"]=="primary"],
        secondary_arms=[r for r in arms if r["command_budget"]=="secondary"],
        secondary_planned=secondary_planned,paired_joint_outcomes=paired,
        scope="Execution/development evidence only. Unknown/unselected cases remain in denominators; no final-test or confirmatory claim.",
        verification="Archived metadata/table hashes checked; raw arrays not rehashed")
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
                            alpha=.65,label=f"{'fit' if phase=='fit' else 'fresh seed'}: {label}")
    axes[0].set(xscale="log",xlabel="Actuator control",ylabel="Forecast skill (fixed training reference)",title="Electricity origin forecasts")
    axes[0].axhline(cfg["task_min_score"],color="#b91c1c",ls=":",lw=1,label="Provisional 6 h requirement")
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
    fig.suptitle(f"Electricity acquisition/maintenance — {cfg['run_role']} (development only)",fontsize=12)
    figure=save_png(fig,out/"exp2_electricity_acquisition_maintenance.png",dpi or DPI_COMPLEX)
    paths.append(figure)
    text=out/"electricity_report.md"
    text.write_text("# Electricity acquisition and maintenance\n\n"
        f"Run: **{cfg['run_role']}**; status: **{summary['status']}**.\n\n"
        f"Selection: `{report['selection_status']}`. {cfg['evaluation_seeds']} fresh-network seeds are planned per control. "
        "Missing nominations and measurements remain unknown in the displayed denominators.\n\n"
        "The primary task is 6-hour forecasting; 24-hour forecasting is secondary. Skill uses a fixed training-only "
        "reference MSE, not held-out R². Both heads train on electricity. Spectra use the probe partition; "
        "forecast scoring and fit-only calibration use development data. Fresh network seeds do not create a new "
        "calendar test. The final test partition is unused.\n\n"
        "Command time is optimizer updates. Forecast hours are not a measured memory horizon. Synthetic lag/kernel "
        "probes are absent. Selection thresholds and retention margins are provisional smoke settings; successful "
        "execution does not establish their adequacy or support a confirmatory claim.\n\n"
        "When a secondary budget was qualified using fit networks only, its on-arm outcomes are reported separately "
        "and paired with the same primary autonomous trajectory; that baseline is not an additional replicate.\n\n"
        f"Completed optimizer updates: {summary['optimizer_updates']}; wall time: {summary['wall_seconds']:.1f} s.\n")
    paths.append(text)
    provenance=out/"electricity_figure_sources.json"
    write_json(provenance,dict(source_directory=str(root.resolve()),workflow_contract=CONTRACT,
        input_sha256=summary["artifact_sha256"],output_sha256={p.name:_sha(p) for p in paths},
        analysis_source_sha256={"rstlib/analysis/plot_rnn_response_electricity.py":_sha(Path(__file__))},
        prepared_data_sha256=summary["prepared_data_sha256"],
        scope="Saved-data electricity analysis; no training or final-calendar-test evaluation"))
    return paths+[provenance]
