"""Fit-only electricity response measurements from saved learning-curve states.

The training age and response grid are declared before launching. This stage
keeps every control and fit seed, preserves eligibility thresholds, and never
runs fresh-network command comparisons or accesses the final calendar test.
"""
from __future__ import annotations

import argparse
import copy
import csv
import gzip
import json
from pathlib import Path
import time

import numpy as np

from diagnostics import electricity_calibration as learning
from rstlib.core.io_utils import write_csv, write_json
from rstlib.experiments import rnn_command as shared
from rstlib.experiments import rnn_response as response
from rstlib.experiments import rnn_response_electricity as electricity

CONTRACT = "electricity_fit_response_development_v1"
SCOPE = ("Fit-network development response calibration using saved learning-curve states. "
         "All declared controls/seeds retained, eligibility thresholds unchanged. "
         "No fresh-network command comparison and no final calendar-test data.")


def source_hashes():
    root = Path(__file__).resolve().parents[1]
    return {**learning.source_hashes(), str(Path(__file__).resolve().relative_to(root)):
            electricity.file_hash(Path(__file__))}


def validate_times(times, measurement_steps):
    if (len(times) < 4 or any(not np.isfinite(x) or int(x) != x or x < 1 for x in times)
            or any(b-a < measurement_steps for a,b in zip([0,*times],times))):
        raise ValueError("response grid needs four increasing complete measurement windows")
    return list(map(int, times))


def prepare(source, training_updates, response_times=None):
    source = Path(source).resolve()
    parent = json.loads((source/"resolved_config.json").read_text())
    summary = json.loads((source/"summary.json").read_text())
    ledger = json.loads((source/"source_hashes.json").read_text())
    if (parent.get("diagnostic_contract") != learning.CONTRACT or summary.get("diagnostic_contract") != learning.CONTRACT
            or summary.get("status") != "complete" or summary.get("n_numerical_failures") != 0):
        raise ValueError("requires a completed, failure-free electricity learning-curve archive")
    if electricity.file_hash(source/"resolved_config.json") != summary["configuration_sha256"]:
        raise ValueError("parent configuration checksum mismatch")
    if ledger != summary["source_hashes"]:
        raise ValueError("parent source ledger mismatch")
    root = Path(__file__).resolve().parents[1]
    if any(electricity.file_hash(root/name) != digest for name,digest in ledger.items()):
        raise ValueError("parent source identity no longer matches this checkout")
    if training_updates not in parent["training_checkpoints"]:
        raise ValueError("training age must name a declared saved checkpoint")
    if (parent.get("dataset") != "electricity" or parent.get("real_train_split") != "train"
            or parent.get("real_probe_split") != "probe" or parent.get("real_score_split") != "development"
            or summary.get("final_test_used") is not False):
        raise ValueError("parent does not preserve development-only electricity partitions")
    data_path = Path(parent["data_path"])
    if (electricity.file_hash(data_path) != parent["data_identity"]["prepared_sha256"]
            or electricity.file_hash(data_path.with_suffix(".json")) != parent["data_identity"]["prepared_manifest_sha256"]
            or summary["prepared_data_sha256"] != parent["data_identity"]["prepared_sha256"]):
        raise ValueError("prepared electricity data identity changed")
    with (source/"learning_curves.csv").open() as stream:
        raw_rows = list(csv.DictReader(stream))
    expected = [(index,seed) for index in range(len(parent["control_values"]))
                for seed in parent["independent_network_seeds"]]
    selected = [row for row in raw_rows if int(row["training_updates"]) == training_updates]
    if sorted((int(row["control_index"]),int(row["seed"])) for row in selected) != sorted(expected):
        raise ValueError("parent checkpoint must contain each planned control/seed exactly once")
    cfg = copy.deepcopy(parent)
    cfg["response_times"] = validate_times(response_times or cfg["response_times"], cfg["measurement_steps"])
    if cfg["response_times"][-1] < cfg["blocks_per_phase"]*cfg["command_block_steps"]:
        raise ValueError("response grid does not cover the configured command prediction horizon")
    span = training_updates+2*cfg["measurement_steps"]+cfg["response_times"][-1]
    seeds = sorted(cfg["independent_network_seeds"])
    if any(b-a <= span for a,b in zip(seeds,seeds[1:])):
        raise ValueError("response horizon overlaps independent training seed intervals")
    directions = 3 + ("fit" in cfg["sham_phases"])
    cfg.update(run_role="electricity_fit_response_development", diagnostic_contract=CONTRACT, scope=SCOPE,
        parent_training_updates=training_updates,
        budget=dict(maximum_optimizer_updates=len(expected)*directions*cfg["response_times"][-1],
                    by_stage=dict(fit_response_branches=len(expected)*directions*cfg["response_times"][-1]),
                    automatic_extension=False))
    bases, checkpoints = [], []
    for row in sorted(selected,key=lambda r:(int(r["control_index"]),int(r["seed"]))):
        index,seed = int(row["control_index"]),int(row["seed"])
        step = training_updates+2*parent["measurement_steps"]
        if int(row["measurement_state_updates"]) != step:
            raise ValueError("parent measured-origin age mismatch")
        def number(name):
            return float(row[name]) if row[name] else float("nan")
        bases.append(dict(control_index=index,control_value=parent["control_values"][index],seed=seed,
            phase="fit",valid=int(row["measurement_valid"]),beta_hat=number("beta_hat"),
            fitted_fisher_information=number("fitted_fisher_information"),
            task_score=number("post_measurement_score_6h"),reach_task_score=number("post_measurement_score_24h"),
            origin_step=step,training_checkpoint=training_updates))
        checkpoints.append(source/"checkpoints"/f"c{index}_s{seed}_t{training_updates}_post_measurement.pt.gz")
    parent_files=[source/name for name in ("resolved_config.json","summary.json","source_hashes.json","learning_curves.csv")]+checkpoints
    provenance=dict(source=str(source),parent_sha256={str(path.relative_to(source)):electricity.file_hash(path) for path in parent_files},
        original_thresholds={key:cfg[key] for key in ("task_min_score","fisher_information_cap","steerability_floor")},
        final_test_used=False,scope=SCOPE)
    return cfg,parent,bases,checkpoints,provenance


def restore(path, parent_cfg, base):
    torch = shared._torch()
    with gzip.open(path,"rb") as stream:
        saved = torch.load(stream,map_location="cpu",weights_only=False)
    if (saved["config"] != parent_cfg or saved["seed"] != base["seed"]
            or saved["step"] != base["origin_step"] or saved["eta_g"] != base["control_value"]):
        raise ValueError("saved checkpoint configuration, seed, control or age mismatch")
    state = shared.new_state(parent_cfg,"cpu",saved["eta_g"],saved["seed"])
    state["model"].load_state_dict(saved["model"],strict=True)
    state["optimizer"].load_state_dict(saved["optimizer"])
    for name,param in state["model"].named_parameters():
        param.requires_grad_(saved["requires_grad"][name])
    state["actuator"].generator.set_state(saved["actuator_rng"])
    state.update(step=saved["step"],cohort=saved["cohort"].copy(),previous=saved["previous"].copy(),
                 gradient_history=list(saved.get("gradient_history",[])))
    return state


def render(frozen,cfg,out):
    from rstlib.analysis.plotting import plt,save_png,DPI_COMPLEX
    fig,axes=plt.subplots(1,3,figsize=(13,4),layout="constrained")
    colors=plt.get_cmap("tab10")
    for index,eta in enumerate(cfg["control_values"]):
        model=frozen["models"][str(index)]
        for ax,field in zip(axes[:2],("seed_gains","seed_drifts")):
            for replica,values in enumerate(model[field]):
                ax.plot(model["times"],values,marker="o",color=colors(index),linestyle="-" if replica==0 else "--",
                        label=f"eta={eta:g}" if replica==0 else None)
        row=frozen["selection"]["candidates"][index]
        axes[2].plot(row["fisher_information"],row["steerability_lcb"],"o",color=colors(index))
        axes[2].annotate(f"{eta:g}",(row["fisher_information"],row["steerability_lcb"]),fontsize=8)
    axes[0].axhline(0,color=".5",linestyle=":")
    axes[0].set(xlabel="Optimizer updates after measured origin",ylabel="Signed finite-window gain",title="Paired local response")
    axes[1].set(xlabel="Optimizer updates after measured origin",ylabel="No-kick beta change",title="Autonomous drift")
    axes[2].axvline(cfg["fisher_information_cap"],color=".5",linestyle=":")
    axes[2].axhline(cfg["steerability_floor"],color=".5",linestyle=":")
    axes[2].set(xlabel="Fitted Fisher information",ylabel="Directional steerability lower bound",title="Unchanged eligibility thresholds")
    for ax in axes: ax.grid(alpha=.2)
    if axes[0].get_legend_handles_labels()[0]: axes[0].legend(fontsize=8)
    fig.suptitle(f"Electricity fit-only response calibration: training checkpoint {cfg['parent_training_updates']}")
    save_png(fig,out/"electricity_response_calibration.png",DPI_COMPLEX)


def run(source,training_updates,output_dir,response_times=None):
    cfg,parent,bases,checkpoints,provenance=prepare(source,training_updates,response_times)
    out=Path(output_dir)
    if out.exists(): raise FileExistsError(f"response calibration requires a new output directory: {out}")
    hashes=source_hashes()
    out.mkdir(parents=True)
    write_json(out/"resolved_config.json",cfg);write_json(out/"source_hashes.json",hashes)
    write_json(out/"parent_provenance.json",provenance)
    write_csv(out/"fit_origins.csv",learning.clean(bases))
    shared._torch().set_num_threads(cfg["num_threads"])
    budget=shared.Budget(cfg)
    rows,shams,failures=[],[],[]
    networks=[dict(control_index=base["control_index"],seed=base["seed"],status="not_started") for base in bases]
    started=time.monotonic()

    def persist(status):
        write_csv(out/"fit_responses.csv",learning.clean(rows));write_csv(out/"sham_responses.csv",learning.clean(shams))
        result=dict(status=status,diagnostic_contract=CONTRACT,scope=SCOPE,networks=networks,
            failures=learning.clean(failures),n_numerical_failures=len(failures),final_test_used=False,
            completed_updates=budget.completed,attempted_updates=budget.attempted,maximum_updates=budget.maximum,
            wall_seconds=time.monotonic()-started,source_hashes=hashes,
            configuration_sha256=electricity.file_hash(out/"resolved_config.json"))
        write_json(out/"summary.json",result)
        return result
    persist("running")
    try:
        for base,path,network in zip(bases,checkpoints,networks):
            state=restore(path,parent,base)
            network["status"]="running"
            new_rows,new_shams=[],[]
            try:
                response.response_paths(state,base,base["control_index"],cfg,budget,out/"responses","fit",progress=(new_rows,new_shams))
                network["status"]="complete"
            except shared.TrainingNumericsError as error:
                network["status"]="numerical_failure"
                failures.append(dict(network,details=error.details))
                directions=[0,-1,1]+([response.SHAM_DIRECTION] if "fit" in cfg["sham_phases"] else [])
                for direction in directions:
                    table=new_shams if direction==response.SHAM_DIRECTION else new_rows
                    for duration in cfg["response_times"]:
                        if not any(r["direction"]==direction and r["elapsed_updates"]==duration for r in table):
                            table.append(dict(control_index=base["control_index"],seed=base["seed"],phase="fit",direction=direction,
                                elapsed_updates=duration,valid=0,beta_hat=None,origin_beta=base["beta_hat"],amplitude=cfg["probe_log_step"]))
            rows.extend(new_rows);shams.extend(new_shams);persist("running")
            print(f"fit response control={base['control_value']:g} seed={base['seed']} status={network['status']} updates={budget.completed}",flush=True)
        frozen=electricity.freeze_predictions(bases,rows,cfg)
        frozen.update(calibration_contract=CONTRACT,fresh_comparison_run=False,scope=SCOPE)
        write_json(out/"frozen_predictions.json",learning.clean(frozen))
        write_csv(out/"candidate_eligibility.csv",learning.clean(frozen["selection"]["candidates"]))
        if source_hashes()!=hashes: raise RuntimeError("response calibration sources changed during execution")
        if any(electricity.file_hash(Path(provenance["source"])/name)!=digest for name,digest in provenance["parent_sha256"].items()):
            raise RuntimeError("parent artifacts changed during response calibration")
        result=persist("complete_with_failures" if failures else "complete")
        render(frozen,cfg,out)
        report=["# Electricity fit-only response calibration","",SCOPE,"",
            f"Training checkpoint: {training_updates}; measured-origin age: {training_updates+2*cfg['measurement_steps']}.",
            f"Selection: {frozen['selection']['status']}; response updates: {budget.completed}/{budget.maximum}; wall time {result['wall_seconds']:.1f} s.","",
            "| Control | Task score | Fitted Fisher | Steerability lower bound | Exclusions |",
            "|---|---|---|---|---|"]
        for row in frozen["selection"]["candidates"]:
            report.append(f"| {row['control_value']:g} | {row['task_score_selection']:.4g} | {row['fisher_information']:.4g} | {row['steerability_lcb']:.4g} | {row['rsb_exclusion_reasons'] or 'none'} |")
        report += ["","Individual signed gains and no-kick drifts are retained in frozen_predictions.json and the 600-dpi PNG. "
            "Two-seed bootstrap bounds are development diagnostics, not a precision guarantee. Empty nominations remain unresolved; "
            "this stage never forces a controller selection or runs fresh-network comparisons."]
        (out/"report.md").write_text("\n".join(report)+"\n")
        return result
    except BaseException:
        persist("interrupted_or_error")
        raise


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--training-updates",type=int,required=True)
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--response-times",type=lambda value:[int(x) for x in value.split(",")])
    parser.add_argument("--plan-only",action="store_true")
    args=parser.parse_args(argv)
    if args.plan_only:
        cfg,_,bases,_,provenance=prepare(args.source,args.training_updates,args.response_times)
        print(json.dumps(learning.clean(dict(config=cfg,origins=bases,parent=provenance)),indent=2,sort_keys=True))
        return
    run(args.source,args.training_updates,args.output_dir,args.response_times)


if __name__=="__main__": main()
