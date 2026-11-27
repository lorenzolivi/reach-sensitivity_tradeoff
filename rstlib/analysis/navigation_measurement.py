"""Reanalyze archived fitting-stream and spectrum-window measurements only."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np

from rstlib.core import navigation_storage as storage


def _read(directory, name):
    return storage.read_json(storage.resolve_artifact(Path(directory)/name))


def _digest(value):
    return hashlib.sha256(storage._canonical(value)).hexdigest()


def verify_measurements(data_dir):
    """Verify lightweight terminal results, without unpickling checkpoints."""
    root = Path(data_dir)
    records, summary, plan, identity = [_read(root,name) for name in
        ("results.json","summary.json","plan.json","measurement_identity.json")]
    if summary.get("status") != "complete":
        raise ValueError("measurement analysis requires a completed archive")
    if identity.get("plan") != plan:
        raise ValueError("measurement plan differs from its identity")
    expected = {(row["candidate_id"],row["seed"],phase) for row in plan["selected_origins"]
                for phase in ("readout","spectrum")}
    keys = [(row["candidate_id"],row["seed"],row["phase"]) for row in records]
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError("measurement records differ from planned jobs")
    sources = [storage.resolve_artifact(root/name) for name in
        ("results.json","summary.json","plan.json","measurement_identity.json")]
    for record in records:
        directory = root/"measurements"/f"{record['candidate_id']}_s{record['seed']}"/record["phase"]
        receipt_path = storage.resolve_artifact(directory/"terminal.json")
        # An unavailable origin is a planned absence, not a fabricated receipt.
        if record["status"] == "unavailable_parent_origin":
            continue
        receipt = storage.read_json(receipt_path)
        checkpoint_identity_path = storage.resolve_artifact(directory/"checkpoint/identity.json")
        checkpoint_identity = storage.read_json(checkpoint_identity_path)
        if (receipt.get("state_sha256") != _digest(receipt["state"])
                or checkpoint_identity.get("identity_sha256") != _digest(checkpoint_identity["identity"])
                or receipt.get("identity_sha256") != checkpoint_identity["identity_sha256"]):
            raise ValueError("measurement terminal receipt checksum or identity differs")
        if checkpoint_identity["identity"].get("measurement") != identity:
            raise ValueError("measurement job belongs to a different campaign")
        result = receipt["state"]["result"]
        if any(key not in record or record[key] != value for key,value in result.items()):
            raise ValueError("measurement aggregate differs from terminal result")
        sources.extend([receipt_path,checkpoint_identity_path])
    return records,summary,plan,sources


def summarize_measurements(records, plan):
    readout, spread, budgets, spectra = [], [], [], []
    for record in records:
        key = {name:record.get(name) for name in ("candidate_id","seed","measurement_role")}
        if record["phase"] == "readout" and record["status"] == "complete":
            for fit in record["fits"]:
                for j,point in enumerate(fit["precision"]["scores"]):
                    readout.append(dict(**key,fitting_seed=fit["fitting_seed"],train_samples=fit["train_samples"],
                        tau=point["tau"],held_out_mean=point["mean"],
                        held_out_standard_error=point["standard_error"],
                        held_out_lower=point["simultaneous_interval"][0],held_out_upper=point["simultaneous_interval"][1],
                        training_mean=fit["training_scores"][j],
                        training_minus_held_out=fit["training_scores"][j]-point["mean"],
                        classification=point["threshold_classification"]))
            for row in record["fitting_stream_spread"]:
                for j,tau in enumerate(record["recipe"]["taus"]):
                    spread.append(dict(**key,train_samples=row["train_samples"],tau=tau,
                        between_fit_standard_deviation=row["between_fitting_stream_standard_deviation"][j],
                        median_within_fit_test_standard_error=row["median_within_fit_test_stream_standard_error"][j],
                        between_sd_to_median_test_se=row["between_sd_to_median_test_se"][j]))
            for row in record["paired_sample_budget_effects"]:
                for j,tau in enumerate(record["recipe"]["taus"]):
                    budgets.append(dict(**key,fitting_seed=row["fitting_seed"],tau=tau,
                        smaller_samples=row["smaller_samples"],larger_samples=row["larger_samples"],
                        mean_difference=row["mean"][j],standard_error=row["standard_error"][j],
                        lower=row["pointwise_interval"][j][0],upper=row["pointwise_interval"][j][1]))
        if record["phase"] == "spectrum" and record["status"] == "measured":
            for row in record["spectra"]:
                spectra.append(dict(**key,warmup_steps=row["warmup_steps"],window_steps=row["window_steps"],
                    beta=row["pooled_fit"]["beta_hat"],tau_max=row["tau_max"],tau_q99=row["tau_q99"],
                    family_adequate=row["pooled_fit"].get("family_adequate"),family_ks=row["pooled_fit"].get("family_ks")))
    return dict(planned_origins=plan["selected_origins"],
        job_statuses=[{key:row.get(key) for key in ("candidate_id","seed","phase","status")} for row in records],
        readout_scores=readout, fitting_stream_spread=spread, paired_budget_effects=budgets,
        spectrum_windows=spectra,
        readout_scope="Fitting streams are measurement replicates on the same trained checkpoints; per-fit test intervals condition on the fitted weights and share evaluation streams. No trained-seed inference or automatic recipe change.",
        spectrum_scope="Same checkpoint, paired histories with identical scored inputs and rate estimator. Equal-window contrasts isolate history; nested longer windows can also include continued state relaxation. No automatic stationarity conclusion.",
        interpretation="Archived preparatory measurements; these are not the current development bank's three-fit N=16384 endpoint.")


def _readout_figure(records, report, path, dpi):
    import matplotlib.pyplot as plt
    selected = report["planned_origins"]
    active = [row for row in records if row["phase"] == "readout" and row["status"] == "complete"]
    if not active:
        return None
    taus = active[0]["recipe"]["taus"]
    focus = [tau for tau in (1780.,3000.) if tau in taus] or taus[-2:]
    fig,axes=plt.subplots(len(focus),len(selected),figsize=(4*len(selected),3.2*len(focus)),squeeze=False)
    for col,origin in enumerate(selected):
        source = next((row for row in active if (row["candidate_id"],row["seed"]) == (origin["candidate_id"],origin["seed"])),None)
        for row,tau in enumerate(focus):
            ax=axes[row,col]
            if source is None:
                ax.text(.5,.5,"Unresolved measurement",ha="center",transform=ax.transAxes)
                continue
            seeds=sorted({fit["fitting_seed"] for fit in source["fits"]})
            ns=sorted({fit["train_samples"] for fit in source["fits"]})
            for i,seed in enumerate(seeds):
                points=sorted((p for p in report["readout_scores"] if p["candidate_id"] == origin["candidate_id"]
                    and p["seed"] == origin["seed"] and p["tau"] == tau and p["fitting_seed"] == seed),key=lambda p:p["train_samples"])
                x=np.arange(len(points))+(i-(len(seeds)-1)/2)*.06
                y=np.asarray([p["held_out_mean"] for p in points])
                low=np.asarray([p["held_out_lower"] for p in points])
                high=np.asarray([p["held_out_upper"] for p in points])
                ax.errorbar(x,y,yerr=[y-low,high-y],marker="o",capsize=3,label=f"Fit stream {i+1}",lw=1.)
            reference=source.get("reference_readout")
            if reference:
                point=next((p for p in reference["precision"]["scores"] if p["tau"] == tau),None)
                if point is not None:
                    ax.errorbar(-.25,point["mean"],yerr=[[point["mean"]-point["simultaneous_interval"][0]],
                        [point["simultaneous_interval"][1]-point["mean"]]],fmt="D",color="#444444",capsize=3,label="Archived readout")
            ax.axhline(.5,color="#555555",ls="--",lw=.8)
            ax.set(xticks=range(len(ns)),xticklabels=[f"{n:,}" for n in ns],xlabel="Fitting samples N",
                title=f"{origin.get('measurement_role',origin['candidate_id']).replace('_',' ')} · τ={tau:g}")
            if col == 0:
                ax.set_ylabel("Variance-normalized held-out score")
    axes[0,0].legend(frameon=False,fontsize=7)
    fig.text(.5,.01,"Bars: conditional per-fit bands across target lags. Lines pair nested budgets; all fits share evaluation streams.",ha="center",fontsize=8)
    fig.tight_layout(rect=(0,.05,1,1))
    fig.savefig(path,dpi=dpi,bbox_inches="tight",facecolor="white")
    plt.close(fig)
    return path


def _spectrum_figure(report,path,dpi):
    import matplotlib.pyplot as plt
    origins=report["planned_origins"]
    if not report["spectrum_windows"]:
        return None
    fig,axes=plt.subplots(2,len(origins),figsize=(4*len(origins),6.4),squeeze=False)
    for col,origin in enumerate(origins):
        rows=[r for r in report["spectrum_windows"] if (r["candidate_id"],r["seed"]) == (origin["candidate_id"],origin["seed"])]
        for warm in sorted({r["warmup_steps"] for r in rows}):
            points=sorted((r for r in rows if r["warmup_steps"] == warm),key=lambda r:r["window_steps"])
            axes[0,col].plot([r["window_steps"] for r in points],[r["beta"] for r in points],"o-",label=f"Warm-up {warm:,}",lw=1.)
            axes[1,col].plot([r["window_steps"] for r in points],[r["tau_q99"] for r in points],"o-",lw=1.)
        axes[0,col].set(title=origin.get("measurement_role",origin["candidate_id"]).replace("_"," "),ylabel="Fitted spectral β")
        axes[1,col].set(ylabel="99th percentile of τ (steps)",yscale="log")
        for ax in axes[:,col]:
            ax.set(xscale="log",xlabel="Scored input steps")
        if rows and all(r["family_adequate"] is False for r in rows):
            axes[0,col].text(.98,.98,"Family-fit diagnostic fails",ha="right",va="top",fontsize=7,transform=axes[0,col].transAxes)
    axes[0,0].legend(frameon=False,fontsize=8)
    fig.text(.5,.01,"Paired histories and identical scored inputs. Nested windows can include state relaxation; no stationarity claim is inferred automatically.",ha="center",fontsize=8)
    fig.tight_layout(rect=(0,.05,1,1))
    fig.savefig(path,dpi=dpi,bbox_inches="tight",facecolor="white")
    plt.close(fig)
    return path


def analyze_measurement(data_dir,output_dir=None,dpi=600):
    if dpi < 400:
        raise ValueError("Navigation publication figures require at least 400 dpi")
    records,summary,plan,sources=verify_measurements(data_dir)
    out=Path(output_dir or data_dir)
    out.mkdir(parents=True,exist_ok=True)
    report=summarize_measurements(records,plan)
    paths=[out/"navigation_measurement_analysis.json.gz"]
    storage.atomic_write_json_gz(paths[0],report)
    for key in ("readout_scores","fitting_stream_spread","paired_budget_effects","spectrum_windows"):
        path=out/f"navigation_measurement_{key}.csv.gz"
        storage.atomic_write_csv_gz(path,report[key])
        paths.append(path)
    for produced in (_readout_figure(records,report,out/"exp3_readout_sensitivity.png",dpi),
                     _spectrum_figure(report,out/"exp3_spectrum_windows.png",dpi)):
        if produced is not None:
            paths.append(produced)
    manifest=out/"navigation_measurement_figure_sources.json.gz"
    storage.atomic_write_json_gz(manifest,dict(dpi=dpi,
        source_sha256={str(path.relative_to(data_dir)):hashlib.sha256(path.read_bytes()).hexdigest() for path in sources},
        analysis_source_sha256={Path(__file__).name:hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
        artifact_sha256={path.name:hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
        verification="Aggregate measurements matched to checksummed terminal results and their campaign identities; raw forward arrays are not reread by plotting.",
        scope="Artifact-only reanalysis of preparatory measurements; no network replay, fitting or automatic recipe change."))
    return paths+[manifest]
