"""Saved-data analysis of driven tangent cocycles; no forward simulation."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np

from rstlib.core import navigation_storage as storage

CHANNELS = ("full", "retention", "retention_recurrent", "retention_gate_feedback")


def _digest(value):
    return hashlib.sha256(storage._canonical(value)).hexdigest()


def summarize(records):
    rows = []
    for record in records:
        row = {key: record[key] for key in ("candidate_id", "seed", "measurement_role", "kappa_act", "eta_G", "status")}
        if record["status"] != "complete":
            rows.append(row)
            continue
        fit = record["matched_spectrum"]["pooled_fit"]
        row.update(matched_beta=fit.get("beta_hat"), matched_family_adequate=fit.get("family_adequate"),
                   matched_beta_resolved=fit.get("numerical_resolved"),
                   full_minus_retention=record["full_minus_retention"]["mean"],
                   full_minus_retention_trajectory_se=record["full_minus_retention"]["trajectory_standard_error"])
        for name in CHANNELS:
            result = record["channels"][name]
            row[name + "_late_exponent"] = result["late_exponent"]
            row[name + "_trajectory_se"] = result["trajectory_standard_error"]
            row[name + "_late_checks_pass"] = result["late_checks_pass"]
            row[name + "_converged"] = result["converged"]
            row[name + "_cumulative_drift_pass"] = result["convergence_checks"]["cumulative_doubling_drift"]
        matched = record["matched_spectrum"]["trajectories"]
        row["retention_rate_reference"] = float(np.mean([r["retention_exponent"] for r in matched]))
        row["full_times_tau_max_median"] = float(np.median([r["exponent_retention_ratio"] for r in matched]))
        for name in ("mass_on_slowest_neuron", "mass_on_slowest_one_percent", "mass_on_slowest_ten_percent", "mean_effective_neuron_count"):
            row[name] = float(np.mean([r[name] for r in record["localization"]]))
        rows.append(row)
    controls = []
    for key in sorted({r["candidate_id"] for r in rows}):
        chosen = [r for r in rows if r["candidate_id"] == key]
        complete = [r for r in chosen if r["status"] == "complete"]
        controls.append(dict(candidate_id=key, planned_networks=len(chosen), completed_networks=len(complete),
            seeds=[r["seed"] for r in chosen],
            full_negative_late_estimates=sum(r["full_late_exponent"] < 0 for r in complete),
            full_positive_late_estimates=sum(r["full_late_exponent"] > 0 for r in complete),
            full_late_checks_pass=sum(r["full_late_checks_pass"] for r in complete),
            full_all_convergence_checks_pass=sum(r["full_converged"] for r in complete),
            mean_full_minus_retention=(float(np.mean([r["full_minus_retention"] for r in complete])) if complete else None)))
    return dict(records=rows, controls=controls,
        interpretation="Only the full tangent cocycle measures the unchanged driven network's conditional exponent. Reduced cocycles retain the same state history and isolate terms algebraically; exponent contrasts are not additive causal effects or modified-network experiments.",
        localization_scope="Full normalized tangent mass on neurons ranked by their mean gate rate over the same late window; orientations averaged within input trajectory.",
        uncertainty_scope="Per-network standard errors describe independent input trajectories, not trained-network generalization. Three planned training seeds per control are a descriptive mechanism sample.",
        convergence_scope="All late, block, orientation and cumulative drift diagnostics remain visible. A sign of a finite-window estimate does not certify an asymptotic crossing.",
        closure_status="Not automatically assessed. This diagnostic neither fits B nor identifies beta=1 with a zero of the exponent.")


def _figure(report, path, dpi):
    import matplotlib.pyplot as plt
    rows = [r for r in report["records"] if r["status"] == "complete"]
    if not rows:
        return None
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8))
    colors = {key: plt.get_cmap("tab10")(i) for i, key in enumerate(sorted({r["candidate_id"] for r in rows}))}
    for row in rows:
        color = colors[row["candidate_id"]]
        marker = "o" if row["full_late_checks_pass"] else "x"
        axes[0].scatter(row["retention_late_exponent"], row["full_late_exponent"], color=color, marker=marker)
        beta = row["matched_beta"]
        if beta is not None and math.isfinite(beta):
            axes[1].scatter(beta, row["full_late_exponent"], color=color, marker=marker)
            axes[2].scatter(beta, row["mass_on_slowest_one_percent"], color=color, marker=marker)
    limits = [v for r in rows for v in (r["retention_late_exponent"], r["full_late_exponent"])]
    axes[0].plot([min(limits), max(limits)], [min(limits), max(limits)], color=".5", ls="--", lw=1)
    axes[0].set(xlabel="Retention-only late exponent", ylabel="Full late conditional exponent", title="Shared driven trajectory")
    axes[1].axhline(0, color=".5", lw=.8)
    axes[1].set(xlabel="Matched late-window β̂", ylabel="Full late conditional exponent", title="Driven exponent and matched spectrum")
    axes[2].set(xlabel="Matched late-window β̂", ylabel="Full tangent mass on slowest 1%", ylim=(-.03, 1.03), title="Slow-mode localization")
    for key, color in colors.items():
        axes[0].plot([], [], marker="o", ls="", color=color, label=key)
    axes[0].legend(frameon=False, fontsize=7)
    for ax in axes:
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 3))
    axes[0].ticklabel_format(axis="x", style="sci", scilimits=(-3, 3))
    fig.text(.5, .01, "Each point is one frozen network. ×: at least one late/block/orientation check unresolved; cumulative drift is reported separately.", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .055, 1, 1))
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def _block_figure(records, path, dpi):
    import matplotlib.pyplot as plt
    complete = [r for r in records if r["status"] == "complete"]
    if not complete:
        return None
    columns = 3
    fig, axes = plt.subplots(math.ceil(len(complete)/columns), columns,
                             figsize=(12, 3 * math.ceil(len(complete)/columns)), squeeze=False)
    for ax, record in zip(axes.flat, complete):
        for index, name in enumerate(CHANNELS):
            values = np.asarray([b["channel_orientation_exponents"] for b in record["blocks"]])
            ax.plot([b["stop"] for b in record["blocks"]], values[:, index].mean(axis=(1, 2)), label=name.replace("_", " "))
        ax.set(title=f"{record['candidate_id']} / {record['seed']}", xlabel="Scored input steps", ylabel="Block exponent")
        ax.ticklabel_format(axis="both", style="sci", scilimits=(-3, 3))
    for ax in list(axes.flat)[len(complete):]:
        ax.set_visible(False)
    axes.flat[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def analyze_mechanism(data_dir, output_dir=None, *, dpi=600):
    if dpi < 400:
        raise ValueError("mechanism figures require at least 400 dpi")
    data, out = Path(data_dir).resolve(), Path(output_dir or data_dir).resolve()
    payloads = {name: storage.read_json(storage.resolve_artifact(data / (name + ".json")))
                for name in ("results", "plan", "mechanism_identity", "summary")}
    summary = payloads["summary"]
    if summary.get("status") != "complete":
        raise ValueError("mechanism analysis requires a completed campaign")
    for field, name in (("results", "results"), ("plan", "plan"), ("identity", "mechanism_identity")):
        if summary.get(field + "_sha256") != _digest(payloads[name]):
            raise storage.CheckpointIntegrityError(f"mechanism {field} differs from completion summary")
    records = payloads["results"]
    expected = {(r["candidate_id"], r["seed"]) for r in payloads["plan"]["selected_origins"]}
    actual = [(r["candidate_id"], r["seed"]) for r in records]
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise storage.CheckpointIntegrityError("mechanism results differ from planned origins")
    for row in records:
        if row["status"] == "unavailable_parent_origin":
            continue
        directory = data / "measurements" / f"{row['candidate_id']}_s{row['seed']}"
        receipt = storage.read_json(directory / "terminal.json.gz")
        checkpoint_identity = storage.read_json(directory / "checkpoint" / "identity.json.gz")
        if receipt["identity_sha256"] != _digest(checkpoint_identity["identity"]) or receipt["state_sha256"] != _digest(receipt["state"]):
            raise storage.CheckpointIntegrityError("mechanism terminal receipt checksum differs")
        for name, digest in receipt["state"].get("_artifacts", {}).items():
            if Path(name).name != name or not (directory/name).is_file() or storage._sha_file(directory/name) != digest:
                raise storage.CheckpointIntegrityError("mechanism compressed artifact checksum differs")
        if any(row.get(key) != value for key, value in receipt["state"]["result"].items()):
            raise storage.CheckpointIntegrityError("mechanism result differs from terminal measurement")
    report = summarize(records)
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / "navigation_mechanism_analysis.json.gz", out / "navigation_mechanism_networks.csv.gz"]
    storage.atomic_write_json_gz(paths[0], report)
    storage.atomic_write_csv_gz(paths[1], report["records"])
    for figure, filename, argument in ((_figure, "exp3_mechanism.png", report),
                                       (_block_figure, "exp3_mechanism_blocks.png", records)):
        path = figure(argument, out / filename, dpi)
        if path is not None:
            paths.append(path)
    manifest = out / "navigation_mechanism_figure_sources.json.gz"
    storage.atomic_write_json_gz(manifest, dict(dpi=dpi,
        source_sha256={name: storage._sha_file(storage.resolve_artifact(data / (name + ".json"))) for name in payloads},
        analysis_source_sha256={Path(__file__).name: storage._sha_file(Path(__file__))},
        artifact_sha256={p.name: storage._sha_file(p) for p in paths},
        scope="Saved-data analysis only; no model loading, input replay, refitting, selection or crossing declaration."))
    return paths + [manifest]
