"""Verified saved-data analysis of an explicitly declared Lyapunov extension.

This module never restores a network or generates a driving trajectory.  Its
closure checks are finite-chart diagnostics, not verification of a theorem's
neighborhood-wide smoothness, regularity, or boundary assumptions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from rstlib.core import navigation_storage as storage
from rstlib.core.io_utils import resolve_navigation_path


CONTRACT = "saved_origin_lyapunov_extension_v1"
ANALYSIS_CONTRACT = "saved_origin_lyapunov_extension_analysis_v1"


def _digest(value):
    return hashlib.sha256(storage._canonical(value)).hexdigest()


def _finite(value):
    return isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value)


def _interval(values, confidence):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return None
    tail = (1. - confidence) / 2.
    return [float(x) for x in np.quantile(values, [tail, 1. - tail])]


def _resolved_sign(interval):
    if interval is None:
        return 0
    return 1 if interval[0] > 0 else -1 if interval[1] < 0 else 0


def closure_settings(protocol):
    supplied = protocol.get("closure", {})
    if not isinstance(supplied, dict):
        raise ValueError("protocol.closure must be an object")
    result = dict(bootstrap_replicates=1000, bootstrap_seed=20261117,
                  confidence_level=.95, beta_boundary_tolerance=.05)
    if set(supplied) - set(result):
        raise ValueError("unknown protocol.closure setting")
    result.update(supplied)
    for key in ("bootstrap_replicates", "bootstrap_seed"):
        if not isinstance(result[key], int) or isinstance(result[key], bool) or result[key] < (2 if key == "bootstrap_replicates" else 0):
            raise ValueError(f"invalid closure {key}")
    if not _finite(result["confidence_level"]) or not 0 < result["confidence_level"] < 1:
        raise ValueError("closure confidence_level must lie in (0, 1)")
    if not _finite(result["beta_boundary_tolerance"]) or result["beta_boundary_tolerance"] <= 0:
        raise ValueError("closure beta_boundary_tolerance must be positive")
    return result


def load_archive(source):
    """Verify the completed ledger and every referenced measurement artifact."""
    source = Path(source).resolve()
    names = ("extension_identity", "plan", "results", "summary")
    paths = {name: storage.resolve_artifact(source / (name + ".json")) for name in names}
    payloads = {name: storage.read_json(path) for name, path in paths.items()}
    identity, plan, records, summary = (payloads[name] for name in names)
    if summary.get("status") != "complete" or summary.get("contract") != CONTRACT:
        raise ValueError("extension analysis requires a completed extension archive")
    for name, field in (("extension_identity", "identity"), ("plan", "plan"), ("results", "results")):
        if summary.get(field + "_sha256") != _digest(payloads[name]):
            raise storage.CheckpointIntegrityError(f"extension {field} checksum differs")
    if identity.get("plan") != plan or plan.get("contract") != CONTRACT:
        raise storage.CheckpointIntegrityError("extension identity and plan differ")
    planned_rows = plan["selected_origins"]
    planned = {(r["candidate_id"], r["seed"]): r for r in planned_rows}
    keys = [(r["candidate_id"], r["seed"]) for r in records]
    if len(planned) != len(planned_rows) or len(keys) != len(set(keys)) or set(keys) != set(planned):
        raise storage.CheckpointIntegrityError("extension results differ from the planned origins")
    receipt_hashes = {}
    for row in records:
        fields = planned[(row["candidate_id"], row["seed"])]
        if any(row.get(key) != fields.get(key) for key in ("candidate_id", "seed", "kappa_act", "eta_G")):
            raise storage.CheckpointIntegrityError("extension result control metadata differs")
        if row.get("status") == "unavailable_parent_origin":
            if row.get("source_model_sha256"):
                raise storage.CheckpointIntegrityError("unavailable extension row names an origin model")
            continue
        if row.get("status") not in {"measured", "numerical_failure"}:
            raise storage.CheckpointIntegrityError("unknown extension terminal status")
        job_identity = row.get("measurement_identity", {})
        if (job_identity.get("extension") != identity
                or job_identity.get("origin") != row.get("origin_provenance")
                or job_identity.get("measurement_model_sha256") != row.get("measurement_model_sha256")
                or any(job_identity.get(key) != row[key] for key in ("candidate_id", "seed", "kappa_act", "eta_G"))
                or row.get("native_seed") != row["seed"] + 90000000
                or row.get("model_unchanged") is not True):
            raise storage.CheckpointIntegrityError("extension measurement identity differs")
        directory = source / "measurements" / f"{row['candidate_id']}_s{row['seed']}"
        result = storage.completed_result(directory, job_identity)
        if result is None or any(row.get(key) != value for key, value in result.items()):
            raise storage.CheckpointIntegrityError("extension result differs from its terminal receipt")
        if row.get("settings") != plan.get("recipe"):
            raise storage.CheckpointIntegrityError("extension measured recipe differs from its plan")
        receipt_hashes[str(directory.relative_to(source) / "terminal.json.gz")] = storage._sha_file(directory / "terminal.json.gz")
    provenance = dict(source=str(source), source_sha256={name: storage._sha_file(path) for name, path in paths.items()},
                      terminal_sha256=receipt_hashes)
    return plan, records, provenance


def _network(row):
    result = {key: row[key] for key in ("candidate_id", "seed", "kappa_act", "eta_G", "status")}
    result.update(closure_eligible=False, closure_exclusion="measurement_unavailable")
    if row["status"] != "measured":
        return result, None
    convergence = row.get("convergence", [])
    if not convergence:
        raise storage.CheckpointIntegrityError("measured Lyapunov result lacks convergence checkpoints")
    final = convergence[-1]
    matched = row["matched_spectrum"]
    trajectories = matched["trajectories"]
    if (len(trajectories) != row["settings"]["trajectories"]
            or matched["window_stop"] != row["settings"]["scored_steps"]
            or matched["window_start"] != row["settings"]["scored_steps"] // 2
            or [t["trajectory"] for t in trajectories] != list(range(len(trajectories)))):
        raise storage.CheckpointIntegrityError("matched trajectory/window ledger differs")
    chi = [t.get("late_exponent") for t in trajectories]
    if chi != final["late_trajectory_exponents"]:
        raise storage.CheckpointIntegrityError("matched spectrum and exponent trajectories differ")
    beta = [t.get("beta_hat") for t in trajectories]
    retention = [t.get("retention_exponent") for t in trajectories]
    numeric = all(_finite(v) for v in beta + chi + retention)
    resolved = numeric and all(t.get("fit", {}).get("numerical_resolved") is True for t in trajectories)
    adequate = resolved and all(t.get("fit", {}).get("family_adequate") is True for t in trajectories)
    eligible = bool(row.get("converged") is True and adequate)
    reasons = []
    if not row.get("converged"):
        reasons.append("finite_window_convergence_unresolved")
    if not resolved:
        reasons.append("trajectory_beta_unresolved")
    elif not adequate:
        reasons.append("trajectory_spectral_family_inadequate")
    result.update(late_exponent=row["late_exponent"], late_trajectory_se=final.get("late_standard_error"),
        converged=row["converged"], sign_resolution=row["sign_resolution"],
        diagnostic_radius=final.get("diagnostic_radius"),
        paired_orientation_spread=final.get("paired_orientation_spread"),
        matched_beta_pooled=matched["pooled_fit"].get("beta_hat"),
        matched_beta_mean_trajectory_fit=float(np.mean(beta)) if numeric else None,
        matched_beta_trajectory_se=float(np.std(beta, ddof=1) / np.sqrt(len(beta))) if numeric and len(beta) > 1 else None,
        mean_retention_exponent=float(np.mean(retention)) if all(_finite(x) for x in retention) else None,
        closure_eligible=eligible, closure_exclusion=";".join(reasons) or None,
        input_trajectories=len(trajectories), tangent_orientations=row["settings"]["tangent_orientations"])
    return result, np.column_stack((beta, chi, retention)).astype(float) if eligible else None


def _paper_sample(records, planned_controls, planned_count):
    """Keep the network as the unit, with tangent orientations paired within trajectory."""
    measured = [row for row in records if row["status"] == "measured"]
    checks = {}
    ratios = []
    converged_ratios = []
    converged_chi = []
    qualified = {key: set() for key in planned_controls}
    coordinates = {key: [] for key in planned_controls}
    for row in measured:
        network, _ = _network(row)
        final = row["convergence"][-1]
        for key, passed in final["convergence_checks"].items():
            checks[key] = checks.get(key, 0) + int(passed)
        trajectories = row["matched_spectrum"]["trajectories"]
        if trajectories and all(_finite(t.get("retention_exponent")) and t["retention_exponent"] != 0
                                and _finite(t.get("late_exponent")) for t in trajectories):
            ratio = float(np.mean([t["late_exponent"] / t["retention_exponent"] for t in trajectories]))
            ratios.append(ratio)
            if network["converged"]:
                converged_ratios.append(ratio)
        if network["converged"]:
            converged_chi.append(network["late_exponent"])
        if network["closure_eligible"]:
            qualified[row["candidate_id"]].add(row["seed"])
        coordinates[row["candidate_id"]].append((network["matched_beta_mean_trajectory_fit"], network["late_exponent"]))
    means = {}
    for key, points in coordinates.items():
        beta = [b for b, _ in points if _finite(b)]
        if beta:
            means[key] = dict(measured_networks=len(points), matched_beta_networks=len(beta),
                              mean_matched_beta=float(np.mean(beta)),
                              mean_late_exponent=float(np.mean([chi for _, chi in points])))
    return dict(planned_networks=planned_count, measured_networks=len(measured),
        negative_late_estimates=sum(row["late_exponent"] < 0 for row in measured),
        final_check_pass_counts=checks, converged_networks=len(converged_chi),
        converged_with_adequate_spectra=sum(map(len, qualified.values())),
        fully_qualified_paired_seeds=sorted(set.intersection(*qualified.values())) if qualified else [],
        retention_ratio_networks=len(ratios),
        median_network_retention_ratio=float(np.median(ratios)) if ratios else None,
        converged_retention_ratio_range=[min(converged_ratios), max(converged_ratios)] if converged_ratios else None,
        maximum_converged_late_exponent=max(converged_chi, default=None), control_means=means)


def summarize_paper_lyapunov(validation_dir, calibration_dir):
    """Reconstruct the native chart and the nine-origin calibration reported in the appendix."""
    from rstlib.core.navigation_artifacts import verify_parent

    validation = Path(validation_dir)
    cfg, manifest, records, _ = verify_parent(validation, "full", stages=("validation",))
    envelope = storage.read_json(validation / "frozen_navigation.json")
    if _digest(envelope["payload"]) != envelope["sha256"] or manifest["frozen_sha256"] != envelope["sha256"]:
        raise storage.CheckpointIntegrityError("native Lyapunov chart differs from the frozen validation chart")
    candidates = envelope["payload"]["frozen"]["candidates"]
    native = []
    for record in records:
        key, seed = record["candidate_id"], record["seed"]
        receipt = storage.read_json(validation / "checkpoints" / "terminal" / f"{key}_s{seed}.json.gz")
        payload = receipt["payload"]
        if _digest(payload) != receipt["sha256"] or payload["records"] != [record]:
            raise storage.CheckpointIntegrityError("native Lyapunov case receipt differs from the verified bank")
        rows = [r for r in payload["lyapunov"] if r["dtype"] == "float32"]
        if not rows and record["status"] == "numerical_failure" and record.get("lyapunov_exponent") is None:
            continue
        if len(rows) != 1:
            raise storage.CheckpointIntegrityError("expected one native Lyapunov measurement per available origin")
        row, = rows
        if ((row["candidate_id"], row["seed"], row["model_sha256"]) != (key, seed, record["origin_model_sha256"])
                or row.get("late_exponent") != record.get("lyapunov_exponent")
                or row["converged"] != record.get("lyapunov_converged")):
            raise storage.CheckpointIntegrityError("native Lyapunov measurement differs from its network")
        native.append(row)
    summary = _paper_sample(native, [c["candidate_id"] for c in candidates], len(records))
    regular = {(c["kappa_index"], c["eta_index"]): c["candidate_id"]
               for c in candidates if not c.get("supplemental_control")}
    means = summary["control_means"]
    edges = []
    for (i, j), left in sorted(regular.items()):
        for neighbor in ((i + 1, j), (i, j + 1)):
            right = regular.get(neighbor)
            if left in means and right in means:
                delta_beta = means[right]["mean_matched_beta"] - means[left]["mean_matched_beta"]
                delta_chi = means[right]["mean_late_exponent"] - means[left]["mean_late_exponent"]
                edges.append(dict(first=left, second=right, delta_beta=delta_beta, delta_chi=delta_chi))
    summary.update(adjacent_grid_comparisons=edges,
        opposite_direction_edges=sum(e["delta_beta"] * e["delta_chi"] < 0 for e in edges),
        maximum_control_mean_matched_beta=max((m["mean_matched_beta"] for m in means.values()), default=None),
        settings=native[0]["settings"] if native else None, gate_tau_max=cfg["shared"]["gate_tau_max"])
    plan, rows, provenance = load_archive(calibration_dir)
    protocol_file = Path(__file__).resolve().parents[2] / "protocols/exp3/lyapunov_calibration.json"
    declared = json.loads(protocol_file.read_text())
    if (plan["profile"] != "full" or plan["stage"] != "development" or plan["protocol"] != declared
            or plan["recipe"] != declared["measurement"]
            or plan["parent_artifact_sha256"]["network_manifest.json"] != envelope["payload"]["development_manifest_sha256"]):
        raise storage.CheckpointIntegrityError("Lyapunov calibration differs from the declared protocol or development bank")
    calibration = _paper_sample(rows, {r["candidate_id"] for r in plan["selected_origins"]}, len(rows))
    calibration["settings"] = plan["recipe"]
    return dict(validation=summary, calibration=calibration,
        ratio_definition="Within each network, mean over matched trajectories of late exponent divided by slowest-neuron retention exponent.",
        chart_definition="Finite control means use available measurements without convergence filtering. Matched beta is the mean of per-trajectory fits.",
        source_sha256=dict(validation_manifest=storage._sha_file(storage.resolve_artifact(validation / "network_manifest.json")),
                           calibration=provenance["source_sha256"]))


def _rectangles(controls):
    by_position = {(float(r["kappa_act"]), float(r["eta_G"])): i for i, r in enumerate(controls)}
    if len(by_position) != len(controls):
        return []
    kappas = sorted({p[0] for p in by_position})
    rectangles = []
    for left, right in zip(kappas, kappas[1:]):
        common = sorted({eta for kappa, eta in by_position if kappa == left}
                        & {eta for kappa, eta in by_position if kappa == right})
        for low, high in zip(common, common[1:]):
            if min(left, right, low, high) <= 0:
                continue
            rectangles.append(([by_position[p] for p in ((left, low), (right, low), (left, high), (right, high))],
                               math.log(right / left), math.log(high / low)))
    return rectangles


def _gradients(values, indices, dx, dy):
    p00, p10, p01, p11 = (values[..., i, :] for i in indices)
    gx = ((p10 + p11) - (p00 + p01)) / (2 * dx)
    gy = ((p01 + p11) - (p00 + p10)) / (2 * dy)
    determinant = gx[..., 0] * gy[..., 1] - gy[..., 0] * gx[..., 1]
    return gx, gy, determinant


def closure_assessment(plan, records):
    """Paired nested bootstrap of joint beta/chi summaries and cell gradients."""
    settings = closure_settings(plan.get("protocol", {}))
    networks, arrays = [], {}
    for row in records:
        summary, values = _network(row)
        networks.append(summary)
        if values is not None:
            arrays[(row["candidate_id"], row["seed"])] = values
    ids = sorted({r["candidate_id"] for r in networks})
    all_seeds = sorted({r["seed"] for r in networks})
    paired = [seed for seed in all_seeds if all((candidate, seed) in arrays for candidate in ids)]
    controls = []
    for candidate in ids:
        rows = [r for r in networks if r["candidate_id"] == candidate]
        controls.append(dict(candidate_id=candidate, kappa_act=rows[0]["kappa_act"], eta_G=rows[0]["eta_G"],
            planned_networks=len(rows), eligible_networks=sum(r["closure_eligible"] for r in rows)))
    report = dict(settings=settings, networks=networks, controls=controls,
        planned_paired_seeds=all_seeds, analyzed_paired_seeds=paired,
        excluded_paired_seeds=[s for s in all_seeds if s not in paired],
        bootstrap_unit="paired training seeds; paired input-trajectory indices nested within each sampled seed; orientations never resampled as replicates",
        coordinate_definition="chi is the mean late input-trajectory exponent; beta is the mean of matched per-trajectory beta fits, not a pooled-neuron fit",
        eligibility="All planned controls must have measured, converged exponents and resolved, adequate per-trajectory spectra for a seed to enter the paired closure subset. All exclusions remain reported.",
        uncertainty_scope="Exploratory paired percentile intervals include trained-network and input-trajectory variation; they omit spectral-model bias and finite-window systematic error and are pointwise, not multiplicity-adjusted tests.",
        status="unresolved", reason=None, finite_difference_cells=[], zero_crossings=[],
        boundary_reduction_status="unresolved", boundary_reason="No resolved zero crossing demonstrated.",
        theorem_scope="Finite-chart compatibility diagnostics cannot prove smoothness, regularity, a neighborhood-wide beta=B(chi), or B(0)=1. A finite-cell discrepancy may reflect curvature rather than failure of a nonlinear closure.")
    if len(ids) < 3 or len(paired) < 3:
        report["reason"] = "Need at least three controls and three eligible paired training seeds."
        return report
    shapes = {arrays[(candidate, seed)].shape for candidate in ids for seed in paired}
    if len(shapes) != 1 or next(iter(shapes))[0] < 2:
        report["reason"] = "Matched trajectory counts differ or fewer than two trajectories are available."
        return report
    observations = np.stack([np.stack([arrays[(candidate, seed)] for seed in paired]) for candidate in ids])
    means = observations.mean(axis=(1, 2))
    rng = np.random.default_rng(settings["bootstrap_seed"])
    nseed, ntrajectory = observations.shape[1:3]
    boot = np.empty((settings["bootstrap_replicates"], len(ids), 3))
    for draw in range(len(boot)):
        seed_indices = rng.integers(nseed, size=nseed)
        trajectory_indices = rng.integers(ntrajectory, size=(nseed, ntrajectory))
        # The same trajectory indices accompany the same sampled seed across
        # controls, retaining both paired inputs and joint beta/chi errors.
        boot[draw] = observations[:, seed_indices[:, None], trajectory_indices, :].mean(axis=(1, 2))
    confidence = settings["confidence_level"]
    for index, control in enumerate(controls):
        signs = [r["sign_resolution"] for r in networks
                 if r["candidate_id"] == control["candidate_id"] and r["seed"] in paired]
        control.update(paired_networks=nseed, mean_beta=float(means[index, 0]), mean_chi=float(means[index, 1]),
            mean_retention=float(means[index, 2]), beta_interval=_interval(boot[:, index, 0], confidence),
            chi_interval=_interval(boot[:, index, 1], confidence),
            retention_interval=_interval(boot[:, index, 2], confidence),
            paired_network_sign_diagnostics=signs)
    for indices, dx, dy in _rectangles(controls):
        gx, gy, det = _gradients(means, indices, dx, dy)
        bgx, bgy, bdet = _gradients(boot, indices, dx, dy)
        interval = _interval(bdet, confidence)
        cell = dict(candidate_ids=[ids[i] for i in indices],
            order=["low_kappa_low_eta", "high_kappa_low_eta", "low_kappa_high_eta", "high_kappa_high_eta"],
            derivative_coordinates="log(kappa_act), log(eta_G)", determinant=float(det), determinant_interval=interval,
            status="finite_cell_discrepancy" if _resolved_sign(interval) else "zero_not_excluded",
            slope_by_direction={})
        for name, gradient, bootstrap_gradient in (("log_kappa", gx, bgx), ("log_eta", gy, bgy)):
            chi_interval = _interval(bootstrap_gradient[:, 1], confidence)
            resolved = bool(_resolved_sign(chi_interval))
            cell["slope_by_direction"][name] = dict(chi_derivative=float(gradient[1]), chi_derivative_interval=chi_interval,
                beta_derivative=float(gradient[0]), beta_derivative_interval=_interval(bootstrap_gradient[:, 0], confidence),
                slope=float(gradient[0] / gradient[1]) if resolved else None,
                slope_interval=_interval(bootstrap_gradient[:, 0] / bootstrap_gradient[:, 1], confidence) if resolved else None,
                status="resolved_denominator" if resolved else "unresolved_chi_derivative")
        report["finite_difference_cells"].append(cell)
    # Only physically axis-aligned control edges bracket an interpolated zero;
    # arbitrary combinations of unrelated controls are not a local crossing.
    edges = set()
    for indices, _, _ in _rectangles(controls):
        a, b, c, d = indices
        edges.update((min(i, j), max(i, j)) for i, j in ((a, b), (a, c), (b, d), (c, d)))
    for i, j in sorted(edges):
        left, right = controls[i], controls[j]
        si, sj = _resolved_sign(left["chi_interval"]), _resolved_sign(right["chi_interval"])
        if not si or si != -sj:
            continue
        # A narrow sampling interval cannot override the engine's finite-window
        # drift/orientation envelope or declared sign margin.  Require every
        # paired network at both endpoints to resolve the corresponding sign.
        sign_names = {1: "positive_diagnostic", -1: "negative_diagnostic"}
        if (any(sign != sign_names[si] for sign in left["paired_network_sign_diagnostics"])
                or any(sign != sign_names[sj] for sign in right["paired_network_sign_diagnostics"])):
            continue
        x, y = boot[:, i, 1], boot[:, j, 1]
        bracket = x * y < 0
        if bracket.mean() < confidence:
            continue
        bi, bj = boot[bracket, i, 0], boot[bracket, j, 0]
        beta_zero = bi - x[bracket] * (bj - bi) / (y[bracket] - x[bracket])
        interval = _interval(beta_zero, confidence)
        margin = settings["beta_boundary_tolerance"]
        within = interval[0] >= 1 - margin and interval[1] <= 1 + margin
        outside = interval[1] < 1 - margin or interval[0] > 1 + margin
        slope = (bj - bi) / (y[bracket] - x[bracket])
        report["zero_crossings"].append(dict(candidate_ids=[ids[i], ids[j]],
            bootstrap_bracket_fraction=float(bracket.mean()), interpolated_beta_at_zero_interval=interval,
            slope_interval=_interval(slope, confidence),
            alignment_status="within_declared_margin" if within else "outside_declared_margin" if outside else "unresolved",
            assumption="Linear interpolation along this finite control edge; no regularity or unique crossing is established."))
    cells = report["finite_difference_cells"]
    report["status"] = "preliminary_finite_chart_diagnostics" if cells else "unresolved"
    report["reason"] = ("Paired finite-difference compatibility diagnostics; zero in an interval is not an equivalence result."
                        if cells else "The selected controls contain no complete two-dimensional control cell.")
    if report["zero_crossings"]:
        report["boundary_reason"] = "Resolved mean-sign brackets permit interpolation checks; regularity, finite-window bias and the neighborhood-wide closure remain unresolved."
    return report


def _figures(report, records, output, dpi):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    measured = [r for r in records if r["status"] == "measured"]
    if not measured:
        return []
    candidates = sorted({r["candidate_id"] for r in measured})
    colors = {key: plt.get_cmap("turbo")(i / max(1, len(candidates) - 1))
              for i, key in enumerate(candidates)}
    paths = []
    legend_rows = math.ceil(len(colors) / 5)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.5 + .12 * legend_rows))
    for row in report["networks"]:
        if row["status"] != "measured":
            continue
        color, marker = colors[row["candidate_id"]], "o" if row["closure_eligible"] else "x"
        if _finite(row.get("matched_beta_mean_trajectory_fit")):
            axes[0].errorbar(row["late_exponent"], row["matched_beta_mean_trajectory_fit"],
                xerr=row.get("late_trajectory_se"), yerr=row.get("matched_beta_trajectory_se"),
                fmt=marker, color=color, alpha=.65, ms=4, lw=.6)
        if _finite(row.get("mean_retention_exponent")):
            axes[1].scatter(row["mean_retention_exponent"], row["late_exponent"], color=color, marker=marker, s=20)
    for row in measured:
        for trajectory in row["matched_spectrum"]["trajectories"]:
            if _finite(trajectory.get("beta_hat")):
                axes[2].scatter(trajectory["late_exponent"], trajectory["beta_hat"], color=colors[row["candidate_id"]], alpha=.35, s=9)
    for index in (0, 2):
        axes[index].axvline(0, color=".5", lw=.8)
        axes[index].axhline(1, color=".5", lw=.8, ls="--")
        axes[index].set(xlabel="Matched late conditional exponent χ", ylabel="Matched β̂")
    axes[0].set_title("Frozen networks (bars: trajectory SE)")
    axes[0].set_ylabel("Mean matched trajectory β̂")
    axes[2].set_title("Paired input trajectories")
    axes[2].set_ylabel("Matched trajectory β̂")
    axes[1].set(xlabel="Matched retention reference", ylabel="Late conditional exponent χ", title="Retention comparison")
    bounds = [v for row in report["networks"] for v in (row.get("mean_retention_exponent"), row.get("late_exponent")) if _finite(v)]
    if bounds:
        axes[1].plot([min(bounds), max(bounds)], [min(bounds), max(bounds)], color=".5", ls="--", lw=.8)
    for ax in axes:
        ax.ticklabel_format(axis="x", style="sci", scilimits=(-3, 3))
    axes[1].ticklabel_format(axis="y", style="sci", scilimits=(-3, 3))
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=color, markersize=4, label=candidate)
               for candidate, color in colors.items()]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .035),
               ncol=min(5, len(colors)), frameon=False, fontsize=6)
    fig.text(.5, .01, "×: convergence or spectral-fit qualification unresolved. Orientations are paired within input trajectories. No asymptotic or boundary claim.", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .09 + .03 * legend_rows, 1, 1))
    path = output / "exp3_lyapunov_extension.png"
    fig.savefig(path, dpi=dpi, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    paths.append(path)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3 + .12 * legend_rows))
    for row in measured:
        color = colors[row["candidate_id"]]
        points = row["convergence"]
        axes[0].plot([p["scored_steps"] for p in points], [p["late_exponent"] for p in points], color=color, alpha=.55, lw=.7, marker=".", ms=3)
        axes[1].plot([p["scored_steps"] for p in points], [p["paired_orientation_spread"] for p in points], color=color, alpha=.55, lw=.7, marker=".", ms=3)
    axes[0].set(xlabel="Scored input steps", ylabel="Late conditional exponent", title="Finite-window convergence", xscale="log")
    axes[1].set(xlabel="Scored input steps", ylabel="Paired orientation spread", title="Tangent alignment", xscale="log")
    axes[1].set_ylim(bottom=0)
    for ax in axes:
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 3))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .015),
               ncol=min(5, len(colors)), frameon=False, fontsize=6)
    fig.tight_layout(rect=(0, .06 + .035 * legend_rows, 1, 1))
    path = output / "exp3_lyapunov_extension_convergence.png"
    fig.savefig(path, dpi=dpi, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return paths + [path]


def analyze(source, output, *, dpi=600):
    source, output = Path(source).resolve(), Path(output).resolve()
    analysis_root = source / "analysis"
    dedicated_analysis = output == analysis_root or analysis_root in output.parents
    if (source == output or output in source.parents
            or (source in output.parents and not dedicated_analysis)):
        raise ValueError("analysis output must be disjoint from the measurement archive or inside its dedicated analysis directory")
    if not isinstance(dpi, int) or isinstance(dpi, bool) or dpi < 100:
        raise ValueError("dpi must be an integer of at least 100")
    plan, records, provenance = load_archive(source)
    protected = [plan.get("source"), (plan.get("development_evidence") or {}).get("archive")]
    for path in protected:
        if path:
            parent = resolve_navigation_path(path).resolve()
            if parent == output or parent in output.parents or output in parent.parents:
                raise ValueError("analysis output must be disjoint from all original parent archives")
    report = closure_assessment(plan, records)
    report.update(contract=ANALYSIS_CONTRACT, measurement_contract=CONTRACT,
                  stage=plan.get("stage"), protocol=plan.get("protocol"), optimizer_updates=0)
    marker = output / "lyapunov_extension_analysis_sources.json.gz"
    allowed = {marker.name, "lyapunov_extension_analysis.json.gz", "lyapunov_extension_networks.csv.gz",
               "exp3_lyapunov_extension.png", "exp3_lyapunov_extension_convergence.png"}
    if output.exists() and any(output.iterdir()):
        if not marker.is_file():
            raise ValueError("analysis requires an empty output or its own previous output")
        old = storage.read_json(marker)
        if old.get("contract") != ANALYSIS_CONTRACT or old.get("source") != str(source):
            raise ValueError("analysis output belongs to a different source")
        if old.get("source_sha256") != provenance["source_sha256"]:
            raise ValueError("analysis source archive changed; use a fresh output")
        if any(p.name not in allowed for p in output.iterdir()):
            raise ValueError("analysis output contains unrelated files")
    output.mkdir(parents=True, exist_ok=True)
    provenance.update(contract=ANALYSIS_CONTRACT, status="writing", dpi=dpi,
                      analysis_source_sha256=storage._sha_file(Path(__file__)))
    storage.atomic_write_json_gz(marker, provenance)
    paths = [output / "lyapunov_extension_analysis.json.gz", output / "lyapunov_extension_networks.csv.gz"]
    storage.atomic_write_json_gz(paths[0], report)
    storage.atomic_write_csv_gz(paths[1], report["networks"])
    paths += _figures(report, records, output, dpi)
    provenance.update(status="complete", artifact_sha256={p.name: storage._sha_file(p) for p in paths},
                      scope="Verified saved-data analysis; no training, model loading, driving replay or protocol tuning.")
    storage.atomic_write_json_gz(marker, provenance)
    return paths + [marker]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dpi", type=int, default=600)
    args = parser.parse_args(argv)
    print(json.dumps([str(path) for path in analyze(args.source, args.output, dpi=args.dpi)], indent=2))


if __name__ == "__main__":
    main()
