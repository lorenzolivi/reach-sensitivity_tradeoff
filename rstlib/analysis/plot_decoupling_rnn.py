"""Experiment 1 figure: decoupling, directional placement, and maintenance."""

from __future__ import annotations

from pathlib import Path
import math

from rstlib.core.protocol_versions import (
    EDGE_ATTENUATION_CERTIFICATE_VERSION,
    RESPONSE_PROTOCOL_VERSION,
    STATIONARITY_CALIBRATION_PROTOCOL_VERSION,
)
from rstlib.analysis.plotting import COLORS, DPI_COMPLEX, read_csv, read_json, save_png, style_axes
import matplotlib.pyplot as plt


def _finite(rows, key):
    return [r for r in rows if isinstance(r.get(key), (int, float)) and r[key] == r[key] and r[key] > 0]


def _isfinite(value) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def plot(results_dir: Path, fig_dir: Path, dpi: int | None = None) -> list[Path]:
    dpi = dpi or DPI_COMPLEX
    rows = read_csv(results_dir / "decoupling.csv")
    summary = read_json(results_dir / "summary.json")
    population_contract = summary.get(
        "stationarity_active_population_contract", {}
    )
    if not (
        int(summary.get("response_protocol_version", 0))
        == RESPONSE_PROTOCOL_VERSION
        and
        int(summary.get("edge_attenuation_certificate_version", 0))
        == EDGE_ATTENUATION_CERTIFICATE_VERSION
        and
        int(summary.get("stationarity_calibration_protocol_version", 0))
        == STATIONARITY_CALIBRATION_PROTOCOL_VERSION
        and population_contract.get("name") == "fixed_assessment_checkpoint_mask"
        and bool(population_contract.get("monitor_uses_frozen_mask", False))
    ):
        raise ValueError(
            "Experiment 1 artifacts rely on a superseded response, endpoint "
            "certificate, calibration population, or response-horizon contract "
            "and must be regenerated"
        )
    def split(estimand: str):
        key = f"{estimand}_valid"
        valid_rows = sorted(
            [row for row in rows if int(row.get(key, row.get("valid_point", 0))) == 1],
            key=lambda row: row["beta_hat"],
        )
        invalid_rows = sorted(
            [row for row in rows if int(row.get(key, row.get("valid_point", 0))) != 1],
            key=lambda row: row["beta_hat"],
        )
        return valid_rows, invalid_rows

    gain_valid, gain_invalid = split("gain")
    center_fisher_valid, center_fisher_invalid = split("center_fisher")
    sectional_fisher_valid, sectional_fisher_invalid = split("sectional_fisher")
    placement_valid, placement_invalid = split("placement")
    maintenance_valid, maintenance_invalid = split("maintenance")

    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.5), constrained_layout=True)
    ax_g, ax_place, ax_load = axes

    # (a) Local decoupling: directional response and the declared center-tail
    # Fisher section. Paired KL along eta_g is retained as a route diagnostic.
    center_fisher = _finite(center_fisher_valid, "fisher_center_tail")
    sectional_fisher = _finite(sectional_fisher_valid, "fisher_sectional")
    gain = _finite(gain_valid, "directional_gain")
    ax_i = ax_g.twinx()
    invalid_gain = _finite(gain_invalid, "directional_gain")
    invalid_center_fisher = _finite(
        center_fisher_invalid, "fisher_center_tail"
    )
    invalid_sectional_fisher = _finite(
        sectional_fisher_invalid, "fisher_sectional"
    )
    ax_g.scatter(
        [r["beta_hat"] for r in invalid_gain],
        [r["directional_gain"] for r in invalid_gain],
        marker="x", color=COLORS["steer"], alpha=0.35, label="failed validity gate",
    )
    ax_i.scatter(
        [r["beta_hat"] for r in invalid_center_fisher],
        [r["fisher_center_tail"] for r in invalid_center_fisher],
        marker="x", color=COLORS["boundary"], alpha=0.35,
    )
    ax_i.scatter(
        [r["beta_hat"] for r in invalid_sectional_fisher],
        [r["fisher_sectional"] for r in invalid_sectional_fisher],
        marker="x", color=COLORS["reach"], alpha=0.25,
    )
    ax_g.errorbar(
        [r["beta_hat"] for r in gain],
        [r["directional_gain"] for r in gain],
        yerr=[r.get("directional_gain_probe_std", float("nan")) for r in gain],
        fmt="o", ls="none", capsize=2, color=COLORS["steer"],
        label=r"directional gain $|\partial_{\eta_G}\beta|$",
    )
    low_beta_bounds = _finite([
        row for row in rows
        if row.get("edge_attenuation_endpoint_role")
        == "low_beta_broadening_edge"
        and int(row.get("edge_attenuation_bound_valid", 0)) == 1
    ], "directional_gain_simultaneous_upper_bound")
    high_beta_bounds = _finite([
        row for row in rows
        if row.get("edge_attenuation_endpoint_role") == "high_beta_reference"
        and int(row.get("edge_attenuation_bound_valid", 0)) == 1
    ], "directional_gain_simultaneous_lower_bound")
    if low_beta_bounds:
        ax_g.scatter(
            [row["beta_hat"] for row in low_beta_bounds],
            [row["directional_gain_simultaneous_upper_bound"] for row in low_beta_bounds],
            marker="v", s=62, facecolors="none", edgecolors=COLORS["steer"],
            linewidths=1.2, label="endpoint upper bound",
        )
    if high_beta_bounds:
        ax_g.scatter(
            [row["beta_hat"] for row in high_beta_bounds],
            [row["directional_gain_simultaneous_lower_bound"] for row in high_beta_bounds],
            marker="^", s=62, facecolors="none", edgecolors=COLORS["gray"],
            linewidths=1.2, label="reference lower bound",
        )
    ax_i.errorbar(
        [r["beta_hat"] for r in center_fisher],
        [r["fisher_center_tail"] for r in center_fisher],
        yerr=[r.get("center_fisher_probe_std", float("nan")) for r in center_fisher],
        fmt="s", ls="none", capsize=2, color=COLORS["boundary"],
        label=r"center-tail $\widehat{\mathcal{I}}_{\rm ctr}$",
    )
    reference = _finite(center_fisher_valid, "fisher_truncated_reference")
    if reference:
        ax_i.plot(
            [r["beta_hat"] for r in reference],
            [r["fisher_truncated_reference"] for r in reference],
            ls="--", color=COLORS["gray"], lw=1.2,
            label="truncated-Pareto reference",
        )
    if sectional_fisher:
        ax_i.scatter(
            [r["beta_hat"] for r in sectional_fisher],
            [r["fisher_sectional"] for r in sectional_fisher],
            marker="D", s=34, facecolors="none", edgecolors=COLORS["reach"],
            linewidths=1.0,
            label=r"$\eta_G$ paired-KL diagnostic",
        )
    canonical_section = [
        row for row in sectional_fisher
        if int(row.get("canonical_section_valid", 0)) == 1
    ]
    if canonical_section:
        ax_i.scatter(
            [r["beta_hat"] for r in canonical_section],
            [r["fisher_sectional"] for r in canonical_section],
            marker="o", s=72, facecolors="none", edgecolors=COLORS["gray"],
            linewidths=1.1, label="aligned sectional diagnostic",
        )
    for ax in (ax_g, ax_i):
        ax.set_yscale("log")
    ax_g.set_xlabel(r"emergent $\hat\beta$")
    ax_g.set_ylabel(r"$\eta_G$-directional sensitivity", color=COLORS["steer"])
    ax_i.set_ylabel("distributional sensitivity", color=COLORS["boundary"])
    ax_g.tick_params(axis="y", colors=COLORS["steer"])
    ax_i.tick_params(axis="y", colors=COLORS["boundary"])
    ax_g.set_title("(a) Directional and center-tail sensitivity", loc="left", weight="bold")
    handles_g, labels_g = ax_g.get_legend_handles_labels()
    handles_i, labels_i = ax_i.get_legend_handles_labels()
    ax_g.legend(handles_g + handles_i, labels_g + labels_i, frameon=False, fontsize=8)

    # (b) The same displacement cost in raw and logarithmic eta_G charts.
    effort = _finite(placement_valid, "placement_effort")
    invalid_effort = _finite(placement_invalid, "placement_effort")
    log_effort = _finite(placement_valid, "placement_effort_log_eta")
    invalid_log_effort = _finite(placement_invalid, "placement_effort_log_eta")
    ax_log_effort = ax_place.twinx()
    ax_place.scatter(
        [r["beta_hat"] for r in invalid_effort],
        [r["placement_effort"] for r in invalid_effort],
        marker="x", color=COLORS["steer"], alpha=0.35,
    )
    ax_place.plot([r["beta_hat"] for r in effort], [r["placement_effort"] for r in effort],
                  "o", color=COLORS["steer"], label=r"raw $\eta_G$ chart")
    ax_log_effort.scatter(
        [r["beta_hat"] for r in invalid_log_effort],
        [r["placement_effort_log_eta"] for r in invalid_log_effort],
        marker="x", color=COLORS["reach"], alpha=0.35,
    )
    ax_log_effort.plot(
        [r["beta_hat"] for r in log_effort],
        [r["placement_effort_log_eta"] for r in log_effort],
        "D", color=COLORS["reach"], label=r"$\log\eta_G$ chart",
    )
    ax_place.set_yscale("log")
    ax_log_effort.set_yscale("log")
    ax_place.set_xlabel(r"emergent $\hat\beta$")
    ax_place.set_ylabel(r"raw-chart effort $|\Delta\beta|/|\partial_{\eta_G}\beta|$")
    ax_log_effort.set_ylabel(
        r"log-chart effort $|\Delta\beta|/|\partial_{\log\eta_G}\beta|$",
        color=COLORS["reach"],
    )
    ax_log_effort.tick_params(axis="y", colors=COLORS["reach"])
    ax_place.set_title("(b) Linearized placement effort", loc="left", weight="bold")
    hp, lp = ax_place.get_legend_handles_labels()
    hs, ls = ax_log_effort.get_legend_handles_labels()
    ax_place.legend(hp + hs, lp + ls, frameon=False, fontsize=8)

    # (c) Fraction of KL tolerance consumed by controlled and native fluctuations.
    controlled = _finite(maintenance_valid, "maintenance_load")
    native = _finite(maintenance_valid, "native_maintenance_load")
    invalid_controlled = _finite(maintenance_invalid, "maintenance_load")
    invalid_native = _finite(maintenance_invalid, "native_maintenance_load")
    ax_load.scatter(
        [r["beta_hat"] for r in invalid_controlled],
        [r["maintenance_load"] for r in invalid_controlled],
        marker="x", color=COLORS["stability"], alpha=0.35,
    )
    ax_load.scatter(
        [r["beta_hat"] for r in invalid_native],
        [r["native_maintenance_load"] for r in invalid_native],
        marker="x", color=COLORS["boundary"], alpha=0.35,
    )
    ax_load.plot([r["beta_hat"] for r in controlled], [r["maintenance_load"] for r in controlled],
                 "o-", color=COLORS["stability"], lw=1.6, label="controlled perturbations")
    if native:
        ax_load.plot([r["beta_hat"] for r in native], [r["native_maintenance_load"] for r in native],
                     "s--", color=COLORS["boundary"], lw=1.2, label="native continuation")
    ax_load.axhline(1.0, color=COLORS["gray"], ls=":", lw=1.2, label="KL budget")
    ax_load.set_yscale("log")
    ax_load.set_xlabel(r"emergent $\hat\beta$")
    ax_load.set_ylabel(r"maintenance load $\mathcal{L}_{\rm maint}$")
    ax_load.set_title("(c) Stochastic maintenance", loc="left", weight="bold")
    ax_load.legend(frameon=False, fontsize=8)

    for ax in axes:
        style_axes(ax)
    p = summary.get("p_raw_eta_directional_gain", float("nan"))
    q = summary.get("q_maintenance_load", float("nan"))
    gamma = summary.get("gamma_center_tail", float("nan"))
    precision_fraction = summary.get(
        "response_probe_calibrated_fraction",
        summary.get("probe_precision_calibrated_fraction"),
    )
    precision_text = (
        f"pilots {100.0 * float(precision_fraction):.0f}% resolved"
        if _isfinite(precision_fraction) else "pilots unavailable"
    )
    route_supported = bool(
        summary.get("decoupling_pattern_supported", False)
        or summary.get("eta_g_route_pattern_supported", False)
        or summary.get("claim_status") in {
            "supported",  # Compatibility with an in-flight pre-clarification run.
            "eta_g_route_pattern_supported",
            "decoupling_pattern_supported",
        }
    )
    edge_status = summary.get("edge_attenuation_status", "unavailable")
    edge_text = f"edge bounds {edge_status.replace('_', ' ')}"
    if route_supported and _isfinite(gamma):
        p_text = rf"$p={p:.2f}$" if _isfinite(p) else "$p$ unresolved"
        q_text = rf"$q={q:.2f}$" if _isfinite(q) else "$q$ unresolved"
        basis = str(summary.get(
            "directional_attenuation_support_basis", "directional evidence"
        )).replace("_", " ")
        text = (
            rf"decoupling supported ({basis}): {p_text}, {q_text}, "
            rf"$\gamma_{{ctr}}={gamma:.2f}$; "
            f"maintenance {summary.get('maintenance_outcome', '?')}; "
            f"{precision_text}; {edge_text}"
        )
    else:
        actuator = summary.get("actuator_calibration", {})
        if actuator.get("calibrated", False):
            actuator_text = "actuator certified"
        elif summary.get("broadening_control_valid"):
            actuator_text = (
                "broadening ordered; actuator gate: "
                f"{actuator.get('status', 'unresolved')}"
            )
        else:
            actuator_text = f"actuator gate: {actuator.get('status', 'unresolved')}"
        text = (
            rf"$\eta_G$ route diagnostic: $G$ {len(gain_valid)}/{len(rows)}, "
            rf"$I_{{ctr}}$ {len(center_fisher_valid)}/{len(rows)}, "
            rf"$I_{{sec}}$ {len(sectional_fisher_valid)}/{len(rows)}, "
            rf"effort {len(placement_valid)}/{len(rows)}, "
            rf"maintenance {len(maintenance_valid)}/{len(rows)}; "
            f"{actuator_text}; {precision_text}; {edge_text}"
        )
    fig.suptitle("Experiment 1: directional response and spectral maintenance\n" + text,
                 fontsize=12, weight="bold")
    main_path = save_png(fig, fig_dir / "decoupling_rnn.png", dpi)

    # Stopping-time diagnostics are intentionally separate from the inferential
    # figure: they assess measurability under the declared computational budget.
    fig_eq, (ax_time, ax_censor) = plt.subplots(
        1, 2, figsize=(9.6, 4.1), constrained_layout=True
    )
    equilibrated = [
        row for row in rows
        if _isfinite(row.get("median_branch_equilibration_steps"))
    ]
    censored = [
        row for row in rows
        if _isfinite(row.get("median_branch_censoring_steps"))
    ]
    if equilibrated:
        ax_time.scatter(
            [row["beta_hat"] for row in equilibrated],
            [row["median_branch_equilibration_steps"] for row in equilibrated],
            marker="o", color=COLORS["stability"], label="confirmed equilibration",
        )
    if censored:
        ax_time.scatter(
            [row["beta_hat"] for row in censored],
            [row["median_branch_censoring_steps"] for row in censored],
            marker="x", color=COLORS["boundary"],
            label="right-censoring time",
        )
    ax_time.set_xlabel(r"emergent $\hat\beta$")
    ax_time.set_ylabel("continuation updates")
    ax_time.set_title("(a) Equilibration-time diagnostic", loc="left", weight="bold")
    handles, labels = ax_time.get_legend_handles_labels()
    if handles:
        ax_time.legend(handles, labels, frameon=False, fontsize=8)

    censor_rows = [
        row for row in rows
        if _isfinite(row.get("branch_censoring_fraction"))
    ]
    ax_censor.scatter(
        [row["eta_g"] for row in censor_rows],
        [row["branch_censoring_fraction"] for row in censor_rows],
        color=COLORS["boundary"], marker="s",
    )
    ax_censor.set_xscale("log")
    ax_censor.set_ylim(-0.05, 1.05)
    ax_censor.set_xlabel(r"broadening control $\eta_G$")
    ax_censor.set_ylabel("right-censored branch fraction")
    ax_censor.set_title("(b) Budget-limited measurability", loc="left", weight="bold")
    for axis in (ax_time, ax_censor):
        style_axes(axis)
    fig_eq.suptitle(
        "Response-branch equilibration diagnostics\n"
        "stopping-rule dependent; not interpreted as critical slowing down",
        fontsize=11, weight="bold",
    )
    diagnostic_path = save_png(
        fig_eq, fig_dir / "decoupling_equilibration_rnn.png", dpi
    )
    return [main_path, diagnostic_path]
