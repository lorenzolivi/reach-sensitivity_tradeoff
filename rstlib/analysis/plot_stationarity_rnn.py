"""Baseline stationarity and finite-width calibration figure."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from rstlib.core.protocol_versions import STATIONARITY_CALIBRATION_PROTOCOL_VERSION
from rstlib.analysis.plotting import (
    COLORS,
    DPI_COMPLEX,
    read_csv,
    read_json,
    save_png,
    style_axes,
)


def plot(results_dir: Path, fig_dir: Path, dpi: int | None = None) -> list[Path]:
    dpi = dpi or DPI_COMPLEX
    points = read_csv(results_dir / "stationarity_points.csv")
    trajectories = read_csv(results_dir / "stationarity_trajectories.csv")
    summary = read_json(results_dir / "summary.json")
    config = read_json(results_dir / "resolved_config.json")
    population_contract = summary.get("active_population_contract", {})
    if not (
        int(summary.get("calibration_protocol_version", 0))
        == STATIONARITY_CALIBRATION_PROTOCOL_VERSION
        and population_contract.get("name") == "fixed_assessment_checkpoint_mask"
        and bool(population_contract.get("monitor_uses_frozen_mask", False))
    ):
        raise ValueError(
            "calibration artifacts predate the current fixed-population and "
            "matched-horizon protocol and must be regenerated"
        )
    widths = sorted({int(row["hidden_size"]) for row in points})
    palette = [COLORS["reach"], COLORS["steer"], COLORS["stability"], COLORS["boundary"]]

    fig, axes = plt.subplots(2, 2, figsize=(10.8, 8.0), constrained_layout=True)
    ax_beta, ax_stationary, ax_mixing, ax_resolution = axes.ravel()
    for index, width in enumerate(widths):
        color = palette[index % len(palette)]
        rows = sorted(
            [row for row in points if int(row["hidden_size"]) == width],
            key=lambda row: row["eta_g"],
        )
        ax_beta.errorbar(
            [row["eta_g"] for row in rows],
            [row["beta_hat_mean"] for row in rows],
            yerr=[row["beta_hat_std"] for row in rows],
            marker="o", capsize=2, lw=1.3, color=color, label=rf"$H={width}$",
        )
        qualified = [row for row in rows if int(row["qualified"]) == 1]
        ax_beta.scatter(
            [row["eta_g"] for row in qualified],
            [row["beta_hat_mean"] for row in qualified],
            s=75, facecolors="none", edgecolors=color, linewidths=1.8,
        )
        ax_mixing.plot(
            [row["beta_hat_mean"] for row in rows],
            [row["median_beta_mixing_updates"] for row in rows],
            marker="o", lw=1.2, color=color, label=rf"$H={width}$",
        )
    ax_beta.axhline(
        1.0, color=COLORS["gray"], ls=":", lw=1.1,
        label=r"broad-side boundary $\widehat{\beta}=1$",
    )

    selected = max(widths)
    selected_points = sorted(
        [row for row in points if int(row["hidden_size"]) == selected],
        key=lambda row: row["eta_g"],
    )
    ax_stationary.plot(
        [row["eta_g"] for row in selected_points],
        [row["stationary_replica_fraction"] for row in selected_points],
        "o-", color=COLORS["stability"], label="native-null stationary",
    )
    ax_stationary.plot(
        [row["eta_g"] for row in selected_points],
        [row["resolved_replica_fraction"] for row in selected_points],
        "s--", color=COLORS["boundary"], label=r"resolved $\hat\beta$",
    )
    if all("broad_side_replica_fraction" in row for row in selected_points):
        ax_stationary.plot(
            [row["eta_g"] for row in selected_points],
            [row["broad_side_replica_fraction"] for row in selected_points],
            "^-.", color=COLORS["steer"], label=r"$0<\hat\beta<1$",
        )
    if all("rank_valid_replica_fraction" in row for row in selected_points):
        ax_stationary.plot(
            [row["eta_g"] for row in selected_points],
            [row["rank_valid_replica_fraction"] for row in selected_points],
            "v--", color=COLORS["gray"], label="effective-rank admissible",
        )
    if all("lambda_valid_replica_fraction" in row for row in selected_points):
        ax_stationary.plot(
            [row["eta_g"] for row in selected_points],
            [row["lambda_valid_replica_fraction"] for row in selected_points],
            "P--", color=COLORS["boundary"],
            label=r"bounded $\Lambda_+/\Lambda_-$",
        )
    ax_stationary.plot(
        [row["eta_g"] for row in selected_points],
        [row["joint_valid_replica_fraction"] for row in selected_points],
        "D:", color=COLORS["reach"], label="jointly admissible",
    )
    ax_stationary.axhline(
        float(summary.get("replica_qualification_contract", {}).get(
            "required_fraction", config["min_stationary_replica_fraction"]
        )),
        color=COLORS["gray"], ls=":", lw=1.0,
        label="required fraction",
    )

    selected_trajectories = [
        row for row in trajectories if int(row["hidden_size"]) == selected
    ]
    ax_resolution.scatter(
        [row["eta_g"] for row in selected_trajectories],
        [row["beta_ci_relative_width"] for row in selected_trajectories],
        c=[COLORS["stability"] if int(row["resolved_beta"]) else COLORS["boundary"]
           for row in selected_trajectories],
        alpha=0.75,
    )

    ax_beta.set_xscale("log")
    ax_beta.set_xlabel(r"broadening control $\eta_G$")
    ax_beta.set_ylabel(r"stationary-window $\hat\beta$")
    ax_beta.set_title("(a) Width and control response", loc="left", weight="bold")
    ax_beta.legend(frameon=False)

    ax_stationary.set_xscale("log")
    ax_stationary.set_ylim(-0.05, 1.05)
    ax_stationary.set_xlabel(r"broadening control $\eta_G$")
    ax_stationary.set_ylabel("replica fraction")
    ax_stationary.set_title(
        rf"(b) Late-training qualification at $H={selected}$", loc="left", weight="bold"
    )
    ax_stationary.legend(frameon=False, fontsize=8)

    ax_mixing.set_yscale("log")
    ax_mixing.set_xlabel(r"stationary-window $\hat\beta$")
    ax_mixing.set_ylabel(r"$\hat\beta$ mixing scale (updates)")
    ax_mixing.set_title("(c) Finite-window mixing diagnostic", loc="left", weight="bold")
    ax_mixing.legend(frameon=False, fontsize=8)

    ax_resolution.axhline(
        float(config["max_beta_ci_relative_width"]),
        color=COLORS["gray"], ls=":", label="resolution threshold",
    )
    ax_resolution.set_xscale("log")
    ax_resolution.set_yscale("log")
    ax_resolution.set_xlabel(r"broadening control $\eta_G$")
    ax_resolution.set_ylabel(r"relative bootstrap width of $\hat\beta$")
    ax_resolution.set_title("(d) Finite-width resolution", loc="left", weight="bold")
    ax_resolution.legend(frameon=False, fontsize=8)

    for axis in axes.ravel():
        style_axes(axis)
    purpose = summary.get("calibration_purpose", "response_gate")
    show_rank_diagnostic = bool(selected_trajectories)
    if purpose == "rank_transition":
        verdict = "isolated rank-transition diagnostic; never a response gate"
    elif summary.get("ready_for_inferential_response", summary["ready_for_response"]):
        verdict = "inferential response gate passed"
    elif summary.get("ready_for_diagnostic_response", False):
        verdict = (
            "pipeline diagnostic available at "
            rf"$H={summary['diagnostic_hidden_size']}$; inferential gate blocked"
        )
    else:
        verdict = summary["status"].replace("_", " ")
    headline = (
        "Experiment 1 isolated rank-transition diagnostic"
        if purpose == "rank_transition"
        else "Experiment 1 late-training calibration"
    )
    fig.suptitle(
        f"{headline}\n"
        f"{verdict} (not decoupling evidence)",
        fontsize=12, weight="bold",
    )
    paths = [save_png(fig, fig_dir / "stationarity_calibration_rnn.png", dpi)]

    if show_rank_diagnostic:
        fig_rank, (ax_coordinate, ax_rank) = plt.subplots(
            1, 2, figsize=(10.8, 4.2), constrained_layout=True
        )
        eta_values = sorted({float(row["eta_g"]) for row in selected_trajectories})
        beta_medians, rank_medians = [], []
        for eta_g in eta_values:
            rows = [
                row for row in selected_trajectories
                if np.isclose(float(row["eta_g"]), eta_g)
            ]
            beta_values = np.asarray([row["beta_hat"] for row in rows], dtype=float)
            rank_values = np.asarray([row["effective_rank"] for row in rows], dtype=float)
            beta_medians.append(float(np.median(beta_values)))
            rank_medians.append(float(np.median(rank_values)))
            ax_coordinate.scatter(
                np.full(beta_values.size, eta_g), beta_values,
                color=COLORS["reach"], alpha=0.60, s=28,
            )
            ax_rank.scatter(
                np.full(rank_values.size, eta_g), rank_values,
                color=COLORS["steer"], alpha=0.65, s=28,
            )
        ax_coordinate.plot(
            eta_values, beta_medians, "o-", color=COLORS["boundary"],
            lw=1.4, label="replica median",
        )
        ax_rank.plot(
            eta_values, rank_medians, "o-", color=COLORS["boundary"],
            lw=1.4, label="replica median",
        )
        ax_coordinate.axhline(1.0, color=COLORS["gray"], ls=":", lw=1.1)
        ax_rank.axhline(
            float(config["min_effective_rank"]), color=COLORS["gray"],
            ls=":", lw=1.2, label="declared rank floor",
        )
        for axis in (ax_coordinate, ax_rank):
            axis.set_xscale("log")
            axis.set_xlabel(r"broadening control $\eta_G$")
            axis.legend(frameon=False, fontsize=8)
            style_axes(axis)
        ax_coordinate.set_ylabel(r"late-training $\widehat{\beta}$")
        ax_coordinate.set_title("(a) Spectral coordinate by replica", loc="left", weight="bold")
        ax_rank.set_ylabel("effective representation rank")
        ax_rank.set_title("(b) Rank distribution by replica", loc="left", weight="bold")
        rank_context = (
            "isolated rank-transition run"
            if purpose == "rank_transition"
            else "response-calibration ladder"
        )
        fig_rank.suptitle(
            rf"Task- and threshold-dependent rank diagnostic at $H={selected}$"
            f"\n{rank_context}; not sensitivity-decoupling evidence",
            fontsize=11, weight="bold",
        )
        paths.append(save_png(fig_rank, fig_dir / "rank_transition_rnn.png", dpi))

    fisher_path = results_dir / "fisher_instrument_calibration.csv"
    if fisher_path.exists():
        fisher_rows = read_csv(fisher_path)
        if fisher_rows:
            fig_fisher, fisher_axes = plt.subplots(
                1, 3, figsize=(14.2, 4.2), constrained_layout=True
            )
            ax_estimate, ax_ratio, ax_fit = fisher_axes
            eta = np.asarray([row["eta_g"] for row in fisher_rows], dtype=float)
            estimated = np.asarray([
                row["estimated_fisher"] for row in fisher_rows
            ], dtype=float)
            reference = np.asarray([
                row["reference_fisher"] for row in fisher_rows
            ], dtype=float)
            ratio = np.asarray([
                row["estimated_to_reference_ratio"] for row in fisher_rows
            ], dtype=float)
            r_squared = np.asarray([
                row["fit_r_squared"] for row in fisher_rows
            ], dtype=float)
            noise = np.asarray([
                row["fit_noise_fraction"] for row in fisher_rows
            ], dtype=float)
            qualified = np.asarray([
                int(row["qualified"]) == 1 for row in fisher_rows
            ], dtype=bool)
            for mask, marker, label in (
                (qualified, "o", "qualified replicate"),
                (~qualified, "x", "failed instrument gate"),
            ):
                if not np.any(mask):
                    continue
                ax_estimate.scatter(
                    eta[mask], estimated[mask], marker=marker,
                    color=COLORS["stability"] if marker == "o" else COLORS["boundary"],
                    alpha=0.75, label=label,
                )
                ax_ratio.scatter(
                    eta[mask], ratio[mask], marker=marker,
                    color=COLORS["stability"] if marker == "o" else COLORS["boundary"],
                    alpha=0.75,
                )
                ax_fit.scatter(
                    r_squared[mask], noise[mask], marker=marker,
                    color=COLORS["stability"] if marker == "o" else COLORS["boundary"],
                    alpha=0.75,
                )
            order = np.argsort(eta)
            ax_estimate.plot(
                eta[order], reference[order], "--", color=COLORS["boundary"],
                lw=1.2, label="exact actuator-family reference",
            )
            factor = float(config["fisher_instrument_max_reference_factor"])
            ax_ratio.axhline(1.0, color=COLORS["gray"], ls=":", lw=1.1)
            ax_ratio.axhspan(
                1.0 / factor, factor, color=COLORS["stability"], alpha=0.10,
                label="declared agreement band",
            )
            ax_fit.axvline(
                float(config["fisher_instrument_min_r_squared"]),
                color=COLORS["gray"], ls=":", lw=1.1,
            )
            ax_fit.axhline(
                float(config["fisher_instrument_max_noise_fraction"]),
                color=COLORS["gray"], ls=":", lw=1.1,
            )
            for axis in (ax_estimate, ax_ratio):
                axis.set_xscale("log")
                axis.set_xlabel(r"broadening control $\eta_G$")
            ax_estimate.set_ylabel("sectional Fisher estimate")
            ax_estimate.set_title("(a) Known-law recovery", loc="left", weight="bold")
            ax_estimate.legend(frameon=False, fontsize=8)
            ax_ratio.set_ylabel("estimated / reference Fisher")
            ax_ratio.set_yscale("log")
            ax_ratio.set_title("(b) Multiplicative accuracy", loc="left", weight="bold")
            ax_ratio.legend(frameon=False, fontsize=8)
            ax_fit.set_xlabel(r"quadratic-fit $R^2$")
            ax_fit.set_ylabel("fitted KL-floor fraction")
            ax_fit.set_title("(c) Resolution diagnostics", loc="left", weight="bold")
            for axis in fisher_axes:
                style_axes(axis)
            instrument = summary.get("fisher_instrument_calibration", {})
            slope_error = instrument.get("log_slope_error")
            slope_text = (
                rf"cross-control log-slope error $={float(slope_error):.3f}$"
                if slope_error is not None and np.isfinite(float(slope_error))
                else "cross-control slope gate not applicable"
            )
            fig_fisher.suptitle(
                "Finite-sample Fisher-instrument calibration\n"
                f"{slope_text}; optimizer-off known-law check only",
                fontsize=11, weight="bold",
            )
            paths.append(save_png(
                fig_fisher,
                fig_dir / "fisher_instrument_calibration_rnn.png",
                dpi,
            ))

    frozen_path = results_dir / "stationarity_frozen_ablation.csv"
    if frozen_path.exists():
        frozen = read_csv(frozen_path)
        if frozen:
            fig_control, (ax_frozen, ax_reference, ax_closure) = plt.subplots(
                1, 3, figsize=(14.2, 4.2), constrained_layout=True
            )
            eta = np.asarray([row["eta_g"] for row in frozen], dtype=float)
            trained_gelr_beta = np.asarray([
                row.get("trained_gelr_beta_hat", row.get("trained_beta_hat", np.nan))
                for row in frozen
            ], dtype=float)
            frozen_gelr_beta = np.asarray([
                row.get("frozen_gelr_beta_hat", row.get("frozen_beta_hat", np.nan))
                for row in frozen
            ], dtype=float)
            frozen_gate_beta = np.asarray([
                row.get("frozen_gate_beta_hat", np.nan) for row in frozen
            ], dtype=float)
            far_tail_gate_beta = np.asarray([
                row.get(
                    "far_tail_gate_beta",
                    row.get("far_tail_drift_diffusion_beta", np.nan),
                )
                for row in frozen
            ], dtype=float)
            gate_estimator_beta = np.asarray([
                row.get(
                    "gate_estimator_reference_beta",
                    row.get("estimator_reference_beta", np.nan),
                )
                for row in frozen
            ], dtype=float)
            frozen_stationary = np.asarray([
                int(row["stationary"]) == 1 for row in frozen
            ], dtype=bool)
            reference_compatible = np.asarray([
                int(row["actuator_reference_compatible"]) == 1 for row in frozen
            ], dtype=bool)
            reference_ks = np.asarray([
                row.get("reference_block_ks_max", row["actuator_reference_ks"])
                for row in frozen
            ], dtype=float)
            ax_frozen.scatter(
                eta, trained_gelr_beta, marker="o", color=COLORS["reach"],
                alpha=0.75, label=r"trained dynamic transport/GELR",
            )
            if np.any(np.isfinite(frozen_gelr_beta)):
                ax_frozen.scatter(
                    eta, frozen_gelr_beta, marker="x", color=COLORS["gray"],
                    alpha=0.8,
                    label=r"optimizer-off dynamic transport/GELR (descriptive)",
                )
            gate_resolved = np.isfinite(frozen_gate_beta)
            if np.any(frozen_stationary & gate_resolved):
                ax_frozen.scatter(
                    eta[frozen_stationary & gate_resolved],
                    frozen_gate_beta[frozen_stationary & gate_resolved],
                    marker="s", color=COLORS["stability"], alpha=0.8,
                    label=r"optimizer-off gate $\Gamma$ (reference-compatible)",
                )
            if np.any(~frozen_stationary & gate_resolved):
                ax_frozen.scatter(
                    eta[~frozen_stationary & gate_resolved],
                    frozen_gate_beta[~frozen_stationary & gate_resolved],
                    marker="s", facecolors="none", edgecolors=COLORS["boundary"],
                    linewidths=1.4, label=r"optimizer-off gate $\Gamma$ (mismatch)",
                )
            order = np.argsort(eta)
            if np.all(np.isfinite(gate_estimator_beta)):
                ax_frozen.plot(
                    eta[order], gate_estimator_beta[order], "-",
                    color=COLORS["stability"], lw=1.3,
                    label=r"gate-reference estimator chart",
                )
            ax_frozen.plot(
                eta[order], far_tail_gate_beta[order], "--",
                color=COLORS["boundary"], lw=1.2,
                label=r"gate-law far-tail exponent $\kappa/\eta_G$",
            )
            ax_frozen.set_xscale("log")
            ax_frozen.set_xlabel(r"broadening control $\eta_G$")
            ax_frozen.set_ylabel(r"tail-exponent estimate $\hat\beta$")
            ax_frozen.set_title(
                "(a) Coordinate-aware optimizer-off control", loc="left", weight="bold"
            )
            ax_frozen.legend(frameon=False, fontsize=8)

            if np.any(reference_compatible):
                ax_reference.scatter(
                    eta[reference_compatible], reference_ks[reference_compatible],
                    marker="o", color=COLORS["stability"],
                    label="reference-compatible",
                )
            if np.any(~reference_compatible):
                ax_reference.scatter(
                    eta[~reference_compatible], reference_ks[~reference_compatible],
                    marker="o", facecolors="none", edgecolors=COLORS["boundary"],
                    linewidths=1.4, label="reference-mismatch",
                )
            ax_reference.axhline(
                float(config["max_frozen_actuator_ks"]),
                color=COLORS["gray"], ls=":", lw=1.2,
                label="pre-registered threshold",
            )
            ax_reference.set_xscale("log")
            ax_reference.set_xlabel(r"broadening control $\eta_G$")
            ax_reference.set_ylabel("maximum blockwise KS distance")
            ax_reference.set_title(
                "(b) Actuator stationary-law check", loc="left", weight="bold"
            )
            ax_reference.legend(frameon=False, fontsize=8)

            closure_points = [
                row for row in selected_points
                if np.isfinite(float(row.get("empirical_closure_beta_mean", np.nan)))
            ]
            if closure_points:
                closure_eta = np.asarray([
                    row["eta_g"] for row in closure_points
                ], dtype=float)
                measured = np.asarray([
                    row["beta_hat_mean"] for row in closure_points
                ], dtype=float)
                measured_std = np.asarray([
                    row["beta_hat_std"] for row in closure_points
                ], dtype=float)
                empirical_root = np.asarray([
                    row["empirical_closure_beta_mean"] for row in closure_points
                ], dtype=float)
                actuator_root = np.asarray([
                    row.get(
                        "actuator_far_tail_beta",
                        float(config["kappa_act"]) / float(row["eta_g"]),
                    )
                    for row in closure_points
                ], dtype=float)
                order = np.argsort(closure_eta)
                ax_closure.errorbar(
                    closure_eta, measured, yerr=measured_std, marker="o",
                    capsize=2, color=COLORS["reach"], label=r"trained GELR $\hat\beta$",
                )
                ax_closure.plot(
                    closure_eta[order], empirical_root[order], "s--",
                    color=COLORS["steer"], label="empirical residual-closure root",
                )
                ax_closure.plot(
                    closure_eta[order], actuator_root[order], ":",
                    color=COLORS["boundary"], label=r"actuator far-tail $\kappa/\eta_G$",
                )
                ax_closure.fill_between(
                    closure_eta[order], actuator_root[order], measured[order],
                    color=COLORS["reach"], alpha=0.10,
                )
            ax_closure.set_xscale("log")
            ax_closure.set_xlabel(r"broadening control $\eta_G$")
            ax_closure.set_ylabel(r"spectral exponent")
            ax_closure.set_title(
                "(c) Trained-actuator spectral gap",
                loc="left", weight="bold"
            )
            if closure_points:
                ax_closure.legend(frameon=False, fontsize=8)
            for axis in (ax_frozen, ax_reference, ax_closure):
                style_axes(axis)
            fig_control.suptitle(
                "Actuator and empirical-closure diagnostics\n"
                "optimizer-off differences are descriptive, not jump attribution",
                fontsize=11, weight="bold",
            )
            paths.append(save_png(
                fig_control,
                fig_dir / "stationarity_closure_diagnostics_rnn.png",
                dpi,
            ))
    return paths
