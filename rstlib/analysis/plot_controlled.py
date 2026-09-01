"""Unified Experiment 2 figures from persisted controlled-RNN artifacts."""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from rstlib.analysis.plotting import (
    COLORS,
    DPI_COMPLEX,
    read_csv,
    read_json,
    save_png,
    style_axes,
)


def _finite_rows(rows, *keys):
    return [
        row for row in rows
        if all(isinstance(row.get(key), (int, float)) and math.isfinite(row[key]) for key in keys)
    ]


def _plot_navigation(results_dir: Path, fig_dir: Path, summary: dict, dpi: int) -> Path:
    aggregates = read_csv(results_dir / "controlled_target_aggregates.csv")
    requirements = read_csv(results_dir / "controlled_navigation_requirements.csv")
    front = _finite_rows(aggregates, "fisher_stability", "reach", "beta_hat")
    if not front:
        front = _finite_rows(aggregates, "fisher_stability_reference", "reach", "beta_hat")
        for row in front:
            row["fisher_stability"] = row["fisher_stability_reference"]
        reference_only = True
    else:
        reference_only = False
    if not front:
        raise FileNotFoundError("no finite controlled front points to plot")

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.6), constrained_layout=True)
    ax_front, ax_task, ax_scaling = axes

    valid = [row for row in front if int(row.get("common_feasible", 0)) == 1]
    invalid = [row for row in front if int(row.get("common_feasible", 0)) != 1]
    if invalid:
        ax_front.scatter(
            [row["fisher_stability"] for row in invalid],
            [row["reach"] for row in invalid],
            marker="x", s=38, color=COLORS["gray"], label="diagnostic",
        )
    scatter_rows = valid or front
    scatter = ax_front.scatter(
        [row["fisher_stability"] for row in scatter_rows],
        [row["reach"] for row in scatter_rows],
        c=[row["beta_hat"] for row in scatter_rows], cmap="viridis", s=52,
        edgecolor="white", linewidth=0.5, zorder=3, label="common feasible",
    )
    for requirement in requirements:
        marker = "o" if int(requirement.get("expected_feasible", 0)) else "X"
        if not int(requirement.get("classification_resolved", 0)):
            color = COLORS["gray"]
        else:
            color = (
                COLORS["steer"]
                if int(requirement.get("classification_correct", 0))
                else COLORS["boundary"]
            )
        ax_front.scatter(
            requirement["minimum_fisher_stability"], requirement["minimum_reach"],
            marker=marker, s=70, facecolor="none", edgecolor=color, linewidth=1.5,
        )
        ax_front.annotate(
            str(requirement.get("name", "requirement")),
            (requirement["minimum_fisher_stability"], requirement["minimum_reach"]),
            xytext=(4, 4), textcoords="offset points", fontsize=7.5, color=color,
        )
    fig.colorbar(scatter, ax=ax_front, fraction=0.046, pad=0.02).set_label(r"measured $\hat\beta$")
    ax_front.set_xlabel(r"empirical Fisher stability $\widehat{\mathcal{S}}_{\mathrm{F}}=1/\widehat{\mathcal{I}}$")
    ax_front.set_ylabel(r"reach $\widehat{\mathcal{R}}_N=\log\widehat{\mathcal{H}}_N$")
    ax_front.set_title("A  Navigable constrained front", loc="left", fontsize=10.5, weight="bold")
    if reference_only:
        ax_front.text(
            0.03, 0.04, "empirical curvature unresolved\nanalytic finite-support reference shown",
            transform=ax_front.transAxes, fontsize=7.5, color=COLORS["boundary"],
        )
    style_axes(ax_front)

    task_rows = _finite_rows(aggregates, "beta_hat", "task_score")
    ax_task.plot(
        [row["beta_hat"] for row in task_rows],
        [row["task_score"] for row in task_rows],
        marker="o", ms=4.5, lw=1.8, color=COLORS["stability"],
    )
    if task_rows:
        best = max(row["task_score"] for row in task_rows)
        margin = float(requirements[0].get("task_noninferiority_margin", 0.04)) if requirements else 0.04
        ax_task.axhspan(best - margin, best, color=COLORS["band"], alpha=0.8, lw=0)
    ax_task.axvline(1.0, color=COLORS["gray"], ls=":", lw=1.0)
    ax_task.set_xlabel(r"measured $\hat\beta$")
    ax_task.set_ylabel(r"held-out base-task $R^2$")
    ax_task.set_title("B  Task performance", loc="left", fontsize=10.5, weight="bold")
    style_axes(ax_task)

    scaling = [row for row in valid if row["beta_hat"] > 0.0]
    if scaling:
        ax_scaling.scatter(
            [1.0 / row["beta_hat"] for row in scaling],
            [row["reach"] for row in scaling],
            c=[row["beta_hat"] for row in scaling], cmap="viridis", s=48,
            edgecolor="none", zorder=3,
        )
    else:
        ax_scaling.text(
            0.5, 0.5, "no point passed all front gates",
            transform=ax_scaling.transAxes, ha="center", va="center",
            fontsize=8.5, color=COLORS["gray"],
        )
    measured = summary.get("inv_beta_horizon_slope")
    if measured is not None and len(scaling) >= 2:
        x = np.asarray([1.0 / row["beta_hat"] for row in scaling], dtype=float)
        y = np.asarray([row["reach"] for row in scaling], dtype=float)
        center_x, center_y = float(np.mean(x)), float(np.mean(y))
        line_x = np.asarray([float(np.min(x)), float(np.max(x))])
        ax_scaling.plot(
            line_x, center_y + float(measured) * (line_x - center_x),
            color=COLORS["reach"], lw=2.0,
            label=f"measured slope = {float(measured):.3f}",
        )
    ax_scaling.set_xlabel(r"$1/\hat\beta$")
    ax_scaling.set_ylabel(r"$\widehat{\mathcal{R}}_N$")
    ax_scaling.set_title("C  Reach ordering", loc="left", fontsize=10.5, weight="bold")
    if measured is not None:
        ax_scaling.legend(frameon=False, fontsize=8)
    style_axes(ax_scaling)

    fig.suptitle(
        f"Experiment 2A: controlled navigation ({summary.get('module_2a_status', 'unresolved')})",
        x=0.01, ha="left", fontsize=12, weight="bold",
    )
    return save_png(fig, fig_dir / "exp2_navigation.png", dpi)


def _plot_boundaries(results_dir: Path, fig_dir: Path, summary: dict, dpi: int) -> Path:
    fim = read_csv(results_dir / "controlled_fim_points.csv")
    lyapunov = read_csv(results_dir / "controlled_lyapunov.csv")
    fig, (ax_fim, ax_lyap) = plt.subplots(1, 2, figsize=(12.0, 4.6), constrained_layout=True)

    resolved_fim = [
        row for row in _finite_rows(fim, "beta_hat", "log_determinant")
        if int(row.get("resolved", 0)) == 1
    ]
    unresolved_fim = [
        row for row in _finite_rows(fim, "beta_hat", "log_determinant")
        if int(row.get("resolved", 0)) != 1
    ]
    if unresolved_fim:
        ax_fim.scatter(
            [row["beta_hat"] for row in unresolved_fim],
            [row["log_determinant"] for row in unresolved_fim],
            marker="x", color=COLORS["gray"], s=38, label="unresolved",
        )
    if resolved_fim:
        ax_fim.scatter(
            [row["beta_hat"] for row in resolved_fim],
            [row["log_determinant"] for row in resolved_fim],
            color=COLORS["stability"], s=48, label="instrument-valid",
        )
    elif not unresolved_fim:
        ax_fim.text(
            0.5, 0.5, "no FIM target was measured",
            transform=ax_fim.transAxes, ha="center", va="center",
            fontsize=8.5, color=COLORS["gray"],
        )
    slope = summary.get("control_fim_logdet_beta_slope")
    if slope is not None and len(resolved_fim) >= 2:
        x = np.asarray([row["beta_hat"] for row in resolved_fim], dtype=float)
        y = np.asarray([row["log_determinant"] for row in resolved_fim], dtype=float)
        line_x = np.asarray([float(np.min(x)), float(np.max(x))])
        ax_fim.plot(
            line_x,
            float(np.mean(y)) + float(slope) * (line_x - float(np.mean(x))),
            color=COLORS["boundary"], lw=1.8,
            label=f"slope = {float(slope):.3f}",
        )
    ax_fim.set_xlabel(r"measured $\hat\beta$")
    ax_fim.set_ylabel(r"$\log\det\widehat F_{\xi}$")
    ax_fim.set_title("A  Fisher boundary reduction", loc="left", fontsize=10.5, weight="bold")
    handles, labels = ax_fim.get_legend_handles_labels()
    if handles:
        ax_fim.legend(frameon=False, fontsize=8)
    style_axes(ax_fim)

    valid_lyap = [
        row for row in _finite_rows(lyapunov, "beta_hat", "lyapunov_exponent", "standard_error")
        if int(row.get("converged", 0)) == 1 and int(row.get("placement_valid", 0)) == 1
    ]
    if valid_lyap:
        ax_lyap.errorbar(
            [row["beta_hat"] for row in valid_lyap],
            [row["lyapunov_exponent"] for row in valid_lyap],
            yerr=[row["standard_error"] for row in valid_lyap],
            fmt="o", ms=4.5, color=COLORS["reach"], ecolor=COLORS["gray"],
            capsize=2, lw=1.0,
        )
    crossing = summary.get("lyapunov_crossing", {})
    band = crossing.get("equivalence_band")
    if band:
        ax_lyap.axvspan(float(band[0]), float(band[1]), color=COLORS["band"], alpha=0.8, lw=0)
    if crossing.get("resolved") and valid_lyap:
        x = np.asarray([row["beta_hat"] for row in valid_lyap], dtype=float)
        line_x = np.asarray([float(np.min(x)), float(np.max(x))])
        ax_lyap.plot(
            line_x,
            float(crossing["slope"]) * line_x + float(crossing["intercept"]),
            color=COLORS["boundary"], lw=1.8,
        )
    ax_lyap.axhline(0.0, color=COLORS["boundary"], ls="--", lw=1.1)
    ax_lyap.axvline(1.0, color=COLORS["gray"], ls=":", lw=1.0)
    ax_lyap.set_xlabel(r"measured $\hat\beta$")
    ax_lyap.set_ylabel(r"conditional $\widehat\chi_{\max}$")
    ax_lyap.set_title("B  Lyapunov boundary reduction", loc="left", fontsize=10.5, weight="bold")
    style_axes(ax_lyap)

    fig.suptitle(
        "Experiment 2B/2C: independently gated boundary reductions",
        x=0.01, ha="left", fontsize=12, weight="bold",
    )
    return save_png(fig, fig_dir / "exp2_boundary_reductions.png", dpi)


def plot(results_dir: Path, fig_dir: Path, dpi: int | None = None) -> list[Path]:
    dpi = dpi or DPI_COMPLEX
    summary = read_json(results_dir / "summary.json")
    return [
        _plot_navigation(results_dir, fig_dir, summary, dpi),
        _plot_boundaries(results_dir, fig_dir, summary, dpi),
    ]
