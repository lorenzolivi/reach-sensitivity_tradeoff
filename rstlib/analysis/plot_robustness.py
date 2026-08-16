"""Plot Experiment 1's canonical or realistic strategy comparison."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

from rstlib.analysis.plotting import DPI_COMPLEX, read_csv, read_json, save_png, style_axes


STRATEGY_COLORS = {"fisher": "#b91c1c", "rsb": "#2f8f46"}
STRATEGY_LABELS = {"fisher": "Fisher-only", "rsb": "RSB"}


def _selected_map(rows: list[dict]) -> dict[str, dict]:
    return {str(row["strategy"]): row for row in rows}


def _as_bool(value) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes"}
    return bool(value)


def _joint_command_keys(
    trajectories: list[dict], condition: str
) -> set[tuple[int, int]]:
    cells = {
        (strategy, mode): set()
        for strategy in STRATEGY_COLORS
        for mode in ("on", "off")
    }
    for row in trajectories:
        if str(row.get("condition")) != condition:
            continue
        cell = (
            str(row.get("strategy")), str(row.get("controller_mode", "on"))
        )
        if cell in cells:
            cells[cell].add((int(row["seed"]), int(row["trajectory"])))
    return set.intersection(*cells.values()) if cells else set()


def _occupancy_curves(
    trajectories: list[dict], condition: str, epsilon: float,
    *, matched_keys: set[tuple[int, int]] | None = None,
):
    grouped: dict[tuple[str, str, int, int], list[dict]] = defaultdict(list)
    for row in trajectories:
        if str(row.get("condition")) != condition:
            continue
        path_key = (int(row["seed"]), int(row["trajectory"]))
        if matched_keys is not None and path_key not in matched_keys:
            continue
        grouped[(
            str(row["strategy"]),
            str(row.get("controller_mode", "on")),
            int(row["seed"]),
            int(row["trajectory"]),
        )].append(row)
    curves = {}
    for strategy in STRATEGY_COLORS:
        for mode in ("on", "off"):
            paths_by_seed: dict[int, list[list[float]]] = defaultdict(list)
            for (name, controller_mode, seed, _), rows in grouped.items():
                if name != strategy or controller_mode != mode:
                    continue
                ordered = sorted(rows, key=lambda row: row["block"])
                inside = []
                for row in ordered:
                    contained = bool(
                        np.isfinite(float(row["symmetric_kl"]))
                        and float(row["symmetric_kl"]) <= epsilon
                    )
                    inside.append(float(contained))
                paths_by_seed[seed].append(inside)
            if paths_by_seed:
                width = min(
                    len(path)
                    for paths in paths_by_seed.values()
                    for path in paths
                )
                seed_curves = [
                    np.mean(np.asarray([path[:width] for path in paths]), axis=0)
                    for paths in paths_by_seed.values()
                ]
                curves[(strategy, mode)] = np.mean(
                    np.asarray(seed_curves), axis=0
                )
    return curves


def _task_curves(
    trajectories: list[dict], condition: str,
    *, matched_keys: set[tuple[int, int]] | None = None,
):
    return _metric_curves(
        trajectories,
        condition,
        metric="task_score",
        matched_keys=matched_keys,
    )


def _metric_curves(
    trajectories: list[dict], condition: str, *, metric: str,
    matched_keys: set[tuple[int, int]] | None = None,
):
    within_seed: dict[tuple[str, str, int, int], list[float]] = defaultdict(list)
    for row in trajectories:
        if str(row.get("condition")) != condition:
            continue
        path_key = (int(row["seed"]), int(row["trajectory"]))
        if matched_keys is not None and path_key not in matched_keys:
            continue
        value = float(row.get(metric, float("nan")))
        if np.isfinite(value):
            within_seed[(
                str(row["strategy"]),
                str(row.get("controller_mode", "on")),
                int(row["seed"]),
                int(row["block"]),
            )].append(value)
    grouped: dict[tuple[str, str, int], list[float]] = defaultdict(list)
    for (strategy, mode, _, block), values in within_seed.items():
        grouped[(strategy, mode, block)].append(float(np.mean(values)))
    curves = {}
    for strategy in STRATEGY_COLORS:
        for mode in ("on", "off"):
            blocks = sorted(
                block for name, controller_mode, block in grouped
                if name == strategy and controller_mode == mode
            )
            if not blocks:
                continue
            means = [
                float(np.mean(grouped[(strategy, mode, block)]))
                for block in blocks
            ]
            ses = [
                float(np.std(grouped[(strategy, mode, block)], ddof=1) /
                      np.sqrt(len(grouped[(strategy, mode, block)])))
                if len(grouped[(strategy, mode, block)]) > 1 else 0.0
                for block in blocks
            ]
            curves[(strategy, mode)] = (
                np.asarray(blocks), np.asarray(means), np.asarray(ses)
            )
    return curves


def plot(run_dir: Path, output_dir: Path, dpi: int | None = None) -> list[Path]:
    import matplotlib.pyplot as plt

    domain = read_csv(Path(run_dir) / "operating_domain.csv")
    selected = read_csv(Path(run_dir) / "strategy_selection.csv")
    trajectories = read_csv(Path(run_dir) / "strategy_trajectories.csv")
    summary = read_json(Path(run_dir) / "summary.json")
    config = read_json(Path(run_dir) / "resolved_config.json")
    chosen = _selected_map(selected)
    primary = str(summary["primary_disturbance"])
    epsilon = float(summary["maintenance_region"]["shared_epsilon_kl"])

    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.8))
    ax_domain, ax_task, ax_survival, ax_robust = axes.flat

    ordered = sorted(domain, key=lambda row: row["beta"])
    beta = np.asarray([float(row["beta"]) for row in ordered])
    fisher = np.asarray([float(row["fisher_information"]) for row in ordered])
    gain = np.asarray([float(row["steerability"]) for row in ordered])
    ax_domain.plot(beta, fisher, color="#2563a8", marker="o", ms=4, label="Fisher information")
    ax_domain.set_yscale("log")
    ax_domain.set_xlabel(r"measured $\beta$")
    ax_domain.set_ylabel("Fisher information", color="#2563a8")
    ax_domain.tick_params(axis="y", labelcolor="#2563a8")
    gain_axis = ax_domain.twinx()
    gain_axis.plot(beta, gain, color="#d97706", marker="s", ms=3.5, label="Steerability")
    gain_axis.set_ylabel("declared-chart steerability", color="#d97706")
    gain_axis.tick_params(axis="y", labelcolor="#d97706")
    gain_axis.spines["top"].set_visible(False)
    for strategy, row in chosen.items():
        ax_domain.axvline(
            float(row["beta"]), color=STRATEGY_COLORS[strategy], lw=1.5,
            linestyle="--", label=STRATEGY_LABELS[strategy],
        )
    ax_domain.set_title("a  Common operating domain", loc="left", fontweight="bold")
    ax_domain.legend(frameon=False, fontsize=8, loc="best")
    style_axes(ax_domain)

    task = np.asarray([float(row["task_score_selection"]) for row in ordered])
    feasible = np.asarray([_as_bool(row.get("common_feasible", False)) for row in ordered])
    ax_task.plot(beta, task, color="#525252", lw=1.2)
    ax_task.scatter(beta[~feasible], task[~feasible], facecolors="none", edgecolors="#737373", s=30)
    ax_task.scatter(beta[feasible], task[feasible], color="#262626", s=25)
    ax_task.axhline(float(config["task_min_score"]), color="#737373", ls=":", lw=1.2,
                    label="task requirement")
    for strategy, row in chosen.items():
        ax_task.scatter(
            [float(row["beta"])], [float(row["task_score_selection"])],
            color=STRATEGY_COLORS[strategy], marker="D", s=55, zorder=4,
            label=STRATEGY_LABELS[strategy],
        )
    ax_task.set_xlabel(r"measured $\beta$")
    ax_task.set_ylabel(r"selection task $R^2$")
    ax_task.set_title("b  Shared task-feasibility gate", loc="left", fontweight="bold")
    ax_task.legend(frameon=False, fontsize=8)
    style_axes(ax_task)

    matched_keys = _joint_command_keys(trajectories, primary)
    matched_seed_count = len({seed for seed, _ in matched_keys})
    minimum_seed_count = int(config.get("minimum_evaluation_seeds", 3))
    command_resolved = matched_seed_count >= minimum_seed_count
    kl_curves = (
        _metric_curves(
            trajectories,
            primary,
            metric="symmetric_kl",
            matched_keys=matched_keys,
        )
        if command_resolved else {}
    )
    occupancy = (
        _occupancy_curves(
            trajectories, primary, epsilon, matched_keys=matched_keys
        )
        if command_resolved else {}
    )
    for (strategy, mode), (blocks, means, ses) in kl_curves.items():
        color = STRATEGY_COLORS[strategy]
        ax_survival.plot(
            blocks, means, color=color, lw=2.0,
            linestyle="-" if mode == "on" else ":",
            label=f"{STRATEGY_LABELS[strategy]}, controller {mode}",
        )
        ax_survival.fill_between(
            blocks, np.maximum(0.0, means - ses), means + ses,
            color=color, alpha=0.15,
        )
    ax_survival.axhline(
        epsilon, color="#737373", ls="--", lw=1.1,
        label="command-region tolerance",
    )
    ax_survival.set_xlabel("command block")
    ax_survival.set_ylabel("symmetric KL to command")
    ax_survival.set_title(
        f"c  Causal alternating-command tracking (n={matched_seed_count})",
        loc="left", fontweight="bold",
    )
    if kl_curves:
        ax_survival.legend(frameon=False, fontsize=8)
    else:
        message = (
            f"Unresolved: {matched_seed_count} matched seeds; "
            f"minimum {minimum_seed_count}"
        )
        ax_survival.text(0.5, 0.5, message, ha="center", va="center",
                         transform=ax_survival.transAxes, color="#525252")
    style_axes(ax_survival)

    task_curves = (
        _task_curves(trajectories, primary, matched_keys=matched_keys)
        if command_resolved else {}
    )
    for (strategy, mode), (blocks, means, ses) in task_curves.items():
        color = STRATEGY_COLORS[strategy]
        ax_robust.plot(
            blocks,
            means,
            color=color,
            lw=2.0,
            linestyle="-" if mode == "on" else ":",
            label=f"{STRATEGY_LABELS[strategy]}, controller {mode}",
        )
        ax_robust.fill_between(blocks, means - ses, means + ses, color=color, alpha=0.15)
    ax_robust.set_xlabel("command block")
    ax_robust.set_ylabel(r"held-out task $R^2$")
    ax_robust.set_title(
        f"d  Task performance under alternating command (n={matched_seed_count})",
        loc="left", fontweight="bold",
    )
    if task_curves:
        ax_robust.legend(frameon=False, fontsize=8)
    else:
        message = (
            f"Unresolved: {matched_seed_count} matched seeds; "
            f"minimum {minimum_seed_count}"
        )
        ax_robust.text(0.5, 0.5, message, ha="center", va="center",
                       transform=ax_robust.transAxes, color="#525252")
    style_axes(ax_robust)

    modality = "canonical" if summary.get("modality") == "theory" else "DiagGate + AdamW"
    status = str(summary.get("claim_status", "unresolved")).replace("_", " ")
    reliability = summary.get("evaluation_reliability", {})
    reliability_note = (
        ""
        if summary.get("modality") == "theory"
        else " | reliability gate: "
        + ("pass" if bool(reliability.get("gate_passed", False)) else "fail")
    )
    fig.suptitle(
        f"Experiment 1: Fisher-only versus RSB ({modality})\n"
        f"primary arm: {primary.replace('_', ' ')} | verdict: {status}"
        f"{reliability_note}",
        fontsize=12,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    path = Path(output_dir) / "exp1_strategy_comparison.png"
    paths = [save_png(fig, path, dpi or DPI_COMPLEX)]

    if occupancy:
        supporting, axis = plt.subplots(1, 1, figsize=(6.4, 4.2))
        for (strategy, mode), values in occupancy.items():
            axis.step(
                np.arange(values.size), values, where="post",
                color=STRATEGY_COLORS[strategy], lw=2.0,
                linestyle="-" if mode == "on" else ":",
                label=f"{STRATEGY_LABELS[strategy]}, controller {mode}",
            )
        axis.set_ylim(-0.03, 1.03)
        axis.set_xlabel("command block")
        axis.set_ylabel("fraction inside command KL region")
        axis.set_title(
            "Supporting endpoint: threshold command-region occupancy",
            loc="left", fontweight="bold",
        )
        axis.legend(frameon=False, fontsize=8)
        style_axes(axis)
        supporting.tight_layout()
        paths.append(save_png(
            supporting,
            Path(output_dir) / "exp1_command_region_occupancy.png",
            dpi or DPI_COMPLEX,
        ))

    if summary.get("modality") == "theory":
        passive = _occupancy_curves(
            trajectories, "control_noise_negative_control", epsilon
        )
        recovery = _occupancy_curves(
            trajectories, "spectral_displacement_recovery", epsilon
        )
        if passive and recovery:
            mechanism, mechanism_axes = plt.subplots(1, 2, figsize=(10.4, 4.0))
            for axis, curves, title, xlabel in (
                (
                    mechanism_axes[0], passive,
                    "a  Fixed-target control noise", "disturbance block",
                ),
                (
                    mechanism_axes[1], recovery,
                    "b  Equal-KL physical displacement", "recovery block",
                ),
            ):
                for (strategy, mode), values in curves.items():
                    if mode != "on":
                        continue
                    axis.step(
                        np.arange(values.size),
                        values,
                        where="post",
                        color=STRATEGY_COLORS[strategy],
                        lw=2.0,
                        label=STRATEGY_LABELS[strategy],
                    )
                axis.set_ylim(-0.03, 1.03)
                axis.set_xlabel(xlabel)
                axis.set_ylabel("fraction inside target KL region")
                axis.set_title(title, loc="left", fontweight="bold")
                axis.legend(frameon=False, fontsize=8)
                style_axes(axis)
            mechanism.suptitle(
                "Canonical mechanism: passive attenuation versus active authority",
                fontsize=12,
            )
            mechanism.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
            paths.append(save_png(
                mechanism,
                Path(output_dir) / "exp1_canonical_mechanism_flip.png",
                dpi or DPI_COMPLEX,
            ))
    return paths
