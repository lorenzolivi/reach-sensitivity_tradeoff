"""Reproducible acquisition-and-maintenance publication figures from an immutable completed campaign.

This module never trains or overwrites the campaign's analysis. New summaries
and figures go to ``run_dir/paper``; only PNGs are copied to ``paper_dir``.
Run with ``python -m rstlib.analysis.rnn_holding_manuscript --run-dir ...
--paper-dir latex/figures``. All input and output files are hashed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "exp1-paper-mpl"))
os.environ.setdefault("XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "exp1-paper-xdg"))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
Path(os.environ["XDG_CACHE_HOME"]).mkdir(parents=True, exist_ok=True)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import numpy as np

COLORS = {"rsb": "#247a78", "fisher": "#336eaa"}
STATE_COLORS = {"pass": "#247a78", "violation": "#c66c34", "unknown": "#dedede"}
DPI = 600


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def scalar(value):
    if value == "":
        return None
    if value in ("True", "False"):
        return value == "True"
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except ValueError:
        return value


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [clean(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    return value


def write_json(path, value):
    path.write_text(json.dumps(clean(value), indent=2, sort_keys=True, allow_nan=False) + "\n")


def write_csv(path, rows):
    rows = list(rows)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with open(path, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows({k: json.dumps(clean(v)) if isinstance(v, (dict, list)) else v
                         for k, v in row.items()} for row in rows)


class Inputs:
    def __init__(self, root):
        self.root, self.hashes = Path(root), {}

    def path(self, name):
        path = self.root / name
        if name not in self.hashes:
            self.hashes[name] = digest(path)
        return path

    def json(self, name):
        return json.loads(self.path(name).read_text())

    def csv(self, name):
        with self.path(name).open() as stream:
            return [{k: scalar(v) for k, v in row.items()} for row in csv.DictReader(stream)]

    def tau(self, name):
        with np.load(self.path(name), allow_pickle=False) as arrays:
            assert arrays["mask_population"].all()
            return arrays["tau_all"].copy()


def first_arrival(rows, horizon):
    """Use archived observational states, keeping missingness and censoring distinct."""
    by = {int(r["block"]): r for r in rows}
    states = [by.get(b, {}).get("observation_status", "unresolved") for b in range(1, horizon + 1)]
    for i in range(1, horizon):
        if states[i - 1:i + 1] == ["inside", "inside"]:
            exact = "unresolved" not in states[:i + 1]
            return dict(time=i + 1, status="exact" if exact else "observed_after_gap")
    return dict(time=None, status="unknown" if "unresolved" in states else "right_censored")


def forecast_arrival(rows, deadline, epsilon):
    hits = {int(r["block"]): r["symmetric_kl"] <= epsilon for r in rows}
    return next((b for b in range(2, deadline + 1) if hits.get(b - 1) and hits.get(b)), None)


def empirical_ks(a, b):
    points = np.sort(np.r_[a, b])
    return float(np.max(np.abs(np.searchsorted(a, points, side="right") / len(a)
                               - np.searchsorted(b, points, side="right") / len(b))))


def summary3(values):
    return dict(median=float(np.median(values)), minimum=float(np.min(values)), maximum=float(np.max(values)))


def build_analysis(inputs):
    cfg = inputs.json("resolved_config.json")
    archived = inputs.json("analysis_summary.json")
    inputs.json("summary.json")
    inputs.json("source_hashes.json")
    frozen = inputs.json("frozen_predictions.json")
    timeline = inputs.csv("timeline.csv")
    trials = inputs.csv("trials.csv")
    origins = inputs.csv("validation_origins.csv")
    kernels = inputs.csv("kernel_curves.csv")
    seeds = [int(cfg["seed"] + 1000000 + i * cfg["network_seed_stride"]) for i in range(cfg["evaluation_seeds"])]
    deadline, final = cfg["blocks_per_phase"], cfg["blocks_per_phase"] + cfg["command_hold_blocks"]
    paths, trial_by, target_by = {}, {}, {}
    for budget, strategy, mode in itertools.product(("primary", "secondary"), ("rsb", "fisher"), ("on", "off")):
        if budget == "secondary" and mode == "off":
            continue
        for seed in seeds:
            key = (budget, strategy, mode, seed)
            paths[key] = sorted((r for r in timeline if (r["command_budget"], r["strategy"], r["controller_mode"], r["seed"]) == key), key=lambda r: r["block"])
            trial_by[key] = next((r for r in trials if (r["command_budget"], r["strategy"], r["controller_mode"], r["seed"]) == key), {})
    forecasts, arrivals, pair_rows, hold_rows = [], [], [], []
    for budget, strategy, seed in itertools.product(("primary", "secondary"), ("rsb", "fisher"), seeds):
        filename = f"commands/{budget}/target_{strategy}_{seed}.json"
        target = inputs.json(filename) if (inputs.root / filename).exists() else None
        target_by[budget, strategy, seed] = target
        trace = target.get("predictions", {}).get("on") if target else None
        predicted = forecast_arrival(trace, deadline, cfg["epsilon_kl"]) if trace else None
        forecasts.append(dict(budget=budget, strategy=strategy, seed=seed,
                              target_available=target is not None and target.get("target_beta") is not None,
                              forecast_available=bool(trace), forecast_arrival=predicted))
        key = (budget, strategy, "on", seed)
        arrival = first_arrival(paths[key], deadline)
        extended = first_arrival(paths[key], final)
        trial = trial_by[key]
        if trial.get("acquisition_event") is True:
            assert arrival["time"] == trial["acquisition_blocks"]
        arrivals.append(dict(budget=budget, strategy=strategy, seed=seed,
                             acquisition_time=arrival["time"], acquisition_status=arrival["status"],
                             extended_time=extended["time"], extended_status=extended["status"],
                             extended_scope="exploratory; does not change the registered deadline",
                             joint_success=trial.get("joint_success"), execution_status=trial.get("execution_status")))
        by = {int(r["block"]): r for r in paths[key]}
        threshold = trial.get("hold_task_threshold")
        for block in range(deadline + 1, final + 1):
            r = by.get(block, {})
            state = r.get("observation_status", "unresolved")
            score = r.get("short_score")
            law = "pass" if state == "inside" else "violation" if state in ("outside", "regime_lost") else "unknown"
            task = "unknown" if score is None or threshold is None else "pass" if score >= threshold else "violation"
            hold_rows.append(dict(budget=budget, strategy=strategy, seed=seed, block=block,
                                  law_state=law, task_state=task, observation_status=state,
                                  short_score=score, task_threshold=threshold, family_ks=r.get("family_ks"),
                                  joint_success=trial.get("joint_success")))
    for budget in ("primary", "secondary"):
        for i, seed in enumerate(seeds, 1):
            pair = dict(budget=budget, seed_index=i, seed=seed)
            for strategy in ("rsb", "fisher"):
                a = next(r for r in arrivals if (r["budget"], r["strategy"], r["seed"]) == (budget, strategy, seed))
                pair.update({strategy + "_" + k: v for k, v in a.items() if k not in ("budget", "strategy", "seed", "extended_scope")})
            pair["joint_pair_resolved"] = all(pair[s + "_joint_success"] is not None for s in ("rsb", "fisher"))
            pair_rows.append(pair)
    assert sum(r["joint_pair_resolved"] for r in pair_rows if r["budget"] == "primary") == archived["primary"]["n_resolved"]
    forecast_summary = []
    for budget, strategy in itertools.product(("primary", "secondary"), ("rsb", "fisher")):
        selected = [r for r in forecasts if (r["budget"], r["strategy"]) == (budget, strategy)]
        forecast_summary.append(dict(budget=budget, strategy=strategy, n_planned=len(seeds),
            n_available=sum(r["forecast_available"] for r in selected),
            n_predicted_acquisitions=sum(r["forecast_arrival"] is not None for r in selected),
            scope="Directly counts archived target predictions, including forecasts preceding an unattempted branch."))
    successes = [s for s in seeds if trial_by["primary", "rsb", "on", s].get("joint_success") is True]
    persistence, persistence_pairs = [], []
    for seed in successes:
        full, tail, mass, family = [], [], [], []
        for block in range(deadline + 1, final + 1):
            tau = inputs.tau(f"commands/primary/seed{seed}_rsb_on_block{block}.npz").ravel()
            selected = tau[(tau > cfg["tau_min"]) & (tau < cfg["tau_max"])]
            full.append(np.sort(np.log(tau))); tail.append(np.sort(np.log(selected)))
            mass.append(len(selected) / len(tau))
            family.append(next(r["family_ks"] for r in paths["primary", "rsb", "on", seed] if r["block"] == block))
        whole_distances = [empirical_ks(a, b) for a, b in itertools.combinations(full, 2)]
        tail_distances = [empirical_ks(a, b) for a, b in itertools.combinations(tail, 2)]
        for (a, b), d_full, d_tail in zip(itertools.combinations(range(deadline + 1, final + 1), 2), whole_distances, tail_distances):
            persistence_pairs.append(dict(seed=seed, block_a=a, block_b=b,
                                          empirical_full_ks=d_full, empirical_tail_ks=d_tail))
        persistence.append(dict(seed=seed, n_windows=len(full), n_pairs=len(whole_distances),
            max_pairwise_full_ks=max(whole_distances), max_pairwise_tail_ks=max(tail_distances),
            median_pairwise_full_ks=float(np.median(whole_distances)), median_pairwise_tail_ks=float(np.median(tail_distances)),
            tail_mass_min=min(mass), tail_mass_max=max(mass), tail_mass_range=max(mass) - min(mass),
            fitted_family_ks_median=float(np.median(family))))
    drift_rows, drift_summary = [], []
    for strategy, eta in (("rsb", .003), ("fisher", .081)):
        group = []
        for seed in seeds:
            origin = next(r for r in origins if r["control_value"] == eta and r["seed"] == seed)
            path = paths["primary", strategy, "off", seed]
            floor = [r for r in path if r.get("beta_hat") is not None and r["beta_hat"] <= cfg["beta_resolution_floor"]]
            already = origin["beta_hat"] is not None and origin["beta_hat"] <= cfg["beta_resolution_floor"]
            first = floor[0] if floor else {}
            row = dict(strategy=strategy, seed=seed, origin_beta=origin["beta_hat"], already_below_floor=already,
                ever_observed_below_floor=bool(floor), new_crossing=bool(floor) and not already,
                first_floor_block=first.get("block"), first_floor_short_score=first.get("short_score"),
                first_floor_ceiling=first.get("transport_ceiling_fraction"), n_observed_blocks=len(path),
                horizon_complete=len(path) == final)
            group.append(row)
        drift_rows += group
        drift_summary.append(dict(strategy=strategy, planned=len(seeds), initially_below=sum(r["already_below_floor"] for r in group),
            new_crossings=sum(r["new_crossing"] for r in group), ever_below=sum(r["ever_observed_below_floor"] for r in group),
            incomplete_without_crossing=sum(not r["horizon_complete"] and not r["ever_observed_below_floor"] for r in group),
            scope="Projection-resolution floor, not a test of critical-regime disappearance or functional failure."))
    reach_rows, reach_summary = [], []
    for tau in cfg["reach_primary_taus"]:
        for seed in seeds:
            row = dict(seed=seed, tau=tau)
            for strategy, index in (("rsb", 0), ("fisher", 3)):
                found = next(r for r in kernels if r["phase"] == "validation" and r["control_index"] == index and r["seed"] == seed and r["tau"] == tau)
                row[strategy] = found["score"]
            row["fisher_minus_rsb"] = row["fisher"] - row["rsb"]
            reach_rows.append(row)
        these = [r for r in reach_rows if r["tau"] == tau]
        saved = next(r for r in archived["reach"]["cells"] if r["tau"] == tau)
        assert np.isclose(np.mean([r["fisher_minus_rsb"] for r in these]), saved["estimate"])
        reach_summary.append(dict(tau=tau, n=len(these), rsb_median=np.median([r["rsb"] for r in these]),
            fisher_median=np.median([r["fisher"] for r in these]), paired_median=np.median([r["fisher_minus_rsb"] for r in these]),
            archived_paired_mean=saved["estimate"], archived_mean_interval=saved["confidence_interval"],
            positive_pairs=sum(r["fisher_minus_rsb"] > 0 for r in these), archived_holm_sign_p=saved["holm_sign_p"]))
    # Check raw finite-backward histories against the original diagnostic summary.
    diagnostics = archived["training_safeguard_diagnostics"]
    clipped_seeds, raw_steps, raw_clips = set(), 0, 0
    for name, expected_hash in diagnostics["input_sha256"].items():
        path = inputs.path(name)
        assert inputs.hashes[name] == expected_hash, f"Archived source changed: {name}"
        with np.load(path, allow_pickle=False) as arrays:
            norms, scales = arrays["gradient_norms"], arrays["gradient_scales"]
            expected = np.minimum(1., np.divide(cfg["gradient_clip_max_norm"], norms,
                                  out=np.full_like(norms, np.inf), where=norms > 0))
            assert np.allclose(scales, expected, atol=0, rtol=1e-12)
            n_clips = int((scales < 1).sum())
            raw_steps += len(norms); raw_clips += n_clips
            if n_clips:
                clipped_seeds.add(int(arrays["training_seed"]))
    assert raw_steps == sum(r["gradient_observed_steps"] for r in diagnostics["groups"])
    assert raw_clips == sum(r["gradient_clipped_steps"] for r in diagnostics["groups"])
    hold_summary = []
    for budget in ("primary", "secondary"):
        acquired = {s: {seed for seed in seeds if trial_by[budget, s, "on", seed].get("acquisition_event") is True}
                    for s in ("rsb", "fisher")}
        common = acquired["rsb"] & acquired["fisher"]
        entry = dict(budget=budget, jointly_acquired_seeds=sorted(common), n_jointly_acquired=len(common),
                     endpoint="joint_success conditional on acquisition: nominal task feasibility, fitted-law holding and task retention",
                     scope="Descriptive conditioning on observed acquisition; holding includes task retention through the joint endpoint. Post-treatment subsets, not a randomized maintenance-only comparison.")
        for s in ("rsb", "fisher"):
            own = [trial_by[budget, s, "on", seed].get("joint_success") for seed in acquired[s]]
            paired = [trial_by[budget, s, "on", seed].get("joint_success") for seed in common]
            entry[s] = dict(n_acquired=len(own), hold_successes=sum(v is True for v in own),
                            hold_failures=sum(v is False for v in own), hold_unknown=sum(v is None for v in own),
                            matched_hold_successes=sum(v is True for v in paired))
        discordant = [sum(trial_by[budget, "rsb", "on", seed].get("joint_success") is r
                          and trial_by[budget, "fisher", "on", seed].get("joint_success") is f for seed in common)
                      for r, f in ((True, False), (False, True))]
        n = sum(discordant)
        entry["matched_rsb_only"], entry["matched_fisher_only"] = discordant
        entry["matched_exact_two_sided_p"] = min(1., 2 * sum(math.comb(n, k) for k in range(min(discordant) + 1)) / 2**n) if n else None
        hold_summary.append(entry)
    summary = dict(scope="Artifact-only manuscript analysis; original campaign files remain unchanged.",
        n_planned=len(seeds), seed_order=seeds, block_updates=cfg["command_block_steps"],
        acquisition_deadline=deadline, hold_blocks=list(range(deadline + 1, final + 1)),
        archived_primary=archived["primary"], archived_success_rates=archived["success_rates"],
        archived_contrasts=archived["contrasts"], archived_acquisition_ratio_summaries=archived["acquisition_ratio_summaries"],
        archived_secondary_kl_auc=archived["secondary_kl_auc"], frozen_selection=frozen["selection"],
        corrected_forecast_summary=forecast_summary, off_drift=drift_summary, reach=reach_summary,
        conditional_hold_comparisons=hold_summary,
        persistence_scope="Exploratory, post hoc, restricted to 19 successful primary RSB paths; correlated snapshots; no inferential threshold or equivalence claim.",
        persistence={k: summary3([r[k] for r in persistence]) for k in persistence[0] if k not in ("seed", "n_windows", "n_pairs")},
        gradient_audit=dict(raw_steps=raw_steps, clipped_steps=raw_clips, clipped_fraction=raw_clips / raw_steps,
            clipped_seed_ids=sorted(clipped_seeds), groups=diagnostics["groups"],
            scope=diagnostics["scope"]), source_provenance_note="The archived analysis and source hashes remain historical inputs; current manuscript generator hash is recorded separately.")
    return dict(cfg=cfg, archived=archived, seeds=seeds, paths=paths, trial_by=trial_by,
        target_by=target_by, timeline=timeline, summary=summary, pairs=pair_rows, arrivals=arrivals,
        forecasts=forecasts, hold=hold_rows, persistence=persistence, persistence_pairs=persistence_pairs,
        drift=drift_rows, reach=reach_rows)


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(direction="out", length=3, width=.8)
    ax.grid(alpha=.13)


def save(fig, out, name, files):
    fig.savefig(out / name, dpi=DPI)
    plt.close(fig)
    files.append(name)


def render_tracking(data, out, files, budget):
    cfg, seeds, paths = data["cfg"], data["seeds"], data["paths"]
    last = cfg["blocks_per_phase"] + cfg["command_hold_blocks"]
    fig, (ax, counts) = plt.subplots(2, 1, figsize=(4.5, 3.55), sharex=True,
        gridspec_kw={"height_ratios": [4.2, 1]}, layout="constrained")
    largest = 0.
    for strategy, color in COLORS.items():
        for mode, line in (("on", "-"), ("off", ":")):
            ref = budget if mode == "on" else "primary"
            grid = np.full((len(seeds), last), np.nan)
            for i, seed in enumerate(seeds):
                for r in paths[ref, strategy, mode, seed]:
                    if r["valid"] and r["symmetric_kl"] is not None:
                        grid[i, int(r["block"]) - 1] = r["symmetric_kl"] / cfg["epsilon_kl"]
                    elif r["observation_status"] == "regime_lost":
                        from rstlib.core.strategy_comparison import truncated_pareto_symmetric_kl
                        edge = cfg["beta_resolution_floor"] if r["beta_hat"] <= cfg["beta_resolution_floor"] else cfg["beta_fit_upper"]
                        lower = truncated_pareto_symmetric_kl(edge, r["target_beta"], cfg["tau_min"], cfg["tau_max"]) / cfg["epsilon_kl"]
                        ax.plot(r["block"], lower, marker="^", ms=2, color=color, alpha=.3, ls="none")
                        largest = max(largest, lower)
                ax.plot(np.arange(1, last + 1), grid[i], color=color, ls=line, lw=.45, alpha=.15)
            median = [float(np.median(col[np.isfinite(col)])) if np.isfinite(col).any() else np.nan for col in grid.T]
            ax.plot(np.arange(1, last + 1), median, color=color, ls=line, lw=1.8)
            counts.plot(np.arange(1, last + 1), np.isfinite(grid).sum(axis=0), color=color, ls=line, lw=1.1)
            if np.isfinite(grid).any():
                largest = max(largest, float(np.nanmax(grid)))
    for a in (ax, counts):
        a.axvspan(cfg["blocks_per_phase"] + .5, last + .5, color="#ece9e3", alpha=.7, zorder=-10)
        a.axvline(cfg["blocks_per_phase"] + .5, color=".45", lw=.7, ls="--")
        style(a)
    ax.axhline(1, color=".25", lw=.8, ls="--")
    ax.set(yscale="symlog", ylabel=r"$D_{\mathrm{sym}}/\varepsilon_{\mathrm{KL}}$")
    ax.set_yscale("symlog", linthresh=.1)
    ax.set_ylim(0, max(30, largest * 1.3))
    ax.set_yticks([0, .1, 1, 10, 100], ["0", "0.1", "1", "10", "100"])
    counts.set(xlim=(.5, last + .5), ylim=(-.5, len(seeds) + 1), ylabel=r"$n_b$", xlabel=r"$b$")
    counts.set_yticks([0, 12, 24]); counts.set_xticks([1, 8, 16, 20, 24, 28])
    save(fig, out, f"exp2_tracking_{budget}.png", files)


def render_acquisition(data, out, files):
    fig, axes = plt.subplots(1, 2, figsize=(5.1, 4.2), sharey=True, layout="constrained")
    for ax, budget in zip(axes, ("primary", "secondary")):
        for i, seed in enumerate(data["seeds"], 1):
            values = []
            for strategy, offset in (("rsb", -.16), ("fisher", .16)):
                r = next(r for r in data["arrivals"] if (r["budget"], r["strategy"], r["seed"]) == (budget, strategy, seed))
                time, status = r["acquisition_time"], r["acquisition_status"]
                y = i + offset
                if time is not None:
                    ax.plot(time, y, "o", color=COLORS[strategy], ms=3.1)
                    values.append((time, y))
                elif budget == "primary" and r["extended_time"] is not None:
                    ax.plot(16, y, marker=">", color=COLORS[strategy], ms=3.6)
                    ax.plot([16, r["extended_time"]], [y, y], color=COLORS[strategy], lw=.65, ls=":")
                    ax.plot(r["extended_time"], y, marker="o", mfc="white", mec=COLORS[strategy], ms=3.6)
                elif status == "right_censored":
                    ax.plot(16, y, marker=">", color=COLORS[strategy], ms=3.6)
                    if budget == "primary":
                        ax.plot(28, y, marker=">", mfc="white", mec=COLORS[strategy], ms=3.6)
                else:
                    ax.plot(31 if budget == "primary" else 18, y, "x", color=COLORS[strategy], ms=3.6)
            if len(values) == 2:
                ax.plot([v[0] for v in values], [v[1] for v in values], color=".7", lw=.55, zorder=-1)
        ax.axvline(16.5, color=".6", ls="--", lw=.8)
        ax.set_xlabel(r"$T$")
        ax.set_xlim(4, 32 if budget == "primary" else 19)
        ax.set_xticks([8, 16, 24, 31] if budget == "primary" else [6, 10, 14, 18],
                      ["8", "16", "24", "?"] if budget == "primary" else ["6", "10", "14", "?"])
        ax.set_title(r"$u_{\max}$" if budget == "primary" else r"$2u_{\max}$", fontsize=11)
        style(ax)
    axes[0].set(ylabel=r"$i$", ylim=(24.8, .2), yticks=[1, 4, 8, 12, 16, 20, 24])
    save(fig, out, "exp2_acquisition_times.png", files)


def render_hold(data, out, files):
    fig, ax = plt.subplots(figsize=(4.5, 4.2), layout="constrained")
    for i, seed in enumerate(data["seeds"], 1):
        for r in data["hold"]:
            if (r["budget"], r["strategy"], r["seed"]) != ("primary", "rsb", seed):
                continue
            for half, key in enumerate(("law_state", "task_state")):
                ax.add_patch(Rectangle((r["block"] - .48 + half * .48, i - .44), .46, .88,
                    facecolor=STATE_COLORS[r[key]], edgecolor="none"))
        event = data["trial_by"]["primary", "rsb", "on", seed].get("joint_success")
        ax.plot(29.3, i, marker="o" if event is True else "x" if event is False else "$?$",
                color=STATE_COLORS["pass"] if event is True else STATE_COLORS["violation"] if event is False else ".4", ms=4.1)
    ax.set(xlim=(16.45, 30), ylim=(24.7, .3), xlabel=r"$b$", ylabel=r"$i$")
    ax.set_xticks([17, 20, 24, 28, 29.3], ["17", "20", "24", "28", r"$J_i$"])
    ax.set_yticks([1, 4, 8, 12, 16, 20, 24]); ax.spines[["top", "right"]].set_visible(False)
    ax.legend(handles=[Patch(color=STATE_COLORS[s], label=l) for s, l in
        (("pass", "Satisfied"), ("violation", "Violated"), ("unknown", "Unknown"))],
        loc="upper center", bbox_to_anchor=(.5, 1.09), ncol=3, frameon=False, fontsize=7.5)
    save(fig, out, "exp2_hold_outcomes.png", files)


def render_spectra(inputs, data, out, files):
    cfg = data["cfg"]
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.3), layout="constrained")
    seed, block = data["seeds"][0], cfg["blocks_per_phase"] + 1
    c = math.log(cfg["tau_max"] / cfg["tau_min"])
    for ax, strategy in zip(axes[:2], ("rsb", "fisher")):
        tau = inputs.tau(f"commands/primary/seed{seed}_{strategy}_on_block{block}.npz").ravel()
        y = np.sort(np.log(tau[(tau > cfg["tau_min"]) & (tau < cfg["tau_max"])] / cfg["tau_min"]))
        row = next(r for r in data["paths"]["primary", strategy, "on", seed] if r["block"] == block)
        grid = np.linspace(0, c, 350); beta = row["beta_hat"]
        ax.step(y, np.arange(1, len(y) + 1) / len(y), where="post", color=COLORS[strategy], lw=1.6,
                label=r"$\widehat F$")
        ax.plot(grid, -np.expm1(-beta * grid) / -np.expm1(-beta * c), color=".35", ls="--", lw=1.2,
                label=r"$F_{\widehat\beta_T,c}$")
        ax.set(xlabel=r"$y$", ylabel=r"$F(y)$", xlim=(0, c), ylim=(0, 1.02))
        ax.set_title("RSB" if strategy == "rsb" else "F", fontsize=10)
        style(ax)
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    ax = axes[2]
    for i, r in enumerate(data["persistence"]):
        offset = .1 * (i / max(1, len(data["persistence"]) - 1) - .5)
        ax.plot([offset, 1 + offset, 2 + offset],
                [r["max_pairwise_full_ks"], r["max_pairwise_tail_ks"], r["fitted_family_ks_median"]],
                color=COLORS["rsb"], lw=.5, alpha=.35, marker="o", ms=2.3)
    ax.set_xticks([0, 1, 2], [r"$D_{\max}^{\mathrm{all}}$", r"$D_{\max}^{T}$", r"$K_{\mathrm{fit}}$"])
    ax.set(ylabel=r"$D$", ylim=(0, .235)); style(ax)
    save(fig, out, "exp2_spectral_diagnostics.png", files)


def render_reach(data, out, files):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True, layout="constrained")
    for ax, tau in zip(axes, data["cfg"]["reach_primary_taus"]):
        rows = [r for r in data["reach"] if r["tau"] == tau]
        for i, r in enumerate(rows):
            offset = .12 * (i / (len(rows) - 1) - .5)
            ax.plot([offset, 1 + offset], [r["rsb"], r["fisher"]], color=".6", lw=.55, alpha=.6)
            for j, s in enumerate(("rsb", "fisher")):
                ax.scatter(j + offset, r[s], s=13, color=COLORS[s], alpha=.8, zorder=3)
        for j, s in enumerate(("rsb", "fisher")):
            ax.plot(j, np.median([r[s] for r in rows]), marker="D", color="black", ms=4, zorder=5)
        ax.set_xticks([0, 1], [r"$\mathrm{RSB}$", r"$\mathrm{F}$"])
        ax.set_title(rf"$\tilde{{\tau}}={tau:g}$", fontsize=11)
        ax.set_yscale("symlog", linthresh=1)
        ax.set_ylim(-800, 1.18)
        ax.set_yticks([-100, -10, -1, 0, .5, 1], ["−100", "−10", "−1", "0", "0.5", "1"])
        ax.axhline(0, color=".5", lw=.8); style(ax)
    axes[0].set_ylabel(r"$q_{\tilde{\tau}}$")
    save(fig, out, "exp2_reach.png", files)


def render(inputs, data, out):
    files = []
    with plt.rc_context({"font.size": 10, "axes.labelsize": 11, "legend.fontsize": 8,
                         "font.family": "serif", "mathtext.fontset": "stix", "pdf.fonttype": 42}):
        fig = plt.figure(figsize=(8.7, .37))
        handles = [Line2D([], [], color=COLORS[s], lw=2, label=l) for s, l in
                   (("rsb", r"$\mathrm{RSB},\ \eta_G=0.003$"), ("fisher", r"$\mathrm{F},\ \eta_G=0.081$"))]
        handles += [Line2D([], [], color=".35", ls=ls, label=label) for ls, label in (("-", "Controlled"), (":", "Uncontrolled"))]
        fig.legend(handles=handles, loc="center", ncol=4, frameon=False)
        save(fig, out, "exp2_control_legend.png", files)
        for budget in ("primary", "secondary"):
            render_tracking(data, out, files, budget)
        render_acquisition(data, out, files)
        render_hold(data, out, files)
        render_spectra(inputs, data, out, files)
        render_reach(data, out, files)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--paper-dir", type=Path)
    args = parser.parse_args()
    inputs = Inputs(args.run_dir.resolve())
    out = inputs.root / "paper"
    out.mkdir(exist_ok=True)
    data = build_analysis(inputs)
    figures = render(inputs, data, out)
    tables = {"paired_outcomes": data["pairs"], "acquisition_times": data["arrivals"],
              "forecast_counts": data["forecasts"], "hold_observations": data["hold"],
              "persistence_diagnostics": data["persistence"], "autonomous_floor_crossings": data["drift"],
              "persistence_pairwise_distances": data["persistence_pairs"],
              "conditional_hold_comparisons": data["summary"]["conditional_hold_comparisons"],
              "reach_scores": data["reach"], "clipping_groups": data["summary"]["gradient_audit"]["groups"]}
    for name, rows in tables.items():
        write_csv(out / f"{name}.csv", rows)
    write_json(out / "manuscript_summary.json", data["summary"])
    if args.paper_dir:
        args.paper_dir.mkdir(parents=True, exist_ok=True)
        for name in figures:
            shutil.copyfile(out / name, args.paper_dir / name)
    outputs = figures + [f"{name}.csv" for name in tables] + ["manuscript_summary.json"]
    write_json(out / "figure_sources.json", dict(run_directory=str(inputs.root),
        generator_sha256=digest(Path(__file__)), input_sha256=inputs.hashes,
        dependency_source_sha256={"rstlib/core/strategy_comparison.py": digest(Path(__file__).resolve().parents[1] / "core" / "strategy_comparison.py")},
        runtime=dict(python=sys.version, numpy=np.__version__, matplotlib=matplotlib.__version__),
        output_sha256={name: digest(out / name) for name in outputs}, dpi=DPI,
        export_directory=str(args.paper_dir.resolve()) if args.paper_dir else None,
        immutable_source_policy="Only the new paper subdirectory and requested PNG export directory are written."))
    print(json.dumps(dict(figures=figures, summary=str(out / "manuscript_summary.json"),
                          input_files=len(inputs.hashes), checks="passed"), indent=2))


if __name__ == "__main__":
    main()
