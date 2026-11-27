"""Saved-data reviews of the bounded fiber and negative-precision follow-ups.

No training, forward passes, readout fitting, requirement tuning or automatic
freeze/import occurs here. Originals remain separate from analysis overlays.
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np

from rstlib.core import navigation_storage as storage
from rstlib.core import rnn_navigation as nav
from rstlib.core.navigation_observations import endpoint
from rstlib.core.navigation_artifacts import load_endpoint
from rstlib.core.io_utils import resolve_navigation_path
from rstlib.analysis.navigation_pareto import summarize_front, front_figure


def _parents(data):
    plan = storage.read_json(data / "plan.json.gz")
    return (plan, resolve_navigation_path(data / plan["parent_relative_path"]).resolve(),
            resolve_navigation_path(data / plan["reach_relative_path"]).resolve())


def _inference(cfg):
    return nav.navigation_config(**{k: cfg["navigation"][k] for k in nav.navigation_config()
                                    if k in cfg["navigation"]})


def _write(out, name, value):
    path = out / (name + ".json.gz")
    storage.atomic_write_json_gz(path, value)
    return path


def _finish(data, out, stage, paths, provenance, dpi):
    files = ["plan.json.gz", "summary.json.gz", stage + "_identity.json.gz"]
    files += [name for name in ("results.json.gz", "bank_records.json.gz", "network_manifest.json.gz")
              if (data / name).exists()]
    path = out / f"navigation_{stage}_figure_sources.json.gz"
    storage.atomic_write_json_gz(path, dict(dpi=dpi, provenance=provenance,
        source_sha256={name: storage._sha_file(data/name) for name in files},
        analysis_source_sha256={str(p): storage._sha_file(p) for p in [Path(__file__),
            Path(__file__).with_name("navigation_pareto.py"),
            Path(__file__).with_name("navigation_evidence.py"),
            Path(__file__).resolve().parents[1]/"core/navigation_artifacts.py",
            Path(__file__).resolve().parents[1]/"core/navigation_observations.py",
            Path(__file__).resolve().parents[1]/"core/rnn_navigation.py"]},
        artifact_sha256={p.name: storage._sha_file(p) for p in paths},
        scope="Saved-data follow-up review only; no manuscript, primary endpoint, requirements or frozen design changed."))
    return paths + [path]


def _prepare(data_dir, output_dir, dpi):
    if dpi < 400:
        raise ValueError("follow-up figures require at least 400 dpi")
    data = Path(data_dir).resolve()
    out = Path(output_dir or data_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    plan, parent, reach = _parents(data)
    original, provenance, cfg, manifest = load_endpoint(parent, reach, plan["profile"])
    candidates = storage.read_json(storage.resolve_artifact(parent / "candidates.json"))
    return data, out, plan, parent, reach, original, provenance, cfg, manifest, candidates


def _selection_preview(development, records, seeds, requirement, cfg):
    by = {r["candidate_id"]: r for r in development["candidates"]}
    states = {key: nav._summary_requirement(row, requirement, cfg["prediction_relative_slack"])
              for key, row in by.items()}
    eligible = [key for key, state in states.items() if state is True]
    domain = [key for key in eligible if by[key]["fully_resolved_bank"]] or eligible
    if not domain:
        return dict(requirement=requirement, candidate_states=states,
                    eligible_candidate_ids=eligible, anchor_candidate_id=None, fiber=None)
    anchor = min(domain, key=lambda key: (-by[key]["metrics"]["stability"]["new_seed_prediction_interval"][0],
                                         -nav._supported_reach(by[key]), key))
    indexed = {(r["seed"], r["candidate_id"]): r for r in records}
    return dict(requirement=requirement, candidate_states=states, eligible_candidate_ids=eligible,
        anchor_candidate_id=anchor,
        fiber=nav._freeze_fiber(anchor, domain, by, indexed, seeds, requirement, cfg),
        scope="Development review at the declared request; no frozen selection or validation claim.")


def analyze_fiber(data_dir, output_dir=None, *, dpi=600):
    from rstlib.core.navigation_artifacts import load_fiber
    data, out, plan, parent, reach, original, base_prov, base_cfg, parent_manifest, candidates = _prepare(
        data_dir, output_dir, dpi)
    added, provenance, _, _ = load_fiber(parent, reach, data, plan["profile"])
    extension = storage.read_json(storage.resolve_artifact(data / "candidates.json"))
    if {c["candidate_id"] for c in extension} & {c["candidate_id"] for c in candidates}:
        raise storage.CheckpointIntegrityError("fiber extension reuses an original candidate ID")
    seeds = parent_manifest["planned_seeds"]
    cfg = _inference(base_cfg)
    records, chart = original + added, candidates + extension
    development = nav.summarize_development(records, chart, seeds, cfg)
    indexed = {(r["seed"], r["candidate_id"]): r for r in records}
    requirement = plan["requirement"]
    comparisons = []
    for candidate in extension:
        for reference in (plan["anchor_candidate_id"], plan["reference_candidate_id"]):
            comparisons.append(nav._paired_fiber_comparison(indexed, seeds,
                candidate["candidate_id"], reference, requirement, cfg))
    preview = _selection_preview(development, records, seeds, requirement, cfg)
    report = dict(profile=plan["profile"], requirement=requirement, added_candidate_ids=[c["candidate_id"] for c in extension],
        planned_seeds=seeds, paired_comparisons=comparisons, selection_preview=preview,
        updated_front=summarize_front(development, chart),
        denominator_policy="All planned paired seeds retained, including unavailable outcomes; no replacements.",
        scope="Local development extension at the unchanged fiber tolerances; no automatic chart admission, freeze or primary-test amendment.")
    paths = [_write(out, "fiber_development_records", records),
             _write(out, "fiber_development_map", development),
             _write(out, "navigation_fiber_analysis", report)]
    from rstlib.analysis.navigation_evidence import summarize_evidence, evidence_figure
    lyapunov = []
    for folder in (parent, data):
        source = storage.resolve_artifact(folder / "lyapunov.json")
        if source.exists():
            lyapunov.extend(storage.read_json(source))
    evidence = summarize_evidence(records, chart, seeds, base_cfg, lyapunov=lyapunov)
    paths.append(_write(out, "navigation_scientific_evidence", evidence))
    paths.append(evidence_figure(evidence, out / "exp3_measured_tradeoffs.png", dpi))
    paths.append(front_figure(report["updated_front"], out / "exp3_fiber_front.png", dpi))
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    metrics = [("beta_difference", "Paired fitted β difference"),
               ("reach_difference", "Paired prefix-score difference"),
               ("stability_relative_difference", "Relative stability difference"),
               ("gain_difference", "Difference in bank response norm")]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.7), sharey=True)
    for i, row in enumerate(comparisons):
        for ax, (key, label) in zip(axes, metrics):
            value = row[key]
            bounds = value.get("confidence_interval", value.get("mean_confidence_interval"))
            center = value.get("mean_difference")
            if center is None:
                interval = value.get("mean_interval", [None, None])
                center = float(np.mean(interval)) if all(x is not None for x in interval) else None
            if center is not None and bounds and all(x is not None for x in bounds):
                ax.plot(bounds, [i, i], color="#316d9a", lw=2)
                ax.scatter(center, i, color="#316d9a", s=35)
            else:
                ax.text(.5, i, "unresolved", transform=ax.get_yaxis_transform(), ha="center", fontsize=8)
            ax.axvline(0, color=".5", lw=.7)
            ax.set_xlabel(label, fontsize=8)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
            ax.tick_params(axis="x", labelsize=8)
    axes[0].axvspan(-cfg["fiber_beta_equivalence_margin"], cfg["fiber_beta_equivalence_margin"], color="#91bb99", alpha=.2)
    axes[1].axvline(-cfg["fiber_reach_loss_margin"], color="#ae6846", ls="--")
    axes[2].axvline(-cfg["fiber_stability_relative_loss_margin"], color="#ae6846", ls="--")
    axes[0].set(yticks=range(len(comparisons)), yticklabels=["Added control minus\n" + r["reference_candidate_id"] for r in comparisons])
    axes[0].set_ylim(-.5, len(comparisons)-.5)
    fig.suptitle("Local physical realization: paired development comparisons")
    fig.text(.5, .015, "Whole-seed intervals. Shading: β equivalence; dashed lines: retention tolerances.\n"
             "Absolute request qualification is checked separately; a favorable paired mean alone does not qualify a fiber.", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .14, 1, .94))
    path = out / "exp3_fiber_comparisons.png"
    fig.savefig(path, dpi=dpi, facecolor="white")
    plt.close(fig)
    paths.append(path)
    return _finish(data, out, "fiber", paths, dict(original_reach=base_prov, extension=provenance), dpi)


def _negative_review(records, candidates, seeds, cfg, requirement):
    development = nav.summarize_development(records, candidates, seeds, cfg)
    by = {r["candidate_id"]: r for r in development["candidates"]}
    qualified = [key for key, row in by.items() if row["common_measurement_qualified"] is True]
    states = {key: nav._summary_requirement(row, requirement, origin_only=True)
              if key in qualified else None for key, row in by.items()}
    costs = []
    for key in qualified:
        r = nav._summary_reach_interval(by[key], requirement, "mean_interval")[0]
        s = by[key]["metrics"]["stability"]["mean_interval"][0]
        if r is not None and s is not None:
            costs.append((max(0., 1-r/.5)**2 + max(0., 1-s/requirement["minimum_stability"])**2, key))
    nearest = min(costs)[1] if costs else None
    selected = [r for r in records if r["candidate_id"] == nearest]
    outcomes = [dict(seed=r["seed"], attained=nav.requirement_outcome(r, requirement, cfg, include_band=False)) for r in selected]
    return dict(candidate_states=states, qualified_candidate_ids=qualified,
        known_exclusion_at_every_qualified_candidate=bool(qualified and all(states[k] is False for k in qualified)),
        nearest_candidate_if_exclusion_certified=nearest, nearest_candidate_development_outcomes=outcomes,
        scope="Same declared exclusion and nearest-candidate rules, applied descriptively; this is not a freeze.")


def analyze_precision(data_dir, output_dir=None, *, dpi=600):
    from rstlib.core.navigation_artifacts import load_precision
    data, out, plan, parent, reach, original, base_prov, base_cfg, manifest, candidates = _prepare(
        data_dir, output_dir, dpi)
    measured, provenance, _, _ = load_precision(parent, reach, data, plan["profile"])
    indexed = {(r["candidate_id"], r["seed"]): r for r in original}
    updates = {}
    rows = []
    requirement = plan["negative_requirement"]
    cfg = _inference(base_cfg)
    for result in measured:
        key = (result["candidate_id"], result["seed"])
        before = indexed[key]
        after = deepcopy(before)
        # An incomplete extension must not silently fall back to the eight-stream
        # outcome. The original endpoint remains available as labeled baseline.
        from rstlib.core.navigation_artifacts import REACH_FIELDS
        for field in REACH_FIELDS:
            after.pop(field, None)
        after.update(endpoint(result))
        after["precision_extension_provenance"] = dict(contract=plan["contract"], source_result_sha256=provenance.get("results_sha256"))
        updates[key] = after
        a = {p["tau"]: p for p in before.get("reach_prefix", {}).get("scores", [])}
        b = {p["tau"]: p for p in after.get("reach_prefix", {}).get("scores", [])}
        for tau in sorted(a):
            row = dict(candidate_id=key[0], seed=key[1], tau=tau, status=result["status"],
                       stability=1/before["information"] if before.get("information") else None)
            for label, point in (("before", a.get(tau)), ("after", b.get(tau))):
                row.update({label+"_"+name: point.get(name) if point else None
                    for name in ("mean", "standard_error", "simultaneous_interval", "threshold_classification")})
            rows.append(row)
    updated = [updates.get((r["candidate_id"], r["seed"]), r) for r in original]
    report = dict(profile=plan["profile"], negative_requirement=requirement,
        scores=rows, status_counts={s: sum(r["status"] == s for r in measured) for s in sorted({r["status"] for r in measured})},
        original_review=_negative_review(original, candidates, manifest["planned_seeds"], cfg, requirement),
        extended_review=_negative_review(updated, candidates, manifest["planned_seeds"], cfg, requirement),
        per_seed_outcomes=[dict(candidate_id=r["candidate_id"], seed=r["seed"],
            before=nav.requirement_outcome(indexed[(r["candidate_id"], r["seed"])], requirement, cfg, include_band=False),
            after=nav.requirement_outcome(updates[(r["candidate_id"], r["seed"])], requirement, cfg, include_band=False)) for r in measured],
        scope="Development-side chart-exclusion precision only. Eight-stream primary validation remains unchanged. Any enlarged-stream fresh-network secondary requires an explicit prospective freeze declaration.")
    paths = [_write(out, "navigation_precision_analysis", report),
             _write(out, "precision_development_records", updated)]
    csv_rows = []
    for row in rows:
        value = dict(row)
        for side in ("before", "after"):
            lo, hi = value.pop(side+"_simultaneous_interval") or (None, None)
            value[side+"_lower"], value[side+"_upper"] = lo, hi
        csv_rows.append(value)
    path = out / "navigation_precision_scores.csv.gz"
    storage.atomic_write_csv_gz(path, csv_rows)
    paths.append(path)
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    target = requirement["minimum_horizon"]
    selected = [r for r in rows if r["tau"] == target]
    for label, color, offset in (("before", "#a87545", -.12), ("after", "#316d9a", .12)):
        for i, row in enumerate(selected):
            bounds = row[label+"_simultaneous_interval"]
            center = row[label+"_mean"]
            if bounds is not None and center is not None:
                axes[0].plot([i+offset, i+offset], bounds, color=color, lw=1)
                axes[0].scatter(i+offset, center, color=color, s=25, label=label.capitalize() if i == 0 else None)
        width_rows = [r for r in rows if r[label+"_simultaneous_interval"] is not None]
        grid = sorted({r["tau"] for r in width_rows})
        widths = [np.median([r[label+"_simultaneous_interval"][1]-r[label+"_simultaneous_interval"][0]
                            for r in width_rows if r["tau"] == tau]) for tau in grid]
        if grid:
            axes[1].plot(grid, widths, "o-", ms=4, color=color, label=label.capitalize())
    axes[0].axhline(.5, ls="--", color=".5", lw=1)
    axes[0].set(xticks=range(len(selected)), xticklabels=[str(r["seed"]) for r in selected],
        xlabel="Training seed", ylabel="Score and simultaneous interval", title=f"Narrow-point score at lag {target:g}")
    axes[0].tick_params(axis="x", rotation=45, labelsize=7)
    axes[0].legend(frameon=False)
    axes[1].set(xscale="log", xlabel="Filter time scale", ylabel="Median interval width across seeds",
                title="Evaluation precision with the same fitted readout")
    axes[1].legend(frameon=False)
    fig.text(.5, .01, "Conditional score intervals over independent evaluation streams, Bonferroni across lags.\n"
             "The original streams are retained. This review does not change the primary validation instrument.", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .11, 1, 1))
    path = out / "exp3_precision_check.png"
    fig.savefig(path, dpi=dpi, facecolor="white")
    plt.close(fig)
    paths.append(path)
    return _finish(data, out, "precision", paths, dict(original_reach=base_prov, extension=provenance), dpi)
