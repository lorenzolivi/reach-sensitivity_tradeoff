"""Achieved objectives at frozen navigation choices, using saved data only.

These post-hoc comparisons complement attainment. They neither reselect controls
nor replace the registered joint accuracy and continuous fiber endpoints.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import shutil

import numpy as np

from rstlib.core.navigation_storage import (
    atomic_write_csv_gz, atomic_write_json_gz, read_json, resolve_artifact,
)
from rstlib.core.rnn_navigation import (
    _bank_gain, _finite, _origin_measurement_resolved, _paired_fiber_comparison,
    _paired_mean_summary, _response_measurement_trusted, content_hash,
    evaluate_navigation, validate_freeze,
)


def _stability(row):
    value = 1 / row["information"] if _origin_measurement_resolved(row) else None
    return value if _finite(value) else None


def _vector(row):
    values = [row.get("gain_kappa"), row.get("gain_eta")]
    return values if _response_measurement_trusted(row) and all(_finite(v) for v in values) else None


def _choices(frozen):
    selections = [s for s in frozen["selections"] if s["predicted_feasible"]]
    choices = []
    for index, selection in enumerate(selections, 1):
        choices.append(dict(candidate_id=selection["selected_candidate_id"],
            label=f"P{index}", role="requirement", requirement_id=selection["requirement_id"]))
    for selector in ("reach", "fisher"):
        key = frozen.get("comparators", {}).get(selector, {}).get("selected_candidate_id")
        if key is not None:
            choices.append(dict(candidate_id=key, label=f"{selector.capitalize()}-only",
                role=selector, requirement_id=None))
    if any(row["candidate_id"] is None for row in choices):
        raise ValueError("a positive frozen request has no selected control")
    return selections, choices


def summarize_achieved(records, frozen, planned_seeds, evaluation=None):
    """Reuse registered estimands and paired draws for all frozen comparators.

    Stability contrasts are means of paired relative changes, NOT ratios of bank
    means. Gain contrasts subtract norms of the two signed mean vectors on the
    same resolved pairs, NOT means of individual response norms.
    """
    seeds = list(planned_seeds)
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("planned seeds must be nonempty and unique")
    if seeds != frozen["validation_seeds"]:
        raise ValueError("planned validation seeds differ from the frozen order")
    indexed = {}
    for row in records:
        key = (row["seed"], row["candidate_id"])
        if key in indexed:
            raise ValueError("duplicate candidate/seed observation")
        if row["seed"] not in seeds:
            raise ValueError("record contains an unplanned seed")
        indexed[key] = row
    cfg = frozen["config"]
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    indices = rng.integers(0, len(seeds), (cfg["bootstrap_replicates"], len(seeds)))
    selections, choices = _choices(frozen)
    coordinates = {r["candidate_id"]: r for r in frozen.get("candidates", [])}
    controls = []
    for choice in choices:
        key = choice["candidate_id"]
        rows = [indexed.get((seed, key), dict(seed=seed, candidate_id=key)) for seed in seeds]
        values = [_stability(row) for row in rows]
        stability = _paired_mean_summary([[v, v] for v in values],
            [(row, row) for row in rows], indices, cfg)
        gain = _bank_gain(rows, indices, cfg)
        if evaluation is not None:
            archived_gain = next((r for r in evaluation["validation_bank_gain"]["candidates"]
                                  if r["candidate_id"] == key), None)
            if archived_gain is not None:
                for field in ("norm_of_mean_vector", "mean_vector_norm_confidence_interval", "n_resolved"):
                    if gain[field] != archived_gain[field]:
                        raise ValueError("gain summary differs from the registered evaluation")
        physical = coordinates.get(key, {})
        controls.append(dict(choice, kappa_act=physical.get("kappa_act"), eta_G=physical.get("eta_G"),
            stability=stability, gain=gain))

    registered = set()
    if evaluation is not None:
        for row in evaluation.get("fiber_validation", {}).get("comparisons", []):
            registered.add((row.get("requirement_id"), row.get("candidate_id"), row.get("reference_candidate_id")))
    requirements = {r["id"]: r for r in frozen["requirements"]}
    contrasts, pairs = [], []
    for index, selection in enumerate(selections, 1):
        candidate_id, requirement_id = selection["selected_candidate_id"], selection["requirement_id"]
        for comparator in [r for r in choices if r["role"] in ("reach", "fisher")]:
            reference_id = comparator["candidate_id"]
            native = _paired_fiber_comparison(indexed, seeds, candidate_id, reference_id,
                requirements[requirement_id], cfg)
            overlap = (requirement_id, candidate_id, reference_id) in registered
            contrasts.append(dict(requirement_id=requirement_id, selected_label=f"P{index}",
                candidate_id=candidate_id, comparator=comparator["role"], reference_id=reference_id,
                stability_relative_difference=native["stability_relative_difference"],
                gain_difference=native["gain_difference"],
                overlaps_registered_fiber_contrast=overlap,
                scope=("same estimands and draws as the registered fiber comparison; its joint retention verdict is unchanged"
                       if overlap else "post-hoc descriptive comparison of frozen controls; pointwise intervals, no multiplicity adjustment")))
            for seed in seeds:
                left = indexed.get((seed, candidate_id), dict(seed=seed))
                right = indexed.get((seed, reference_id), dict(seed=seed))
                ls, rs, lv, rv = _stability(left), _stability(right), _vector(left), _vector(right)
                pairs.append(dict(requirement_id=requirement_id, selected_label=f"P{index}",
                    candidate_id=candidate_id, comparator=comparator["role"], reference_id=reference_id,
                    seed=seed, selected_stability=ls, comparator_stability=rs,
                    relative_stability_difference=ls/rs-1 if ls is not None and rs is not None else None,
                    selected_gain_kappa=lv[0] if lv else None, selected_gain_eta=lv[1] if lv else None,
                    comparator_gain_kappa=rv[0] if rv else None, comparator_gain_eta=rv[1] if rv else None,
                    stability_pair_resolved=ls is not None and rs is not None,
                    response_pair_resolved=lv is not None and rv is not None))
    return dict(contract="frozen_navigation_achieved_objectives_v1", n_planned=len(seeds),
        planned_seeds=seeds, freeze_sha256=frozen.get("freeze_sha256"),
        bootstrap=dict(replicates=cfg["bootstrap_replicates"], seed=cfg["bootstrap_seed"],
            confidence=cfg["confidence"], unit="paired whole planned seed, shared across controls"),
        estimands=dict(stability="arithmetic mean of per-network reciprocal fitted information",
            gain="norm of the mean signed two-coordinate response vector",
            stability_contrast="mean paired relative stability: mean(S_selected/S_comparator - 1)",
            gain_contrast="norm(mean signed response_selected) - norm(mean signed response_comparator), on the same resolved pairs"),
        interval_scope="pointwise bootstrap intervals; no simultaneous superiority claim or new confirmatory test",
        missingness="all planned seeds remain listed; conditional means use resolved observations, contrasts use jointly resolved pairs, with counts and IDs retained",
        selection_scope="all controls and requests fixed on development data; no validation reselection",
        controls=controls, contrasts=contrasts, pairs=pairs)


def _control_rows(report):
    for row in report["controls"]:
        s, g = row["stability"], row["gain"]
        yield dict(label=row["label"], role=row["role"], requirement_id=row["requirement_id"],
            candidate_id=row["candidate_id"], kappa_act=row["kappa_act"], eta_G=row["eta_G"],
            n_planned=s["n_planned"], stability_n_resolved=s["n_resolved"],
            stability_mean=s["mean_interval"][0], stability_ci_low=s["mean_confidence_interval"][0],
            stability_ci_high=s["mean_confidence_interval"][1],
            gain_n_resolved=g["n_resolved"], gain_mean_vector_norm=g["norm_of_mean_vector"],
            gain_ci_low=g["mean_vector_norm_confidence_interval"][0],
            gain_ci_high=g["mean_vector_norm_confidence_interval"][1])


def _contrast_rows(report):
    for row in report["contrasts"]:
        s, g = row["stability_relative_difference"], row["gain_difference"]
        yield dict(requirement_id=row["requirement_id"], selected_label=row["selected_label"],
            candidate_id=row["candidate_id"], comparator=row["comparator"], reference_id=row["reference_id"],
            n_planned=s["n_planned"], stability_n_resolved=s["n_resolved"],
            relative_stability_mean=s["mean_interval"][0], relative_stability_ci_low=s["mean_confidence_interval"][0],
            relative_stability_ci_high=s["mean_confidence_interval"][1],
            gain_n_resolved=g["n_resolved"], gain_difference=g["mean_difference"],
            gain_difference_ci_low=g["confidence_interval"][0], gain_difference_ci_high=g["confidence_interval"][1],
            overlaps_registered_fiber_contrast=row["overlaps_registered_fiber_contrast"])


def _draw_achieved_metric(ax, rows, metric):
    colors = ["#247a78", "#336eaa", "#725c9c"]
    extent = [0.]
    for y, row in enumerate(rows):
        if metric == "stability":
            result = row["stability_relative_difference"]
            value = result["mean_interval"][0]
            low, high = result["mean_confidence_interval"]
            value, low, high = [100*v if _finite(v) else None for v in (value, low, high)]
        else:
            result = row["gain_difference"]
            value = result["mean_difference"]
            low, high = result["confidence_interval"]
        color = colors[y % len(colors)]
        if _finite(value):
            ax.plot(value, y, "o", color=color, ms=5, zorder=3)
            extent.append(value)
            text = (f"{value:+.1f}%" if metric == "stability" and abs(value) >= 10 else
                    f"{value:+.2f}%" if metric == "stability" else f"{value:+.3f}")
            ax.annotate(text.replace("-", "−"), (value, y), xytext=(0, 7),
                        textcoords="offset points", ha="center", fontsize=8.5, color=color)
            if _finite(low) and _finite(high):
                ax.hlines(y, low, high, color=color, lw=1.5)
                ax.vlines([low, high], y-.08, y+.08, color=color, lw=1.2)
                extent.extend([low, high])
        else:
            ax.text(.01, y, "unresolved", va="center", fontsize=8.5)
    xlabel = "Fisher stability change (%)" if metric == "stability" else "Response norm difference"
    ax.set_xlabel(xlabel, labelpad=4)
    span = max(extent)-min(extent) or 1
    ax.set_xlim(min(extent)-.13*span, max(extent)+.16*span)
    ax.axvline(0, color="#555555", lw=1, ls="--", zorder=1)
    ax.grid(axis="x", alpha=.18)


def achieved_figure(report, path, dpi=600, *, metric):
    """Render one achieved-objective comparison against the reach-only control."""
    import matplotlib.pyplot as plt
    if dpi < 400:
        raise ValueError("Navigation publication figures require at least 400 dpi")
    if metric not in ("stability", "response"):
        raise ValueError("metric must be stability or response")
    rows = [row for row in report["contrasts"] if row["comparator"] == "reach"]
    if not rows:
        return None
    names = {"comfortable": "Comfortable", "interior": "Interior", "near_envelope": "Near-boundary"}
    labels = [f"{row['selected_label']}  {names.get(row['requirement_id'], row['requirement_id'])}" for row in rows]
    confidence = 100*report["bootstrap"]["confidence"]
    planned = report["n_planned"]
    style = {"font.family": "serif", "mathtext.fontset": "stix", "font.size": 9,
        "axes.labelsize": 10, "xtick.labelsize": 8, "ytick.labelsize": 9,
        "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": None}
    with plt.rc_context(style):
        fig, ax = plt.subplots(figsize=(3.6, 2.55))
        _draw_achieved_metric(ax, rows, metric)
        # Fixed margins keep both independent manuscript panels aligned.
        fig.subplots_adjust(left=.395, right=.97, bottom=.30, top=.97)
        key = "stability_relative_difference" if metric == "stability" else "gain_difference"
        complete = all(row[key]["n_resolved"] == planned for row in rows)
        sample = f"{planned} paired seeds" if complete else f"resolved pairs of {planned} planned"
        fig.text(.5, .035, f"Compared with reach-only · {sample}\nPointwise {confidence:g}% intervals",
                 ha="center", fontsize=8)
        ax.set_yticks(range(len(rows)), labels)
        ax.set_ylim(len(rows)-.55, -.55)
        fig.savefig(path, dpi=dpi, facecolor="white")
        plt.close(fig)
    return Path(path)


def write_achieved(report, output_dir, *, sources=(), dpi=600, paper_dir=None):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = [out/"navigation_achieved.json.gz", out/"navigation_achieved_controls.csv.gz",
        out/"navigation_achieved_contrasts.csv.gz", out/"navigation_achieved_pairs.csv.gz"]
    atomic_write_json_gz(paths[0], report)
    atomic_write_csv_gz(paths[1], _control_rows(report))
    atomic_write_csv_gz(paths[2], _contrast_rows(report))
    atomic_write_csv_gz(paths[3], report["pairs"])
    figures = []
    for metric in ("stability", "response"):
        figure = achieved_figure(report, out/f"exp3_achieved_{metric}.png", dpi, metric=metric)
        if figure is not None:
            figures.append(figure)
    paths.extend(figures)
    analysis_sources = [Path(__file__), Path(__file__).resolve().parents[1]/"core/rnn_navigation.py"]
    digest = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    provenance = out/"navigation_achieved_sources.json.gz"
    manifest = dict(source_sha256={Path(p).name: digest(p) for p in sources},
        analysis_source_sha256={p.name: digest(p) for p in analysis_sources},
        artifact_sha256={p.name: digest(p) for p in paths}, dpi=dpi,
        scope="saved validation data only; exploratory achieved-objective contrasts, registered selection and endpoints unchanged")
    if paper_dir is not None and figures:
        directory = Path(paper_dir)
        source_paths = {Path(p).resolve() for p in sources}
        if any((directory/p.name).resolve() in source_paths for p in figures):
            raise ValueError("manuscript figure destination overlaps an input artifact")
        directory.mkdir(parents=True, exist_ok=True)
        exports = {}
        for path in figures:
            destination = directory/path.name
            if destination.resolve() != path.resolve():
                shutil.copyfile(path, destination)
            exports[path.name] = dict(path=str(destination), sha256=digest(destination))
        manifest["manuscript_exports"] = exports
    atomic_write_json_gz(provenance, manifest)
    return paths+[provenance]


def analyze_achieved(run_dir, output_dir=None, dpi=600, paper_dir=None):
    root = Path(run_dir)
    paths = [resolve_artifact(root/name) for name in
        ("bank_records.json", "network_manifest.json", "frozen_navigation.json")]
    records, manifest, envelope = [read_json(p) for p in paths]
    if content_hash(records) != manifest.get("bank_records_sha256"):
        raise ValueError("bank records differ from their archived manifest")
    if content_hash(envelope["payload"]) != envelope["sha256"]:
        raise ValueError("frozen navigation envelope hash mismatch")
    frozen = envelope["payload"]["frozen"]
    validate_freeze(frozen)
    evaluation = evaluate_navigation(frozen, records)
    report = summarize_achieved(records, frozen, manifest["planned_seeds"], evaluation)
    return write_achieved(report, output_dir or root, sources=paths, dpi=dpi, paper_dir=paper_dir)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--paper-dir", type=Path, help="optionally copy both PNG figures to this manuscript figure directory")
    parser.add_argument("--dpi", type=int, default=600)
    args = parser.parse_args(argv)
    for path in analyze_achieved(args.run_dir, args.output_dir, args.dpi, args.paper_dir):
        print(path)


if __name__ == "__main__":
    main()
