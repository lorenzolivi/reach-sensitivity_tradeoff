"""Rebuild the navigation map from a verified pooled reach overlay, offline."""
from pathlib import Path

from rstlib.core import navigation_storage as storage
from rstlib.core.rnn_navigation import summarize_development, development_prediction_coverage, navigation_config
from rstlib.analysis.navigation_pareto import summarize_front, front_figure
from rstlib.core.navigation_artifacts import load_endpoint
from rstlib.core.io_utils import resolve_navigation_path


def analyze_reach(data_dir, output_dir=None, *, dpi=600):
    data, out = Path(data_dir).resolve(), Path(output_dir or data_dir).resolve()
    if dpi < 400:
        raise ValueError("reach figures require at least 400 dpi")
    plan = storage.read_json(data / "plan.json.gz")
    parent = resolve_navigation_path(data / plan["parent_relative_path"]).resolve()
    records, provenance, cfg, manifest = load_endpoint(parent, data, plan["profile"])
    candidates = storage.read_json(storage.resolve_artifact(parent / "candidates.json"))
    inference = {k: cfg["navigation"][k] for k in navigation_config() if k in cfg["navigation"]}
    development = summarize_development(records, candidates, manifest["planned_seeds"], inference)
    coverage = development_prediction_coverage(records, candidates, manifest["planned_seeds"], inference)
    front = summarize_front(development, candidates)
    front["prediction_coverage"] = coverage
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, value in (("development_records_with_reach", records), ("development_map", development),
                        ("navigation_pareto", front), ("navigation_reach_provenance", provenance)):
        p = out / f"{name}.json.gz"
        storage.atomic_write_json_gz(p, value)
        paths.append(p)
    rows = []
    for record in records:
        for point in record.get("reach_prefix", {}).get("scores", []):
            rows.append(dict(candidate_id=record["candidate_id"], seed=record["seed"],
                tau=point["tau"], score=point["mean"], standard_error=point["standard_error"],
                lower=point["simultaneous_interval"][0], upper=point["simultaneous_interval"][1],
                classification=point["threshold_classification"],
                total_fitting_samples=plan["recipe"]["total_fitting_samples"]))
    p = out / "navigation_reach_scores.csv.gz"
    storage.atomic_write_csv_gz(p, rows)
    paths.append(p)
    p = out / "navigation_prediction_coverage.csv.gz"
    storage.atomic_write_csv_gz(p, coverage["candidates"])
    paths.append(p)
    paths.append(front_figure(front, out / "exp3_navigation_pareto.png", dpi))
    if rows:
        import matplotlib.pyplot as plt
        import numpy as np
        fig, ax = plt.subplots(figsize=(8, 4.8))
        for candidate in candidates:
            selected = [r for r in records if r["candidate_id"] == candidate["candidate_id"] and r.get("reach_prefix")]
            if not selected:
                continue
            beta = np.mean([r["beta"] for r in selected if r.get("beta") is not None])
            scores = np.asarray([[p["mean"] for p in r["reach_prefix"]["scores"]] for r in selected])
            ax.plot(plan["recipe"]["taus"], np.median(scores, axis=0),
                    color=plt.get_cmap("viridis")(np.clip(beta, 0, 1)), alpha=.7, lw=1.2)
        ax.axhline(.5, color=".4", ls="--", lw=1)
        ax.set(xscale="log", xlabel="Filter time scale", ylabel="Median held-out score across training seeds",
               title="Pooled readout across the control chart")
        fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, 1), cmap="viridis"), ax=ax,
                     label="Mean training-condition fitted β")
        fig.tight_layout()
        p = out / "exp3_pooled_reach.png"
        fig.savefig(p, dpi=dpi)
        plt.close(fig)
        paths.append(p)
    p = out / "navigation_reach_figure_sources.json.gz"
    storage.atomic_write_json_gz(p, dict(dpi=dpi, provenance=provenance,
        source_sha256={n: storage._sha_file(data/n) for n in
            ["plan.json.gz", "reach_identity.json.gz", "summary.json.gz", "results.json.gz"]},
        analysis_source_sha256={str(q): storage._sha_file(q) for q in
            [Path(__file__), Path(__file__).with_name("navigation_pareto.py"),
             Path(__file__).resolve().parents[1] / "core/navigation_artifacts.py",
             Path(__file__).resolve().parents[1] / "core/navigation_observations.py",
             Path(__file__).resolve().parents[1] / "core/rnn_navigation.py"]},
        artifact_sha256={q.name: storage._sha_file(q) for q in paths},
        scope="Saved-data analysis; original records retained; requirements and fibers await new review. Old scaling recipe does not validate this endpoint."))
    return paths + [p]
