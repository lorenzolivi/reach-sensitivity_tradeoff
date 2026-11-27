"""Supplemental reach–stability map; never admits a new frozen-front point.

Plot Fisher stability against logarithmic reach R_hat = log H_hat, where H_hat
is the experimental reach estimate. Relative exchange rates use log R_hat and
log S_hat; they are not ordinary slopes between these displayed coordinates.
The map compares dynamical regimes, not newly named physical phases. A stored
``phase`` identifies an operational stage such as calibration or confirmation.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from diagnostics import navigation_local_exchange as exchange
from diagnostics import navigation_local_exchange_report as exchange_report
from rstlib.analysis import plot_navigation_front as front
from rstlib.analysis.navigation_front_figure import render
from rstlib.core import navigation_storage as storage
from rstlib.core.navigation_refinement_artifacts import load_refinement
from rstlib.core.io_utils import resolve_navigation_path


def _network_rows(records, metadata):
    """All realized seed rows, including controls without axis-aligned edges."""
    rows = []
    for record in records:
        beta = exchange._number(record.get("beta_diagnostic"))
        info = exchange._number(record.get("information_diagnostic"))
        resolved = record.get("origin_numerical_resolved", record.get("numerical_resolved")) is True
        stability = 1/info if resolved and math.isfinite(beta) and math.isfinite(info) and min(beta, info) > 0 else math.nan
        if "kernel_numerical_resolved" in record:
            reach_resolved = record["kernel_numerical_resolved"] is True
        elif "kernel_measurement_status" in record:
            reach_resolved = record["kernel_measurement_status"] == "complete"
        else:
            reach_resolved = resolved
        scores = np.asarray((record.get("reach_precision") or {}).get("replicate_scores", []), float)
        mean = scores.mean(axis=0)[None, :] if reach_resolved and scores.size else np.full((1, len(metadata["taus"])), np.nan)
        horizon = exchange._horizons(np.asarray(metadata["taus"]), mean, metadata["threshold"])
        rows.append(dict(control_id=record["candidate_id"], seed=record["seed"], present=True,
            status=horizon["status"][0], stability=stability,
            **{key: math.exp(float(horizon[name][0])) for key, name in (("reach", "point"), ("lower", "lower"), ("upper", "upper"))}))
    return rows


def analyze(source, output, *, profile="full", results_root="results", replicates=2000, seed=20261711, dpi=600):
    supplied_output = Path(output)
    if supplied_output.is_symlink():
        raise ValueError("supplemental analysis output cannot be a symlink")
    source, output = Path(source).resolve(), supplied_output.resolve()
    cfg, manifest, records, verification = load_refinement(source, profile)
    plan = storage.read_json(source / "plan.json.gz")
    design = storage.read_json(source / "refinement_design.json.gz")["payload"]
    candidates = list(plan["candidates"])
    parents, parent_verification = [], None
    if verification["stage"] == "calibration":
        parent = front.load_development(results_root, profile)
        pooled = parent["provenance"]["pooled"]
        if (parent["seeds"] != plan["planned_seeds"] or pooled["recipe"] != plan["recipe"]
                or pooled["original_records_sha256"] != design["parent_records_sha256"]
                or pooled["reach_identity_sha256"] != design["pooled_parent_identity_sha256"]
                or pooled["results_sha256"] != design["pooled_parent_results_sha256"]):
            raise storage.IdentityMismatch("refinement cannot mix parents, seeds or reach instruments")
        records = parent["records"] + records
        candidates = parent["candidates"] + candidates
        parents, parent_verification = parent["sources"], parent["provenance"]
    front._complete_grid(records, candidates, plan["planned_seeds"])
    protected_parents = [resolve_navigation_path(source / path).resolve()
                         for path in plan.get("parent_relative_paths", {}).values()]
    for directory in [source, *parents, *protected_parents]:
        if directory == source and output == source / "analysis":
            continue
        if output == directory or output in directory.parents or directory in output.parents:
            raise ValueError("supplemental analysis output must be separate from source archives")
    if output.exists() and (not output.is_dir() or any(path.is_symlink() for path in output.rglob("*"))):
        raise ValueError("supplemental analysis requires a directory without symlink products")
    marker = output / "refinement_front_provenance.json"
    if output.exists() and any(output.iterdir()) and not marker.exists():
        raise ValueError("supplemental analysis requires its own output directory")
    if marker.exists():
        previous = storage.read_json(marker)
        if previous.get("source") != str(source) or previous.get("design_sha256") != plan["design_sha256"]:
            raise storage.IdentityMismatch("supplemental analysis directory belongs to another design")
    inputs = front._metadata_sources([source, *parents])
    # No newly measured control is silently treated as a registered front.
    result = exchange.analyze(records, [], (cfg["shared"]["tau_min"], cfg["shared"]["tau_max"]),
        replicates=replicates, seed=seed)
    result["metadata"].update(phase="supplemental " + verification["stage"], profile=profile,
        evidence_status="objective map only; response qualification pending", qualification_status=plan["qualification_status"],
        n_network_realizations=len(records), n_operating_points=len(candidates),
        frozen_front_admission=False, registered_front_comparisons="none; supplemental controls are unqualified")
    output.mkdir(parents=True, exist_ok=True)
    provenance = dict(status="running", source=str(source), design_sha256=plan["design_sha256"],
        refinement_verification=verification, parent_verification=parent_verification, source_sha256=inputs)
    front._write_json(marker, provenance)
    for name in ("controls", "contrasts", "seed_pairs"):
        front._write_csv(output / f"local_exchange_{name}.csv", result[name])
    front._write_csv(output / "local_exchange_networks.csv", _network_rows(records, result["metadata"]))
    front._write_json(output / "local_exchange_metadata.json", result["metadata"])
    exchange_report.plot(result, output)
    figure, figure_metadata = render(output, dpi=dpi)
    if any(storage._sha_file(path) != digest for path, digest in inputs.items()):
        raise storage.CheckpointIntegrityError("source changed during supplemental analysis")
    provenance.update(status="complete", figure=figure_metadata,
        scope="All planned objective observations retained; no response qualification, frozen selection or original validation verdict changed.")
    front._write_json(marker, provenance)
    return figure, provenance


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", choices=("smoke", "full"), default="full")
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    parser.add_argument("--replicates", type=int, default=2000)
    parser.add_argument("--dpi", type=int, default=600)
    args = parser.parse_args(argv)
    path, _ = analyze(args.source, args.output, profile=args.profile, results_root=args.results_root, replicates=args.replicates, dpi=args.dpi)
    print(path)


if __name__ == "__main__":
    main()
