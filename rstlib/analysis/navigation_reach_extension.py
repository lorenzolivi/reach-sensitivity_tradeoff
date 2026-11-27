"""Review reach estimates from frozen networks at longer target time constants.

The reconstruction probe supplies an experimental reach proxy, not a direct
measurement of the formal learnability window. Unresolved estimates keep bounds.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from rstlib.core import navigation_storage as storage
from rstlib.core.navigation_reach_extension_artifacts import load
from rstlib.core.io_utils import resolve_navigation_path
from rstlib.analysis import navigation_exchange as exchange


def analyze(source, output=None, *, dpi=600):
    if dpi < 400:
        raise ValueError("publication figures require at least 400 dpi")
    source = Path(source).resolve()
    output = Path(output).resolve() if output else source/"analysis"
    # Analysis may live under this supplementary archive, but not overwrite its ledgers.
    if output == source or output in source.parents:
        raise ValueError("use a distinct analysis directory")
    values = load(source)
    plan = values["plan"]
    if source in output.parents and output != source/"analysis" and source/"analysis" not in output.parents:
        raise ValueError("nested analysis output must stay under source/analysis")
    parents = [resolve_navigation_path(plan["source"]).resolve()]
    if plan.get("calibration_evidence"):
        parents.append(resolve_navigation_path(plan["calibration_evidence"]["summary"]).resolve().parent)
    if any(output == p or p in output.parents or output in p.parents for p in parents):
        raise ValueError("analysis output overlaps a parent or calibration archive")
    marker = output/"reach_extension_figure_sources.json.gz"
    names = {"reach_extension_analysis.json.gz", "reach_extension_scores.csv.gz", "exp3_reach_extension.png", marker.name}
    if output.exists() and any(output.iterdir()):
        if not marker.is_file() or marker.is_symlink():
            raise ValueError("nonempty output lacks reach extension analysis provenance")
        previous = storage.read_json(marker)
        if previous.get("source") != str(source) or any(p.name not in names for p in output.iterdir()):
            raise ValueError("output belongs to another source or contains unrelated files")
        if previous.get("status") == "complete" and any(
                not (output/name).is_file() or (output/name).is_symlink() or storage._sha_file(output/name) != digest
                for name, digest in previous["artifact_sha256"].items()):
            raise storage.CheckpointIntegrityError("analysis products changed outside this workflow")
    report = exchange.summarize(values["results"], plan)
    report.update(phase=plan["phase"], primary_total_fitting_samples=plan["settings"]["primary_total_fitting_samples"],
        scope="Supplementary longer-reach evidence at fixed primary fitting budget; original primary endpoints unchanged",
        next_decision="Assess censoring and precision under the declared protocol; a supplementary subset is not a whole-chart Pareto verification")
    report["limitations"] = [s.replace("three calibration seeds", "a small calibration seed sample") for s in report["limitations"]]
    output.mkdir(parents=True, exist_ok=True)
    products = [output/"reach_extension_analysis.json.gz", output/"reach_extension_scores.csv.gz", output/"exp3_reach_extension.png"]
    if any(p.is_symlink() for p in [*products, output/"reach_extension_figure_sources.json.gz"]):
        raise ValueError("analysis products cannot be symlinks")
    inputs = {str(source/(name+".json.gz")): storage._sha_file(source/(name+".json.gz")) for name in values}
    storage.atomic_write_json_gz(marker, dict(source=str(source), status="running", source_sha256=inputs))
    storage.atomic_write_json_gz(products[0], report)
    storage.atomic_write_csv_gz(products[1], report["scores"])
    exchange._figure(report, products[2], dpi)
    if any(storage._sha_file(p) != digest for p, digest in inputs.items()):
        raise storage.CheckpointIntegrityError("source changed during reach extension analysis")
    storage.atomic_write_json_gz(marker, dict(
        source=str(source), status="complete", source_sha256=inputs, phase=plan["phase"],
        analysis_source_sha256={str(p): storage._sha_file(p) for p in (Path(__file__), Path(exchange.__file__))},
        artifact_sha256={p.name: storage._sha_file(p) for p in products},
        verification="metadata and terminal result receipts verified; raw chunks not rehashed; no forward measurements"))
    return products


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dpi", type=int, default=600)
    args = parser.parse_args(argv)
    for path in analyze(args.source, args.output, dpi=args.dpi):
        print(path)


if __name__ == "__main__":
    main()
