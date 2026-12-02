"""Rebuild the V1 manuscript figures and numerical analyses from completed full runs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from plot import resolve_decoupling_run, resolve_maintenance_run
from rstlib.core import navigation_storage as storage
from rstlib.core.io_utils import resolve_navigation_run

REPO = Path(__file__).resolve().parents[1]
REFERENCE = REPO / "protocols" / "manuscript_figures.sha256"


def figure_hashes():
    return {name: digest for digest, name in
            (line.split() for line in REFERENCE.read_text().splitlines())}


def verify_figures(directory, references, *, published):
    names = {path.name for path in directory.iterdir()}
    if names != references.keys():
        raise ValueError(f"manuscript figure set differs: missing {sorted(references.keys() - names)}, "
                         f"unexpected {sorted(names - references.keys())}")
    actual = {name: hashlib.sha256((directory / name).read_bytes()).hexdigest() for name in sorted(names)}
    if published:
        changed = [name for name in actual if actual[name] != references[name]]
        if changed:
            raise ValueError(f"rendered figures differ from the published PNGs: {', '.join(changed)}")
    return actual


def analysis_module(name, *args):
    subprocess.run([sys.executable, "-m", name, *map(str, args)], cwd=REPO, check=True)


def rebuild(root, analysis, figures):
    from diagnostics.navigation_spectral_ccdf import analyze_validation
    from rstlib.analysis import navigation_achieved, navigation_fisher, navigation_reach_validation
    from rstlib.analysis.manuscript_tables import experiment_tables, navigation_tables
    from rstlib.core.rnn_navigation import evaluate_navigation
    from rstlib.analysis.navigation_lyapunov_extension import summarize_paper_lyapunov
    from rstlib.analysis.navigation_reach_validation_figures import render
    from rstlib.analysis.plot_navigation_front import load_validation
    from rstlib.core.navigation_storage import read_json, resolve_artifact
    from scripts.navigation_validation_workflow import export_figures

    decoupling = resolve_decoupling_run(root, "full", "synthetic", source=os.environ.get("X_DECOUPLING_SOURCE"))
    maintenance = resolve_maintenance_run(root, "full")
    bank = resolve_navigation_run(root, "validation", "full")
    calibration = resolve_navigation_run(root, "lyapunov_calibration", "full")
    for run in (maintenance, bank, calibration, resolve_navigation_run(root, "reach_validation", "full"),
                resolve_navigation_run(root, "reach_calibration", "full")):
        if not run.is_dir():
            raise FileNotFoundError(f"missing full manuscript run: {run}")

    analysis.mkdir(parents=True, exist_ok=True)
    print("Rendering the theoretical figures", flush=True)
    analysis_module("rstlib.analysis.manuscript_figures", "--outdir", figures)
    (figures / "tail_channel_consistency.csv").replace(analysis / "tail_channel_consistency.csv")
    print("Rebuilding the decoupling and maintenance results", flush=True)
    analysis_module("rstlib.analysis.plot_rnn_decoupling", decoupling, "--dataset", "synthetic",
                    "--paper-population", "--paper-dir", figures)
    analysis_module("rstlib.analysis.rnn_holding_manuscript", "--run-dir", maintenance, "--paper-dir", figures)
    for experiment, run in (("exp0", decoupling), ("exp1", maintenance)):
        analysis_module("rstlib.analysis.spectral_regime", "--experiment", experiment, "--run-dir", run,
                        "--paper-dir", figures)

    print("Rebuilding navigation attainment, achieved contrasts, spectra and Fisher results", flush=True)
    chart = load_validation(root, "full")
    frozen_path = resolve_artifact(bank / "frozen_navigation.json")
    frozen = read_json(frozen_path)["payload"]["frozen"]
    evaluation = evaluate_navigation(frozen, chart["records"])
    storage.atomic_write_json_gz(analysis / "navigation_evaluation.json.gz", evaluation)
    achieved = navigation_achieved.summarize_achieved(chart["records"], frozen, chart["seeds"], evaluation)
    navigation_achieved.write_achieved(achieved, analysis / "achieved", sources=[
        resolve_artifact(bank / "bank_records.json"), resolve_artifact(bank / "network_manifest.json"),
        frozen_path], paper_dir=figures)
    analyze_validation(bank, analysis / "spectra", paper_dir=figures)
    fisher = analysis / "fisher"
    navigation_fisher.analyze(chart, fisher)
    for name in (*navigation_fisher.QUALITY_FIGURE_NAMES, "exp3_fisher_cap_path.png"):
        shutil.copyfile(fisher / name, figures / name)

    print("Rebuilding the empirical Pareto front, paired rates and Lyapunov checks", flush=True)
    paired = navigation_reach_validation.analyze(root, output=analysis / "front", publication_only=True)
    front_path = paired / "reach_validation.json"
    render(front_path)
    export_figures(paired, figures)
    storage.atomic_write_json(analysis / "lyapunov.json", summarize_paper_lyapunov(bank, calibration))
    return {**experiment_tables(decoupling, maintenance),
            **navigation_tables(frozen, evaluation, achieved, read_json(front_path))}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path(os.environ.get("RESULTS_DIR", REPO / "results")))
    parser.add_argument("--verify-published", action="store_true",
                        help="verify the original manuscript PNG checksums and the experimental tables at printed precision")
    args = parser.parse_args(argv)
    root = args.results_dir.resolve()
    if not root.is_dir():
        parser.exit(1, f"missing results directory: {root}\n")
    output = root / "paper"
    reference = figure_hashes()
    with storage.exclusive_lock(output, filename=".release.lock"):
        destination = output / "figures"
        if destination.exists():
            unexpected = [p.name for p in destination.iterdir() if p.name not in reference or not p.is_file()]
            if unexpected:
                raise ValueError(f"unexpected files in manuscript figure directory {destination}: {unexpected}")
        # A failed render or mismatched checksum cannot publish a partial figure set.
        with tempfile.TemporaryDirectory(prefix=".render-", dir=output) as temp:
            rendered = Path(temp)
            tables = rebuild(root, output / "analysis", rendered)
            if args.verify_published:
                reference_tables = json.loads(REFERENCE.with_name("manuscript_tables.json").read_text())
                changed = sorted(k for k in reference_tables.keys() | tables.keys()
                                 if tables.get(k) != reference_tables.get(k))
                if changed:
                    raise ValueError(f"experimental tables differ from the manuscript: {', '.join(changed)}")
            hashes = verify_figures(rendered, reference, published=args.verify_published)
            destination.mkdir(exist_ok=True)
            for name in hashes:
                (rendered / name).replace(destination / name)
        storage.atomic_write_json(output / "experimental_tables.json", tables)
        storage.atomic_write_json(output / "figure_sha256.json", hashes)
    print(f"Rebuilt {len(hashes)} manuscript figures and {len(tables)} experimental tables in {output}.", flush=True)
    if args.verify_published:
        print("All figure checksums and printed table values match the manuscript.", flush=True)


if __name__ == "__main__":
    main()
