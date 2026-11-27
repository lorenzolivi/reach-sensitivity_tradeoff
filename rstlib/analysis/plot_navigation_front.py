"""Empirical navigation front and local exchange from verified saved observations.

This analysis entry point uses every planned control/seed, never fits a new
readout, and never adds interpolated controls. Development and validation have
separate output directories. Validation keeps the development front fixed.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import shutil

from diagnostics import navigation_local_exchange as exchange
from diagnostics import navigation_local_exchange_report as exchange_report
from rstlib.analysis.navigation_pareto import summarize_front
from rstlib.core import navigation_artifacts as archives
from rstlib.core import navigation_storage as storage
from rstlib.core import rnn_navigation as navigation
from rstlib.core.io_utils import resolve_navigation_run
from rstlib.core.navigation_observations import CONTRACT as REACH_CONTRACT, endpoint


CONTRACT = "empirical_navigation_front_saved_data_v1"
ROOT = Path(__file__).resolve().parents[2]


def _hash(path):
    return storage._sha_file(path)


def _read(directory, name):
    return storage.read_json(Path(directory) / name)


def _complete_grid(records, candidates, seeds):
    """Reject incomplete archives rather than silently dropping planned cases."""
    ids = [row["candidate_id"] for row in candidates]
    if len(ids) != len(set(ids)) or len(seeds) != len(set(seeds)):
        raise storage.CheckpointIntegrityError("duplicate planned control or seed")
    expected = {(cid, seed) for cid in ids for seed in seeds}
    actual = [(row["candidate_id"], row["seed"]) for row in records]
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise storage.CheckpointIntegrityError("front analysis requires every planned control/seed, including failures")
    chart = {row["candidate_id"]: row for row in candidates}
    for row in records:
        if any(row.get(key) != chart[row["candidate_id"]][key] for key in ("kappa_act", "eta_G")):
            raise storage.CheckpointIntegrityError("record control coordinates differ from the planned chart")


def _metadata_sources(directories):
    """Small archived ledgers and receipts; no hidden reads of raw trajectories."""
    paths = []
    for directory in directories:
        paths.extend(p for p in directory.glob("*.json*") if p.is_file())
        paths.extend(directory.glob("measurements/*/terminal.json.gz"))
        paths.extend(directory.glob("checkpoints/terminal/*.json.gz"))
    return {str(p.resolve()): _hash(p) for p in sorted(set(paths))}


def load_development(results_root, profile):
    root = Path(results_root).resolve()
    development, reach, fiber = [resolve_navigation_run(root, stage, profile)
                                 for stage in ("development", "reach", "fiber")]
    # The consolidated chart includes the added control unconditionally.
    # A missing extension is an incomplete input, not a smaller replacement chart.
    records, pooled_provenance, cfg, manifest = archives.load_endpoint(development, reach, profile)
    added, fiber_provenance, _, _ = archives.load_fiber(development, reach, fiber, profile)
    records = records + added
    candidates = _read(development, "candidates.json") + _read(fiber, "candidates.json")
    seeds = manifest["planned_seeds"]
    _complete_grid(records, candidates, seeds)
    inference = navigation.navigation_config(**{k: cfg["navigation"][k]
        for k in navigation.navigation_config() if k in cfg["navigation"]})
    summary = navigation.summarize_development(records, candidates, seeds, inference)
    front = summarize_front(summary, candidates)
    return dict(records=records, candidates=candidates, seeds=seeds, cfg=cfg, front=front,
        sources=[development, reach, fiber],
        provenance=dict(pooled=pooled_provenance, fiber=fiber_provenance,
            front_reference="conservative development front reconstructed from verified pooled/fiber observations",
            precision_overlay="excluded: 32-stream extension belongs to development negative exclusion only",
            verification="archived metadata, complete case grid and terminal result identities; raw chunks not rehashed"))


def _validation_receipts(directory, records, manifest, envelope):
    """Read committed case and pooled-measurement receipts without checkpoints."""
    payload = envelope["payload"]
    frozen_endpoint = payload.get("reach_endpoint")
    if not frozen_endpoint or frozen_endpoint.get("contract") != REACH_CONTRACT:
        raise storage.CheckpointIntegrityError("validation lacks the frozen pooled-reach instrument")
    by_key = {(row["candidate_id"], row["seed"]): row for row in manifest["networks"]}
    identity_fields = ("scientific_config_sha256", "source_hashes", "frozen_sha256", "stage", "planned_seeds")
    for row in records:
        name = f"{row['candidate_id']}_s{row['seed']}"
        terminal = _read(directory / "checkpoints" / "terminal", name + ".json.gz")
        body = terminal["payload"]
        if (terminal.get("sha256") != navigation.content_hash(body)
                or body.get("records") != [row]
                or body.get("network") != by_key[row["candidate_id"], row["seed"]]
                or any(body.get("identity", {}).get(k) != manifest.get(k) for k in identity_fields)):
            raise storage.CheckpointIntegrityError("validation terminal case receipt differs from its bank")
        folder = directory / "measurements" / (name + "_pooled_reach")
        receipt_path = folder / "terminal.json.gz"
        if not receipt_path.exists():
            network = by_key[row["candidate_id"], row["seed"]]
            attempted = (row.get("kernel_measurement_status") is not None
                or row.get("kernel_numerical_resolved") is not None
                or network.get("kernel_status") is not None
                or network.get("kernel_failure_receipt") is not None)
            # Both successful and numerically failed probes commit receipts.
            # Only a training failure before the probe can legitimately lack one.
            if (attempted or row.get("status") != "numerical_failure"
                    or network.get("status") != "numerical_failure"):
                raise storage.CheckpointIntegrityError("validation reach lacks its terminal measurement receipt")
            continue
        receipt = storage.read_json(receipt_path)
        state = receipt["state"]
        identity = dict(contract=REACH_CONTRACT, recipe=frozen_endpoint["recipe"],
            network_seed=row["seed"], frozen_endpoint=frozen_endpoint,
            model_sha256=row.get("origin_model_sha256"), source_hashes=manifest["source_hashes"])
        measured = state.get("result", {})
        if (receipt.get("identity_sha256") != navigation.content_hash(identity)
                or receipt.get("state_sha256") != navigation.content_hash(state)
                or measured.get("recipe") != frozen_endpoint["recipe"]
                or measured.get("seed") != row["seed"]
                or any(measured.get(k) != row.get("origin_model_sha256")
                       for k in ("model_sha256_before", "model_sha256_after"))):
            raise storage.CheckpointIntegrityError("validation pooled-reach receipt identity differs")
        if any(not _same_reduction(row.get(k), v) for k, v in endpoint(measured).items()):
            raise storage.CheckpointIntegrityError("validation reach fields differ from the saved stream scores")


def _same_reduction(left, right):
    """Allow archived SciPy quantile roundoff, never identity or category changes."""
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_same_reduction(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_same_reduction(a, b) for a, b in zip(left, right))
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return math.isclose(left, right, rel_tol=1e-11, abs_tol=1e-12)
    return left == right


def load_validation(results_root, profile):
    directory = resolve_navigation_run(Path(results_root).resolve(), "validation", profile)
    cfg, manifest, records, review = archives.verify_parent(directory, profile, stages=("validation",))
    envelope = _read(directory, "frozen_navigation.json")
    payload = envelope["payload"]
    if envelope.get("sha256") != navigation.content_hash(payload):
        raise storage.CheckpointIntegrityError("frozen navigation envelope checksum differs")
    frozen = payload["frozen"]
    navigation.validate_freeze(frozen)
    candidates = _read(directory, "candidates.json")
    seeds = frozen["validation_seeds"]
    if (manifest.get("frozen_sha256") != envelope["sha256"]
            or manifest["source_hashes"] != payload.get("source_hashes")
            or manifest["scientific_config_sha256"] != payload.get("scientific_config_sha256")
            or payload.get("scientific_config_sha256") != navigation.content_hash(payload["scientific_config"])
            or payload.get("validation_seeds") != seeds or manifest["planned_seeds"] != seeds
            or candidates != frozen["candidates"]
            or any(row.get("status") not in ("complete", "numerical_failure") for row in manifest["networks"])):
        raise storage.CheckpointIntegrityError("validation archive differs from the frozen chart, seeds or identity")
    _complete_grid(records, candidates, seeds)
    _validation_receipts(directory, records, manifest, envelope)
    # Select no new front edges using validation outcomes.
    front = summarize_front(frozen["development"], candidates, frozen=frozen)
    return dict(records=records, candidates=candidates, seeds=seeds, cfg=cfg, front=front,
        sources=[directory], provenance=dict(archive=review, frozen_sha256=envelope["sha256"],
            front_reference="unchanged conservative front from the frozen development summary",
            verification="completed bank, frozen identity and terminal case/measurement receipts; raw chunks not rehashed"))


def _write_json(path, value):
    payload = json.dumps(exchange._clean(value), indent=2, sort_keys=True, allow_nan=False) + "\n"
    with storage._atomic_binary(path) as handle:
        handle.write(payload.encode())


def _write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in row.items()})


def default_output(results_root, phase, profile):
    # Keep derived tables beside their source bank, outside its committed rnn/
    # contents. Imported legacy folders follow the same archive resolver.
    return resolve_navigation_run(results_root, phase, profile).parent / "pareto_front"


def _output_guard(output, sources, phase, profile):
    for source in sources:
        if output == source or source in output.parents or output in source.parents:
            raise ValueError("Pareto output must be separate from every source archive")
    marker = output / "pareto_front_provenance.json"
    if output.exists() and any(output.iterdir()):
        if not marker.exists():
            raise ValueError("nonempty Pareto output lacks its analysis provenance")
        old = json.loads(marker.read_text())
        if (old.get("contract"), old.get("phase"), old.get("profile")) != (CONTRACT, phase, profile):
            raise ValueError("output belongs to another analysis phase or profile")


def analyze(results_root="results", *, profile="full", phase="development", output=None,
            replicates=2000, seed=20261427, dpi=600, export_manuscript=False):
    if profile not in ("smoke", "full") or phase not in ("development", "validation"):
        raise ValueError("invalid Pareto phase or profile")
    if dpi < 400:
        raise ValueError("Pareto publication figures require at least 400 dpi")
    if export_manuscript and profile != "full":
        raise ValueError("smoke results cannot replace manuscript figures")
    loader = load_development if phase == "development" else load_validation
    bundle = loader(results_root, profile)
    output = Path(output or default_output(results_root, phase, profile)).resolve()
    _output_guard(output, bundle["sources"], phase, profile)
    inputs = _metadata_sources(bundle["sources"])
    shared = bundle["cfg"]["shared"]
    result = exchange.analyze(bundle["records"], bundle["front"]["conservative_front_candidate_ids"],
        (shared["tau_min"], shared["tau_max"]), replicates=replicates, seed=seed)
    result["metadata"].update(phase=phase, profile=profile,
        n_network_realizations=len(bundle["records"]), n_operating_points=len(bundle["candidates"]),
        main_front_coordinates="linear fitted stability S=1/I_c and logarithmic horizon R=log(H_probe)",
        front_resolution="finite measured control grid; seed realizations are replicates, not additional controls; no synthetic densification",
        main_rate_selection="all adjacent registered-development-front pairs, independent of observed sign or interval precision",
        evidence_status="provisional development" if phase == "development" else "independent validation, fixed development comparisons")
    output.mkdir(parents=True, exist_ok=True)
    # Claim the analysis directory before writing products. A failed first run
    # remains rerunnable; a failed rerender cannot leave a stale complete marker.
    _write_json(output / "pareto_front_provenance.json", dict(contract=CONTRACT,
        phase=phase, profile=profile, status="running", source_sha256=inputs))
    for name, rows in (("controls", result["controls"]), ("contrasts", result["contrasts"]),
                       ("seed_pairs", result["seed_pairs"])):
        _write_csv(output / f"local_exchange_{name}.csv", rows)
    _write_json(output / "local_exchange_metadata.json", result["metadata"])
    _write_json(output / "conservative_front_reference.json", bundle["front"])
    report = exchange_report.report_lines(result)
    if phase == "validation":
        report[2] = ("Independent validation observations on the fixed development control graph. "
                     "The front comparisons were not reselected using validation outcomes.")
        report = [line.replace("Independent validation will determine whether these development-local effects reproduce.",
                              "These validation estimates assess the same development-local comparisons.") for line in report]
        report = [line.replace(
            "A useful next check is to keep these development control pairs and local coefficients fixed, "
            "then compare their predicted reach increments with independent validation networks.",
            "This report evaluates the fixed development control pairs on independent validation networks.")
            for line in report]
    (output / "local_exchange_report.txt").write_text("\n".join(report) + "\n")
    exchange_report.plot(result, output)
    from rstlib.analysis.navigation_front_figure import render
    figure, figure_metadata = render(output, output, dpi=dpi)
    fisher_review = None
    if phase == "validation":
        # These saved-spectrum diagnostics use the same verified complete bank.
        # Their descriptive cap sweep cannot alter the frozen front comparison.
        from rstlib.analysis.navigation_fisher import analyze as analyze_fisher
        analyze_fisher(bundle, output / "fisher", replicates=replicates, seed=seed, dpi=dpi)
        fisher_review = dict(path="fisher/fisher_review.json",
                             sha256=_hash(output / "fisher" / "fisher_review.json"))
    # A repeated report must never describe inputs that changed during analysis.
    if any(_hash(path) != digest for path, digest in inputs.items()):
        raise storage.CheckpointIntegrityError("source metadata changed during Pareto analysis")
    provenance = dict(contract=CONTRACT, phase=phase, profile=profile, status="complete",
        generated_utc=datetime.now(timezone.utc).isoformat(), source_sha256=inputs,
        archive_verification=bundle["provenance"], records_sha256=navigation.content_hash(bundle["records"]),
        planned_seeds=bundle["seeds"], candidate_ids=[r["candidate_id"] for r in bundle["candidates"]],
        bootstrap_replicates=replicates, bootstrap_seed=seed,
        analysis_source_sha256={str(p.resolve()): _hash(p) for p in (
            Path(__file__), Path(exchange.__file__), Path(exchange_report.__file__),
            Path(__file__).with_name("navigation_front_figure.py"),
            Path(__file__).with_name("navigation_pareto.py"), Path(archives.__file__),
            Path(navigation.__file__), Path(storage.__file__))},
        figure=figure_metadata, fisher_review=fisher_review,
        artifact_sha256={p.name: _hash(p) for p in sorted(output.iterdir())
            if p.is_file() and p.name not in ("pareto_front_provenance.json", "exp3_pareto_front_sources.json")},
        scope="Artifact-only empirical front and local exchange; no training, forward measurements, frozen selection or primary verdict changed.")
    _write_json(output / "pareto_front_provenance.json", provenance)
    if export_manuscript:
        destination = ROOT / "latex" / "figures"
        destination.mkdir(parents=True, exist_ok=True)
        exported = {}
        for source in (figure, Path(figure_metadata["images"]["exchange"])):
            shutil.copyfile(source, destination / source.name)
            exported[source.name] = _hash(source)
        # Keep the export receipt with the analysis; it references the completed
        # provenance and is excluded from its hashes to avoid a circular digest.
        export_receipt = dict(
            phase=phase, profile=profile, source_directory=str(output), image_sha256=_hash(figure),
            analysis_provenance_sha256=_hash(output / "pareto_front_provenance.json"),
            exported_image_sha256=exported, provisional=phase == "development")
        if phase == "validation":
            for name in ("exp3_fisher_quality.png", "exp3_fisher_cap_path.png"):
                source = output / "fisher" / name
                shutil.copyfile(source, destination / name)
                exported[name] = _hash(source)
            export_receipt.update(exported_image_sha256=exported,
                                  fisher_review_sha256=fisher_review["sha256"])
        _write_json(output / "exp3_pareto_front_sources.json", export_receipt)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("smoke", "full"), default="full")
    parser.add_argument("--phase", choices=("development", "validation"), default="development")
    parser.add_argument("--results-root", type=Path, default=ROOT / "results")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--replicates", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261427)
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument("--export-manuscript", action="store_true")
    args = parser.parse_args(argv)
    output = analyze(args.results_root, profile=args.profile, phase=args.phase, output=args.output,
        replicates=args.replicates, seed=args.seed, dpi=args.dpi, export_manuscript=args.export_manuscript)
    print(f"[ok] Experiment 3 {args.phase} Pareto front -> {output}")


if __name__ == "__main__":
    main()
