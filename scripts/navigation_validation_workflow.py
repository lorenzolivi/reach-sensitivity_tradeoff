"""Complete or replot the six-control full-validation publication measurements."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path

from rstlib.core import navigation_storage as storage
from rstlib.core.io_utils import resolve_navigation_run
from rstlib.core.navigation_reach_extension_artifacts import load as load_extension
from rstlib.experiments import rnn_navigation_reach_extension as measurement

PROTOCOLS = Path(__file__).resolve().parents[1] / "protocols" / "exp3"
CALIBRATION = PROTOCOLS / "reach_calibration.json"
VALIDATION = PROTOCOLS / "reach_validation.json"
DECLARATION = PROTOCOLS / "reach_validation_analysis.md"
FRONT = PROTOCOLS / "uniform_front_analysis.md"
MANUSCRIPT_FIGURES = PROTOCOLS.parents[1] / "latex" / "figures"
EXPORT_NAMES = {
    "exp3_pareto_front.png": "exp3_uniform_pareto_front.png",
    "exp3_relative_exchange.png": "exp3_uniform_relative_exchange.png",
}


def same_instrument(protocol, template):
    return all(protocol.get(k) == template[k] for k in ("contract", "phase", "selection", "readout"))


def validation_protocol(calibration, destination):
    """Pin the calibration verified for this run before measuring its validation cohort."""
    template = json.loads(VALIDATION.read_text())
    cached = load_extension(calibration)
    if (not same_instrument(cached["plan"]["protocol"], json.loads(CALIBRATION.read_text()))
            or cached["summary"]["optimizer_updates"] != 0):
        raise ValueError("calibration archive does not match the declared instrument and development cohort")
    summary = calibration / "summary.json.gz"
    digest = storage._sha_file(summary)
    protocol = dict(template, calibration_evidence=dict(summary=str(summary.resolve()), sha256=digest),
        notes="Uniform six-control validation. Declared reach comparisons SHA-256 "
              + storage._sha_file(DECLARATION) + ". Uniform frontier analysis SHA-256 " + storage._sha_file(FRONT) + ".")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        saved = json.loads(destination.read_text())
        if saved != protocol:
            raise ValueError(f"existing publication measurement protocol differs at {destination}")
    else:
        storage.atomic_write_json(destination, protocol)
    return destination


def measure(parent, target, protocol, device):
    if not (target / "summary.json.gz").exists():
        if device == "auto":
            device = "cuda" if measurement.nav.shared._torch().cuda.is_available() else "cpu"
        resume = (target / "reach_extension_identity.json.gz").is_file()
        measurement.run(parent, target, "full", protocol=protocol, device=device, resume=resume)


def export_figures(output, destination):
    """Copy both verified PNGs and record the manuscript names alongside the analysis."""
    report = output / "reach_validation.json"
    figures = output / "figures"
    receipt_bytes = (figures / "figure_sources.json").read_bytes()
    receipt = json.loads(receipt_bytes)
    if (receipt["input_file"] != report.name or receipt["input_sha256"] != storage._sha_file(report)
            or set(receipt["artifact_sha256"]) != set(EXPORT_NAMES)):
        raise storage.CheckpointIntegrityError("figure receipt differs from the paired analysis or expected PNGs")

    # Stage both images before replacing either destination. A stale or damaged
    # source therefore leaves both existing manuscript figures in place.
    exported = {}
    with ExitStack() as staged:
        for archive_name, manuscript_name in EXPORT_NAMES.items():
            data = (figures / archive_name).read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            if digest != receipt["artifact_sha256"][archive_name]:
                raise storage.CheckpointIntegrityError(f"{archive_name} differs from its figure receipt")
            target = staged.enter_context(storage._atomic_binary(destination / manuscript_name))
            target.write(data)
            exported[manuscript_name] = digest
    for filename, digest in exported.items():
        if storage._sha_file(destination / filename) != digest:
            raise storage.CheckpointIntegrityError(f"exported figure differs from {filename}")
    storage.atomic_write_json(figures / "manuscript_export.json", dict(
        destination=str(destination.resolve()), archive_to_manuscript=EXPORT_NAMES,
        paired_analysis_sha256=receipt["input_sha256"], dpi=receipt["dpi"],
        figure_sources_sha256=hashlib.sha256(receipt_bytes).hexdigest(),
        exported_image_sha256=exported))


def plot(root, source, *, dpi=600, export_manuscript=False):
    from rstlib.analysis import navigation_reach_validation as paired
    from rstlib.analysis.navigation_reach_validation_figures import render

    output = source.parent / "paired_analysis"
    if not (source / "summary.json.gz").is_file():
        raise FileNotFoundError(f"Missing completed uniform reach supplement at {source}. "
                                "Run the finish command on the saved validation bank.")
    with storage.exclusive_lock(output, filename=".publication.lock"):
        paired.analyze(root, source=source, output=output)
        for image in render(output / "reach_validation.json", dpi=dpi):
            print(image, flush=True)
        if export_manuscript:
            export_figures(output, MANUSCRIPT_FIGURES)


def finish(root, *, device):
    parent = resolve_navigation_run(root, "validation", "full")
    manifest = storage.read_json(parent / "network_manifest.json")
    seeds = manifest["planned_seeds"]
    controls = json.loads(VALIDATION.read_text())["selection"]["candidate_ids"]
    available = {(row["candidate_id"], row["seed"]) for row in manifest["networks"]}
    required = {(control, seed) for control in controls for seed in seeds}
    if (manifest.get("status") != "complete" or manifest.get("stage") != "validation"
            or len(seeds) != 24 or len(set(seeds)) != 24 or not required.issubset(available)):
        raise ValueError("The publication workflow needs a completed validation bank with all six controls "
                         "on 24 paired seeds. Use X_NAV_REGISTERED_ONLY=1 for a custom validation design.")
    target = resolve_navigation_run(root, "reach_validation", "full")
    if not (target / "summary.json.gz").is_file():
        calibration = resolve_navigation_run(root, "reach_calibration", "full")
        development = resolve_navigation_run(root, "development", "full")
        measure(development, calibration, CALIBRATION, device)
        identity = target / "reach_extension_identity.json.gz"
        if identity.is_file() and storage.read_json(identity)["plan"]["protocol"] == json.loads(VALIDATION.read_text()):
            # The original campaign's resume identity includes its exact protocol.
            protocol = VALIDATION
        else:
            protocol = validation_protocol(calibration, target.parent / "measurement_protocol.json")
        measure(parent, target, protocol, device)
    plot(root, target)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("finish", "plot", "plot-if-applicable"))
    parser.add_argument("--results-root", required=True, type=Path)
    parser.add_argument("--source", type=Path, help="explicit completed measurement bank for saved analysis")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument("--export-manuscript", action="store_true", help="export the uniform Pareto front and rates")
    args = parser.parse_args(argv)
    if args.export_manuscript and args.action != "plot":
        parser.error("--export-manuscript applies to saved publication plotting")
    root = args.results_root.resolve()
    if args.action == "finish":
        if args.source:
            parser.error("finish uses the canonical parent and supplement under --results-root")
        finish(root, device=args.device)
        return
    source = args.source.resolve() if args.source else resolve_navigation_run(root, "reach_validation", "full")
    if args.action == "plot-if-applicable":
        plan = storage.read_json(source / "plan.json.gz")
        if not same_instrument(plan["protocol"], json.loads(VALIDATION.read_text())):
            return
    plot(root, source, dpi=args.dpi, export_manuscript=args.export_manuscript)


if __name__ == "__main__":
    main()
