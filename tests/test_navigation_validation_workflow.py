"""The publication workflow reuses completed archives and binds fresh calibrations."""
import json

import pytest

from scripts import navigation_validation_workflow as workflow


def registered_bank(root, seeds=range(24)):
    parent = root / "exp3_navigation_validation_full" / "rnn"
    controls = json.loads(workflow.VALIDATION.read_text())["selection"]["candidate_ids"]
    workflow.storage.atomic_write_json_gz(parent / "network_manifest.json.gz", {
        "stage": "validation", "status": "complete", "planned_seeds": list(seeds),
        "networks": [{"candidate_id": cid, "seed": seed} for cid in controls for seed in seeds]})
    return parent


def test_finished_supplement_only_renders(tmp_path, monkeypatch):
    registered_bank(tmp_path)
    source = tmp_path / "exp3_navigation_reach_validation_full" / "rnn"
    source.mkdir(parents=True)
    (source / "summary.json.gz").touch()
    calls = []
    monkeypatch.setattr(workflow, "measure", lambda *a: pytest.fail("remeasured a completed supplement"))
    monkeypatch.setattr(workflow, "plot", lambda root, source: calls.append((root, source)))
    workflow.finish(tmp_path, device="cpu")
    assert calls == [(tmp_path, source)]


def test_custom_seed_count_stops_before_calibration(tmp_path, monkeypatch):
    registered_bank(tmp_path, seeds=range(25))
    monkeypatch.setattr(workflow, "measure", lambda *a: pytest.fail("measured outside the publication design"))
    with pytest.raises(ValueError, match="24 paired seeds"):
        workflow.finish(tmp_path, device="cpu")


def test_verified_figure_export_preserves_registered_filenames_and_rejects_corrupt_pair(tmp_path):
    output = tmp_path / "paired_analysis"
    figures = output / "figures"
    destination = tmp_path / "manuscript"
    figures.mkdir(parents=True)
    destination.mkdir()
    report = output / "reach_validation.json"
    report.write_text("{}")
    source_hashes = {}
    for archive_name in workflow.EXPORT_NAMES:
        png = figures / archive_name
        png.write_bytes(archive_name.encode())
        source_hashes[archive_name] = workflow.storage._sha_file(png)
        (destination / archive_name).write_bytes(b"registered figure")
    receipt = figures / "figure_sources.json"
    receipt.write_text(json.dumps(dict(input_file=report.name, input_sha256=workflow.storage._sha_file(report),
                                       dpi=600, artifact_sha256=source_hashes)))
    workflow.export_figures(output, destination)
    exported = json.loads((figures / "manuscript_export.json").read_text())
    assert exported["figure_sources_sha256"] == workflow.storage._sha_file(receipt)
    assert exported["paired_analysis_sha256"] == workflow.storage._sha_file(report)
    assert exported["archive_to_manuscript"] == workflow.EXPORT_NAMES
    for src, name in workflow.EXPORT_NAMES.items():
        assert (destination / src).read_bytes() == b"registered figure"
        assert exported["exported_image_sha256"][name] == workflow.storage._sha_file(destination / name) == source_hashes[src]

    # A corrupted second source must not replace the first destination.
    first, second = workflow.EXPORT_NAMES
    (destination / workflow.EXPORT_NAMES[first]).write_bytes(b"previous good export")
    (figures / second).write_bytes(b"damaged")
    with pytest.raises(workflow.storage.CheckpointIntegrityError, match="differs from its figure receipt"):
        workflow.export_figures(output, destination)
    assert (destination / workflow.EXPORT_NAMES[first]).read_bytes() == b"previous good export"


def test_fresh_protocol_binds_occurring_calibration_and_both_declarations(tmp_path, monkeypatch):
    calibration = tmp_path / "calibration"
    calibration.mkdir()
    (calibration / "summary.json.gz").write_bytes(b"first calibration")
    protocol = json.loads(workflow.CALIBRATION.read_text())
    monkeypatch.setattr(workflow, "load_extension", lambda p: {
        "summary": {"optimizer_updates": 0}, "plan": {"protocol": protocol}})
    destination = tmp_path / "supplement" / "measurement_protocol.json"
    workflow.validation_protocol(calibration, destination)
    pinned = json.loads(destination.read_text())
    assert pinned["calibration_evidence"]["sha256"] == workflow.storage._sha_file(calibration / "summary.json.gz")
    for declaration in (workflow.DECLARATION, workflow.FRONT):
        assert workflow.storage._sha_file(declaration) in pinned["notes"]
    workflow.validation_protocol(calibration, destination)
    (calibration / "summary.json.gz").write_bytes(b"different calibration")
    with pytest.raises(ValueError, match="existing publication measurement protocol differs"):
        workflow.validation_protocol(calibration, destination)


@pytest.mark.parametrize("interrupt", [False, True])
def test_finish_measures_development_then_pins_and_publishes(tmp_path, monkeypatch, interrupt):
    parent = registered_bank(tmp_path)
    calls = []
    calibration_template = json.loads(workflow.CALIBRATION.read_text())
    monkeypatch.setattr(workflow, "load_extension", lambda _: {
        "summary": {"optimizer_updates": 0}, "plan": {"protocol": calibration_template}})

    def fake_runner(source, target, profile, *, protocol, device, resume):
        assert profile == "full" and device == "cuda"
        target.mkdir(parents=True, exist_ok=True)
        pinned = json.loads(protocol.read_text())
        phase = pinned["phase"]
        calls.append((phase, resume))
        if phase == "calibration":
            assert target.parent.name == "exp3_navigation_reach_calibration_full"
            assert source.parent.name == "exp3_navigation_development_full"
        else:
            assert target.parent.name == "exp3_navigation_reach_validation_full"
            assert source == parent
            calibration_summary = tmp_path / "exp3_navigation_reach_calibration_full/rnn/summary.json.gz"
            assert pinned["calibration_evidence"]["sha256"] == workflow.storage._sha_file(calibration_summary)
            assert workflow.storage._sha_file(workflow.FRONT) in pinned["notes"]
            marker = target / "reach_extension_identity.json.gz"
            if resume:
                assert workflow.storage.read_json(marker)["plan"]["protocol"] == pinned
            else:
                workflow.storage.atomic_write_json_gz(marker, {"plan": {"protocol": pinned}})
                if interrupt:
                    raise InterruptedError("injected after pinning the validation measurement")
        (target / "summary.json.gz").write_bytes(b"completed measurement")

    def publish(root, source):
        assert root == tmp_path and (source / "summary.json.gz").is_file()
        calls.append(("publish", None))

    monkeypatch.setattr(workflow.measurement, "run", fake_runner)
    monkeypatch.setattr(workflow, "plot", publish)
    if interrupt:
        with pytest.raises(InterruptedError):
            workflow.finish(tmp_path, device="cuda")
    workflow.finish(tmp_path, device="cuda")
    expected = [("calibration", False), ("validation", False)]
    if interrupt:
        expected.append(("validation", True))
    assert calls == expected + [("publish", None)]
