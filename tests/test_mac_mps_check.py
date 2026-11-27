"""Pure configuration and mocked orchestration tests: no training or GPU calls."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from diagnostics import mac_mps_check as check


def _torch(available=True):
    return SimpleNamespace(__version__="test-only", device=lambda value: value,
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: available)))


def test_fixed_tiny_config_requires_no_torch(monkeypatch):
    monkeypatch.setattr(check.shared, "_torch", Mock(side_effect=AssertionError("unexpected torch access")))
    cfg = check.configured()
    assert cfg["device"] == "mps"
    assert cfg["dataset"] == "synthetic"
    assert (cfg["hidden_size"], cfg["batch_size"], cfg["input_dim"]) == (32, 2, 1)
    assert cfg["task_design"]["burnin_input_steps"] + cfg["scored_input_steps"] == 14
    assert cfg["measurement_snapshots"] == cfg["measurement_steps"] == 4
    assert cfg["budget"]["maximum_optimizer_updates"] == 7
    assert cfg["adaptive_readouts"] is True


def test_mps_unavailable_never_falls_back_or_exercises_model(tmp_path, monkeypatch):
    monkeypatch.setattr(check.shared, "_torch", lambda: _torch(False))
    exercise = Mock(side_effect=AssertionError("unexpected model execution"))
    monkeypatch.setattr(check, "_exercise", exercise)
    output = tmp_path / "gpu-check"
    with pytest.raises(RuntimeError, match="never falls back"):
        check.run(output)
    report = json.loads((output / check.REPORT_NAME).read_text())
    assert report["status"] == "failed"
    assert report["checklist"]["mps_available"] == "failed"
    assert report["device"] is None
    assert report["cpu_fallback"] is False
    exercise.assert_not_called()


def test_mocked_success_records_exact_device_budget_and_provenance(tmp_path, monkeypatch):
    monkeypatch.setattr(check.shared, "_torch", lambda: _torch())
    monkeypatch.setattr(check, "source_hashes", lambda: {"shared": "unchanged"})
    def exercise(torch, device, cfg, checklist):
        assert device == "mps"
        assert cfg["budget"]["maximum_optimizer_updates"] == 7
        for name in check.CHECK_NAMES[1:-1]:
            checklist[name] = "passed"
        return {"completed_optimizer_updates": 7, "scientific_qualification": "not_assessed"}
    monkeypatch.setattr(check, "_exercise", exercise)
    output = tmp_path / "gpu-check"
    report = check.run(output)
    saved = json.loads((output / check.REPORT_NAME).read_text())
    assert saved == report
    assert report["status"] == "passed"
    assert set(report["checklist"].values()) == {"passed"}
    assert report["source_sha256"] == {"shared": "unchanged"}
    assert report["workload"]["maximum_optimizer_updates"] == 7
    assert report["device"] == "mps"


def test_existing_output_or_experimental_parent_refused_before_backend(tmp_path, monkeypatch):
    monkeypatch.setattr(check.shared, "_torch", Mock(side_effect=AssertionError("unexpected backend")))
    output = tmp_path / "existing"
    output.mkdir()
    with pytest.raises(FileExistsError, match="new output directory"):
        check.run(output)
    (output / "network_manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="experimental archive"):
        check.run(output / "new-check")
    assert not (output / "new-check").exists()


def test_mocked_failure_preserves_report_and_propagates(tmp_path, monkeypatch):
    monkeypatch.setattr(check.shared, "_torch", lambda: _torch())
    monkeypatch.setattr(check, "_exercise", Mock(side_effect=ValueError("mock spectral error")))
    output = tmp_path / "gpu-check"
    with pytest.raises(ValueError, match="mock spectral error"):
        check.run(output)
    report = json.loads((output / check.REPORT_NAME).read_text())
    assert report["status"] == "failed"
    assert report["error"] == "ValueError: mock spectral error"
    assert report["checklist"]["spectral_measurement"] == "pending"
    assert report["elapsed_seconds"] >= 0


def test_source_change_fails_mocked_check(tmp_path, monkeypatch):
    monkeypatch.setattr(check.shared, "_torch", lambda: _torch())
    monkeypatch.setattr(check, "_exercise", lambda *args: {"completed_optimizer_updates": 7})
    monkeypatch.setattr(check, "source_hashes", Mock(side_effect=[{"source": "before"}, {"source": "after"}]))
    output = tmp_path / "gpu-check"
    with pytest.raises(RuntimeError, match="sources changed"):
        check.run(output)
    report = json.loads((output / check.REPORT_NAME).read_text())
    assert report["checklist"]["source_identity_unchanged"] == "failed"


def test_cli_routes_only_output_directory_without_execution(tmp_path, monkeypatch, capsys):
    output = tmp_path / "gpu-check"
    fake = Mock(return_value={"status": "passed", "device": "mps",
        "output_directory": str(output), "elapsed_seconds": 0.})
    monkeypatch.setattr(check, "run", fake)
    check.main(["--output-dir", str(output)])
    fake.assert_called_once_with(output)
    assert json.loads(capsys.readouterr().out)["device"] == "mps"
    with pytest.raises(SystemExit):
        check.main(["--output-dir", str(output), "--device", "cpu"])
