"""Main experiment routing preserves protocols and separates simulation from analysis."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import run
from diagnostics import rnn_decoupling as legacy
from rstlib.experiments import rnn_decoupling as decoupling


def invoke(monkeypatch, *args):
    monkeypatch.setattr("sys.argv", ["run.py", *map(str, args)])
    run.main()


def test_legacy_import_is_canonical_engine_and_seals_both_sources(monkeypatch):
    assert legacy is decoupling
    replacement = Mock()
    monkeypatch.setattr(legacy, "configuration", replacement)
    assert decoupling.configuration is replacement
    assert decoupling.ROOT == Path(run.__file__).resolve().parent
    hashes = decoupling.source_hashes()
    assert len(hashes["rstlib/experiments/rnn_decoupling.py"]) == 64
    assert len(hashes["diagnostics/rnn_decoupling.py"]) == 64


@pytest.mark.parametrize("name", ["decoupling", "exp0"])
def test_decoupling_plan_is_simulation_free_and_has_canonical_destination(name, tmp_path, monkeypatch, capsys):
    root = tmp_path/"uncreated"
    monkeypatch.setattr(decoupling.shared, "_torch", Mock(side_effect=AssertionError("no allocation")))
    monkeypatch.setattr(decoupling, "run", Mock(side_effect=AssertionError("no training")))
    invoke(monkeypatch, "--experiment", name, "--device", "cuda", "--output-root", root, "--plan-only")
    result = json.loads(capsys.readouterr().out)
    assert result["output_dir"] == str(root/"exp1_decoupling_smoke")
    assert result["config"] == decoupling.configuration(device="cuda")
    assert result["planning"] == decoupling.plan(result["config"])
    assert not root.exists()


def test_decoupling_main_runs_without_analysis(tmp_path, monkeypatch):
    from rstlib.analysis import plot_rnn_decoupling
    simulate = Mock()
    analyze = Mock(side_effect=AssertionError("analysis is a separate command"))
    monkeypatch.setattr(decoupling, "run", simulate)
    monkeypatch.setattr(plot_rnn_decoupling, "analyze", analyze)
    invoke(monkeypatch, "--experiment", "decoupling", "--device", "cpu", "--output-root", tmp_path)
    cfg, destination = simulate.call_args.args
    assert cfg == decoupling.configuration(device="cpu")
    assert destination == tmp_path/"exp1_decoupling_smoke"
    assert sorted(p.name for p in destination.iterdir()) == ["run.log"]
    analyze.assert_not_called()


def test_plan_rejects_existing_destination_without_modifying_it(tmp_path, monkeypatch):
    out = tmp_path/"exp1_decoupling_smoke"
    out.mkdir()
    marker = out/"preserve.json"
    marker.write_text("saved data")
    with pytest.raises(SystemExit, match="empty output"):
        invoke(monkeypatch, "--experiment", "decoupling", "--plan-only", "--output-root", tmp_path)
    assert marker.read_text() == "saved data"
    assert sorted(p.name for p in out.iterdir()) == ["preserve.json"]


def test_plan_rejects_relocated_full_seed_reuse_without_training(tmp_path, monkeypatch):
    previous = tmp_path/"rnn_decoupling_full_relocated"
    previous.mkdir()
    (previous/"resolved_config.json").write_text(json.dumps(decoupling.configuration("full")))
    monkeypatch.setattr(decoupling.shared, "_torch", Mock(side_effect=AssertionError("no allocation")))
    with pytest.raises(SystemExit, match="seed overlap"):
        invoke(monkeypatch, "--experiment", "decoupling", "--profile", "full",
               "--plan-only", "--output-root", tmp_path)
    assert not (tmp_path/"exp1_decoupling_full").exists()


@pytest.mark.parametrize("flags, message", [
    (["--device", "cpu", "--set", "decoupling.device=cuda"], "conflicting device"),
    (["--dataset", "synthetic", "--set", "decoupling.dataset=electricity"], "conflicting dataset"),
    (["--set", "decoupling.hidden_size=1"], "accepts only"),
    (["--resume"], "does not accept"),
])
def test_decoupling_rejects_ambiguous_or_scientific_overrides(flags, message, tmp_path, monkeypatch):
    root = tmp_path/"uncreated"
    with pytest.raises(SystemExit, match=message):
        invoke(monkeypatch, "--experiment", "decoupling", "--plan-only", "--output-root", root, *flags)
    assert not root.exists()


@pytest.mark.parametrize("name", ["maintenance", "exp1"])
def test_maintenance_plan_resolves_but_does_not_train(name, tmp_path, monkeypatch, capsys):
    runtime = SimpleNamespace(resolved_config=lambda cfg: cfg["rnn_arm"],
        run=Mock(side_effect=AssertionError("no training")))
    monkeypatch.setattr(run.importlib, "import_module", Mock(return_value=runtime))
    root = tmp_path/"uncreated"
    invoke(monkeypatch, "--experiment", name, "--plan-only", "--output-root", root)
    result = json.loads(capsys.readouterr().out)
    assert result["output_dir"] == str(root/"exp2_acquisition_maintenance_smoke/rnn")
    assert not root.exists()
    runtime.run.assert_not_called()


def test_navigation_plan_only_rejected_before_dispatch(tmp_path, monkeypatch):
    dispatch = Mock(side_effect=AssertionError("must not launch navigation"))
    monkeypatch.setattr(run.importlib, "import_module", dispatch)
    with pytest.raises(SystemExit, match="existing plan stage"):
        invoke(monkeypatch, "--experiment", "navigation", "--plan-only", "--output-root", tmp_path)
    dispatch.assert_not_called()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("task,section", [("maintenance", "rnn_arm"), ("decoupling", "decoupling")])
def test_dataset_override_rejects_retired_campaign_before_writing(tmp_path, monkeypatch, task, section):
    with pytest.raises(SystemExit):
        invoke(monkeypatch, "--experiment", task, "--set", f"{section}.dataset=electricity",
               "--plan-only", "--output-root", tmp_path)
    assert not list(tmp_path.iterdir())
