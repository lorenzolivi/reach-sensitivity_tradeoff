"""The full launcher preserves protocol routing, existing runs and failures."""
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from diagnostics import electricity_full as launcher


@pytest.fixture
def declared(monkeypatch):
    from diagnostics import rnn_decoupling
    from rstlib.experiments import rnn_response_electricity_full as full
    cfg = dict(control_values=[.003,.009,.027,.081], hidden_size=64, replicas=32,
               selection_seeds=8, evaluation_seeds=32,
               budget=dict(maximum_optimizer_updates=756224))
    monkeypatch.setattr(rnn_decoupling,"configuration",lambda *a,**k:cfg)
    monkeypatch.setattr(full,"default_request",lambda **k:{"declared":True,**k})
    monkeypatch.setattr(full,"resolved_config",lambda request:cfg)
    return cfg


def test_dry_run_has_canonical_full_paths_and_no_side_effects(declared,tmp_path,monkeypatch,capsys):
    monkeypatch.setattr(launcher,"execute",Mock(side_effect=AssertionError("must not execute")))
    root=tmp_path/"results"
    launcher.main(["all","--results-root",str(root),"--dry-run"])
    output=capsys.readouterr().out
    assert "exp1_decoupling_electricity_full" in output
    assert "exp2_acquisition_maintenance_electricity_full" in output
    assert "--device cuda" in output and "--profile full" in output
    assert not root.exists()


@pytest.mark.parametrize("collision",["exp2_acquisition_maintenance_electricity_full", "plot_exp2_acquisition_maintenance_electricity_full.log"])
def test_all_checks_every_destination_before_launch(declared,tmp_path,monkeypatch,collision):
    root=tmp_path/"results";root.mkdir()
    (root/collision).write_text("preserve")
    execute=Mock();monkeypatch.setattr(launcher,"execute",execute)
    with pytest.raises(FileExistsError):
        launcher.main(["all","--results-root",str(root),"--device","cpu"])
    execute.assert_not_called()
    assert sorted(p.name for p in root.iterdir())==[collision]


def test_failure_retains_log_and_stops_before_next_stage(declared,tmp_path,monkeypatch):
    root=tmp_path/"results"
    def fail(command,env,log):
        log.write("visible failure\n")
        raise subprocess.CalledProcessError(7,command)
    execute=Mock(side_effect=fail);monkeypatch.setattr(launcher,"execute",execute)
    with pytest.raises(subprocess.CalledProcessError):
        launcher.main(["all","--results-root",str(root),"--device","cpu"])
    assert execute.call_count==1
    log=root/launcher.NAMES["exp1"]/"launch.log"
    assert "visible failure" in log.read_text() and "[failed]" in log.read_text()
    assert not (root/launcher.NAMES["exp2"]).exists()
    assert not list(root.glob("launch_*.log"))


def test_full_env_and_plot_log_are_isolated(declared,tmp_path,monkeypatch):
    root=tmp_path/"results"
    monkeypatch.setenv("X_RNN_SET","rnn_arm.hidden_size=2048")
    monkeypatch.setenv("X_NAV_STAGE","validation")
    calls=[]
    def execute(command,env,log):
        calls.append(command)
        assert "X_RNN_SET" not in env and "X_NAV_STAGE" not in env
        assert env["X_DATASET"]=="electricity" and env["DPI"]=="600"
        if command[0]=="bash":
            (root/f"plot_{launcher.NAMES['exp2']}.log").write_text("plot complete")
    monkeypatch.setattr(launcher,"execute",execute)
    launcher.main(["exp2","--results-root",str(root),"--device","cpu"])
    assert len(calls)==2
    assert (root/launcher.NAMES["exp2"]/"plot.log").read_text()=="plot complete"
    assert sorted(p.name for p in root.iterdir())==[launcher.NAMES["exp2"]]


def test_log_created_by_another_launcher_is_not_taken_over(declared,tmp_path,monkeypatch):
    root=tmp_path/"results"
    original=launcher.prepare
    def prepare(*args):
        plans=original(*args)
        root.mkdir()
        (root/f"launch_{launcher.NAMES['exp1']}.log").write_text("another process owns this")
        return plans
    monkeypatch.setattr(launcher,"prepare",prepare)
    execute=Mock();monkeypatch.setattr(launcher,"execute",execute)
    with pytest.raises(FileExistsError):
        launcher.main(["exp1","--results-root",str(root),"--device","cpu"])
    execute.assert_not_called()
    assert (root/f"launch_{launcher.NAMES['exp1']}.log").read_text()=="another process owns this"
    assert not (root/launcher.NAMES["exp1"]).exists()


def test_full_electricity_dispatch_does_not_inherit_synthetic_full_settings(tmp_path,monkeypatch):
    import run
    from rstlib.experiments import rnn_response_electricity_full as full
    request=dict(profile=dict(name="full"),rnn_arm=dict(dataset="electricity",hidden_size=64,seed=123))
    monkeypatch.setattr(full,"default_request",lambda:request)
    monkeypatch.setattr("sys.argv",["run.py","--experiment","exp1","--dataset","electricity",
                                  "--profile","full","--output-root",str(tmp_path),"--set","rnn_arm.device=cpu"])
    runtime=SimpleNamespace(resolved_config=lambda c:c["rnn_arm"],run=Mock(return_value={"status":"fit_incomplete"}))
    with patch("rstlib.core.campaign_provenance.assert_fresh_campaign"), \
         patch.object(run.importlib,"import_module",return_value=runtime) as loader:
        run.main()
    loader.assert_called_once_with("rstlib.experiments.rnn_response_electricity_full")
    assert runtime.run.call_args.kwargs["config"]["rnn_arm"]["hidden_size"]==64
    metadata=json.loads((tmp_path/launcher.NAMES["exp2"]/"rnn/run_metadata.json").read_text())
    assert metadata["status"]=="fit_incomplete"


def test_full_plot_dispatch_uses_full_reader(tmp_path):
    import plot
    archive=tmp_path/launcher.NAMES["exp2"]/"rnn";archive.mkdir(parents=True)
    args=SimpleNamespace(experiment="exp1",modality="rnn",profile="full",dataset="electricity",
        preflight=False,run_role="rnn_arm",results_root=str(tmp_path),navigation_stage="plan",dpi=None)
    reader=SimpleNamespace(plot=Mock(return_value=[]))
    with patch.object(plot,"parse_args",return_value=args),patch.object(plot.importlib,"import_module",return_value=reader) as loader:
        plot.main()
    loader.assert_called_once_with("rstlib.analysis.plot_rnn_response_electricity_full")
    reader.plot.assert_called_once_with(archive,archive,None)
