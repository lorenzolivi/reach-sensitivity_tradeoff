"""Retired Exp3 protocols cannot create outputs or launch work through public CLIs."""
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
RETIRED = ("coverage", "measurement", "scaling", "audit")


def launch(tmp_path, launcher, command="exp2", profile="full", **overrides):
    fake = tmp_path / "fake-python"
    marker = tmp_path / "python-was-started"
    fake.write_text('#!/bin/bash\ntouch "$LAUNCH_MARKER"\nexit 99\n')
    fake.chmod(0o755)
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("X_", "R_", "RST_"))
           and key not in ("FOREGROUND", "DEVICE", "OUTDIR", "RESULTS_DIR")}
    env.update(PYTHON=str(fake), RESULTS_DIR=str(tmp_path / "results"),
               MPLCONFIGDIR=str(tmp_path / "mplcache"), LAUNCH_MARKER=str(marker))
    env.update(overrides)
    result = subprocess.run(["bash", str(ROOT / launcher), command, profile], cwd=tmp_path,
                            env=env, capture_output=True, text=True, timeout=10)
    assert result.returncode == 2, result.stdout + result.stderr
    assert "retired" in result.stderr
    assert not marker.exists()
    assert not (tmp_path / "results").exists()
    assert not (tmp_path / "mplcache").exists()
    return result


@pytest.mark.parametrize("launcher", ["rst.sh", "plot_all.sh"])
@pytest.mark.parametrize("command", ["exp2", "all"])
@pytest.mark.parametrize("profile", ["smoke", "full"])
@pytest.mark.parametrize("stage", RETIRED)
def test_retired_stages_fail_before_jobs_directories_and_logs(tmp_path, launcher, command, profile, stage):
    launch(tmp_path, launcher, command, profile, X_NAV_STAGE=stage)


@pytest.mark.parametrize("stage", RETIRED)
def test_resume_cannot_reenable_retired_stages(tmp_path, stage):
    launch(tmp_path, "rst.sh", X_NAV_STAGE=stage, X_NAV_RESUME="1", X_NAV_SOURCE="saved/rnn")


@pytest.mark.parametrize("launcher", ["rst.sh", "plot_all.sh"])
@pytest.mark.parametrize("option", ["X_NAV_AUDIT_SET", "X_NAV_CHECK_SET", "X_NAV_SCALING_SET"])
@pytest.mark.parametrize("value", ["", "test_samples=256"])
def test_retired_options_are_not_silently_ignored(tmp_path, launcher, option, value):
    launch(tmp_path, launcher, X_NAV_STAGE="plan", **{option: value})


@pytest.mark.parametrize("stage", RETIRED)
@pytest.mark.parametrize("entrypoint", ["run", "plot"])
def test_direct_dispatchers_reject_before_loading_runtime(tmp_path, monkeypatch, stage, entrypoint):
    import run
    import plot
    module = run if entrypoint == "run" else plot
    loader = Mock(side_effect=AssertionError("retired workflow must not load its runtime"))
    monkeypatch.setattr(module.importlib, "import_module", loader)
    output = tmp_path / "results"
    args = [entrypoint + ".py", "--experiment", "exp2", "--profile", "full"]
    if entrypoint == "run":
        args += ["--output-root", str(output), "--resume", "--set", f"navigation.stage={stage}"]
    else:
        args += ["--results-root", str(output), "--navigation-stage", stage]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit):
        module.main()
    loader.assert_not_called()
    assert not output.exists()


def test_direct_scaling_cli_is_retired_before_run(tmp_path, monkeypatch):
    from rstlib.experiments import rnn_navigation_scaling as scaling
    runtime = Mock(side_effect=AssertionError("retired scaling must not run"))
    monkeypatch.setattr(scaling, "run", runtime)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="retired"):
        scaling.main(["--profile", "full", "--resume"])
    runtime.assert_not_called()
    assert not list(tmp_path.iterdir())


def test_center_only_coverage_alias_is_retired_before_shell_launch(tmp_path):
    launch(tmp_path, "rst.sh", X_NAV_STAGE="pilot",
           X_NAV_SET="navigation.pilot_response_branches=center navigation.kappa_values=.01,.02")


def test_center_only_coverage_alias_is_retired_before_direct_runtime(tmp_path, monkeypatch):
    import run
    loader = Mock(side_effect=AssertionError("coverage alias must not load its runtime"))
    monkeypatch.setattr(run.importlib, "import_module", loader)
    monkeypatch.setattr(sys, "argv", ["run.py", "--experiment", "exp2", "--output-root", str(tmp_path),
        "--set", "navigation.stage=pilot", "--set", "navigation.pilot_response_branches=center"])
    with pytest.raises(SystemExit, match="coverage pilot is retired"):
        run.main()
    loader.assert_not_called()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("stage", ["pilot", "development"])
def test_current_pilot_and_development_overrides_still_reach_runtime(tmp_path, monkeypatch, stage):
    import run
    runtime = Mock()
    monkeypatch.setattr(run.importlib, "import_module", Mock(return_value=SimpleNamespace(run=runtime)))
    monkeypatch.setattr(sys, "argv", ["run.py", "--experiment", "exp2", "--output-root", str(tmp_path),
        "--set", f"navigation.stage={stage}", "--set", "navigation.kappa_values=.01,.02"])
    run.main()
    runtime.assert_called_once()
    assert runtime.call_args.kwargs["config"]["navigation"]["stage"] == stage
    assert runtime.call_args.kwargs["config"]["navigation"]["kappa_values"] == ".01,.02"
