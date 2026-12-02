"""Main task/dataset routing, without executing simulation kernels."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

ROOT = Path(__file__).resolve().parents[1]


def environment(tmp_path):
    fake = tmp_path / "python-stub"
    fake.write_text(f"#!{sys.executable}\n" + '''import json, os, sys
from pathlib import Path
with open(os.environ["CALLS"], "a") as log:
    log.write(json.dumps(sys.argv[1:]) + "\\n")
if "--plan-only" in sys.argv and "--experiment" in sys.argv:
    task = sys.argv[sys.argv.index("--experiment") + 1]
    if task == os.environ.get("FAIL_PLAN_TASK"):
        sys.exit(7)
''')
    fake.chmod(0o755)
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("X_", "RST_", "PIPELINE_"))
           and k not in {"DEVICE", "PROFILE", "RESULTS_DIR", "OUTDIR", "FOREGROUND", "DPI"}}
    env.update(PYTHON=str(fake), CALLS=str(tmp_path / "calls.jsonl"),
               RESULTS_DIR=str(tmp_path / "results"))
    return env


def invoke(env, *args):
    return subprocess.run(["bash", str(ROOT / "rst.sh"), *args],
                          cwd=ROOT, env=env, text=True, capture_output=True, timeout=15)


def calls(env):
    path = Path(env["CALLS"])
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


@pytest.mark.parametrize("registered_only,expected_calls", [(False, 2), (True, 1)])
def test_full_validation_runs_publication_followup_after_registered_stage(tmp_path, registered_only, expected_calls):
    env = environment(tmp_path)
    env["X_NAV_STAGE"] = "validation"
    if registered_only:
        env["X_NAV_REGISTERED_ONLY"] = "1"
    result = invoke(env, "navigation", "full", "--foreground", "--device", "cuda")
    assert result.returncode == 0, result.stdout + result.stderr
    invoked = calls(env)
    assert len(invoked) == expected_calls
    assert "navigation.stage=validation" in invoked[0]
    if not registered_only:
        assert invoked[1] == ["-m", "scripts.navigation_validation_workflow", "finish",
                              "--results-root", env["RESULTS_DIR"], "--device", "cuda"]


@pytest.mark.parametrize("task,internal", [("decoupling", "decoupling"), ("maintenance", "maintenance")])
def test_named_generation_is_separate_from_plotting(tmp_path, task, internal):
    env = environment(tmp_path)
    result = invoke(env, task, "full", "--dataset", "synthetic", "--device", "cpu", "--foreground")
    assert result.returncode == 0, result.stdout + result.stderr
    executed = [c for c in calls(env) if "--plan-only" not in c]
    assert len(executed) == 1
    assert Path(executed[0][0]).name == "run.py"
    assert executed[0][executed[0].index("--experiment") + 1] == internal
    assert executed[0][executed[0].index("--dataset") + 1] == "synthetic"
    assert "--device" in executed[0] if task == "decoupling" else "rnn_arm.device=cpu" in executed[0]


@pytest.mark.parametrize("task", ["decoupling", "maintenance"])
def test_plan_only_does_not_create_results_or_log(tmp_path, task):
    env = environment(tmp_path)
    result = invoke(env, task, "full", "--dataset", "synthetic", "--device", "cuda", "--plan-only")
    assert result.returncode == 0, result.stdout + result.stderr
    assert not Path(env["RESULTS_DIR"]).exists()
    assert len(calls(env)) == 1
    assert all("--plan-only" in call for call in calls(env))


def test_named_task_checks_destination_before_running(tmp_path):
    env = environment(tmp_path)
    env["FAIL_PLAN_TASK"] = "maintenance"
    result = invoke(env, "maintenance", "full", "--dataset", "synthetic", "--foreground")
    assert result.returncode == 7, result.stdout + result.stderr
    assert not Path(env["RESULTS_DIR"]).exists()
    assert len(calls(env)) == 1
    assert all("--plan-only" in call for call in calls(env))


def test_synthetic_all_includes_decoupling_maintenance_and_navigation(tmp_path):
    env = environment(tmp_path)
    result = invoke(env, "all", "smoke", "--dataset", "synthetic")
    assert result.returncode == 0, result.stdout + result.stderr
    executed = [c for c in calls(env) if "--plan-only" not in c]
    assert [c[c.index("--experiment") + 1] for c in executed] == ["decoupling", "exp1", "exp2"]


@pytest.mark.parametrize("args,extra", [
    (["navigation", "full", "--dataset", "electricity"], {}),
    (["maintenance", "smoke", "--dataset", "electricity"], {"X_DATASET": "synthetic"}),
    (["decoupling", "full", "--task", "unknown"], {}),
    (["decoupling", "full", "--data-path", "data.npz"], {}),
    (["maintenance", "full", "--dataset"], {}),
    (["navigation", "full", "--plan-only"], {}),
    (["maintenance", "full", "--device", "cpu"], {"X_RNN_SET": "rnn_arm.device=cuda"}),
    (["maintenance", "smoke"], {"X_DATASET": "electricity"}),
    (["maintenance", "smoke"], {"X_ELECTRICITY_PREFLIGHT": "1"}),
    (["all", "smoke"], {"X_RNN_SET": "rnn_arm.data_path=old.npz"}),
    (["all", "smoke"], {"X_RNN_SET": "rnn_arm.electricity_preflight=true"}),
    (["all", "smoke", "--plan-only"], {}),
])
def test_unsupported_or_conflicting_requests_fail_before_writes(tmp_path, args, extra):
    env = environment(tmp_path)
    env.update(extra)
    result = invoke(env, *args)
    assert result.returncode == 2, result.stdout + result.stderr
    assert not calls(env)
    assert not Path(env["RESULTS_DIR"]).exists()


def test_named_background_keeps_dataset_device_and_generation_only(tmp_path):
    env = environment(tmp_path)
    result = invoke(env, "maintenance", "full", "--dataset", "synthetic", "--device", "cuda")
    assert result.returncode == 0, result.stdout + result.stderr
    log = Path(env["RESULTS_DIR"]) / "rst_exp2_acquisition_maintenance_full.log"
    pid = log.with_suffix(".pid")
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        if log.exists() and "[exit] status=0" in log.read_text() and not pid.exists():
            break
        time.sleep(.02)
    else:
        pytest.fail("background stub did not complete")
    executed = [c for c in calls(env) if "--plan-only" not in c]
    assert len(executed) == 1
    assert executed[0][executed[0].index("--experiment") + 1] == "maintenance"
    assert "rnn_arm.device=cuda" in executed[0]
    assert executed[0][executed[0].index("--dataset") + 1] == "synthetic"


@pytest.mark.parametrize("script", ["rst.sh", "plot_all.sh"])
def test_options_without_positional_profile_preserve_inherited_profile(tmp_path, script):
    env = environment(tmp_path)
    env.update(PROFILE="full", FOREGROUND="1")
    result = subprocess.run(["bash", str(ROOT / script), "maintenance", "--dataset", "synthetic"],
                            cwd=ROOT, env=env, text=True, capture_output=True, timeout=15)
    assert result.returncode == 0, result.stdout + result.stderr
    assert all(c[c.index("--profile") + 1] == "full" for c in calls(env))
