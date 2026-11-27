"""Dataset and execution-role routing cannot mix scientific archives."""
import json
import os
from pathlib import Path
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]


def environment(root, **settings):
    fake = root / "fake-python"
    fake.write_text('#!/usr/bin/env python3\nimport json,os,sys\n'
                    'open(os.environ["CALLS"],"w").write(json.dumps(sys.argv[1:]))\n')
    fake.chmod(0o755)
    env = {k:v for k,v in os.environ.items() if not k.startswith(("X_", "R_", "RST_"))}
    env.update(PYTHON=str(fake), CALLS=str(root / "calls.json"),
               RESULTS_DIR=str(root / "results"), MPLCONFIGDIR=str(root / "mplcache"), **settings)
    return env


@pytest.mark.parametrize("dataset,preflight,name", [
    ("synthetic", False, "exp1_decoupling_smoke"),
    ("electricity", False, "exp1_decoupling_electricity_smoke"),
    ("electricity", True, "exp1_decoupling_electricity_preflight"),
])
def test_decoupling_plot_finds_only_the_requested_dataset_and_role(tmp_path, dataset, preflight, name):
    for folder in ("exp1_decoupling_smoke", "exp1_decoupling_electricity_smoke", "exp1_decoupling_electricity_preflight"):
        archive = tmp_path / "results" / folder
        archive.mkdir(parents=True)
        (archive / "windows.csv").write_text("saved data\n")
    env = environment(tmp_path, X_DATASET=dataset, X_ELECTRICITY_PREFLIGHT=str(int(preflight)))
    result = subprocess.run(["bash", str(ROOT / "plot_all.sh"), "exp0", "smoke"],
                            env=env, cwd=ROOT, capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stdout + result.stderr
    args = json.loads((tmp_path / "calls.json").read_text())
    assert args[:3] == ["-m", "rstlib.analysis.plot_rnn_decoupling", str(tmp_path / "results" / name)]
    assert ("--all-neurons" in args) == (dataset == "synthetic")
    if dataset == "electricity":
        assert args[args.index("--dataset")+1] == dataset


def test_raw_preflight_override_cannot_desynchronize_run_and_plot(tmp_path):
    env = environment(tmp_path, X_DATASET="electricity", X_RNN_SET="rnn_arm.electricity_preflight=true")
    result = subprocess.run(["bash", str(ROOT / "rst.sh"), "exp1", "smoke"],
                            env=env, cwd=ROOT, capture_output=True, text=True, timeout=10)
    assert result.returncode == 2
    assert "X_ELECTRICITY_PREFLIGHT" in result.stderr
    assert not (tmp_path / "results").exists()
    assert not (tmp_path / "calls.json").exists()


@pytest.mark.parametrize("script", ["rst.sh", "plot_all.sh"])
def test_electricity_flags_do_not_retarget_exp3_validation(tmp_path, script):
    env = environment(tmp_path, X_DATASET="electricity", X_NAV_STAGE="validation")
    result = subprocess.run(["bash", str(ROOT / script), "exp2", "full"],
                            env=env, cwd=ROOT, capture_output=True, text=True, timeout=10)
    assert result.returncode == 2
    assert not (tmp_path / "results").exists()
    assert not (tmp_path / "calls.json").exists()
