"""Named main-pipeline plotting routes only the requested saved experiments."""

from argparse import Namespace
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

import plot


ROOT = Path(__file__).resolve().parents[1]


def shell_environment(root, **settings):
    fake = root / "fake python"
    fake.write_text(
        '#!/usr/bin/env python3\nimport json,os,sys\n'
        'with open(os.environ["CALLS"], "a") as stream:\n'
        ' stream.write(json.dumps(sys.argv[1:])+"\\n")\n'
    )
    fake.chmod(0o755)
    environment = {
        key: value for key, value in os.environ.items()
        if not key.startswith(("X_", "RST_", "PIPELINE_"))
        and key not in {"DPI", "PROFILE", "RESULTS_DIR", "OUTDIR"}
    }
    environment.update(PYTHON=str(fake), CALLS=str(root / "calls.jsonl"),
                       RESULTS_DIR=str(root / "results"), MPLCONFIGDIR=str(root / "mplcache"),
                       **settings)
    return environment


def invoke(root, *arguments, **settings):
    return subprocess.run(["bash", str(ROOT / "plot_all.sh"), *arguments],
                          env=shell_environment(root, **settings), cwd=ROOT,
                          capture_output=True, text=True, timeout=15)


def calls(root):
    return [json.loads(line) for line in (root / "calls.jsonl").read_text().splitlines()]


@pytest.mark.parametrize("command,legacy", [("maintenance", "exp1"), ("navigation", "exp2")])
def test_named_shell_commands_retain_historical_dispatch(tmp_path, command, legacy):
    result = invoke(tmp_path, command, "full", "--dataset", "synthetic", "--dpi", "600")
    assert result.returncode == 0, result.stdout + result.stderr
    [arguments] = calls(tmp_path)
    assert Path(arguments[0]).name == "plot.py"
    assert arguments[arguments.index("--experiment") + 1] == legacy
    assert arguments[arguments.index("--dpi") + 1] == "600"


@pytest.mark.parametrize("preflight", [False, True])
def test_electricity_all_reads_both_supported_experiments_without_navigation(tmp_path, preflight):
    role = "preflight" if preflight else "smoke"
    results = tmp_path / "results with spaces"
    archive = results / f"exp1_decoupling_electricity_{role}"
    archive.mkdir(parents=True)
    (archive / "windows.csv").write_text("saved data\n")
    arguments = ["all", "--dataset", "electricity", "--results-dir", str(results)]
    if preflight:
        arguments.append("--preflight")
    result = invoke(tmp_path, *arguments)
    assert result.returncode == 0, result.stdout + result.stderr
    decoupling, maintenance = calls(tmp_path)
    assert decoupling[:3] == ["-m", "rstlib.analysis.plot_rnn_decoupling", str(archive)]
    assert decoupling[-2:] == ["--dataset", "electricity"]
    assert maintenance[maintenance.index("--experiment") + 1] == "exp1"
    assert maintenance[maintenance.index("--dataset") + 1] == "electricity"
    assert ("--preflight" in maintenance) is preflight


def test_named_decoupling_accepts_explicit_matching_dataset(tmp_path):
    archive = tmp_path / "results/exp1_decoupling_electricity_smoke"
    archive.mkdir(parents=True)
    (archive / "windows.csv").write_text("saved data\n")
    result = invoke(tmp_path, "decoupling", "smoke", "--dataset", "electricity",
                    X_DATASET="electricity")
    assert result.returncode == 0, result.stdout + result.stderr
    assert calls(tmp_path)[0][-2:] == ["--dataset", "electricity"]


@pytest.mark.parametrize("arguments,settings", [
    (["maintenance", "--dataset", "electricity"], {"X_DATASET": "synthetic"}),
    (["navigation", "--dataset", "electricity"], {}),
    (["decoupling", "--dpi", "600"], {}),
    (["maintenance", "full", "--dataset", "electricity", "--preflight"], {}),
])
def test_invalid_named_plot_selection_fails_before_outputs(tmp_path, arguments, settings):
    result = invoke(tmp_path, *arguments, **settings)
    assert result.returncode == 2, result.stdout + result.stderr
    assert not (tmp_path / "results").exists()
    assert not (tmp_path / "calls.jsonl").exists()


def direct_args(root, experiment="decoupling", dataset="synthetic", **settings):
    values = dict(experiment=experiment, modality="rnn", profile="smoke", results_root=str(root),
                  dataset=dataset, preflight=False, decoupling_source=None,
                  run_role="standard", dpi=None, navigation_stage="plan")
    values.update(settings)
    return Namespace(**values)


@pytest.mark.parametrize("experiment", ["decoupling", "exp0"])
@pytest.mark.parametrize("dataset,preflight", [("synthetic", False), ("electricity", False), ("electricity", True)])
def test_direct_decoupling_alias_uses_existing_saved_data_reader(tmp_path, experiment, dataset, preflight):
    suffix = "_electricity" if dataset == "electricity" else ""
    role = "preflight" if preflight else "smoke"
    archive = tmp_path / f"exp1_decoupling{suffix}_{role}"
    archive.mkdir()
    (archive / "windows.csv").write_text("saved data\n")
    args = direct_args(tmp_path, experiment, dataset, preflight=preflight)
    reader = SimpleNamespace(main=Mock())
    with patch.object(plot, "parse_args", return_value=args), \
            patch.object(plot.importlib, "import_module", return_value=reader) as loader, \
            patch.dict(os.environ, {}, clear=True):
        plot.main()
    loader.assert_called_once_with("rstlib.analysis.plot_rnn_decoupling")
    expected = [str(archive), "--dataset", dataset]
    if dataset == "synthetic":
        expected.append("--all-neurons")
    reader.main.assert_called_once_with(expected)


def test_direct_decoupling_rejects_ambiguity_and_deduplicates_symlinks(tmp_path):
    canonical = tmp_path / "exp1_decoupling_smoke"
    canonical.mkdir()
    (canonical / "windows.csv").write_text("saved data\n")
    legacy = tmp_path / "rnn_decoupling_smoke_previous"
    legacy.mkdir()
    (legacy / "windows.csv").write_text("other saved data\n")
    with pytest.raises(ValueError, match="found 2.*--decoupling-source"):
        plot.resolve_decoupling_run(tmp_path, "smoke", "synthetic")
    assert plot.resolve_decoupling_run(tmp_path, "smoke", "synthetic", source=canonical) == canonical
    (legacy / "windows.csv").unlink()
    legacy.rmdir()
    legacy.symlink_to(canonical.name, target_is_directory=True)
    assert plot.resolve_decoupling_run(tmp_path, "smoke", "synthetic") == canonical


@pytest.mark.parametrize("experiment,folder,reader_module", [
    ("maintenance", "exp2_acquisition_maintenance_smoke", "rstlib.analysis.plot_rnn_response"),
    ("navigation", "exp3_navigation_plan_smoke", "rstlib.analysis.plot_rnn_navigation"),
])
def test_direct_other_semantic_aliases_preserve_readers(tmp_path, experiment, folder, reader_module):
    archive = tmp_path / folder / "rnn"
    archive.mkdir(parents=True)
    reader = SimpleNamespace(plot=Mock(return_value=[]))
    with patch.object(plot, "parse_args", return_value=direct_args(tmp_path, experiment)), \
            patch.object(plot.importlib, "import_module", return_value=reader) as loader:
        plot.main()
    loader.assert_called_once_with(reader_module)
    reader.plot.assert_called_once_with(archive, archive, None)


def test_direct_decoupling_dpi_rejected_before_loading_or_writing(tmp_path):
    with patch.object(plot, "parse_args", return_value=direct_args(tmp_path, dpi=600)), \
            patch.object(plot.importlib, "import_module") as loader, \
            pytest.raises(SystemExit, match="fixed figure resolutions"):
        plot.main()
    loader.assert_not_called()
    assert not list(tmp_path.iterdir())
