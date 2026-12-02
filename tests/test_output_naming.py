"""Folder migration contracts; all workload and plotting calls are mocked."""
from argparse import Namespace
import contextlib
import io
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

import plot
from diagnostics import rnn_decoupling as diagnostic
from rstlib.core.io_utils import decoupling_run_name, experiment_run_name
from rstlib.core import io_utils


def test_active_maintenance_names_follow_paper_numbering_and_navigation():
    assert experiment_run_name("exp1", "smoke", rnn_arm=True) == "exp2_acquisition_maintenance_smoke"
    assert experiment_run_name("exp2", "full", navigation_stage="validation") == "exp3_navigation_validation_full"


def test_task_and_profile_names_do_not_collide():
    names = set()
    for profile in ("smoke", "full"):
        decoupling = decoupling_run_name(profile, "synthetic")
        maintenance = experiment_run_name("exp1", profile, rnn_arm=True)
        assert decoupling == f"exp1_decoupling_{profile}"
        assert maintenance == f"exp2_acquisition_maintenance_{profile}"
        names.update((decoupling, maintenance))
    assert len(names) == 4


@pytest.mark.parametrize("profile", ["smoke", "full"])
def test_decoupling_default_is_descriptive_and_never_overwrites(tmp_path, profile):
    # Redirect the module's repository root; neither experiment nor analysis runs.
    expected = tmp_path / "results" / f"exp1_decoupling_{profile}"
    with patch.object(diagnostic, "ROOT", tmp_path), \
            patch.object(diagnostic, "run") as run, \
            patch("rstlib.analysis.plot_rnn_decoupling.analyze") as analyze, \
            contextlib.redirect_stdout(io.StringIO()):
        diagnostic.main(["--profile", profile])
        assert run.call_args.args[1] == expected
        analyze.assert_called_once_with(expected)
        original = (expected / "run.log").read_bytes()
        with pytest.raises(SystemExit):
            diagnostic.main(["--profile", profile])
        assert (expected / "run.log").read_bytes() == original
        assert run.call_count == 1


def _plot_args(root):
    return Namespace(experiment="exp1", modality="rnn", profile="smoke",
        results_root=str(root), dataset="synthetic", run_role="rnn_arm",
        dpi=None, navigation_stage="plan")


@pytest.mark.parametrize("name", ["exp2_acquisition_maintenance_smoke", "exp1_rnn_smoke"])
def test_maintenance_plot_reads_canonical_or_imported_legacy_archive_without_mutation(tmp_path, name):
    archive = tmp_path / name / "rnn"
    archive.mkdir(parents=True)
    receipt = archive / "source_hashes.json"
    original = b'{"historical_path":"exp1_rnn_smoke/rnn"}\n'
    receipt.write_bytes(original)
    reader = SimpleNamespace(plot=Mock(return_value=[]))
    with patch.object(plot, "parse_args", return_value=_plot_args(tmp_path)), \
            patch.object(plot.importlib, "import_module", return_value=reader):
        plot.main()
    reader.plot.assert_called_once_with(archive, archive, None)
    assert receipt.read_bytes() == original


def test_maintenance_plot_rejects_two_distinct_archives_before_analysis(tmp_path):
    for name in ("exp2_acquisition_maintenance_smoke", "exp1_rnn_smoke"):
        (tmp_path / name / "rnn").mkdir(parents=True)
    with patch.object(plot, "parse_args", return_value=_plot_args(tmp_path)), \
            patch.object(plot.importlib, "import_module") as loader, \
            pytest.raises(SystemExit, match="ambiguous|both|multiple"):
        plot.main()
    loader.assert_not_called()


def test_maintenance_legacy_symlink_is_one_archive(tmp_path):
    archive = tmp_path / "exp2_acquisition_maintenance_smoke" / "rnn"
    archive.mkdir(parents=True)
    (tmp_path / "exp1_rnn_smoke").symlink_to(archive.parent.name, target_is_directory=True)
    reader = SimpleNamespace(plot=Mock(return_value=[]))
    with patch.object(plot, "parse_args", return_value=_plot_args(tmp_path)), \
            patch.object(plot.importlib, "import_module", return_value=reader):
        plot.main()
    reader.plot.assert_called_once_with(archive, archive, None)


@pytest.mark.parametrize("stage", ["plan", "pilot", "coverage", "measurement", "readout", "reach",
    "fiber", "precision", "scaling", "exchange", "mechanism", "audit", "development", "freeze",
    "validation", "lyapunov_extension", "reach_extension", "front_refinement"])
def test_navigation_resolver_writes_canonical_and_reads_legacy_without_changing_receipts(tmp_path, stage):
    canonical = tmp_path / f"exp3_navigation_{stage}_full" / "rnn"
    assert io_utils.resolve_navigation_run(tmp_path, stage, "full") == canonical
    legacy = tmp_path / f"exp2_{stage}_full" / "rnn"
    legacy.mkdir(parents=True)
    receipt = legacy / "terminal.json.gz"
    receipt.write_bytes(b"historical-receipt-remains-byte-identical")
    assert io_utils.resolve_navigation_run(tmp_path, stage, "full") == legacy
    legacy.parent.rename(canonical.parent)
    assert io_utils.resolve_navigation_run(tmp_path, stage, "full") == canonical
    assert (canonical/receipt.name).read_bytes() == b"historical-receipt-remains-byte-identical"


@pytest.mark.parametrize("stage", ["lyapunov_extension", "reach_extension", "front_refinement"])
def test_navigation_supplement_resolves_previous_exp3_name(tmp_path, stage):
    legacy = tmp_path / f"exp3_{stage}_full" / "rnn"
    legacy.mkdir(parents=True)
    assert io_utils.resolve_navigation_run(tmp_path, stage, "full") == legacy


def test_navigation_distinct_archives_are_ambiguous_but_symlink_alias_is_one(tmp_path):
    canonical = tmp_path / "exp3_navigation_validation_full" / "rnn"
    legacy = tmp_path / "exp2_validation_full" / "rnn"
    canonical.mkdir(parents=True)
    legacy.mkdir(parents=True)
    with pytest.raises(ValueError, match="ambiguous"):
        io_utils.resolve_navigation_run(tmp_path, "validation", "full")
    legacy.rmdir()
    legacy.parent.rmdir()
    legacy.parent.symlink_to(canonical.parent.name, target_is_directory=True)
    assert io_utils.resolve_navigation_run(tmp_path, "validation", "full") == canonical


@pytest.mark.parametrize("name", ["exp3_navigation_validation_smoke", "exp2_validation_smoke"])
def test_navigation_plot_reads_canonical_and_legacy_imports(tmp_path, name):
    archive = tmp_path / name / "rnn"
    archive.mkdir(parents=True)
    args = _plot_args(tmp_path)
    args.experiment = "exp2"
    args.run_role = "standard"
    args.navigation_stage = "validation"
    reader = SimpleNamespace(plot=Mock(return_value=[]))
    with patch.object(plot, "parse_args", return_value=args), \
            patch.object(plot.importlib, "import_module", return_value=reader):
        plot.main()
    reader.plot.assert_called_once_with(archive, archive, None)
