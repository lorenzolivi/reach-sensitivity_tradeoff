"""Archived parent references remain readable and protected after folder moves.

No models, trajectories, numerical analysis, or figures are produced here.
"""
import importlib
from pathlib import Path
from unittest.mock import Mock

import pytest

from rstlib.analysis import navigation_followup as followup
from rstlib.analysis import navigation_front_refinement as refinement
from rstlib.analysis import navigation_lyapunov_extension as lyapunov
from rstlib.analysis import navigation_reach_extension as reach
from rstlib.core import io_utils
from rstlib.core import navigation_storage as storage


def test_followup_resolves_relative_legacy_parents_without_rewriting_plan(tmp_path):
    source = tmp_path / "exp3_navigation_fiber_full" / "rnn"
    source.mkdir(parents=True)
    development = tmp_path / "exp3_navigation_development_full" / "rnn"
    pooled_reach = tmp_path / "exp3_navigation_reach_full" / "rnn"
    development.mkdir(parents=True)
    pooled_reach.mkdir(parents=True)
    plan = dict(parent_relative_path="../../exp2_development_full/rnn",
                reach_relative_path="../../exp2_reach_full/rnn")
    receipt = source / "plan.json.gz"
    storage.atomic_write_json_gz(receipt, plan)
    original = receipt.read_bytes()

    assert followup._parents(source) == (plan, development, pooled_reach)
    assert receipt.read_bytes() == original
    assert not (tmp_path / "exp2_development_full").exists()
    assert not (tmp_path / "exp2_reach_full").exists()


def test_resolver_normalizes_parent_traversal_and_preserves_artifact_suffix(tmp_path):
    parent = tmp_path / "exp3_navigation_development_full" / "rnn"
    parent.mkdir(parents=True)
    source = tmp_path / "exp3_navigation_fiber_full" / "rnn"
    archived = source / "../../exp2_development_full/rnn/checkpoints/terminal/case.json.gz"
    assert io_utils.resolve_navigation_path(archived) == parent / "checkpoints/terminal/case.json.gz"


@pytest.mark.parametrize("name", ["exp2_acquisition_maintenance_full/rnn/resolved_config.json",
    "exp2_rnn_full/rnn/source_hashes.json", "notes/exp2_development_full.json"])
def test_relocation_does_not_rename_unrelated_experiment_paths(tmp_path, name):
    path = tmp_path / name
    assert io_utils.resolve_navigation_path(path) == path


@pytest.mark.parametrize("analyzer", ["lyapunov", "reach"])
@pytest.mark.parametrize("role", ["source", "calibration"])
def test_supplementary_analysis_cannot_write_inside_a_moved_parent(tmp_path, monkeypatch,
                                                                 analyzer, role):
    source = tmp_path / "extension" / "rnn"
    source.mkdir(parents=True)
    stage = "development" if role == "source" else f"{analyzer}_calibration"
    legacy_prefix = "exp2_" if role == "source" else "exp3_"
    original_parent = tmp_path / f"{legacy_prefix}{stage}_full" / "rnn"
    moved_parent = tmp_path / f"exp3_navigation_{stage}_full" / "rnn"
    moved_parent.mkdir(parents=True)
    receipt = moved_parent / "original_receipt.json.gz"
    receipt.write_bytes(b"preserve archived evidence")
    output = moved_parent / "analysis"

    if analyzer == "lyapunov":
        plan = {"source": str(original_parent)} if role == "source" else {
            "development_evidence": {"archive": str(original_parent)}}
        monkeypatch.setattr(lyapunov, "load_archive", lambda _: (plan, [], {}))
        compute = Mock(side_effect=AssertionError("must reject before numerical analysis"))
        monkeypatch.setattr(lyapunov, "closure_assessment", compute)
        with pytest.raises(ValueError, match="original parent archives"):
            lyapunov.analyze(source, output)
    else:
        plan = dict(source=str(original_parent if role == "source" else tmp_path/"other"))
        if role == "calibration":
            plan["calibration_evidence"] = {"summary": str(original_parent/"summary.json.gz")}
        monkeypatch.setattr(reach, "load", lambda _: {"plan": plan})
        compute = Mock(side_effect=AssertionError("must reject before numerical analysis"))
        monkeypatch.setattr(reach.exchange, "summarize", compute)
        with pytest.raises(ValueError, match="parent or calibration archive"):
            reach.analyze(source, output)

    compute.assert_not_called()
    assert not output.exists()
    assert receipt.read_bytes() == b"preserve archived evidence"
    assert not original_parent.exists()


def test_front_refinement_analysis_protects_its_moved_relative_parent(tmp_path, monkeypatch):
    source = tmp_path / "exp3_navigation_front_refinement_full" / "rnn"
    source.mkdir(parents=True)
    parent = tmp_path / "exp3_navigation_development_full" / "rnn"
    parent.mkdir(parents=True)
    plan = dict(candidates=[], planned_seeds=[],
                parent_relative_paths={"development": "../../exp2_development_full/rnn"})
    storage.atomic_write_json_gz(source/"plan.json.gz", plan)
    storage.atomic_write_json_gz(source/"refinement_design.json.gz", {"payload": {}})
    monkeypatch.setattr(refinement, "load_refinement", lambda *args: ({}, {}, [], {"stage": "confirmation"}))
    compute = Mock(side_effect=AssertionError("must reject before numerical analysis"))
    monkeypatch.setattr(refinement.exchange, "analyze", compute)
    with pytest.raises(ValueError, match="separate from source archives"):
        refinement.analyze(source, parent/"analysis")
    compute.assert_not_called()
    assert not (parent/"analysis").exists()


@pytest.mark.parametrize("stage,parent_stage", [("readout", "development"),
    ("exchange", "development"), ("mechanism", "development")])
def test_unpinned_direct_measurement_clis_default_to_canonical_paths(tmp_path, monkeypatch,
                                                                   stage, parent_stage):
    module = importlib.import_module(f"rstlib.experiments.rnn_navigation_{stage}")
    run = Mock(return_value={})
    monkeypatch.setattr(module, "run", run)
    monkeypatch.chdir(tmp_path)
    module.main(["--profile", "smoke"])
    assert run.call_args.args == (Path(f"results/exp3_navigation_{parent_stage}_smoke/rnn"),
                                 Path(f"results/exp3_navigation_{stage}_smoke/rnn"), "smoke")
    assert run.call_args.kwargs["device"] == "cpu"
    assert not (tmp_path/"results").exists()
