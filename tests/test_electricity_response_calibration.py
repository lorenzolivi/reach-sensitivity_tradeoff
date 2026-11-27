"""Checkpoint replay and parent/protocol checks for fit-only development."""
import json

import numpy as np
import pytest
import torch

from diagnostics import electricity_calibration as learning
from diagnostics import electricity_response_calibration as diagnostic
from rstlib.experiments import rnn_command as shared
from rstlib.experiments import rnn_response as response
from rstlib.experiments import rnn_response_electricity as electricity
from test_electricity_response import config


@pytest.fixture
def parent(config,tmp_path,monkeypatch):
    cfg=electricity.resolved_config(config)
    cfg.update(control_values=[.009],independent_network_seeds=[learning.SEED+300000],training_checkpoints=[2,4],
        diagnostic_contract=learning.CONTRACT,selection_seeds=1,
        budget=dict(maximum_optimizer_updates=20),run_role="test_fixture")
    monkeypatch.setattr(learning,"render",lambda *args:None)
    monkeypatch.setattr(diagnostic,"render",lambda *args:None)
    out=tmp_path/"parent"
    learning.run(cfg,out)
    return out


def test_restored_model_optimizer_and_actuator_replay_identically(parent,tmp_path):
    cfg,original,bases,paths,_=diagnostic.prepare(parent,4)
    restored=diagnostic.restore(paths[0],original,bases[0])
    # Recreate the uninterrupted trajectory, including the cloned origin's two
    # measurement windows, without reading either checkpoint for this branch.
    direct=shared.new_state(original,"cpu",bases[0]["control_value"],bases[0]["seed"])
    direct_budget=shared.Budget(cfg)
    shared.train(direct,4,original,direct_budget)
    direct=shared.clone_state(direct,original)
    response.observe(direct,original,direct_budget,tmp_path/"direct_early.npz")
    response.observe(direct,original,direct_budget,tmp_path/"direct_late.npz")
    direct["cohort"]=direct["previous"].copy()
    assert direct["step"]==restored["step"]==12
    shared.train(direct,4,cfg,direct_budget)
    shared.train(restored,4,cfg,shared.Budget(cfg))

    def assert_same_tree(left,right):
        if torch.is_tensor(left):
            assert torch.equal(left,right)
        elif isinstance(left,dict):
            assert left.keys()==right.keys()
            for key in left: assert_same_tree(left[key],right[key])
        elif isinstance(left,(list,tuple)):
            assert len(left)==len(right)
            for a,b in zip(left,right): assert_same_tree(a,b)
        else:
            assert left==right

    assert_same_tree(direct["model"].state_dict(),restored["model"].state_dict())
    assert_same_tree(direct["optimizer"].state_dict(),restored["optimizer"].state_dict())
    assert torch.equal(direct["actuator"].generator.get_state(),restored["actuator"].generator.get_state())
    assert direct["actuator"].eta_g==restored["actuator"].eta_g
    assert direct["step"]==restored["step"]==16
    np.testing.assert_array_equal(direct["cohort"],restored["cohort"])
    np.testing.assert_array_equal(direct["previous"],restored["previous"])
    output=tmp_path/"responses"
    result=diagnostic.run(parent,4,output)
    assert result["status"]=="complete"
    assert result["completed_updates"]==48
    assert result["final_test_used"] is False
    assert not (output/"trials.csv").exists()
    frozen=json.loads((output/"frozen_predictions.json").read_text())
    assert frozen["fresh_comparison_run"] is False
    assert len(frozen["selection"]["candidates"])==1
    with pytest.raises(FileExistsError): diagnostic.run(parent,4,output)


def test_bad_ages_grids_and_changed_parent_rejected(parent):
    with pytest.raises(ValueError,match="saved checkpoint"):
        diagnostic.prepare(parent,3)
    with pytest.raises(ValueError,match="complete measurement"):
        diagnostic.prepare(parent,4,[1,2,3,4])
    path=parent/"resolved_config.json"
    cfg=json.loads(path.read_text());cfg["task_min_score"]=.1
    path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError,match="checksum"):
        diagnostic.prepare(parent,4)
