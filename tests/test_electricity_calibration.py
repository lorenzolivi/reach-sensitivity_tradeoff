"""A cloned measurement must not change the declared learning trajectory."""
import gzip
import json
from unittest.mock import patch

import numpy as np
import pytest

from diagnostics import electricity_calibration as diagnostic
from rstlib.core.real_data import real_batch
from rstlib.experiments import rnn_command as shared
from rstlib.experiments import rnn_response_electricity as electricity
from test_electricity_response import config


def test_learning_curve_keeps_measurement_updates_off_the_original_trajectory(config, tmp_path, monkeypatch):
    import torch
    cfg = electricity.resolved_config(config)
    seed = diagnostic.SEED+300000
    cfg.update(control_values=[.009], independent_network_seeds=[seed], training_checkpoints=[2,4],
               budget=dict(maximum_optimizer_updates=20), run_role="test_fixture")
    monkeypatch.setattr(diagnostic, "render", lambda *args: None)
    out = tmp_path/"curve"
    with patch.object(shared, "real_batch", wraps=real_batch) as batches:
        result = diagnostic.run(cfg, out)
    assert result["completed_updates"] == 20
    assert result["completed_measurement_points"] == 2
    assert result["status"] == "complete"
    assert {call.kwargs["split"] for call in batches.call_args_list} == {"train", "probe", "development"}
    with gzip.open(out/f"checkpoints/c0_s{seed}_t4.pt.gz", "rb") as stream:
        original = torch.load(stream, weights_only=False)
    with gzip.open(out/f"checkpoints/c0_s{seed}_t4_post_measurement.pt.gz", "rb") as stream:
        clone = torch.load(stream, weights_only=False)
    assert original["step"] == 4 and clone["step"] == 12
    expected = shared.new_state(cfg, "cpu", .009, seed)
    shared.train(expected, 4, cfg, shared.Budget(cfg))
    for key, value in expected["model"].state_dict().items():
        assert torch.equal(value, original["model"][key])
    with np.load(out/f"forecasts/c0_s{seed}_t2.npz") as first, np.load(out/f"forecasts/c0_s{seed}_t4.npz") as last:
        np.testing.assert_array_equal(first["targets"], last["targets"])
    before = (out/"summary.json").read_bytes()
    with pytest.raises(FileExistsError):
        diagnostic.run(cfg, out)
    assert (out/"summary.json").read_bytes() == before


def test_default_plan_is_bounded_and_preserves_provisional_thresholds(config):
    cfg = diagnostic.configured(config["rnn_arm"]["data_path"])
    assert cfg["budget"]["maximum_optimizer_updates"] == 17024
    assert cfg["independent_network_seeds"] == [70605001,70705001]
    assert cfg["training_checkpoints"] == [64,256,512,1024,2048]
    assert cfg["evaluation_batches"]*cfg["batch_size"] == 512
    assert {k:cfg[k] for k in ("task_min_score","fisher_information_cap","steerability_floor")} == {
        "task_min_score":.5,"fisher_information_cap":3.5,"steerability_floor":.04}
