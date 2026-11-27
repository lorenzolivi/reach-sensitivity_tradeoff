"""The named pipeline reuses the calibrated smoke's scientific recipe."""
import hashlib
import json

import pytest

from diagnostics import electricity_calibrated_smoke as legacy
from rstlib.experiments import electricity_calibrated_smoke as recipe
from test_electricity_calibrated_smoke import protocol
from test_electricity_response import config


def test_main_recipe_matches_legacy_without_writing(config, protocol, tmp_path):
    output = tmp_path / "new results"
    request, cfg, raw, digest = recipe.prepare_request(
        protocol, config["rnn_arm"]["data_path"], output, device="auto")
    old, old_raw, old_digest, _ = legacy.prepare(
        protocol, config["rnn_arm"]["data_path"], output)
    assert {k: v for k, v in cfg.items() if k != "electricity_runner_sha256"} == {
        k: v for k, v in old.items() if k != "electricity_runner_sha256"}
    assert request["rnn_arm"]["device"] == "cpu"
    assert cfg["electricity_runner_sha256"] == hashlib.sha256(
        recipe.Path(recipe.__file__).read_bytes()).hexdigest()
    assert (raw, digest) == (old_raw, old_digest)
    assert cfg["budget"]["maximum_optimizer_updates"] == 78528
    assert not output.exists()


def test_snapshot_keeps_protocol_bytes_and_refuses_reuse(config, protocol, tmp_path):
    output = tmp_path / "new results"
    _, cfg, raw, digest = recipe.prepare_request(
        protocol, config["rnn_arm"]["data_path"], output)
    archive = recipe.write_protocol_snapshot(protocol, output, cfg, raw, digest)
    assert (archive / "electricity_calibrated_smoke.json").read_bytes() == protocol.read_bytes()
    plan = json.loads((archive / "launch_plan.json").read_text())
    assert plan["protocol_sha256"] == digest
    assert plan["source_runner_sha256"] == cfg["electricity_runner_sha256"]
    assert plan["maximum_optimizer_updates"] == 78528
    with pytest.raises(FileExistsError):
        recipe.prepare_request(protocol, config["rnn_arm"]["data_path"], output)


@pytest.mark.parametrize("options, message", [
    ({"device": "cuda"}, "runs on CPU"),
    ({"num_threads": 0}, "positive integer"),
    ({"num_threads": True}, "positive integer"),
])
def test_invalid_operational_options_do_not_create_output(
        config, protocol, tmp_path, options, message):
    output = tmp_path / "new results"
    with pytest.raises(ValueError, match=message):
        recipe.prepare_request(protocol, config["rnn_arm"]["data_path"], output, **options)
    assert not output.exists()
