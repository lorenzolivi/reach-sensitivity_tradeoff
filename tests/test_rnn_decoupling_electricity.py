"""Electricity decoupling binds actual targets, partitions and one trained head."""
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from diagnostics import rnn_decoupling as diagnostic
from rstlib.analysis import plot_rnn_decoupling as analysis
from rstlib.core import real_data


@pytest.fixture
def dataset(tmp_path):
    path = tmp_path / "fixture.npz"
    hours = np.arange(16000)
    values = np.stack((np.sin(hours / 12), np.cos(hours / 9)), axis=1).astype("float32")
    np.savez_compressed(path, values=values, valid=np.ones_like(values, dtype=bool), timestamps=hours*60)
    manifest = dict(dataset="electricity", splits=real_data.SPLITS,
        preparation_version=real_data.PREPARATION_VERSION, prepared_sha256=real_data.sha256(path),
        source="generated test fixture, not dataset evidence", normalization="per_client_training_only")
    path.with_suffix(".json").write_text(json.dumps(manifest))
    real_data.load_dataset.cache_clear()
    yield path
    real_data.load_dataset.cache_clear()


def configuration(path, **kwargs):
    return diagnostic.configuration(device="cpu", dataset="electricity", data_path=path, **kwargs)


def test_real_task_identity_context_budget_and_one_trained_head(dataset):
    smoke, preflight = configuration(dataset), configuration(dataset, preflight=True)
    assert smoke["input_dim"] == 8
    assert smoke["forecast_horizons"] == [6, 6]
    assert smoke["trained_forecast_horizons_hours"] == [6]
    assert smoke["trained_readout_indices"] == [0]
    assert not smoke["adaptive_readouts"]
    assert smoke["task_design"]["burnin_input_steps"] == 167
    assert smoke["task_design"]["scored_input_steps"] == 1
    assert smoke["probe_window"]["total_hours"] == 295
    assert smoke["data_identity"]["prepared_sha256"] == real_data.sha256(dataset)
    assert smoke["data_identity"]["manifest_sha256"] == real_data.sha256(dataset.with_suffix(".json"))
    assert smoke["budget"]["maximum_optimizer_updates"] == 5248
    assert preflight["budget"]["maximum_optimizer_updates"] == 192
    assert preflight["execution_role"] == "preflight"
    assert smoke["seed"] != diagnostic.configuration()["seed"]
    assert not smoke["final_test_partition_used"]
    assert "rstlib/core/real_data.py" in diagnostic.source_hashes("electricity")


def test_undeclared_full_and_invalid_data_fail_before_outputs(dataset, tmp_path, capsys):
    for args in (["--profile", "full", "--protocol", str(tmp_path/"missing.json")], ["--data-path", str(tmp_path/"missing.npz")]):
        with pytest.raises(SystemExit):
            diagnostic.main(["--dataset", "electricity", "--output-dir", str(tmp_path/"unused"), *args])
        assert not (tmp_path/"unused").exists()
    manifest_path = dataset.with_suffix(".json")
    manifest = json.loads(manifest_path.read_text())
    manifest["splits"]["development"] = [.1, .8]
    manifest_path.write_text(json.dumps(manifest))
    real_data.load_dataset.cache_clear()
    with pytest.raises(ValueError, match="chronological"):
        configuration(dataset)


def test_plan_only_validates_data_but_creates_no_run(dataset, tmp_path, capsys):
    output = tmp_path/"unused"
    with patch.object(diagnostic, "run") as run:
        diagnostic.main(["--dataset", "electricity", "--data-path", str(dataset), "--preflight",
                         "--plan-only", "--output-dir", str(output)])
    run.assert_not_called()
    assert not output.exists()
    plan = json.loads(capsys.readouterr().out)
    assert plan["dataset"] == "electricity"
    assert plan["maximum_optimizer_updates"] == 192
    assert plan["execution_role"] == "preflight"


def test_manual_score_uses_development_and_only_last_output(dataset):
    import torch
    cfg = configuration(dataset)
    cfg["decoupling_population"] = "gradient_median_subset"
    x = torch.zeros((2, 168, 8))
    y = torch.zeros((2, 168, 2))
    y[:, -1, 0] = 3.
    prediction = torch.full((2, 168, 1), 999.)
    prediction[:, -1, 0] = 5.
    state = dict(device="cpu", seed=cfg["seed"], model=lambda _: prediction)
    row = dict(numerical_resolved=False, optimizer_state_complete=True, numerical_failure="beta_unresolved")
    arrays = dict(tau_all=np.tile([20.,40.,80.,160.], (4,1)), mask_active=np.ones(4,dtype=bool))
    with patch.object(diagnostic.shared, "measure", return_value=(row, arrays)), \
            patch.object(diagnostic.shared, "batch", return_value=(x,y)) as batch:
        measured = diagnostic.measure(state, cfg, None, Path("unused"))
    assert batch.call_args.kwargs == {"split": "development"}
    assert measured["task_score"] == pytest.approx(1-4/cfg["task_design"]["reference_variances"][0])
    assert measured["forecast_score_windows"] == 2
    assert measured["forecast_horizon_hours"] == 6


def test_training_probe_and_scoring_use_disjoint_actual_windows_and_paired_clones(dataset, monkeypatch):
    import torch
    torch.set_num_threads(1)
    cfg = configuration(dataset, preflight=True)
    cfg.update(hidden_size=16, batch_size=2, probe_batch_size=2, probe_scored_steps=4, rayleigh_samples=4)
    seen = []
    def track(*args, **kwargs):
        x, y, meta = real_data.real_batch(*args, **kwargs, return_metadata=True)
        seen.append((x.copy(), y.copy(), meta))
        lo, hi = real_data.split_bounds(cfg, meta["split"])
        assert np.all(meta["origins"] >= lo)
        assert np.all(meta["target_rows"] < hi)
        assert meta["split"] != "test"
        return x, y
    monkeypatch.setattr(diagnostic.shared, "real_batch", track)
    initial = diagnostic.shared.new_state(cfg, "cpu", .009, cfg["seed"])
    budget = diagnostic.shared.Budget(cfg)
    diagnostic.shared.train(initial, 1, cfg, budget)
    first, second = [diagnostic.shared.clone_state(initial, cfg) for _ in range(2)]
    diagnostic.shared.train(first, 1, cfg, budget)
    diagnostic.shared.train(second, 1, cfg, budget)
    np.testing.assert_array_equal(seen[-2][0], seen[-1][0])
    np.testing.assert_array_equal(seen[-2][1], seen[-1][1])
    for key, tensor in first["model"].state_dict().items():
        assert torch.equal(tensor, second["model"].state_dict()[key])
    assert all(not p.requires_grad for p in initial["model"].long_readout.parameters())
    diagnostic.shared.snapshot(initial, cfg)
    assert seen[-1][2]["split"] == "probe"
    assert seen[-1][0].shape[1] == 167+4
    diagnostic.shared.batch(cfg, "cpu", 123, split=cfg["real_score_split"])
    assert seen[-1][2]["split"] == "development"
    assert seen[-1][0].shape[1] == 168


def test_dataset_changes_after_configuration_are_rejected(dataset, tmp_path):
    cfg = configuration(dataset)
    path = dataset.with_suffix(".json")
    path.write_text(path.read_text()+"\n")
    with pytest.raises(ValueError, match="identity changed"):
        diagnostic.run(cfg, tmp_path/"unused")
    assert not (tmp_path/"unused").exists()


def test_dataset_mismatch_refused_before_analysis_log(tmp_path):
    (tmp_path/"resolved_config.json").write_text(json.dumps({"dataset":"synthetic"}))
    with pytest.raises(SystemExit):
        analysis.main([str(tmp_path), "--dataset", "electricity"])
    assert not (tmp_path/"analysis_review.log").exists()


def test_tiny_electricity_execution_and_saved_report(dataset, tmp_path):
    cfg = configuration(dataset, preflight=True)
    cfg.update(hidden_size=16, batch_size=2, train_steps=1, probe_batch_size=2,
               probe_scored_steps=4, rayleigh_samples=4, minimum_active_units=4,
               minimum_tail_units=4, bootstrap=20)
    cfg["probe_window"].update(scored_hours=4, total_hours=171)
    cfg["budget"]["maximum_optimizer_updates"] = 162
    output = tmp_path/"electricity"
    metadata = diagnostic.run(cfg, output)
    assert metadata["status"] == "complete"
    assert metadata["completed_updates"] == 162
    assert metadata["timing"]["direct_training_updates"] == 2
    assert metadata["timing"]["measurement_calls"] == 40
    summary = analysis.analyze(output, dataset="electricity")
    assert summary["n_planned_networks"] == 2
    assert not summary["primary_contrasts_supported"]
    assert summary["execution_role"] == "preflight"
    assert (output/"electricity_forecast_skill.png").is_file()
    assert "second head is frozen and unused" in (output/"report.md").read_text()
    assert not summary["final_test_partition_used"]
    with pytest.raises(ValueError, match="export"):
        analysis.analyze(output, paper_dir=tmp_path/"paper")
    assert not (tmp_path/"paper").exists()
