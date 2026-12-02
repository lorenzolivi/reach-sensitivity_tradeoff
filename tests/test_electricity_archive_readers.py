"""Saved v1 electricity reports read archived metadata and tables without the source dataset."""

import hashlib
import json

import pytest

from rstlib.analysis import plot_rnn_decoupling as decoupling_reader
from rstlib.analysis import plot_rnn_response_electricity as smoke_reader
from rstlib.analysis import plot_rnn_response_electricity_full as full_reader
from rstlib.core import rnn_holding as holding
from rstlib.core.decoupling_inference import plan, replica_seed
from rstlib.experiments.rnn_decoupling import configuration


def test_analysis_pairs_secondary_with_existing_primary_off_and_preserves_missing():
    cfg = dict(seed=42, evaluation_seeds=3)
    seed = holding.campaign_seeds(cfg, "validation")[0]
    trials = [
        dict(
            strategy="fisher", seed=seed, controller_mode="off", command_budget="primary", joint_success=False
        ),
        dict(
            strategy="fisher", seed=seed, controller_mode="on", command_budget="secondary", joint_success=True
        ),
    ]
    arms, paired = smoke_reader.summarize_trials(trials, cfg, secondary_planned=True)
    pair = next(
        r
        for r in paired
        if r["strategy"] == "fisher" and r["seed"] == seed and r["command_budget"] == "secondary"
    )
    assert pair["on_minus_off"] == 1
    arm = next(
        r
        for r in arms
        if r["strategy"] == "fisher" and r["command_budget"] == "secondary" and r["endpoint"] == "joint_success"
    )
    assert arm["n_planned"] == 3 and arm["n_unknown"] == 2
    with pytest.raises(ValueError, match="duplicate"):
        smoke_reader.summarize_trials(trials + trials, cfg, secondary_planned=True)


def test_renamed_synthetic_archive_is_not_electricity_evidence(tmp_path):
    for name in ("resolved_config.json", "summary.json", "network_manifest.json"):
        (tmp_path / name).write_text(json.dumps(dict(dataset="synthetic", workflow_contract="synthetic")))
    with pytest.raises(ValueError, match="renamed synthetic"):
        smoke_reader.plot(tmp_path, tmp_path / "analysis")
    assert not (tmp_path / "analysis").exists()


def test_primary_cross_strategy_test_retains_adverse_missing_pairs():
    cfg = dict(
        seed=42,
        evaluation_seeds=32,
        bootstrap=200,
        confidence=0.95,
        primary_inference=dict(alpha=0.05, minimum_resolved_pairs=29),
    )
    seeds = holding.campaign_seeds(cfg, "validation")
    rows = [
        dict(
            seed=seed,
            strategy=strategy,
            controller_mode="on",
            command_budget="primary",
            joint_success=strategy == "rsb",
        )
        for seed in seeds
        for strategy in ("rsb", "fisher")
    ]
    all_resolved = full_reader.primary_inference(rows, cfg)
    assert all_resolved["n_resolved"] == 32 and all_resolved["declared_criterion_met"]
    assert all_resolved["difference"]["estimate"] == 1.0
    partial = full_reader.primary_inference(rows[:-8], cfg)
    assert partial["n_planned"] == 32 and partial["n_resolved"] == 28
    assert not partial["declared_criterion_met"]
    assert partial["rsb_arm"]["unknown"] == 4
    assert partial["missing_outcome_sensitivity"]["n_unknown_pairs"] == 4
    assert partial["difference"]["n_planned"] == 32


def test_nonfinite_csv_measurements_remain_unresolved():
    cfg = dict(tau_min=10.0, tau_max=120000.0)
    for missing in ("nan", "NaN", "inf", "-inf"):
        row = full_reader._typed(
            dict(
                target_beta="0.3",
                beta_hat=missing,
                valid="0",
                optimizer_state_complete="True",
                numerical_failure="beta_unresolved",
                symmetric_kl="",
            )
        )
        assert not holding.finite(row["beta_hat"])
        assert row["symmetric_kl"] is None and row["optimizer_state_complete"] is True
        assert holding.observation_state(row, row["target_beta"], cfg) == "unresolved"
    assert full_reader._typed(
        dict(flag="False", empty="", null="null", finite="0.25", label="unresolved")
    ) == dict(flag=False, empty=None, null=None, finite=0.25, label="unresolved")


def test_dataset_mismatch_refused_before_analysis_log(tmp_path):
    (tmp_path / "resolved_config.json").write_text(json.dumps({"dataset": "synthetic"}))
    with pytest.raises(SystemExit):
        decoupling_reader.main([str(tmp_path), "--dataset", "electricity"])
    assert not (tmp_path / "analysis_review.log").exists()


def test_full_report_reads_archived_protocol_and_keeps_failed_denominators(tmp_path, monkeypatch):
    cfg = configuration("full")
    identity = dict(prepared_sha256="fixture", manifest_sha256="fixture")
    overrides = dict(
        seed=42,
        replicas=32,
        hidden_size=64,
        batch_size=4,
        train_steps=2048,
        measurement_steps=8,
        measurement_snapshots=4,
        probe_batch_size=4,
        probe_scored_steps=128,
        rayleigh_samples=64,
        bootstrap=3000,
        control_values=[0.003, 0.009, 0.027, 0.081],
        amplitudes=[0.04, 0.08],
        response_times=[200, 800, 2400],
        primary_response_time=800,
        forecast_score_batches=128,
    )
    cfg.update(
        overrides,
        dataset="electricity",
        data_identity=identity,
        dataset_contract="electricity_single_head_decoupling_validation_v1",
        execution_role="full_validation",
        trained_forecast_horizons_hours=[6],
        final_test_partition_used=True,
        decoupling_score_split="test",
        used_data_partitions=["train", "probe", "test"],
        electricity_protocol_snapshot="electricity_full_protocol.json",
        budget=dict(maximum_optimizer_updates=2107392),
        probe_window=dict(split="probe"),
        forecast_context_hours=168,
        task_score_role="6-hour forecast",
    )
    protocol = tmp_path / "declaration.json"
    protocol.write_text(
        json.dumps(
            dict(
                schema_version=1,
                status="declared_full_validation",
                experiment="exp1_decoupling",
                dataset="electricity",
                profile="full",
                workflow_contract=cfg["dataset_contract"],
                training_partition="train",
                spectral_partition="probe",
                forecast_score_partition="test",
                no_outcome_adaptation=True,
                no_automatic_retries=True,
                overrides=overrides,
                data_identity=identity,
                maximum_optimizer_updates=cfg["budget"]["maximum_optimizer_updates"],
            )
        )
    )
    cfg["electricity_protocol_sha256"] = hashlib.sha256(protocol.read_bytes()).hexdigest()
    out = tmp_path / "archive"
    out.mkdir()
    # Deliberately missing outcomes are a reader fixture, not a simulated scientific result.
    failures = []
    networks = []
    for index, control in enumerate(cfg["control_values"]):
        for replica in range(cfg["replicas"]):
            identity = dict(
                control_index=index, control=control, replica=replica, seed=replica_seed(cfg, replica)
            )
            failures.append(dict(identity, details={"stage": "reader fixture"}))
            networks.append(dict(identity, status="numerical_failure"))
    metadata = dict(
        status="complete",
        device="fixture",
        dataset="electricity",
        data_identity=cfg["data_identity"],
        dataset_contract=cfg["dataset_contract"],
        execution_role="full_validation",
        final_test_partition_planned=True,
        final_test_partition_used=False,
        integrity_contract="sealed_source_configuration_protocol_and_tables_v1",
        electricity_protocol_sha256=cfg["electricity_protocol_sha256"],
    )
    for name, value in [
        ("resolved_config.json", cfg),
        ("planning.json", plan(cfg)),
        ("run_metadata.json", metadata),
        ("failures.json", dict(failures=failures, networks=networks)),
    ]:
        (out / name).write_text(json.dumps(value))
    (out / "windows.csv").write_text("control_index,replica,elapsed_updates,branch\n")
    (out / cfg["electricity_protocol_snapshot"]).write_bytes(protocol.read_bytes())
    metadata["artifact_sha256"] = {
        name: hashlib.sha256((out / name).read_bytes()).hexdigest()
        for name in (
            "resolved_config.json",
            "planning.json",
            "electricity_full_protocol.json",
            "windows.csv",
            "failures.json",
        )
    }
    metadata["resolved_config_sha256"] = metadata["artifact_sha256"]["resolved_config.json"]
    metadata["planning_sha256"] = metadata["artifact_sha256"]["planning.json"]
    (out / "run_metadata.json").write_text(json.dumps(metadata))
    monkeypatch.setattr(decoupling_reader, "render", lambda *a: None)
    import rstlib.analysis.rnn_decoupling_review as review

    monkeypatch.setattr(review, "write_review", lambda *a, **kw: None)
    summary = decoupling_reader.analyze(out, dataset="electricity")
    assert summary["n_planned_networks"] == 128 and summary["n_failures"] == 128
    assert not summary["final_test_partition_used"] and summary["final_test_partition_planned"]
    assert not summary["primary_contrasts_supported"]
    assert summary["input_sha256"]["electricity_full_protocol.json"] == cfg["electricity_protocol_sha256"]
    report = (out / "report.md").read_text()
    assert "forecast scoring uses the final test partition" in report
    assert "final test partition is untouched" not in report
    (out / cfg["electricity_protocol_snapshot"]).write_text("{}")
    with pytest.raises(ValueError, match="artifact identity"):
        decoupling_reader.analyze(out, dataset="electricity")
