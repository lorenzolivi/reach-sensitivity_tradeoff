"""Final-calendar electricity replication: declared design, isolation and inference."""
import copy
import csv
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from rstlib.core.real_data import real_batch, sha256
from rstlib.core import rnn_holding as holding
from rstlib.experiments import rnn_command as shared
from rstlib.experiments import rnn_response as primitives
from rstlib.experiments import rnn_response_electricity_full as full
from rstlib.analysis import plot_rnn_response_electricity_full as analysis
from tests.test_electricity_response import config, unresolved_responses


@pytest.fixture
def declared(config, tmp_path, monkeypatch):
    """A separately declared tiny fixture protocol; never observational evidence."""
    original, _ = full.read_protocol()
    settings = copy.deepcopy(config["rnn_arm"])
    data_path = Path(settings["data_path"])
    for name in full.OPERATIONAL_KEYS:
        settings.pop(name, None)
    settings.update(seed=160305001, network_seed_stride=50000, response_requirements=[])
    original.update(settings=settings,
        data_identity={"prepared_sha256": sha256(data_path),
                       "prepared_manifest_sha256": sha256(data_path.with_suffix(".json"))})
    original["primary_inference"].update(planned_seed_pairs=3, minimum_resolved_pairs=3)
    protocol=tmp_path/"fixture_protocol.json"
    protocol.write_text(json.dumps(original))
    monkeypatch.setattr(full,"DEFAULT_PROTOCOL",protocol)
    return full.default_request(data_path,device="cpu")


def test_declared_full_does_not_inherit_synthetic_width_and_has_disjoint_seeds(config,tmp_path,monkeypatch):
    protocol,_=full.read_protocol()
    data=Path(config["rnn_arm"]["data_path"])
    protocol["data_identity"]={"prepared_sha256":sha256(data),"prepared_manifest_sha256":sha256(data.with_suffix(".json"))}
    path=tmp_path/"protocol.json";path.write_text(json.dumps(protocol))
    monkeypatch.setattr(full,"DEFAULT_PROTOCOL",path)
    request=full.default_request(data,device="cpu")
    cfg=full.resolved_config(request)
    assert (cfg["hidden_size"],cfg["batch_size"])==(64,4)
    assert (cfg["selection_seeds"],cfg["evaluation_seeds"])==(8,32)
    assert cfg["command_hold_blocks"]==12 and cfg["energy_budget"]==.128
    assert cfg["budget"]["maximum_optimizer_updates"]==756224
    assert not set(holding.campaign_seeds(cfg,"fit")) & set(holding.campaign_seeds(cfg,"validation"))
    assert cfg["real_score_split"]=="development"
    assert cfg["real_evaluation_split"]=="test"
    assert cfg["primary_inference"]["minimum_resolved_pairs"]==29


def test_scientific_overrides_and_unrelated_data_rejected(declared):
    changed=copy.deepcopy(declared);changed["rnn_arm"]["train_steps"]+=1
    with pytest.raises(ValueError,match="frozen protocol"):
        full.resolved_config(changed)
    data=Path(declared["rnn_arm"]["data_path"])
    manifest=json.loads(data.with_suffix(".json").read_text())
    manifest["fixture_extra_metadata"]="not calibrated"
    data.with_suffix(".json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError,match="data identity"):
        full.resolved_config(declared)


def test_real_origin_and_command_clones_score_test_only_after_freeze(declared,tmp_path):
    import torch
    torch.set_num_threads(1)
    cfg=full.resolved_config(declared)
    seed=holding.campaign_seeds(cfg,"validation")[0]
    with pytest.raises(ValueError,match="frozen development"):
        full.origin(cfg,"cpu",.009,seed,shared.Budget(cfg),tmp_path/"blocked",phase="validation",frozen_hash=None)
    assert not (tmp_path/"blocked").exists()
    with patch.object(shared,"real_batch",wraps=real_batch) as batches:
        state,base=full.origin(cfg,"cpu",.009,seed,shared.Budget(cfg),tmp_path/"origin",phase="validation",frozen_hash="fixture")
    assert {c.kwargs["split"] for c in batches.call_args_list}=={"train","probe","test"}
    assert base["forecast_score_split"]=="test"
    assert shared.clone_state(state,cfg)["data_score_split"]=="test"
    # A known command fixture tests state propagation, not a fabricated experiment nomination.
    base.update(beta_hat=.3,valid=True,task_score=.7,reach_task_score=.6)
    model=dict(usable=False,times=cfg["response_times"],gains=None,drifts=None)
    with patch.object(shared,"real_batch",wraps=real_batch) as batches:
        trials,timeline=primitives.commands(state,base,"fisher",model,{**cfg,"command_budget":"primary"},shared.Budget(cfg),tmp_path/"commands")
    assert len(trials)==2 and timeline
    assert {c.kwargs["split"] for c in batches.call_args_list}=={"train","probe","test"}


def test_missing_nominations_freeze_then_stop_before_fresh_training_and_test(declared,tmp_path,monkeypatch):
    out=tmp_path/"archive"
    visits=[]
    def origin(cfg,device,eta,seed,budget,prefix,*,phase,frozen_hash,before_test_score):
        visits.append(phase)
        if phase=="validation":
            saved=json.loads((out/"frozen_predictions.json").read_text())
            assert saved["frozen_before_test_access"] and frozen_hash==full.file_hash(out/"frozen_predictions.json")
            before_test_score(seed)
        else:
            assert not (out/"frozen_predictions.json").exists()
        return {},dict(valid=0,beta_hat=.3,task_score=.7,reach_task_score=.6,seed=seed,
            fitted_fisher_information=2.,forecast_score_split="development" if phase=="fit" else "test")
    monkeypatch.setattr(full,"origin",origin)
    monkeypatch.setattr(primitives,"response_paths",unresolved_responses)
    summary=full.run(declared,out)
    assert summary["status"]=="nomination_incomplete" and not summary["final_calendar_test_used"]
    assert visits==["fit"]*8
    cfg,_,manifest,frozen,_=analysis.read_archive(out)
    assert frozen["frozen_before_test_access"]
    assert all(r["status"]=="not_started" for r in manifest["networks"] if r["phase"]=="validation")
    assert json.loads((out/"test_access.json").read_text())["events"]==[]
    paths=analysis.plot(out,dpi=80)
    assert all(p.is_file() for p in paths) and all(p.suffix!=".pdf" for p in paths)
    report=json.loads((out/"electricity_analysis_summary.json").read_text())
    assert report["primary_inference"]["n_planned"]==3
    assert report["primary_inference"]["n_resolved"]==0
    assert not report["primary_inference"]["declared_criterion_met"]
    assert not report["final_calendar_test_used"] and "test" not in report["used_data_partitions"]
    assert "Fresh validation was not run" in (out/"electricity_report.md").read_text()
    with pytest.raises(ValueError,match="empty output"):
        full.run(declared,out)
    with (out/"protocol.json").open("a") as stream: stream.write(" ")
    with pytest.raises(ValueError,match="checksum"):
        analysis.read_archive(out)


def test_final_calendar_access_survives_an_interrupted_origin_save(declared,tmp_path,monkeypatch):
    out=tmp_path/"interrupted"
    original_freeze=full.freeze_predictions
    def nominated_fixture(*args):
        frozen=original_freeze(*args)
        # Explicit mocked nominations only exercise the test-access failure path.
        frozen["selection"].update(fisher={"control_index":0},rsb={"control_index":0})
        return frozen
    def origin(cfg,device,eta,seed,budget,prefix,*,phase,frozen_hash,before_test_score):
        if phase=="validation":
            saved=json.loads((out/"frozen_predictions.json").read_text())
            assert saved["frozen_before_test_access"]
            assert full.file_hash(out/"frozen_predictions.json")==frozen_hash
            before_test_score(seed)
            raise RuntimeError("fixture interruption after test-score access")
        return {},dict(valid=0,beta_hat=.3,task_score=.7,reach_task_score=.6,seed=seed,
                       fitted_fisher_information=2.,forecast_score_split="development")
    monkeypatch.setattr(full,"freeze_predictions",nominated_fixture)
    monkeypatch.setattr(full,"origin",origin)
    monkeypatch.setattr(primitives,"response_paths",unresolved_responses)
    with pytest.raises(RuntimeError,match="fixture interruption"):
        full.run(declared,out)
    _,summary,_,_,tables=analysis.read_archive(out)
    assert summary["status"]=="failed" and summary["final_calendar_test_used"]
    assert tables["validation_origins"]==[]
    assert len(json.loads((out/"test_access.json").read_text())["events"])==1


def test_fit_failure_does_not_touch_final_calendar(declared,tmp_path,monkeypatch):
    def fail(*args,**kwargs):
        assert kwargs["phase"]=="fit"
        raise shared.TrainingNumericsError(dict(stage="fixture",seed=1,completed_updates=0,control_value=.003))
    monkeypatch.setattr(full,"origin",fail)
    out=tmp_path/"failed"
    result=full.run(declared,out)
    assert result["status"]=="fit_incomplete" and not result["final_calendar_test_used"]
    assert not (out/"frozen_predictions.json").exists()
    _,_,manifest,_,_=analysis.read_archive(out)
    assert len(manifest["networks"])==20
    assert sum(r["status"]=="not_started" for r in manifest["networks"])==19


def test_primary_cross_strategy_test_retains_adverse_missing_pairs():
    protocol,_=full.read_protocol()
    cfg={**protocol["settings"],"primary_inference":protocol["primary_inference"]}
    seeds=holding.campaign_seeds(cfg,"validation")
    rows=[dict(seed=seed,strategy=strategy,controller_mode="on",command_budget="primary",joint_success=strategy=="rsb")
          for seed in seeds for strategy in ("rsb","fisher")]
    all_resolved=analysis.primary_inference(rows,cfg)
    assert all_resolved["n_resolved"]==32 and all_resolved["declared_criterion_met"]
    assert all_resolved["difference"]["estimate"]==1.
    partial=analysis.primary_inference(rows[:-8],cfg)
    assert partial["n_planned"]==32 and partial["n_resolved"]==28
    assert not partial["declared_criterion_met"]
    assert partial["rsb_arm"]["unknown"]==4
    assert partial["missing_outcome_sensitivity"]["n_unknown_pairs"]==4
    assert partial["difference"]["n_planned"]==32


def test_nonfinite_csv_measurements_remain_unresolved():
    protocol,_=full.read_protocol()
    cfg={**protocol["settings"],"tau_min":10.,"tau_max":120000.}
    for missing in ("nan","NaN","inf","-inf"):
        row=analysis._typed(dict(target_beta="0.3",beta_hat=missing,valid="0",
            optimizer_state_complete="True",numerical_failure="beta_unresolved",symmetric_kl=""))
        assert not holding.finite(row["beta_hat"])
        assert row["symmetric_kl"] is None and row["optimizer_state_complete"] is True
        assert holding.observation_state(row,row["target_beta"],cfg)=="unresolved"
    assert analysis._typed(dict(flag="False",empty="",null="null",finite="0.25",label="unresolved"))==dict(
        flag=False,empty=None,null=None,finite=.25,label="unresolved")


def test_actual_bounded_campaign_and_endpoint_replay(declared,tmp_path,monkeypatch):
    """Three-control fixture exercises the full runtime; nominations are test doubles."""
    protocol, _=full.read_protocol()
    protocol["settings"]["control_values"]=[.003,.009,.027]
    full.DEFAULT_PROTOCOL.write_text(json.dumps(protocol))
    declared["rnn_arm"]["control_values"]=[.003,.009,.027]
    original_freeze=full.freeze_predictions
    def selected_fixture(*args):
        frozen=original_freeze(*args)
        point=dict(control_index=0,control_value=.003,beta=.3)
        frozen["selection"].update(fisher=dict(point),rsb=dict(point),nomination_available=True)
        return frozen
    monkeypatch.setattr(full,"freeze_predictions",selected_fixture)
    out=tmp_path/"bounded_campaign"
    summary=full.run(declared,out)
    assert summary["status"]=="complete" and summary["n_trials"]==12
    cfg,_,manifest,_,tables=analysis.read_archive(out)
    assert len(manifest["networks"])==15 and tables["timeline"]
    assert {row["forecast_score_split"] for row in tables["timeline"]}=={"test"}
    # Even a coherently rehashed derived table must agree with the raw timeline.
    path=out/"trials.csv"
    original_trials=path.read_bytes()
    with path.open() as stream: rows=list(csv.DictReader(stream))
    rows[0]["joint_success"]="False" if rows[0]["joint_success"]=="True" else "True"
    with path.open("w") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    summary["artifact_sha256"]["trials.csv"]=full.file_hash(path)
    (out/"summary.json").write_text(json.dumps(summary))
    with pytest.raises(ValueError,match="endpoint differs"):
        analysis.read_archive(out)
    path.write_bytes(original_trials)
    summary["artifact_sha256"]["trials.csv"]=full.file_hash(path)
    path=out/"timeline.csv"
    original_timeline=path.read_bytes()
    for mutation,message in (("target","target differs"),("loss","loss differs")):
        path.write_bytes(original_timeline)
        with path.open() as stream: rows=list(csv.DictReader(stream))
        first=analysis._typed(rows[0])
        if mutation=="target":
            first["target_beta"]=(first.get("target_beta") or .3)*1.1
            beta=first.get("beta_hat")
            first["symmetric_kl"]=(analysis.truncated_pareto_symmetric_kl(beta,first["target_beta"],cfg["tau_min"],cfg["tau_max"])
                                   if holding.finite(beta) and beta > 0 else None)
        else:
            first["symmetric_kl"]=(first.get("symmetric_kl") or 0.)+.01
        first["observation_status"]=holding.observation_state(first,first["target_beta"],cfg)
        for key in ("target_beta","symmetric_kl","observation_status"):
            rows[0][key]="" if first[key] is None else str(first[key])
        with path.open("w") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        summary["artifact_sha256"]["timeline.csv"]=full.file_hash(path)
        (out/"summary.json").write_text(json.dumps(summary))
        with pytest.raises(ValueError,match=message):
            analysis.read_archive(out)
