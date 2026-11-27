"""Electricity orchestration and leakage checks; fixtures are not dataset evidence."""
import copy
import json
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pytest

from rstlib.core.real_data import PREPARATION_VERSION, SPLITS, load_dataset, real_batch, sha256
from rstlib.core import rnn_holding as holding
from rstlib.profiles import apply_dataset, load_profile
from rstlib.experiments import rnn_command as shared
from rstlib.experiments import rnn_response as primitives
from rstlib.experiments import rnn_response_electricity as campaign
from rstlib.analysis import plot_rnn_response_electricity as analysis


@pytest.fixture
def config(tmp_path):
    path=tmp_path/"fixture.npz"
    rng=np.random.default_rng(77)
    values=(np.sin(np.arange(16000)[:,None]/12)+rng.normal(0,.2,(16000,2))).astype("float32")
    np.savez_compressed(path,values=values,valid=np.ones_like(values,dtype=bool),timestamps=np.arange(len(values))*60)
    path.with_suffix(".json").write_text(json.dumps(dict(dataset="electricity",splits=SPLITS,
        preparation_version=PREPARATION_VERSION,prepared_sha256=sha256(path),
        source="generated fixture, not observational evidence")))
    cfg=load_profile("smoke")
    apply_dataset(cfg,"rnn_arm","electricity")
    cfg["rnn_arm"].update(data_path=str(path),device="cpu",hidden_size=16,
        minimum_active_units=8,minimum_tail_units=8,batch_size=2,train_steps=2,frozen_settle_steps=2,
        measurement_steps=4,measurement_snapshots=4,probe_batch_size=2,probe_scored_steps=8,
        evaluation_batches=1,rayleigh_samples=8,bootstrap=20,tail_bootstrap=20,
        response_times=[4,8,12,16],command_block_steps=4,blocks_per_phase=2,command_hold_blocks=1,
        prediction_margin_blocks=1)
    yield cfg
    load_dataset.cache_clear()


def test_config_declares_real_task_and_counts_every_possible_command(config):
    cfg=campaign.resolved_config(config)
    assert cfg["adaptive_readouts"] is True
    assert cfg["forecast_horizons"]==[6,24]
    assert cfg["task_design"]["burnin_input_steps"]==167
    assert cfg["used_data_partitions"]==["train","probe","development"]
    assert cfg["real_evaluation_split"]=="development"
    assert cfg["response_requirements"]==[]
    assert not cfg["synthetic_memory_probes"]
    assert cfg["budget"]["by_stage"]["commands"]==6*3*3*4
    assert cfg["data_identity"]["prepared_manifest_sha256"]==sha256(Path(cfg["data_path"]).with_suffix(".json"))
    small=copy.deepcopy(config);small["rnn_arm"]["electricity_preflight"]=True
    probe=campaign.resolved_config(small)
    assert probe["run_role"]=="electricity_preflight"
    assert probe["hidden_size"]==cfg["hidden_size"]
    assert probe["batch_size"]==cfg["batch_size"]
    assert probe["budget"]["maximum_optimizer_updates"]==1068


@pytest.mark.parametrize("change",[
    {"dataset":"synthetic"},{"forecast_horizons":[6,12]},{"forecast_context_hours":24},
    {"real_train_split":"test"},{"real_score_split":"test"},{"real_probe_split":"test"},
    {"response_times":[1,2,3,4]},{"electricity_preflight":"yes"},
])
def test_wrong_tasks_partitions_and_clocks_fail_before_training(config,change):
    config["rnn_arm"].update(change)
    with pytest.raises(ValueError):
        campaign.resolved_config(config)


def test_full_not_enabled_and_manifest_changes_cannot_hide_in_cache(config):
    full=copy.deepcopy(config);full["profile"]["name"]="full"
    with pytest.raises(ValueError,match="smoke only"):
        campaign.resolved_config(full)
    campaign.resolved_config(config)
    path=Path(config["rnn_arm"]["data_path"]).with_suffix(".json")
    manifest=json.loads(path.read_text());manifest["splits"]["train"]=[0,.9]
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError,match="chronological partitions"):
        campaign.resolved_config(config)


def test_irregular_hourly_data_rejected(config):
    path=Path(config["rnn_arm"]["data_path"])
    with np.load(path) as archive:
        arrays={key:archive[key] for key in archive}
    arrays["timestamps"][4]+=1
    np.savez_compressed(path,**arrays)
    manifest=json.loads(path.with_suffix(".json").read_text());manifest["prepared_sha256"]=sha256(path)
    path.with_suffix(".json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError,match="chronological timestamps"):
        campaign.resolved_config(config)


def test_real_training_both_heads_and_paired_clone_scoring_never_use_final_test(config):
    import torch
    torch.set_num_threads(1)
    cfg=campaign.resolved_config(config)
    state=shared.new_state(cfg,"cpu",.009,holding.campaign_seeds(cfg,"fit")[0])
    heads={key:value.detach().clone() for key,value in state["model"].state_dict().items() if "readout" in key}
    with patch.object(shared,"real_batch",wraps=real_batch) as batches:
        shared.train(state,2,cfg,shared.Budget(cfg))
        shared.snapshot(state,cfg)
        twin=shared.clone_state(state,cfg)
        scores,raw=shared.score(state,cfg,123)
        _,paired=shared.score(twin,cfg,123)
    assert np.isfinite(scores).all()
    np.testing.assert_array_equal(raw,paired)
    assert raw.shape==(2,cfg["batch_size"]*cfg["evaluation_batches"],2)
    assert {call.kwargs["split"] for call in batches.call_args_list}=={"train","probe","development"}
    assert all(not torch.equal(value,state["model"].state_dict()[key]) for key,value in heads.items())
    assert all(call.kwargs.get("cutoff") is None for call in batches.call_args_list)


def test_controller_branches_share_forecast_targets_and_own_optimizer_states(config,tmp_path):
    import torch
    torch.set_num_threads(1)
    cfg={**campaign.resolved_config(config),"command_budget":"primary"}
    seed=holding.campaign_seeds(cfg,"validation")[0]
    state=shared.new_state(cfg,"cpu",.009,seed)
    budget=shared.Budget(cfg);shared.train(state,2,cfg,budget)
    # A declared test fixture supplies the command origin; no selection result is fabricated in a run.
    base=dict(beta_hat=.3,valid=True,seed=seed,task_score=.7,reach_task_score=.6)
    model=dict(usable=False,times=cfg["response_times"],gains=None,drifts=None)
    with patch.object(shared,"real_batch",wraps=real_batch) as batches:
        trials,timeline=primitives.commands(state,base,"fisher",model,cfg,budget,tmp_path/"commands")
    assert len(trials)==2 and len(timeline)==2*(cfg["blocks_per_phase"]+cfg["command_hold_blocks"])
    assert state["step"]==2
    with np.load(tmp_path/f"commands/seed{seed}_fisher_off_tasks.npz") as off, np.load(tmp_path/f"commands/seed{seed}_fisher_on_tasks.npz") as on:
        np.testing.assert_array_equal(off["targets"],on["targets"])
    assert {call.kwargs["split"] for call in batches.call_args_list}=={"train","probe","development"}


def unresolved_origin(cfg,device,eta,seed,budget,prefix):
    return {},dict(valid=0,beta_hat=.3,task_score=.7,reach_task_score=.6,seed=seed,fitted_fisher_information=2.)


def unresolved_responses(initial,base,index,cfg,budget,out,phase,*,progress):
    responses,sham=progress
    responses.extend(dict(control_index=index,seed=base["seed"],phase=phase,direction=d,elapsed_updates=t,
                          valid=0,beta_hat=.3,origin_beta=.3,amplitude=cfg["probe_log_step"])
                     for d in (0,-1,1) for t in cfg["response_times"])


def test_missing_nominations_remain_unknown_and_no_synthetic_probe_runs(config,tmp_path,monkeypatch):
    monkeypatch.setattr(primitives,"origin",unresolved_origin)
    monkeypatch.setattr(primitives,"response_paths",unresolved_responses)
    monkeypatch.setattr(primitives,"reach_scan",Mock(side_effect=AssertionError("synthetic reach is absent")))
    monkeypatch.setattr(primitives,"kernel_scan",Mock(side_effect=AssertionError("synthetic kernel is absent")))
    out=tmp_path/"run"
    summary=campaign.run(config,out)
    assert summary["status"]=="complete" and summary["n_trials"]==0
    assert summary["n_planned_networks"]==20
    assert not (out/"reach_curves.csv").exists()
    paths=analysis.plot(out,dpi=80)
    assert all(path.is_file() for path in paths)
    report=json.loads((out/"electricity_analysis_summary.json").read_text())
    assert report["nomination_available"] is False
    assert all(row["n_unknown"]==3 for row in report["primary_arms"])
    assert report["final_calendar_test_used"] is False
    before=(out/"resolved_config.json").read_bytes()
    with pytest.raises(ValueError,match="empty output"):
        campaign.run(config,out)
    assert (out/"resolved_config.json").read_bytes()==before
    with (out/"trials.csv").open("a") as stream:
        stream.write("corruption\n")
    with pytest.raises(ValueError,match="checksum"):
        analysis.plot(out,dpi=80)


def test_fit_numerical_failure_preserves_unstarted_denominators(config,tmp_path,monkeypatch):
    error=shared.TrainingNumericsError(dict(stage="test fixture",seed=1,completed_updates=0,control_value=.003))
    monkeypatch.setattr(primitives,"origin",Mock(side_effect=error))
    out=tmp_path/"failed"
    summary=campaign.run(config,out)
    assert summary["status"]=="fit_incomplete" and summary["n_numerical_failures"]==1
    _,_,manifest,frozen,_=analysis.read_archive(out)
    assert len(manifest["networks"])==20 and frozen is None
    assert sum(row["status"]=="not_started" for row in manifest["networks"])==19


def test_analysis_pairs_secondary_with_existing_primary_off_and_preserves_missing(config):
    cfg=campaign.resolved_config(config)
    seed=holding.campaign_seeds(cfg,"validation")[0]
    trials=[dict(strategy="fisher",seed=seed,controller_mode="off",command_budget="primary",joint_success=False),
            dict(strategy="fisher",seed=seed,controller_mode="on",command_budget="secondary",joint_success=True)]
    arms,paired=analysis.summarize_trials(trials,cfg,secondary_planned=True)
    pair=next(r for r in paired if r["strategy"]=="fisher" and r["seed"]==seed and r["command_budget"]=="secondary")
    assert pair["on_minus_off"]==1
    arm=next(r for r in arms if r["strategy"]=="fisher" and r["command_budget"]=="secondary" and r["endpoint"]=="joint_success")
    assert arm["n_planned"]==3 and arm["n_unknown"]==2
    with pytest.raises(ValueError,match="duplicate"):
        analysis.summarize_trials(trials+trials,cfg,secondary_planned=True)


def test_renamed_synthetic_archive_is_not_electricity_evidence(tmp_path):
    for name in ("resolved_config.json","summary.json","network_manifest.json"):
        (tmp_path/name).write_text(json.dumps(dict(dataset="synthetic",workflow_contract="synthetic")))
    with pytest.raises(ValueError,match="renamed synthetic"):
        analysis.plot(tmp_path,tmp_path/"analysis")
    assert not (tmp_path/"analysis").exists()
