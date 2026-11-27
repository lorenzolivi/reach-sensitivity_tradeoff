"""The calibrated console launcher preserves protocol identity and isolation."""
import hashlib
import json
import subprocess

import pytest

from diagnostics import electricity_calibrated_smoke as launcher
from rstlib.experiments import rnn_response_electricity as electricity
from rstlib.profiles import apply_dataset,apply_override,load_profile
from test_electricity_response import config


@pytest.fixture
def protocol(tmp_path, config):
    cfg=electricity.resolved_config(config)
    value=dict(schema_version=1,dataset="electricity",profile="smoke",status="development_smoke_ready",
        data_identity={key:cfg["data_identity"][key] for key in ("prepared_sha256","prepared_manifest_sha256")},
        overrides=dict(seed=90305001,train_steps=2016,frozen_settle_steps=32,evaluation_batches=128,
            control_values=[.003,.009,.027,.081],fisher_information_cap=4.951380842873927,
            response_times=[32,64,128,256,512],command_block_steps=64,blocks_per_phase=8,
            command_hold_blocks=3,energy_budget=.0704))
    path=tmp_path/"declared protocol.json"
    path.write_text(json.dumps(value,indent=2)+"\n")
    return path


def test_dry_run_has_no_output_or_subprocess(config,protocol,tmp_path,monkeypatch,capsys):
    output=tmp_path/"new session"
    def fail(*args): raise AssertionError("dry run launched a process")
    monkeypatch.setattr(launcher,"launch_command",fail)
    launcher.main(["--protocol",str(protocol),"--data-path",config["rnn_arm"]["data_path"],
                   "--output-root",str(output),"--dry-run"])
    assert not output.exists()
    assert "no directories created" in capsys.readouterr().out


def test_dispatch_config_matches_resolved_plan_and_cleans_inherited_flags(config,protocol,tmp_path,monkeypatch):
    output=tmp_path/"new session"
    cfg,raw,digest,commands=launcher.prepare(protocol,config["rnn_arm"]["data_path"],output)
    replay=load_profile("smoke");apply_dataset(replay,"rnn_arm","electricity")
    command=commands[0]
    for i,arg in enumerate(command):
        if arg=="--set": apply_override(replay,command[i+1])
    assert electricity.resolved_config(replay)==cfg
    assert cfg["budget"]["maximum_optimizer_updates"]==78528
    calls=[]
    monkeypatch.setenv("X_NAV_STAGE","validation")
    monkeypatch.setenv("X_RNN_SET","rnn_arm.dataset=synthetic")
    monkeypatch.setenv("DPI","80")
    monkeypatch.setattr(launcher,"launch_command",lambda command,env,log:calls.append((command,env)))
    launcher.main(["--protocol",str(protocol),"--data-path",config["rnn_arm"]["data_path"],"--output-root",str(output)])
    assert len(calls)==2
    assert calls[1][0][-2:]==["exp1","smoke"]
    assert all(env["X_DATASET"]=="electricity" and env["DPI"]=="600" for _,env in calls)
    assert all("X_NAV_STAGE" not in env and "X_RNN_SET" not in env for _,env in calls)
    archive=output/launcher.EXPERIMENT_DIRECTORY
    assert (archive/"electricity_calibrated_smoke.json").read_bytes()==raw
    assert cfg["electricity_protocol_path"]==str(archive/"electricity_calibrated_smoke.json")
    assert hashlib.sha256(raw).hexdigest()==digest
    with pytest.raises(FileExistsError): launcher.prepare(protocol,config["rnn_arm"]["data_path"],output)


@pytest.mark.parametrize("field,value",[("profile","full"),("dataset","synthetic"),("status","draft")])
def test_non_smoke_or_unready_protocol_rejected(config,protocol,tmp_path,field,value):
    declared=json.loads(protocol.read_text());declared[field]=value
    protocol.write_text(json.dumps(declared))
    with pytest.raises(ValueError,match="protocol must declare"):
        launcher.prepare(protocol,config["rnn_arm"]["data_path"],tmp_path/"not created")


def test_failed_simulation_stops_before_plotting(config,protocol,tmp_path,monkeypatch):
    output=tmp_path/"failed"
    calls=[]
    def fail(command,env,log):
        calls.append(command)
        raise subprocess.CalledProcessError(1,command)
    monkeypatch.setattr(launcher,"launch_command",fail)
    with pytest.raises(subprocess.CalledProcessError):
        launcher.main(["--protocol",str(protocol),"--data-path",config["rnn_arm"]["data_path"],"--output-root",str(output)])
    assert len(calls)==1
    assert "[failed]" in (output/launcher.EXPERIMENT_DIRECTORY/"launch.log").read_text()


def test_existing_results_parent_is_allowed_but_existing_archive_is_not(config,protocol,tmp_path,monkeypatch):
    output=tmp_path/"results"
    output.mkdir()
    (output/"another_experiment").mkdir()
    monkeypatch.setattr(launcher,"launch_command",lambda *args: None)
    launcher.main(["--protocol",str(protocol),"--data-path",config["rnn_arm"]["data_path"],
                   "--output-root",str(output)])
    assert sorted(p.name for p in output.iterdir())==["another_experiment",launcher.EXPERIMENT_DIRECTORY]
    with pytest.raises(FileExistsError,match="existing experiment"):
        launcher.prepare(protocol,config["rnn_arm"]["data_path"],output)


@pytest.mark.parametrize("fail",[False,True])
def test_shell_plot_log_is_collected_even_when_plotting_fails(config,protocol,tmp_path,monkeypatch,fail):
    output=tmp_path/"results"
    original=launcher.prepare
    def prepare(*args):
        cfg,raw,digest,_=original(*args)
        # Real shell processes exercise logging and the failure cleanup without training.
        commands=[["bash","-c","printf 'simulation complete\\n'"],
                  ["bash","-c",'printf "plot progress\\n" > "$RESULTS_DIR/plot_exp2_acquisition_maintenance_electricity_smoke.log"; exit '+("7" if fail else "0")]]
        return cfg,raw,digest,commands
    monkeypatch.setattr(launcher,"prepare",prepare)
    args=["--protocol",str(protocol),"--data-path",config["rnn_arm"]["data_path"],"--output-root",str(output)]
    if fail:
        with pytest.raises(subprocess.CalledProcessError): launcher.main(args)
    else: launcher.main(args)
    archive=output/launcher.EXPERIMENT_DIRECTORY
    assert (archive/"plot.log").read_text()=="plot progress\n"
    assert not list(output.glob("*.log"))
    assert ("[failed]" in (archive/"launch.log").read_text())==fail
    assert output not in launcher.Path(launcher.environment(output)["MPLCONFIGDIR"]).parents


@pytest.mark.parametrize("symlink",[False,True])
def test_existing_plot_log_is_never_appended_or_removed(config,protocol,tmp_path,symlink):
    output=tmp_path/"results";output.mkdir()
    log=output/f"plot_{launcher.EXPERIMENT_DIRECTORY}.log"
    if symlink: log.symlink_to(output/"missing-log")
    else: log.write_text("historical plot log\n")
    with pytest.raises(FileExistsError,match="existing experiment plot log"):
        launcher.prepare(protocol,config["rnn_arm"]["data_path"],output)
    assert not (output/launcher.EXPERIMENT_DIRECTORY).exists()
    if not symlink: assert log.read_text()=="historical plot log\n"


def test_calibrated_data_and_schedule_identity_cannot_be_silently_replaced(config,protocol,tmp_path):
    declared=json.loads(protocol.read_text())
    changed={**declared,"data_identity":{**declared["data_identity"],"prepared_sha256":"different"}}
    protocol.write_text(json.dumps(changed))
    with pytest.raises(ValueError,match="prepared data differ"):
        launcher.prepare(protocol,config["rnn_arm"]["data_path"],tmp_path/"new run")
    declared["acquisition_deadline_updates"]=32
    protocol.write_text(json.dumps(declared))
    with pytest.raises(ValueError,match="metadata acquisition_deadline_updates"):
        launcher.prepare(protocol,config["rnn_arm"]["data_path"],tmp_path/"new run")
    assert not (tmp_path/"new run").exists()
