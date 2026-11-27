"""The declared full electricity replication keeps test scoring and training separate."""
import json
import hashlib
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from diagnostics import rnn_decoupling as diagnostic
from rstlib.analysis import plot_rnn_decoupling as analysis
from rstlib.core import real_data
from rstlib.core.decoupling_inference import plan, replica_seed
from tests.test_rnn_decoupling_electricity import dataset


@pytest.fixture
def protocol(dataset, tmp_path):
    value=json.loads(diagnostic.ELECTRICITY_FULL_PROTOCOL.read_text())
    value['data_identity']={'prepared_sha256':real_data.sha256(dataset),
                            'manifest_sha256':real_data.sha256(dataset.with_suffix('.json'))}
    path=tmp_path/'full protocol.json'
    path.write_text(json.dumps(value,indent=2)+'\n')
    return path


def configured(dataset,protocol):
    return diagnostic.configuration('full','cpu',dataset='electricity',data_path=dataset,protocol_path=protocol)


def test_full_fixed_design_and_dry_plan_never_allocate_networks(dataset,protocol,tmp_path,capsys):
    cfg=configured(dataset,protocol)
    assert (cfg['hidden_size'],cfg['replicas'],cfg['train_steps'])==(64,32,2048)
    assert cfg['budget']['maximum_optimizer_updates']==2107392
    assert cfg['task_design']['forecast_examples_per_score']==512
    assert cfg['decoupling_score_split']=='test' and cfg['real_train_split']=='train'
    assert cfg['real_probe_split']=='probe' and cfg['real_score_split']=='development'
    assert cfg['final_test_partition_used']
    assert len({replica_seed(cfg,i) for i in range(32)})==32
    with patch.object(diagnostic,'run',side_effect=AssertionError('no execution in plan')):
        diagnostic.main(['--dataset','electricity','--profile','full','--protocol',str(protocol),
            '--data-path',str(dataset),'--device','cpu','--plan-only','--output-dir',str(tmp_path/'unused')])
    report=json.loads(capsys.readouterr().out)
    assert report['planned_seeds']==32 and not (tmp_path/'unused').exists()


def test_full_rejects_changed_dataset_configuration_seed_and_schedule_before_outputs(dataset,protocol,tmp_path):
    cfg=configured(dataset,protocol)
    cfg['train_steps']+=1
    with pytest.raises(ValueError,match='changed after protocol'):
        diagnostic.run(cfg,tmp_path/'not_created')
    assert not (tmp_path/'not_created').exists()
    with pytest.raises(ValueError,match='seed must be declared'):
        diagnostic.configuration('full','cpu',123,dataset='electricity',data_path=dataset,protocol_path=protocol)
    value=json.loads(protocol.read_text());value['overrides']['seed']=diagnostic.ELECTRICITY_SEED
    protocol.write_text(json.dumps(value))
    with pytest.raises(ValueError,match='overlaps'):
        configured(dataset,protocol)
    value['overrides']['seed']=363609250;value['overrides']['primary_response_time']=2400
    protocol.write_text(json.dumps(value))
    with pytest.raises(ValueError,match='reviewed fixed design'):
        configured(dataset,protocol)
    value['overrides']['primary_response_time']=800;value['data_identity']['prepared_sha256']='different'
    protocol.write_text(json.dumps(value))
    with pytest.raises(ValueError,match='data differ'):
        configured(dataset,protocol)


def test_final_test_scores_are_paired_and_do_not_train_or_fit_test_statistics(dataset,protocol,monkeypatch):
    import torch
    torch.set_num_threads(1)
    cfg=configured(dataset,protocol)
    seen=[]
    def track(*args,**kwargs):
        x,y,meta=real_data.real_batch(*args,**kwargs,return_metadata=True)
        seen.append((kwargs['split'],x.copy(),y.copy(),meta))
        lo,hi=real_data.split_bounds(cfg,kwargs['split'])
        assert (meta['origins']>=lo).all() and (meta['target_rows']<hi).all()
        return x,y
    monkeypatch.setattr(diagnostic.shared,'real_batch',track)
    state=diagnostic.shared.new_state(cfg,'cpu',.009,cfg['seed'])
    diagnostic.shared.train(state,1,cfg,diagnostic.shared.Budget(cfg))
    assert {x[0] for x in seen}=={'train'}
    diagnostic.shared.snapshot(state,cfg)
    assert seen[-1][0]=='probe'
    frozen={k:v.detach().clone() for k,v in state['model'].state_dict().items()}
    # Avoid optimizer/spectral work in this scoring-specific check.
    row=dict(numerical_resolved=False,optimizer_state_complete=True,numerical_failure='beta_unresolved')
    arrays=dict(tau_all=np.tile([20.,40.,80.,160.],(4,1)),mask_active=np.ones(4,dtype=bool))
    scoring={**cfg,'decoupling_population':'gradient_median_subset'}
    with patch.object(diagnostic.shared,'measure',side_effect=lambda *args:(dict(row),arrays)):
        first=diagnostic.measure(state,scoring,None,Path('unused'))
        first_windows=seen[-128:]
        second=diagnostic.measure(state,scoring,None,Path('unused'))
    assert first['forecast_score_windows']==512 and first['forecast_score_split']=='test'
    assert first['task_score']==second['task_score']
    assert all(s[0]=='test' for s in seen[-256:])
    for a,b in zip(first_windows,seen[-128:]):
        np.testing.assert_array_equal(a[1],b[1]);np.testing.assert_array_equal(a[2],b[2])
    assert all(torch.equal(v,state['model'].state_dict()[k]) for k,v in frozen.items())
    assert all(not p.requires_grad for p in state['model'].long_readout.parameters())


def test_full_report_reads_archived_protocol_and_keeps_failed_denominators(dataset,protocol,tmp_path,monkeypatch):
    cfg=configured(dataset,protocol)
    out=tmp_path/'archive';out.mkdir()
    # Deliberately missing outcomes are a reader fixture, not a simulated scientific result.
    failures=[];networks=[]
    for index,control in enumerate(cfg['control_values']):
        for replica in range(cfg['replicas']):
            identity=dict(control_index=index,control=control,replica=replica,seed=replica_seed(cfg,replica))
            failures.append(dict(identity,details={'stage':'reader fixture'}))
            networks.append(dict(identity,status='numerical_failure'))
    metadata=dict(status='complete',device='fixture',dataset='electricity',data_identity=cfg['data_identity'],
        dataset_contract=cfg['dataset_contract'],execution_role='full_validation',
        final_test_partition_planned=True,final_test_partition_used=False,
        integrity_contract='sealed_source_configuration_protocol_and_tables_v1',
        electricity_protocol_sha256=cfg['electricity_protocol_sha256'])
    for name,value in [('resolved_config.json',cfg),('planning.json',plan(cfg)),
                       ('run_metadata.json',metadata),('failures.json',dict(failures=failures,networks=networks))]:
        (out/name).write_text(json.dumps(value))
    (out/'windows.csv').write_text('control_index,replica,elapsed_updates,branch\n')
    (out/cfg['electricity_protocol_snapshot']).write_bytes(protocol.read_bytes())
    metadata['artifact_sha256']={name:hashlib.sha256((out/name).read_bytes()).hexdigest()
        for name in ('resolved_config.json','planning.json','electricity_full_protocol.json','windows.csv','failures.json')}
    metadata['resolved_config_sha256']=metadata['artifact_sha256']['resolved_config.json']
    metadata['planning_sha256']=metadata['artifact_sha256']['planning.json']
    (out/'run_metadata.json').write_text(json.dumps(metadata))
    monkeypatch.setattr(analysis,'render',lambda *a:None)
    import rstlib.analysis.rnn_decoupling_review as review
    monkeypatch.setattr(review,'write_review',lambda *a,**kw:None)
    summary=analysis.analyze(out,dataset='electricity')
    assert summary['n_planned_networks']==128 and summary['n_failures']==128
    assert not summary['final_test_partition_used'] and summary['final_test_partition_planned']
    assert not summary['primary_contrasts_supported']
    assert summary['input_sha256']['electricity_full_protocol.json']==cfg['electricity_protocol_sha256']
    report=(out/'report.md').read_text()
    assert 'forecast scoring uses the final test partition' in report
    assert 'final test partition is untouched' not in report
    (out/cfg['electricity_protocol_snapshot']).write_text('{}')
    with pytest.raises(ValueError,match='artifact identity'):
        analysis.analyze(out,dataset='electricity')


def test_declaration_is_saved_before_any_network_and_partial_outputs_are_protected(dataset,protocol,tmp_path,monkeypatch):
    cfg=configured(dataset,protocol)
    out=tmp_path/'run'
    def stop(*args,**kwargs):
        assert (out/'electricity_full_protocol.json').read_bytes()==protocol.read_bytes()
        assert (out/'resolved_config.json').is_file() and (out/'planning.json').is_file()
        assert json.loads((out/'run_metadata.json').read_text())['electricity_protocol_sha256']==cfg['electricity_protocol_sha256']
        raise RuntimeError('fixture stops before allocation')
    monkeypatch.setattr(diagnostic.shared,'new_state',stop)
    with pytest.raises(RuntimeError,match='before allocation'):
        diagnostic.run(cfg,out)
    assert json.loads((out/'run_metadata.json').read_text())['status']=='failed'
    assert not json.loads((out/'run_metadata.json').read_text())['final_test_partition_used']
    with pytest.raises(FileExistsError,match='already initialized'):
        diagnostic.run(cfg,out)
    other=tmp_path/'other';other.mkdir();(other/'important.txt').write_text('preserve')
    with pytest.raises(FileExistsError,match='empty output'):
        diagnostic.run(cfg,other)
    assert sorted(p.name for p in other.iterdir())==['important.txt']


@pytest.mark.parametrize('changed_input',['sources','configuration','configuration_file','protocol_snapshot'])
def test_full_persist_refuses_changed_runtime_inputs_before_rewriting_tables(dataset,protocol,tmp_path,monkeypatch,changed_input):
    cfg=configured(dataset,protocol);out=tmp_path/'run'
    original_sources=diagnostic.source_hashes
    changed=False
    def sources(dataset='synthetic'):
        value=original_sources(dataset)
        if changed and changed_input=='sources':
            value[next(iter(value))]='changed'
        return value
    monkeypatch.setattr(diagnostic,'source_hashes',sources)
    first_tables={}
    def stop(*args,**kwargs):
        nonlocal changed
        first_tables.update({name:(out/name).read_bytes() for name in ('windows.csv','failures.json')})
        changed=True
        if changed_input=='configuration': cfg['train_steps']+=1
        if changed_input=='configuration_file': (out/'resolved_config.json').write_text('{}')
        if changed_input=='protocol_snapshot': (out/'electricity_full_protocol.json').write_text('{}')
        raise RuntimeError('fixture ends before network allocation')
    monkeypatch.setattr(diagnostic.shared,'new_state',stop)
    with pytest.raises(ValueError,match='seal changed'):
        diagnostic.run(cfg,out)
    metadata=json.loads((out/'run_metadata.json').read_text())
    assert metadata['status']=='failed' and metadata['integrity_failure']
    assert not metadata['final_test_partition_used']
    assert all((out/name).read_bytes()==value for name,value in first_tables.items())
