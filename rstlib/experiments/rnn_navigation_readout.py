"""Small resumable readout comparison on the completed Exp2 development bank."""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np

from rstlib.core import navigation_storage as storage
from rstlib.core.io_utils import resolve_navigation_run
from rstlib.experiments import rnn_navigation as navigation
from rstlib.experiments.navigation_amendment import verify_parent
from rstlib.experiments.navigation_audit_io import AuditJob
from rstlib.experiments.rnn_navigation_audit import origin_payload, restore_model
from rstlib.experiments.rnn_navigation_measurement_check import completed_result
from rstlib.experiments.navigation_readout_comparison import CONTRACT, run_comparison


def sources():
    root=Path(__file__).resolve().parents[2]
    names=['rnn_navigation_readout.py','navigation_readout_comparison.py','navigation_audit_io.py',
           'rnn_navigation_audit.py','rnn_navigation_measurement_check.py']
    return {**navigation.source_hashes(),**{str(Path(__file__).with_name(n).relative_to(root)):
            storage._sha_file(Path(__file__).with_name(n)) for n in names}}


def settings(profile, cfg):
    if profile not in ('smoke','full'):raise ValueError('profile must be smoke or full')
    if cfg.get('kernel_fit_replicates')!=3:raise ValueError('readout comparison needs the three-fit development recipe')
    smoke=profile=='smoke'
    return dict(seed=911020101,input_dim=cfg['input_dim'],samples_per_fit=cfg['kernel_train_samples'],
        fitting_blocks=3,original_ridge=cfg['kernel_ridge'],
        ridges=[cfg['kernel_ridge']/10,cfg['kernel_ridge'],cfg['kernel_ridge']*10],
        taus=list(cfg['kernel_taus']),threshold=cfg['kernel_threshold'],alpha=.05,
        primary_tau=cfg['kernel_taus'][-2] if smoke else 3000.,
        test_replicates=3 if smoke else 8,test_samples=512 if smoke else 200000,
        warmup_steps=math.ceil(cfg['task_design']['burnin_input_steps']+cfg['kernel_warmup_times']*max(cfg['kernel_taus'])),
        history_steps=cfg['kernel_history_steps'],chunk_steps=128 if smoke else 4096)


def select_records(records):
    kappas=sorted({r['kappa_act'] for r in records});etas=sorted({r['eta_G'] for r in records})
    seeds=sorted({r['seed'] for r in records})
    if len(kappas)<3 or len(etas)<3 or len(seeds)<3:
        raise ValueError('readout comparison requires three controls per axis and at least three development seeds')
    selected_seeds=sorted({seeds[0],seeds[min(5,len(seeds)-2)],seeds[-1]})
    targets=[('broad',kappas[0],etas[-1]),
             ('middle',kappas[len(kappas)//2],min(etas,key=lambda e:(abs(math.log(e/.009)),e))),
             ('narrow',kappas[-1],etas[0])]
    selected=[]
    for role,kappa,eta in targets:
        rows=[dict(r,measurement_role=role) for r in records if r['kappa_act']==kappa and r['eta_G']==eta and r['seed'] in selected_seeds]
        if len(rows)!=3 or {r['seed'] for r in rows}!=set(selected_seeds):
            raise ValueError('missing or duplicate planned readout origin')
        selected.extend(sorted(rows,key=lambda r:r['seed']))
    return selected


def forward_budget(recipe, count):
    streams=3+2*recipe['test_replicates']
    steps=streams*recipe['warmup_steps']+3*recipe['samples_per_fit']+2*recipe['test_replicates']*recipe['test_samples']
    return dict(optimizer_updates=0,per_origin_forward_steps=steps,total_forward_steps=count*steps,
        new_ridge_solves_per_origin=4*len(recipe['ridges']),
        total_fitting_samples_per_recipe=3*recipe['samples_per_fit'],
        evaluation_suites=['comparison','check'])


def reference_weights(source, record, cfg):
    path=source/'measurements'/f"{record['candidate_id']}_s{record['seed']}_kernel.npz"
    with np.load(path,allow_pickle=False) as z:
        weights=z['readout_weights'].astype(float)
        if (str(z['model_sha256'])!=record['origin_model_sha256'] or
            list(z['taus'])!=cfg['kernel_taus'] or int(z['train_samples'])!=cfg['kernel_train_samples'] or
            float(z['ridge'])!=cfg['kernel_ridge'] or int(z['fit_replicates'])!=3 or
            weights.shape!=(3,cfg['hidden_size']+1,len(cfg['kernel_taus'])) or not np.isfinite(weights).all()):
            raise storage.CheckpointIntegrityError('archived readout recipe/model identity differs')
    return weights,storage._sha_file(path)


def run(source, output, profile, *, device='cpu',resume=False,plan_only=False):
    source,output=Path(source).resolve(),Path(output).resolve()
    if source==output or source in output.parents or output in source.parents:
        raise ValueError('readout output must be separate from its parent bank')
    cfg,parent,records,review=verify_parent(source,profile,stages=('development',))
    recipe=settings(profile,cfg['shared']);selected=select_records(records)
    metadata=[{k:r[k] for k in ['candidate_id','seed','kappa_act','eta_G','measurement_role']} for r in selected]
    plan=dict(contract=CONTRACT,profile=profile,source=str(source),output=str(output),
        optimizer_updates=0,planned_origins=len(selected),selected_origins=metadata,recipe=recipe,
        budget=forward_budget(recipe,len(selected)),source_review=review,
        selection_scope='Diagnostic controls and training seeds selected after inspecting development; includes known weak readouts. Not a representative fresh-seed sample.',
        protocol_decision='Compare recipes before any amendment. No automatic estimator, requirements, fiber or validation change.')
    if plan_only:return plan
    torch=navigation.shared._torch();selected_device=navigation.shared._select_device(device)
    if str(selected_device).startswith('mps'):raise ValueError('use CPU or CUDA')
    threads=torch.get_num_threads();flags=torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32
    rng=navigation._rng_state()
    try:
        if str(selected_device)=='cpu':torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
        identity=dict(plan=plan,device=str(selected_device),environment=navigation._runtime_environment(torch,selected_device),
            parent_manifest_sha256=storage._sha_file(source/'network_manifest.json.gz'),sources=sources())
        output.mkdir(parents=True,exist_ok=True)
        with storage.exclusive_lock(output,filename='.readout.lock'):
            path=output/'readout_identity.json.gz'
            if path.exists():
                if not resume:raise ValueError('readout output exists; use --resume')
                if storage.read_json(path)!=identity:raise storage.IdentityMismatch('readout identity changed')
            else:
                if any(p.name not in {'.readout.lock','.readout.lock.owner.json.gz'} for p in output.iterdir()):
                    raise ValueError('readout requires an empty output directory')
                storage.atomic_write_json_gz(path,identity);storage.atomic_write_json_gz(output/'plan.json.gz',plan)
            started=time.monotonic();results=[]
            for position,record in enumerate(selected):
                if sources()!=identity['sources']:raise storage.IdentityMismatch('readout sources changed during execution')
                fields=metadata[position];name=f"{record['candidate_id']}_s{record['seed']}"
                if not record.get('origin_model_sha256'):
                    results.append(dict(fields,status='unavailable_parent_origin',optimizer_updates=0))
                    storage.atomic_write_json_gz(output/'results.json.gz',results);continue
                payload,provenance=origin_payload(source,parent,record)
                model=restore_model(payload,cfg['shared'],selected_device,record);del payload
                reference,reference_sha=reference_weights(source,record,cfg['shared'])
                job_identity=dict(readout=identity,origin=provenance,reference_sha256=reference_sha,**fields)
                directory=output/'measurements'/name
                result=completed_result(directory,job_identity) if resume else None
                if result is None:
                    job=AuditJob(directory,job_identity,resume=resume)
                    print(f'readout origin={position+1}/{len(selected)} {name} optimizer_updates=0',flush=True)
                    result=run_comparison(dict(model=model,device=selected_device),recipe,reference,job)
                    result=dict(result,elapsed_seconds=job.state.get('_elapsed_seconds',0.))
                if navigation.model_fingerprint(model)!=record['origin_model_sha256']:
                    raise storage.CheckpointIntegrityError('readout changed frozen model weights')
                row=navigation._clean(dict(result,**fields));results.append(row)
                storage.atomic_write_json_gz(directory/'report.json.gz',row)
                storage.atomic_write_json_gz(output/'results.json.gz',results);del model
            if sources()!=identity['sources']:raise storage.IdentityMismatch('readout sources changed during execution')
            summary=dict(contract=CONTRACT,status='complete',planned_origins=len(selected),optimizer_updates=0,
                status_counts={s:sum(r['status']==s for r in results) for s in sorted({r['status'] for r in results})},
                elapsed_this_invocation_seconds=time.monotonic()-started,
                cumulative_measurement_seconds=sum(r.get('elapsed_seconds',0.) for r in results),
                results_sha256=navigation._digest(results),plan_sha256=navigation._digest(plan))
            storage.atomic_write_json_gz(output/'summary.json.gz',summary);return summary
    finally:
        navigation._restore_rng(rng);torch.set_num_threads(threads)
        torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32=flags


def main(argv=None):
    import json
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile',choices=('smoke','full'),required=True)
    parser.add_argument('--source',type=Path);parser.add_argument('--output',type=Path)
    parser.add_argument('--device',choices=('auto','cpu','cuda'),default='cpu')
    parser.add_argument('--resume',action='store_true');parser.add_argument('--plan-only',action='store_true')
    args=parser.parse_args(argv)
    result=run(args.source or resolve_navigation_run('results', 'development', args.profile),
        args.output or resolve_navigation_run('results', 'readout', args.profile),args.profile,
        device=args.device,resume=args.resume,plan_only=args.plan_only)
    print(json.dumps(result,indent=2,allow_nan=False),flush=True)


if __name__=='__main__':main()
