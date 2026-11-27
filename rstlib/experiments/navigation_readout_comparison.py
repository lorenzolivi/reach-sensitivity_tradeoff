"""Checkpointed comparison of equal-budget readout recipes on frozen networks.

Three independent fitting histories feed separate ridge fits and a pooled fit.
Comparison and check streams are independent. No automatic protocol amendment.
"""
from __future__ import annotations

import copy
import hashlib
import time
from pathlib import Path

import numpy as np

from rstlib.core import navigation_storage as storage
from rstlib.core.rnn_reach import kernel_reference_variances
from rstlib.experiments.navigation_audit_reach import _features, _targets
from rstlib.experiments.rnn_navigation import model_fingerprint

CONTRACT = "frozen_three_block_equal_budget_readout_comparison"
RNG_NAMESPACE = 79600000


def stream_rng(recipe, role, stream, part):
    roles = {"fit": 0, "comparison": 1, "check": 2}
    return np.random.default_rng(np.random.SeedSequence(
        [recipe["seed"], RNG_NAMESPACE, roles[role], stream, part]))


def ridge_weights(gram, cross, count, ridge):
    penalty = np.eye(len(gram)) * count * ridge
    penalty[-1, -1] = 0.  # Same unpenalized intercept as the archived probe.
    weights = np.linalg.solve(gram + penalty, cross)
    if not np.isfinite(weights).all():
        raise FloatingPointError("nonfinite ridge weights")
    return weights


def training_mse(weights, gram, cross, target_squares, count):
    sse = (weights * (gram @ weights)).sum(0) - 2*(weights*cross).sum(0) + target_squares
    return np.maximum(sse/count, 0.)


def _start(progress, recipe, role, stream):
    history = stream_rng(recipe, role, stream, 0).standard_normal(
        (recipe["history_steps"], recipe["input_dim"])).astype(np.float32)
    _, carry = _targets(history, recipe["taus"], np.zeros(len(recipe["taus"])))
    progress.update(role=role, stream=stream, phase="warmup", cursor=0, hidden=None,
        target_state=carry, rng_state=stream_rng(recipe, role, stream, 1).bit_generator.state,
        train_chunks=[], sse=None, error_sum=None, zero_sse=None,
        feature_sum=None, feature_squares=None)
    progress["history_hashes"][f"{role}:{stream}"] = hashlib.sha256(history.tobytes()).hexdigest()


def _fit_block(progress, recipe, job):
    xs, ys = [], []
    for name in progress["train_chunks"]:
        with np.load(job.directory/name, allow_pickle=False) as chunk:
            xs.append(chunk["features"]); ys.append(chunk["targets"])
    x, y = np.concatenate(xs).astype(float), np.concatenate(ys)
    gram, cross, squares = x.T@x, x.T@y, (y*y).sum(0)
    weights = np.stack([ridge_weights(gram, cross, len(x), a) for a in recipe["ridges"]])
    name = f"fit{progress['stream']:03d}_statistics.npz"
    job.save_npz(name, gram=gram, cross=cross, target_squares=squares, weights=weights,
        feature_mean=x[:, :-1].mean(0), feature_variance=x[:, :-1].var(0),
        target_mean=y.mean(0), target_variance=y.var(0), count=np.asarray(len(x)))
    progress["fit_statistics"].append(name)


def _assemble(progress, recipe, job, reference):
    blocks=[]
    for name in progress["fit_statistics"]:
        with np.load(job.directory/name, allow_pickle=False) as z:
            blocks.append({k:z[k] for k in z.files})
    gram=sum(z['gram'] for z in blocks); cross=sum(z['cross'] for z in blocks)
    squares=sum(z['target_squares'] for z in blocks)
    count=sum(int(z['count']) for z in blocks)
    variance=np.asarray(kernel_reference_variances(recipe['taus']))
    weights=[]; methods=[]; aggregates=[]
    for j, ridge in enumerate(recipe['ridges']):
        members=[]
        for k, z in enumerate(blocks):
            members.append(len(weights)); w=z['weights'][j]; weights.append(w)
            methods.append(dict(id=f'individual_r{j}_fit{k}', kind='individual', ridge=ridge,
                fit=k, total_fitting_samples=int(z['count']),
                training_scores=(1-training_mse(w,z['gram'],z['cross'],z['target_squares'],int(z['count']))/variance).tolist()))
        aggregates.append(dict(id=f'mean_scores_r{j}', kind='mean_individual_scores', ridge=ridge,
            member_indices=members, total_fitting_samples=count))
        ensemble=np.mean([weights[i] for i in members],axis=0)
        pooled=ridge_weights(gram,cross,count,ridge)
        for kind,w in [('ensemble',ensemble),('pooled',pooled)]:
            weights.append(w)
            methods.append(dict(id=f'{kind}_r{j}',kind=kind,ridge=ridge,total_fitting_samples=count,
                training_scores=(1-training_mse(w,gram,cross,squares,count)/variance).tolist()))
    archived=[]
    for k,w in enumerate(reference):
        archived.append(len(weights));weights.append(w)
        methods.append(dict(id=f'archived_fit{k}',kind='archived_individual',ridge=recipe['original_ridge'],
            fit=k,total_fitting_samples=recipe['samples_per_fit']))
    aggregates.append(dict(id='archived_mean_scores',kind='archived_mean_individual_scores',
        ridge=recipe['original_ridge'],member_indices=archived,total_fitting_samples=count))
    weights.append(reference.mean(0))
    methods.append(dict(id='archived_ensemble',kind='archived_ensemble',ridge=recipe['original_ridge'],
        total_fitting_samples=count))
    job.save_npz('readout_weights.npz', weights=np.stack(weights))
    progress.update(methods=methods,aggregates=aggregates,weights_artifact='readout_weights.npz')


def run_comparison(state, recipe, reference, job):
    """Commit each forward chunk; failure evidence is terminal, never retried."""
    model=state['model']; fingerprint=model_fingerprint(model)
    identity=hashlib.sha256(storage._canonical(dict(contract=CONTRACT,recipe=recipe,
        model=fingerprint,reference_sha256=hashlib.sha256(reference.tobytes()).hexdigest()))).hexdigest()
    if job.state and job.state.get('identity_hash') != identity:
        raise storage.IdentityMismatch('readout recipe or frozen model changed')
    if 'result' in job.state:
        return copy.deepcopy(job.state['result'])
    if not job.state:
        job.state.update(identity_hash=identity,progress=dict(fit_statistics=[],history_hashes={},
            evaluations=[],training_chunks=[],evaluation_chunks=[]))
        _start(job.state['progress'],recipe,'fit',0);job.commit()
    p=job.state['progress']; previous=model.training;model.eval()
    weights=None;last_log=time.monotonic()
    try:
        while p['role']!='done':
            role,stream=p['role'],p['stream']
            if p['phase']=='warmup':
                history=stream_rng(recipe,role,stream,0).standard_normal(
                    (recipe['history_steps'],recipe['input_dim'])).astype(np.float32)
                warmup=history[-recipe['warmup_steps']:]
                while p['cursor']<len(warmup):
                    stop=min(len(warmup),p['cursor']+recipe['chunk_steps'])
                    _,p['hidden']=_features(state,warmup[p['cursor']:stop],p['hidden'],keep=False)
                    p['cursor']=stop;job.commit()
                    if time.monotonic()-last_log>=30:
                        print(f'readout {role} stream={stream} warmup={stop}/{len(warmup)}',flush=True)
                        last_log=time.monotonic()
                p.update(phase='score',cursor=0);job.commit()
            rng=stream_rng(recipe,role,stream,1);rng.bit_generator.state=p['rng_state']
            count=recipe['samples_per_fit'] if role=='fit' else recipe['test_samples']
            if role!='fit' and weights is None:
                with np.load(job.directory/p['weights_artifact'],allow_pickle=False) as z:
                    w=z['weights']; weights=w.transpose(1,0,2).reshape(w.shape[1],-1)
            while p['cursor']<count:
                start=p['cursor'];stop=min(count,start+recipe['chunk_steps'])
                inputs=rng.standard_normal((stop-start,recipe['input_dim'])).astype(np.float32)
                target,carry=_targets(inputs,recipe['taus'],p['target_state'])
                x,hidden=_features(state,inputs,p['hidden'])
                if not np.isfinite(x).all() or not np.isfinite(target).all():
                    raise FloatingPointError('nonfinite readout features or targets')
                name=f'{role}{stream:03d}_{start:09d}_{stop:09d}.npz'
                if role=='fit':
                    job.save_npz(name,features=x.astype(np.float32),targets=target,inputs=inputs)
                    p['train_chunks'].append(name);p['training_chunks'].append(name)
                else:
                    pred=(x@weights).reshape(len(x),len(p['methods']),len(recipe['taus']))
                    error=pred-target[:,None,:];sse=(error*error).sum(0);es=error.sum(0)
                    if not np.isfinite(sse).all():raise FloatingPointError('nonfinite readout errors')
                    fs=x[:,:-1].sum(0);fq=(x[:,:-1]**2).sum(0);zs=(target**2).sum(0)
                    for key,value in [('sse',sse),('error_sum',es),('feature_sum',fs),('feature_squares',fq),('zero_sse',zs)]:
                        p[key]=value if p[key] is None else p[key]+value
                    job.save_npz(name,squared_error_sum=sse,error_sum=es,zero_sse=zs,
                        feature_sum=fs,feature_square_sum=fq,target_sum=target.sum(0),
                        inputs=inputs,targets=target,sample_count=np.asarray(len(x)))
                    p['evaluation_chunks'].append(name)
                p.update(cursor=stop,hidden=hidden,target_state=carry,rng_state=rng.bit_generator.state)
                job.commit()
                if time.monotonic()-last_log>=30:
                    print(f'readout {role} stream={stream} steps={stop}/{count}',flush=True);last_log=time.monotonic()
            if role=='fit':
                _fit_block(p,recipe,job)
                if stream<2:_start(p,recipe,'fit',stream+1)
                else:
                    _assemble(p,recipe,job,reference)
                    _start(p,recipe,'comparison',0)
            else:
                variance=np.asarray(kernel_reference_variances(recipe['taus']))
                scores=1-p['sse']/count/variance
                p['evaluations'].append(dict(suite=role,stream=stream,scores=scores.tolist(),
                    mean_error=(p['error_sum']/count).tolist(),
                    zero_scores=(1-p['zero_sse']/count/variance).tolist(),
                    feature_mean_rms=float(np.sqrt(np.mean((p['feature_sum']/count)**2))),
                    mean_feature_variance=float(np.maximum(0,p['feature_squares']/count-(p['feature_sum']/count)**2).mean())))
                if stream+1<recipe['test_replicates']:_start(p,recipe,role,stream+1)
                elif role=='comparison':_start(p,recipe,'check',0)
                else:p['role']='done'
            job.commit()
        if model_fingerprint(model)!=fingerprint:raise RuntimeError('frozen model changed')
        result=dict(contract=CONTRACT,status='complete',optimizer_updates=0,recipe=recipe,
            model_sha256_before=fingerprint,model_sha256_after=fingerprint,
            methods=p['methods'],aggregates=p['aggregates'],evaluations=p['evaluations'],
            history_hashes=p['history_hashes'],training_chunks=p['training_chunks'],
            evaluation_chunks=p['evaluation_chunks'],weights_artifact=p['weights_artifact'],
            scope='Exploratory frozen-network readout comparison. Separate comparison/check streams; trained seeds were selected diagnostically. No automatic endpoint change.')
        job.state['result']=result;job.commit();return copy.deepcopy(result)
    except (FloatingPointError,np.linalg.LinAlgError) as exc:
        if model_fingerprint(model)!=fingerprint:raise RuntimeError('frozen model changed') from exc
        job.save_npz('numerical_failure.npz',failure=np.asarray(str(exc)),cursor=np.asarray(p['cursor']))
        job.state['result']=dict(contract=CONTRACT,status='numerical_failure',optimizer_updates=0,
            recipe=recipe,failure=str(exc),role=p['role'],stream=p['stream'],cursor=p['cursor'],
            model_sha256_before=fingerprint,model_sha256_after=fingerprint,no_retry=True)
        job.commit();return copy.deepcopy(job.state['result'])
    finally:model.train(previous)
