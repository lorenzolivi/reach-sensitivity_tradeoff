"""Artifact-only readout comparison. No model loading, refitting or forward pass."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
from scipy.stats import t

from rstlib.core import navigation_storage as storage


def summarize(records):
    rows=[];networks=[]
    for record in records:
        meta={k:record[k] for k in ['candidate_id','seed','measurement_role']}
        networks.append(dict(meta,status=record['status']))
        if record['status']!='complete':continue
        recipe=record['recipe'];taus=recipe['taus']
        for suite in ['comparison','check']:
            evaluations=[r for r in record['evaluations'] if r['suite']==suite]
            values=np.asarray([r['scores'] for r in evaluations],float)
            if values.shape!=(recipe['test_replicates'],len(record['methods']),len(taus)):
                raise ValueError('readout stream dimensions differ from the recipe')
            methods=[(m,values[:,j]) for j,m in enumerate(record['methods'])]
            methods += [(m,values[:,m['member_indices']].mean(1)) for m in record['aggregates']]
            for method,x in methods:
                mean=x.mean(0);se=x.std(0,ddof=1)/math.sqrt(len(x))
                radius=t.ppf(1-recipe['alpha']/(2*len(taus)),len(x)-1)*se
                for j,tau in enumerate(taus):
                    train=method.get('training_scores')
                    if train is None and method['kind']=='mean_individual_scores':
                        train=np.mean([record['methods'][k]['training_scores'] for k in method['member_indices']],axis=0)
                    rows.append(dict(meta,suite=suite,method=method['id'],kind=method['kind'],
                        ridge=method['ridge'],total_fitting_samples=method['total_fitting_samples'],
                        tau=tau,mean=float(mean[j]),standard_error=float(se[j]),
                        simultaneous_lower=float(mean[j]-radius[j]),simultaneous_upper=float(mean[j]+radius[j]),
                        training_score=None if train is None else float(train[j]),
                        stream_scores=x[:,j].tolist()))
    # Readout candidate nominated solely from comparison streams; check data do
    # not influence this ranking. This is a diagnostic, not a protocol amendment.
    nomination=None;ranking=[]
    if len(records)>0 and all(r['status']=='complete' for r in records):
        primary=records[0]['recipe']['primary_tau']
        for method in sorted({r['method'] for r in rows if r['kind'] in {'ensemble','pooled','mean_individual_scores'}}):
            selected=[r for r in rows if r['method']==method and r['suite']=='comparison' and r['tau']<=primary]
            worst=min(r['simultaneous_lower'] for r in selected)
            mean=float(np.mean([r['mean'] for r in selected]))
            ranking.append(dict(method=method,worst_prefix_lower=worst,mean_prefix_score=mean))
        ranking.sort(key=lambda r:(-r['worst_prefix_lower'],-r['mean_prefix_score'],r['method']))
        nomination=ranking[0]['method']
    return dict(networks=networks,scores=rows,comparison_ranking=ranking,diagnostic_nominee=nomination,
        selection_rule='Maximize minimum comparison-suite simultaneous score lower bound over all planned diagnostic networks and lags through primary_tau; tie mean prefix score, then method ID. Check streams never enter the ranking.',
        inference_scope='Selected development checkpoints; measurement streams are not independent trained networks. Bands condition on the fitted readouts and are simultaneous over lags only. No population performance, family validation or automatic endpoint change.',
        next_step='Review comparison and independent check suites. Any changed recipe requires an explicit prospective amendment, compatible whole-bank rescoring and revised requirements before validation.')


def analyze_readout(data_dir,output_dir=None,*,dpi=600):
    data=Path(data_dir);out=Path(output_dir or data)
    if dpi<400:raise ValueError('figures require at least 400 dpi')
    sources={n:storage.read_json(data/f'{n}.json.gz') for n in ['results','plan','summary','readout_identity']}
    summary=sources['summary']
    if summary['status']!='complete':raise ValueError('readout measurement is incomplete')
    for key in ['results','plan']:
        actual=hashlib.sha256(storage._canonical(sources[key])).hexdigest()
        if summary[key+'_sha256']!=actual:raise ValueError(f'readout {key} checksum differs')
    if sources['readout_identity']['plan']!=sources['plan']:raise ValueError('readout plan identity differs')
    report=summarize(sources['results']);out.mkdir(parents=True,exist_ok=True)
    paths=[out/'navigation_readout_analysis.json.gz',out/'navigation_readout_scores.csv.gz']
    storage.atomic_write_json_gz(paths[0],report)
    storage.atomic_write_csv_gz(paths[1],[{k:v for k,v in r.items() if k!='stream_scores'} for r in report['scores']])
    if report['scores']:
        import matplotlib.pyplot as plt
        recipe=sources['plan']['recipe'];primary=recipe['primary_tau'];base=recipe['ridges'].index(recipe['original_ridge'])
        methods=[f'mean_scores_r{base}',f'ensemble_r{base}',f'pooled_r{base}']
        if report['diagnostic_nominee'] not in methods and report['diagnostic_nominee'] is not None:methods.append(report['diagnostic_nominee'])
        fig,axes=plt.subplots(1,3,figsize=(12,4),sharey=True)
        for ax,role in zip(axes,['broad','middle','narrow']):
            seeds=sorted({r['seed'] for r in report['scores'] if r['measurement_role']==role})
            for method in methods:
                selected=sorted([r for r in report['scores'] if r['measurement_role']==role and r['method']==method and r['suite']=='check' and r['tau']==primary],key=lambda r:r['seed'])
                label={f'mean_scores_r{base}':'Mean of separate scores',f'ensemble_r{base}':'Mean prediction',
                       f'pooled_r{base}':'Pooled fit'}.get(method,f'Comparison nominee: {method}')
                ax.errorbar(range(len(selected)),[r['mean'] for r in selected],yerr=[r['standard_error'] for r in selected],marker='o',ms=4,label=label)
            ax.axhline(recipe['threshold'],color='.5',ls='--',lw=.8)
            ax.set(title=f'{role.capitalize()} spectra',xticks=range(len(seeds)),xticklabels=[str(s) for s in seeds],xlabel='Training seed')
            ax.tick_params(axis='x',rotation=35);ax.spines[['top','right']].set_visible(False)
        axes[0].set_ylabel(f'Independent-check score at lag {primary:g}')
        axes[-1].legend(fontsize=7,frameon=False)
        fig.suptitle('Equal-budget readout comparison on frozen networks')
        fig.tight_layout();path=out/'exp3_readout_comparison.png';fig.savefig(path,dpi=dpi);plt.close(fig);paths.append(path)
    manifest=out/'navigation_readout_figure_sources.json.gz'
    storage.atomic_write_json_gz(manifest,dict(dpi=dpi,
        source_sha256={f'{n}.json.gz':storage._sha_file(data/f'{n}.json.gz') for n in sources},
        analysis_source_sha256={Path(__file__).name:storage._sha_file(Path(__file__))},
        artifact_sha256={p.name:storage._sha_file(p) for p in paths},
        scope='Saved-data analysis only; diagnostic nominee is not a protocol amendment.'))
    return paths+[manifest]
