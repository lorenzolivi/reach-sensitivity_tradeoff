"""Validation Fisher review preserves missing cases and separates model quantities."""
import json
import math
from pathlib import Path

import numpy as np
import pytest

from rstlib.analysis import navigation_fisher as fisher
from rstlib.core import navigation_storage as storage


def candidate(cid, information, *, common=True, gain_lower=.06, usable=True):
    return dict(candidate_id=cid,
        metrics={'information': {'mean_interval':[information,information],
                                'mean_confidence_interval':[information-.1,information+.1]}},
        common_measurement_qualified=common,
        gain={'mean_vector_norm_confidence_interval':[gain_lower,.2],
              'verified':None if gain_lower is None else gain_lower>=.04,
              'usable':usable,'n_resolved':24 if usable else 0},
        origin_resolution={'n_resolved':24},n_planned=24,known_common_violation=common is False)


def test_cap_path_uses_mean_model_information_common_gate_and_signed_mean_bound():
    # b has the largest model information; unavailable or small bank bounds
    # cannot pass through their individual response magnitudes.
    summaries={'candidates':[candidate('b',6.,gain_lower=.01),candidate('a',4.),
                             candidate('failed_common',7.,common=False),
                             candidate('unknown_common',7.1,common=None),
                             candidate('unmeasured',7.2,gain_lower=None,usable=False)]}
    entries,path=fisher.cap_sweep(summaries,8.,.04)
    at4=[r for r in path if r['information_cap']==4.]
    assert all(r['selected_candidate_id']=='a' for r in at4)
    last=[r for r in path if r['information_cap']==8.]
    assert last[0]['selected_candidate_id']=='unmeasured'
    assert last[1]['selected_candidate_id']=='a'
    assert last[1]['selected_reciprocal_mean_information']==.25
    assert all('failed_common' not in r['eligible_candidate_ids'] for r in path)
    assert all('unknown_common' not in r['eligible_candidate_ids'] for r in path)
    assert len(entries)==5


def test_cap_tie_break_and_unknown_gain_never_imputed():
    data={'candidates':[candidate('z',4.),candidate('a',4.),candidate('unknown',5.,gain_lower=None)]}
    _,path=fisher.cap_sweep(data,8.,.04)
    assert next(r for r in path if r['information_cap']==4. and not r['with_response_floor'])['selected_candidate_id']=='a'
    assert [r for r in path if r['with_response_floor']][-1]['selected_candidate_id']=='a'


def paired_fixture():
    candidates=[dict(candidate_id='a',kappa_act=1.,eta_G=.1),dict(candidate_id='b',kappa_act=1.,eta_G=.2)]
    seeds=[1,2,3,4]
    rows=[]
    for seed in seeds:
        for c,base in [('a',.5),('b',.25)]:
            beta=base*(1+seed/100)
            rows.append(dict(candidate_id=c,seed=seed,resolved=True,response_available=True,
                             beta=beta,information=beta**-2,variance=.8*beta**-2,gain_norm=beta**3,
                             mean_log_tau=1.,ks_uniform=.1,tau_95=10.))
    return candidates,seeds,rows


def test_paired_log_product_identity_uses_same_seed_resamples_and_retains_failure():
    candidates,seeds,rows=paired_fixture()
    rows[-1].update(resolved=False,response_available=False,exclusion='numerical_failure')
    draws=np.random.default_rng(11).integers(0,4,(500,4))
    contrasts,pairs=fisher.paired_diagnostics(rows,candidates,seeds,draws)
    result=contrasts[0]
    assert len(pairs)==4 and result['n_planned']==4 and result['n_response_pairs']==3
    assert result['response_unavailable_seed_ids']==[4]
    components=result['response_components']
    assert components['response_exponent_p']['estimate']==pytest.approx(3.)
    assert components['gamma_c_section']['estimate']==pytest.approx(2.)
    assert components['fitted_product_exponent']['estimate']==pytest.approx(4.)
    assert result['maximum_bootstrap_identity_error']<1e-12
    assert components['delta_log_fitted_product']['estimate']<0


def test_slope_interval_unresolved_if_log_beta_denominator_straddles_zero():
    candidates,seeds,rows=paired_fixture()
    # Paired beta changes have both signs, while information/gain remain finite.
    for row in rows:
        if row['candidate_id']=='b':row['beta']=.5*(1+row['seed']/100)*(.5 if row['seed']<3 else 2.)
    draws=np.random.default_rng(13).integers(0,4,(500,4))
    contrasts,_=fisher.paired_diagnostics(rows,candidates,seeds,draws)
    result=contrasts[0]
    assert not result['ratio_denominator_resolved']
    assert result['response_components']['fitted_product_exponent']['interval']==[None,None]
    assert result['response_components']['fitted_product_exponent']['interval_status']=='unresolved_log_beta_denominator'


def spectrum_bundle(tmp_path):
    source=tmp_path/'run';(source/'measurements').mkdir(parents=True)
    candidate=dict(candidate_id='a',kappa_act=1.,eta_G=.1)
    records=[dict(candidate_id='a',seed=seed,kappa_act=1.,eta_G=.1,
                  status='complete' if seed==1 else 'numerical_failure',
                  origin_model_sha256='model',origin_numerical_resolved=seed==1,
                  numerical_resolved=seed==1,optimizer_state_complete=seed==1) for seed in [1,2]]
    y=-np.log(1-(np.arange(128)+.5)/128*(1-math.exp(-.5*math.log(100))))/.5
    tau=np.exp(y)
    np.savez(source/'measurements/a_s1_frozen.npz',tau_all=tau,model_sha256=np.asarray('model'))
    cfg=dict(shared=dict(tau_min=1.,tau_max=100.,family_ks_tolerance=.15,
                         beta_resolution_floor=.02,beta_fit_upper=2.),navigation=dict(stage='validation'))
    return dict(records=records,candidates=[candidate],seeds=[1,2],sources=[source],cfg=cfg)


def test_spectra_keep_failed_rows_and_validate_model_identity(tmp_path):
    bundle=spectrum_bundle(tmp_path)
    rows,inputs=fisher.spectrum_rows(bundle)
    assert len(rows)==2 and len(inputs)==1
    assert rows[0]['resolved'] and rows[0]['information']!=pytest.approx(rows[0]['variance'],rel=1e-9)
    assert rows[1]['exclusion']=='numerical_failure_before_saved_spectrum'
    assert rows[1]['planned'] and rows[1]['beta'] is None
    bundle['records'][0]['origin_model_sha256']='wrong'
    with pytest.raises(storage.CheckpointIntegrityError,match='model identity'):fisher.spectrum_rows(bundle)


def test_spectra_missing_success_and_incomplete_grid_are_errors(tmp_path):
    bundle=spectrum_bundle(tmp_path)
    bundle['records'][1]['status']='complete'
    with pytest.raises(storage.CheckpointIntegrityError,match='missing saved spectrum'):fisher.spectrum_rows(bundle)
    bundle['records'].pop()
    with pytest.raises(storage.CheckpointIntegrityError,match='every planned'):fisher.spectrum_rows(bundle)


def test_output_guard_rejects_raw_archive_and_mixed_phases(tmp_path):
    source = tmp_path/'archive'
    source.mkdir()
    with pytest.raises(ValueError, match='separate'):
        fisher._output_guard(source/'plots', [source], 'validation')
    output = tmp_path/'analysis'
    output.mkdir()
    (output/'unrelated.txt').write_text('keep')
    with pytest.raises(ValueError, match='lacks'):
        fisher._output_guard(output, [source], 'validation')
    (output/'fisher_review.json').write_text(json.dumps(dict(contract=fisher.CONTRACT,phase='validation',status='running')))
    fisher._output_guard(output, [source], 'validation')
    with pytest.raises(ValueError, match='another'):
        fisher._output_guard(output, [source], 'development')


@pytest.mark.parametrize('phase', ['development', 'validation'])
@pytest.mark.parametrize('export', [False, True])
def test_pareto_pipeline_links_fisher_review_only_for_validation(tmp_path, monkeypatch, phase, export):
    from rstlib.analysis import plot_navigation_front as front
    from rstlib.analysis import navigation_front_figure
    source = tmp_path/'archive'
    source.mkdir()
    bundle = dict(records=[], candidates=[], seeds=[1,2], sources=[source], provenance={},
                  cfg={'shared':{'tau_min':1.,'tau_max':100.}},
                  front={'conservative_front_candidate_ids':[]})
    monkeypatch.setattr(front, 'load_'+phase, lambda *args:bundle)
    monkeypatch.setattr(front, 'ROOT', tmp_path)
    monkeypatch.setattr(front.exchange,'analyze',lambda *args,**kwargs:dict(metadata={},controls=[],contrasts=[],seed_pairs=[]))
    monkeypatch.setattr(front.exchange_report,'report_lines',lambda result:['','',''])
    monkeypatch.setattr(front.exchange_report,'plot',lambda *args:None)
    def render(source,output,**kwargs):
        image=output/'exp3_pareto_front.png'
        image.write_bytes(b'figure fixture')
        exchange_image=output/'exp3_relative_exchange.png'
        exchange_image.write_bytes(b'exchange figure fixture')
        return image,dict(images={'front':str(image),'exchange':str(exchange_image)})
    monkeypatch.setattr(navigation_front_figure,'render',render)
    calls=[]
    def analyze_fisher(actual,output,**kwargs):
        assert actual is bundle
        calls.append(kwargs)
        output.mkdir()
        (output/'fisher_review.json').write_text('{"status":"complete"}')
        for name in ('exp3_fisher_quality.png', 'exp3_fisher_cap_path.png'):
            (output/name).write_bytes(name.encode())
    monkeypatch.setattr(fisher,'analyze',analyze_fisher)
    output=front.analyze(tmp_path,phase=phase,replicates=200,seed=123,export_manuscript=export)
    provenance=json.loads((output/'pareto_front_provenance.json').read_text())
    if phase=='validation':
        assert calls==[dict(replicates=200,seed=123,dpi=600)]
        assert provenance['fisher_review']['sha256']==storage._sha_file(output/'fisher/fisher_review.json')
    else:
        assert not calls and provenance['fisher_review'] is None
    destination = tmp_path/'latex/figures'
    receipt_path = output/'exp3_pareto_front_sources.json'
    if export:
        receipt = json.loads(receipt_path.read_text())
        expected = {'exp3_pareto_front.png', 'exp3_relative_exchange.png'}
        if phase == 'validation':
            expected.update(('exp3_fisher_quality.png', 'exp3_fisher_cap_path.png'))
            assert receipt['fisher_review_sha256'] == provenance['fisher_review']['sha256']
        assert receipt['exported_image_sha256'] == {p.name:storage._sha_file(p) for p in destination.iterdir()}
        assert {p.name for p in destination.iterdir()} == expected
        for name in ('exp3_pareto_front.png', 'exp3_relative_exchange.png'):
            assert (destination/name).read_bytes() == (output/name).read_bytes()
            assert provenance['artifact_sha256'][name] == storage._sha_file(output/name)
        assert receipt['image_sha256'] == storage._sha_file(destination/'exp3_pareto_front.png')
        assert receipt['analysis_provenance_sha256'] == storage._sha_file(output/'pareto_front_provenance.json')
    else:
        assert not destination.exists() and not receipt_path.exists()
