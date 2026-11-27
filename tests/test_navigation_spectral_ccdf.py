"""Validation CCDFs retain planned failures and identify the raw instrument."""
import copy

import numpy as np
import pytest

from diagnostics.navigation_spectral_ccdf import _validation_origins, _validation_curves


@pytest.fixture
def bank(tmp_path):
    candidates = [dict(candidate_id='regular', kappa_act=.005, eta_G=.003),
                  dict(candidate_id='fiber_added', kappa_act=.0025, eta_G=.0049)]
    seeds = [10, 20, 30]
    rows = []
    (tmp_path/'measurements').mkdir()
    for c in candidates:
        for seed in seeds:
            failed = c['candidate_id'] == 'regular' and seed == 20
            row = dict(c, seed=seed, stage='validation',
                       status='numerical_failure' if failed else 'complete',
                       origin_model_sha256=None if failed else f"model-{c['candidate_id']}-{seed}",
                       beta=None, numerical_resolved=False)
            rows.append(row)
            if not failed:
                # The raw spectrum remains usable even when a fitted beta is unresolved.
                np.savez_compressed(tmp_path/'measurements'/f"{c['candidate_id']}_s{seed}_frozen.npz",
                    tau_all=np.array([[1., 2., 40.], [1., 2., 40.]]),
                    model_sha256=np.asarray(row['origin_model_sha256']),
                    spectrum_contract=np.asarray('frozen_weights_independent_input_batches'))
    return tmp_path, dict(candidates=candidates, seeds=seeds, records=rows,
        cfg=dict(navigation=dict(stage='validation', frozen_spectrum_snapshots=2),
                 shared=dict(hidden_size=3, tau_max=100.)))


def test_validation_keeps_failed_seed_denominator_without_fitted_beta_filter(bank):
    archive, bundle = bank
    groups, rows, hashes = _validation_origins(archive, bundle)
    x, reference, controls, curves = _validation_curves(groups, rows, bundle['candidates'], bundle['seeds'])
    assert len(rows) == 6 and sum(r['spectrum_available'] for r in rows) == 5
    assert len(hashes) == 5
    assert [(r['n_available'], r['n_planned']) for r in controls] == [(2, 3), (3, 3)]
    assert controls[0]['unavailable_seed_ids'] == [20]
    assert controls[0]['n_numerical_failures'] == 1
    at_ten = np.searchsorted(x, 10.)
    assert reference[at_ten] == pytest.approx(2.**-10)
    np.testing.assert_allclose(curves[:, at_ten], [1/3, 1/3])


@pytest.mark.parametrize('corruption', ['stage', 'duplicate', 'missing_grid', 'coordinate', 'duplicate_control'])
def test_validation_rejects_mislabeled_or_incomplete_grid(bank, corruption):
    archive, original = bank
    bundle = copy.deepcopy(original)
    if corruption == 'stage':
        bundle['records'][0]['stage'] = 'development'
    elif corruption == 'duplicate':
        bundle['records'].append(copy.deepcopy(bundle['records'][0]))
    elif corruption == 'missing_grid':
        bundle['records'].pop()
    elif corruption == 'duplicate_control':
        bundle['candidates'][1].update(kappa_act=.005, eta_G=.003)
    else:
        bundle['records'][0]['eta_G'] = .9
    with pytest.raises(ValueError):
        _validation_origins(archive, bundle)


def test_missing_completed_spectrum_is_an_error_not_an_omitted_seed(bank):
    archive, bundle = bank
    (archive/'measurements/regular_s10_frozen.npz').unlink()
    with pytest.raises(ValueError, match='Missing spectrum for completed'):
        _validation_origins(archive, bundle)


def test_wrong_model_identity_is_rejected(bank):
    archive, bundle = bank
    bundle['records'][0]['origin_model_sha256'] = 'wrong-model'
    with pytest.raises(ValueError, match='identity mismatch'):
        _validation_origins(archive, bundle)
