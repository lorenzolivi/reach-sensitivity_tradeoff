"""Descriptive evidence on the measured chart; no automatic scientific verdict.

Intervals resample paired training seeds. Fitted scalar information, empirical
log-time variance, and conditional tangent contraction remain distinct fields.
"""
from __future__ import annotations

import math
import numpy as np


def _finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _summary(values, rng, repeats=2000):
    x = np.asarray([v for v in values if _finite(v)], float)
    if not len(x):
        return dict(n=0, mean=None, interval=None)
    samples = x[rng.integers(len(x), size=(repeats, len(x)))].mean(axis=1)
    return dict(n=len(x), mean=float(x.mean()),
                interval=np.quantile(samples, [.025, .975]).tolist())


def _score(record, tau):
    return next((p.get('mean') for p in record.get('reach_prefix', {}).get('scores', [])
                 if p['tau'] == tau), None)


def summarize_evidence(records, candidates, seeds, cfg, *, lyapunov=()):
    rng = np.random.default_rng(20261103)
    by = {(r['candidate_id'], r['seed']): r for r in records}
    shared = cfg['shared']
    ceiling = math.log(shared.get('measurement_tau_max', shared['tau_max']) /
                       shared.get('measurement_tau_min', shared['tau_min']))**2 / 12
    # One precision per network: paired tangent orientations are not seed replicates.
    long = {}
    for row in lyapunov:
        key = row['candidate_id'], row['seed']
        if key not in long or row.get('dtype') == 'float64':
            long[key] = row
    rows = []
    for c in candidates:
        group = [by.get((c['candidate_id'], s), {}) for s in seeds]
        info = _summary([r.get('information') for r in group], rng)
        spectra, late, matched, ratios = [], [], [], []
        for s, r in zip(seeds, group):
            l = long.get((c['candidate_id'], s), {})
            spec = l.get('matched_spectrum') or {}
            fit = spec.get('pooled_fit') or {}
            b = fit.get('beta_hat')
            resolved = fit.get('estimator_resolved', fit.get('numerical_resolved'))
            spectra.append(dict(seed=s, beta=b, resolved=resolved,
                                family_adequate=fit.get('family_adequate')))
            if resolved is True and _finite(b) and _finite(r.get('beta')):
                matched.append(b-r['beta'])
            late.append(l.get('late_exponent'))
            rr = [t.get('exponent_retention_ratio') for t in spec.get('trajectories', [])]
            rr = [v for v in rr if _finite(v)]
            ratios.append(float(np.mean(rr)) if rr else None)
        vectors = [[r.get('gain_kappa'), r.get('gain_eta')] for r in group]
        vectors = np.asarray([v for v in vectors if all(_finite(x) for x in v)], float)
        rows.append(dict(candidate_id=c['candidate_id'], kappa_act=c['kappa_act'], eta_G=c['eta_G'],
            planned_seeds=len(seeds), beta=_summary([r.get('beta') for r in group], rng),
            information=info, ceiling_fraction=info['mean']/ceiling if info['mean'] else None,
            empirical_log_time_variance=_summary([r.get('empirical_information') for r in group], rng),
            fitted_stability=_summary([1/r['information'] if _finite(r.get('information')) and r['information'] > 0 else None for r in group], rng),
            response_norm_of_mean_vector=float(np.linalg.norm(vectors.mean(axis=0))) if len(vectors) else None,
            scalar_pullback=_summary([r.get('scalar_pullback_trace') for r in group], rng),
            score_10000=_summary([_score(r, 10000.) for r in group], rng),
            family_adequate=sum(r.get('family_adequate') is True for r in group),
            family_flagged=sum(r.get('family_adequate') is False for r in group),
            matched_spectra=spectra, stationary_minus_training_beta=_summary(matched, rng),
            matched_beta_unresolved=sum(r['resolved'] is False for r in spectra),
            late_conditional_exponent=_summary(late, rng),
            late_retention_ratio=_summary(ratios, rng)))
    contrasts = []
    regular = [c for c in candidates if not c.get('supplemental_control')]
    for kappa in sorted({c['kappa_act'] for c in regular}):
        axis = sorted([c for c in regular if c['kappa_act'] == kappa], key=lambda c:c['eta_G'])
        a, b = axis[0], axis[-1]
        metrics = {}
        for field in ('information', 'empirical_information', 'gain_norm', 'scalar_pullback_trace', 'beta'):
            differences = []
            for s in seeds:
                x, y = by.get((a['candidate_id'], s), {}).get(field), by.get((b['candidate_id'], s), {}).get(field)
                if _finite(x) and _finite(y):
                    differences.append(y-x)
            metrics[field] = dict(**_summary(differences, rng),
                positive_pairs=sum(x > 0 for x in differences), negative_pairs=sum(x < 0 for x in differences))
        contrasts.append(dict(kappa_act=kappa, low_diffusion=a['candidate_id'],
            high_diffusion=b['candidate_id'], direction='high minus low diffusion', metrics=metrics))
    return dict(stage=cfg.get('navigation', {}).get('stage'),
        candidates=rows, paired_diffusion_contrasts=contrasts,
        information_window_ceiling=ceiling, planned_seeds=list(seeds),
        interval_scope='Descriptive pointwise paired whole-seed bootstrap intervals; no multiplicity-adjusted global claim.',
        coordinate_conventions=dict(beta='training-condition spectrum for navigation; matched stationary-drive spectrum reported separately',
            stability='inverse fitted scalar information; family adequacy reported at every point',
            empirical_information='conditional-tail variance of log time scale, separate from fitted-family information',
            reach='declared archived probe and budget; pooled amendment uses 49152 total fitting rows in three histories'),
        interpretation=dict(front='Inspect the resolved prefix range and score changes; a discrete front is not evidence of a smooth asymptotic curve.',
            fisher='Proximity to the finite-window ceiling compresses scalar contrast; it does not by itself establish statistical indistinguishability.',
            lyapunov='Report the measured direction with matched windows. No crossing on this chart locates no unmeasured transition and does not test the beta=1 identification.',
            exchange='These summaries do not establish quantitative exchange-rate agreement.'))


def evidence_figure(report, path, dpi=600):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    rows = report['candidates']
    for k in sorted({r['kappa_act'] for r in rows}):
        group = sorted([r for r in rows if r['kappa_act'] == k], key=lambda r:r['beta']['mean'] or 0)
        x = [r['beta']['mean'] for r in group]
        axes[0].plot(x, [r['score_10000']['mean'] for r in group], 'o-', ms=4, label=f'κ={k:g}')
        axes[1].plot(x, [r['ceiling_fraction'] for r in group], 'o-', ms=4)
        axes[2].plot(x, [r['response_norm_of_mean_vector'] for r in group], 'o-', ms=4)
        for r in group:
            if r['family_flagged'] and r['score_10000']['mean'] is not None:
                axes[0].scatter(r['beta']['mean'], r['score_10000']['mean'], facecolors='none', edgecolors='black', s=70)
    axes[0].set(ylabel='Mean score at time constant 10,000', title='Reach under the declared probe')
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].axhline(1, color='.4', ls='--', lw=1)
    axes[1].set(ylabel='Fitted information / window ceiling', title='Finite-window scalar information')
    axes[2].set(ylabel='Norm of mean response vector', title='Physical steerability')
    for ax in axes:
        ax.set_xlabel('Training-condition β')
    stage = report.get('stage')
    scope = f'{stage} ' if stage in ('pilot', 'development', 'validation') else ''
    fig.text(.5, .01, f'Points are {scope}control means; seed uncertainty is in the accompanying table. Rings mark controls with any flagged family fits.', ha='center', fontsize=8)
    fig.tight_layout(rect=(0,.06,1,1))
    fig.savefig(path, dpi=dpi, facecolor='white')
    plt.close(fig)
    return path
